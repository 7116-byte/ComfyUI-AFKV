"""Triton stream planning, emission and random access. A warp handles 128 values."""
import torch
import triton
import triton.language as tl
from .affine_triton import _codes, _save_plane
from .anchors import fits


@triton.jit
def _miss(e, top):
    gap = top - e
    return tl.sum(((gap < 0) | (gap > 6)).to(tl.int32), 0)


@triton.jit
def _plan(X, HEAD, COUNT, H, SB, SN, SH, TILES, C):
    i = tl.program_id(0)
    bh = i // (TILES)
    j = i % (TILES)
    pos = j // (C // 2) * 2 * C + j % (C // 2) * 2
    x = tl.load(X + bh // H * SB + bh % H * SH + pos * SN + tl.arange(0, 128))
    e = (x.to(tl.uint16, bitcast=True).to(tl.int32) >> 7) & 255
    hi = tl.max(e, 0)
    mean = (tl.sum(e, 0) + 64) >> 7
    top = hi
    best = _miss(e, hi)
    for k in tl.static_range(1, 5):
        trial = tl.minimum(hi, mean + k)
        cost = _miss(e, trial)
        top = tl.where(cost < best, trial, top)
        best = tl.minimum(best, cost)
    tl.store(HEAD + i, top << 24)
    tl.store(COUNT + i, best)


def plan(x, rows=64, cols=64):
    b, n, h, d = x.shape
    if x.dtype != torch.bfloat16 or n != rows*cols or d != 128 or x.stride(-1) != 1:
        raise ValueError("Invalid BF16 anchor input")
    tiles = (rows // 2) * (cols // 2)
    size = b * h * tiles
    if not size or size >= (1 << 24):
        return None, None
    header = torch.empty(size, dtype=torch.int32, device=x.device)
    cost = torch.empty_like(header)
    _plan[(size,)](x, header, cost, h, *x.stride()[:3], tiles, cols, num_warps=1)
    ends = cost.cumsum(0, dtype=torch.int32)
    count = int(ends[-1])
    if not fits(size, count):
        return None, None
    header.bitwise_or_(ends - cost)
    return header, torch.empty(count, dtype=torch.uint8, device=x.device)


@triton.jit
def _write(i, orig, A, HEAD, TAIL, NT):
    raw = orig.to(tl.uint16, bitcast=True).to(tl.int32)
    info = tl.load(HEAD + i)
    e = (raw >> 7) & 255
    dist = ((info >> 24) & 255) - e
    mask = (dist < 0) | (dist > 6)
    rank = tl.cumsum(mask.to(tl.int32), 0)
    loc = (info & 16777215) + rank - 1
    tl.store(TAIL + loc, e, mask & (loc < NT))
    z = ((raw >> 8) & 128) | (raw & 127) | (tl.where(mask, 7, dist) << 8)
    z2 = tl.reshape(z, (1, 128))
    ap = A + i * 176
    _save_plane(ap, z2, 8, 1)
    _save_plane(ap+128, z2 >> 8, 2, 1)
    _save_plane(ap+160, z2 >> 10, 1, 1)


@triton.jit
def _read(i, A, HEAD, TAIL, NT):
    info = tl.load(HEAD + i)
    z = tl.reshape(_codes(A + i * 176, 11, 1), (128,))
    code = z >> 8
    mask = code == 7
    rank = tl.cumsum(mask.to(tl.int32), 0)
    loc = (info & 16777215) + rank - 1
    extra = tl.load(TAIL + loc, mask & (loc < NT), other=0).to(tl.int32)
    e = tl.where(mask, extra, ((info >> 24) & 255) - code)
    raw = ((z & 128) << 8) | ((e & 255) << 7) | (z & 127)
    return raw.to(tl.uint16).to(tl.bfloat16, bitcast=True)

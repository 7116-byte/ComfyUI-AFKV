"""Evaluate Q @ K.T from affine coefficients, without dequantizing the keys."""
import torch
import triton
import triton.language as tl

from .affine_triton import _codes
from .direct_attention import _finish


@triton.jit
def _qk(q, P, Params, block, B: tl.constexpr, G: tl.constexpr):
    d = tl.arange(0, 128)
    step = tl.load(Params + block * 256 + 128 + d).to(tl.float32)
    lo = tl.load(Params + block * 256 + d).to(tl.float32)
    code = _codes(P + block * 16 * B * G, B, G)
    # Center the integer codes. Each query contributes one scalar bias per group.
    mid: tl.constexpr = 1 << (B - 1)
    bias = tl.sum(q.to(tl.float32) * (lo + mid * step)[None, :], 1)
    scaled = (q.to(tl.float32) * step[None, :]).to(tl.float16)
    return tl.dot(scaled, tl.trans((code - mid).to(tl.float16))) + bias[:, None]


@triton.jit
def _attend_image(Q, P, Params, V, A, Stats, B: tl.constexpr, G: tl.constexpr,
                  M: tl.constexpr, FIRST: tl.constexpr):
    h = tl.program_id(1)
    rows = tl.program_id(0) * M + tl.arange(0, M)
    d = tl.arange(0, 128)
    idx = rows * 32 + h
    off = idx[:, None] * 128 + d[None, :]
    q = tl.load(Q + off)
    if FIRST:
        m = tl.full((M,), -float("inf"), tl.float32)
        l = tl.zeros((M,), tl.float32)
        a = tl.zeros((M, 128), tl.float32)
    else:
        m = tl.load(Stats + idx * 2)
        l = tl.load(Stats + idx * 2 + 1)
        a = tl.load(A + off)
    for t in range(4096 // G):
        block = h * (4096 // G) + t
        z = _qk(q, P, Params, block, B, G) * 0.12751743082459868
        rows_v = block * G + tl.arange(0, G)
        v = tl.load(V + rows_v[:, None] * 128 + d[None, :])
        new = tl.maximum(m, tl.max(z, 1))
        alpha = tl.exp2(m - new)
        p = tl.exp2(z - new[:, None])
        a = tl.dot(p.to(tl.bfloat16), v, a * alpha[:, None])
        l = l * alpha + tl.sum(p, 1)
        m = new
    tl.store(A + off, a)
    tl.store(Stats + idx * 2, m)
    tl.store(Stats + idx * 2 + 1, l)


_QUERY_TILE = (32, 2)


def attend_affine(q, k, v, images, text):
    rows, warps = _QUERY_TILE
    acc = torch.empty_like(q, dtype=torch.float32)
    stats = torch.empty((4096, 32, 2), device=q.device, dtype=torch.float32)
    for j, (key, value) in enumerate(images):
        _attend_image[(4096 // rows, 32)](
            q, key.packed, key.params, value.tensor, acc, stats,
            key.bits, key.group, rows, j == 0, num_warps=warps, num_stages=2)
    out = torch.empty_like(q)
    _finish[(64, 32)](q, k, v, text[:, 0], text[:, 1], acc, stats, out, text.shape[2],
                      32, 64, ROTATED=False, num_stages=2, num_warps=4)
    return out.flatten(2)

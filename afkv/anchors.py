"""Lossless BF16 anchor coding for a 128-channel vector.

Per vector, the eight sign/fraction bits are literal. Three bits select one
of seven exponents or an exception. A uint8 stream contains full exception
exponents, ordered by channel. Each int32 header holds the largest direct
exponent and a 24-bit offset into that stream. No exponent is truncated.
"""
import torch
from . import affine

MAX_STREAM = 1 << 24


def fits(vectors, count):
    # Bound both int32 offsets and actual storage, with the same ceiling as A14.
    return count < MAX_STREAM and count <= 44 * vectors


def _upper(e):
    hi = e.amax(-1)
    mean = (e.sum(-1, dtype=torch.int32) + 64) >> 7
    def misses(top):
        d = top[:, None] - e
        return ((d < 0) | (d > 6)).sum(-1, dtype=torch.int32)
    best = misses(hi)
    top = hi
    for j in (1, 2, 3, 4):
        cand = torch.minimum(hi, mean + j)
        cost = misses(cand)
        top = torch.where(cost < best, cand, top)
        best = torch.minimum(cost, best)
    return top, best


def pack(a):
    if a.dtype != torch.bfloat16:
        return a.contiguous(), None, None
    raw = a.view(torch.int16).int().reshape(-1, 128)
    e = (raw >> 7) & 255
    top, cost = _upper(e)
    ends = cost.cumsum(0, dtype=torch.int32)
    if not fits(len(raw), int(ends[-1])):
        return a.contiguous(), None, None
    header = (top << 24) | (ends - cost)
    dist = top[:, None] - e
    escape = (dist < 0) | (dist > 6)
    high = torch.where(escape, 7, dist)
    low = (raw & 127) | ((raw >> 8) & 128)
    packed = affine._pack((low | (high << 8)).unsqueeze(-2), 11)
    tail = e[escape].byte().contiguous()
    return packed.view(*a.shape[:-1], 176), header, tail


def unpack(packed, header, tail):
    codes = affine._codes(affine.AffineKeys(packed, packed, 11, 1)).reshape(-1, 128)
    high = codes >> 8
    mask = high == 7
    e = ((header >> 24) & 255)[:, None] - high
    # Both backends write the same channel-ordered stream.
    e[mask] = tail.int()
    raw = ((codes & 128) << 8) | (e << 7) | (codes & 127)
    return raw.short().view(torch.bfloat16).reshape(*packed.shape[:-1], 128)

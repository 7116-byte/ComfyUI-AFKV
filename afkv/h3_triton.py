"""Transient H3 Image keys. One warp per head and 2 x 2 target tile."""
import torch
import triton
import triton.language as tl

from .square_triton import _component


@triton.jit
def _power(Q, W, H: tl.constexpr, SN, SH, N: tl.constexpr, BLOCK: tl.constexpr):
    h = tl.program_id(0)
    d = tl.program_id(1) * 32 + tl.arange(0, 32)
    t = tl.arange(0, BLOCK)
    q = tl.load(Q + h * SH + (t * 16)[:, None] * SN + d[None, :],
                t[:, None] < N, 0.).to(tl.float32)
    tl.store(W + h * 128 + d, tl.sum(q * q, 0) * (1. / N))


@triton.jit
def _turn(x, idx, co, si, INV: tl.constexpr):
    other = tl.gather(x, idx, axis=0)
    rotated = x * co - other * si if INV else x * co + other * si
    return tl.where(si == 0., x, rotated)


@triton.jit
def _tile(K, W, CO, SI, IDX, SN, SH, ROWS: tl.constexpr, COLS: tl.constexpr, P32: tl.constexpr):
    tile = tl.program_id(0)
    count: tl.constexpr = ROWS * COLS // 4
    head = tile // count
    j = tile % count
    ch = tl.arange(0, 128)
    first = (j // (COLS // 2)) * 2 * COLS + j % (COLS // 2) * 2
    ptr = K + head * SH + first * SN + ch
    a = tl.load(ptr).to(tl.float32)
    b = tl.load(ptr + SN).to(tl.float32)
    c = tl.load(ptr + (COLS + 1) * SN).to(tl.float32)
    d = tl.load(ptr + COLS * SN).to(tl.float32)
    if P32:
        idx = tl.load(IDX + ch)
        cb, sb = tl.load(CO + 128 + ch), tl.load(SI + 128 + ch)
        cc, sc = tl.load(CO + 384 + ch), tl.load(SI + 384 + ch)
        cd, sd = tl.load(CO + 256 + ch), tl.load(SI + 256 + ch)
        b = _turn(b, idx, cb, sb, False)
        c = _turn(c, idx, cc, sc, False)
        d = _turn(d, idx, cd, sd, False)
        p0 = (c - a) * .5
        p = _component(p0, a, c, a, K, K, 10, 16, False, False)
        q = _component((b - d) * .5, a, b, a, K, K, 10, 32, False, False)
        r = _component(((b + d) - (a + c)) * .5 + (p0 - p), a, d, a, K, K, 10, 32, False, False)
        mid = a + p + r
        b = _turn(mid + q, idx, cb, sb, True)
        c = _turn(a + 2. * p, idx, cc, sc, True)
        d = _turn(mid - q, idx, cd, sd, True)
    else:
        w = tl.load(W + head * 128 + ch)
        p = _component(b - a, a, b, w, K, K, 6, 16, False, False)
        q = _component(d - a, a, d, w, K, K, 6, 8, False, False)
        mid = a + p + q
        r = _component(c - mid, mid, c, w, K, K, 6, 16, False, False)
        b = a + p
        c = mid + r
        d = a + q
    # The anchor is never written. Q and V may share K's backing storage.
    tl.store(ptr + SN, b)
    tl.store(ptr + (COLS + 1) * SN, c)
    tl.store(ptr + COLS * SN, d)


def reconstruct(k, query, rows, cols, tables):
    _, n, heads, _ = k.shape
    weights = None
    if tables is None:
        count = (n + 15) // 16
        weights = k.new_empty((heads, 128), dtype=torch.float32)
        _power[(heads, 4)](query, weights, heads, *query.stride()[1:3], count,
                           triton.next_power_of_2(count), num_warps=4)
    args = tables if tables is not None else (None, None, None)
    _tile[(heads * n // 4,)](k, weights, *args, *k.stride()[1:3], rows, cols,
                             tables is not None, num_warps=1, enable_fp_fusion=False)

"""Transient H3 Image keys. One warp per head and 2 x 2 target tile."""
import triton
import triton.language as tl

from .square_triton import _component, importance


@triton.jit
def _turn(x, idx, co, si, INV: tl.constexpr):
    other = tl.gather(x, idx, axis=0)
    rotated = x * co - other * si if INV else x * co + other * si
    return tl.where(si == 0., x, rotated)


@triton.jit
def _tile(K, W, CO, SI, IDX, SN, SH, count, COLS, P32: tl.constexpr):
    tile = tl.program_id(0)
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
    heads = k.shape[2]
    tiles = (rows // 2) * (cols // 2)
    weights = importance(query) if tables is None else None
    args = tables if tables is not None else (None, None, None)
    _tile[(heads * tiles,)](k, weights, *args, *k.stride()[1:3], tiles, cols,
                             tables is not None, num_warps=1, enable_fp_fusion=False)

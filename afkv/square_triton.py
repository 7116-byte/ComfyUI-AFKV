"""K32 and K20. One program per head and 2×2 block of the image."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .anchors_triton import _write, _read
from .affine_triton import _codes, _save_plane, _load_plane


@triton.jit
def _round(u, s, L: tl.constexpr, G: tl.constexpr):
    if L == 32:
        # LineQ20 has positive, normal FP16-derived steps. Correct the approximate
        # quotient before nearest-even rounding, especially at half-integers.
        inv = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
                                        args=[s], dtype=tl.float32, is_pure=True, pack=1)
        raw = u * inv[:, None]
        rem = tl.fma(-raw, s[:, None], u)
        x = libdevice.rint(tl.fma(rem, inv[:, None], raw))
    else:
        x = libdevice.rint(tl.div_rn(u, s[:, None] + tl.zeros((128 // G, G), tl.float32)))
    return tl.minimum(tl.maximum(x, -L), L - 1).to(tl.int32)


@triton.jit
def _index_step(index):
    return ((index << 6) + 0x1400).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _component(val, base, target, weights, buf, sc, B: tl.constexpr, G: tl.constexpr,
               SAVE: tl.constexpr, READ: tl.constexpr):
    L: tl.constexpr = 1 << (B - 1)
    N: tl.constexpr = 128 // G
    if READ:
        code = tl.reshape(_codes(buf, B, 1), (N, G)) - L
        scale = tl.load(sc + tl.arange(0, N))
        if B == 10:
            step = scale.to(tl.float32)
        else:
            step = _index_step(scale.to(tl.int32))
    else:
        u = tl.reshape(val, (N, G))
        hi = tl.max(u, 1)
        neg = -tl.min(u, 1)
        if B == 10:
            peak = tl.maximum(tl.maximum(hi, neg) / L, tl.div_rn(tl.minimum(hi, neg), tl.full((N,), L - 1, tl.float32)))
            scale = (tl.where(hi > neg, -1., 1.) * tl.maximum(peak, 5.960464477539063e-8)).to(tl.float16)
            step = scale.to(tl.float32)
        else:
            peak = tl.maximum(neg / L, tl.div_rn(hi, tl.full((N,), L - 1, tl.float32)))
            first = (peak.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.int32) - 0x1400) >> 6
            best = tl.full((N,), float("inf"), tl.float32)
            scale = tl.full((N,), 0, tl.int32)
            # Test the same nine step indices as LineQ20, including BF16 output rounding.
            for j in tl.static_range(9):
                index = tl.minimum(255, tl.maximum(first + (0 if j == 0 else -1 if j == 1 else j - 1), 0))
                s = _index_step(index)
                approx = tl.reshape(_round(u, s, L, G).to(tl.float32) * s[:, None], (128,))
                err = (base + approx).to(tl.bfloat16).to(tl.float32) - target
                loss = tl.sum(tl.reshape(weights * (err * err), (N, G)), 1)
                scale = tl.where(loss < best, index, scale)
                best = tl.minimum(loss, best)
            step = _index_step(scale)
        code = _round(u, step, L, G)
        if SAVE:
            tl.store(sc + tl.arange(0, N), scale)
            lower: tl.constexpr = B - 2
            codes = tl.reshape(code + L, (1, 128))
            _save_plane(buf, codes, lower, 1)
            _save_plane(buf + 16 * lower, codes >> lower, 2, 1)
    return tl.reshape(code.to(tl.float32) * step[:, None], (128,))


@triton.jit
def _kernel(X, W, A, P, S, HEAD, TAIL, NT, H, SB, SN, SH, TILES, COLS, B: tl.constexpr, SAVE: tl.constexpr,
            READ: tl.constexpr, WIDTH: tl.constexpr):
    i = tl.program_id(0)
    bh = i // TILES
    j = i % TILES
    d = tl.arange(0, 128)
    ptr = X + bh // H * SB + bh % H * SH + (j // (COLS // 2) * 2 * COLS + j % (COLS // 2) * 2) * SN + d
    code = P + i * (48 * B)
    sc = S + i * (16 if B == 10 else 32)
    if READ:
        if WIDTH == 176:
            a = _read(i, A, HEAD, TAIL, NT).to(tl.float32)
        elif WIDTH == 224:
            ap = A + i * 224
            u = _load_plane(ap, 8, 1) | (_load_plane(ap + 128, 4, 1) << 8) | (_load_plane(ap + 192, 2, 1) << 12)
            z = tl.reshape(u, (128,))
            mag = z & 8191
            raw = ((z & 8192) << 2) | tl.where(mag == 0, 0, mag + 10240)
            a = raw.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        else:
            a = tl.load(A + i * 128 + d).to(tl.float32)
        b = a
        c = a
        f = a
    else:
        orig = tl.load(ptr)
        a = orig.to(tl.float32)
        b = tl.load(ptr + SN).to(tl.float32)
        c = tl.load(ptr + (COLS + 1) * SN).to(tl.float32)
        f = tl.load(ptr + COLS * SN).to(tl.float32)
        if SAVE:
            if WIDTH == 176:
                _write(i, orig, A, HEAD, TAIL, NT)
            else:
                tl.store(A + i * 128 + d, orig)
    if B == 10:
        p0 = (c - a) * .5
        p = _component(p0, a, c, a, code, sc, B, 16, SAVE, READ)
        q = _component((b - f) * .5, a, b, a, code + 160, sc + 8, B, 32, SAVE, READ)
        r0 = ((b + f) - (a + c)) * .5 + (p0 - p)
        r = _component(r0, a, f, a, code + 320, sc + 12, B, 32, SAVE, READ)
        mid = a + p + r
        b = mid + q
        c = a + 2. * p
        f = mid - q
    else:
        if READ:
            w = a
        else:
            w = tl.load(W + bh * 128 + d)
        p = _component(b - a, a, b, w, code, sc, B, 16, SAVE, READ)
        q = _component(f - a, a, f, w, code + 96, sc + 8, B, 8, SAVE, READ)
        h = a + p + q
        r = _component(c - h, h, c, w, code + 192, sc + 24, B, 16, SAVE, READ)
        b = a + p
        c = h + r
        f = a + q
    if not SAVE:
        if READ:
            tl.store(ptr, a)
        tl.store(ptr + SN, b)
        tl.store(ptr + (COLS + 1) * SN, c)
        tl.store(ptr + COLS * SN, f)


@triton.jit
def _power(Q, W, H, SB, SL, SH, N, BLOCK: tl.constexpr):
    bh = tl.program_id(0)
    ch = tl.program_id(1) * 32 + tl.arange(0, 32)
    ptr = Q + bh // H * SB + bh % H * SH
    t = tl.arange(0, BLOCK)
    acc = tl.full((32,), 0., tl.float32)
    for start in range(0, N, BLOCK):
        sample = start + t
        x = tl.load(ptr + (sample * 16)[:, None] * SL + ch[None, :], sample[:, None] < N, 0.).to(tl.float32)
        acc += tl.sum(x * x, 0)
    tl.store(W + bh * 128 + ch, acc / N)


def importance(q):
    b, n, h, d = q.shape
    w = q.new_empty((b, h, d), dtype=torch.float32)
    samples = (n + 15) // 16
    block = min(1024, triton.next_power_of_2(samples))
    _power[(b * h, 4)](q, w, h, *q.stride()[:3], samples, block, num_warps=4)
    return w


def run(x, weights, buffers, bits, transient=False, decode=False, grid=(64, 64)):
    b, _, h, _ = x.shape
    width = buffers[0].shape[-1] if not transient and buffers[0].dtype == torch.uint8 else 0
    hdr, tail = buffers[3:5] if width == 176 else (None, None)
    nt = tail.numel() if tail is not None else 0
    rows, cols = grid
    tiles = (rows // 2) * (cols // 2)
    _kernel[(b * h * tiles,)](x, weights, *buffers[:3], hdr, tail if nt else buffers[0], nt,
                             h, *x.stride()[:3], tiles, cols, bits, not transient and not decode, decode,
                             width, num_warps=1, enable_fp_fusion=False)

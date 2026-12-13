"""Per-channel affine K. Bit planes have 8, 4, 2 or 1 bits per channel."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pair(x, SHIFT: tl.constexpr, G: tl.constexpr, D: tl.constexpr):
    a, b = tl.split(tl.reshape(x, (G, D // 2, 2)))
    return a | (b << SHIFT)


@triton.jit
def _save_plane(p, x, W: tl.constexpr, G: tl.constexpr):
    y = x & ((1 << W) - 1)
    if W < 8:
        y = _pair(y, W, G, 128)
    if W < 4:
        y = _pair(y, 2 * W, G, 64)
    if W == 1:
        y = _pair(y, 4, G, 32)
    tl.store(p + tl.arange(0, G)[:, None] * 16 * W + tl.arange(0, 16 * W)[None, :], y)


@triton.jit
def _load_plane(p, W: tl.constexpr, G: tl.constexpr):
    x = tl.load(p + tl.arange(0, G)[:, None] * 16 * W + tl.arange(0, 16 * W)[None, :]).to(tl.int32)
    if W < 8:
        x = tl.interleave(x & 15, x >> 4)
    if W < 4:
        x = tl.interleave(x & 3, x >> 2)
    if W == 1:
        x = tl.interleave(x & 1, x >> 1)
    return x


@triton.jit
def _codes(p, B: tl.constexpr, G: tl.constexpr):
    if B >= 8:
        z = _load_plane(p, 8, G)
    else:
        z = _load_plane(p, 4, G)
    if B & 2:
        z = z | (_load_plane(p + (B // 4 * 4) * G * 16, 2, G) << (B // 4 * 4))
    if B & 1:
        z = z | (_load_plane(p + (B - 1) * G * 16, 1, G) << (B - 1))
    return z


@triton.jit
def _compress(X, P, Par, H, N, SB, SN, SH, B: tl.constexpr, G: tl.constexpr,
              TRANSIENT: tl.constexpr):
    i = tl.program_id(0)
    a = i // (N // G)
    first = i % (N // G) * G
    d = tl.arange(0, 128)
    ptr = X + a // H * SB + a % H * SH + (first + tl.arange(0, G))[:, None] * SN + d[None, :]
    x = tl.load(ptr).to(tl.float32)
    lo = tl.min(x, 0)
    hi = tl.max(x, 0)
    step = tl.maximum((hi - lo) / ((1 << B) - 1), 5.960464477539063e-8).to(tl.float16).to(tl.float32)
    base = lo.to(tl.float16).to(tl.float32)
    code = libdevice.rint(tl.div_rn(x - base[None, :], step[None, :] + tl.zeros((G, 128), tl.float32)))
    z = tl.minimum(tl.maximum(code, 0.), (1 << B) - 1).to(tl.int32)
    if TRANSIENT:
        tl.store(ptr, z.to(tl.float32) * step[None, :] + base[None, :])
    else:
        tl.store(Par + i * 256 + d, base)
        tl.store(Par + i * 256 + 128 + d, step)
        p = P + i * (16 * G * B)
        if B >= 8:
            _save_plane(p, z, 8, G)
        else:
            _save_plane(p, z, 4, G)
        if B & 2:
            _save_plane(p + (B // 4 * 4) * G * 16, z >> (B // 4 * 4), 2, G)
        if B & 1:
            _save_plane(p + (B - 1) * G * 16, z >> (B - 1), 1, G)


@triton.jit
def _expand(P, Par, Y, H, N, SB, SN, SH, B: tl.constexpr, G: tl.constexpr):
    i = tl.program_id(0)
    a = i // (N // G)
    first = i % (N // G) * G
    d = tl.arange(0, 128)
    base = tl.load(Par + i * 256 + d).to(tl.float32)
    step = tl.load(Par + i * 256 + 128 + d).to(tl.float32)
    z = _codes(P + i * (16 * G * B), B, G)
    ptr = Y + a // H * SB + a % H * SH + (first + tl.arange(0, G))[:, None] * SN + d[None, :]
    tl.store(ptr, z.to(tl.float32) * step[None, :] + base[None, :])


def encode(x, p, meta, bits, group, transient=False):
    batch, n, heads, _ = x.shape
    _compress[(batch * heads * (n // group),)](
        x, p, meta, heads, n, *x.stride()[:3], bits, group, transient, num_warps=4)


def decode(p, meta, y, bits, group):
    batch, n, heads, _ = y.shape
    _expand[(batch * heads * (n // group),)](
        p, meta, y, heads, n, *y.stride()[:3], bits, group, num_warps=4)

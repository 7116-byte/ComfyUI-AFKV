"""H3 Image controls for Table 10. Never imported by the ComfyUI nodes.

Input tensors in reconstruct() are BF16 [1, 16384, heads, 128], image rows
only. Keep the experimental S20 step objective separate from K20's.
"""
import torch
import triton
import triton.language as tl

from afkv import h3, h3_triton
from afkv.codec_triton import encode_convrot_from_blhd_triton, decode_convrot_into_blhd_triton
from afkv.square_triton import _round


@triton.jit
def _sine_coeff(x, w, G: tl.constexpr):
    # Six-bit codes. Test the same step indices, with loss on the coefficient.
    rows: tl.constexpr = 128 // G
    u = tl.reshape(x, (rows, G))
    target = tl.maximum(-tl.min(u, 1) / 32, tl.div_rn(tl.max(u, 1), tl.full((rows,), 31, tl.float32)))
    first = (target.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.int32) - 0x1400) >> 6
    best = tl.full((rows,), float("inf"), tl.float32)
    choice = tl.full((rows,), 0, tl.int32)
    for j in tl.static_range(9):
        ix = tl.minimum(255, tl.maximum(first + (0 if j == 0 else -1 if j == 1 else j - 1), 0))
        step = ((ix << 6) + 0x1400).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        y = tl.reshape(_round(u, step, 32, G).to(tl.float32) * step[:, None], (128,))
        err = y - x
        loss = tl.sum(tl.reshape(w * (err * err), (rows, G)), 1)
        choice = tl.where(loss < best, ix, choice)
        best = tl.minimum(loss, best)
    step = ((choice << 6) + 0x1400).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    return tl.reshape(_round(u, step, 32, G).to(tl.float32) * step[:, None], (128,))


@triton.jit
def _sine_tile(K, W, SN, SH):
    i = tl.program_id(0)
    h = i // 4096
    tile = i % 4096
    d = tl.arange(0, 128)
    ptr = K + h * SH + ((tile // 64) * 256 + (tile % 64) * 2) * SN + d
    a = tl.load(ptr).to(tl.float32)
    b = tl.load(ptr + SN).to(tl.float32)
    c = tl.load(ptr + 129 * SN).to(tl.float32)
    f = tl.load(ptr + 128 * SN).to(tl.float32)
    w = tl.load(W + h * 128 + d)
    z = _sine_coeff((b + f) * .5 - a, w, 8)
    x = _sine_coeff((b + f) * .5 - c, w, 16)
    y = _sine_coeff((b - f) * .5, w, 16)
    mid = a + z
    tl.store(ptr + SN, mid + y)
    tl.store(ptr + 129 * SN, mid - x)
    tl.store(ptr + 128 * SN, mid - y)


def tables(mode, layout, freq, device):
    if mode not in ("Q20", "K32"):
        return None
    # Reuse P32 table generation. Q20 subtracts 3/4 of each offset.
    # Zero rotation gives the original K32 equations with identity tables.
    return h3.phase_tables(layout, h3.target(layout), freq * (1.5 if mode == "Q20" else 0.), device)


def reconstruct(mode, x, query, phase):
    if (x.shape != query.shape or x.shape != (1, 16384, x.shape[2], 128)
            or x.dtype != torch.bfloat16 or query.dtype != x.dtype
            or not x.is_cuda or x.device != query.device or x.stride(-1) != 1 or query.stride(-1) != 1):
        raise ValueError("Expected H3 4K BF16 image tensors in BLHD order")
    if mode == "INT8C":
        packed = encode_convrot_from_blhd_triton(x, 128, 128, "int8")
        decode_convrot_into_blhd_triton(packed, x)
    elif mode == "K32":
        if phase is None:
            raise ValueError("Expected H3 spatial layout")
        h3_triton.reconstruct(x, query, 128, 128, phase)
    elif mode in ("Q20", "S20"):
        heads = x.shape[2]
        w = x.new_empty((heads, 128), dtype=torch.float32)
        h3_triton._power[(heads, 4)](query, w, heads, *query.stride()[1:3], 1024, 1024, num_warps=4)
        if mode == "S20":
            _sine_tile[(heads*4096,)](x, w, *x.stride()[1:3], num_warps=1, enable_fp_fusion=False)
        else:
            if phase is None:
                raise ValueError("Expected H3 spatial layout")
            # Carry out the rotations in FP32 without rounding an intermediate matrix.
            _quarter_tile[(heads*4096,)](x, w, *phase, *x.stride()[1:3],
                                        num_warps=1, enable_fp_fusion=False)
    else:
        raise ValueError(mode)


@triton.jit
def _quarter_tile(K, W, CO, SI, IDX, SN, SH):
    i = tl.program_id(0)
    h = i // 4096
    tile = i % 4096
    d = tl.arange(0, 128)
    ptr = K + h * SH + ((tile // 64) * 256 + (tile % 64) * 2) * SN + d
    a = tl.load(ptr).to(tl.float32)
    b = tl.load(ptr + SN).to(tl.float32)
    c = tl.load(ptr + 129 * SN).to(tl.float32)
    f = tl.load(ptr + 128 * SN).to(tl.float32)
    idx = tl.load(IDX + d)
    cb, sb = tl.load(CO + 128 + d), tl.load(SI + 128 + d)
    cc, sc = tl.load(CO + 384 + d), tl.load(SI + 384 + d)
    cf, sf = tl.load(CO + 256 + d), tl.load(SI + 256 + d)
    b = h3_triton._turn(b, idx, cb, sb, False)
    c = h3_triton._turn(c, idx, cc, sc, False)
    f = h3_triton._turn(f, idx, cf, sf, False)
    w = tl.load(W + h * 128 + d)
    p = h3_triton._component(b-a, a, b, w, K, K, 6, 16, False, False)
    q = h3_triton._component(f-a, a, f, w, K, K, 6, 8, False, False)
    mid = a+p+q
    r = h3_triton._component(c-mid, mid, c, w, K, K, 6, 16, False, False)
    tl.store(ptr + SN, h3_triton._turn(a+p, idx, cb, sb, True))
    tl.store(ptr + 129 * SN, h3_triton._turn(mid+r, idx, cc, sc, True))
    tl.store(ptr + 128 * SN, h3_triton._turn(a+q, idx, cf, sf, True))

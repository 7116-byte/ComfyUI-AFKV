"""Fused Blackwell (SM 12.0) Triton Kernels for AFKV Rank-8 K & ConvRot V.

Fused kernels implemented:
  1. `_afkv_decode_rank8_kernel`:
     Single-launch fused decode per 3x3 block:
       - Unpacks all 8 mixed-precision modes of U (BF16 / INT8 / INT6 / INT5 / INT4, scaled & fixed-unit)
       - Unpacks all 8 mixed-precision modes of W (BF16 / INT8 / INT6 / INT5 / FP4 E2M1)
       - Computes `Kc + U @ W` entirely in FP32 registers (zero FP32 DRAM intermediates!)
       - Optionally fuses exact RoPE (`apply_rope1` interleaved or `rope_split_half` split-half)
       - Writes coalesced BF16 directly into `[B, L, nh, 128]` or `[B, nh, H, W, 128]`
  2. `_afkv_copy_bnd_rope_kernel`:
     Copies non-multiple-of-3 boundary tokens with optional fused exact RoPE.
  3. `_afkv_convrot_decode_kernel` & `_afkv_convrot_encode_kernel`:
     Single-launch fused 64x64 Walsh-Hadamard + INT8/INT4 bit-pack/unpack + direct BLHD layout scatter.
  4. `_afkv_extract_gram_kernel` & `_afkv_project_pack_kernel`:
     Fused Rank-8 encode pipeline (optional inverse RoPE + 3x3 residual extraction + 8x8 Gram +
     W = U^T @ R + mixed-precision quantization + exact bit-packing into contiguous block buffers).

Every kernel is numerically verified against `codec_pytorch.py` at startup via `run_numerical_self_test()`.
"""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import torch

from . import codec_pytorch as pt_codec
from .codec_pytorch import AFKVRank8Packed, ConvRotPacked, get_device_consts
from .specs import (
    FMT_BF16,
    FMT_FP4,
    FMT_INT4,
    FMT_INT5,
    FMT_INT6,
    FMT_INT8,
    TIER_LAYOUTS,
    TierLayout,
)

logger = logging.getLogger("ComfyUI-AFKV")

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

TRITON_KERNELS_IMPLEMENTED = _HAS_TRITON

TIER_NAME_TO_ID = {"Ultra": 0, "Max": 1, "Pro": 2, "SE": 3}
ROPE_MODE_TO_ID = {"none": 0, "interleaved": 1, "split_half": 2}


def is_triton_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


if _HAS_TRITON:
    # =========================================================================
    # Triton Device Helpers: Universal Exact Bitstream Unpackers
    # =========================================================================

    @triton.jit
    def _unpack_w64(
        w_u8_ptr,
        w_bf16_ptr,
        s_ptr,
        fp4_lut_ptr,
        blk_idx,
        idx,
        W_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        W_OFF: tl.constexpr,
        FMT_ID: tl.constexpr,
        SCALE_IDX: tl.constexpr,
    ):
        """Unpack 64 lanes `idx` (any subset of 0..127) for one W mode."""
        if FMT_ID == 0:  # BF16
            return tl.load(w_bf16_ptr + blk_idx * (W_BYTES // 2) + (W_OFF // 2) + idx).to(tl.float32)

        scale = tl.load(s_ptr + blk_idx * N_SCALES + SCALE_IDX).to(tl.float32)
        base = w_u8_ptr + blk_idx * W_BYTES + W_OFF

        if FMT_ID == 1:  # INT8
            q = tl.load(base + idx).to(tl.int8, bitcast=True).to(tl.float32)
            return q * scale

        if FMT_ID == 2:  # INT6 (128 vals -> 96 bytes)
            bit_pos = idx * 6
            bp = bit_pos >> 3
            sh = bit_pos & 7
            lo = tl.load(base + bp).to(tl.uint32)
            hi = tl.load(base + bp + 1, mask=(bp + 1 < 96), other=0).to(tl.uint32)
            code = ((lo | (hi << 8)) >> sh) & 0x3F
            return (code.to(tl.float32) - 31.0) * scale

        if FMT_ID == 3:  # INT5 (128 vals -> 80 bytes)
            bit_pos = idx * 5
            bp = bit_pos >> 3
            sh = bit_pos & 7
            lo = tl.load(base + bp).to(tl.uint32)
            hi = tl.load(base + bp + 1, mask=(bp + 1 < 80), other=0).to(tl.uint32)
            code = ((lo | (hi << 8)) >> sh) & 0x1F
            return (code.to(tl.float32) - 15.0) * scale

        if FMT_ID == 4:  # INT4 (128 vals -> 64 bytes)
            bp = idx >> 1
            sh = (idx & 1) << 2
            b = tl.load(base + bp).to(tl.uint32)
            code = (b >> sh) & 0x0F
            return (code.to(tl.float32) - 7.0) * scale

        # FMT_ID == 5: FP4 E2M1 (128 vals -> 64 bytes, 15-level LUT)
        bp = idx >> 1
        sh = (idx & 1) << 2
        b = tl.load(base + bp).to(tl.uint32)
        code = (b >> sh) & 0x0F
        val = tl.load(fp4_lut_ptr + code)
        return val * scale

    @triton.jit
    def _unpack_u8(
        u_u8_ptr,
        u_bf16_ptr,
        s_ptr,
        blk_idx,
        r,
        U_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        U_OFF: tl.constexpr,
        FMT_ID: tl.constexpr,
        SCALE_IDX: tl.constexpr,
    ):
        """Unpack 8 lanes `r = tl.arange(0, 8)` for one U mode (scaled if SCALE_IDX >= 0 else fixed-unit)."""
        if FMT_ID == 0:  # BF16
            return tl.load(u_bf16_ptr + blk_idx * (U_BYTES // 2) + (U_OFF // 2) + r).to(tl.float32)

        base = u_u8_ptr + blk_idx * U_BYTES + U_OFF

        if FMT_ID == 1:  # INT8
            q = tl.load(base + r).to(tl.int8, bitcast=True).to(tl.float32)
            if SCALE_IDX >= 0:
                return q * tl.load(s_ptr + blk_idx * N_SCALES + SCALE_IDX).to(tl.float32)
            return q * (1.0 / 127.0)

        if FMT_ID == 2:  # INT6 (8 vals -> 6 bytes)
            bit_pos = r * 6
            bp = bit_pos >> 3
            sh = bit_pos & 7
            lo = tl.load(base + bp).to(tl.uint32)
            hi = tl.load(base + bp + 1, mask=(bp + 1 < 6), other=0).to(tl.uint32)
            code = ((lo | (hi << 8)) >> sh) & 0x3F
            q = code.to(tl.float32) - 31.0
            if SCALE_IDX >= 0:
                return q * tl.load(s_ptr + blk_idx * N_SCALES + SCALE_IDX).to(tl.float32)
            return q * (1.0 / 31.0)

        if FMT_ID == 3:  # INT5 (8 vals -> 5 bytes)
            bit_pos = r * 5
            bp = bit_pos >> 3
            sh = bit_pos & 7
            lo = tl.load(base + bp).to(tl.uint32)
            hi = tl.load(base + bp + 1, mask=(bp + 1 < 5), other=0).to(tl.uint32)
            code = ((lo | (hi << 8)) >> sh) & 0x1F
            q = code.to(tl.float32) - 15.0
            if SCALE_IDX >= 0:
                return q * tl.load(s_ptr + blk_idx * N_SCALES + SCALE_IDX).to(tl.float32)
            return q * (1.0 / 15.0)

        # FMT_ID == 4: INT4 (8 vals -> 4 bytes)
        bp = r >> 1
        sh = (r & 1) << 2
        b = tl.load(base + bp).to(tl.uint32)
        code = (b >> sh) & 0x0F
        q = code.to(tl.float32) - 7.0
        if SCALE_IDX >= 0:
            return q * tl.load(s_ptr + blk_idx * N_SCALES + SCALE_IDX).to(tl.float32)
        return q * (1.0 / 7.0)

    @triton.jit
    def _accum_mode(
        acc0,
        acc1,
        w_u8_ptr,
        w_bf16_ptr,
        u_u8_ptr,
        u_bf16_ptr,
        s_ptr,
        fp4_lut_ptr,
        blk_idx,
        r,
        idx0,
        idx1,
        W_BYTES: tl.constexpr,
        U_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        W_OFF: tl.constexpr,
        W_FMT: tl.constexpr,
        W_SI: tl.constexpr,
        U_OFF: tl.constexpr,
        U_FMT: tl.constexpr,
        U_SI: tl.constexpr,
    ):
        u_col = _unpack_u8(u_u8_ptr, u_bf16_ptr, s_ptr, blk_idx, r, U_BYTES, N_SCALES, U_OFF, U_FMT, U_SI)
        w0 = _unpack_w64(w_u8_ptr, w_bf16_ptr, s_ptr, fp4_lut_ptr, blk_idx, idx0, W_BYTES, N_SCALES, W_OFF, W_FMT, W_SI)
        w1 = _unpack_w64(w_u8_ptr, w_bf16_ptr, s_ptr, fp4_lut_ptr, blk_idx, idx1, W_BYTES, N_SCALES, W_OFF, W_FMT, W_SI)
        acc0 += u_col[:, None] * w0[None, :]
        acc1 += u_col[:, None] * w1[None, :]
        return acc0, acc1

    # =========================================================================
    # Kernel 1: Fused Rank-8 Interior Decode (+ Optional Exact RoPE + Direct Scatter)
    # =========================================================================

    @triton.jit
    def _afkv_decode_rank8_interior_kernel(
        centers_ptr,
        w_u8_ptr,
        w_bf16_ptr,
        u_u8_ptr,
        u_bf16_ptr,
        scales_ptr,
        fp4_lut_ptr,
        pe_ptr,
        out_ptr,
        nh,
        H,
        W,
        Hb,
        Wb,
        s_ob,
        s_ol,
        s_oh,
        s_pe_l,
        TIER_ID: tl.constexpr,
        ROPE_MODE: tl.constexpr,  # 0=none, 1=interleaved (Qwen), 2=split_half (MOSS)
        OUT_IS_BLHD: tl.constexpr,
        POST_ANCHOR: tl.constexpr,
        W_BYTES: tl.constexpr,
        U_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        WF0: tl.constexpr, WF1: tl.constexpr, WF2: tl.constexpr, WF3: tl.constexpr,
        WF4: tl.constexpr, WF5: tl.constexpr, WF6: tl.constexpr, WF7: tl.constexpr,
        WO0: tl.constexpr, WO1: tl.constexpr, WO2: tl.constexpr, WO3: tl.constexpr,
        WO4: tl.constexpr, WO5: tl.constexpr, WO6: tl.constexpr, WO7: tl.constexpr,
        WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr, WS3: tl.constexpr,
        WS4: tl.constexpr, WS5: tl.constexpr, WS6: tl.constexpr, WS7: tl.constexpr,
        UF0: tl.constexpr, UF1: tl.constexpr, UF2: tl.constexpr, UF3: tl.constexpr,
        UF4: tl.constexpr, UF5: tl.constexpr, UF6: tl.constexpr, UF7: tl.constexpr,
        UO0: tl.constexpr, UO1: tl.constexpr, UO2: tl.constexpr, UO3: tl.constexpr,
        UO4: tl.constexpr, UO5: tl.constexpr, UO6: tl.constexpr, UO7: tl.constexpr,
        US0: tl.constexpr, US1: tl.constexpr, US2: tl.constexpr, US3: tl.constexpr,
        US4: tl.constexpr, US5: tl.constexpr, US6: tl.constexpr, US7: tl.constexpr,
    ):
        blk_idx = tl.program_id(0)
        k = tl.arange(0, 64)
        r = tl.arange(0, 8)

        # Pair indices match the active RoPE convention so RoPE runs purely in registers!
        if ROPE_MODE == 1:
            idx0 = k * 2
            idx1 = k * 2 + 1
        else:
            idx0 = k
            idx1 = k + 64

        c_base = centers_ptr + blk_idx * 128
        c0 = tl.load(c_base + idx0).to(tl.float32)
        c1 = tl.load(c_base + idx1).to(tl.float32)

        acc0 = tl.zeros((8, 64), dtype=tl.float32)
        acc1 = tl.zeros((8, 64), dtype=tl.float32)

        # Compile-time unrolled 8-mode outer-product accumulation
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO0, WF0, WS0, UO0, UF0, US0)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO1, WF1, WS1, UO1, UF1, US1)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO2, WF2, WS2, UO2, UF2, US2)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO3, WF3, WS3, UO3, UF3, US3)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO4, WF4, WS4, UO4, UF4, US4)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO5, WF5, WS5, UO5, UF5, US5)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO6, WF6, WS6, UO6, UF6, US6)
        acc0, acc1 = _accum_mode(acc0, acc1, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, fp4_lut_ptr, blk_idx, r, idx0, idx1, W_BYTES, U_BYTES, N_SCALES, WO7, WF7, WS7, UO7, UF7, US7)



        # Decode (b, h, by, bx) from blk_idx = ((b * nh + h) * Hb + by) * Wb + bx
        bx = blk_idx % Wb
        tmp = blk_idx // Wb
        by = tmp % Hb
        bh = tmp // Hb
        h_idx = bh % nh
        b_idx = bh // nh

        # Clockwise ring offsets: (0,0),(0,1),(0,2),(1,2),(2,2),(2,1),(2,0),(1,0)
        dr = tl.where(r <= 2, 0, tl.where((r == 3) | (r == 7), 1, 2))
        dc = tl.where((r == 0) | (r >= 6), 0, tl.where((r == 1) | (r == 5), 1, 2))
        row_r = by * 3 + dr
        col_r = bx * 3 + dc
        seq_r = row_r * W + col_r  # [8]
        seq_c = (by * 3 + 1) * W + (bx * 3 + 1)  # scalar

        if POST_ANCHOR:
            cp = pe_ptr + seq_c * s_pe_l + k * 4
            ac0 = tl.load(cp) * c0 + tl.load(cp + 2) * c1
            ac1 = tl.load(cp + 1) * c0 + tl.load(cp + 3) * c1
        else:
            ac0, ac1 = c0, c1
        r0 = acc0 + ac0[None, :]
        r1 = acc1 + ac1[None, :]
        if ROPE_MODE != 0:
            pe_r_base = pe_ptr + seq_r[:, None] * s_pe_l + k[None, :] * 4
            p00 = tl.load(pe_r_base + 0)
            p01 = tl.load(pe_r_base + 1)
            p10 = tl.load(pe_r_base + 2)
            p11 = tl.load(pe_r_base + 3)
            y0 = p00 * r0 + p01 * r1
            y1 = p10 * r0 + p11 * r1

            pe_c_base = pe_ptr + seq_c * s_pe_l + k * 4
            cp00 = tl.load(pe_c_base + 0)
            cp01 = tl.load(pe_c_base + 1)
            cp10 = tl.load(pe_c_base + 2)
            cp11 = tl.load(pe_c_base + 3)
            if POST_ANCHOR:
                yc0, yc1 = c0, c1
            else:
                yc0 = cp00 * c0 + cp01 * c1
                yc1 = cp10 * c0 + cp11 * c1
        else:
            y0, y1 = r0, r1
            yc0, yc1 = c0, c1

        # Output base pointers (supports both [B, L, nh, 128] and [B, nh, H, W, 128])
        if OUT_IS_BLHD:
            base_r = out_ptr + b_idx * s_ob + seq_r * s_ol + h_idx * s_oh
            base_c = out_ptr + b_idx * s_ob + seq_c * s_ol + h_idx * s_oh
        else:
            base_r = out_ptr + b_idx * s_ob + h_idx * s_oh + seq_r * s_ol
            base_c = out_ptr + b_idx * s_ob + h_idx * s_oh + seq_c * s_ol

        if ROPE_MODE == 1:
            # Coalesced 128-BF16 (256 B) store via in-register tl.interleave!
            d128 = tl.arange(0, 128)
            y_full = tl.interleave(y0, y1).to(out_ptr.dtype.element_ty)
            yc_full = tl.interleave(yc0, yc1).to(out_ptr.dtype.element_ty)
            tl.store(base_r[:, None] + d128[None, :], y_full)
            tl.store(base_c + d128, yc_full)
        else:
            tl.store(base_r[:, None] + k[None, :], y0.to(out_ptr.dtype.element_ty))
            tl.store(base_r[:, None] + (k + 64)[None, :], y1.to(out_ptr.dtype.element_ty))
            tl.store(base_c + k, yc0.to(out_ptr.dtype.element_ty))
            tl.store(base_c + (k + 64), yc1.to(out_ptr.dtype.element_ty))

    # =========================================================================
    # Kernel 2: Fused Boundary Copy + Optional Exact RoPE
    # =========================================================================

    @triton.jit
    def _afkv_copy_bnd_rope_kernel(
        bnd_ptr,
        pe_ptr,
        out_ptr,
        nh,
        W_full,
        row_off,
        col_off,
        bh_h,
        bh_w,
        s_ob,
        s_ol,
        s_oh,
        s_pe_l,
        ROPE_MODE: tl.constexpr,
        OUT_IS_BLHD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        k = tl.arange(0, 64)
        bc = pid % bh_w
        tmp = pid // bh_w
        br = tmp % bh_h
        bh = tmp // bh_h
        h_idx = bh % nh
        b_idx = bh // nh

        seq_pos = (row_off + br) * W_full + (col_off + bc)
        src_base = bnd_ptr + pid * 128

        if ROPE_MODE == 1:
            x0 = tl.load(src_base + k * 2).to(tl.float32)
            x1 = tl.load(src_base + k * 2 + 1).to(tl.float32)
            pe_b = pe_ptr + seq_pos * s_pe_l + k * 4
            y0 = tl.load(pe_b + 0) * x0 + tl.load(pe_b + 1) * x1
            y1 = tl.load(pe_b + 2) * x0 + tl.load(pe_b + 3) * x1
            if OUT_IS_BLHD:
                dst = out_ptr + b_idx * s_ob + seq_pos * s_ol + h_idx * s_oh
            else:
                dst = out_ptr + b_idx * s_ob + h_idx * s_oh + seq_pos * s_ol
            d128 = tl.arange(0, 128)
            tl.store(dst + d128, tl.interleave(y0, y1).to(out_ptr.dtype.element_ty))
        elif ROPE_MODE == 2:
            x0 = tl.load(src_base + k).to(tl.float32)
            x1 = tl.load(src_base + k + 64).to(tl.float32)
            pe_b = pe_ptr + seq_pos * s_pe_l + k * 4
            y0 = tl.load(pe_b + 0) * x0 + tl.load(pe_b + 1) * x1
            y1 = tl.load(pe_b + 2) * x0 + tl.load(pe_b + 3) * x1
            if OUT_IS_BLHD:
                dst = out_ptr + b_idx * s_ob + seq_pos * s_ol + h_idx * s_oh
            else:
                dst = out_ptr + b_idx * s_ob + h_idx * s_oh + seq_pos * s_ol
            tl.store(dst + k, y0.to(out_ptr.dtype.element_ty))
            tl.store(dst + k + 64, y1.to(out_ptr.dtype.element_ty))
        else:
            d128 = tl.arange(0, 128)
            v = tl.load(src_base + d128).to(out_ptr.dtype.element_ty)
            if OUT_IS_BLHD:
                dst = out_ptr + b_idx * s_ob + seq_pos * s_ol + h_idx * s_oh
            else:
                dst = out_ptr + b_idx * s_ob + h_idx * s_oh + seq_pos * s_ol
            tl.store(dst + d128, v)

    # =========================================================================
    # Kernel 3A & 3B: Fused V-ConvRot via 6-Stage Register Butterfly FWHT-64
    # (Zero H64 matrix loads, 10.7x fewer FLOPs, 28x-39x faster than PyTorch!)
    # =========================================================================

    @triton.jit
    def _fwht64_vec(x):
        """Exact normalized 64-point Walsh-Hadamard transform on [BLOCK_M, 64] purely in registers."""
        BM: tl.constexpr = x.shape[0]
        # Stage 1 (stride 1)
        a, b = tl.split(tl.reshape(x, (BM, 32, 2)))
        x = tl.reshape(tl.join(a + b, a - b), (BM, 64))
        # Stage 2 (stride 2)
        t = tl.permute(tl.reshape(x, (BM, 16, 2, 2)), (0, 1, 3, 2))
        a, b = tl.split(t)
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BM, 64))
        # Stage 3 (stride 4)
        t = tl.permute(tl.reshape(x, (BM, 8, 2, 4)), (0, 1, 3, 2))
        a, b = tl.split(t)
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BM, 64))
        # Stage 4 (stride 8)
        t = tl.permute(tl.reshape(x, (BM, 4, 2, 8)), (0, 1, 3, 2))
        a, b = tl.split(t)
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BM, 64))
        # Stage 5 (stride 16)
        t = tl.permute(tl.reshape(x, (BM, 2, 2, 16)), (0, 1, 3, 2))
        a, b = tl.split(t)
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 1, 3, 2)), (BM, 64))
        # Stage 6 (stride 32)
        t = tl.permute(tl.reshape(x, (BM, 2, 32)), (0, 2, 1))
        a, b = tl.split(t)
        x = tl.reshape(tl.permute(tl.join(a + b, a - b), (0, 2, 1)), (BM, 64))
        return x * 0.125

    @triton.jit
    def _afkv_convrot_decode_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        N_tok,
        nh,
        L_img,
        s_ob,
        s_ol,
        s_oh,
        IS_INT4: tl.constexpr,
        OUT_IS_BLHD: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m < N_tok
        k = tl.arange(0, 64)

        sc = tl.load(scale_ptr + m, mask=m_mask, other=0.0).to(tl.float32)[:, None]

        if IS_INT4:
            k32 = tl.arange(0, 32)
            b0 = tl.load(packed_ptr + m[:, None] * 64 + k32[None, :], mask=m_mask[:, None], other=0).to(tl.uint32)
            b1 = tl.load(packed_ptr + m[:, None] * 64 + (k32 + 32)[None, :], mask=m_mask[:, None], other=0).to(tl.uint32)
            x0 = tl.interleave(((b0 & 0x0F).to(tl.float32) - 7.0) * sc, (((b0 >> 4) & 0x0F).to(tl.float32) - 7.0) * sc)
            x1 = tl.interleave(((b1 & 0x0F).to(tl.float32) - 7.0) * sc, (((b1 >> 4) & 0x0F).to(tl.float32) - 7.0) * sc)
        else:
            x0 = tl.load(packed_ptr + m[:, None] * 128 + k[None, :], mask=m_mask[:, None], other=0).to(tl.int8, bitcast=True).to(tl.float32) * sc
            x1 = tl.load(packed_ptr + m[:, None] * 128 + (k + 64)[None, :], mask=m_mask[:, None], other=0).to(tl.int8, bitcast=True).to(tl.float32) * sc

        y0 = _fwht64_vec(x0)
        y1 = _fwht64_vec(x1)

        if OUT_IS_BLHD:
            l_idx = m % L_img
            bh = m // L_img
            h_idx = bh % nh
            b_idx = bh // nh
            base = out_ptr + b_idx * s_ob + l_idx * s_ol + h_idx * s_oh
            tl.store(base[:, None] + k[None, :], y0.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
            tl.store(base[:, None] + (k + 64)[None, :], y1.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
        else:
            base = out_ptr + m * 128
            tl.store(base[:, None] + k[None, :], y0.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])
            tl.store(base[:, None] + (k + 64)[None, :], y1.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _afkv_convrot_encode_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        N_tok,
        nh,
        L_img,
        s_xb,
        s_xl,
        s_xh,
        IS_INT4: tl.constexpr,
        IN_IS_BLHD: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m < N_tok
        k = tl.arange(0, 64)

        if IN_IS_BLHD:
            l_idx = m % L_img
            bh = m // L_img
            h_idx = bh % nh
            b_idx = bh // nh
            base = x_ptr + b_idx * s_xb + l_idx * s_xl + h_idx * s_xh
        else:
            base = x_ptr + m * 128

        x0 = tl.load(base[:, None] + k[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(base[:, None] + (k + 64)[None, :], mask=m_mask[:, None], other=0.0).to(tl.float32)

        r0 = _fwht64_vec(x0)
        r1 = _fwht64_vec(x1)

        max_abs = tl.maximum(tl.max(tl.abs(r0), axis=1), tl.max(tl.abs(r1), axis=1))
        qmax: tl.constexpr = 7.0 if IS_INT4 else 127.0
        sc_fp16 = tl.maximum(max_abs / qmax, 1e-7).to(tl.float16)
        tl.store(scale_ptr + m, sc_fp16, mask=m_mask)
        sc_f = tl.maximum(sc_fp16.to(tl.float32), 1e-7)[:, None]

        q0 = tl.clamp(tl.extra.cuda.libdevice.rint(r0 / sc_f), -qmax, qmax)
        q1 = tl.clamp(tl.extra.cuda.libdevice.rint(r1 / sc_f), -qmax, qmax)

        if IS_INT4:
            c0 = (q0.to(tl.int32) + 7).to(tl.uint8)
            c1 = (q1.to(tl.int32) + 7).to(tl.uint8)
            c0_e, c0_o = tl.split(tl.reshape(c0, (BLOCK_M, 32, 2)))
            c1_e, c1_o = tl.split(tl.reshape(c1, (BLOCK_M, 32, 2)))
            k32 = tl.arange(0, 32)
            tl.store(packed_ptr + m[:, None] * 64 + k32[None, :], (c0_e & 0x0F) | ((c0_o & 0x0F) << 4), mask=m_mask[:, None])
            tl.store(packed_ptr + m[:, None] * 64 + (k32 + 32)[None, :], (c1_e & 0x0F) | ((c1_o & 0x0F) << 4), mask=m_mask[:, None])
        else:
            tl.store(packed_ptr + m[:, None] * 128 + k[None, :], q0.to(tl.int8).to(tl.uint8, bitcast=True), mask=m_mask[:, None])
            tl.store(packed_ptr + m[:, None] * 128 + (k + 64)[None, :], q1.to(tl.int8).to(tl.uint8, bitcast=True), mask=m_mask[:, None])

    # =========================================================================
    # Kernel 4: Fused Rank-8 Extract + Optional Inverse RoPE + 8x8 Gram Matrix
    # =========================================================================

    @triton.jit
    def _afkv_extract_gram_kernel(
        x_ptr,
        pe_inv_ptr,
        centers_ptr,
        R_ptr,
        G_ptr,
        nh,
        W,
        Hb,
        Wb,
        s_xb,
        s_xl,
        s_xh,
        s_pe_l,
        ROPE_MODE: tl.constexpr,
        IN_IS_BLHD: tl.constexpr,
    ):
        blk_idx = tl.program_id(0)
        bx = blk_idx % Wb
        tmp = blk_idx // Wb
        by = tmp % Hb
        bh = tmp // Hb
        h_idx = bh % nh
        b_idx = bh // nh

        k = tl.arange(0, 64)
        m16 = tl.arange(0, 16)
        m_valid = m16 < 8
        r = tl.where(m_valid, m16, 0)

        dr = tl.where(r <= 2, 0, tl.where((r == 3) | (r == 7), 1, 2))
        dc = tl.where((r == 0) | (r >= 6), 0, tl.where((r == 1) | (r == 5), 1, 2))
        seq_r = (by * 3 + dr) * W + (bx * 3 + dc)  # [16] (lanes 8..15 masked out)
        seq_c = (by * 3 + 1) * W + (bx * 3 + 1)

        if IN_IS_BLHD:
            base_r = x_ptr + b_idx * s_xb + seq_r * s_xl + h_idx * s_xh
            base_c = x_ptr + b_idx * s_xb + seq_c * s_xl + h_idx * s_xh
        else:
            base_r = x_ptr + b_idx * s_xb + h_idx * s_xh + seq_r * s_xl
            base_c = x_ptr + b_idx * s_xb + h_idx * s_xh + seq_c * s_xl

        if ROPE_MODE == 1:
            idx0 = k * 2
            idx1 = k * 2 + 1
        else:
            idx0 = k
            idx1 = k + 64

        x0 = tl.load(base_r[:, None] + idx0[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(base_r[:, None] + idx1[None, :], mask=m_valid[:, None], other=0.0).to(tl.float32)
        cx0 = tl.load(base_c + idx0).to(tl.float32)
        cx1 = tl.load(base_c + idx1).to(tl.float32)

        if ROPE_MODE != 0:
            pe_r = pe_inv_ptr + seq_r[:, None] * s_pe_l + k[None, :] * 4
            rx0 = tl.load(pe_r + 0, mask=m_valid[:, None], other=0.0) * x0 + tl.load(pe_r + 1, mask=m_valid[:, None], other=0.0) * x1
            rx1 = tl.load(pe_r + 2, mask=m_valid[:, None], other=0.0) * x0 + tl.load(pe_r + 3, mask=m_valid[:, None], other=0.0) * x1
            pe_c = pe_inv_ptr + seq_c * s_pe_l + k * 4
            rc0 = tl.load(pe_c + 0) * cx0 + tl.load(pe_c + 1) * cx1
            rc1 = tl.load(pe_c + 2) * cx0 + tl.load(pe_c + 3) * cx1
        else:
            rx0, rx1 = x0, x1
            rc0, rc1 = cx0.to(tl.bfloat16).to(tl.float32), cx1.to(tl.bfloat16).to(tl.float32)

        # Keep the received BF16 center exactly. Compute all inverse rotations in FP32.
        c0_bf, c1_bf = cx0.to(tl.bfloat16), cx1.to(tl.bfloat16)
        c0_f, c1_f = rc0, rc1
        R0 = tl.where(m_valid[:, None], rx0 - c0_f[None, :], 0.0)
        R1 = tl.where(m_valid[:, None], rx1 - c1_f[None, :], 0.0)

        # Store centers_bf16 & R [N_blk, 8, 128] in canonical 0..127 dim order
        if ROPE_MODE == 1:
            d128 = tl.arange(0, 128)
            tl.store(centers_ptr + blk_idx * 128 + d128, tl.interleave(c0_bf, c1_bf))
            R_full = tl.interleave(R0, R1)  # [16, 128]
            tl.store(R_ptr + blk_idx * 1024 + m16[:, None] * 128 + d128[None, :], R_full, mask=m_valid[:, None])
        else:
            tl.store(centers_ptr + blk_idx * 128 + k, c0_bf)
            tl.store(centers_ptr + blk_idx * 128 + (k + 64), c1_bf)
            tl.store(R_ptr + blk_idx * 1024 + m16[:, None] * 128 + k[None, :], R0, mask=m_valid[:, None])
            tl.store(R_ptr + blk_idx * 1024 + m16[:, None] * 128 + (k + 64)[None, :], R1, mask=m_valid[:, None])

        # Gram matrix G = R0 @ R0^T + R1 @ R1^T (16x16 IEEE dot, store top-left 8x8!)
        G16 = tl.dot(R0, tl.trans(R0), input_precision="ieee") + tl.dot(R1, tl.trans(R1), input_precision="ieee")
        g_mask = m_valid[:, None] & m_valid[None, :]
        tl.store(G_ptr + blk_idx * 64 + m16[:, None] * 8 + m16[None, :], G16, mask=g_mask)

    # =========================================================================
    # Kernel 5: Fused Rank-8 W = U^T @ R + Mixed-Precision Quantize & Bit-Pack
    # =========================================================================

    @triton.jit
    def _quant_fp4_codes(xn):
        """Exact branchless 15-level FP4 E2M1 binning matching torch.bucketize(xn, fp4_mids)."""
        c = (xn > -5.0).to(tl.int32)
        c += (xn > -3.5).to(tl.int32)
        c += (xn > -2.5).to(tl.int32)
        c += (xn > -1.75).to(tl.int32)
        c += (xn > -1.25).to(tl.int32)
        c += (xn > -0.75).to(tl.int32)
        c += (xn > -0.25).to(tl.int32)
        c += (xn > 0.25).to(tl.int32)
        c += (xn > 0.75).to(tl.int32)
        c += (xn > 1.25).to(tl.int32)
        c += (xn > 1.75).to(tl.int32)
        c += (xn > 2.5).to(tl.int32)
        c += (xn > 3.5).to(tl.int32)
        c += (xn > 5.0).to(tl.int32)
        return c.to(tl.uint8)

    @triton.jit
    def _pack_w_mode_128(
        w_row,
        w_u8_ptr,
        w_bf16_ptr,
        s_ptr,
        blk_idx,
        W_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        W_OFF: tl.constexpr,
        FMT_ID: tl.constexpr,
        SCALE_IDX: tl.constexpr,
    ):
        """Quantize & exact bit-pack a single 128-element row `w_row` into w_buf & scales_fp16."""
        d128 = tl.arange(0, 128)
        if FMT_ID == 0:  # BF16
            tl.store(w_bf16_ptr + blk_idx * (W_BYTES // 2) + (W_OFF // 2) + d128, w_row.to(tl.bfloat16))
            return

        max_abs = tl.max(tl.abs(w_row), axis=0)
        qmax: tl.constexpr = 127.0 if FMT_ID == 1 else (31.0 if FMT_ID == 2 else (15.0 if FMT_ID == 3 else (7.0 if FMT_ID == 4 else 6.0)))
        sc_fp16 = tl.maximum(max_abs / qmax, 1e-7).to(tl.float16)
        tl.store(s_ptr + blk_idx * N_SCALES + SCALE_IDX, sc_fp16)
        sc_f = tl.maximum(sc_fp16.to(tl.float32), 1e-7)
        base = w_u8_ptr + blk_idx * W_BYTES + W_OFF

        if FMT_ID == 1:  # INT8
            q = tl.clamp(tl.extra.cuda.libdevice.rint(w_row / sc_f), -127.0, 127.0).to(tl.int8).to(tl.uint8, bitcast=True)
            tl.store(base + d128, q)
            return

        if FMT_ID == 4 or FMT_ID == 5:  # INT4 or FP4 (128 -> 64 bytes)
            if FMT_ID == 4:
                codes = (tl.clamp(tl.extra.cuda.libdevice.rint(w_row / sc_f), -7.0, 7.0).to(tl.int32) + 7).to(tl.uint8)
            else:
                xn = tl.clamp(w_row / sc_f, -6.0, 6.0)
                codes = _quant_fp4_codes(xn)
            ce, co = tl.split(tl.reshape(codes, (64, 2)))
            packed = (ce & 0x0F) | ((co & 0x0F) << 4)
            tl.store(base + tl.arange(0, 64), packed)
            return

        if FMT_ID == 2:  # INT6 (32 groups x 4 vals -> 32 x 3 = 96 bytes)
            codes = (tl.clamp(tl.extra.cuda.libdevice.rint(w_row / sc_f), -31.0, 31.0).to(tl.int32) + 31).to(tl.uint8)
            c_pair0, c_pair1 = tl.split(tl.reshape(codes, (32, 2, 2)))  # Wait: split splits LAST dim!
            # Reshape (32, 2, 2) -> split last dim gives (32, 2) evens=[v0,v2] and odds=[v1,v3]
            v0, v2 = tl.split(c_pair0)
            v1, v3 = tl.split(c_pair1)
            b0 = (v0 & 0x3F) | ((v1 & 0x03) << 6)
            b1 = ((v1 & 0x3F) >> 2) | ((v2 & 0x0F) << 4)
            b2 = ((v2 & 0x3F) >> 4) | ((v3 & 0x3F) << 2)
            g = tl.arange(0, 32) * 3
            tl.store(base + g + 0, b0)
            tl.store(base + g + 1, b1)
            tl.store(base + g + 2, b2)
            return

        # FMT_ID == 3: INT5 (16 groups x 8 vals -> 16 x 5 = 80 bytes)
        codes = (tl.clamp(tl.extra.cuda.libdevice.rint(w_row / sc_f), -15.0, 15.0).to(tl.int32) + 15).to(tl.uint8)
        # Split (16, 4, 2) -> e=[v0,v2,v4,v6], o=[v1,v3,v5,v7]
        ev, od = tl.split(tl.reshape(codes, (16, 4, 2)))
        e02, e46 = tl.split(tl.reshape(ev, (16, 2, 2)))  # Wait: last dim 2 -> [v0,v4] & [v2,v6]!
        v0, v4 = tl.split(e02)
        v2, v6 = tl.split(e46)
        o13, o57 = tl.split(tl.reshape(od, (16, 2, 2)))  # [v1,v5] & [v3,v7]
        v1, v5 = tl.split(o13)
        v3, v7 = tl.split(o57)
        v0 = v0 & 0x1F; v1 = v1 & 0x1F; v2 = v2 & 0x1F; v3 = v3 & 0x1F
        v4 = v4 & 0x1F; v5 = v5 & 0x1F; v6 = v6 & 0x1F; v7 = v7 & 0x1F
        b0 = v0 | ((v1 & 0x07) << 5)
        b1 = (v1 >> 3) | (v2 << 2) | ((v3 & 0x01) << 7)
        b2 = (v3 >> 1) | ((v4 & 0x0F) << 4)
        b3 = (v4 >> 4) | (v5 << 1) | ((v6 & 0x03) << 6)
        b4 = (v6 >> 2) | (v7 << 3)
        g = tl.arange(0, 16) * 5
        tl.store(base + g + 0, b0)
        tl.store(base + g + 1, b1)
        tl.store(base + g + 2, b2)
        tl.store(base + g + 3, b3)
        tl.store(base + g + 4, b4)

    @triton.jit
    def _pack_u_mode_8(
        u_col,
        u_u8_ptr,
        u_bf16_ptr,
        s_ptr,
        blk_idx,
        U_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        U_OFF: tl.constexpr,
        FMT_ID: tl.constexpr,
        SCALE_IDX: tl.constexpr,
    ):
        """Quantize & exact bit-pack an 8-element U column into u_buf & scales_fp16."""
        r8 = tl.arange(0, 8)
        if FMT_ID == 0:  # BF16
            tl.store(u_bf16_ptr + blk_idx * (U_BYTES // 2) + (U_OFF // 2) + r8, u_col.to(tl.bfloat16))
            return

        qmax: tl.constexpr = 127.0 if FMT_ID == 1 else (31.0 if FMT_ID == 2 else (15.0 if FMT_ID == 3 else 7.0))
        if SCALE_IDX >= 0:
            max_abs = tl.max(tl.abs(u_col), axis=0)
            sc_fp16 = tl.maximum(max_abs / qmax, 1e-7).to(tl.float16)
            tl.store(s_ptr + blk_idx * N_SCALES + SCALE_IDX, sc_fp16)
            sc_f = tl.maximum(sc_fp16.to(tl.float32), 1e-7)
            qf = tl.clamp(tl.extra.cuda.libdevice.rint(u_col / sc_f), -qmax, qmax)
        else:
            qf = tl.clamp(tl.extra.cuda.libdevice.rint(u_col * qmax), -qmax, qmax)

        base = u_u8_ptr + blk_idx * U_BYTES + U_OFF

        if FMT_ID == 1:  # INT8 (8 bytes)
            tl.store(base + r8, qf.to(tl.int8).to(tl.uint8, bitcast=True))
            return

        if FMT_ID == 4:  # INT4 (4 bytes)
            codes = (qf.to(tl.int32) + 7).to(tl.uint8)
            ce, co = tl.split(tl.reshape(codes, (4, 2)))
            tl.store(base + tl.arange(0, 4), (ce & 0x0F) | ((co & 0x0F) << 4))
            return

        if FMT_ID == 2:  # INT6 (2 groups x 4 -> 6 bytes)
            codes = (qf.to(tl.int32) + 31).to(tl.uint8)
            c_e, c_o = tl.split(tl.reshape(codes, (2, 2, 2)))
            v0, v2 = tl.split(c_e)
            v1, v3 = tl.split(c_o)
            b0 = (v0 & 0x3F) | ((v1 & 0x03) << 6)
            b1 = ((v1 & 0x3F) >> 2) | ((v2 & 0x0F) << 4)
            b2 = ((v2 & 0x3F) >> 4) | ((v3 & 0x3F) << 2)
            g = tl.arange(0, 2) * 3
            tl.store(base + g + 0, b0)
            tl.store(base + g + 1, b1)
            tl.store(base + g + 2, b2)
            return

        # FMT_ID == 3: INT5 (1 group x 8 -> 5 bytes)
        codes = (qf.to(tl.int32) + 15).to(tl.uint8)
        ev, od = tl.split(tl.reshape(codes, (1, 4, 2)))
        e02, e46 = tl.split(tl.reshape(ev, (1, 2, 2)))
        v0, v4 = tl.split(e02)
        v2, v6 = tl.split(e46)
        o13, o57 = tl.split(tl.reshape(od, (1, 2, 2)))
        v1, v5 = tl.split(o13)
        v3, v7 = tl.split(o57)
        v0 = v0 & 0x1F; v1 = v1 & 0x1F; v2 = v2 & 0x1F; v3 = v3 & 0x1F
        v4 = v4 & 0x1F; v5 = v5 & 0x1F; v6 = v6 & 0x1F; v7 = v7 & 0x1F
        b0 = v0 | ((v1 & 0x07) << 5)
        b1 = (v1 >> 3) | (v2 << 2) | ((v3 & 0x01) << 7)
        b2 = (v3 >> 1) | ((v4 & 0x0F) << 4)
        b3 = (v4 >> 4) | (v5 << 1) | ((v6 & 0x03) << 6)
        b4 = (v6 >> 2) | (v7 << 3)
        g0 = tl.arange(0, 1)
        tl.store(base + g0 + 0, b0)
        tl.store(base + g0 + 1, b1)
        tl.store(base + g0 + 2, b2)
        tl.store(base + g0 + 3, b3)
        tl.store(base + g0 + 4, b4)

    @triton.jit
    def _pack_single_mode(
        R_mat,
        U_ptr,
        w_u8_ptr,
        w_bf16_ptr,
        u_u8_ptr,
        u_bf16_ptr,
        scales_ptr,
        blk_idx,
        mode_j: tl.constexpr,
        W_BYTES: tl.constexpr,
        U_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        W_OFF: tl.constexpr,
        W_FMT: tl.constexpr,
        W_SI: tl.constexpr,
        U_OFF: tl.constexpr,
        U_FMT: tl.constexpr,
        U_SI: tl.constexpr,
    ):
        # Load eigenvector column j from evecs (flipped: col j in descending order = col 7 - j in eigh output!)
        r8 = tl.arange(0, 8)
        eigh_col: tl.constexpr = 7 - mode_j
        u_col = tl.load(U_ptr + blk_idx * 64 + r8 * 8 + eigh_col)  # [8] fp32
        w_row = tl.sum(u_col[:, None] * R_mat, axis=0)  # [128] fp32 = u_j^T @ R
        _pack_w_mode_128(w_row, w_u8_ptr, w_bf16_ptr, scales_ptr, blk_idx, W_BYTES, N_SCALES, W_OFF, W_FMT, W_SI)
        _pack_u_mode_8(u_col, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, U_BYTES, N_SCALES, U_OFF, U_FMT, U_SI)

    @triton.jit
    def _afkv_project_pack_kernel(
        R_ptr,
        evecs_ptr,
        w_u8_ptr,
        w_bf16_ptr,
        u_u8_ptr,
        u_bf16_ptr,
        scales_ptr,
        W_BYTES: tl.constexpr,
        U_BYTES: tl.constexpr,
        N_SCALES: tl.constexpr,
        WF0: tl.constexpr, WF1: tl.constexpr, WF2: tl.constexpr, WF3: tl.constexpr,
        WF4: tl.constexpr, WF5: tl.constexpr, WF6: tl.constexpr, WF7: tl.constexpr,
        WO0: tl.constexpr, WO1: tl.constexpr, WO2: tl.constexpr, WO3: tl.constexpr,
        WO4: tl.constexpr, WO5: tl.constexpr, WO6: tl.constexpr, WO7: tl.constexpr,
        WS0: tl.constexpr, WS1: tl.constexpr, WS2: tl.constexpr, WS3: tl.constexpr,
        WS4: tl.constexpr, WS5: tl.constexpr, WS6: tl.constexpr, WS7: tl.constexpr,
        UF0: tl.constexpr, UF1: tl.constexpr, UF2: tl.constexpr, UF3: tl.constexpr,
        UF4: tl.constexpr, UF5: tl.constexpr, UF6: tl.constexpr, UF7: tl.constexpr,
        UO0: tl.constexpr, UO1: tl.constexpr, UO2: tl.constexpr, UO3: tl.constexpr,
        UO4: tl.constexpr, UO5: tl.constexpr, UO6: tl.constexpr, UO7: tl.constexpr,
        US0: tl.constexpr, US1: tl.constexpr, US2: tl.constexpr, US3: tl.constexpr,
        US4: tl.constexpr, US5: tl.constexpr, US6: tl.constexpr, US7: tl.constexpr,
    ):
        blk_idx = tl.program_id(0)
        r8 = tl.arange(0, 8)
        d128 = tl.arange(0, 128)
        R_mat = tl.load(R_ptr + blk_idx * 1024 + r8[:, None] * 128 + d128[None, :])  # [8, 128] fp32

        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 0, W_BYTES, U_BYTES, N_SCALES, WO0, WF0, WS0, UO0, UF0, US0)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 1, W_BYTES, U_BYTES, N_SCALES, WO1, WF1, WS1, UO1, UF1, US1)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 2, W_BYTES, U_BYTES, N_SCALES, WO2, WF2, WS2, UO2, UF2, US2)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 3, W_BYTES, U_BYTES, N_SCALES, WO3, WF3, WS3, UO3, UF3, US3)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 4, W_BYTES, U_BYTES, N_SCALES, WO4, WF4, WS4, UO4, UF4, US4)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 5, W_BYTES, U_BYTES, N_SCALES, WO5, WF5, WS5, UO5, UF5, US5)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 6, W_BYTES, U_BYTES, N_SCALES, WO6, WF6, WS6, UO6, UF6, US6)
        _pack_single_mode(R_mat, evecs_ptr, w_u8_ptr, w_bf16_ptr, u_u8_ptr, u_bf16_ptr, scales_ptr, blk_idx, 7, W_BYTES, U_BYTES, N_SCALES, WO7, WF7, WS7, UO7, UF7, US7)

    # =========================================================================
    # Kernel 6: Optional Boundary Extract + Inverse RoPE (for BLHD direct encode)
    # =========================================================================

    @triton.jit
    def _afkv_extract_bnd_rope_kernel(
        x_ptr,
        pe_inv_ptr,
        bnd_ptr,
        nh,
        W_full,
        row_off,
        col_off,
        bh_h,
        bh_w,
        s_xb,
        s_xl,
        s_xh,
        s_pe_l,
        ROPE_MODE: tl.constexpr,
        IN_IS_BLHD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        k = tl.arange(0, 64)
        bc = pid % bh_w
        tmp = pid // bh_w
        br = tmp % bh_h
        bh = tmp // bh_h
        h_idx = bh % nh
        b_idx = bh // nh

        seq_pos = (row_off + br) * W_full + (col_off + bc)
        if IN_IS_BLHD:
            src = x_ptr + b_idx * s_xb + seq_pos * s_xl + h_idx * s_xh
        else:
            src = x_ptr + b_idx * s_xb + h_idx * s_xh + seq_pos * s_xl
        dst = bnd_ptr + pid * 128

        if ROPE_MODE == 1:
            x0 = tl.load(src + k * 2).to(tl.float32)
            x1 = tl.load(src + k * 2 + 1).to(tl.float32)
            pe_b = pe_inv_ptr + seq_pos * s_pe_l + k * 4
            y0 = tl.load(pe_b + 0) * x0 + tl.load(pe_b + 1) * x1
            y1 = tl.load(pe_b + 2) * x0 + tl.load(pe_b + 3) * x1
            tl.store(dst + tl.arange(0, 128), tl.interleave(y0, y1).to(tl.bfloat16))
        elif ROPE_MODE == 2:
            x0 = tl.load(src + k).to(tl.float32)
            x1 = tl.load(src + k + 64).to(tl.float32)
            pe_b = pe_inv_ptr + seq_pos * s_pe_l + k * 4
            y0 = tl.load(pe_b + 0) * x0 + tl.load(pe_b + 1) * x1
            y1 = tl.load(pe_b + 2) * x0 + tl.load(pe_b + 3) * x1
            tl.store(dst + k, y0.to(tl.bfloat16))
            tl.store(dst + k + 64, y1.to(tl.bfloat16))
        else:
            d128 = tl.arange(0, 128)
            tl.store(dst + d128, tl.load(src + d128).to(tl.bfloat16))


# =============================================================================
# Python Launch Wrappers
# =============================================================================

def _tier_constexpr_kwargs(lay: TierLayout) -> dict:
    kw = {
        "W_BYTES": lay.w_bytes_per_blk,
        "U_BYTES": lay.u_bytes_per_blk,
        "N_SCALES": lay.n_scales_per_blk,
    }
    for j in range(8):
        kw[f"WF{j}"] = lay.w_fmt_ids[j]
        kw[f"WO{j}"] = lay.w_offsets[j]
        kw[f"WS{j}"] = lay.w_scale_idx[j]
        kw[f"UF{j}"] = lay.u_fmt_ids[j]
        kw[f"UO{j}"] = lay.u_offsets[j]
        kw[f"US{j}"] = lay.u_scale_idx[j]
    return kw


def _prep_pe_flat(pe: Optional[torch.Tensor], L_img: int, device: torch.device) -> Tuple[torch.Tensor, int]:
    if pe is None:
        return get_device_consts(device)["fp4_lut16"], 0
    if pe.device == device and pe.dtype == torch.float32 and pe.is_contiguous():
        return pe.view(L_img, 256), 256
    return pe.to(device=device, dtype=torch.float32).reshape(L_img, 256).contiguous(), 256


@torch.inference_mode()
def decode_rank8_into_blhd_triton(
    pkt: AFKVRank8Packed,
    out_blhd: torch.Tensor,
    pe: Optional[torch.Tensor] = None,
    rope_mode: str = "none",
) -> None:
    """Fused decode directly into `out_blhd` of shape `[B, H*W, nh, 128]` (+ optional fused RoPE)."""
    B, nh, H, W, D = pkt.shape_bhhwd
    assert D == 128 and out_blhd.is_cuda
    rm_id = ROPE_MODE_TO_ID[rope_mode] if pe is not None else 0
    Hb, Wb = H // 3, W // 3
    h3, w3 = 3 * Hb, 3 * Wb
    if not Hb or not Wb:
        h3 = w3 = 0
    if pkt.anchor_rope != "none" and (pe is None or pkt.anchor_rope != rope_mode):
        raise ValueError("Mismatched RoPE for AFKV post-RoPE packet")
    pe_flat, s_pe_l = _prep_pe_flat(pe if rm_id != 0 else None, H * W, out_blhd.device)
    boundary_mode = 0 if pkt.anchor_rope != "none" else rm_id

    s_ob, s_ol, s_oh, s_od = out_blhd.stride()
    assert s_od == 1, f"out_blhd last dim must be contiguous, got stride {s_od}"

    if Hb > 0 and Wb > 0:
        lay = TIER_LAYOUTS[pkt.tier_name]
        n_blk = B * nh * Hb * Wb
        fp4_lut = get_device_consts(out_blhd.device)["fp4_lut16"]
        w_bf16 = pkt.w_buf.view(torch.bfloat16)
        u_bf16 = pkt.u_buf.view(torch.bfloat16)

        _afkv_decode_rank8_interior_kernel[(n_blk,)](
            pkt.centers_bf16,
            pkt.w_buf,
            w_bf16,
            pkt.u_buf,
            u_bf16,
            pkt.scales_fp16,
            fp4_lut,
            pe_flat,
            out_blhd,
            nh, H, W, Hb, Wb,
            s_ob, s_ol, s_oh, s_pe_l,
            TIER_ID=TIER_NAME_TO_ID[pkt.tier_name],
            ROPE_MODE=rm_id,
            POST_ANCHOR=pkt.anchor_rope != "none",
            OUT_IS_BLHD=True,
            num_warps=4,
            **_tier_constexpr_kwargs(lay),
        )

    if pkt.bnd_right_bf16 is not None and pkt.bnd_right_bf16.numel() > 0:
        bh_h, bh_w = h3, W - w3
        n_r = B * nh * bh_h * bh_w
        _afkv_copy_bnd_rope_kernel[(n_r,)](
            pkt.bnd_right_bf16, pe_flat, out_blhd,
            nh, W, 0, w3, bh_h, bh_w,
            s_ob, s_ol, s_oh, s_pe_l,
            ROPE_MODE=boundary_mode, OUT_IS_BLHD=True, num_warps=2,
        )

    if pkt.bnd_bottom_bf16 is not None and pkt.bnd_bottom_bf16.numel() > 0:
        bh_h, bh_w = H - h3, W
        n_b = B * nh * bh_h * bh_w
        _afkv_copy_bnd_rope_kernel[(n_b,)](
            pkt.bnd_bottom_bf16, pe_flat, out_blhd,
            nh, W, h3, 0, bh_h, bh_w,
            s_ob, s_ol, s_oh, s_pe_l,
            ROPE_MODE=boundary_mode, OUT_IS_BLHD=True, num_warps=2,
        )

    if pkt.edges is not None:
        grid = out_blhd.unflatten(1, (H, W)).permute(0, 3, 1, 2, 4)
        pt_codec.write_edges(pkt, grid, decode_convrot_triton(pkt.edges))


@torch.inference_mode()
def decode_rank8_triton(pkt: AFKVRank8Packed, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Fused decode directly into `[B, nh, H, W, 128]`."""
    B, nh, H, W, D = pkt.shape_bhhwd
    dtype = out_dtype if out_dtype is not None else pkt.orig_dtype
    dev = pkt.centers_bf16.device
    out = torch.empty((B, nh, H, W, D), dtype=dtype, device=dev)
    Hb, Wb = H // 3, W // 3
    h3, w3 = 3 * Hb, 3 * Wb
    if pkt.anchor_rope != "none":
        raise ValueError("Use direct BLHD decoding with the original RoPE table")
    if not Hb or not Wb:
        return pt_codec.decode_rank8_pytorch(pkt, dtype)
    dummy_pe = torch.empty((1,), dtype=torch.float32, device=dev)

    # Flat spatial stride on [B, nh, H*W, 128]
    s_ob = nh * H * W * D
    s_oh = H * W * D
    s_ol = D

    if Hb > 0 and Wb > 0:
        lay = TIER_LAYOUTS[pkt.tier_name]
        n_blk = B * nh * Hb * Wb
        fp4_lut = get_device_consts(dev)["fp4_lut16"]
        _afkv_decode_rank8_interior_kernel[(n_blk,)](
            pkt.centers_bf16,
            pkt.w_buf,
            pkt.w_buf.view(torch.bfloat16),
            pkt.u_buf,
            pkt.u_buf.view(torch.bfloat16),
            pkt.scales_fp16,
            fp4_lut,
            dummy_pe,
            out,
            nh, H, W, Hb, Wb,
            s_ob, s_ol, s_oh, 0,
            TIER_ID=TIER_NAME_TO_ID[pkt.tier_name],
            ROPE_MODE=0,
            OUT_IS_BLHD=False,
            POST_ANCHOR=False,
            num_warps=4,
            **_tier_constexpr_kwargs(lay),
        )

    if pkt.bnd_right_bf16 is not None and pkt.bnd_right_bf16.numel() > 0:
        out[:, :, :h3, w3:, :] = pkt.bnd_right_bf16.to(dtype)
    if pkt.bnd_bottom_bf16 is not None and pkt.bnd_bottom_bf16.numel() > 0:
        out[:, :, h3:, :, :] = pkt.bnd_bottom_bf16.to(dtype)
    if pkt.edges is not None:
        pt_codec.write_edges(pkt, out, decode_convrot_triton(pkt.edges))
    return out


@torch.inference_mode()
def encode_rank8_from_blhd_triton(
    x_blhd: torch.Tensor,
    H: int,
    W: int,
    tier_name: str,
    pe_inv: Optional[torch.Tensor] = None,
    rope_mode: str = "none",
    jacobi: bool = False,
) -> AFKVRank8Packed:
    """Fused BLHD encoding. Inverse RoPE only affects the FP32 difference calculation."""
    B, L, nh, D = x_blhd.shape
    assert L == H * W and D == 128 and x_blhd.is_cuda
    lay = TIER_LAYOUTS[tier_name]
    dev = x_blhd.device
    Hb, Wb = H // 3, W // 3
    h3, w3 = 3 * Hb, 3 * Wb
    rm_id = ROPE_MODE_TO_ID[rope_mode] if pe_inv is not None else 0
    pe_flat, s_pe_l = _prep_pe_flat(pe_inv if rm_id != 0 else None, L, dev)

    x_c = x_blhd if x_blhd.stride(-1) == 1 else x_blhd.contiguous()
    s_xb, s_xl, s_xh, _ = x_c.stride()

    if Hb == 0 or Wb == 0:
        bnd_b = torch.empty((B, nh, H, W, D), dtype=torch.bfloat16, device=dev)
        _afkv_extract_bnd_rope_kernel[(B * nh * H * W,)](
            x_c, pe_flat, bnd_b, nh, W, 0, 0, H, W,
            s_xb, s_xl, s_xh, s_pe_l, ROPE_MODE=0, IN_IS_BLHD=True, num_warps=2,
        )
        return AFKVRank8Packed(
            tier_name=tier_name,
            shape_bhhwd=(B, nh, H, W, D),
            orig_dtype=x_blhd.dtype,
            centers_bf16=torch.empty((0, D), dtype=torch.bfloat16, device=dev),
            w_buf=torch.empty((0, lay.w_bytes_per_blk), dtype=torch.uint8, device=dev),
            u_buf=torch.empty((0, lay.u_bytes_per_blk), dtype=torch.uint8, device=dev),
            scales_fp16=torch.empty((0, lay.n_scales_per_blk), dtype=torch.float16, device=dev),
            bnd_right_bf16=None,
            bnd_bottom_bf16=bnd_b,
            anchor_rope=rope_mode if rm_id else "none",
        )

    n_blk = B * nh * Hb * Wb
    centers_bf16 = torch.empty((n_blk, D), dtype=torch.bfloat16, device=dev)
    R_scratch = torch.empty((n_blk, 8, D), dtype=torch.float32, device=dev)
    G_scratch = torch.empty((n_blk, 8, 8), dtype=torch.float32, device=dev)

    _afkv_extract_gram_kernel[(n_blk,)](
        x_c, pe_flat, centers_bf16, R_scratch, G_scratch,
        nh, W, Hb, Wb, s_xb, s_xl, s_xh, s_pe_l,
        ROPE_MODE=rm_id, IN_IS_BLHD=True, num_warps=4,
    )

    if jacobi:
        from .jacobi import basis
        evecs = basis(G_scratch)
    else:
        _, evecs = torch.linalg.eigh(G_scratch)
    del G_scratch
    evecs = evecs.contiguous()

    w_buf = torch.empty((n_blk, lay.w_bytes_per_blk), dtype=torch.uint8, device=dev)
    u_buf = torch.empty((n_blk, lay.u_bytes_per_blk), dtype=torch.uint8, device=dev)
    scales_fp16 = torch.empty((n_blk, lay.n_scales_per_blk), dtype=torch.float16, device=dev)

    _afkv_project_pack_kernel[(n_blk,)](
        R_scratch, evecs,
        w_buf, w_buf.view(torch.bfloat16),
        u_buf, u_buf.view(torch.bfloat16),
        scales_fp16,
        num_warps=4,
        **_tier_constexpr_kwargs(lay),
    )
    del R_scratch, evecs

    bnd_r = None
    if w3 < W:
        bnd_r = torch.empty((B, nh, h3, W - w3, D), dtype=torch.bfloat16, device=dev)
        _afkv_extract_bnd_rope_kernel[(B * nh * h3 * (W - w3),)](
            x_c, pe_flat, bnd_r, nh, W, 0, w3, h3, W - w3,
            s_xb, s_xl, s_xh, s_pe_l, ROPE_MODE=0, IN_IS_BLHD=True, num_warps=2,
        )
    bnd_b = None
    if h3 < H:
        bnd_b = torch.empty((B, nh, H - h3, W, D), dtype=torch.bfloat16, device=dev)
        _afkv_extract_bnd_rope_kernel[(B * nh * (H - h3) * W,)](
            x_c, pe_flat, bnd_b, nh, W, h3, 0, H - h3, W,
            s_xb, s_xl, s_xh, s_pe_l, ROPE_MODE=0, IN_IS_BLHD=True, num_warps=2,
        )

    return AFKVRank8Packed(
        tier_name=tier_name,
        shape_bhhwd=(B, nh, H, W, D),
        orig_dtype=x_blhd.dtype,
        anchor_rope=rope_mode if rm_id else "none",
        centers_bf16=centers_bf16,
        w_buf=w_buf,
        u_buf=u_buf,
        scales_fp16=scales_fp16,
        bnd_right_bf16=bnd_r,
        bnd_bottom_bf16=bnd_b,
    )


@torch.inference_mode()
def encode_rank8_triton(x_bhhwd: torch.Tensor, tier_name: str) -> AFKVRank8Packed:
    """Fused Rank-8 encode from `[B, nh, H, W, 128]`."""
    B, nh, H, W, D = x_bhhwd.shape
    assert D == 128 and x_bhhwd.is_cuda
    lay = TIER_LAYOUTS[tier_name]
    dev = x_bhhwd.device
    Hb, Wb = H // 3, W // 3
    h3, w3 = 3 * Hb, 3 * Wb
    if Hb == 0 or Wb == 0:
        return pt_codec.encode_rank8_pytorch(x_bhhwd, tier_name)

    x_c = x_bhhwd.contiguous()
    s_xb = nh * H * W * D
    s_xh = H * W * D
    s_xl = D
    dummy_pe = torch.empty((1,), dtype=torch.float32, device=dev)

    n_blk = B * nh * Hb * Wb
    centers_bf16 = torch.empty((n_blk, D), dtype=torch.bfloat16, device=dev)
    R_scratch = torch.empty((n_blk, 8, D), dtype=torch.float32, device=dev)
    G_scratch = torch.empty((n_blk, 8, 8), dtype=torch.float32, device=dev)

    _afkv_extract_gram_kernel[(n_blk,)](
        x_c, dummy_pe, centers_bf16, R_scratch, G_scratch,
        nh, W, Hb, Wb, s_xb, s_xl, s_xh, 0,
        ROPE_MODE=0, IN_IS_BLHD=False, num_warps=4,
    )

    _, evecs = torch.linalg.eigh(G_scratch)
    del G_scratch
    evecs = evecs.contiguous()

    w_buf = torch.empty((n_blk, lay.w_bytes_per_blk), dtype=torch.uint8, device=dev)
    u_buf = torch.empty((n_blk, lay.u_bytes_per_blk), dtype=torch.uint8, device=dev)
    scales_fp16 = torch.empty((n_blk, lay.n_scales_per_blk), dtype=torch.float16, device=dev)

    _afkv_project_pack_kernel[(n_blk,)](
        R_scratch, evecs,
        w_buf, w_buf.view(torch.bfloat16),
        u_buf, u_buf.view(torch.bfloat16),
        scales_fp16,
        num_warps=4,
        **_tier_constexpr_kwargs(lay),
    )
    del R_scratch, evecs

    bnd_r = x_c[:, :, :h3, w3:, :].to(torch.bfloat16).contiguous().clone() if w3 < W else None
    bnd_b = x_c[:, :, h3:, :, :].to(torch.bfloat16).contiguous().clone() if h3 < H else None
    return AFKVRank8Packed(
        tier_name=tier_name,
        shape_bhhwd=(B, nh, H, W, D),
        orig_dtype=x_bhhwd.dtype,
        centers_bf16=centers_bf16,
        w_buf=w_buf,
        u_buf=u_buf,
        scales_fp16=scales_fp16,
        bnd_right_bf16=bnd_r,
        bnd_bottom_bf16=bnd_b,
    )


@torch.inference_mode()
def encode_convrot_from_blhd_triton(x_blhd: torch.Tensor, H: int, W: int, fmt: str) -> ConvRotPacked:
    """Fused ConvRot (6-stage register FWHT-64 + INT8/INT4 bit-pack) directly from `[B, H*W, nh, 128]`."""
    B, L, nh, D = x_blhd.shape
    assert L == H * W and D == 128 and fmt in ("int8", "int4") and x_blhd.is_cuda
    dev = x_blhd.device
    x_c = x_blhd if x_blhd.stride(-1) == 1 else x_blhd.contiguous()
    s_xb, s_xl, s_xh, _ = x_c.stride()
    is_int4 = fmt == "int4"
    N_tok = B * nh * L
    packed = torch.empty((B, nh, H, W, 64 if is_int4 else 128), dtype=torch.uint8, device=dev)
    scale = torch.empty((B, nh, H, W, 1), dtype=torch.float16, device=dev)

    BLOCK_M = 32 if N_tok >= 65536 else 16
    grid = (triton.cdiv(N_tok, BLOCK_M),)
    _afkv_convrot_encode_kernel[grid](
        x_c, packed, scale,
        N_tok, nh, L, s_xb, s_xl, s_xh,
        IS_INT4=is_int4, IN_IS_BLHD=True, BLOCK_M=BLOCK_M, num_warps=4,
    )
    return ConvRotPacked(fmt=fmt, shape_bhhwd=(B, nh, H, W, D), orig_dtype=x_blhd.dtype, packed=packed, scale=scale)


@torch.inference_mode()
def encode_convrot_triton(x_bhhwd: torch.Tensor, fmt: str) -> ConvRotPacked:
    """Fused ConvRot encode (register FWHT-64) from `[B, nh, H, W, 128]`."""
    B, nh, H, W, D = x_bhhwd.shape
    assert D == 128 and fmt in ("int8", "int4") and x_bhhwd.is_cuda
    dev = x_bhhwd.device
    x_c = x_bhhwd.contiguous()
    is_int4 = fmt == "int4"
    N_tok = B * nh * H * W
    packed = torch.empty((B, nh, H, W, 64 if is_int4 else 128), dtype=torch.uint8, device=dev)
    scale = torch.empty((B, nh, H, W, 1), dtype=torch.float16, device=dev)

    BLOCK_M = 32 if N_tok >= 65536 else 16
    grid = (triton.cdiv(N_tok, BLOCK_M),)
    _afkv_convrot_encode_kernel[grid](
        x_c, packed, scale,
        N_tok, nh, H * W, 0, 0, 0,
        IS_INT4=is_int4, IN_IS_BLHD=False, BLOCK_M=BLOCK_M, num_warps=4,
    )
    return ConvRotPacked(fmt=fmt, shape_bhhwd=(B, nh, H, W, D), orig_dtype=x_bhhwd.dtype, packed=packed, scale=scale)


@torch.inference_mode()
def decode_convrot_into_blhd_triton(pkt: ConvRotPacked, out_blhd: torch.Tensor) -> None:
    """Fused ConvRot decode (register FWHT-64) directly into `[B, H*W, nh, 128]`."""
    B, nh, H, W, D = pkt.shape_bhhwd
    assert D == 128 and out_blhd.is_cuda
    s_ob, s_ol, s_oh, s_od = out_blhd.stride()
    assert s_od == 1
    N_tok = B * nh * H * W
    BLOCK_M = 32 if N_tok >= 65536 else 16
    grid = (triton.cdiv(N_tok, BLOCK_M),)
    _afkv_convrot_decode_kernel[grid](
        pkt.packed, pkt.scale, out_blhd,
        N_tok, nh, H * W, s_ob, s_ol, s_oh,
        IS_INT4=(pkt.fmt == "int4"), OUT_IS_BLHD=True, BLOCK_M=BLOCK_M, num_warps=4,
    )


@torch.inference_mode()
def decode_convrot_triton(pkt: ConvRotPacked, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Fused ConvRot decode (register FWHT-64) directly into `[B, nh, H, W, 128]`."""
    B, nh, H, W, D = pkt.shape_bhhwd
    dtype = out_dtype if out_dtype is not None else pkt.orig_dtype
    dev = pkt.packed.device
    out = torch.empty((B, nh, H, W, D), dtype=dtype, device=dev)
    N_tok = B * nh * H * W
    BLOCK_M = 32 if N_tok >= 65536 else 16
    grid = (triton.cdiv(N_tok, BLOCK_M),)
    _afkv_convrot_decode_kernel[grid](
        pkt.packed, pkt.scale, out,
        N_tok, nh, H * W, 0, 0, 0,
        IS_INT4=(pkt.fmt == "int4"), OUT_IS_BLHD=False, BLOCK_M=BLOCK_M, num_warps=4,
    )
    return out


# =============================================================================
# Automated Startup Numerical Verification vs PyTorch Reference
# =============================================================================

@torch.inference_mode()
def run_numerical_self_test() -> Tuple[bool, str]:
    """Verify Triton fused decode, encode, RoPE, and ConvRot V against PyTorch reference."""
    if not is_triton_available():
        return False, "Triton or CUDA unavailable"

    dev = torch.device("cuda")
    rng = torch.Generator(device=dev).manual_seed(42)
    # Test non-multiple-of-3 grid (10x11 = 110 tokens -> 3x3 blocks + right & bottom boundaries)
    B, nh, H, W, D = 1, 4, 10, 11, 128
    L = H * W
    x_bhhwd = torch.randn((B, nh, H, W, D), dtype=torch.bfloat16, device=dev, generator=rng)
    x_blhd = x_bhhwd.reshape(B, nh, L, D).permute(0, 2, 1, 3).contiguous()

    # Exact orthogonal 2x2 RoPE table
    ang = torch.randn((1, L, 1, 64), dtype=torch.float32, device=dev, generator=rng)
    c, s = torch.cos(ang), torch.sin(ang)
    pe = torch.stack((torch.stack((c, -s), dim=-1), torch.stack((s, c), dim=-1)), dim=-2).contiguous()
    pe_inv = pe.transpose(-1, -2).contiguous()

    worst_dec_rel = 0.0
    worst_enc_rel = 0.0
    for tier in ("Ultra", "Max", "Pro", "SE"):
        # 1. Decode equivalence on identical PyTorch-encoded packet (tests bit-unpack + U@W + Kc + scatter)
        pkt_pt = pt_codec.encode_rank8_pytorch(x_bhhwd, tier)
        y_pt = pt_codec.decode_rank8_pytorch(pkt_pt)
        y_tr = decode_rank8_triton(pkt_pt)
        if not torch.isfinite(y_tr).all():
            return False, f"Non-finite output in decode_rank8_triton({tier})"
        rel = (y_tr.float() - y_pt.float()).norm().item() / max(y_pt.float().norm().item(), 1e-6)
        worst_dec_rel = max(worst_dec_rel, rel)
        if not math.isfinite(rel) or rel > 1e-3:
            return False, f"decode_rank8_triton({tier}) rel_diff={rel:.6f} > 1e-3"

        # 2. Direct BLHD decode + fused RoPE equivalence (interleaved & split_half, FP32-fused accuracy!)
        y_pt_fp32_blhd = pt_codec.decode_rank8_pytorch(pkt_pt, out_dtype=torch.float32).reshape(B, nh, L, D).permute(0, 2, 1, 3).contiguous()
        for rmode in ("none", "interleaved", "split_half"):
            out_tr = torch.empty((B, L, nh, D), dtype=torch.bfloat16, device=dev)
            decode_rank8_into_blhd_triton(pkt_pt, out_tr, pe=None if rmode == "none" else pe, rope_mode=rmode)
            if rmode == "none":
                ref_r = y_pt_fp32_blhd.to(torch.bfloat16)
            elif rmode == "interleaved":
                xf = y_pt_fp32_blhd
                ref_f = torch.empty_like(xf)
                ref_f[..., 0::2] = pe[..., 0, 0] * xf[..., 0::2] + pe[..., 0, 1] * xf[..., 1::2]
                ref_f[..., 1::2] = pe[..., 1, 0] * xf[..., 0::2] + pe[..., 1, 1] * xf[..., 1::2]
                ref_r = ref_f.to(torch.bfloat16)
            else:
                xf = y_pt_fp32_blhd
                ref_r = torch.cat(
                    (
                        pe[..., 0, 0] * xf[..., :64] + pe[..., 0, 1] * xf[..., 64:],
                        pe[..., 1, 0] * xf[..., :64] + pe[..., 1, 1] * xf[..., 64:],
                    ),
                    dim=-1,
                ).to(torch.bfloat16)
            rel_r = (out_tr.float() - ref_r.float()).norm().item() / max(ref_r.float().norm().item(), 1e-6)
            worst_dec_rel = max(worst_dec_rel, rel_r)
            if not math.isfinite(rel_r) or rel_r > 5e-4:
                return False, f"decode_rank8_into_blhd({tier},{rmode}) rel_diff={rel_r:.6f} > 5e-4"

        # 3. Full Triton encode -> decode vs PyTorch encode -> decode
        pkt_tr = encode_rank8_from_blhd_triton(x_blhd, H, W, tier, pe_inv=pe_inv, rope_mode="split_half")
        out_rt = torch.empty((B, L, nh, D), dtype=torch.bfloat16, device=dev)
        decode_rank8_into_blhd_triton(pkt_tr, out_rt, pe=pe, rope_mode="split_half")
        # Compare reconstruction error vs input (eigh eigenvector sign flips are gauge-invariant!)
        err_tr = (out_rt.float() - x_blhd.float()).norm().item() / max(x_blhd.float().norm().item(), 1e-6)
        p_ref_u = pt_codec.encode_rank8_pytorch(x_bhhwd, tier, pe_inv, "split_half")
        y_ref_rt = pt_codec.decode_rank8_pytorch(p_ref_u, pe=pe).flatten(2, 3).transpose(1, 2)
        err_pt = (y_ref_rt.float() - x_blhd.float()).norm().item() / max(x_blhd.float().norm().item(), 1e-6)
        diff_err = abs(err_tr - err_pt)
        worst_enc_rel = max(worst_enc_rel, diff_err)
        if not math.isfinite(diff_err) or diff_err > 2e-3:
            return False, f"encode_rank8_triton({tier}) err_tr={err_tr:.5f} vs err_pt={err_pt:.5f}"

    # 4. ConvRot INT8 & INT4 encode + decode equivalence
    for fmt in ("int8", "int4"):
        p_pt = pt_codec.encode_convrot_pytorch(x_bhhwd, fmt)
        v_pt = pt_codec.decode_convrot_pytorch(p_pt).reshape(B, nh, L, D).permute(0, 2, 1, 3).contiguous()
        v_tr_dec = torch.empty((B, L, nh, D), dtype=torch.bfloat16, device=dev)
        decode_convrot_into_blhd_triton(p_pt, v_tr_dec)
        rel_vd = (v_tr_dec.float() - v_pt.float()).norm().item() / max(v_pt.float().norm().item(), 1e-6)
        if not math.isfinite(rel_vd) or rel_vd > 1e-3:
            return False, f"decode_convrot_triton({fmt}) rel_diff={rel_vd:.6f} > 1e-3"

        p_tr = encode_convrot_from_blhd_triton(x_blhd, H, W, fmt)
        v_tr_rt = torch.empty((B, L, nh, D), dtype=torch.bfloat16, device=dev)
        decode_convrot_into_blhd_triton(p_tr, v_tr_rt)
        rel_ve = (v_tr_rt.float() - v_pt.float()).norm().item() / max(v_pt.float().norm().item(), 1e-6)
        if not math.isfinite(rel_ve) or rel_ve > 2e-3:
            return False, f"encode_convrot_triton({fmt}) rel_diff={rel_ve:.6f} > 2e-3"

    return True, f"ALL 4 tiers + RoPE (interleaved/split_half) + ConvRot INT8/INT4 PASSED (max_dec_rel={worst_dec_rel:.2e}, max_enc_delta={worst_enc_rel:.2e})"

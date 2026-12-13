"""Verified Stage 5 PyTorch Reference Bit-Packed Codec (Rank-8 K + ConvRot V).

Reuses the exact bit-packing, FP4 E2M1 LUT, Gram-eigh SVD, and 64x64 Walsh-Hadamard math
verified bit-exact (`max_diff = 0.0`) in Stage 5, stored in a contiguous 4-buffer block layout
shared directly with the Triton fused kernel backend.

Memory hygiene guarantees:
  - ZERO uncompressed interior BF16 copies retained.
  - All stored boundary / raw BF16 slices are explicitly `.clone()`d so PyTorch storage views
    never pin parent full-sequence K/V tensors.
  - Safe scale floor (`>= 1e-7`) prevents divide-by-zero / NaN / Inf on all-zero blocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .specs import (
    FP4_E2M1_TABLE,
    RING_POS_LIST,
    RM_FROM_CR_LIST,
    TIER_LAYOUTS,
    TierLayout,
)

_DEV_CACHE: Dict[str, Dict[str, torch.Tensor]] = {}


def get_device_consts(dev: torch.device) -> Dict[str, torch.Tensor]:
    key = str(dev)
    if key not in _DEV_CACHE:
        lv15 = torch.tensor(FP4_E2M1_TABLE[:15], dtype=torch.float32, device=dev)
        mids = 0.5 * (lv15[:-1] + lv15[1:])
        lut16 = torch.tensor(FP4_E2M1_TABLE, dtype=torch.float32, device=dev)

        # Normalized 64x64 Walsh-Hadamard matrix (orthogonal, self-inverse)
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(6):
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
        had64 = (h / math.sqrt(64.0)).to(device=dev, dtype=torch.float32).contiguous()

        _DEV_CACHE[key] = {
            "ring_pos": torch.tensor(RING_POS_LIST, dtype=torch.long, device=dev),
            "rm_from_cr": torch.tensor(RM_FROM_CR_LIST, dtype=torch.long, device=dev),
            "fp4_mids": mids.contiguous(),
            "fp4_lut16": lut16.contiguous(),
            "had64": had64,
        }
    return _DEV_CACHE[key]


# =============================================================================
# Vectorized Exact Bit-Packing Primitives (PyTorch Reference)
# =============================================================================

def pack_nbits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    c = codes.to(torch.uint8)
    *lead, L = c.shape
    if bits == 8:
        return c.contiguous()
    if bits == 4:
        c2 = c.reshape(*lead, L // 2, 2)
        return ((c2[..., 0] & 0x0F) | ((c2[..., 1] & 0x0F) << 4)).contiguous()
    if bits == 6:
        c4 = c.reshape(*lead, L // 4, 4)
        v0, v1, v2, v3 = c4[..., 0] & 0x3F, c4[..., 1] & 0x3F, c4[..., 2] & 0x3F, c4[..., 3] & 0x3F
        b0 = v0 | ((v1 & 0x03) << 6)
        b1 = (v1 >> 2) | ((v2 & 0x0F) << 4)
        b2 = (v2 >> 4) | (v3 << 2)
        return torch.stack((b0, b1, b2), dim=-1).reshape(*lead, (L * 3) // 4).contiguous()
    if bits == 5:
        c8 = c.reshape(*lead, L // 8, 8)
        v = [c8[..., i] & 0x1F for i in range(8)]
        b0 = v[0] | ((v[1] & 0x07) << 5)
        b1 = (v[1] >> 3) | (v[2] << 2) | ((v[3] & 0x01) << 7)
        b2 = (v[3] >> 1) | ((v[4] & 0x0F) << 4)
        b3 = (v[4] >> 4) | (v[5] << 1) | ((v[6] & 0x03) << 6)
        b4 = (v[6] >> 2) | (v[7] << 3)
        return torch.stack((b0, b1, b2, b3, b4), dim=-1).reshape(*lead, (L * 5) // 8).contiguous()
    raise ValueError(f"Unsupported bit width: {bits}")


def unpack_nbits(packed: torch.Tensor, bits: int, L: int) -> torch.Tensor:
    *lead, _ = packed.shape
    if bits == 8:
        return packed
    if bits == 4:
        lo = packed & 0x0F
        hi = (packed >> 4) & 0x0F
        return torch.stack((lo, hi), dim=-1).reshape(*lead, L)
    if bits == 6:
        b = packed.reshape(*lead, L // 4, 3)
        b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
        v0 = b0 & 0x3F
        v1 = (b0 >> 6) | ((b1 & 0x0F) << 2)
        v2 = (b1 >> 4) | ((b2 & 0x03) << 4)
        v3 = b2 >> 2
        return torch.stack((v0, v1, v2, v3), dim=-1).reshape(*lead, L)
    if bits == 5:
        b = packed.reshape(*lead, L // 8, 5)
        b0, b1, b2, b3, b4 = b[..., 0], b[..., 1], b[..., 2], b[..., 3], b[..., 4]
        v0 = b0 & 0x1F
        v1 = (b0 >> 5) | ((b1 & 0x03) << 3)
        v2 = (b1 >> 2) & 0x1F
        v3 = (b1 >> 7) | ((b2 & 0x0F) << 1)
        v4 = (b2 >> 4) | ((b3 & 0x01) << 4)
        v5 = (b3 >> 1) & 0x1F
        v6 = (b3 >> 6) | ((b4 & 0x07) << 2)
        v7 = b4 >> 3
        return torch.stack((v0, v1, v2, v3, v4, v5, v6, v7), dim=-1).reshape(*lead, L)
    raise ValueError(f"Unsupported bit width: {bits}")


def encode_vec_to_bytes(
    x: torch.Tensor, fmt: str, fixed_unit_range: bool = False
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Quantize & pack last dim of `x` into a `uint8` byte view + optional FP16 scale."""
    xf = x.float()
    if fmt == "bf16":
        bf = xf.to(torch.bfloat16).contiguous()
        return bf.view(torch.uint8), None

    if fixed_unit_range:
        scale_fp16 = None
        scale_f = None
    else:
        max_abs = xf.abs().amax(dim=-1, keepdim=True)
        # Safe floor prevents zero-scale / NaN on all-zero blocks
        qmax_map = {"int8": 127.0, "int6": 31.0, "int5": 15.0, "int4": 7.0, "fp4_e2m1": 6.0}
        qmax = qmax_map[fmt]
        raw_scale = (max_abs / qmax).clamp(min=1e-7)
        scale_fp16 = raw_scale.to(torch.float16).contiguous()
        scale_f = scale_fp16.float().clamp(min=1e-7)

    if fmt == "int8":
        q = torch.round(xf * 127.0).clamp(-127.0, 127.0) if fixed_unit_range else torch.round(xf / scale_f).clamp(-127.0, 127.0)
        return q.to(torch.int8).contiguous().view(torch.uint8), scale_fp16

    if fmt in ("int6", "int5", "int4"):
        bits = int(fmt[3:])
        qmax = float((1 << (bits - 1)) - 1)
        off = int(qmax)
        q = torch.round(xf * qmax).clamp(-qmax, qmax) if fixed_unit_range else torch.round(xf / scale_f).clamp(-qmax, qmax)
        codes = (q.to(torch.int16) + off).to(torch.uint8)
        return pack_nbits(codes, bits), scale_fp16

    if fmt == "fp4_e2m1":
        mids = get_device_consts(x.device)["fp4_mids"]
        xn = (xf * 6.0).clamp(-6.0, 6.0) if fixed_unit_range else (xf / scale_f).clamp(-6.0, 6.0)
        idx = torch.bucketize(xn, mids).to(torch.uint8)
        return pack_nbits(idx, 4), scale_fp16

    raise ValueError(f"Unsupported format: {fmt}")


def decode_vec_from_bytes(
    byte_buf: torch.Tensor, scale_fp16: Optional[torch.Tensor], fmt: str, L: int, fixed_unit_range: bool = False
) -> torch.Tensor:
    """Unpack & dequantize `uint8` byte view back to float32 of shape `(*lead, L)`."""
    if fmt == "bf16":
        return byte_buf.contiguous().view(torch.bfloat16).float()

    scale_f = None if fixed_unit_range else scale_fp16.float()

    if fmt == "int8":
        qf = byte_buf.contiguous().view(torch.int8).float()
        return (qf / 127.0) if fixed_unit_range else (qf * scale_f)

    if fmt in ("int6", "int5", "int4"):
        bits = int(fmt[3:])
        qmax = float((1 << (bits - 1)) - 1)
        off = int(qmax)
        codes = unpack_nbits(byte_buf, bits, L).to(torch.int16) - off
        qf = codes.float()
        return (qf / qmax) if fixed_unit_range else (qf * scale_f)

    if fmt == "fp4_e2m1":
        lut = get_device_consts(byte_buf.device)["fp4_lut16"]
        idx = unpack_nbits(byte_buf, 4, L).long()
        val = lut[idx]
        return (val / 6.0) if fixed_unit_range else (val * scale_f)

    raise ValueError(f"Unsupported format: {fmt}")


# =============================================================================
# Unified Contiguous Packed Tensor Containers (PyTorch <-> Triton Shared)
# =============================================================================

@dataclass
class AFKVRank8Packed:
    """True bit-packed Rank-8 container with contiguous block buffers (ZERO raw BF16 interior copy)."""

    tier_name: str
    shape_bhhwd: Tuple[int, int, int, int, int]  # (B, nh, H, W, D)
    orig_dtype: torch.dtype
    centers_bf16: torch.Tensor                   # [N_blk, 128] bfloat16
    w_buf: torch.Tensor                          # [N_blk, W_BYTES] uint8
    u_buf: torch.Tensor                          # [N_blk, U_BYTES] uint8
    scales_fp16: torch.Tensor                    # [N_blk, N_SCALES] float16
    bnd_right_bf16: Optional[torch.Tensor]       # [B, nh, h3, W-w3, 128] bfloat16
    bnd_bottom_bf16: Optional[torch.Tensor]      # [B, nh, H-h3, W, 128] bfloat16

    # v2 packets keep unmodified post-RoPE centers and borders. "none" is the pre-RoPE layout.
    anchor_rope: str = "none"
    edges: Optional[ConvRotPacked] = None

    def actual_bytes(self) -> int:
        tot = (
            self.centers_bf16.numel() * 2
            + self.w_buf.numel()
            + self.u_buf.numel()
            + self.scales_fp16.numel() * 2
        )
        if self.bnd_right_bf16 is not None:
            tot += self.bnd_right_bf16.numel() * 2
        if self.bnd_bottom_bf16 is not None:
            tot += self.bnd_bottom_bf16.numel() * 2
        return int(tot) + (self.edges.actual_bytes() if self.edges is not None else 0)

    def aligned_bytes(self) -> int:
        def _al(t: Optional[torch.Tensor]) -> int:
            if t is None:
                return 0
            b = int(t.numel() * t.element_size())
            return ((b + 511) // 512) * 512

        return (
            _al(self.centers_bf16)
            + _al(self.w_buf)
            + _al(self.u_buf)
            + _al(self.scales_fp16)
            + _al(self.bnd_right_bf16)
            + _al(self.bnd_bottom_bf16)
            + (self.edges.aligned_bytes() if self.edges is not None else 0)
        )

    def to(self, device: torch.device, non_blocking: bool = False) -> "AFKVRank8Packed":
        mv = lambda t: (t.to(device, non_blocking=non_blocking) if t is not None else None)
        return AFKVRank8Packed(
            tier_name=self.tier_name,
            shape_bhhwd=self.shape_bhhwd,
            orig_dtype=self.orig_dtype,
            centers_bf16=self.centers_bf16.to(device, non_blocking=non_blocking),
            w_buf=self.w_buf.to(device, non_blocking=non_blocking),
            u_buf=self.u_buf.to(device, non_blocking=non_blocking),
            scales_fp16=self.scales_fp16.to(device, non_blocking=non_blocking),
            bnd_right_bf16=mv(self.bnd_right_bf16),
            bnd_bottom_bf16=mv(self.bnd_bottom_bf16),
            anchor_rope=self.anchor_rope,
            edges=self.edges.to(device, non_blocking) if self.edges is not None else None,
        )


@dataclass
class ConvRotPacked:
    """True bit-packed 64x64 Walsh-Hadamard + symmetric INT8/INT4 container for V."""

    fmt: str  # "int8" or "int4"
    shape_bhhwd: Tuple[int, int, int, int, int]
    orig_dtype: torch.dtype
    packed: torch.Tensor  # [..., 128] uint8 (int8 view) or [..., 64] uint8 (int4 packed)
    scale: torch.Tensor   # [..., 1] float16

    def actual_bytes(self) -> int:
        return int(self.packed.numel() * self.packed.element_size() + self.scale.numel() * self.scale.element_size())

    def aligned_bytes(self) -> int:
        b1 = int(self.packed.numel() * self.packed.element_size())
        b2 = int(self.scale.numel() * self.scale.element_size())
        return ((b1 + 511) // 512) * 512 + ((b2 + 511) // 512) * 512

    def to(self, device: torch.device, non_blocking: bool = False) -> "ConvRotPacked":
        return ConvRotPacked(
            fmt=self.fmt,
            shape_bhhwd=self.shape_bhhwd,
            orig_dtype=self.orig_dtype,
            packed=self.packed.to(device, non_blocking=non_blocking),
            scale=self.scale.to(device, non_blocking=non_blocking),
        )


@dataclass
class RawBF16Segment:
    """Standalone BF16 clone (NEVER a zero-copy view into a larger parent tensor)."""

    tensor: torch.Tensor

    def actual_bytes(self) -> int:
        return int(self.tensor.numel() * self.tensor.element_size())

    def aligned_bytes(self) -> int:
        b = self.actual_bytes()
        return ((b + 511) // 512) * 512

    def to(self, device: torch.device, non_blocking: bool = False) -> "RawBF16Segment":
        return RawBF16Segment(self.tensor.to(device, non_blocking=non_blocking))


# =============================================================================
# PyTorch Reference Rank-8 K & ConvRot V Encode / Decode
# =============================================================================

@torch.inference_mode()
def encode_rank8_pytorch(x_bhhwd: torch.Tensor, tier_name: str, pe_inv=None, rope_mode="none") -> AFKVRank8Packed:
    """Encode spatial K. Supplying inverse RoPE keeps the received BF16 anchors and edges."""
    lay: TierLayout = TIER_LAYOUTS[tier_name]
    B, nh, H, W, D = x_bhhwd.shape
    assert D == 128, f"Expected head_dim=128, got {D}"
    Hb, Wb = H // 3, W // 3
    h3, w3 = 3 * Hb, 3 * Wb
    dev = x_bhhwd.device
    dc = get_device_consts(dev)

    if Hb == 0 or Wb == 0:
        # Degenerate grid smaller than 3x3: store entirely in boundary_bottom
        empty_c = torch.empty((0, D), dtype=torch.bfloat16, device=dev)
        empty_w = torch.empty((0, lay.w_bytes_per_blk), dtype=torch.uint8, device=dev)
        empty_u = torch.empty((0, lay.u_bytes_per_blk), dtype=torch.uint8, device=dev)
        empty_s = torch.empty((0, lay.n_scales_per_blk), dtype=torch.float16, device=dev)
        return AFKVRank8Packed(
            tier_name=tier_name,
            shape_bhhwd=(B, nh, H, W, D),
            orig_dtype=x_bhhwd.dtype,
            centers_bf16=empty_c,
            w_buf=empty_w,
            u_buf=empty_u,
            scales_fp16=empty_s,
            bnd_right_bf16=None,
            bnd_bottom_bf16=x_bhhwd.to(torch.bfloat16).contiguous().clone(),
            anchor_rope=rope_mode if pe_inv is not None else "none",
        )

    source = x_bhhwd
    if pe_inv is not None:
        source = _rotate(x_bhhwd.float(), pe_inv, rope_mode)
    xf = source[:, :, :h3, :w3, :].float()
    blks = xf.reshape(B * nh, Hb, 3, Wb, 3, D).permute(0, 1, 3, 2, 4, 5).reshape(-1, 9, D)
    del xf
    n_blk = blks.shape[0]

    centers_bf16 = blks[:, 4, :].to(torch.bfloat16).contiguous().clone()
    centers_f = centers_bf16.float()
    if pe_inv is not None:
        centers_f = blks[:, 4, :]
        centers_bf16 = x_bhhwd[:, :, 1:h3:3, 1:w3:3, :].reshape(-1, D).to(torch.bfloat16).clone(memory_format=torch.contiguous_format)
    rings = blks.index_select(1, dc["ring_pos"])
    del blks
    R = rings - centers_f.unsqueeze(1)  # [N_blk, 8, 128]
    del rings, centers_f

    G = torch.bmm(R, R.transpose(1, 2))
    _, evecs = torch.linalg.eigh(G)
    del G
    U = evecs.flip(2).contiguous()          # [N_blk, 8, 8]
    del evecs
    W_svd = torch.bmm(U.transpose(1, 2), R) # [N_blk, 8, 128]
    del R

    w_buf = torch.empty((n_blk, lay.w_bytes_per_blk), dtype=torch.uint8, device=dev)
    u_buf = torch.empty((n_blk, lay.u_bytes_per_blk), dtype=torch.uint8, device=dev)
    scales_fp16 = torch.empty((n_blk, lay.n_scales_per_blk), dtype=torch.float16, device=dev)

    for j in range(8):
        wp, ws = encode_vec_to_bytes(W_svd[:, j, :].contiguous(), lay.w_fmts[j], fixed_unit_range=False)
        w_buf[:, lay.w_offsets[j] : lay.w_offsets[j] + lay.w_sizes[j]] = wp
        if ws is not None:
            scales_fp16[:, lay.w_scale_idx[j]] = ws.squeeze(-1)

        uf, ufix = lay.u_specs[j]
        up, us = encode_vec_to_bytes(U[:, :, j].contiguous(), uf, fixed_unit_range=ufix)
        u_buf[:, lay.u_offsets[j] : lay.u_offsets[j] + lay.u_sizes[j]] = up
        if us is not None:
            scales_fp16[:, lay.u_scale_idx[j]] = us.squeeze(-1)

    del W_svd, U

    bnd_r = x_bhhwd[:, :, :h3, w3:, :].to(torch.bfloat16).contiguous().clone() if w3 < W else None
    bnd_b = x_bhhwd[:, :, h3:, :, :].to(torch.bfloat16).contiguous().clone() if h3 < H else None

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
        anchor_rope=rope_mode if pe_inv is not None else "none",
    )


def _rotate(x, pe, mode):
    # Spatial [B, heads, H, W, D] input and [1, L, 1, D/2, 2, 2] rotation.
    m = pe.reshape(1, 1, x.shape[2], x.shape[3], 64, 2, 2)
    a, b = x.chunk(2, dim=-1) if mode == "split_half" else (x[..., 0::2], x[..., 1::2])
    u = a * m[..., 0, 0] + b * m[..., 0, 1]
    v = a * m[..., 1, 0] + b * m[..., 1, 1]
    return torch.cat((u, v), -1) if mode == "split_half" else torch.stack((u, v), -1).flatten(-2)


@torch.inference_mode()
def decode_rank8_pytorch(pkt: AFKVRank8Packed, out_dtype: Optional[torch.dtype] = None, pe=None) -> torch.Tensor:
    """Decode contiguous bit-packed Rank-8 container back to [B, nh, H, W, 128]."""
    lay: TierLayout = TIER_LAYOUTS[pkt.tier_name]
    B, nh, H, W, D = pkt.shape_bhhwd
    dtype = out_dtype if out_dtype is not None else pkt.orig_dtype
    dev = pkt.centers_bf16.device
    Hb, Wb = H // 3, W // 3
    h3, w3 = 3 * Hb, 3 * Wb

    out = torch.empty((B, nh, H, W, D), dtype=dtype, device=dev)
    if Hb == 0 or Wb == 0:
        if pkt.bnd_bottom_bf16 is not None:
            out.copy_(pkt.bnd_bottom_bf16.to(dtype))
        return out

    dc = get_device_consts(dev)

    u_cols = []
    for j in range(8):
        uf, ufix = lay.u_specs[j]
        u_slice = pkt.u_buf[:, lay.u_offsets[j] : lay.u_offsets[j] + lay.u_sizes[j]]
        us = None if lay.u_scale_idx[j] < 0 else pkt.scales_fp16[:, lay.u_scale_idx[j] : lay.u_scale_idx[j] + 1]
        u_cols.append(decode_vec_from_bytes(u_slice, us, uf, 8, fixed_unit_range=ufix))
    Uq = torch.stack(u_cols, dim=2)  # [N_blk, 8, 8]
    del u_cols

    w_rows = []
    for j in range(8):
        w_slice = pkt.w_buf[:, lay.w_offsets[j] : lay.w_offsets[j] + lay.w_sizes[j]]
        ws = None if lay.w_scale_idx[j] < 0 else pkt.scales_fp16[:, lay.w_scale_idx[j] : lay.w_scale_idx[j] + 1]
        w_rows.append(decode_vec_from_bytes(w_slice, ws, lay.w_fmts[j], D, fixed_unit_range=False))
    Wq = torch.stack(w_rows, dim=1)  # [N_blk, 8, 128]
    del w_rows

    centers_f = pkt.centers_bf16.float()
    if pkt.anchor_rope != "none":
        if pe is None:
            raise ValueError("Post-RoPE packet requires its position encoding")
        m = pe.reshape(H, W, 64, 2, 2)
        center_pe = m[1:h3:3, 1:w3:3].transpose(-1, -2)
        centers_f = _rotate(centers_f.view(B, nh, Hb, Wb, D), center_pe, pkt.anchor_rope).reshape(-1, D)
    rings_hat = torch.bmm(Uq, Wq)
    del Uq, Wq
    rings_hat.add_(centers_f.unsqueeze(1))
    cr = torch.cat((centers_f.unsqueeze(1), rings_hat), dim=1)
    del centers_f, rings_hat
    blk_rm = cr.index_select(1, dc["rm_from_cr"])
    del cr

    interior = (
        blk_rm.reshape(B, nh, Hb, Wb, 3, 3, D)
        .permute(0, 1, 2, 4, 3, 5, 6)
        .reshape(B, nh, h3, w3, D)
    )
    del blk_rm
    if pkt.anchor_rope != "none":
        interior = _rotate(interior, m[:h3, :w3], pkt.anchor_rope)
        interior[:, :, 1::3, 1::3] = pkt.centers_bf16.view(B, nh, Hb, Wb, D)
    out[:, :, :h3, :w3] = interior
    if pkt.bnd_right_bf16 is not None:
        out[:, :, :h3, w3:, :] = pkt.bnd_right_bf16.to(dtype)
    if pkt.bnd_bottom_bf16 is not None:
        out[:, :, h3:, :, :] = pkt.bnd_bottom_bf16.to(dtype)
    if pkt.edges is not None:
        write_edges(pkt, out, decode_convrot_pytorch(pkt.edges))
    return out


def write_edges(pkt, out, edges):
    b, nh, h, w, d = pkt.shape_bhhwd
    h3, w3 = h // 3 * 3, w // 3 * 3
    cut = h3 * (w - w3)
    if w3 < w:
        out[:, :, :h3, w3:] = edges[:, :, :, :cut].reshape(b, nh, h3, w-w3, d)
    if h3 < h:
        out[:, :, h3:] = edges[:, :, :, cut:].reshape(b, nh, h-h3, w, d)


@torch.inference_mode()
def encode_convrot_pytorch(x_bhhwd: torch.Tensor, fmt: str) -> ConvRotPacked:
    """Encode [B, nh, H, W, 128] V via 64x64 Walsh-Hadamard + symmetric INT8/INT4 bit-packing."""
    assert fmt in ("int8", "int4")
    H64 = get_device_consts(x_bhhwd.device)["had64"]
    orig_shape = tuple(x_bhhwd.shape)
    assert orig_shape[-1] == 128
    xg = x_bhhwd.float().reshape(*orig_shape[:-1], 2, 64)
    x_rot = torch.matmul(xg, H64).reshape(*orig_shape).contiguous()
    del xg
    pk, sc = encode_vec_to_bytes(x_rot, fmt, fixed_unit_range=False)
    del x_rot
    assert sc is not None
    return ConvRotPacked(fmt=fmt, shape_bhhwd=orig_shape, orig_dtype=x_bhhwd.dtype, packed=pk, scale=sc)


@torch.inference_mode()
def decode_convrot_pytorch(pkt: ConvRotPacked, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Decode bit-packed ConvRot V back to [B, nh, H, W, 128]."""
    dtype = out_dtype if out_dtype is not None else pkt.orig_dtype
    H64 = get_device_consts(pkt.packed.device)["had64"]
    x_rot_hat = decode_vec_from_bytes(pkt.packed, pkt.scale, pkt.fmt, pkt.shape_bhhwd[-1], fixed_unit_range=False)
    x_rec = torch.matmul(x_rot_hat.reshape(*pkt.shape_bhhwd[:-1], 2, 64), H64).reshape(*pkt.shape_bhhwd)
    del x_rot_hat
    return x_rec.to(dtype)

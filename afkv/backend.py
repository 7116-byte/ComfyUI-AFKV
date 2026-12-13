"""Unified backend dispatcher with automatic Triton verification and PyTorch fallback."""

from __future__ import annotations

import logging
from functools import wraps
from inspect import signature
from typing import Optional, Tuple, Union

import torch

from . import codec_pytorch as pt_codec
from . import codec_triton as tr_codec
from .codec_pytorch import AFKVRank8Packed, ConvRotPacked, RawBF16Segment

logger = logging.getLogger("ComfyUI-AFKV")

PackedImageItem = Union[RawBF16Segment, AFKVRank8Packed, ConvRotPacked]

_VERIFICATION = {}
try:
    from triton.errors import TritonError
    _TRITON_ERRORS = (TritonError,)
except ImportError:
    _TRITON_ERRORS = ()


def _fallback_on_compile_error(fn):
    # A shape not seen in the startup test may fail to compile. CUDA runtime
    # errors and OOM must propagate: retrying those can make the failure worse.
    parameters = signature(fn)

    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except _TRITON_ERRORS as exc:
            bound = parameters.bind(*args, **kwargs)
            if bound.arguments["backend"] != "Triton":
                raise
            source = bound.arguments.get("out_blhd", next(iter(bound.arguments.values())))
            if isinstance(source, AFKVRank8Packed):
                source = source.centers_bf16
            if isinstance(source, ConvRotPacked):
                source = source.packed
            if isinstance(source, torch.Tensor) and source.is_cuda:
                _VERIFICATION[source.device.index] = (False, str(exc))
            logger.warning("AFKV Triton compilation failed. Falling back to PyTorch: %s", exc)
            bound.arguments["backend"] = "PyTorch"
        return fn(*bound.args, **bound.kwargs)
    return call


def verify_triton_backend(device=None) -> Tuple[bool, str]:
    if not torch.cuda.is_available() or not tr_codec.is_triton_available():
        return False, "CUDA or Triton unavailable"
    with torch.cuda.device(device if device is not None else torch.cuda.current_device()):
        index = torch.cuda.current_device()
        if index not in _VERIFICATION:
            try:
                result = tr_codec.run_numerical_self_test()
            except torch.cuda.OutOfMemoryError:
                raise
            except Exception as exc:
                result = (False, f"{type(exc).__name__}: {exc}")
            _VERIFICATION[index] = result
            if not result[0]:
                logger.warning("AFKV GPU %d self-test failed (%s), falling back to PyTorch.", index, result[1])
        return _VERIFICATION[index]


def reset_triton_verification_cache() -> None:
    _VERIFICATION.clear()


def resolve_backend(requested: str, device: Optional[torch.device] = None) -> str:
    """Resolve 'Auto' / 'PyTorch' / 'Triton' to an active verified backend name."""
    if requested == "PyTorch":
        return "PyTorch"
    if device is not None and device.type != "cuda":
        return "PyTorch"
    ok, reason = verify_triton_backend(device)
    if ok:
        return "Triton"
    if requested == "Triton":
        logger.warning(
            "[ComfyUI-AFKV] Backend='Triton' requested but unavailable/unverified (%s); falling back to PyTorch.",
            reason,
        )
    return "PyTorch"


def item_bytes(item: PackedImageItem) -> Tuple[int, int]:
    return item.actual_bytes(), item.aligned_bytes()


def item_to(item: PackedImageItem, device: torch.device, non_blocking: bool = False) -> PackedImageItem:
    return item.to(device, non_blocking=non_blocking)


@torch.inference_mode()
@_fallback_on_compile_error
def encode_image_tensor(x_bhhwd: torch.Tensor, mode: str, backend: str) -> PackedImageItem:
    """Encode a 2D image token tensor [B, nh, H, W, 128] using resolved backend."""
    if mode == "bf16":
        return RawBF16Segment(x_bhhwd.clone(memory_format=torch.contiguous_format))

    use_triton = backend == "Triton" and x_bhhwd.is_cuda and tr_codec.is_triton_available()
    if mode in ("convrot_int8", "convrot_int4"):
        fmt = "int8" if mode == "convrot_int8" else "int4"
        if use_triton and hasattr(tr_codec, "encode_convrot_triton"):
            return tr_codec.encode_convrot_triton(x_bhhwd, fmt)
        return pt_codec.encode_convrot_pytorch(x_bhhwd, fmt)

    # Official Rank-8 tiers: Ultra, Max, Pro, SE
    if use_triton and hasattr(tr_codec, "encode_rank8_triton"):
        return tr_codec.encode_rank8_triton(x_bhhwd, mode)
    return pt_codec.encode_rank8_pytorch(x_bhhwd, mode)


@torch.inference_mode()
@_fallback_on_compile_error
def decode_image_tensor(item: PackedImageItem, out_dtype: torch.dtype, backend: str) -> torch.Tensor:
    """Decode a packed image item back to [B, nh, H, W, 128] in `out_dtype`."""
    if isinstance(item, RawBF16Segment):
        return item.tensor.to(out_dtype)

    if isinstance(item, ConvRotPacked):
        if backend == "Triton" and item.packed.is_cuda and hasattr(tr_codec, "decode_convrot_triton"):
            return tr_codec.decode_convrot_triton(item, out_dtype=out_dtype)
        return pt_codec.decode_convrot_pytorch(item, out_dtype=out_dtype)

    if isinstance(item, AFKVRank8Packed):
        if backend == "Triton" and item.centers_bf16.is_cuda and hasattr(tr_codec, "decode_rank8_triton"):
            return tr_codec.decode_rank8_triton(item, out_dtype=out_dtype)
        return pt_codec.decode_rank8_pytorch(item, out_dtype=out_dtype)

    raise TypeError(f"Unsupported packed item type: {type(item)}")


@torch.inference_mode()
@_fallback_on_compile_error
def decode_image_direct_blhd(
    item: PackedImageItem,
    out_blhd: torch.Tensor,
    backend: str,
    pe: Optional[torch.Tensor] = None,
    rope_mode: str = "none",
) -> None:
    """Decode a packed image item directly into `out_blhd` of shape [B, H*W, nh, 128] (with optional fused RoPE).

    `rope_mode`:
      - "none"       : no RoPE applied
      - "interleaved": Qwen Image 2.1 `apply_rope1` (2x2 matrix per adjacent pair (2k, 2k+1))
      - "split_half" : MOSS-Image `rope_split_half` (2x2 matrix per split-half pair (k, k+64))
    """
    if isinstance(item, RawBF16Segment):
        out_blhd.copy_(item.tensor.flatten(2, 3).transpose(1, 2))
        return
    out_dtype = out_blhd.dtype
    use_triton = backend == "Triton" and out_blhd.is_cuda and tr_codec.is_triton_available()

    if isinstance(item, AFKVRank8Packed) and item.anchor_rope != "none":
        if pe is None or rope_mode != item.anchor_rope:
            raise ValueError("AFKV post-RoPE packet requires matching rotation and positions")
        if not use_triton:
            grid = pt_codec.decode_rank8_pytorch(item, out_dtype, pe)
            out_blhd.copy_(grid.flatten(2, 3).transpose(1, 2))
            return

    if isinstance(item, AFKVRank8Packed) and use_triton and hasattr(tr_codec, "decode_rank8_into_blhd_triton"):
        tr_codec.decode_rank8_into_blhd_triton(item, out_blhd, pe=pe, rope_mode=rope_mode)
        return

    if isinstance(item, ConvRotPacked) and use_triton and hasattr(tr_codec, "decode_convrot_into_blhd_triton"):
        tr_codec.decode_convrot_into_blhd_triton(item, out_blhd)
        return

    # Reference PyTorch path
    t_bhhwd = decode_image_tensor(item, out_dtype=out_dtype, backend="PyTorch")
    B, nh, H, W, D = t_bhhwd.shape
    t_blhd = t_bhhwd.reshape(B, nh, H * W, D).permute(0, 2, 1, 3).contiguous()
    if pe is not None and rope_mode != "none":
        if rope_mode == "interleaved":
            from comfy.ldm.flux.math import apply_rope1
            t_blhd = apply_rope1(t_blhd, pe.to(t_blhd.device))
        elif rope_mode == "split_half":
            from comfy.ldm.moss_image.model import rope_split_half
            t_blhd = rope_split_half(t_blhd, pe.to(t_blhd.device))
        else:
            raise ValueError(f"Unknown rope_mode: {rope_mode}")
    out_blhd.copy_(t_blhd)


@torch.inference_mode()
@_fallback_on_compile_error
def encode_image_direct_blhd(
    x_blhd: torch.Tensor,
    H: int,
    W: int,
    mode: str,
    backend: str,
    pe_inv: Optional[torch.Tensor] = None,
    rope_mode: str = "none",
    compact_edges: bool = False,
    jacobi: bool = False,
) -> PackedImageItem:
    """Pack BLHD image KV, optionally computing the residuals in pre-RoPE space."""
    B, L, nh, D = x_blhd.shape
    assert L == H * W and D == 128
    use_triton = backend == "Triton" and x_blhd.is_cuda and tr_codec.is_triton_available()

    if mode in ("Ultra", "Max", "Pro", "SE"):
        if (pe_inv is None) != (rope_mode == "none") or rope_mode not in tr_codec.ROPE_MODE_TO_ID:
            raise ValueError("Expected matching inverse position encoding and RoPE mode")
        if use_triton:
            pkt = tr_codec.encode_rank8_from_blhd_triton(x_blhd, H, W, mode, pe_inv=pe_inv, rope_mode=rope_mode, jacobi=jacobi)
        else:
            grid = x_blhd.transpose(1, 2).unflatten(2, (H, W))
            pkt = pt_codec.encode_rank8_pytorch(grid, mode, pe_inv, rope_mode)
        if compact_edges and mode == "Pro" and min(H, W) >= 3 and (H % 3 or W % 3):
            pieces = [t.flatten(2, 3) for t in (pkt.bnd_right_bf16, pkt.bnd_bottom_bf16) if t is not None]
            edges = torch.cat(pieces, 2).unsqueeze(2)
            pkt.edges = encode_image_tensor(edges, "convrot_int8", backend)
            pkt.bnd_right_bf16 = pkt.bnd_bottom_bf16 = None
        return pkt
    if mode in ("convrot_int8", "convrot_int4") and use_triton:
        fmt = "int8" if mode == "convrot_int8" else "int4"
        return tr_codec.encode_convrot_from_blhd_triton(x_blhd, H, W, fmt)
    return encode_image_tensor(x_blhd.transpose(1, 2).unflatten(2, (H, W)), mode, "PyTorch")

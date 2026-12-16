"""Paired Qwen cache reads. The cache and block must agree on the same layer."""
import logging

import torch
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

from .backend import _TRITON_ERRORS
from .affine import AffineKeys
from .ring import RingKeys
from .codec_pytorch import AFKVRank8Packed, ConvRotPacked, RawBF16Segment
from .specs import AFFINE_TIERS, TIER_LAYOUTS

logger = logging.getLogger("ComfyUI-AFKV")


def select_mode(requested, x, refs, cfg, backend, stats):
    if requested == "Joined" and cfg.k_function == "AFKV":
        return "Joined" if x.shape[0] == 1 and x.dtype == torch.bfloat16 and x.is_cuda else "Standard"
    if (x.shape[0] != 1 or x.shape[-2:] != (64, 64) or x.dtype != torch.bfloat16
            or not x.is_cuda or len(refs) != 2):
        mode = "Standard"
    elif stats.get("direct_disabled"):
        return "Joined"
    elif requested == "Joined":
        return requested
    elif (requested == "Direct QK" and cfg.at_hook and cfg.v_quantization == "BF16"
          and backend == "Triton" and all(r.shape[-2:] == (64, 64) for r in refs)
          and torch.cuda.get_device_capability(x.device) == (12, 0)):
        return requested
    elif (requested in ("Direct V", "Direct KV") and not cfg.at_hook
          and backend == "Triton" and cfg.k_compression == "Pro" and not cfg.compact_edges
          and cfg.v_quantization in ("INT4 ConvRot", "INT8 ConvRot")
          and all(r.shape[-2:] == (64, 64) for r in refs)
          and torch.cuda.get_device_capability(x.device) == (12, 0)):
        return requested
    else:
        mode = "Joined"
    if not stats.get("fallback"):
        logger.warning("AFKV: %s unavailable for these inputs, using %s.", requested, mode)
    stats["fallback"] = mode
    return mode


def fill_attention(ctx, opts, stats, device):
    """Reproduce the original causal prefix while skipping its temporary KV stack."""
    from comfy.ldm.qwen_image21.model import block_causal_attention

    cache = ctx["fill_cache"]
    if "segments" not in ctx:
        segments = []
        for seg in cache.slot["segments"]:
            mask = None
            if seg.kind == "text":
                mask = torch.ones((seg.end - seg.start, seg.end), dtype=torch.bool, device=device).tril(seg.start)
            segments.append((seg.start, seg.end, mask))
        ctx["segments"] = segments
    attention = block_causal_attention(ctx["segments"], opts)

    def write(q, k, v, heads, **kwargs):
        query = q.peek() if cache.config.k_compression == "K20" else None
        cache.put_kv(opts["block_index"], k.peek(), v.peek(), query)
        stats["fill_writes"] = stats.get("fill_writes", 0) + 1
        return attention(q, k, v, heads, **kwargs)

    return write


def _joined(q, k, v, heads, buf, opts, kwargs):
    a, b = buf.unbind(1)
    n = q.peek().shape[1]
    a[:, -n:].copy_(k.take())
    b[:, -n:].copy_(v.take())
    args = [AttentionTensorContainer(t.flatten(2)) for t in (q.take(), a, b)]
    return optimized_attention(*args, heads, transformer_options=opts, **kwargs)


def _compatible_image(p, vs, pe, device):
    """The pointer arithmetic in the direct kernels assumes this exact layout."""
    shape = (1, 32, 64, 64, 128)
    if (not isinstance(p, AFKVRank8Packed) or not isinstance(vs, ConvRotPacked)
            or p.shape_bhhwd != shape or vs.shape_bhhwd != shape
            or p.tier_name != "Pro" or p.anchor_rope != "interleaved"
            or vs.fmt not in ("int4", "int8") or pe.shape != (1, 4096, 1, 64, 2, 2)):
        return False
    lay = TIER_LAYOUTS["Pro"]
    cells = 32 * 441
    tensors = (
        (pe, torch.float32, 4096 * 256),
        (p.centers_bf16, torch.bfloat16, cells * 128),
        (p.bnd_right_bf16, torch.bfloat16, 32 * 63 * 128),
        (p.bnd_bottom_bf16, torch.bfloat16, 32 * 64 * 128),
        (p.u_buf, torch.uint8, cells * lay.u_bytes_per_blk),
        (p.w_buf, torch.uint8, cells * lay.w_bytes_per_blk),
        (p.scales_fp16, torch.float16, cells * lay.n_scales_per_blk),
        (vs.packed, torch.uint8, 32 * 4096 * (64 if vs.fmt == "int4" else 128)),
        (vs.scale, torch.float16, 32 * 4096),
    )
    return all(isinstance(t, torch.Tensor) and t.dtype == dtype and t.numel() == size
               and t.is_contiguous() and t.device == device for t, dtype, size in tensors)


def _ring_pair(key, value, device):
    return (isinstance(key, RingKeys) and key.valid(1, 32, device, torch.bfloat16)
            and isinstance(value, RawBF16Segment) and value.tensor.shape == (1, 32, 64, 64, 128)
            and value.tensor.device == device and value.tensor.dtype == torch.bfloat16
            and value.tensor.is_contiguous())


def _affine_pair(key, value, device):
    if not isinstance(key, AffineKeys) or not isinstance(value, RawBF16Segment):
        return False
    b, g = key.bits, key.group
    return ((b, g) in AFFINE_TIERS.values()
            and key.packed.shape == (1, 32, 4096 // g, 16 * b * g)
            and key.params.shape == (1, 32, 4096 // g, 2, 128)
            and value.tensor.shape == (1, 32, 64, 64, 128)
            and key.packed.dtype == torch.uint8 and key.params.dtype == torch.float16
            and value.tensor.dtype == torch.bfloat16
            and all(t.device == device and t.is_contiguous() for t in (key.packed, key.params, value.tensor)))


def consume(q, k, v, heads, cache, layer, buf, ctx, stats, opts, **kwargs):
    mode = ctx["attention"]
    if buf is None:
        if mode != "Joined" or not cache.config.square:
            raise RuntimeError("AFKV: invalid deferred prefix")
        target = q.peek()
        buf = cache.decode(layer, target.device, target.dtype, target.shape[0], tail=q.peek().shape[1])
        del target
        stats["deferred_calls"] = stats.get("deferred_calls", 0) + 1
    if mode != "Joined":
        packet = cache.slot["blocks"][layer]
        if mode == "Direct QK":
            images = [(packet.k_items[j], packet.v_items[j])
                      for j, seg in enumerate(packet.segments) if seg.kind == "image"]
            compatible = _ring_pair if cache.config.ring else _affine_pair
        else:
            positions = cache.slot["pe_slices"] or {}
            images = [(packet.k_items[j], packet.v_items[j], positions[j]) for j in positions]
            compatible = _compatible_image
        inputs = q.peek(), k.peek(), v.peek()
        can_run = (heads == 32 and len(images) == 2 and
                   buf.shape == (1, 2, buf.shape[2], 32, 128) and buf.dtype == torch.bfloat16
                   and buf.is_contiguous() and all(compatible(*img, buf.device) for img in images) and
                   all(t.shape == (1, 4096, 32, 128) and t.dtype == torch.bfloat16
                       and t.is_contiguous() and t.device == buf.device for t in inputs))
        if can_run:
            try:
                if mode == "Direct QK" and cache.config.ring:
                    from .ring_score import attend_ring
                    out = attend_ring(*inputs, images, buf)
                elif mode == "Direct QK":
                    from .affine_score import attend_affine
                    out = attend_affine(*inputs, images, buf)
                else:
                    from .direct_attention import attend
                    out = attend(*inputs, images, buf, mode == "Direct KV")
            except _TRITON_ERRORS as exc:
                logger.warning("AFKV: direct attention failed to compile. Using Joined. %s", exc)
            else:
                q.take()
                k.take()
                v.take()
                stats["direct_calls"] = stats.get("direct_calls", 0) + 1
                return out
        else:
            logger.warning("AFKV: incompatible target layout. Using Joined.")
        ctx["attention"] = "Joined"
        stats["direct_disabled"] = True
        stats["fallback"] = "Joined"
        buf = cache.decode(layer, buf.device, buf.dtype, 1, tail=q.peek().shape[1])
    stats["joined_calls"] = stats.get("joined_calls", 0) + 1
    return _joined(q, k, v, heads, buf, opts, kwargs)

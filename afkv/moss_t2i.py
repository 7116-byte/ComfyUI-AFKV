"""Stream MOSS T2I projections in row bands and consume KV in independent head groups.

RoPE positions are sliced from the native full table. No attention windowing:
each query head still sees every image and text token. The query buffer is
reused for the output only after a head group has finished reading it.
"""
from dataclasses import replace
import logging

import torch
import comfy.model_management
import comfy.ops
import comfy.quant_ops
import comfy.patcher_extension
from comfy.ldm.moss_image import model as moss
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

from .backend import decode_image_direct_blhd, encode_image_direct_blhd, resolve_backend
from .codec_pytorch import ConvRotPacked, RawBF16Segment
from .dynamic_k import DYN_DM_WRAPPER_KEY
from .optimized import _compress, moss_attention

logger = logging.getLogger("ComfyUI-AFKV")


def _heads(packet, start, stop):
    if isinstance(packet, RawBF16Segment):
        return RawBF16Segment(packet.tensor[:, start:stop])
    batch, total, h, w, d = packet.shape_bhhwd
    shape = (batch, stop - start, h, w, d)

    def subset(t):
        return t[:, start:stop].contiguous() if t is not None else None

    if isinstance(packet, ConvRotPacked):
        return replace(packet, shape_bhhwd=shape, packed=subset(packet.packed), scale=subset(packet.scale))

    def blocks(t):
        return subset(t.unflatten(0, (batch, total, (h // 3) * (w // 3)))).flatten(0, 2)

    return replace(packet, shape_bhhwd=shape,
                   centers_bf16=blocks(packet.centers_bf16), w_buf=blocks(packet.w_buf),
                   u_buf=blocks(packet.u_buf), scales_fp16=blocks(packet.scales_fp16),
                   bnd_right_bf16=subset(packet.bnd_right_bf16),
                   bnd_bottom_bf16=subset(packet.bnd_bottom_bf16),
                   edges=_heads(packet.edges, start, stop) if packet.edges is not None else None)


def _project(block, x, mod, positions, inplace=False):
    y = moss.modulate(x, block.norm1, mod, 0, None)
    if block.fused_qkv:
        q, k, v = block.proj["qkv"](y).chunk(3, dim=-1)
    else:
        q, k, v = (block.proj[name](y) for name in ("q", "k", "v"))
    del y
    q, k, v = (t.unflatten(-1, (block.num_heads, 128)) for t in (q, k, v))
    qs, _, qstream = comfy.ops.cast_bias_weight(block.q_norm, q, offloadable=True)
    ks, _, kstream = comfy.ops.cast_bias_weight(block.k_norm, k, offloadable=True)
    try:
        rotate = comfy.quant_ops.ck.rms_rope_split_half_ if inplace else comfy.quant_ops.ck.rms_rope_split_half
        q, k = rotate(q, k, positions, qs, ks, block.q_norm.eps)
    finally:
        comfy.ops.uncast_bias_weight(block.q_norm, qs, None, qstream)
        comfy.ops.uncast_bias_weight(block.k_norm, ks, None, kstream)
    return q, k, v


def _ffn(block, x, mod, balanced=False):
    # Bound the 2*ffn_dim activation, which can dominate the block peak.
    for part in (x.chunk(2, dim=1) if balanced else x.split(2048, dim=1)):
        y = moss.modulate(part, block.norm2, mod, 3, None)
        y = block.proj["ffn_up_gate"](y)
        moss.residual(part, comfy.ops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5, None)
        del y
    return x


def _stream(block, args, h, w, cfg, backend, stats):
    x, pe, mod = args["img"], args["pe"], args["mod"]
    batch, length, dim = x.shape
    heads = block.num_heads
    q = x.new_empty((batch, length, heads, 128))
    bands = []
    # Keep complete 3x3 blocks together, with up to two remainder rows in the last band.
    rows = max(3, min(1536 // w // 3, h // 6) * 3)
    start = 0
    while start < h:
        stop = min(h, start + rows)
        if h - stop < 3:
            stop = h
        lo, hi = start * w, stop * w
        rot = pe[:, lo:hi]
        qb, kb, vb = _project(block, x[:, lo:hi], mod, rot)
        q[:, lo:hi].copy_(qb)
        del qb
        mode = "split_half" if cfg.k_compression != "OFF" else "none"
        inv = rot.transpose(-1, -2).contiguous() if mode != "none" else None
        pk = encode_image_direct_blhd(kb, stop-start, w, cfg.k_mode_internal, backend, inv, mode, cfg.compact_edges)
        pv = encode_image_direct_blhd(vb, stop-start, w, cfg.v_mode_internal, backend)
        bands.append((lo, hi, pk, pv))
        del kb, vb, inv
        start = stop
    end = h * w
    if length > end:
        qt, kt, vt = _project(block, x[:, end:], mod, pe[:, end:])
        q[:, end:].copy_(qt)
        del qt
    group = max(1, heads // 3)
    for a in range(0, heads, group):
        b = min(a + group, heads)
        k = x.new_empty((batch, length, b-a, 128))
        v = torch.empty_like(k)
        for lo, hi, pk, pv in bands:
            rot = pe[:, lo:hi] if mode != "none" else None
            decode_image_direct_blhd(_heads(pk, a, b), k[:, lo:hi], backend, rot, mode)
            decode_image_direct_blhd(_heads(pv, a, b), v[:, lo:hi], backend)
        if length > end:
            k[:, end:].copy_(kt[:, :, a:b])
            v[:, end:].copy_(vt[:, :, a:b])
        inputs = [AttentionTensorContainer(t.flatten(2)) for t in (q[:, :, a:b], k, v)]
        del k, v
        out = optimized_attention(*inputs, b-a, mask=None, transformer_options=args["transformer_options"],
                                  preferred_attention=block.comfy_attention)
        q[:, :, a:b].copy_(out.unflatten(-1, (b-a, 128)))
        del inputs, out

    stats["invocations"] += 1
    stats["bands"], stats["group_heads"] = len(bands), group
    bands.clear()
    return q.flatten(2)


def attach_t2i(mp, config):
    fast = config.compression_scope == "1024 Optimized"
    adaptive = config.k_function == "AFKV"
    stats = {"invocations": 0, "skipped": 0}
    mp.model_options.setdefault("transformer_options", {})["_afkv_dynamic_state"] = stats

    def wrapper(executor, x, timestep, context, transformer_options=None, **kwargs):
        opts = transformer_options or {}
        dm = executor.class_obj
        h, w = x.shape[-2:]
        conditioned = (kwargs.get("ref_latents") or kwargs.get("ref_kv") is not None
                       or kwargs.get("context_attention_bias") is not None)
        if (comfy.model_management.in_training or not torch.is_inference_mode_enabled()
                or opts.get("optimized_attention_override") is not None
                or opts.get("patches_replace", {}).get("dit")
                or (not adaptive and (conditioned or min(h, w) < 6
                    or (fast and ((h, w) != (64, 64) or not x.is_cuda))))):
            if not stats["skipped"]:
                logger.warning("AFKV MOSS: unsupported input, device, training or hooks. Using native blocks.")
            stats["skipped"] += 1
            return executor(x, timestep, context, transformer_options=opts, **kwargs)
        backend = resolve_backend(config.backend, device=x.device) if not config.is_noop else "PyTorch"
        if conditioned:
            # Keep the native text mask, reference modulation and KV concatenation.
            def attention(fn, q, k, v, heads, **kw):
                if "block_index" in kw["transformer_options"] and q.shape[1] >= h * w + context.shape[1]:
                    n = h * w
                    keys = k[:, :n].unflatten(-1, (heads, 128))
                    values = v[:, :n].unflatten(-1, (heads, 128))
                    query = q[:, :n].unflatten(-1, (heads, 128)) if config.k_compression == "K20" else None
                    _compress(keys, values, config, backend, query=query, grid=(h, w))
                    stats["invocations"] += 1
                return fn(q, k, v, heads, **kw)
            opts = dict(opts, optimized_attention_override=attention)
            return executor(x, timestep, context, transformer_options=opts, **kwargs)

        inverse = None

        def process(args, extra):
            nonlocal inverse
            block = dm.layers[args["transformer_options"]["block_index"]]
            if fast:
                if inverse is None and config.needs_inverse_rope:
                    inverse = args["pe"][:, :h * w].transpose(-1, -2).contiguous()
                out = moss_attention(block, args, config, backend, stats, inverse, (h, w))
            else:
                out = _stream(block, args, h, w, config, backend, stats)
            image = moss.residual(args["img"], block.proj["o"](out), args["mod"], 2, None)
            del out
            return {"img": _ffn(block, image, args["mod"], balanced=fast and h * w <= 4096)}

        replacements = {("single_block", i): process for i in range(len(dm.layers))}
        opts = dict(opts, patches_replace=dict(opts.get("patches_replace", {}), dit=replacements))
        return executor(x, timestep, context, transformer_options=opts, **kwargs)

    mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, DYN_DM_WRAPPER_KEY, wrapper)

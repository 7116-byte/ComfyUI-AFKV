"""Opt-in path for the 64x64 image token grid. Only quantize image KV."""
from contextvars import ContextVar
import logging

import torch
import comfy.model_management
import comfy.patcher_extension
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

from .backend import decode_image_direct_blhd, encode_image_direct_blhd, resolve_backend
from . import affine, ring, square
from .prefix_attention import consume, fill_attention, select_mode
from .cache_qwen import attach_qwen_persistent_cache, ensure_qwen_native_cleanup
from .dynamic_k import DYN_DM_WRAPPER_KEY

logger = logging.getLogger("ComfyUI-AFKV")


def _compress(k, v, cfg, backend, rotation="none", pe=None, inv=None, query=None, *, pre_rope=False):
    if cfg.square:
        square.encode(k, cfg.k_compression, backend, query, transient=True, pre_rope=pre_rope)
    elif cfg.at_hook:
        codec = ring if cfg.ring else affine
        codec.encode(k, cfg.k_compression, backend, transient=True)
    elif cfg.k_compression != "OFF":
        if not cfg.needs_inverse_rope:
            rotation, pe, inv = "none", None, None
        pk = encode_image_direct_blhd(k, 64, 64, cfg.k_mode_internal, backend, inv,
                                     rotation, cfg.compact_edges, jacobi=True)
        decode_image_direct_blhd(pk, k, backend, pe, rotation)
        del pk
    if cfg.v_quantization != "BF16":
        pv = encode_image_direct_blhd(v, 64, 64, cfg.v_mode_internal, backend)
        decode_image_direct_blhd(pv, v, backend)


def moss_attention(block, args, cfg, backend, stats, inv):
    from .moss_t2i import _project
    q, k, v = _project(block, args["img"], args["mod"], args["pe"], inplace=True)
    _compress(k[:, :4096], v[:, :4096], cfg, backend, "split_half", args["pe"][:, :4096], inv,
              query=q[:, :4096] if cfg.k_compression == "K20" else None)
    inputs = [AttentionTensorContainer(t.flatten(2)) for t in (q, k, v)]
    del q, k, v
    stats["invocations"] += 1
    return optimized_attention(*inputs, block.num_heads, mask=None, transformer_options=args["transformer_options"],
                               preferred_attention=block.comfy_attention)


def _tiled_mlp(original, active):
    def forward(x):
        if active.get() is None or x.shape[1] <= 2048:
            return original(x)
        # Each FFN row is independent. Bound the much larger gated intermediates.
        return torch.cat([original(chunk) for chunk in x.split(2048, dim=1)], dim=1)
    return forward


def _qwen_attention(original, active, cfg, stats):
    def forward(x, pe, attn_fn, prefix_len, transformer_options=None):
        ctx = active.get()
        opts = transformer_options or {}
        if ctx is not None and "fill_cache" in ctx and prefix_len == x.shape[1]:
            return original(x, pe, fill_attention(ctx, opts, stats, x.device), prefix_len, opts)
        if ctx is not None and ctx.get("pending") is not None:
            cache, layer, buf = ctx.pop("pending")
            if prefix_len != 0 or layer != opts["block_index"] or x.shape[1] != 4096:
                raise RuntimeError("AFKV: target and deferred Qwen prefix do not match")

            def paired(q, k, v, heads, **kwargs):
                return consume(q, k, v, heads, cache, layer, buf, ctx, stats, opts, **kwargs)

            return original(x, pe, paired, prefix_len, opts)
        if ctx is None or ctx["pair"] or x.shape[1] - prefix_len != 4096:
            return original(x, pe, attn_fn, prefix_len, opts)
        # Handle only the newly projected target, before native prefix concatenation.
        pos = pe[:, -4096:]
        if cfg.needs_inverse_rope and ctx["inv"] is None:
            ctx["inv"] = pos.transpose(-1, -2).contiguous()

        def target(q, k, v, heads, **kwargs):
            _compress(k.peek()[:, -4096:], v.peek()[:, -4096:], cfg, ctx["backend"],
                      "interleaved", pos, ctx["inv"], q.peek()[:, -4096:] if cfg.k_compression == "K20" else None)
            stats["invocations"] += 1
            return attn_fn(q, k, v, heads, **kwargs)
        return original(x, pe, target, prefix_len, opts)
    return forward


def _first_sigma(opts):
    schedule, current = opts.get("sample_sigmas"), opts.get("sigmas")
    if not (isinstance(schedule, torch.Tensor) and isinstance(current, torch.Tensor)
            and schedule.numel() and current.numel()):
        return False
    return bool((current == schedule.flatten()[0].to(current)).all())


def attach_optimized(mp, model_type, cfg, telemetry, qwen_attention="Standard"):
    if model_type == "moss_image":
        from .moss_t2i import attach_t2i
        attach_t2i(mp, cfg)
        return
    dm = mp.model.diffusion_model
    qwen = model_type == "qwen_image21"
    blocks = "transformer_blocks" if qwen else "blocks"
    mlp = "img_mlp" if qwen else "mlp"
    roots = [f"diffusion_model.{blocks}.{i}" for i in range(len(getattr(dm, blocks)))]
    if any(f"{r}.{m}.forward" in mp.object_patches for r in roots for m in (mlp, "attn")):
        logger.warning("AFKV 1024: existing attention or FFN patch, leaving model unchanged.")
        return

    stats = {"invocations": 0, "skipped": 0}
    active = ContextVar("afkv_1024", default=None)
    mp.model_options.setdefault("transformer_options", {})["_afkv_dynamic_state"] = stats

    def krea_patch(q, k, v, pe, attn_mask, extra_options):
        start, end = extra_options["img_slice"]
        if end - start == 4096:
            if active.get().get("protect_first"):
                stats["protected_calls"] = stats.get("protected_calls", 0) + 1
                return {}
            # Normalized image rows, before RoPE and before KV head replication.
            _compress(k[:, :, start:end].transpose(1, 2), v[:, :, start:end].transpose(1, 2),
                      cfg, active.get()["backend"], pre_rope=True,
                      query=q[:, :, start:end].transpose(1, 2) if cfg.k_compression == "K20" else None)
            stats["invocations"] += 1
        return {}

    def wrapper(executor, x, t, context, first, second, transformer_options, **kwargs):
        refs = first if qwen else second
        size = 64 if qwen else 64 * dm.patch
        opts = transformer_options or {}
        patches = opts.get("patches", {})
        if (not x.is_cuda or (not refs and x.shape[-2:] != (size, size)) or comfy.model_management.in_training
                or not torch.is_inference_mode_enabled() or (refs and (not qwen or len(refs) != 2))
                or ((cfg.at_hook or cfg.k_function == "AFKV") and refs and (x.shape[-2:] != (64, 64) or any(r.shape[-2:] != (64, 64) for r in refs)))
                or opts.get("optimized_attention_override") is not None
                or opts.get("patches_replace", {}).get("dit")
                or any(patches.get(name) for name in ("post_input", "attn1_patch", "single_block"))):
            if not stats["skipped"]:
                logger.warning("AFKV 1024: unsupported input, device, training or hooks. Using native blocks.")
            stats["skipped"] += 1
            return executor(x, t, context, first, second, opts, **kwargs)
        backend = resolve_backend(cfg.backend, device=x.device) if not cfg.is_noop else "PyTorch"
        ctx = {"pair": bool(refs), "backend": backend, "inv": None}
        if not qwen and cfg.ring and cfg.krea_first_step and cfg.v_quantization == "BF16":
            ctx["protect_first"] = _first_sigma(opts)
        if qwen and refs and not cfg.is_noop and qwen_attention != "Standard":
            ctx["attention"] = select_mode(qwen_attention, x, refs, cfg, backend, stats)
        token = active.set(ctx)
        try:
            if not qwen:
                opts = dict(opts, patches=dict(patches, attn1_patch=[krea_patch]))
            output = executor(x, t, context, first, second, opts, **kwargs)
            if ctx.get("pending") is not None:
                raise RuntimeError("AFKV: Qwen attention patch was bypassed")
            return output
        finally:
            active.reset(token)

    mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, DYN_DM_WRAPPER_KEY, wrapper)
    for root in roots:
        path = f"{root}.{mlp}.forward"
        patch = _tiled_mlp(mp.get_model_object(path), active)
        patch._afkv_previous_patch = None
        mp.add_object_patch(path, patch)
        if qwen:
            path = f"{root}.attn.forward"
            patch = _qwen_attention(mp.get_model_object(path), active, cfg, stats)
            patch._afkv_previous_patch = None
            mp.add_object_patch(path, patch)
    if qwen:
        if cfg.is_noop:
            ensure_qwen_native_cleanup(mp)
        else:
            attach_qwen_persistent_cache(mp, cfg, telemetry, active=active)

"""Quantize image KV on each model’s native token grid."""
from contextvars import ContextVar
import logging

import torch
import comfy.model_management
import comfy.patcher_extension
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

from .backend import decode_image_direct_blhd, encode_image_direct_blhd, resolve_backend
from . import affine, ring, square
from .prefix_attention import consume, fill_attention, select_mode
from .cache_qwen import _build_qwen_prefix_segments, attach_qwen_persistent_cache, ensure_qwen_native_cleanup
from .dynamic_k import DYN_DM_WRAPPER_KEY

logger = logging.getLogger("ComfyUI-AFKV")


def _convrot(x, mode, backend):
    # Each token has its own scale. Limit temporary packets on large canvases.
    limit = 262144 if backend == "Triton" else 32768
    length = max(1, limit // (x.shape[0] * x.shape[2]))
    for part in x.split(length, dim=1):
        packet = encode_image_direct_blhd(part, 1, part.shape[1], mode, backend)
        decode_image_direct_blhd(packet, part, backend)
        del packet


def _compress(k, v, cfg, backend, rotation="none", pe=None, inv=None, query=None, *, pre_rope=False, grid=(64, 64)):
    if cfg.square:
        square.encode(k, cfg.k_compression, backend, query, transient=True, pre_rope=pre_rope, grid=grid)
    elif cfg.at_hook:
        codec = ring if cfg.ring else affine
        codec.encode(k, cfg.k_compression, backend, transient=True)
    elif cfg.needs_inverse_rope:
        pk = encode_image_direct_blhd(k, *grid, cfg.k_mode_internal, backend, inv,
                                     rotation, cfg.compact_edges, jacobi=True)
        decode_image_direct_blhd(pk, k, backend, pe, rotation)
        del pk
    elif cfg.k_compression != "OFF":
        _convrot(k, cfg.k_mode_internal, backend)
    if cfg.v_quantization != "BF16":
        _convrot(v, cfg.v_mode_internal, backend)


def moss_attention(block, args, cfg, backend, stats, inv, grid):
    from .moss_t2i import _project
    q, k, v = _project(block, args["img"], args["mod"], args["pe"], inplace=args["img"].is_cuda)
    n = grid[0] * grid[1]
    _compress(k[:, :n], v[:, :n], cfg, backend, "split_half", args["pe"][:, :n], inv,
              query=q[:, :n] if cfg.k_compression == "K20" else None, grid=grid)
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
        out = torch.empty_like(x)
        for dst, chunk in zip(out.split(2048, dim=1), x.split(2048, dim=1)):
            dst.copy_(original(chunk))
        return out
    return forward


def _qwen_attention(original, active, cfg, stats):
    def forward(x, pe, attn_fn, prefix_len, transformer_options=None):
        ctx = active.get()
        opts = transformer_options or {}
        if ctx is None:
            return original(x, pe, attn_fn, prefix_len, opts)
        n = ctx["target_len"]
        if "fill_cache" in ctx and prefix_len == x.shape[1]:
            return original(x, pe, fill_attention(ctx, opts, stats, x.device), prefix_len, opts)
        if ctx.get("pending") is not None:
            cache, layer, buf = ctx.pop("pending")
            if prefix_len != 0 or layer != opts["block_index"] or x.shape[1] != n:
                raise RuntimeError("AFKV: target and deferred Qwen prefix do not match")

            def paired(q, k, v, heads, **kwargs):
                return consume(q, k, v, heads, cache, layer, buf, ctx, stats, opts, **kwargs)

            return original(x, pe, paired, prefix_len, opts)
        if ctx["pair"]:
            # Without a resident cache Comfy runs [text, refs, target] together.
            if prefix_len and x.shape[1] == prefix_len + n and "images" in ctx:
                def references(q, k, v, heads, **kwargs):
                    for seg in ctx["images"]:
                        sl = slice(seg.start, seg.end)
                        _compress(k.peek()[:, sl], v.peek()[:, sl], cfg, ctx["backend"],
                                  query=q.peek()[:, sl] if cfg.k_compression == "K20" else None,
                                  grid=(seg.H, seg.W))
                    stats["invocations"] += 1
                    return attn_fn(q, k, v, heads, **kwargs)
                return original(x, pe, references, prefix_len, opts)
            return original(x, pe, attn_fn, prefix_len, opts)
        if x.shape[1] - prefix_len != n:
            return original(x, pe, attn_fn, prefix_len, opts)
        # Handle only the newly projected target, before native prefix concatenation.
        pos = pe[:, -n:]
        if cfg.needs_inverse_rope and ctx["inv"] is None:
            ctx["inv"] = pos.transpose(-1, -2).contiguous()

        def target(q, k, v, heads, **kwargs):
            _compress(k.peek()[:, -n:], v.peek()[:, -n:], cfg, ctx["backend"],
                      "interleaved", pos, ctx["inv"], q.peek()[:, -n:] if cfg.k_compression == "K20" else None,
                      grid=ctx["grid"])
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
        logger.warning("AFKV: existing attention or FFN patch, leaving model unchanged.")
        return

    stats = {"invocations": 0, "skipped": 0}
    adaptive = cfg.k_function == "AFKV"
    active = ContextVar("afkv_image", default=None)
    mp.model_options.setdefault("transformer_options", {})["_afkv_dynamic_state"] = stats
    patch_size = 1 if qwen else dm.patch

    def grid_of(latent):
        h, w = latent.shape[-2:]
        return (h + patch_size - 1) // patch_size, (w + patch_size - 1) // patch_size

    def krea_patch(q, k, v, pe, attn_mask, extra_options):
        start, end = extra_options["img_slice"]
        ctx = active.get()
        if ctx.get("protect_first"):
            stats["protected_calls"] = stats.get("protected_calls", 0) + 1
            return {}
        # Target first, then optional references. Never form a tile across images.
        grids = [ctx["grid"]]
        if extra_options.get("reference_image_num_tokens"):
            grids.extend(ctx["ref_grids"])
        if sum(h * w for h, w in grids) != end - start:
            raise RuntimeError("AFKV: Krea2 image rows do not match the patch grids")
        for grid in grids:
            stop = start + grid[0] * grid[1]
            _compress(k[:, :, start:stop].transpose(1, 2), v[:, :, start:stop].transpose(1, 2),
                      cfg, ctx["backend"], pre_rope=True, grid=grid,
                      query=q[:, :, start:stop].transpose(1, 2) if cfg.k_compression == "K20" else None)
            start = stop
        stats["invocations"] += 1
        return {}

    def wrapper(executor, x, t, context, first, second, transformer_options, **kwargs):
        refs = first if qwen else second
        grid = grid_of(x)
        ref_grids = [grid_of(r) for r in refs or ()]
        legacy_skip = not adaptive and (
            not x.is_cuda or (not refs and x.shape[-2:] != (64 * patch_size, 64 * patch_size))
            or (refs and (not qwen or len(refs) != 2))
            or (cfg.at_hook and refs and any(g != (64, 64) for g in [grid] + ref_grids)))
        opts = transformer_options or {}
        patches = opts.get("patches", {})
        if (legacy_skip or comfy.model_management.in_training or not torch.is_inference_mode_enabled()
                or opts.get("optimized_attention_override") is not None
                or opts.get("patches_replace", {}).get("dit")
                or any(patches.get(name) for name in ("post_input", "attn1_patch", "single_block"))):
            if not stats["skipped"]:
                logger.warning("AFKV: unsupported input, device, training or hooks. Using native blocks.")
            stats["skipped"] += 1
            return executor(x, t, context, first, second, opts, **kwargs)
        backend = resolve_backend(cfg.backend, device=x.device) if not cfg.is_noop else "PyTorch"
        ctx = {"pair": bool(refs), "backend": backend, "inv": None, "grid": grid,
               "target_len": grid[0] * grid[1], "ref_grids": ref_grids}
        if adaptive and qwen and refs:
            segments, _ = _build_qwen_prefix_segments(context.shape[1], refs, second or [])
            ctx["images"] = [s for s in segments if s.kind == "image"]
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

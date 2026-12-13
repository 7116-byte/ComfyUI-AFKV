"""Experimental Dynamic K (and V) compression hooks for Krea2, MOSS-Image, and Qwen Image 2.1.

Invariants (verified directly against local ComfyUI model sources):
  - Krea2 (`comfy/ldm/krea2/model.py`):
      Hooks `attn1_patch` (Post-QKNorm, Pre-RoPE, 12 KV heads BEFORE 4:1 GQA expansion to 48 heads).
      Target image tokens sit at `[text_len : text_len + H*W]` in `[B, 12, L, 128]`.
  - MOSS-Image (`comfy/ldm/moss_image/model.py`):
      Hooks `optimized_attention_override` while delegating directly to native `original_func`
      (`comfy_kitchen_int8` preserved!).
      Target image tokens sit FIRST at `[0 : H*W]` in `[B, L, dim]` (text follows at `[H*W : H*W+tlen]`,
      ref_kv follows after text — never double-compressed!).
      Uses native `dm.rope(...)[:, :H*W]` for bit-exact split-half inverse/forward RoPE fused into Triton.
  - Qwen Image 2.1 (`comfy/ldm/qwen_image21/model.py`):
      Hooks `optimized_attention_override` (NEVER `attn1_patch` / `patches_replace.dit`),
      preserving `model.can_cache_prefix() == True` under `All` scope!
      Target image tokens sit LAST at `[L - H*W : L]` strictly when `q_len == H*W and L == prefix_len + H*W`
      (so prefix-fill and causal text/ref segments are NEVER touched!).
      Uses native `dm.pe_embedder(...)` for bit-exact interleaved inverse/forward RoPE fused into Triton.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import torch

from .backend import (
    decode_image_direct_blhd,
    decode_image_tensor,
    encode_image_direct_blhd,
    encode_image_tensor,
    resolve_backend,
)
from .specs import AFKVConfig

logger = logging.getLogger("ComfyUI-AFKV")

DYN_DM_WRAPPER_KEY = "comfyui_afkv_dynamic_dm_ctx"


def _roundtrip_bhhwd(x_bhhwd: torch.Tensor, mode: str, backend: str) -> torch.Tensor:
    if mode == "bf16":
        return x_bhhwd
    pkt = encode_image_tensor(x_bhhwd, mode=mode, backend=backend)
    return decode_image_tensor(pkt, out_dtype=x_bhhwd.dtype, backend=backend)


def _roundtrip_blhd_inplace(
    x_blhd: torch.Tensor,
    H: int,
    W: int,
    mode: str,
    backend: str,
    pe: Optional[torch.Tensor] = None,
    pe_inv: Optional[torch.Tensor] = None,
    rope_mode: str = "none",
    compact_edges: bool = False,
) -> None:
    """In-place encode+decode of `[B, H*W, nh, 128]` using fused RoPE when `pe` is provided."""
    if mode == "bf16":
        return
    pkt = encode_image_direct_blhd(
        x_blhd,
        H,
        W,
        mode=mode,
        backend=backend,
        pe_inv=pe_inv,
        rope_mode=rope_mode if pe_inv is not None else "none",
        compact_edges=compact_edges,
    )
    decode_image_direct_blhd(
        pkt,
        x_blhd,
        backend=backend,
        pe=pe,
        rope_mode=rope_mode if pe is not None else "none",
    )


def _compute_qwen_target_pe(
    model: Any,
    H: int,
    W: int,
    pos: int,
    device: torch.device,
) -> torch.Tensor:
    """Match `QwenImage21Transformer2DModel.build_sequence` target RoPE table exactly."""
    hh = torch.arange(H, device=device, dtype=torch.float32) - (H - H // 2)
    ww = torch.arange(W, device=device, dtype=torch.float32) - (W - W // 2)
    ids = torch.stack(
        [
            torch.full((H, W), float(pos), device=device, dtype=torch.float32),
            hh[:, None].expand(H, W),
            ww[None, :].expand(H, W),
        ],
        dim=-1,
    ).flatten(0, 1)
    return model.pe_embedder(ids.unsqueeze(0)).transpose(1, 2).contiguous()  # (1, H*W, 1, 64, 2, 2)


def attach_dynamic_k_hooks(mp: Any, model_type: str, config: AFKVConfig) -> None:
    """Attach experimental dynamic K (and independent V) hooks onto a cloned ModelPatcher."""
    import comfy.patcher_extension

    state: Dict[str, Any] = {
        "H": 0,
        "W": 0,
        "text_len": 0,
        "prefix_len": 0,
        "key": None,
        "pe": None,
        "pe_inv": None,
        "invocations": 0,
        "last_kv_heads": 0,
    }
    # Expose lightweight diagnostic hook for verification tests
    mp.model_options.setdefault("transformer_options", {})["_afkv_dynamic_state"] = state

    if model_type == "krea2":
        patch_sz = int(getattr(mp.model.diffusion_model, "patch", 2))

        def dm_wrapper(executor, x, timestep, context, *args, **kwargs):
            state["H"] = (int(x.shape[-2]) + patch_sz - 1) // patch_sz
            state["W"] = (int(x.shape[-1]) + patch_sz - 1) // patch_sz
            state["text_len"] = int(context.shape[-2])
            return executor(x, timestep, context, *args, **kwargs)

        def krea2_attn1_patch(q, k, v, pe=None, attn_mask=None, extra_options={}):
            # Verified Krea2 attn1_patch: k, v are [B, kvheads=12, L, 128], POST-QKNorm, PRE-RoPE, PRE-GQA!
            H, W = state["H"], state["W"]
            img_slice = extra_options.get("img_slice") if isinstance(extra_options, dict) else None
            tlen = int(img_slice[0]) if img_slice is not None else state["text_len"]
            img_len = H * W
            if img_len == 0 or tlen + img_len > k.shape[2]:
                return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}

            B, nh, L, D = k.shape
            if D != 128:
                return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}

            state["invocations"] += 1
            state["last_kv_heads"] = int(nh)
            backend = resolve_backend(config.backend, device=k.device)

            if config.k_compression != "OFF":
                k = k.clone()
                k_img = k[:, :, tlen : tlen + img_len, :].reshape(B, nh, H, W, D).contiguous()
                k_hat = _roundtrip_bhhwd(k_img, config.k_mode_internal, backend)
                k[:, :, tlen : tlen + img_len, :] = k_hat.reshape(B, nh, img_len, D)
            if config.v_quantization != "BF16":
                v = v.clone()
                v_img = v[:, :, tlen : tlen + img_len, :].reshape(B, nh, H, W, D).contiguous()
                v_hat = _roundtrip_bhhwd(v_img, config.v_mode_internal, backend)
                v[:, :, tlen : tlen + img_len, :] = v_hat.reshape(B, nh, img_len, D)
            return {"q": q, "k": k, "v": v, "pe": pe, "attn_mask": attn_mask}

        krea2_attn1_patch._is_afkv_patch = True  # type: ignore[attr-defined]
        mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, DYN_DM_WRAPPER_KEY, dm_wrapper)
        mp.set_model_attn1_patch(krea2_attn1_patch)
        return

    def clear_positions(executor, *args, **kwargs):
        try:
            return executor(*args, **kwargs)
        finally:
            state.update(key=None, pe=None, pe_inv=None, H=0, W=0)

    mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, DYN_DM_WRAPPER_KEY, clear_positions)

    if model_type == "moss_image":
        def dm_wrapper(
            executor,
            x,
            timestep,
            context,
            transformer_options={},
            ref_latents=[],
            ref_latents_method=None,
            ref_kv=None,
            **kwargs,
        ):
            H, W = int(x.shape[-2]), int(x.shape[-1])
            tlen = int(context.shape[1])
            has_refs = len(ref_latents) > 0 or ref_kv is not None
            f_off = -tlen if has_refs and ref_latents_method != "index_timestep_zero_text_start" else 0
            rope_opts = transformer_options.get("rope_options", {})
            rope_key = tuple(sorted(rope_opts.items())) if isinstance(rope_opts, dict) else ()
            key = (H, W, tlen, f_off, rope_key, str(x.device))
            if state.get("key") != key:
                state["key"] = key
                state["H"], state["W"], state["text_len"] = H, W, tlen
                if config.k_compression != "OFF":
                    pe_full = executor.class_obj.rope(H, W, tlen, x.device, transformer_options, (), f_off)
                    pe_img = pe_full[:, : H * W].contiguous()
                    state["pe"] = pe_img
                    state["pe_inv"] = pe_img.transpose(-1, -2).contiguous()
                else:
                    state["pe"] = None
                    state["pe_inv"] = None
            return executor(
                x,
                timestep,
                context,
                transformer_options=transformer_options,
                ref_latents=ref_latents,
                ref_latents_method=ref_latents_method,
                ref_kv=ref_kv,
                **kwargs,
            )

        def moss_attn_override(original_func, *args, **kwargs):
            # Guard against MOSS TextEmbedder sub-blocks & preprocess_refs (neither sets block_index!)
            to = kwargs.get("transformer_options", {})
            if "block_index" not in to or state["H"] == 0:
                return original_func(*args, **kwargs)

            q, k, v, heads = args[0], args[1], args[2], args[3]
            skip_reshape = kwargs.get("skip_reshape", False)
            H, W = state["H"], state["W"]
            img_len = H * W

            k_is_atc = hasattr(k, "take") and hasattr(k, "tensor")
            v_is_atc = hasattr(v, "take") and hasattr(v, "tensor")
            kt = k.tensor if k_is_atc else k
            vt = v.tensor if v_is_atc else v

            # Target image tokens sit FIRST at [0 : H*W] in MOSS-Image!
            if skip_reshape:
                B, nh, L, D = kt.shape
                if D != 128 or img_len > L:
                    return original_func(*args, **kwargs)
                state["invocations"] += 1
                state["last_kv_heads"] = int(nh)
                backend = resolve_backend(config.backend, device=kt.device)
                if config.k_compression != "OFF":
                    kt = kt.clone()
                    k_img = kt[:, :, :img_len, :].permute(0, 2, 1, 3).contiguous()
                    _roundtrip_blhd_inplace(
                        k_img, H, W, config.k_mode_internal, backend,
                        pe=state["pe"], pe_inv=state["pe_inv"], rope_mode="split_half", compact_edges=config.compact_edges,
                    )
                    kt[:, :, :img_len, :] = k_img.permute(0, 2, 1, 3)
                    if k_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        k = AttentionTensorContainer(kt)
                    else:
                        k = kt
                if config.v_quantization != "BF16":
                    vt = vt.clone()
                    v_img = vt[:, :, :img_len, :].reshape(B, nh, H, W, D).contiguous()
                    vt[:, :, :img_len, :] = _roundtrip_bhhwd(v_img, config.v_mode_internal, backend).reshape(B, nh, img_len, D)
                    if v_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        v = AttentionTensorContainer(vt)
                    else:
                        v = vt
            else:
                B, L, dim = kt.shape
                nh = int(heads)
                D = dim // nh
                if D != 128 or img_len > L:
                    return original_func(*args, **kwargs)
                state["invocations"] += 1
                state["last_kv_heads"] = int(nh)
                backend = resolve_backend(config.backend, device=kt.device)
                if config.k_compression != "OFF":
                    kt = kt.clone()
                    k_view = kt[:, :img_len, :].view(B, img_len, nh, D)
                    _roundtrip_blhd_inplace(
                        k_view, H, W, config.k_mode_internal, backend,
                        pe=state["pe"], pe_inv=state["pe_inv"], rope_mode="split_half", compact_edges=config.compact_edges,
                    )
                    if k_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        k = AttentionTensorContainer(kt)
                    else:
                        k = kt
                if config.v_quantization != "BF16":
                    vt = vt.clone()
                    v_view = vt[:, :img_len, :].view(B, img_len, nh, D)
                    _roundtrip_blhd_inplace(v_view, H, W, config.v_mode_internal, backend)
                    if v_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        v = AttentionTensorContainer(vt)
                    else:
                        v = vt

            new_args = (q, k, v, heads) + args[4:]
            return original_func(*new_args, **kwargs)

        moss_attn_override._is_afkv_override = True  # type: ignore[attr-defined]
        mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, DYN_DM_WRAPPER_KEY, dm_wrapper)
        mp.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = moss_attn_override
        return

    if model_type == "qwen_image21":
        def dm_wrapper(executor, x, timestep, context, ref_latents=None, image_slots=None, transformer_options={}, **kwargs):
            H, W = int(x.shape[-2]), int(x.shape[-1])
            refs = list(ref_latents or [])
            tlen = int(context.shape[1])
            prefix_len = tlen + sum(int(r.shape[-2]) * int(r.shape[-1]) for r in refs)
            pos = tlen + sum(max(int(r.shape[-2]), int(r.shape[-1])) for r in refs)
            key = (H, W, prefix_len, pos, str(x.device))
            if state.get("key") != key:
                state["key"] = key
                state["H"], state["W"], state["text_len"], state["prefix_len"] = H, W, tlen, prefix_len
                if config.k_compression != "OFF":
                    pe_img = _compute_qwen_target_pe(executor.class_obj, H, W, pos, x.device)
                    state["pe"] = pe_img
                    state["pe_inv"] = pe_img.transpose(-1, -2).contiguous()
                else:
                    state["pe"] = None
                    state["pe_inv"] = None
            return executor(
                x,
                timestep,
                context,
                ref_latents=ref_latents,
                image_slots=image_slots,
                transformer_options=transformer_options,
                **kwargs,
            )

        def qwen_attn_override(original_func, *args, **kwargs):
            # Target image attention in BOTH cached & uncached Qwen 2.1 has:
            #   q_len == H*W AND L == prefix_len + H*W, with target tokens at [L - H*W : L].
            # Prefix-fill and causal text/ref segments always have L <= prefix_len, so they are NEVER touched!
            if state["H"] == 0:
                return original_func(*args, **kwargs)
            q, k, v, heads = args[0], args[1], args[2], args[3]
            skip_reshape = kwargs.get("skip_reshape", False)
            H, W = state["H"], state["W"]
            img_len = H * W
            expected_total = state["prefix_len"] + img_len

            qt = q.tensor if (hasattr(q, "take") and hasattr(q, "tensor")) else q
            k_is_atc = hasattr(k, "take") and hasattr(k, "tensor")
            v_is_atc = hasattr(v, "take") and hasattr(v, "tensor")
            kt = k.tensor if k_is_atc else k
            vt = v.tensor if v_is_atc else v

            if skip_reshape:
                B, nh, L, D = kt.shape
                q_len = int(qt.shape[2])
                if D != 128 or L != expected_total or q_len != img_len:
                    return original_func(*args, **kwargs)
                start = L - img_len
                state["invocations"] += 1
                state["last_kv_heads"] = int(nh)
                backend = resolve_backend(config.backend, device=kt.device)
                if config.k_compression != "OFF":
                    kt = kt.clone()
                    k_img = kt[:, :, start : start + img_len, :].permute(0, 2, 1, 3).contiguous()
                    _roundtrip_blhd_inplace(
                        k_img, H, W, config.k_mode_internal, backend,
                        pe=state["pe"], pe_inv=state["pe_inv"], rope_mode="interleaved", compact_edges=config.compact_edges,
                    )
                    kt[:, :, start : start + img_len, :] = k_img.permute(0, 2, 1, 3)
                    if k_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        k = AttentionTensorContainer(kt)
                    else:
                        k = kt
                if config.v_quantization != "BF16":
                    vt = vt.clone()
                    v_img = vt[:, :, start : start + img_len, :].reshape(B, nh, H, W, D).contiguous()
                    vt[:, :, start : start + img_len, :] = _roundtrip_bhhwd(v_img, config.v_mode_internal, backend).reshape(B, nh, img_len, D)
                    if v_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        v = AttentionTensorContainer(vt)
                    else:
                        v = vt
            else:
                B, L, dim = kt.shape
                nh = int(heads)
                D = dim // nh
                q_len = int(qt.shape[1])
                if D != 128 or L != expected_total or q_len != img_len:
                    return original_func(*args, **kwargs)
                start = L - img_len
                state["invocations"] += 1
                state["last_kv_heads"] = int(nh)
                backend = resolve_backend(config.backend, device=kt.device)
                if config.k_compression != "OFF":
                    kt = kt.clone()
                    k_view = kt[:, start : start + img_len, :].view(B, img_len, nh, D)
                    _roundtrip_blhd_inplace(
                        k_view, H, W, config.k_mode_internal, backend,
                        pe=state["pe"], pe_inv=state["pe_inv"], rope_mode="interleaved", compact_edges=config.compact_edges,
                    )
                    if k_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        k = AttentionTensorContainer(kt)
                    else:
                        k = kt
                if config.v_quantization != "BF16":
                    vt = vt.clone()
                    v_view = vt[:, start : start + img_len, :].view(B, img_len, nh, D)
                    _roundtrip_blhd_inplace(v_view, H, W, config.v_mode_internal, backend)
                    if v_is_atc:
                        from comfy.ldm.modules.attention import AttentionTensorContainer
                        v = AttentionTensorContainer(vt)
                    else:
                        v = vt

            new_args = (q, k, v, heads) + args[4:]
            return original_func(*new_args, **kwargs)

        qwen_attn_override._is_afkv_override = True  # type: ignore[attr-defined]
        mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, DYN_DM_WRAPPER_KEY, dm_wrapper)
        mp.model_options.setdefault("transformer_options", {})["optimized_attention_override"] = qwen_attn_override
        return

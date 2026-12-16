"""ComfyUI Node definition: AFKV Compression."""

from __future__ import annotations

import logging
from typing import Any, Tuple

from comfy_api.latest import io

from .afkv.cache_moss import MOSS_OUTER_KEY, attach_moss_persistent_cache
from .afkv.cache_qwen import QWEN_WRAPPER_KEY, attach_qwen_persistent_cache, ensure_qwen_native_cleanup
from .afkv.dynamic_k import DYN_DM_WRAPPER_KEY, attach_dynamic_k_hooks
from .afkv.model_compat import detect_model_info
from .afkv.specs import (
    AFKVConfig,
    BACKEND_OPTIONS,
    COMPRESSION_SCOPE_OPTIONS,
    K_COMPRESSION_OPTIONS,
    KEY_MODES,
    VALUE_MODES,
    V_QUANTIZATION_OPTIONS,
)
from .afkv.telemetry import AFKVCacheTelemetry

logger = logging.getLogger("ComfyUI-AFKV")
QWEN_ATTENTION = ("Standard", "Joined", "Direct V", "Direct KV", "Direct QK")


def _strip_prior_afkv_patches(mp: Any) -> None:
    """Remove any prior ComfyUI-AFKV wrappers/options from a cloned ModelPatcher so chaining is clean."""
    import comfy.patcher_extension
    for kind, key in (
        (comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, QWEN_WRAPPER_KEY),
        (comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, DYN_DM_WRAPPER_KEY),
        (comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, MOSS_OUTER_KEY),
        (comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, DYN_DM_WRAPPER_KEY),
    ):
        mp.remove_wrappers_with_key(kind, key)
    patches = getattr(mp, "object_patches", {})
    for key, fn in list(patches.items()):
        if hasattr(fn, "_afkv_previous_patch"):
            if fn._afkv_previous_patch is None:
                patches.pop(key)
            else:
                patches[key] = fn._afkv_previous_patch
    to = mp.model_options.get("transformer_options")
    if isinstance(to, dict):
        to.pop("_afkv_moss_ctx", None)
        to.pop("_afkv_dynamic_state", None)
        override = to.get("optimized_attention_override")
        if getattr(override, "_is_afkv_override", False):
            to.pop("optimized_attention_override", None)
        patches = to.get("patches")
        if isinstance(patches, dict) and "attn1_patch" in patches:
            patches["attn1_patch"] = [p for p in patches["attn1_patch"] if not getattr(p, "_is_afkv_patch", False)]
            if not patches["attn1_patch"]:
                patches.pop("attn1_patch", None)


def apply_afkv_compression(
    model: Any,
    k_compression: str = "Pro",
    v_quantization: str = "INT8 ConvRot",
    compression_scope: str = "Persistent Cache",
    backend: str = "Auto",
    sync_timing: bool = False,
    telemetry: AFKVCacheTelemetry | None = None,
    compact_edges: bool = False,
    qwen_attention: str = "Standard",
    k_function: str = "Rank-8",
    krea_first_step: bool = False,
) -> Any:
    """Configure independent key and value compression on a cloned ComfyUI model."""
    cfg = AFKVConfig(
        k_compression=k_compression,
        v_quantization=v_quantization,
        compression_scope=compression_scope,
        backend=backend,
        sync_timing=sync_timing,
        compact_edges=compact_edges,
        k_function=k_function,
        krea_first_step=krea_first_step,
    )
    cfg.validate()
    if cfg.at_hook and compact_edges:
        logger.warning("AFKV: Pro INT8 Borders only applies to Rank-8.")

    info = detect_model_info(model)
    mp = model.clone()
    _strip_prior_afkv_patches(mp)

    # K=OFF and V=BF16: strictly restore native ComfyUI behavior
    if cfg.is_noop and (cfg.k_function == "AFKV" or cfg.compression_scope not in ("MOSS T2I", "1024 Optimized")):
        if info.model_type == "qwen_image21":
            ensure_qwen_native_cleanup(mp)
        logger.info("[ComfyUI-AFKV] K=OFF, V=BF16 -> native model behavior preserved (%s).", info.class_name)
        return mp

    if info.model_type == "minimax_h3_image" and cfg.k_function == "AFKV":
        from .afkv.h3 import attach_h3
        return attach_h3(mp, cfg.k_compression, cfg)

    # Keep H3 out of the legacy 1.x hooks.
    if info.model_type in ("unsupported", "minimax_h3_image"):
        logger.warning(
            "[ComfyUI-AFKV] Unsupported model architecture '%s' (head_dim=%d); safely skipping AFKV.",
            info.class_name,
            info.head_dim,
        )
        return mp

    if info.head_dim != 128:
        logger.warning(
            "[ComfyUI-AFKV] Model '%s' has head_dim=%d != 128; safely skipping AFKV.",
            info.class_name,
            info.head_dim,
        )
        return mp

    # Model lacks persistent cache when Persistent Cache scope is selected -> SAFE SKIP (never silently enable Dynamic K!)
    if cfg.compression_scope == "Persistent Cache" and not info.has_persistent_cache:
        logger.warning(
            "[ComfyUI-AFKV] Model '%s' (%s) does not have a persistent reference KV cache. "
            "Safely skipping under Compression Scope='Persistent Cache' (will NOT silently enable Dynamic K). "
            "Select Compression Scope='Dynamic K' explicitly to run experimental dynamic K compression.",
            info.model_type,
            info.class_name,
        )
        return mp

    if cfg.compression_scope == "1024 Optimized":
        from .afkv.optimized import attach_optimized
        if qwen_attention not in QWEN_ATTENTION:
            raise ValueError("Unknown Qwen prefix attention mode")
        attach_optimized(mp, info.model_type, cfg, telemetry, qwen_attention)
        return mp

    if cfg.compression_scope == "MOSS T2I":
        if info.model_type != "moss_image":
            logger.warning("AFKV MOSS T2I only supports MOSS-Image. Using native model.")
            return mp
        from .afkv.moss_t2i import attach_t2i
        attach_t2i(mp, cfg)
        return mp

    # 1. Persistent reference-image KV cache (official: MOSS-Image ref_kv & Qwen Image 2.1 PrefixCache)
    if cfg.use_persistent and info.has_persistent_cache:
        if info.model_type == "qwen_image21":
            attach_qwen_persistent_cache(mp, cfg, telemetry=telemetry)
        elif info.model_type == "moss_image":
            attach_moss_persistent_cache(mp, cfg, telemetry=telemetry)
    elif info.model_type == "qwen_image21":
        # Dynamic K only on Qwen: make sure any prior AFKV PrefixCache is cleaned up
        ensure_qwen_native_cleanup(mp)

    # 2. Experimental dynamic K (and optional V) hooks
    if cfg.use_dynamic:
        if info.model_type != "krea2" and mp.model_options.get("transformer_options", {}).get("optimized_attention_override") is not None:
            logger.warning("AFKV: another attention override is active. Skipping Dynamic K.")
        elif info.supports_dynamic_k:
            attach_dynamic_k_hooks(mp, info.model_type, cfg)
        else:
            logger.warning(
                "[ComfyUI-AFKV] Model '%s' does not support experimental Dynamic K; skipping dynamic hook.",
                info.model_type,
            )

    logger.info(
        "[ComfyUI-AFKV] Configured model=%s | K=%s | V=%s | Scope=%s | Backend=%s",
        info.model_type,
        cfg.k_compression,
        cfg.v_quantization,
        cfg.compression_scope,
        cfg.backend,
    )
    return mp


class AFKVCompressionNode:
    """Keep existing 1.x workflows on their original algorithms and widget order."""

    DEPRECATED = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "K Compression": (list(K_COMPRESSION_OPTIONS), {"default": "Pro"}),
                "V Quantization": (list(V_QUANTIZATION_OPTIONS), {"default": "INT8 ConvRot"}),
                "Compression Scope": (list(COMPRESSION_SCOPE_OPTIONS), {"default": "Persistent Cache"}),
                "Backend": (list(BACKEND_OPTIONS), {"default": "Auto"}),
            },
            "optional": {
                "Pro INT8 Borders": ("BOOLEAN", {"default": False}),
                "Qwen Prefix Attention": (list(QWEN_ATTENTION), {"default": "Standard"}),
                "K Function": (["Rank-8", "Ring Fourier", "Affine"], {"default": "Rank-8"}),
                "Krea2 First Step BF16": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/optimization"
    DESCRIPTION = (
        "1024 Optimized uses tiled FFNs and fast image KV quantization on supported CUDA models. "
        "In this mode Qwen with two references compresses only the prefix. OFF + BF16 keeps tiling. "
        "Ring Fourier preserves each center and border exactly and compresses its eight neighbors. "
        "Krea2 First Step BF16 protects the first scheduled sigma for Ring Fourier with BF16 V. "
        "Legacy Affine does not preserve centers. Direct QK requires Ring Fourier or Affine K "
        "and BF16 V on Qwen dual references. Joined writes to the native attention buffer. "
        "Direct V and Direct KV use the experimental Rank-8 "
        "Triton paths for two square 1024 references with Pro K and ConvRot V. "
        "Persistent Cache compresses reference images only. MOSS T2I streams pure text-to-image "
        "in row bands and head groups. OFF + BF16 in MOSS T2I keeps native attention and tiles the FFN. "
        "Dynamic K and All are experimental."
    )

    def apply(
        self,
        model: Any,
        **kwargs: Any,
    ) -> Tuple[Any]:
        k_comp = kwargs.get("K Compression", "Pro")
        v_quant = kwargs.get("V Quantization", "INT8 ConvRot")
        scope = kwargs.get("Compression Scope", "Persistent Cache")
        backend = kwargs.get("Backend", "Auto")
        patched = apply_afkv_compression(
            model=model,
            k_compression=k_comp,
            v_quantization=v_quant,
            compression_scope=scope,
            backend=backend,
            compact_edges=kwargs.get("Pro INT8 Borders", False),
            qwen_attention=kwargs.get("Qwen Prefix Attention", "Standard"),
            k_function=kwargs.get("K Function", "Rank-8"),
            krea_first_step=kwargs.get("Krea2 First Step BF16", False),
        )
        return (patched,)


def apply_modes(model, k, v, *, backend="Auto", telemetry=None):
    if k not in KEY_MODES or v not in VALUE_MODES:
        raise ValueError(f"Invalid AFKV selection K={k}, V={v}")
    return apply_afkv_compression(
        model, k, VALUE_MODES[v], "1024 Optimized", backend,
        telemetry=telemetry, qwen_attention="Joined", k_function="AFKV",
    )


class AFKVCompressionV2(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="AFKVCompressionV2",
            display_name="AFKV Compression",
            category="model_patches/optimization",
            description="MOSS、千问 Image 2.1、Krea2、H3 Image 自动适配图像尺寸。千问带参考图时仅量化参考图。两侧 OFF 恢复原生路径。",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("k", display_name="K", options=list(KEY_MODES), default="K32",
                               tooltip="K32 原四点，K20 查询加权直线。INT8C / INT4C 为 ConvRot，OFF 保留原始 K。"),
                io.Combo.Input("v", display_name="V", options=list(VALUE_MODES), default="INT8C",
                               tooltip="INT8C / INT4C 为 ConvRot，OFF 保留原始 V。"),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, k, v):
        return io.NodeOutput(apply_modes(model, k, v))


class AFKVH3Image(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .afkv.h3 import MODES
        return io.Schema(
            node_id="AFKVH3Image",
            display_name="AFKV H3 Image",
            category="model_patches/optimization",
            description="MiniMax H3 Image · 仅重建目标图像 K。保留原始 V、文本及参考位置。已验证 4096 × 4096 BF16。",
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("k", display_name="K", options=list(MODES), default="K20",
                               tooltip="K20 加权直线，P32 半步长四点，OFF 移除 H3 补丁。"),
            ],
            outputs=[io.Model.Output(display_name="model")],
        )

    @classmethod
    def execute(cls, model, k):
        from .afkv.h3 import apply_h3
        return io.NodeOutput(apply_h3(model, k))


NODE_CLASS_MAPPINGS = {
    "AFKVH3Image": AFKVH3Image,
    "AFKVCompressionV2": AFKVCompressionV2,
    "AFKVCompression": AFKVCompressionNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AFKVH3Image": "AFKV H3 Image",
    "AFKVCompressionV2": "AFKV Compression",
    "AFKVCompression": "AFKV Compression (Legacy 1.x)",
}

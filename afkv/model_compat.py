"""Real ComfyUI diffusion-model detection and capability matrix for AFKV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelInfo:
    model_type: str
    class_name: str
    has_persistent_cache: bool
    supports_dynamic_k: bool
    kv_heads: int
    head_dim: int


def detect_model_info(model_patcher: Any) -> ModelInfo:
    """Inspect a ComfyUI ModelPatcher's real diffusion_model without guessing."""
    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    if dm is None:
        return ModelInfo("unsupported", "None", False, False, 0, 0)

    cls_name = type(dm).__name__
    mod_name = type(dm).__module__

    # 1. MOSS-Image (comfy.ldm.moss_image.model.MOSSImage)
    if (cls_name == "MOSSImage" or "moss_image" in mod_name) and hasattr(dm, "preprocess_refs") and hasattr(dm, "layers"):
        nh = int(getattr(dm.layers[0], "num_heads", 24)) if len(dm.layers) > 0 else 24
        dim = int(getattr(dm.video_embedder, "out_features", 3072))
        hd = dim // nh if nh > 0 else 128
        return ModelInfo("moss_image", cls_name, has_persistent_cache=True, supports_dynamic_k=(hd == 128), kv_heads=nh, head_dim=hd)

    # 2. Qwen Image 2.1 (comfy.ldm.qwen_image21.model.QwenImage21Transformer2DModel)
    if (cls_name == "QwenImage21Transformer2DModel" or "qwen_image21" in mod_name) and hasattr(dm, "can_cache_prefix"):
        nh = int(getattr(dm.transformer_blocks[0].attn, "heads", 32)) if hasattr(dm, "transformer_blocks") and len(dm.transformer_blocks) > 0 else 32
        inner_dim = int(getattr(dm, "inner_dim", nh * 128))
        hd = inner_dim // nh if nh > 0 else 128
        return ModelInfo("qwen_image21", cls_name, has_persistent_cache=True, supports_dynamic_k=(hd == 128), kv_heads=nh, head_dim=hd)

    # 3. Krea2 (comfy.ldm.krea2.model.SingleStreamDiT / Krea2)
    if ("krea2" in mod_name or (hasattr(dm, "txtfusion") and hasattr(dm, "blocks") and hasattr(dm, "patch"))):
        blk0 = dm.blocks[0] if hasattr(dm, "blocks") and len(dm.blocks) > 0 else None
        attn0 = getattr(blk0, "attn", None)
        kv_h = int(getattr(attn0, "kvheads", 12)) if attn0 is not None else 12
        hd = int(getattr(attn0, "headdim", 128)) if attn0 is not None else 128
        return ModelInfo("krea2", cls_name, has_persistent_cache=False, supports_dynamic_k=(hd == 128), kv_heads=kv_h, head_dim=hd)

    if cls_name == "MiniMaxH3ImageModel":
        attn = dm.blocks[0].attn
        return ModelInfo("minimax_h3_image", cls_name, False, False, attn.heads, attn.head_dim)

    return ModelInfo("unsupported", cls_name, False, False, 0, 0)

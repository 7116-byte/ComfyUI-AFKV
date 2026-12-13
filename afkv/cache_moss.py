"""Lazy per-layer MOSS reference KV, scoped to the active model patcher and sample."""

from __future__ import annotations

import contextvars
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from .backend import (
    PackedImageItem,
    decode_image_direct_blhd,
    encode_image_direct_blhd,
    item_bytes,
    resolve_backend,
)
from .specs import AFKVConfig
from .telemetry import AFKVCacheTelemetry, SegmentSpec

logger = logging.getLogger("ComfyUI-AFKV")

MOSS_OUTER_KEY = "comfyui_afkv_moss_outer_sample"
MOSS_METHOD = "diffusion_model.preprocess_refs"


@dataclass
class _ReferenceScope:
    model: Any
    config: AFKVConfig
    telemetry: AFKVCacheTelemetry
    patcher: Any
    entries: list = field(default_factory=list)


_ACTIVE_MOSS_CTX = contextvars.ContextVar("comfyui_afkv_moss_active_ctx", default=None)


@dataclass
class _PackedMossLayer:
    segments: List[SegmentSpec]
    k_items: List[PackedImageItem]
    v_items: List[PackedImageItem]
    shape_blhd: Tuple[int, int, int, int]

    def breakdown(self) -> Dict[str, int]:
        B, L, nh, D = self.shape_blhd
        ik = iv = al = 0
        for ki, vi in zip(self.k_items, self.v_items):
            kb, kal = item_bytes(ki)
            vb, val = item_bytes(vi)
            ik += kb
            iv += vb
            al += kal + val
        raw = 2 * B * L * nh * D * 2
        return {"total": ik + iv, "aligned": al, "img_k": ik, "img_v": iv, "raw": raw}


class AFKVMossRefKV:
    """Lazy per-layer bit-packed ref_kv compatible with MOSSImage._forward and ComfyUI CONDConstant."""

    def __init__(
        self,
        layers: List[_PackedMossLayer],
        batch_size: int,
        orig_batch: int,
        ref_len: int,
        dim: int,
        num_heads: int,
        dtype: torch.dtype,
        device: torch.device,
        config: AFKVConfig,
        resolved_backend: str,
        telemetry: AFKVCacheTelemetry,
        pe: Optional[torch.Tensor] = None,
    ) -> None:
        self._layers = layers
        self._batch_size = batch_size
        self._orig_batch = orig_batch
        self._ref_len = ref_len
        self._dim = dim
        self._num_heads = num_heads
        self._head_dim = dim // num_heads
        self._dtype = dtype
        self._device = device
        self._config = config
        self._resolved_backend = resolved_backend
        self._telemetry = telemetry
        self._indices = tuple(range(batch_size))
        self._pe = pe  # One table for all layers.

    @property
    def shape(self) -> Tuple[int, int, int, int, int]:
        return (self._batch_size, len(self._layers), 2, self._ref_len, self._dim)

    def size(self, dim: Optional[int] = None):
        s = self.shape
        return s if dim is None else s[dim]

    def expand(self, *sizes) -> "AFKVMossRefKV":
        if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)):
            sizes = tuple(sizes[0])
        new_b = int(sizes[0]) if sizes[0] != -1 else self._batch_size
        if new_b != self._batch_size and self._batch_size != 1:
            raise ValueError("Only a singleton batch can expand")
        return self._view(self._indices if new_b == self._batch_size else self._indices * new_b)

    def narrow(self, dim, start, length):
        if dim != 0 or start < 0 or start + length > self._batch_size:
            raise IndexError("MOSS reference batch slice out of range")
        return self._view(self._indices[start:start + length])

    def repeat(self, repeats):
        if tuple(repeats[1:]) != (1, 1, 1, 1):
            raise ValueError("Only batch repeats are supported")
        return self._view(self._indices * repeats[0])

    def _view(self, indices):
        new_b = len(indices)
        result = AFKVMossRefKV(
            layers=self._layers,
            batch_size=new_b,
            orig_batch=self._orig_batch,
            ref_len=self._ref_len,
            dim=self._dim,
            num_heads=self._num_heads,
            dtype=self._dtype,
            device=self._device,
            config=self._config,
            resolved_backend=self._resolved_backend,
            telemetry=self._telemetry,
            pe=self._pe,
        )

        result._indices = indices
        return result

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, AFKVMossRefKV):
            return False
        return self._layers is other._layers and self._indices == other._indices

    def __getitem__(self, idx) -> torch.Tensor:
        # Expected pattern from MOSSImage._forward: ref_kv[:, i]
        if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], int):
            layer_idx = idx[1]
            if self._config.sync_timing and self._device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            pkt = self._layers[layer_idx]
            backend = self._resolved_backend

            # Allocate ONE contiguous (orig_B, 2, ref_len, dim) buffer; view K and V as [orig_B, ref_len, nh, D]
            out = torch.empty((self._orig_batch, 2, self._ref_len, self._dim), dtype=self._dtype, device=self._device)
            k_view = out[:, 0].view(self._orig_batch, self._ref_len, self._num_heads, self._head_dim)
            v_view = out[:, 1].view(self._orig_batch, self._ref_len, self._num_heads, self._head_dim)

            for seg, ki, vi in zip(pkt.segments, pkt.k_items, pkt.v_items):
                pe_seg = self._pe[:, seg.start : seg.end] if self._pe is not None else None
                decode_image_direct_blhd(
                    ki,
                    k_view[:, seg.start : seg.end],
                    backend=backend,
                    pe=pe_seg,
                    rope_mode="split_half" if pe_seg is not None else "none",
                )
                decode_image_direct_blhd(
                    vi,
                    v_view[:, seg.start : seg.end],
                    backend=backend,
                    pe=None,
                    rope_mode="none",
                )

            if self._orig_batch == 1:
                out = out.expand(self._batch_size, -1, -1, -1)
            elif self._indices != tuple(range(self._orig_batch)):
                if self._indices == tuple(i % self._orig_batch for i in range(self._batch_size)):
                    import comfy.utils
                    out = comfy.utils.repeat_to_batch_size(out, self._batch_size)
                else:
                    out = torch.stack([out[i] for i in self._indices])
            out = out[idx[0]]
            if self._config.sync_timing and self._device.type == "cuda":
                torch.cuda.synchronize()
            self._telemetry.decode_ms += (time.perf_counter() - t0) * 1000.0
            self._telemetry.decode_calls += 1
            return out
        raise TypeError(f"Unsupported index for AFKVMossRefKV: {idx}")

    def breakdown(self) -> Dict[str, int]:
        tot = al = ik = iv = raw = 0
        for pkt in self._layers:
            bd = pkt.breakdown()
            tot += bd["total"]
            al += bd["aligned"]
            ik += bd["img_k"]
            iv += bd["img_v"]
            raw += bd["raw"]
        pe_b = self._pe.numel() * self._pe.element_size() if self._pe is not None else 0
        return {"total": tot, "aligned": al, "img_k": ik, "img_v": iv, "pe": pe_b, "raw": raw}


def _install_moss_dispatcher(mp: Any, dm: Any) -> None:
    original = mp.get_model_object(MOSS_METHOD)

    def dispatched_preprocess_refs(refs, transformer_options=None):
        scope = _ACTIVE_MOSS_CTX.get()
        options = transformer_options or {}
        if scope is None or scope.model is not dm or not refs:
            return original(refs, options)
        cfg, tel = scope.config, scope.telemetry
        # Only extra_conds with constant weights and no per-step options may share.
        share = transformer_options is None and not getattr(scope.patcher, "hook_patches", None)
        if share:
            for saved, result in scope.entries:
                if len(saved) == len(refs) and all(
                    x.device == y.device and x.dtype == y.dtype and torch.equal(x, y)
                    for x, y in zip(saved, refs)
                ):
                    tel.cache_hits += 1
                    return result
        tel.cache_misses += 1
        transformer_options = options
        import comfy.model_prefetch
        import comfy.utils
        from comfy.ldm.flux.layers import timestep_embedding

        batch = max(ref.shape[0] for ref in refs)
        x = torch.cat(
            [dm.video_embedder(comfy.utils.repeat_to_batch_size(ref, batch).flatten(2).transpose(1, 2)) for ref in refs],
            dim=1,
        )
        ref_shapes = [(int(ref.shape[-2]), int(ref.shape[-1])) for ref in refs]
        pe = dm.rope(0, 0, 0, x.device, transformer_options, ref_shapes)
        vec = dm.time_embedding(timestep_embedding(torch.zeros(1, device=x.device), 256).to(x.dtype))
        mod = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)

        segs: List[SegmentSpec] = []
        pos = 0
        for rh, rw in ref_shapes:
            segs.append(SegmentSpec(kind="image", start=pos, end=pos + rh * rw, H=rh, W=rw))
            pos += rh * rw

        num_heads = dm.layers[0].num_heads
        dim = x.shape[-1]
        head_dim = dim // num_heads
        resolved = resolve_backend(cfg.backend, device=x.device)
        need_pre_rope = cfg.k_compression != "OFF"
        pe_inv = pe.transpose(-1, -2).contiguous() if need_pre_rope else None
        k_mode = cfg.k_mode_internal
        v_mode = cfg.v_mode_internal

        # Single-layer scratch buffer (~48 MiB for 1-ref instead of 2016 MiB!)
        kv_layer = x.new_empty((x.shape[0], 2, x.shape[1], dim))
        packed_layers: List[_PackedMossLayer] = []

        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(dm.layers), x.device, transformer_options)
        for block in dm.layers:
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, block, x.dtype)
            x = block(x, mod, pe, transformer_options, kv_out=kv_layer)

            if cfg.sync_timing and x.is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            k_l = kv_layer[:, 0].view(x.shape[0], x.shape[1], num_heads, head_dim)
            v_l = kv_layer[:, 1].view(x.shape[0], x.shape[1], num_heads, head_dim)
            k_items: List[PackedImageItem] = []
            v_items: List[PackedImageItem] = []
            for seg in segs:
                pe_inv_seg = pe_inv[:, seg.start : seg.end] if pe_inv is not None else None
                k_items.append(
                    encode_image_direct_blhd(
                        k_l[:, seg.start : seg.end], seg.H, seg.W, mode=k_mode, backend=resolved,
                        pe_inv=pe_inv_seg, rope_mode="split_half" if pe_inv_seg is not None else "none",
                        compact_edges=cfg.compact_edges,
                    )
                )
                v_items.append(
                    encode_image_direct_blhd(
                        v_l[:, seg.start : seg.end], seg.H, seg.W, mode=v_mode, backend=resolved,
                        pe_inv=None, rope_mode="none",
                    )
                )

            if cfg.sync_timing and x.is_cuda:
                torch.cuda.synchronize()
            tel.encode_ms += (time.perf_counter() - t0) * 1000.0
            tel.encode_calls += 1
            packed_layers.append(_PackedMossLayer(segs, k_items, v_items, (x.shape[0], pos, num_heads, head_dim)))

        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)
        del kv_layer, x, pe_inv

        obj = AFKVMossRefKV(
            layers=packed_layers,
            batch_size=batch,
            orig_batch=batch,
            ref_len=pos,
            dim=dim,
            num_heads=num_heads,
            dtype=vec.dtype,
            device=vec.device,
            config=cfg,
            resolved_backend=resolved,
            telemetry=tel,

            pe=pe.contiguous().clone() if need_pre_rope else None,
        )

        # Track cumulative peak telemetry across all live ref_kv objects created within this sampling call
        bd = obj.breakdown()
        n_objs = tel.num_slots_or_objs + 1
        tel.record_peak(
            total_bytes=tel.peak_total_bytes + bd["total"],
            aligned_bytes=tel.peak_aligned_bytes + bd["aligned"],
            img_k_bytes=tel.peak_img_k_bytes + bd["img_k"],
            img_v_bytes=tel.peak_img_v_bytes + bd["img_v"],
            txt_bytes=0,
            pe_bytes=tel.peak_pe_bytes + bd["pe"],
            raw_img_bytes=tel.peak_raw_img_bytes + bd["raw"],
            raw_total_bytes=tel.peak_raw_total_bytes + bd["raw"],
            num_slots=n_objs,
        )
        if share:
            scope.entries.append(([r.clone() for r in refs], obj))
        return obj

    dispatched_preprocess_refs._afkv_previous_patch = mp.object_patches.get(MOSS_METHOD)
    mp.add_object_patch(MOSS_METHOD, dispatched_preprocess_refs)


def attach_moss_persistent_cache(
    mp: Any,
    config: AFKVConfig,
    telemetry: Optional[AFKVCacheTelemetry] = None,
) -> AFKVCacheTelemetry:
    """Attach scoped MOSS-Image persistent ref_kv compression onto a cloned ModelPatcher."""
    import comfy.patcher_extension

    tel = telemetry if telemetry is not None else AFKVCacheTelemetry()
    dm = mp.model.diffusion_model
    _install_moss_dispatcher(mp, dm)

    def outer_sample_wrapper(executor, *args, **kwargs):
        tel.reset()
        scope = _ReferenceScope(dm, config, tel, getattr(getattr(executor, "class_obj", None), "model_patcher", mp))
        tok = _ACTIVE_MOSS_CTX.set(scope)
        try:
            return executor(*args, **kwargs)
        finally:
            scope.entries.clear()
            _ACTIVE_MOSS_CTX.reset(tok)

    mp.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.OUTER_SAMPLE,
        MOSS_OUTER_KEY,
        outer_sample_wrapper,
    )
    return tel

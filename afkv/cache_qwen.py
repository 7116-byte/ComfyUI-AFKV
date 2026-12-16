"""Qwen Image 2.1 prefix KV compression with per-slot admission control."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .backend import (
    PackedImageItem,
    decode_image_direct_blhd,
    encode_image_direct_blhd,
    item_bytes,
    item_to,
    resolve_backend,
)
from . import affine, ring, square
from .codec_pytorch import RawBF16Segment
from .specs import AFFINE_TIERS, RING_BITS, AFKVConfig, compute_grid_bytes_1head
from .telemetry import AFKVCacheTelemetry, SegmentSpec

logger = logging.getLogger("ComfyUI-AFKV")

QWEN_WRAPPER_KEY = "comfyui_afkv_qwen_prefix_cache"


def _build_qwen_prefix_segments(
    text_len: int,
    ref_latents: List[torch.Tensor],
    image_slots: List[int],
) -> Tuple[List[SegmentSpec], int]:
    """Match QwenImage21Transformer2DModel.build_sequence prefix segmentation exactly."""
    slots = (list(image_slots) + [text_len] * len(ref_latents))[: len(ref_latents)]
    bounds = [0] + slots + [text_len]
    segs: List[SegmentSpec] = []
    length = 0
    for idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        n = end - start
        if n > 0:
            segs.append(SegmentSpec(kind="text", start=length, end=length + n))
            length += n
        if idx < len(ref_latents):
            h, w = int(ref_latents[idx].shape[-2]), int(ref_latents[idx].shape[-1])
            segs.append(SegmentSpec(kind="image", start=length, end=length + h * w, H=h, W=w))
            length += h * w
    return segs, length


def _compute_qwen_prefix_pe(
    model: Any,
    x: torch.Tensor,
    text_len: int,
    ref_latents: List[torch.Tensor],
    image_slots: List[int],
) -> torch.Tensor:
    """Compute prefix RoPE table matching QwenImage21Transformer2DModel.build_sequence."""
    slots = (list(image_slots) + [text_len] * len(ref_latents))[: len(ref_latents)]
    bounds = [0] + slots + [text_len]
    ids = []
    pos = 0
    for idx, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        n = end - start
        if n > 0:
            ids.append(torch.arange(pos, pos + n, device=x.device, dtype=torch.float32).unsqueeze(1).expand(n, 3))
            pos += n
        if idx < len(ref_latents):
            h, w = int(ref_latents[idx].shape[-2]), int(ref_latents[idx].shape[-1])
            hh = torch.arange(h, device=x.device, dtype=torch.float32) - (h - h // 2) + 0.5 * (h % 2 - x.shape[-2] % 2)
            ww = torch.arange(w, device=x.device, dtype=torch.float32) - (w - w // 2) + 0.5 * (w % 2 - x.shape[-1] % 2)
            ids.append(
                torch.stack(
                    [
                        torch.full((h, w), pos, device=x.device, dtype=torch.float32),
                        hh[:, None].expand(h, w),
                        ww[None, :].expand(h, w),
                    ],
                    dim=-1,
                ).flatten(0, 1)
            )
            pos += max(h, w)
    pe = model.pe_embedder(torch.cat(ids, dim=0).unsqueeze(0)).transpose(1, 2).contiguous()
    return pe  # (1, prefix_len, 1, 64, 2, 2)


@dataclass
class _PackedQwenLayer:
    segments: List[SegmentSpec]
    k_items: List[PackedImageItem | affine.AffineKeys | ring.RingKeys | square.SquareKeys]
    v_items: List[PackedImageItem]
    shape_blhd: Tuple[int, int, int, int]

    def to(self, device: torch.device, non_blocking: bool = False) -> "_PackedQwenLayer":
        return _PackedQwenLayer(
            segments=self.segments,
            k_items=[item_to(it, device, non_blocking=non_blocking) for it in self.k_items],
            v_items=[item_to(it, device, non_blocking=non_blocking) for it in self.v_items],
            shape_blhd=self.shape_blhd,
        )

    def breakdown(self) -> Dict[str, int]:
        B, L, nh, D = self.shape_blhd
        ik = iv = txt = al = raw_i = 0
        for seg, ki, vi in zip(self.segments, self.k_items, self.v_items):
            kb, kal = item_bytes(ki)
            vb, val = item_bytes(vi)
            al += kal + val
            if seg.kind == "image":
                ik += kb
                iv += vb
                raw_i += 2 * B * (seg.end - seg.start) * nh * D * 2
            else:
                txt += kb + vb
        return {
            "total": ik + iv + txt,
            "aligned": al,
            "img_k": ik,
            "img_v": iv,
            "txt": txt,
            "raw_img": raw_i,
            "raw_total": 2 * B * L * nh * D * 2,
        }


class AFKVQwenPrefixCache:
    """Duck-typed replacement for ComfyUI's PoseBranchCache on Qwen Image 2.1."""

    def __init__(
        self,
        config: AFKVConfig,
        resolved_backend: str,
        store_device: torch.device,
        telemetry: Optional[AFKVCacheTelemetry] = None,
        max_slots: int = 4,
    ) -> None:
        self.config = config
        self.resolved_backend = resolved_backend
        self.config_sig = config.cache_signature(resolved_backend)
        self.store_device = store_device
        self.telemetry = telemetry if telemetry is not None else AFKVCacheTelemetry()
        self.max_slots = max_slots
        self.dtype = f"afkv_{config.k_compression}_{config.v_quantization}_{resolved_backend}"
        self.slots: List[Dict[str, Any]] = []
        self.slot: Optional[Dict[str, Any]] = None
        self._active_segments: List[SegmentSpec] = []
        self._active_pe: Optional[torch.Tensor] = None
        self._active_pe_inv: Optional[torch.Tensor] = None
        self._need_pre_rope_k = config.needs_inverse_rope
        self.attention_context = None

    def set_active_context(
        self,
        segments: List[SegmentSpec],
        prefix_pe: Optional[torch.Tensor] = None,
    ) -> None:
        self._active_segments = segments
        if prefix_pe is not None and self._need_pre_rope_k:
            self._active_pe = prefix_pe
            self._active_pe_inv = prefix_pe.transpose(-1, -2).contiguous()
        else:
            self._active_pe = None
            self._active_pe_inv = None

    def select(self, key: torch.Tensor, create: bool = True) -> bool:
        for i, s in enumerate(self.slots):
            if s["key"].shape == key.shape and torch.equal(s["key"], key.to(s["key"].device)):
                self.slots.append(self.slots.pop(i))
                self.slot = s
                return True
        self.slot = None
        if not create:
            return False

        # Evict oldest slot if cap exceeded (prevents unbounded VRAM accumulation across prompt edits)
        while len(self.slots) >= self.max_slots:
            old = self.slots.pop(0)
            old["blocks"].clear()

        # Store only image-segment PE slices (text segments are kept post-RoPE lossless BF16!)
        pe_slices: Optional[Dict[int, torch.Tensor]] = None
        if self._need_pre_rope_k and self._active_pe is not None:
            pe_slices = {}
            for idx, seg in enumerate(self._active_segments):
                if seg.kind == "image":
                    pe_slices[idx] = self._active_pe[:, seg.start : seg.end].contiguous().clone().to(self.store_device)

        s = {
            "key": key.clone().to(self.store_device),
            "blocks": {},
            "segments": list(self._active_segments),
            "pe_slices": pe_slices,
        }
        self.slots.append(s)
        self.slot = s
        return True

    def filled(self, num_blocks: int) -> bool:
        return self.slot is not None and len(self.slot["blocks"]) == num_blocks

    def put(self, i: int, t: torch.Tensor) -> None:
        """Compress layer i stacked prefix KV `t` of shape (B, 2, prefix_len, H, D) immediately on write."""
        self.put_kv(i, t[:, 0], t[:, 1])

    def put_kv(self, i, k_blhd, v_blhd, query=None):
        if self.config.sync_timing and k_blhd.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        B, L, nh, D = k_blhd.shape
        k_mode = self.config.k_mode_internal
        v_mode = self.config.v_mode_internal
        backend = self.resolved_backend

        k_items: List[PackedImageItem | affine.AffineKeys | ring.RingKeys | square.SquareKeys] = []
        v_items: List[PackedImageItem] = []
        codec = ring if self.config.ring else affine
        for seg in self.slot["segments"]:
            ks = k_blhd[:, seg.start : seg.end]
            vs = v_blhd[:, seg.start : seg.end]
            if seg.kind == "image" and seg.H > 0 and seg.W > 0:
                pe_inv_seg = (
                    self._active_pe_inv[:, seg.start : seg.end]
                    if (self._need_pre_rope_k and self._active_pe_inv is not None)
                    else None
                )
                if self.config.square:
                    qs = query[:, seg.start : seg.end] if query is not None else None
                    if min(seg.H, seg.W) < 2:
                        k_items.append(encode_image_direct_blhd(ks, seg.H, seg.W, "bf16", backend))
                    else:
                        k_items.append(square.encode(ks, k_mode, backend, qs, grid=(seg.H, seg.W)))
                elif self.config.at_hook:
                    k_items.append(codec.encode(ks, k_mode, backend))
                else:
                    k_items.append(encode_image_direct_blhd(
                        ks, seg.H, seg.W, mode=k_mode, backend=backend,
                        pe_inv=pe_inv_seg, rope_mode="interleaved" if pe_inv_seg is not None else "none",
                        compact_edges=self.config.compact_edges,
                        jacobi=self.config.compression_scope == "1024 Optimized",
                    ))
                v_items.append(
                    encode_image_direct_blhd(
                        vs, seg.H, seg.W, mode=v_mode, backend=backend, pe_inv=None, rope_mode="none"
                    )
                )
            else:
                # Lossless text tokens: ALWAYS .clone() so parent `t` storage is released immediately!
                k_items.append(RawBF16Segment(ks.clone(memory_format=torch.contiguous_format)))
                v_items.append(RawBF16Segment(vs.clone(memory_format=torch.contiguous_format)))

        pkt = _PackedQwenLayer(
            segments=self.slot["segments"],
            k_items=k_items,
            v_items=v_items,
            shape_blhd=(B, L, nh, D),
        )
        if self.store_device != k_blhd.device:
            pkt = pkt.to(self.store_device)

        if self.config.sync_timing and k_blhd.is_cuda:
            torch.cuda.synchronize()
        self.telemetry.encode_ms += (time.perf_counter() - t0) * 1000.0
        self.telemetry.encode_calls += 1

        self.slot["blocks"][i] = pkt

    def prefetch(self, i: int, device: torch.device, dtype: torch.dtype) -> None:
        return

    def take(self, i: int, device: torch.device, dtype: torch.dtype, batch_size: int) -> torch.Tensor:
        """Return dense prefix rows. A paired attention patch consumes deferred image rows."""
        ctx = self.attention_context.get() if self.attention_context is not None else None
        pkt = self.slot["blocks"][i]
        if (ctx is not None and ctx.get("attention", "Standard") != "Standard"
                and pkt.shape_blhd[0] == batch_size == 1 and pkt.shape_blhd[2:] == (32, 128)
                and device == self.store_device and dtype == torch.bfloat16):
            if ctx.get("pending") is not None:
                raise RuntimeError("AFKV: previous prefix was not consumed by the paired attention patch")
            if ctx["attention"] == "Joined":
                if self.config.square and self.resolved_backend == "Triton":
                    # The paired patch consumes this exact layer after target Q/K/V
                    # projection. Keep the outer model from retaining a workspace
                    # through the FFN or the next layer's prefix fill.
                    ctx["pending"] = (self, i, None)
                    return torch.empty((1, 2, 0, 32, 128), device=device, dtype=dtype)
                tail = ctx["target_len"]
                buf = self.decode(i, device, dtype, batch_size, tail=tail)
                ctx["pending"] = (self, i, buf)
                return buf[:, :, :-tail]
            rows = [j for j, seg in enumerate(pkt.segments) if seg.kind == "text"]
            if rows:
                text = torch.stack([torch.cat([items[j].tensor for j in rows], dim=1)
                                    for items in (pkt.k_items, pkt.v_items)], dim=1)
                ctx["pending"] = (self, i, text)
                return text
        return self.decode(i, device, dtype, batch_size)

    def decode(self, i, device, dtype, batch_size, tail=0):
        import comfy.utils

        if self.config.sync_timing and device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        pkt: _PackedQwenLayer = self.slot["blocks"][i]
        if self.store_device != device:
            pkt = pkt.to(device)
        B, L, nh, D = pkt.shape_blhd
        pe_slices: Optional[Dict[int, torch.Tensor]] = self.slot.get("pe_slices")
        backend = self.resolved_backend

        # Single output allocation: zero torch.stack / zero intermediate full-prefix copies!
        stacked = torch.empty((B, 2, L + tail, nh, D), dtype=dtype, device=device)
        k_out = stacked[:, 0]
        v_out = stacked[:, 1]

        for idx, (seg, ki, vi) in enumerate(zip(pkt.segments, pkt.k_items, pkt.v_items)):
            if seg.kind == "image" and seg.H > 0 and seg.W > 0:
                pe_seg = pe_slices.get(idx) if pe_slices is not None else None
                if pe_seg is not None and pe_seg.device != device:
                    pe_seg = pe_seg.to(device)
                target = k_out[:, seg.start : seg.end]
                if isinstance(ki, square.SquareKeys):
                    square.decode(ki, target, backend)
                elif isinstance(ki, ring.RingKeys):
                    ring.decode(ki, target, backend)
                elif isinstance(ki, affine.AffineKeys):
                    affine.decode(ki, target, backend)
                else:
                    decode_image_direct_blhd(ki, target, backend=backend, pe=pe_seg,
                                             rope_mode="interleaved" if pe_seg is not None else "none")
                decode_image_direct_blhd(
                    vi, v_out[:, seg.start : seg.end], backend=backend,
                    pe=None, rope_mode="none",
                )
            else:
                assert isinstance(ki, RawBF16Segment) and isinstance(vi, RawBF16Segment)
                k_out[:, seg.start : seg.end].copy_(ki.tensor.to(dtype))
                v_out[:, seg.start : seg.end].copy_(vi.tensor.to(dtype))

        out = comfy.utils.repeat_to_batch_size(stacked, batch_size) if batch_size != B else stacked

        if self.config.sync_timing and device.type == "cuda":
            torch.cuda.synchronize()
        self.telemetry.decode_ms += (time.perf_counter() - t0) * 1000.0
        self.telemetry.decode_calls += 1
        return out

    def _update_peak_telemetry(self) -> None:
        tot = al = ik = iv = txt = pe_b = raw_i = raw_t = 0
        for s in self.slots:
            ps = s.get("pe_slices")
            if ps:
                for p in ps.values():
                    pe_b += p.numel() * p.element_size()
            for pkt in s["blocks"].values():
                bd = pkt.breakdown()
                tot += bd["total"]
                al += bd["aligned"]
                ik += bd["img_k"]
                iv += bd["img_v"]
                txt += bd["txt"]
                raw_i += bd["raw_img"]
                raw_t += bd["raw_total"]
        self.telemetry.record_peak(tot, al, ik, iv, txt, pe_b, raw_i, raw_t, len(self.slots))
        self.telemetry.peak_key_bytes = max(self.telemetry.peak_key_bytes, sum(s["key"].nbytes for s in self.slots))

    def memory_bytes(self) -> int:
        tot = sum(t.nbytes for t in (self._active_pe, self._active_pe_inv) if t is not None)
        for s in self.slots:
            tot += s["key"].nbytes
            ps = s.get("pe_slices")
            if ps:
                for p in ps.values():
                    tot += p.numel() * p.element_size()
            for pkt in s["blocks"].values():
                tot += pkt.breakdown()["total"]
        return tot

    def free(self) -> None:
        self._update_peak_telemetry()
        for s in self.slots:
            s["blocks"].clear()
        self.slots.clear()
        self.slot = None
        self._active_pe = None
        self._active_pe_inv = None
        self.attention_context = None


def _slot_budget(config, segments, batch, dim, layers, key_bytes, backend, element_bytes):
    heads = dim // 128
    layer = pe = length = 0
    for seg in segments:
        n = seg.end - seg.start
        length += n
        if seg.kind == "text":
            layer += 2 * n * dim * element_bytes * batch
            continue
        if config.square:
            k = square.grid_bytes(config.k_compression, element_bytes, (seg.H, seg.W))
        elif config.k_mode_internal in ("convrot_int8", "convrot_int4"):
            k = n * (130 if config.k_mode_internal == "convrot_int8" else 66)
        elif config.ring:
            k = 568 * 128 * element_bytes + 441 * (128 * RING_BITS[config.k_compression] + 64)
        elif config.affine:
            bits, group = AFFINE_TIERS[config.k_compression]
            k = n * 128 * bits // 8 + n // group * 512
        elif config.k_compression == "OFF":
            k = n * 128 * element_bytes
        else:
            k = compute_grid_bytes_1head(config.k_compression, seg.H, seg.W)["grid_bytes_1h"]
            pe += n * 256 * 4
        v = {"bf16": 128 * element_bytes, "convrot_int8": 130, "convrot_int4": 66}[config.v_mode_internal]
        layer += batch * heads * (k + n * v)
    # Resident slot + inverse PE, key construction, layer scratch and allocator headroom.
    scratch = batch * length * dim * (16 if backend == "Triton" else 48)
    return layers * layer + 2 * key_bytes + pe + 2 * length * 1024 + scratch + (256 << 20)


def attach_qwen_persistent_cache(mp, config, telemetry=None, active=None):
    import comfy.patcher_extension

    tel = telemetry if telemetry is not None else AFKVCacheTelemetry()
    dm = mp.model.diffusion_model

    def wrapper(executor, x, timestep, context, ref_latents=None, image_slots=None, transformer_options=None, **kwargs):
        options = transformer_options or {}
        if ref_latents and (active is None or active.get() is not None) and executor.class_obj.can_cache_prefix(options):
            # Scope GPU storage to this reference forward. Do not overwrite the upstream policy.
            options = dict(options, qwen_image21_cache={"device": "gpu", "_afkv_args": (x, context, ref_latents, image_slots or [])})
            kwargs.pop("prefix_cache", None)
        try:
            return executor(x, timestep, context, ref_latents, image_slots, options, **kwargs)
        finally:
            cache = executor.class_obj.prefix_cache
            if isinstance(cache, AFKVQwenPrefixCache) and cache._active_segments:
                cache._update_peak_telemetry()
                cache.set_active_context([])

    mp.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, QWEN_WRAPPER_KEY, wrapper)

    original_select = mp.get_model_object("diffusion_model.select_prefix_cache")
    original_writable = mp.get_model_object("get_writable_model")

    def writable(conds, noise_shape, model_options, device):
        for group in conds.values():
            for cond in group:
                refs = cond["model_conds"].get("ref_latents")
                if refs is not None and (active is None or config.k_function == "AFKV" or len(refs.cond) == 2):
                    return None
        return original_writable(conds, noise_shape, model_options, device)

    def select(key, cache_bytes, device, options):
        inputs = options.pop("_afkv_args", None)
        if inputs is None:
            ensure_qwen_native_cleanup(mp)
            return original_select(key, cache_bytes, device, options)

        x, context, refs, slots = inputs
        resolved = resolve_backend(config.backend, device=device)
        cache = dm.prefix_cache
        if not isinstance(cache, AFKVQwenPrefixCache) or cache.config_sig != config.cache_signature(resolved) or cache.store_device != device:
            if cache is not None:
                cache.free()
            cache = dm.prefix_cache = AFKVQwenPrefixCache(config, resolved, device, tel)
        cache.attention_context = active
        depth = len(dm.transformer_blocks)
        if cache.select(key, create=False):
            if cache.filled(depth):
                tel.cache_hits += 1
                return cache, True
            # Never read a partial prefix after an interrupted fill.
            cache.slots.pop()
            cache.slot = None
        tel.cache_misses += 1
        segs, _ = _build_qwen_prefix_segments(context.shape[1], refs, slots)
        required = _slot_budget(config, segs, x.shape[0], dm.inner_dim, depth, key.nbytes, resolved, x.element_size())
        available = dm.current_patcher.get_free_memory(device)
        if available < required:
            if not tel.budget_skips:
                logger.warning("AFKV Qwen: slot needs ~%.0f MiB including scratch, %.0f MiB available. Recomputing prefix.",
                               required / 2**20, available / 2**20)
            tel.budget_skips += 1
            return None, False
        pe = None
        if cache._need_pre_rope_k:
            pe = _compute_qwen_prefix_pe(dm, x, context.shape[1], refs, slots)
        cache.set_active_context(segs, prefix_pe=pe)
        cache.select(key, create=True)
        if active is not None and active.get() is not None:
            ctx = active.get()
            if config.k_compression == "K20" or ctx.get("attention", "Standard") != "Standard":
                ctx["fill_cache"] = cache
        return cache, False

    for name, fn in (("get_writable_model", writable), ("diffusion_model.select_prefix_cache", select)):
        fn._afkv_previous_patch = mp.object_patches.get(name)
        mp.add_object_patch(name, fn)
    return tel


def ensure_qwen_native_cleanup(mp: Any) -> None:
    """When AFKV is OFF + BF16, ensure any leftover AFKVQwenPrefixCache is freed before native run."""
    dm = getattr(getattr(mp, "model", None), "diffusion_model", None)
    if dm is not None and isinstance(getattr(dm, "prefix_cache", None), AFKVQwenPrefixCache):
        dm.prefix_cache.free()
        dm.prefix_cache = None

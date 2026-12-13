"""Shared segment metadata and optional telemetry helpers for ComfyUI-AFKV."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class SegmentSpec:
    """Describes one contiguous token segment inside a prefix or ref_kv sequence."""

    kind: str    # "text" or "image"
    start: int
    end: int
    H: int = 0
    W: int = 0


class AFKVCacheTelemetry:
    """Tracks exact packed byte counts, aligned bytes, and encode/decode timing."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.encode_calls: int = 0
        self.decode_calls: int = 0
        self.encode_ms: float = 0.0
        self.decode_ms: float = 0.0
        self.cache_hits: int = 0
        self.budget_skips = 0
        self.peak_key_bytes = 0
        self.cache_misses: int = 0
        self.peak_total_bytes: int = 0
        self.peak_aligned_bytes: int = 0
        self.peak_img_k_bytes: int = 0
        self.peak_img_v_bytes: int = 0
        self.peak_txt_bytes: int = 0
        self.peak_pe_bytes: int = 0
        self.peak_raw_img_bytes: int = 0
        self.peak_raw_total_bytes: int = 0
        self.num_slots_or_objs: int = 0

    def record_peak(
        self,
        total_bytes: int,
        aligned_bytes: int,
        img_k_bytes: int,
        img_v_bytes: int,
        txt_bytes: int,
        pe_bytes: int,
        raw_img_bytes: int,
        raw_total_bytes: int,
        num_slots: int,
    ) -> None:
        if total_bytes + pe_bytes >= self.peak_total_bytes + self.peak_pe_bytes:
            self.peak_total_bytes = total_bytes
            self.peak_aligned_bytes = aligned_bytes
            self.peak_img_k_bytes = img_k_bytes
            self.peak_img_v_bytes = img_v_bytes
            self.peak_txt_bytes = txt_bytes
            self.peak_pe_bytes = pe_bytes
            self.peak_raw_img_bytes = raw_img_bytes
            self.peak_raw_total_bytes = raw_total_bytes
            self.num_slots_or_objs = num_slots

    def summary(self) -> Dict[str, Any]:
        tot_with_pe = self.peak_total_bytes + self.peak_pe_bytes
        al_pe = ((self.peak_pe_bytes + 511) // 512) * 512 if self.peak_pe_bytes > 0 else 0
        al_with_pe = self.peak_aligned_bytes + al_pe
        raw_half = self.peak_raw_img_bytes / 2.0
        raw_elems_each = raw_half / 2.0
        k_bpe = (self.peak_img_k_bytes * 8.0 / raw_elems_each) if raw_elems_each > 0 else 0.0
        v_bpe = (self.peak_img_v_bytes * 8.0 / raw_elems_each) if raw_elems_each > 0 else 0.0
        img_bpe = 0.5 * (k_bpe + v_bpe)
        return {
            "encode_calls": self.encode_calls,
            "decode_calls": self.decode_calls,
            "encode_ms": round(self.encode_ms, 3),
            "decode_ms": round(self.decode_ms, 3),
            "cache_hits": self.cache_hits,
            "budget_skips": self.budget_skips,
            "peak_key_bytes": self.peak_key_bytes,
            "cache_misses": self.cache_misses,
            "num_slots_or_objs": self.num_slots_or_objs,
            "peak_total_bytes": tot_with_pe,
            "peak_aligned_bytes": al_with_pe,
            "peak_total_mib": round(tot_with_pe / 1048576.0, 3),
            "peak_aligned_mib": round(al_with_pe / 1048576.0, 3),
            "img_k_mib": round(self.peak_img_k_bytes / 1048576.0, 3),
            "img_v_mib": round(self.peak_img_v_bytes / 1048576.0, 3),
            "txt_mib": round(self.peak_txt_bytes / 1048576.0, 3),
            "pe_mib": round(self.peak_pe_bytes / 1048576.0, 3),
            "peak_raw_total_mib": round(self.peak_raw_total_bytes / 1048576.0, 3),
            "img_k_bpe": round(k_bpe, 4),
            "img_v_bpe": round(v_bpe, 4),
            "img_avg_bpe": round(img_bpe, 4),
            "total_compression_ratio": round(self.peak_raw_total_bytes / tot_with_pe, 4) if tot_with_pe > 0 else 1.0,
        }

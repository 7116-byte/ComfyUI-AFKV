"""Locked Stage 5 AFKV Rank-8 mixed-precision tier specifications and exact byte layouts.

Do NOT alter the four official tier definitions (Ultra, Max, Pro, SE) — they are locked
to the verified Pareto-optimal configurations from REPORT_STAGE5.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Ring traversal order around the 3x3 center (index 4): clockwise 1..8
RING_POS_LIST: Tuple[int, ...] = (0, 1, 2, 5, 8, 7, 6, 3)
# Inverse mapping from [center, ring_0..ring_7] back to row-major 0..8
RM_FROM_CR_LIST: Tuple[int, ...] = (1, 2, 3, 8, 0, 4, 7, 6, 5)

# IEEE / NVFP4 E2M1 15-level symmetric lookup table (index 15 unused/0.0)
FP4_E2M1_TABLE: Tuple[float, ...] = (
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
     0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0, 0.0,
)

# Integer format IDs shared between PyTorch and Triton kernels
FMT_BF16 = 0
FMT_INT8 = 1
FMT_INT6 = 2
FMT_INT5 = 3
FMT_INT4 = 4
FMT_FP4 = 5

FMT_NAME_TO_ID: Dict[str, int] = {
    "bf16": FMT_BF16,
    "int8": FMT_INT8,
    "int6": FMT_INT6,
    "int5": FMT_INT5,
    "int4": FMT_INT4,
    "fp4_e2m1": FMT_FP4,
}

FMT_BITS: Dict[str, int] = {
    "bf16": 16,
    "int8": 8,
    "int6": 6,
    "int5": 5,
    "int4": 4,
    "fp4_e2m1": 4,
}

# Exact locked Stage 5 official four tiers (REPORT_STAGE5.md)
OFFICIAL_TIERS: Dict[str, Dict[str, object]] = {
    "Ultra": {
        "w_fmts": ("bf16", "int8", "int8", "int8", "int8", "int8", "int8", "int6"),
        "u_specs": (
            ("bf16", False), ("bf16", False), ("bf16", False), ("bf16", False),
            ("int8", False), ("int8", False), ("int8", False), ("int8", False),
        ),
    },
    "Max": {
        "w_fmts": ("bf16", "int8", "int8", "int8", "int6", "int6", "int6", "int6"),
        "u_specs": (
            ("bf16", False), ("bf16", False), ("int8", False), ("int8", False),
            ("int6", False), ("int6", True),  ("int6", True),  ("int6", True),
        ),
    },
    "Pro": {
        "w_fmts": ("int8", "int8", "int6", "int6", "int6", "int6", "int5", "fp4_e2m1"),
        "u_specs": (
            ("bf16", False), ("int8", False), ("int8", False), ("int8", True),
            ("int8", True),  ("int8", True),  ("int8", True),  ("int8", True),
        ),
    },
    "SE": {
        "w_fmts": ("fp4_e2m1",) * 8,
        "u_specs": (
            ("int8", False), ("int8", False), ("int6", True), ("int5", True),
            ("int5", True),  ("int4", True),  ("int4", True), ("int4", True),
        ),
    },
}

KEY_MODES = ("K32", "K20", "INT8C", "INT4C", "OFF")
VALUE_MODES = {"INT8C": "INT8 ConvRot", "INT4C": "INT4 ConvRot", "OFF": "BF16"}
CONVROT = {"INT8C": "convrot_int8", "INT4C": "convrot_int4"}

K_COMPRESSION_OPTIONS: Tuple[str, ...] = ("OFF", "Ultra", "Max", "Pro", "SE")
# (code bits, spatial group). Legacy Rank-8 layouts stay byte-compatible.
RING_BITS = {"Ultra": 9, "Max": 8, "Pro": 5, "SE": 4}
AFFINE_TIERS = {"Ultra": (9, 32), "Max": (8, 32), "Pro": (6, 32), "SE": (4, 32)}
V_QUANTIZATION_OPTIONS: Tuple[str, ...] = ("BF16", "INT8 ConvRot", "INT4 ConvRot")
COMPRESSION_SCOPE_OPTIONS: Tuple[str, ...] = ("Persistent Cache", "Dynamic K", "All", "MOSS T2I", "1024 Optimized")
BACKEND_OPTIONS: Tuple[str, ...] = ("Auto", "PyTorch", "Triton")


@dataclass(frozen=True)
class TierLayout:
    """Contiguous packed per-block memory layout shared by PyTorch and Triton backends.

    For head_dim D=128 and 8 ring neighbors, every mode packs into an exact integer byte count:
      - W_j (128 elems): 16 * bits bytes (256 / 128 / 96 / 80 / 64 B)
      - U_j (  8 elems):  1 * bits bytes ( 16 /   8 /  6 /  5 /  4 B)
    Scales are stored contiguously in `scales_fp16 [N_blk, n_scales]` (float16, 2 B each):
      - First all W modes that need a scale (non-bf16), then all U modes that need a scale
        (non-bf16 and not fixed_unit).
    """

    tier_name: str
    w_fmts: Tuple[str, ...]
    u_specs: Tuple[Tuple[str, bool], ...]
    w_fmt_ids: Tuple[int, ...]
    u_fmt_ids: Tuple[int, ...]
    u_fixed: Tuple[bool, ...]
    w_offsets: Tuple[int, ...]
    w_sizes: Tuple[int, ...]
    w_scale_idx: Tuple[int, ...]  # -1 if no scale (bf16)
    u_offsets: Tuple[int, ...]
    u_sizes: Tuple[int, ...]
    u_scale_idx: Tuple[int, ...]  # -1 if no scale (bf16 or fixed_unit)
    w_bytes_per_blk: int
    u_bytes_per_blk: int
    n_scales_per_blk: int
    total_bytes_per_blk: int      # 256 (center BF16) + w_bytes + u_bytes + 2 * n_scales


def _build_tier_layout(name: str, spec: Dict[str, object]) -> TierLayout:
    w_fmts: Tuple[str, ...] = tuple(spec["w_fmts"])  # type: ignore[arg-type]
    u_specs: Tuple[Tuple[str, bool], ...] = tuple(spec["u_specs"])  # type: ignore[arg-type]

    w_offsets: List[int] = []
    w_sizes: List[int] = []
    w_scale_idx: List[int] = []
    w_off = 0
    s_idx = 0
    for f in w_fmts:
        sz = 16 * FMT_BITS[f]  # D=128 -> 128 * bits / 8 = 16 * bits
        w_offsets.append(w_off)
        w_sizes.append(sz)
        w_off += sz
        if f == "bf16":
            w_scale_idx.append(-1)
        else:
            w_scale_idx.append(s_idx)
            s_idx += 1

    u_offsets: List[int] = []
    u_sizes: List[int] = []
    u_scale_idx: List[int] = []
    u_off = 0
    for f, fixed in u_specs:
        sz = FMT_BITS[f]  # 8 * bits / 8 = bits
        u_offsets.append(u_off)
        u_sizes.append(sz)
        u_off += sz
        if f == "bf16" or fixed:
            u_scale_idx.append(-1)
        else:
            u_scale_idx.append(s_idx)
            s_idx += 1

    total_blk = 256 + w_off + u_off + 2 * s_idx
    return TierLayout(
        tier_name=name,
        w_fmts=w_fmts,
        u_specs=u_specs,
        w_fmt_ids=tuple(FMT_NAME_TO_ID[f] for f in w_fmts),
        u_fmt_ids=tuple(FMT_NAME_TO_ID[f] for f, _ in u_specs),
        u_fixed=tuple(bool(fx) for _, fx in u_specs),
        w_offsets=tuple(w_offsets),
        w_sizes=tuple(w_sizes),
        w_scale_idx=tuple(w_scale_idx),
        u_offsets=tuple(u_offsets),
        u_sizes=tuple(u_sizes),
        u_scale_idx=tuple(u_scale_idx),
        w_bytes_per_blk=w_off,
        u_bytes_per_blk=u_off,
        n_scales_per_blk=s_idx,
        total_bytes_per_blk=total_blk,
    )


TIER_LAYOUTS: Dict[str, TierLayout] = {
    name: _build_tier_layout(name, spec) for name, spec in OFFICIAL_TIERS.items()
}


def compute_grid_bytes_1head(tier_name: str, H: int = 64, W: int = 64, D: int = 128) -> Dict[str, float]:
    """Exact full-grid byte accounting for one KV head (including non-multiple-of-3 boundaries)."""
    assert D == 128, f"AFKV Rank-8 layout requires head_dim=128, got {D}"
    if tier_name == "OFF":
        raw = H * W * D * 2
        return {"grid_bytes_1h": raw, "grid_bpe": 16.0, "cr_vs_bf16": 1.0}
    lay = TIER_LAYOUTS[tier_name]
    Hb, Wb = H // 3, W // 3
    n_blk = Hb * Wb
    n_bnd = H * W - 9 * n_blk
    total_bytes = n_blk * lay.total_bytes_per_blk + n_bnd * D * 2
    raw = H * W * D * 2
    return {
        "grid_bytes_1h": total_bytes,
        "grid_bpe": (total_bytes * 8.0) / float(H * W * D),
        "cr_vs_bf16": float(raw) / float(total_bytes),
    }


@dataclass(frozen=True)
class AFKVConfig:
    """User-selected AFKV compression configuration (K and V strictly independent)."""

    k_compression: str = "Pro"              # OFF, Ultra, Max, Pro, SE
    v_quantization: str = "INT8 ConvRot"    # BF16, INT8 ConvRot, INT4 ConvRot
    compression_scope: str = "Persistent Cache"  # Persistent Cache, Dynamic K, All
    backend: str = "Auto"                   # Auto, PyTorch, Triton
    sync_timing: bool = False               # Internal flag for micro-benchmarks only
    compact_edges: bool = False
    k_function: str = "Rank-8"
    krea_first_step: bool = False

    @property
    def affine(self):
        return self.k_function == "Affine" and self.k_compression != "OFF"

    @property
    def ring(self):
        return self.k_function == "Ring Fourier" and self.k_compression != "OFF"

    @property
    def at_hook(self):
        return self.ring or self.affine

    @property
    def square(self):
        return self.k_compression in ("K32", "K20")

    @property
    def needs_inverse_rope(self):
        return self.k_function == "Rank-8" and self.k_compression != "OFF"

    def validate(self) -> None:
        if self.k_function not in ("Rank-8", "Affine", "Ring Fourier", "AFKV"):
            raise ValueError("Unknown AFKV K function")
        if (self.at_hook or self.k_function == "AFKV") and self.compression_scope != "1024 Optimized":
            raise ValueError(f"{self.k_function} K requires 1024 Optimized")
        if self.k_compression not in (KEY_MODES if self.k_function == "AFKV" else K_COMPRESSION_OPTIONS):
            raise ValueError(f"Invalid k_compression: {self.k_compression}")
        if self.v_quantization not in V_QUANTIZATION_OPTIONS:
            raise ValueError(f"Invalid v_quantization: {self.v_quantization}")
        if self.compression_scope not in COMPRESSION_SCOPE_OPTIONS:
            raise ValueError(f"Invalid compression_scope: {self.compression_scope}")
        if self.backend not in BACKEND_OPTIONS:
            raise ValueError(f"Invalid backend: {self.backend}")

    @property
    def is_noop(self) -> bool:
        return self.k_compression == "OFF" and self.v_quantization == "BF16"

    @property
    def k_mode_internal(self) -> str:
        return "bf16" if self.k_compression == "OFF" else CONVROT.get(self.k_compression, self.k_compression)

    @property
    def v_mode_internal(self) -> str:
        if self.v_quantization == "INT8 ConvRot":
            return "convrot_int8"
        if self.v_quantization == "INT4 ConvRot":
            return "convrot_int4"
        return "bf16"

    @property
    def use_persistent(self) -> bool:
        return self.compression_scope in ("Persistent Cache", "All")

    @property
    def use_dynamic(self) -> bool:
        return self.compression_scope in ("Dynamic K", "All")

    def cache_signature(self, resolved_backend: str) -> tuple:
        return (self.k_compression, self.v_quantization, self.compression_scope, resolved_backend, self.compact_edges, self.k_function)

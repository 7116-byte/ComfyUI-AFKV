"""MiniMax H3 Image. Restrict AFKV to the final image segment."""
import logging

import torch

from . import backend, square

logger = logging.getLogger("ComfyUI-AFKV")
MODES = ("K20", "P32", "OFF")
_FALLBACK_ERRORS = (ImportError,) + backend._TRITON_ERRORS


def target(layout):
    """Return the target span and token grid. H3 packs text and optional refs before it."""
    sig = getattr(layout, "signature", ())
    segments = getattr(layout, "segments", ())
    if not isinstance(sig, (tuple, list)) or len(sig) != 5 or sig[1] != 1 or sig[4] != 0 or not segments:
        return None
    if not isinstance(segments[-1], (tuple, list)) or len(segments[-1]) != 3:
        return None
    start, stop, kind = segments[-1]
    if kind != "video" or start < 0 or stop != getattr(layout, "seq_len", None):
        return None
    rows, cols = sig[2] // 2, sig[3] // 2
    if rows < 2 or cols < 2 or sig[2] % 2 or sig[3] % 2 or rows * cols != stop - start:
        return None
    return start, stop, rows, cols


def phase_tables(layout, span, inv_freq, device):
    """Half of each local spatial phase. H3 uses [time, y, x] split-half RoPE."""
    start, stop, rows, cols = span
    pos = getattr(layout, "position_ids", None)
    if (not isinstance(pos, torch.Tensor) or pos.shape != (stop, 3)
            or not isinstance(inv_freq, torch.Tensor) or inv_freq.shape != (16,) or inv_freq.is_meta):
        return None
    grid = pos[start:stop].reshape(rows, cols, 3)
    # An irregular layout cannot use one shared rotation per quadrant.
    dy = grid[1, 0, 1] - grid[0, 0, 1]
    dx = grid[0, 1, 2] - grid[0, 0, 2]
    if not (float(dy) > 0 and float(dx) > 0):
        return None
    if not (torch.allclose(grid[..., 1], grid[0, 0, 1] + torch.arange(rows, device=pos.device, dtype=pos.dtype)[:, None] * dy)
            and torch.allclose(grid[..., 2], grid[0, 0, 2] + torch.arange(cols, device=pos.device, dtype=pos.dtype) * dx)):
        return None
    freq = inv_freq.detach().to(device=device, dtype=torch.float32)
    co = torch.ones((4, 128), dtype=torch.float32, device=device)
    si = torch.zeros_like(co)
    idx = torch.arange(128, dtype=torch.int32, device=device)
    for bit, channel, delta in ((2, 16, dy), (1, 32, dx)):
        angle = freq * (-.5 * float(delta))
        first = slice(channel, channel + 16)
        second = slice(channel + 48, channel + 64)
        idx[first] += 48
        idx[second] -= 48
        for quadrant in range(4):
            if quadrant & bit:
                co[quadrant, first] = co[quadrant, second] = angle.cos()
                si[quadrant, first] = -angle.sin()
                si[quadrant, second] = angle.sin()
    return co, si, idx


def _rotate(x, tables, quadrant, inverse=False):
    co, si, idx = tables
    sine = -si[quadrant] if inverse else si[quadrant]
    return torch.where(sine == 0., x, x * co[quadrant] + x.index_select(-1, idx.long()) * sine)


def torch_reconstruct(k, query, rows, cols, tables):
    """Bound temporary storage by splitting heads on large grids."""
    grid = k[0].view(rows, cols, k.shape[2], 128)
    weights = query[0, ::16].float().square().mean(0) if tables is None else None
    chunk = max(1, 65536 // (rows * cols))
    for lo in range(0, k.shape[2], chunk):
        view = grid[:rows - rows % 2, :cols - cols % 2, lo:lo + chunk]
        av, bv, cv, dv = (view[i::2, j::2] for i, j in ((0, 0), (0, 1), (1, 1), (1, 0)))
        a, b, c, d = (v.float() for v in (av, bv, cv, dv))
        if tables is None:
            w = weights[lo:lo + chunk]
            p = square._line(a, b, w, 16)[0]
            q = square._line(a, d, w, 8)[0]
            mid = a + p + q
            r = square._line(mid, c, w, 16)[0]
            b, c, d = a + p, mid + r, a + q
        else:
            b, c, d = (_rotate(v, tables, bit) for v, bit in ((b, 1), (c, 3), (d, 2)))
            p0 = (c - a) * .5
            p = square._slope(p0, 16)[0]
            q = square._slope((b - d) * .5, 32)[0]
            r = square._slope(((b + d) - (a + c)) * .5 + (p0 - p), 32)[0]
            mid = a + p + r
            b, c, d = (_rotate(v, tables, bit, True) for v, bit in ((mid + q, 1), (a + 2 * p, 3), (mid - q, 2)))
        bv.copy_(b)
        cv.copy_(c)
        dv.copy_(d)


class ImageKeys:
    _is_afkv_override = True

    def __init__(self, dm, mode, config=None):
        self.config = config
        self.dm = dm
        self.mode = mode
        self.layout = None
        self.tables = None
        self.device = None
        self.engine = None
        self.applied = 0
        self.warned = False

    def _skip(self, reason):
        if not self.warned:
            logger.warning("AFKV H3 Image: using native attention (%s).", reason)
            self.warned = True

    def _apply(self, layout, q, k, v, heads, kw):
        span = target(layout)
        if span is None:
            return self._skip("unsupported target grid")
        a, b, rows, cols = span
        if (q.shape != k.shape or k.shape != v.shape or k.shape != (1, heads, b, 128)
                or k.dtype != torch.bfloat16 or q.dtype != k.dtype or q.device != k.device
                or kw.get("mask") is not None or k.requires_grad or k.stride(-1) != 1
                or q.stride(-1) != 1 or min(k.stride()) <= 0):
            return self._skip("expected unmasked BF16 H3 image inference with 128 channels")
        if self.device != k.device:
            self.device = k.device
            self.engine = backend.resolve_backend(self.config.backend if self.config else "Auto", k.device)
            self.layout = None
        if self.mode == "P32" and self.layout is not layout:
            freq = getattr(getattr(self.dm, "rope", None), "inv_freq", None)
            self.tables = phase_tables(layout, span, freq, k.device)
            self.layout = layout
        if self.mode == "P32" and self.tables is None:
            return self._skip("unsupported H3 spatial RoPE layout")
        x = k.transpose(1, 2)[:, a:b]
        query = q.transpose(1, 2)[:, a:b]
        if self.config is not None:
            # Standalone H3 report tools run without ComfyUI installed.
            from .optimized import _compress
            _compress(x, v.transpose(1, 2)[:, a:b], self.config, self.engine, query=query, grid=(rows, cols))
            self.applied += 1
            return
        if self.engine == "Triton":
            try:
                from . import h3_triton
                if self.tables is not None and not hasattr(h3_triton.tl, "gather"):
                    raise ImportError("P32 requires triton.language.gather")
                h3_triton.reconstruct(x, query, rows, cols, self.tables)
            except _FALLBACK_ERRORS as exc:
                self.engine = "PyTorch"
                logger.warning("AFKV H3 Image: falling back to PyTorch (%s).", exc)
        if self.engine == "PyTorch":
            torch_reconstruct(x, query, rows, cols, self.tables)
        self.applied += 1

    def __call__(self, fn, q, k, v, heads, **kw):
        layout = (kw.get("transformer_options") or {}).get("minimax_h3_layout")
        if layout is not None and q.ndim == 4 and q.shape[2] == getattr(layout, "seq_len", None):
            self._apply(layout, q, k, v, heads, kw)
        return fn(q, k, v, heads, **kw)


def apply_h3(model, mode):
    if mode not in MODES:
        raise ValueError(f"Invalid AFKV H3 Image mode: {mode}")
    return attach_h3(model.clone(), mode)


def attach_h3(mp, mode, config=None):
    options = mp.model_options.setdefault("transformer_options", {})
    current = options.get("optimized_attention_override")
    if isinstance(current, ImageKeys):
        options.pop("optimized_attention_override")
    elif current is not None:
        if mode != "OFF" or config is not None:
            logger.warning("AFKV H3 Image: existing attention override preserved, skipping AFKV.")
        return mp
    if mode == "OFF" and config is None:
        return mp
    dm = getattr(getattr(mp, "model", None), "diffusion_model", None)
    if type(dm).__name__ != "MiniMaxH3ImageModel":
        logger.warning("AFKV H3 Image: unsupported model %s, keeping native path.", type(dm).__name__)
        return mp
    options["optimized_attention_override"] = ImageKeys(dm, mode, config)
    return mp

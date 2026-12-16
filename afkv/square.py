"""Four keys on a 2×2 tile. Preserve A and use 32 or 20 bits for B, C, D together."""
import logging
from dataclasses import dataclass

import torch

from . import affine, backend, anchors

logger = logging.getLogger("ComfyUI-AFKV")
_BITS = {"K32": 10, "K20": 6}


def grid_bytes(mode, element_bytes=2, grid=(64, 64)):
    """Per head. Preflight reserves the full-size fallback until the range is known."""
    h, w = grid
    tiles = (h // 2) * (w // 2)
    return tiles * (128 * element_bytes + 48 * _BITS[mode] + 32) + (h * w - 4 * tiles) * 128 * element_bytes


@dataclass
class SquareKeys:
    exact: torch.Tensor
    packed: torch.Tensor
    scales: torch.Tensor
    bits: int
    header: torch.Tensor | None = None
    tail: torch.Tensor | None = None
    grid: tuple[int, int] = (64, 64)
    edge: torch.Tensor | None = None

    def tensors(self):
        main = self.exact, self.packed, self.scales
        if self.header is not None:
            main += (self.header, self.tail)
        return main if self.edge is None else main + (self.edge,)

    def actual_bytes(self):
        return sum(t.nbytes for t in self.tensors())

    def aligned_bytes(self):
        return sum((t.nbytes + 511) // 512 * 512 for t in self.tensors())

    def to(self, device, non_blocking=False):
        def move(t):
            return t.to(device, non_blocking=non_blocking) if t is not None else None
        return SquareKeys(move(self.exact), move(self.packed), move(self.scales), self.bits,
                          move(self.header), move(self.tail), self.grid, move(self.edge))


def _anchor14(orig):
    """Keep the BF16 sign and fraction. Finite nonzero exponents -46..16 fit in six bits."""
    if orig.dtype != torch.bfloat16:
        return orig.contiguous()
    raw = orig.view(torch.int16).int()
    mag = raw & 0x7fff
    if bool(((mag != 0) & ((mag < (81 << 7)) | (mag >= (144 << 7)))).any()):
        return orig.contiguous()
    code = ((raw & 0x8000) >> 2) | torch.where(mag == 0, 0, mag - (80 << 7))
    return affine._pack(code.unsqueeze(-2), 14)


def _anchor16(anchor):
    if anchor.dtype != torch.uint8:
        return anchor
    code = affine._codes(affine.AffineKeys(anchor, anchor, 14, 1)).squeeze(-2)
    mag = code & 0x1fff
    raw = ((code & 0x2000) << 2) | torch.where(mag == 0, 0, mag + (80 << 7))
    return raw.short().view(torch.bfloat16)


def _layout(x, bits, grid, width=0):
    b, n, heads, d = x.shape
    h, w = grid
    if min(grid) < 2 or n != h * w or d != 128 or bits not in (6, 10) or not x.is_floating_point():
        raise ValueError("AFKV four-point K requires a matching image grid with 128 channels per head")
    shape = (b, heads, (h // 2) * (w // 2))
    scale = (16, torch.float16) if bits == 10 else (32, torch.uint8)
    if width and (width not in (224, 176) or x.dtype != torch.bfloat16):
        raise ValueError("Invalid compact anchor width or output dtype")
    anchor = (shape + (width,), torch.uint8) if width else (shape + (128,), x.dtype)
    return [anchor, (shape + (3, 16 * bits), torch.uint8), (shape + (scale[0],), scale[1])]


def _importance(q, k, engine, pre_rope):
    if (q is None or q.ndim != 4 or q.shape[:2] != k.shape[:2] or q.shape[-1] != 128
            or q.shape[2] % k.shape[2] or q.device != k.device):
        raise ValueError("AFKV K20 requires the corresponding query rows and matching KV head groups")
    if affine._triton(q, engine):
        from . import square_triton
        weights = square_triton.importance(q)
    else:
        weights = q[:, ::16].float().square().mean(1)
    if q.shape[2] != k.shape[2]:
        weights = weights.unflatten(1, (k.shape[2], -1)).mean(2)
    if pre_rope:
        # Krea2 rotates adjacent channel pairs after the GQA hook.
        weights = weights.unflatten(-1, (64, 2)).mean(-1, keepdim=True).expand(-1, -1, -1, 2).flatten(-2)
    return weights.contiguous()


def _edges(x, grid):
    h, w = grid
    y = x.unflatten(1, grid)
    if w % 2:
        yield y[:, :h - h % 2, -1]
    if h % 2:
        yield y[:, -1]


def _corners(x, grid):
    h, w = grid
    y = x.transpose(1, 2).unflatten(2, grid)[:, :, :h - h % 2, :w - w % 2]
    return [y[:, :, row::2, col::2] for row, col in ((0, 0), (0, 1), (1, 1), (1, 0))]


def _put(out, a, p, q, r, bits, grid):
    if bits == 10:
        mid = a + p + r
        values = a, mid + q, a + 2 * p, mid - q
    else:
        values = a, a + p, a + p + q + r, a + q
    for view, value in zip(_corners(out, grid), values):
        view.copy_(value.unflatten(2, view.shape[2:4]))


def _slope(x, group):
    u = x.unflatten(-1, (-1, group))
    lo, hi = torch.aminmax(u, dim=-1, keepdim=True)
    peak = torch.maximum(torch.maximum(hi, -lo) / 512, torch.minimum(hi, -lo) / 511)
    step = (torch.where(hi > -lo, -1., 1.) * peak.clamp_min(2**-24)).half()
    z = (u / step.float()).round().clamp(-512, 511)
    return (z * step).flatten(-2), z.flatten(-2), step.squeeze(-1)


def _step(index):
    return ((index.int() << 6) + 0x1400).short().view(torch.float16).float()


def _line(base, target, weights, group):
    u = (target - base).unflatten(-1, (-1, group))
    lo, hi = torch.aminmax(u, dim=-1)
    first = (torch.maximum(-lo / 32, hi / 31).half().view(torch.int16).int() - 0x1400) >> 6
    best = torch.full_like(lo, torch.inf)
    choice = torch.zeros_like(first)
    for offset in (0, -1, 1, 2, 3, 4, 5, 6, 7):
        index = (first + offset).clamp(0, 255)
        step = _step(index).unsqueeze(-1)
        approx = ((u / step).round().clamp(-32, 31) * step).flatten(-2)
        err = (base + approx).bfloat16().float() - target
        loss = (weights * err.square()).unflatten(-1, (-1, group)).sum(-1)
        choice = torch.where(loss < best, index, choice)
        best = torch.minimum(best, loss)
    step = _step(choice).unsqueeze(-1)
    z = (u / step).round().clamp(-32, 31)
    return (z * step).flatten(-2), z.flatten(-2), choice.byte()


def _torch_encode(x, bits, weights, transient, grid):
    orig, b, c, d = (corner.flatten(2, 3) for corner in _corners(x, grid))
    a, b, c, d = (y.float() for y in (orig, b, c, d))
    if bits == 10:
        p0 = (c - a) * .5
        p, cp, sp = _slope(p0, 16)
        q, cq, sq = _slope((b - d) * .5, 32)
        r, cr, sr = _slope(((b + d) - (a + c)) * .5 + (p0 - p), 32)
    else:
        w = weights.unsqueeze(2)
        p, cp, sp = _line(a, b, w, 16)
        q, cq, sq = _line(a, d, w, 8)
        r, cr, sr = _line(a + p + q, c, w, 16)
    if transient:
        return _put(x, a, p, q, r, bits, grid)
    codes = torch.stack((cp, cq, cr), -2).int() + (1 << (bits - 1))
    packed = affine._pack(codes.unsqueeze(-2), bits)
    anchor, header, tail = anchors.pack(orig)
    if header is None:
        anchor = _anchor14(orig)
    return SquareKeys(anchor, packed, torch.cat((sp, sq, sr), -1), bits, header, tail)


def encode(x, mode, engine, query=None, *, transient=False, pre_rope=False, grid=(64, 64)):
    if transient and min(grid) < 2:
        return
    bits = _BITS[mode]
    layout = _layout(x, bits, grid)
    packet = _encode(x, bits, engine, query, transient, pre_rope, grid, layout)
    if not transient:
        packet.grid = grid
        if grid[0] % 2 or grid[1] % 2:
            packet.edge = torch.cat(list(_edges(x, grid)), dim=1)
    return packet


def _encode(x, bits, engine, query, transient, pre_rope, grid, layout):
    if affine._triton(x, engine):
        from . import square_triton, anchors_triton
        try:
            w = _importance(query, x, engine, pre_rope) if bits == 6 else None
            if transient:
                square_triton.run(x, w, (x, x, x), bits, transient=True, grid=grid)
                return None
            header = tail = None
            if x.dtype == torch.bfloat16:
                header, tail = anchors_triton.plan(x, *grid)
                if header is not None:
                    layout = _layout(x, bits, grid, 176)
            buffers = tuple(torch.empty(s, device=x.device, dtype=d) for s, d in layout)
            packet = SquareKeys(*buffers, bits, header, tail)
            square_triton.run(x, w, packet.tensors(), bits, grid=grid)
            if header is None and x.dtype == torch.bfloat16:
                packet.exact = _anchor14(packet.exact)
            return packet
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV four-point encoding fell back to PyTorch. %s", exc)
    w = _importance(query, x, "PyTorch", pre_rope) if bits == 6 else None
    if transient:
        group = max(1, 65536 // (x.shape[0] * x.shape[1]))
        for start in range(0, x.shape[2], group):
            sl = slice(start, start + group)
            _torch_encode(x[:, :, sl], bits, w[:, sl] if w is not None else None, True, grid)
        return
    return _torch_encode(x, bits, w, False, grid)


def decode(packet, out, engine):
    bits = packet.bits
    width = packet.exact.shape[-1] if packet.exact.dtype == torch.uint8 and packet.exact.ndim else 0
    layout = _layout(out, bits, packet.grid, width)
    if width == 176:
        count = out.shape[0] * out.shape[2] * (packet.grid[0] // 2) * (packet.grid[1] // 2)
        if packet.header is None or packet.tail is None or not anchors.fits(count, packet.tail.numel()):
            raise ValueError("Missing or oversized AFKV exponent stream")
        layout.extend([((count,), torch.int32), ((packet.tail.numel(),), torch.uint8)])
    elif packet.header is not None or packet.tail is not None:
        raise ValueError("Unexpected AFKV exponent stream")
    edges = list(_edges(out, packet.grid))
    if edges:
        layout.append(((out.shape[0], sum(e.shape[1] for e in edges), *out.shape[2:]), out.dtype))
    for t, (shape, dtype) in zip(packet.tensors(), layout, strict=True):
        if t.shape != shape or t.dtype != dtype or t.device != out.device or not t.is_contiguous():
            raise ValueError("Invalid AFKV four-point packet or destination")
    if edges:
        for dst, src in zip(edges, packet.edge.split([e.shape[1] for e in edges], dim=1)):
            dst.copy_(src)
    if affine._triton(out, engine):
        from . import square_triton
        try:
            square_triton.run(out, None, packet.tensors(), bits, decode=True, grid=packet.grid)
            return
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV four-point decoding fell back to PyTorch. %s", exc)
    u = affine._codes(affine.AffineKeys(packet.packed, packet.scales, bits, 1)).squeeze(-2)
    if bits == 10:
        scales = packet.scales.float().split((8, 4, 4), -1)
    else:
        scales = _step(packet.scales).split((8, 16, 8), -1)
    codes = (u.float() - (1 << (bits - 1))).unbind(-2)
    values = [(z.unflatten(-1, (s.shape[-1], -1)) * s.unsqueeze(-1)).flatten(-2) for z, s in zip(codes, scales)]
    anchor = anchors.unpack(packet.exact, packet.header, packet.tail) if width == 176 else _anchor16(packet.exact)
    _put(out, anchor.float(), *values, bits, packet.grid)

"""Four keys on a 2×2 tile. Preserve A and use 32 or 20 bits for B, C, D together."""
import logging
from dataclasses import dataclass

import torch

from . import affine, backend, anchors

logger = logging.getLogger("ComfyUI-AFKV")
_BITS = {"K32": 10, "K20": 6}


def grid_bytes(mode, element_bytes=2):
    """Per head. Preflight reserves the full-size fallback until the range is known."""
    return 1024 * (128 * element_bytes + 48 * _BITS[mode] + 32)


@dataclass
class SquareKeys:
    exact: torch.Tensor
    packed: torch.Tensor
    scales: torch.Tensor
    bits: int
    header: torch.Tensor | None = None
    tail: torch.Tensor | None = None

    def tensors(self):
        main = self.exact, self.packed, self.scales
        return main if self.header is None else main + (self.header, self.tail)

    def actual_bytes(self):
        return sum(t.nbytes for t in self.tensors())

    def aligned_bytes(self):
        return sum((t.nbytes + 511) // 512 * 512 for t in self.tensors())

    def to(self, device, non_blocking=False):
        copied = [v.to(device, non_blocking=non_blocking) for v in self.tensors()]
        return SquareKeys(*copied[:3], self.bits, *copied[3:])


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


def _layout(x, bits, width=0):
    b, n, heads, d = x.shape
    if n != 4096 or d != 128 or bits not in (6, 10) or not x.is_floating_point():
        raise ValueError("AFKV four-point K requires 64×64 tokens with 128 channels per head")
    shape = (b, heads, 1024)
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


def _corners(x):
    y = x.transpose(1, 2).unflatten(2, (64, 64))
    return [y[:, :, row::2, col::2] for row, col in ((0, 0), (0, 1), (1, 1), (1, 0))]


def _put(out, a, p, q, r, bits):
    if bits == 10:
        mid = a + p + r
        values = a, mid + q, a + 2 * p, mid - q
    else:
        values = a, a + p, a + p + q + r, a + q
    for view, value in zip(_corners(out), values):
        view.copy_(value.unflatten(2, (32, 32)))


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


def _torch_encode(x, bits, weights, transient):
    orig, b, c, d = (corner.flatten(2, 3) for corner in _corners(x))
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
        return _put(x, a, p, q, r, bits)
    codes = torch.stack((cp, cq, cr), -2).int() + (1 << (bits - 1))
    packed = affine._pack(codes.unsqueeze(-2), bits)
    anchor, header, tail = anchors.pack(orig)
    if header is None:
        anchor = _anchor14(orig)
    return SquareKeys(anchor, packed, torch.cat((sp, sq, sr), -1), bits, header, tail)


def encode(x, mode, engine, query=None, *, transient=False, pre_rope=False):
    bits = _BITS[mode]
    layout = _layout(x, bits)
    if affine._triton(x, engine):
        from . import square_triton, anchors_triton
        try:
            w = _importance(query, x, engine, pre_rope) if bits == 6 else None
            if transient:
                square_triton.run(x, w, (x, x, x), bits, transient=True)
                return None
            header = tail = None
            if x.dtype == torch.bfloat16:
                header, tail = anchors_triton.plan(x)
                if header is not None:
                    layout = _layout(x, bits, 176)
            buffers = tuple(torch.empty(s, device=x.device, dtype=d) for s, d in layout)
            packet = SquareKeys(*buffers, bits, header, tail)
            square_triton.run(x, w, packet.tensors(), bits)
            if header is None and x.dtype == torch.bfloat16:
                packet.exact = _anchor14(packet.exact)
            return packet
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV %s encoding fell back to PyTorch. %s", mode, exc)
    w = _importance(query, x, "PyTorch", pre_rope) if bits == 6 else None
    return _torch_encode(x, bits, w, transient)


def decode(packet, out, engine):
    bits = packet.bits
    width = packet.exact.shape[-1] if packet.exact.dtype == torch.uint8 and packet.exact.ndim else 0
    layout = _layout(out, bits, width)
    if width == 176:
        count = out.shape[0] * out.shape[2] * 1024
        if packet.header is None or packet.tail is None or not anchors.fits(count, packet.tail.numel()):
            raise ValueError("Missing or oversized AFKV exponent stream")
        layout.extend([((count,), torch.int32), ((packet.tail.numel(),), torch.uint8)])
    elif packet.header is not None or packet.tail is not None:
        raise ValueError("Unexpected AFKV exponent stream")
    for t, (shape, dtype) in zip(packet.tensors(), layout):
        if t.shape != shape or t.dtype != dtype or t.device != out.device or not t.is_contiguous():
            raise ValueError("Invalid AFKV four-point packet or destination")
    if affine._triton(out, engine):
        from . import square_triton
        try:
            square_triton.run(out, None, packet.tensors(), bits, decode=True)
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
    _put(out, anchor.float(), *values, bits)

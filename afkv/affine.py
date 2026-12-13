"""Piecewise affine keys. Each spatial group shares one intercept and step per channel."""
import logging
from dataclasses import dataclass

import torch

from . import backend
from .specs import AFFINE_TIERS

logger = logging.getLogger("ComfyUI-AFKV")


@dataclass
class AffineKeys:
    packed: torch.Tensor  # [B, H, L/G, G*16*bits], contiguous planes within each group
    params: torch.Tensor  # [B, H, L/G, 2, 128], fp16
    bits: int
    group: int

    def actual_bytes(self):
        return self.packed.nbytes + self.params.nbytes

    def aligned_bytes(self):
        return sum((v.nbytes + 511) // 512 * 512 for v in (self.packed, self.params))

    def to(self, device, non_blocking=False):
        return AffineKeys(self.packed.to(device, non_blocking=non_blocking),
                          self.params.to(device, non_blocking=non_blocking), self.bits, self.group)


def _planes(bits):
    for width in (8, 4, 2, 1):
        if bits & width:
            yield width, bits // (2 * width) * (2 * width)


def _pack(y, bits):
    parts = []
    for w, shift in _planes(bits):
        lane = ((y >> shift) & ((1 << w) - 1)).unflatten(-1, (-1, 8 // w))
        z = lane[..., 0]
        for j in range(1, 8 // w):
            z = z | (lane[..., j] << (w * j))
        parts.append(z.flatten(-2).byte())
    return torch.cat(parts, -1) if len(parts) > 1 else parts[0].contiguous()


def _codes(packet):
    start = 0
    codes = None
    for w, shift in _planes(packet.bits):
        end = start + packet.group * 16 * w
        x = packet.packed[..., start:end].int().unflatten(-1, (packet.group, w * 16))
        values = torch.stack([(x >> i) & ((1 << w) - 1) for i in range(0, 8, w)], -1).flatten(-2)
        codes = values if codes is None else codes | (values << shift)
        start = end
    return codes


def _triton(x, engine):
    return engine == "Triton" and x.is_cuda and x.stride(-1) == 1 and torch.version.cuda is not None


def encode(x, tier, engine, transient=False):
    b, n, h, d = x.shape
    bits, g = AFFINE_TIERS[tier]
    if d != 128 or n % g or not n:
        raise ValueError("AFKV affine K requires full groups of 128-dimensional keys")
    if _triton(x, engine):
        from . import affine_triton
        p = meta = None
        if not transient:
            p = torch.empty((b, h, n // g, g * bits * 16), dtype=torch.uint8, device=x.device)
            meta = torch.empty((b, h, n // g, 2, d), dtype=torch.float16, device=x.device)
        try:
            affine_triton.encode(x, p, meta, bits, g, transient)
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV: falling back to PyTorch affine encoding. %s", exc)
            del p, meta
            return encode(x, tier, "PyTorch", transient)
        return None if transient else AffineKeys(p, meta, bits, g)

    y = x.transpose(1, 2).unflatten(2, (-1, g)).float()
    lo, hi = torch.aminmax(y, dim=-2, keepdim=True)
    step = ((hi - lo) / (2**bits - 1)).clamp_min(2**-24).half()
    base = lo.half()
    z = ((y - base.float()) / step.float()).round().clamp(0, 2**bits - 1)
    if transient:
        x.copy_((base.float() + z * step.float()).flatten(2, 3).transpose(1, 2))
        return None
    return AffineKeys(_pack(z.int(), bits), torch.cat((base, step), -2), bits, g)


def decode(packet, out, engine):
    b, n, h, d = out.shape
    g, bits = packet.group, packet.bits
    p, meta = packet.packed, packet.params
    if ((bits, g) not in AFFINE_TIERS.values() or d != 128 or n % g
            or p.shape != (b, h, n // g, 16 * bits * g) or meta.shape != (b, h, n // g, 2, d)
            or p.dtype != torch.uint8 or meta.dtype != torch.float16
            or not p.is_contiguous() or not meta.is_contiguous()
            or p.device != out.device or meta.device != out.device):
        raise ValueError("AFKV affine K input and output layouts disagree")
    if _triton(out, engine):
        from . import affine_triton
        try:
            affine_triton.decode(p, meta, out, bits, g)
            return
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV: falling back to PyTorch affine decoding. %s", exc)
    z = _codes(packet).float()
    y = z * meta[..., 1:2, :].float() + meta[..., :1, :].float()
    out.copy_(y.flatten(2, 3).transpose(1, 2))

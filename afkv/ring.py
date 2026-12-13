"""64x64 K. Raw centers and edges, eight real Fourier coefficients per ring."""
from dataclasses import dataclass
import logging
import math

import torch

from . import affine, backend
from .specs import RING_BITS

logger = logging.getLogger("ComfyUI-AFKV")


@dataclass
class RingKeys:
    exact: torch.Tensor    # [B,H,568,128], 441 centers + 63 right + 64 bottom
    packed: torch.Tensor   # [B,H,441,128*bits], 8 frequency rows per cell
    scales: torch.Tensor   # [B,H,441,8,4], signed step per 32 channels
    bits: int

    def actual_bytes(self):
        return self.exact.nbytes + self.packed.nbytes + self.scales.nbytes

    def aligned_bytes(self):
        return sum((x.nbytes + 511) // 512 * 512 for x in (self.exact, self.packed, self.scales))

    def to(self, device, non_blocking=False):
        return RingKeys(*(x.to(device, non_blocking=non_blocking)
                          for x in (self.exact, self.packed, self.scales)), self.bits)

    def valid(self, b, h, device, dtype):
        return (self.bits in RING_BITS.values()
                and self.exact.shape == (b, h, 568, 128) and self.exact.dtype == dtype
                and self.packed.shape == (b, h, 441, 128*self.bits) and self.packed.dtype == torch.uint8
                and self.scales.shape == (b, h, 441, 8, 4) and self.scales.dtype == torch.float16
                and all(t.is_contiguous() and t.device == device for t in (self.exact, self.packed, self.scales)))


def _indices(device):
    i = torch.arange(441, device=device)
    center = i // 21 * 192 + i % 21 * 3 + 65
    ring = center[:, None] + torch.tensor([-65, -64, -63, 1, 65, 64, 63, -1], device=device)
    return torch.cat((center, torch.arange(63, 4032, 64, device=device),
                      torch.arange(4032, 4096, device=device))), ring


def _spectrum(x, inverse):
    # Same butterfly and constants as the CUDA implementation, across the eight positions.
    a, b, c, d, e, f, g, h = x.unbind(-2)
    k = math.sqrt(1/8)
    if inverse:
        u, v = (a+h)*k, (a-h)*k
        p, r = (b+f)*.5, (c-g)*.5
        m, n = (b-f)*k, (c+g)*k
        t, w = d*.5, e*.5
        rows = (u+t+p, v+w+(m+n), u-t+r, v-w+(n-m),
                u+t-p, v+w-(m+n), u-t-r, v-w-(n-m))
    else:
        p, r = (a-e)*.5, (c-g)*.5
        m, n = (b-f)*k, (d-h)*k
        u, v, t, w = a+e, b+f, c+g, d+h
        rows = (((u+t)+(v+w))*k, p+(m-n), r+(m+n), (u-t)*.5, (v-w)*.5,
                p-(m-n), (m+n)-r, ((u+t)-(v+w))*k)
    return torch.stack(rows, -2)


def _rotate(x):
    y = x.reshape(-1, 32)
    for step in (1, 2, 4, 8, 16):
        a, b = y.view(-1, 2, step).unbind(1)
        y = torch.stack((a+b, a-b), 1)
    return y.reshape_as(x) * math.sqrt(1/32)


def _expand(exact, coeff, target, ring):
    target.transpose(1, 2)[:, :, ring] = (exact[:, :, :441, None].float()
                                          + _spectrum(_rotate(coeff), True)).to(target.dtype)


def encode(x, tier, engine, transient=False):
    b, n, h, d = x.shape
    if (n, d) != (4096, 128):
        raise ValueError("Ring Fourier requires 64x64 image tokens of head size 128")
    bits = RING_BITS[tier]
    if affine._triton(x, engine):
        from . import ring_triton
        packet = None
        if not transient:
            packet = RingKeys(x.new_empty((b,h,568,128)),
                              x.new_empty((b,h,441,128*bits), dtype=torch.uint8),
                              x.new_empty((b,h,441,8,4), dtype=torch.float16), bits)
        try:
            ring_triton.encode(x, packet, bits)
            return packet
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV: using PyTorch ring encoding. %s", exc)
            del packet

    kept, ring = _indices(x.device)
    grid = x.transpose(1, 2)
    exact = grid[:, :, kept].contiguous()
    y = grid[:, :, ring].float() - exact[:, :, :441, None].float()
    z = _rotate(_spectrum(y, False)).unflatten(-1, (4, 32))
    lo, hi = torch.aminmax(z, dim=-1, keepdim=True)
    mid = 1 << (bits-1)
    step = torch.maximum(torch.maximum(hi, -lo)/mid, torch.minimum(hi, -lo)/torch.full_like(hi, mid-1))
    s = torch.where(hi > -lo, -1., 1.) * step.clamp_min(2**-24)
    s = s.half().float()
    code = (z/s).round().clamp(-mid, mid-1)
    if transient:
        _expand(exact, (code*s).flatten(-2), x, ring)
        return None
    return RingKeys(exact, affine._pack((code.int()+mid).flatten(-2), bits),
                    s.squeeze(-1).half().contiguous(), bits)


def decode(packet, out, engine):
    b, n, h, d = out.shape
    if (n,d) != (4096,128) or not packet.valid(b, h, out.device, out.dtype):
        raise ValueError("Invalid Ring Fourier packet or output")
    if affine._triton(out, engine):
        from . import ring_triton
        try:
            ring_triton.decode(packet, out)
            return
        except backend._TRITON_ERRORS as exc:
            logger.warning("AFKV: using PyTorch ring decoding. %s", exc)
    kept, ring = _indices(out.device)
    out.transpose(1,2)[:, :, kept] = packet.exact
    planes = affine.AffineKeys(packet.packed, packet.scales, packet.bits, 8)
    code = affine._codes(planes).float() - (1 << (packet.bits-1))
    y = code.unflatten(-1,(4,32)) * packet.scales[...,None].float()
    _expand(packet.exact, y.flatten(-2), out, ring)


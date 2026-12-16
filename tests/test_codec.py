"""Run from the plugin root with python tests/test_codec.py. No checkpoints needed."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afkv import anchors, square


class CodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_all_anchor_bit_patterns(self):
        # Give each bit pattern a channel in an otherwise ordinary vector.
        for start in range(-32768, 32768, 4096):
            bits = torch.full((4096, 128), 0x3F80, dtype=torch.int16)
            bits[:, 17] = torch.arange(start, start + 4096, dtype=torch.int32).short()
            packed = anchors.pack(bits.view(torch.bfloat16))
            self.assertTrue(torch.equal(anchors.unpack(*packed).view(torch.int16), bits))

    def test_fallback(self):
        x = torch.exp2(torch.arange(-15, 17, dtype=torch.float32)).repeat(4).bfloat16()
        x = x.expand(1, 4096, 1, 128).clone()
        for width in (224, 128):
            packet = square.encode(x, "K32", "PyTorch")
            self.assertEqual(packet.exact.shape[-1], width)
            self.assertIsNone(packet.header)
            y = torch.empty_like(x)
            square.decode(packet, y, "PyTorch")
            self.assertTrue(torch.equal(x, y))
            x[..., 0] = 2.0 ** -65

    def test_rectangular_packets_and_exact_edges(self):
        for h, w in ((4, 10), (5, 9), (8, 3), (3, 8)):
            q, k = torch.randn(2, 2, h * w, 2, 128, dtype=torch.bfloat16).unbind()
            for mode in ("K20", "K32"):
                with self.subTest(grid=(h, w), mode=mode):
                    packet = square.encode(k, mode, "PyTorch", q, grid=(h, w))
                    self.assertLessEqual(packet.actual_bytes(), 4 * square.grid_bytes(mode, grid=(h, w)))
                    buf = torch.zeros(2, h * w + 2, 2, 128, dtype=k.dtype)
                    out = buf[:, 1:-1]
                    square.decode(packet.to("cpu"), out, "PyTorch")
                    self.assertFalse(buf[:, (0, -1)].any())
                    dynamic = k.clone()
                    square.encode(dynamic, mode, "PyTorch", q, transient=True, grid=(h, w))
                    self.assertTrue(torch.equal(dynamic, out))
                    changed = (k != out).unflatten(1, (h, w)).any(dim=(-1, -2))
                    self.assertTrue(changed.any())
                    self.assertFalse(changed[:, ::2, ::2].any())
                    if h % 2:
                        self.assertFalse(changed[:, -1].any())
                    if w % 2:
                        self.assertFalse(changed[:, :, -1].any())

    def test_four_point_packets(self):
        q, k = torch.randn(2, 1, 4096, 2, 128, dtype=torch.bfloat16).unbind()
        for mode in ("K20", "K32"):
            pkt = square.encode(k, mode, "PyTorch", q)
            target = torch.empty_like(k)
            square.decode(pkt, target, "PyTorch")
            exact = k.transpose(1, 2).unflatten(2, (64, 64))[:, :, ::2, ::2].flatten(2, 3)
            self.assertTrue(torch.equal(exact, anchors.unpack(pkt.exact, pkt.header, pkt.tail)))
            self.assertEqual(pkt.actual_bytes(), sum(t.nbytes for t in pkt.tensors()))
            self.assertLess(pkt.actual_bytes(), 2 * square.grid_bytes(mode))
            dynamic = k.clone()
            square.encode(dynamic, mode, "PyTorch", q, transient=True)
            self.assertTrue(torch.equal(dynamic, target))
            # The legacy packet differs only in how it stores the anchor.
            legacy = square.SquareKeys(exact.contiguous(), pkt.packed, pkt.scales, pkt.bits)
            y = torch.empty_like(k)
            square.decode(legacy, y, "PyTorch")
            self.assertTrue(torch.equal(y, target))


if __name__ == "__main__":
    unittest.main()

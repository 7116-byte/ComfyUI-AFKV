"""CPU checks for the H3 Image attention override. No ComfyUI or weights required."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afkv import h3


KEY = "optimized_attention_override"


class MiniMaxH3ImageModel:
    rope = SimpleNamespace(inv_freq=torch.arange(1, 17, dtype=torch.float32) / 16)


class Patcher:
    def __init__(self, dm, **opts):
        self.model = SimpleNamespace(diffusion_model=dm)
        self.model_options = {"transformer_options": opts}

    def clone(self):
        return Patcher(self.model.diffusion_model, **self.model_options["transformer_options"])

    @property
    def hook(self):
        return self.model_options["transformer_options"].get(KEY)


def layout(h=4, w=6):
    # Text and one reference precede the target.
    n = 7 + h * w
    pos = torch.zeros((n, 3), dtype=torch.float64)
    pos[7:, 1] = torch.arange(h).repeat_interleave(w) * .25
    pos[7:, 2] = torch.arange(w).repeat(h) * .5
    return SimpleNamespace(seq_len=n, segments=[(0, 3, "text"), (3, 7, "video"),
                           (7, n, "video")], signature=(3, 1, h * 2, w * 2, 0), position_ids=pos)


class H3Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(78)
        self.model = Patcher(MiniMaxH3ImageModel())

    def test_switch_off_and_foreign_patch(self):
        one = h3.apply_h3(self.model, "K20")
        two = h3.apply_h3(one, "P32")
        self.assertIsNone(self.model.hook)
        self.assertEqual(one.hook.mode, "K20")
        self.assertEqual(two.hook.mode, "P32")
        self.assertIsNone(h3.apply_h3(two, "OFF").hook)
        sentinel = object()
        other = Patcher(MiniMaxH3ImageModel(), **{KEY: sentinel})
        for mode in h3.MODES:
            self.assertIs(h3.apply_h3(other, mode).hook, sentinel)
        self.assertIsNone(h3.apply_h3(Patcher(object()), "P32").hook)
        with self.assertRaises(ValueError):
            h3.apply_h3(one, "K32")

    def test_only_non_anchor_target_keys_change(self):
        for mode in ("K20", "P32"):
            hook = h3.apply_h3(self.model, mode).hook
            packed = torch.randn(1, 31, 3, 3, 128, dtype=torch.bfloat16)
            before = packed.clone()
            q, k, v = (x.transpose(1, 2) for x in packed.unbind(2))
            result = hook(lambda q, k, *a, **kw: k, q, k, v, 3,
                          transformer_options={"minimax_h3_layout": layout()})
            self.assertIs(result, k)
            self.assertEqual(hook.applied, 1)
            self.assertEqual(hook.engine, "PyTorch")
            self.assertTrue(torch.equal(before[:, :, (0, 2)], packed[:, :, (0, 2)]))
            self.assertTrue(torch.equal(before[:, :7], packed[:, :7]))
            changed = (before[:, 7:, 1] != packed[:, 7:, 1]).any(dim=-1).view(4, 6, 3)
            self.assertFalse(changed[::2, ::2].any())
            self.assertTrue(changed[1::2].all() and changed[::2, 1::2].all())

    def test_unpaired_target_edges_are_preserved(self):
        for mode in ("K20", "P32"):
            hook = h3.apply_h3(self.model, mode).hook
            for h, w in ((3, 8), (8, 3), (5, 7)):
                grid = layout(h, w)
                q, k, v = torch.randn(3, 1, 2, grid.seq_len, 128, dtype=torch.bfloat16).unbind()
                before = k.clone()
                hook(lambda *args, **kw: None, q, k, v, 2,
                     transformer_options={"minimax_h3_layout": grid})
                self.assertTrue(torch.equal(k[:, :, :7], before[:, :, :7]))
                changed = (k != before)[:, :, 7:].unflatten(2, (h, w))
                self.assertTrue(changed.any())
                self.assertFalse(changed[:, :, ::2, ::2].any())
                if h % 2:
                    self.assertFalse(changed[:, :, -1].any())
                if w % 2:
                    self.assertFalse(changed[:, :, :, -1].any())
            self.assertEqual(hook.applied, 3)

    def test_p32_uses_half_of_each_axis_pitch(self):
        grid = layout()
        freq = MiniMaxH3ImageModel.rope.inv_freq
        tables = h3.phase_tables(grid, h3.target(grid), freq, "cpu")
        x = torch.randn(7, 128)
        for bit in range(4):
            expected = x.clone()
            for mask, i, angle in ((2, 16, -.125 * freq), (1, 32, -.25 * freq)):
                if bit & mask:
                    a, b = x[:, i:i+16], x[:, i+48:i+64]
                    expected[:, i:i+16] = a * angle.cos() - b * angle.sin()
                    expected[:, i+48:i+64] = a * angle.sin() + b * angle.cos()
            actual = h3._rotate(x, tables, bit)
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(h3._rotate(actual, tables, bit, True), x)

    def test_unsupported_layout_or_attention(self):
        hook = h3.apply_h3(self.model, "P32").hook
        bad = layout()
        bad.position_ids[-1, 1] += 1
        for grid, mask, dtype in ((bad, None, torch.bfloat16), (layout(), True, torch.bfloat16),
                                  (layout(), None, torch.float32), (None, None, torch.bfloat16)):
            k = torch.randn(1, 3, 31, 128, dtype=dtype)
            before = k.clone()
            hook(lambda *a, **kw: None, k.clone(), k, k.clone(), 3, mask=mask,
                 transformer_options={"minimax_h3_layout": grid})
            self.assertTrue(torch.equal(k, before))
        self.assertEqual(hook.applied, 0)
        for sig in [(3, 2, 8, 12, 0), (3, 1, 8, 12, 1), (3, 1, 7, 16, 0), (3, 1, 8, 8, 0)]:
            grid = layout()
            grid.signature = sig
            self.assertIsNone(h3.target(grid))


if __name__ == "__main__":
    unittest.main()

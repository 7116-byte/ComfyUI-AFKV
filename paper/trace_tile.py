"""CPU walkthrough for Appendix A. Only PyTorch and this checkout are needed."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from afkv import h3, square


def line(label, base, target):
    y, codes, idx = square._line(base, target, torch.ones_like(base), 8 if label == "q" else 16)
    scale = square._step(idx)[0].item()
    print(f"{label}  index {idx[0].item():3d}  step {scale:.9f}  "
          f"code {int(codes[0]):2d}  decoded {y[0].item():.9f}")
    return y


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    # Constant across channels for arithmetic clarity. Spatial order is A B / D C.
    a, b, c, d = (torch.full((128,), v) for v in (32., 32.5, 33., 32.25))
    print("K20 using the actual step search and unit query weights")
    p = line("p", a, b)
    q = line("q", a, d)
    mid = a + p + q
    r = line("r", mid, c)
    print("C prediction before the final correction:", mid[0].item())
    restored = torch.stack((a, a+p, mid+r, a+q)).bfloat16()
    tile = torch.stack((a, b, c, d)).bfloat16()
    print("BF16 A, B, C, D:", restored[:, 0].tolist())
    assert torch.equal(restored, tile)

    # A full 64 x 64 grid exercises the persistent packet and exponent stream.
    grid = tile[[0, 1, 3, 2]].view(2, 2, 128).repeat(32, 32, 1).reshape(1, 4096, 1, 128)
    for mode in ("K20", "K32"):
        packet = square.encode(grid, mode, "PyTorch", torch.ones_like(grid))
        out = torch.empty_like(grid)
        square.decode(packet, out, "PyTorch")
        assert torch.equal(out[:, ::2].view(1, 64, 32, 128)[:, ::2],
                           grid[:, ::2].view(1, 64, 32, 128)[:, ::2])
        print(mode, "stored bits/key:", packet.actual_bytes()*8/grid.numel(),
              "max abs error:", (grid.float()-out).abs().max().item())
    print("Synthetic tile only. General inputs are lossy.")

    # At H3 4K pitch, a horizontal RoPE pair at frequency 1 has phase 0.25 rad.
    positions = torch.tensor([[0., 0., 0.], [0., 0., .25],
                              [0., .25, 0.], [0., .25, .25]], dtype=torch.float64)
    tables = h3.phase_tables(SimpleNamespace(position_ids=positions), (0, 4, 2, 2),
                             torch.ones(16), "cpu")
    x = torch.zeros(128)
    x[32], x[80] = math.cos(.25), math.sin(.25)
    y = h3._rotate(x, tables, 1)
    z = h3._rotate(y, tables, 1, True)
    torch.testing.assert_close(z, x)
    assert abs(math.atan2(y[80], y[32]) - .125) < 1e-6
    print("P32 phase only (radians):", [round(math.atan2(t[80], t[32]), 6) for t in (x, y, z)])

    # With identical underlying content, the pre-quantization phase gap shrinks.
    # An opposite content offset instead cancels the original phase difference.
    for offset in (0., -.25):
        before, during = [2*abs(math.sin((offset+angle)/2)) for angle in (.25, .125)]
        print(f"content angle {offset:+.3f}: distance {before:.6f} -> {during:.6f}")


if __name__ == "__main__":
    main()

# ComfyUI-AFKV 2.4.0

[中文](README.md) · [English paper (PDF)](paper/AFKV.en.pdf) · [中文论文 PDF](paper/AFKV.zh-CN.pdf) · [Data and methods](paper/README.md) · [GPL-3.0](LICENSE)

AFKV compresses image attention keys on 2 × 2 neighborhoods. It preserves the upper-left BF16 key and encodes the remaining three positions with either 32 or 20 bits per channel, including scales. Adaptive exponent coding preserves the anchor exactly. Quantizing the other positions can change the generated image.

## Quick start

Clone this repository into `ComfyUI/custom_nodes` and restart the backend. Connect **AFKV Compression** between the diffusion model loader and the sampler. Try the [two-reference workflow](examples/AFKV2_qwen21_2ref.json) with your own images and locally installed weights. Select the correct model, text encoder and VAE filenames in the loaders. The [requirements](requirements.txt) list dependencies. The implementation supports PyTorch and uses Triton on compatible GPUs.

The default is **K32 + INT8C**. Try **K20 + INT8C** to reduce cache size. Setting both selectors to **OFF** restores the model's native behavior. The current node reads each image grid independently from MOSS, Qwen Image 2.1, Krea2 and MiniMax H3 Image. K20, K32 and P32 preserve unpaired boundary keys on odd grids. ConvRot acts on individual tokens. Resolution depends on the underlying model, VAE and available memory. Legacy 1.x workflows retain their original limits.

With one or more Qwen 2.1 references, only reference KV is quantized. Mixed aspect ratios are supported. The plugin reuses the compressed prefix when available and quantizes reference positions on each step if caching is disabled or the slot exceeds the memory budget. Text-to-image workflows quantize the current image on each step.

For H3 Image, **AFKV Compression** controls K and V independently on target positions. **AFKV H3 Image** keeps V intact and offers K20 and P32. Only P32 applies the half-phase adjustment.

## How AFKV represents four keys

Attention scores depend on dot products of queries Q and keys K. Their softmax weights mix values V. AFKV arranges image tokens on a grid and processes 2 × 2 tiles independently for each head. Each position holds a 128-channel key. Consider one channel.

```text
A = 32.00       B = 32.50
D = 32.25       C = 33.00
```

The next E4M3 value above 32 is 36. Direct FP8 conversion maps all four numbers to 32. By preserving A in BF16, AFKV can spend the remaining bits on much smaller local differences. Other channels sharing a step also influence the achievable precision.

### How K20 uses queries

Encode the horizontal and vertical changes `p = B − A` and `q = D − A`. Predict the last corner with the **decoded differences** and encode `r = C − (A + p̂ + q̂)`. Using the same prediction at both ends lets the final correction compensate for earlier rounding.

Repeating the tile across all channels with unit queries gives the following results from the actual K20 step search.

| Term | Input | 6-bit code | Shared step | Decoded |
|---|---:|---:|---:|---:|
| p | 0.5 | 31 | 1/64 | 0.484375 |
| q | 0.25 | 31 | 1/128 | 0.2421875 |
| r | 0.2734375 | 31 | 9/1024 | 0.2724609375 |

The prediction for C is 32.7265625. Adding the decoded correction gives 32.9990234375, which rounds to 33 in BF16. All four points happen to round-trip in this example. Only A has a general bitwise guarantee.

A large step can erase small changes. A small step risks clipping large residuals. Each channel contributes `Qᵢ × εᵢ / √128` to the logit error for key error ε. K20 samples every 16th image query to estimate mean squared query components, then scores nine candidate steps per group by weighted reconstruction error. This estimates sensitivity of the dot product. Softmax, V and later denoising steps can change the ranking of final images.

### Why P32 temporarily halves phase offsets

K32 uses differences across the two diagonals and a midpoint correction. P32 adds a local adjustment to H3 rotary position embeddings (RoPE). Similar content can differ in phase simply because the positions differ. P32 temporarily halves spatial phase offsets relative to A, reconstructs four points, then rotates back. The grid, token count, queries and values stay fixed.

If two identical unit vectors acquire a 0.25-radian phase gap, halving it reduces their distance from 0.2493 to 0.1249. If the original content angle is −0.25 radians, the full position rotation cancels it. Halving the rotation increases the distance from zero to 0.1249. The effect depends on the data. INT8C operates across channels within a position, spreading peaks with two 64-dimensional Hadamard transforms before sharing one step across 128 channels.

### From bits to memory

| Method | Three coefficients | Amortized scales | Bits per key including one BF16 anchor |
|---|---:|---:|---:|
| K20 | 3 × 6 bits | 2 bits | (16 + 20) / 4 = 9 |
| K32 / P32 | 3 × 10 bits | 2 bits | (16 + 32) / 4 = 12 |

Qwen stores reference keys. Lossless exponent packing brought K20 down to 7.903 bits per element in our two-reference example. H3 reconstructs BF16 keys at each layer without writing a persistent packet. The bit budgets alone cannot predict board memory use.

[Run the example](paper/trace_tile.py) · [Methods and replication](paper/README.md) · [Triton kernels](afkv/h3_triton.py)

## MiniMax H3 Image in 2.3

Import the [4K workflow](examples/AFKV_H3_Image_4K.json) or the [API example](examples/AFKV_H3_Image_4K.api.json). Select your local H3 Image weights, text encoder and image VAE. Route the model through **AFKV H3 Image** (`AFKVH3Image`) to both BasicGuider and BasicScheduler. This requires ComfyUI with MiniMax H3 Image support.

- **K20** (default) predicts the other three keys using query-weighted residuals.
- **P32** temporarily halves local spatial RoPE phase offsets, applies four-point reconstruction and restores the offsets.
- **OFF** removes this node's patch. Use a fixed seed to compare with native KV.

Both modes keep the top-left BF16 anchor and operate on post-RoPE target keys only. Queries, values, text and reference positions are preserved. H3 reconstructs keys on each call. It has no persistent compressed cache. The 20 or 32 bits cover three positions per channel before adding the 16-bit anchor.

Tested on H3 Image text-to-image at 4096 × 4096, batch 1, BF16, 128 channels per head, 50 layers and six steps on CUDA with Triton. An unpaired final row or column keeps its original keys. P32 requires compatible spatial RoPE. Unsupported layouts and existing attention overrides are skipped. The PyTorch fallback can differ in rounding and runtime. Video and editing quality are outside this evaluation.

Across eight paired renders, K20 reduced mean RGB MAE from 4.324% to 3.656% versus INT8C. Mean contour score rose from 79.34 to 81.84. P32 reduced mean MAE from 4.321% to 3.817% versus K32, winning four of eight pairs. After adding one lynx image, nine-image MAE was 3.7666% for K20 and 3.7695% for P32. Mean total times across six methods were within 0.212 s. Neither release mode showed a reliable board-memory saving. See [all 54 observations](paper/data/h3_six.csv) and [fixed crops](paper/data/h3_windows.csv).

## Qwen reference-cache results from 2.2

On one RTX 5070 Ti setup, adaptive anchor packing saved 140.43 MiB versus the same mode in 2.1.0. Across eight matched version checks, PNG outputs were byte-identical. In a separate three-seed comparison, K20 with INT8C values used 2081.57 MiB versus 2110.00 MiB for INT8C keys and values. Mean sampling times were 14.299 s and 14.296 s. One seed dominated mean pixel error, and the median favored INT8C. These results cover a single reference pair.

Run `python -m unittest discover -s tests` with PyTorch for CPU checks and `python paper/verify.py` with the standard library to recompute reported statistics. No model files are required for these checks.

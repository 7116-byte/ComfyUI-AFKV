# ComfyUI-AFKV 2.3.0

[中文](README.md) · [Technical report in Chinese](paper/AFKV.zh-CN.pdf) · [Data and methods](paper/README.md) · [GPL-3.0](LICENSE)

AFKV compresses image attention keys on 2 × 2 neighborhoods. It preserves the upper-left BF16 key and encodes the remaining three positions with either 32 or 20 bits per channel, including scales. Adaptive exponent coding preserves the anchor exactly. Quantizing the other positions can change the generated image.

## Quick start

Clone this repository into `ComfyUI/custom_nodes` and restart the backend. Connect **AFKV Compression** between the diffusion model loader and the sampler. Try the [two-reference workflow](examples/AFKV2_qwen21_2ref.json) with your own images and locally installed weights. Select the correct model, text encoder and VAE filenames in the loaders. The [requirements](requirements.txt) list dependencies. The implementation supports PyTorch and uses Triton on compatible GPUs.

The default is **K32 + INT8C**. Try **K20 + INT8C** to reduce cache size. Setting both selectors to **OFF** restores the model's native behavior. The two-reference path uses the Qwen Image 2.1 implementation with 1024 × 1024 inputs. The MOSS, Qwen and Krea2 text-to-image workflows have no persistent reference cache.

## MiniMax H3 Image in 2.3

Import the [4K workflow](examples/AFKV_H3_Image_4K.json) or the [API example](examples/AFKV_H3_Image_4K.api.json). Select your local H3 Image weights, text encoder and image VAE. Route the model through **AFKV H3 Image** (`AFKVH3Image`) to both BasicGuider and BasicScheduler. This requires ComfyUI with MiniMax H3 Image support.

- **K20** (default) predicts the other three keys using query-weighted residuals.
- **P32** temporarily halves local spatial RoPE phase offsets, applies four-point reconstruction and restores the offsets.
- **OFF** removes this node's patch. Use a fixed seed to compare with native KV.

Both modes keep the top-left BF16 anchor and operate on post-RoPE target keys only. Queries, values, text and reference positions are preserved. H3 reconstructs keys on each call. It has no persistent compressed cache. The 20 or 32 bits cover three positions per channel before adding the 16-bit anchor.

Tested on H3 Image text-to-image at 4096 × 4096, batch 1, BF16, 128 channels per head, 50 layers and six steps on CUDA with Triton. The target grid needs even dimensions. P32 requires compatible spatial RoPE. Unsupported layouts and existing attention overrides are skipped. The PyTorch fallback can differ in rounding and runtime. Video and editing quality are outside this evaluation.

Across eight paired renders, K20 reduced mean RGB MAE from 4.324% to 3.656% versus INT8C. Mean contour score rose from 79.34 to 81.84. P32 reduced mean MAE from 4.321% to 3.817% versus K32, winning four of eight pairs. After adding one lynx image, nine-image MAE was 3.7666% for K20 and 3.7695% for P32. Mean total times across six methods were within 0.212 s. Neither release mode showed a reliable board-memory saving. See [all 54 observations](paper/data/h3_six.csv) and [fixed crops](paper/data/h3_windows.csv).

## Qwen reference-cache results from 2.2

On one RTX 5070 Ti setup, adaptive anchor packing saved 140.43 MiB versus the same mode in 2.1.0. Across eight matched version checks, PNG outputs were byte-identical. In a separate three-seed comparison, K20 with INT8C values used 2081.57 MiB versus 2110.00 MiB for INT8C keys and values. Mean sampling times were 14.299 s and 14.296 s. One seed dominated mean pixel error, and the median favored INT8C. These results cover a single reference pair.

Run `python -m unittest discover -s tests` with PyTorch for CPU checks and `python paper/verify.py` with the standard library to recompute reported statistics. No model files are required for these checks.

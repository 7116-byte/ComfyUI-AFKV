# ComfyUI-AFKV 2.2.0

[中文](README.md) · [Technical report in Chinese](paper/AFKV.zh-CN.pdf) · [Data and methods](paper/README.md) · [GPL-3.0](LICENSE)

AFKV compresses image attention keys on 2 × 2 neighborhoods. It preserves the upper-left BF16 key and encodes the remaining three positions with either 32 or 20 bits per channel, including scales. Adaptive exponent coding preserves the anchor exactly. Quantizing the other positions can change the generated image.

## Quick start

Clone this repository into `ComfyUI/custom_nodes` and restart the backend. Connect **AFKV Compression** between the diffusion model loader and the sampler. Try the [two-reference workflow](examples/AFKV2_qwen21_2ref.json) with your own images and locally installed weights. Select the correct model, text encoder and VAE filenames in the loaders. The [requirements](requirements.txt) list dependencies. The implementation supports PyTorch and uses Triton on compatible GPUs.

The default is **K32 + INT8C**. Try **K20 + INT8C** to reduce cache size. Setting both selectors to **OFF** restores the model's native behavior. The two-reference path uses the Qwen Image 2.1 implementation with 1024 × 1024 inputs. The MOSS, Qwen and Krea2 text-to-image workflows have no persistent reference cache. H3 is outside this release.

## What changed

On one RTX 5070 Ti setup, adaptive anchor packing saved 140.43 MiB versus the same mode in 2.1.0. Across eight matched version checks, PNG outputs were byte-identical. In a separate three-seed comparison, K20 with INT8C values used 2081.57 MiB versus 2110.00 MiB for INT8C keys and values. Mean sampling times were 14.299 s and 14.296 s. One seed dominated mean pixel error, and the median favored INT8C. These results cover a single reference pair.

Run `python tests/test_codec.py` with PyTorch for CPU checks and `python paper/verify.py` with the standard library to recompute reported statistics. No model files are required for these checks.

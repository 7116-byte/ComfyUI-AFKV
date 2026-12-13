# AFKV 论文与实验数据

[English PDF](AFKV.en.pdf) · [English HTML](AFKV.en.html) · [中文 PDF](AFKV.zh-CN.pdf) · [中文 HTML](AFKV.zh-CN.html) · [论文数值复核](verify.py) · [CPU 编解码测试](../tests/test_codec.py)

第 3 版技术报告随 ComfyUI-AFKV 2.3.0 发布，未经同行评审。[初版](https://github.com/7116-byte/ComfyUI-AFKV/blob/v2.2.0/paper/AFKV.zh-CN.pdf)记录千问双参考缓存与可逆锚点实验。[第 2 版](https://github.com/7116-byte/ComfyUI-AFKV/blob/93f2789062c663ec3e3968b575640849b16adaa6/paper/AFKV.zh-CN.pdf)加入 H3 切片、强信号干预、4K 成图和锚点消融。第 3 版新增 P32、六方案对照、题材敏感性与正式节点复核。中英文版各 16 页，附录 A 演示如何从四个原值计算三个码字。

HTML 包含公式和矢量图。请将其与同级的 `figures` 目录一起保存。使用带 Noto Sans SC 或微软雅黑的 Chrome 打开 HTML，选择 A4、100% 缩放、无页边距，启用背景图形并关闭浏览器页眉页脚。安装 Node.js、Playwright 和 Chrome 后也可在仓库根目录执行 `node paper/render.cjs`，同时生成两版 PDF。也可在命令结尾加 `en` 或 `zh-CN` 单独生成一版。

## Reproduction guide · 复现入口

Use the repository root as your working directory. The plugin stays at 2.3.0. The scripts below run separately from the ComfyUI server. They do not register experimental modes in the UI.

以下命令在仓库根目录运行。正式插件保持 2.3.0，实验对照只在独立脚本中运行，不加入工作流菜单。

| Goal / 目标 | Command / 命令 | Requirements / 依赖 |
|---|---|---|
| Recompute tables and compare both editions · 复核数据与两版公式 | `python paper/verify.py` | Python 3.10+ |
| Inspect the nine seeds and original order · 查看九个种子和顺序 | `python paper/replay_h3.py` | Python 3.10+ |
| Follow Appendix A · 复算四点和相位例子 | `python paper/trace_tile.py` | CPU, PyTorch |
| Check the codecs · 测试编解码 | `python -m unittest discover -s tests` | CPU, PyTorch |

### Recompute image metrics without a model · 无模型复算成图指标

Download the [original seven PNGs for mountain seed 370102](https://github.com/7116-byte/ComfyUI-AFKV/releases/download/report-v3/H3-370102-4K.zip) (196 MiB) into the repository root. The archive includes native KV as `OFF.png` and the six comparison images. The first command checks SHA-256 with the standard library. The optional second pass uses NumPy, SciPy, OpenCV, Numba and scikit-image to recompute RGB MAE, SSIM, PSNR, contour F1 and corner retention. It reads the archive into a temporary folder. Dependency versions can affect feature matching and floating-point results.

把[山景 370102 原图包](https://github.com/7116-byte/ComfyUI-AFKV/releases/download/report-v3/H3-370102-4K.zip)放在仓库根目录。首条命令只校验七张原始 PNG 的哈希。安装 NumPy、SciPy、OpenCV、Numba、scikit-image 后，第二条命令解压到临时目录，复算像素误差、SSIM、PSNR、三尺度轮廓和角点保留率，并与逐图记录对比。不同依赖版本可能导致角点跟踪或浮点结果变化。

```sh
python paper/verify_sample.py H3-370102-4K.zip
python paper/verify_sample.py H3-370102-4K.zip --score
```

### Render one case from weights · 从模型复跑单张 4K

Use the ComfyUI Python environment with CUDA, Triton and locally installed H3 weights. Replace `/path/to/ComfyUI` with the folder containing `nodes.py` and `comfy/`. Paths for `--unet`, `--clip` and `--vae` are relative to the matching model directories. Defaults come from the [example](../examples/AFKV_H3_Image_4K.api.json). The measured system used ComfyUI 0.48.0, PyTorch 2.13.0+cu130, Triton 3.5.1 and DynamicVRAM. Omit `--dynamic-vram` if your ComfyUI build does not support that loader. Other installations can give different hashes or memory use.

在装有 CUDA、Triton 和 H3 权重的 ComfyUI Python 环境运行。将示例路径替换为包含 `nodes.py` 的 ComfyUI 根目录。默认权重文件名取自 API 示例，可用 `--unet`、`--clip`、`--vae` 指定各模型目录下的相对路径。原实验使用 DynamicVRAM，环境不支持时可去掉对应参数。版本、加载策略、权重与计算精度变化均可能影响复现结果。

```sh
python paper/replay_h3.py --render --comfy-root /path/to/ComfyUI --dynamic-vram --seed 370102 --mode OFF
python paper/replay_h3.py --render --comfy-root /path/to/ComfyUI --dynamic-vram --seed 370102 --mode K20
python paper/spatial/score_pair.py h3-output/highlands_370102_OFF.png h3-output/highlands_370102_K20.png --rgb
```

Each invocation renders one image and writes a JSON record. Use a fresh `--out` directory for a repeat. The candidate hash covers the contiguous final latent bytes. OFF has no comparison hash. The [replay script](replay_h3.py) uses the released code for K20 and P32. The [research controls](h3_controls.py) implement INT8C, K32, S20 and Q20 for this 4K experiment. They reproduce the reconstruction arithmetic. They do not reproduce the original timing harness or its process isolation. No timing claims are based on this script.

每次仅渲染一张，写入 PNG 和含潜变量 SHA-256 的 JSON。重复运行请换用新的 `--out` 目录。OFF 仅记录哈希。K20、P32 调用正式插件实现，其他四种方法调用研究用对照算子。它们只复现数值路径，不能用一次脚本耗时替代原实验的分段计时。S20 的三点正弦相隔 π/2，先量化 `(B+D)/2 − A`、`(B+D)/2 − C`、`(B−D)/2`，分组为 8、16、16 通道。Q20 编码时保留四分之一局部相位。K32 和 P32 共享四点公式，前者保持完整相位。

We compared all six reconstructions with the original experimental kernels on 15 archived 4K key slices per method. All 90 comparisons were bitwise matches. We also reran S20 at seed 370102 through the new CLI and matched the original latent hash and decoded RGB pixels. The other CLI cases have not all been rerun. The released K20 and P32 node checks are recorded separately in [h3_release.json](data/h3_release.json).

发布核验覆盖六种方法各 15 份真实切片，90 次对照逐位一致。新命令行工具另复跑了山景 370102 的 S20，最终潜变量哈希和 RGB 像素一致。未用新工具重跑全部 54 张，正式节点原有的四次采样核验另见[发布记录](data/h3_release.json)。

## 可独立核对的部分

在仓库根目录运行以下两条命令。第一条仅用 Python 标准库，第二条需 PyTorch。复核脚本从测量数据复算统计量，核对表 1 至 12 及图 4。像素级复测另需原图，方法见下文。

```sh
python paper/verify.py
python -m unittest discover -s tests
```

| 数据文件 | 来源及字段说明 |
|---|---|
| [paired.csv](data/paired.csv) | 本次 2.2.0 三档轮换对照，每行一次完整采样。order 从 1 开始。rgb_mae 为 0 到 1 标度，SSIM 按 RGB 通道计算。秒数仅含采样。 |
| [cached_bf16.csv](data/cached_bf16.csv) | 同一对输入、同种子、同权重的历史 BF16 KV 驻留记录。alloc 是 PyTorch 分配峰值，driver 是整卡观测峰值，cache 是持久缓存，单位均为 MiB。该组另行测量。 |
| [exponents.csv](data/exponents.csv) | 表 1 的切片均值。e2 到 e5 指短码位数。每组尝试最大指数与均值加偏移后的候选，2、3、4、5 位对应的偏移范围为 −1 至 3、1 至 4、4 至 7、8 至 11。 |
| [anchors.csv](data/anchors.csv) | 两档各四次，种子 20261212。BF16 仅指完整锚点，E3 为自适应锚点。两组的非锚点和 V 均已量化。 |
| [kernel_pilot.csv](data/kernel_pilot.csv) | 早期 2.0 直读原型与还原后计算方案的汇总。n 为重复数，mae_2_0_pct 以相同档位的原始路径为参照。该原型不在本次插件中。 |
| [release.csv](data/release.csv) | 2.2.0 对 2.1.0 的输出一致性记录。steps 为 2 的四组只比较潜变量，未解码成图，故 png_equal 留空。 |

## 千问双图参考缓存实验

- 本机环境为 RTX 5070 Ti 16 GB、ComfyUI 0.48.0、PyTorch 2.13.0+cu130、Triton 3.5.1、scikit-image 0.26.0。模型为 Qwen Image 2.1 INT8 ConvRot，文本编码器 Qwen3-VL 8B INT8 ConvRot，VAE 为 BF16。
- 参考[双图工作流](../examples/AFKV2_qwen21_2ref.json)。使用自有的两张 1024 × 1024 图，第一张提供主体，第二张提供物品。保持提示和负面提示固定。Euler，simple，25 步，CFG 1，denoise 1，批量 1。
- V 固定 INT8C。对种子 20261212、20261213、20261214 依次按 INT8C/K20/K32、K20/K32/INT8C、K32/INT8C/K20 的顺序执行。每组预热一步，清空统计后重新采样。用同一种子下的 BF16 KV 成图作参照。双 OFF 走原生策略，原生若未驻留则不能用作同驻留耗时对照。
- 本次使用独立进程内的 ComfyUI 调用，三档在同一进程轮换。记录每次采样的 PyTorch 峰值和整卡观测值，两者不可互换。计时涵盖首步写入和 24 步复用，不含提示编码、权重加载、VAE、磁盘写入。缓存容量按张量实际字节求和，不计分配器对齐。
- 对输出 PNG 解码为 RGB，转 float32 并除以 255。先逐图计算 `mean(abs(test - reference))`、`structural_similarity(reference, test, channel_axis=-1, data_range=1.0)` 与 PSNR，再跨种子取平均。六张 K20/K32 输出另与历史同档文件逐一核对了 SHA-256。
- 未分发千问的参考图、生成结果、模型或特征张量。更换参考图、后端或权重可能改变误差和缓存占用。

## 第 2 版新增的 H3 实验

第 6 至 10 节使用 MiniMax H3 Image 的独立实验适配器。它只改动 RoPE 后的图像 K，保留原始 V 和文本，注意力接收 BF16。K20 在原位置计算预测、量化和重建，INT8C 执行打包和解码。两者的执行路径不同。实验没有跨步复用的图像 KV 缓存，不能据此估计部署后的压缩容量或内核加速。2.3.0 在独立节点中提供 H3 Image K20、P32 和 OFF。

**三种比较回答不同问题。** 旋转前后 INT8 的比较衡量共享量程利用率。FP8 与 K20 的比较衡量直接存值和空间预测的数值差异。成图对照只比较 K20 和 INT8C，各自以相同种子的原生 KV 图为参照。8 组中 K20 的多尺度轮廓分数有 7 组更高，平均高 2.50 分，去掉贡献最大的样本后高 0.54 分。这个小样本结果仍需独立验证。

### 从张量复核表 6

下列命令在仓库根目录执行，需要支持 BF16 和 Triton 的 NVIDIA GPU，以及支持 FP8 类型的 PyTorch。首条命令构造交替取值 32 和 32.25 的 32 × 32 网格。第二条读取自备张量。后者使用字典中的 `k`、`q`，只保留 RoPE 后的图像位置，形状均为 `[头数, 边长², 128]`，类型为 BF16，按行排列，边长为正偶数。

```sh
python paper/run_slice.py
python paper/run_slice.py my_slice.pt
```

- [单切片对照](run_slice.py) 调用项目的 Triton 算子和[直接量化函数](compare_formats.py)。对原始信号及其重建误差分别求平方和，先算单份切片的相对 L2，再等权平均。空间邻差包含每个通道的横、纵相邻差，覆盖四点块之间的边界。分母为零时脚本输出 `null`。
- [格式比较表](data/h3_formats.csv) 包含瓷器种子 20261213 的 1K、2K、4K 三组数据。每个尺寸取步骤 1、3、6 与层号 0、12、25、37、49 的全部组合，每份保留头号 0、8、16、24、31、39、47、55。表 6 只取 4K。形如 `k_sig2`、`k_err2` 的字段为平方和，`k_pct` 和 `diff_pct` 为百分数。原生峰值、越界数量及旋转前后的比值在六种方法中重复，汇总时每份只计一次。
- 未旋转 INT8、INT8C 和带缩放 E4M3FN 均按位置、按头共享一个 FP16 步长。直接 FP8 存值前先截至格式有限范围。各路输出均为 BF16。K20 以 BF16 锚点预测其他位置，8 位索引指定分组步长，残差码占 6 位。各格式总位宽不同。
- `weak_count` 统计非零且绝对值不超过两位置向量 RMS 均值 1/64 的单通道邻差。`weak_exact` 为差值完全相等的数量，`weak_sign` 为同号数量，`weak_zero` 为重建后归零数量。三种比例先按切片求值，再等权平均。
- [范围与小信号](data/h3_limits.csv) 的 `clip_count` 是舍入后超界数，`endpoint_count` 是最终码字恰为 ±127 的数量。`torch_round_diff` 对比独立 PyTorch 除法舍入与实际 Triton 运算。`flat_exact` 衡量原本为零的差值保持为零的次数。
- [人工扰动](data/h3_stress.csv) 在每份 4K 切片的每个头替换一个通道，`channels` 给出通道号。数值为头 RMS 乘 `multiple`，`uniform` 全图同号，`checker` 相邻位置反号。`rest_l2` 只计其余 127 通道，`injected_l2` 只计替换通道，单位均为百分数。零倍时后者无定义。
- [四点分组](data/h3_tiles.csv) 记录山景 370102 的全部 6 步、50 层、56 个头。每格含四个 128 维向量。以四点去均值后的范数除以原范数，按 1/32、1/16、1/8、1/4、1/2 分为 0 至 5 组，边界值归入右组。`k` 指原信号，`ac` 指逐通道去掉各自四点均值的结果。`i8` 表示 INT8C。信号和误差均为平方和，`win` 统计 K20 平方误差更小的格数。表 7 合并前三组，先汇总能量再求比值。

### 从成图复核空间分数

使用 H3 INT8 ConvRot 权重，Qwen3-VL 32B 文本编码器和 H3 VAE，Euler、simple、6 步。前四条[提示词](data/h3_prompts.json)各用两个种子。集合含 8 张原生 KV 参照和 16 张候选图。只选取全层使用同一种方法的输出。每组的种子、提示词、模型权重和采样配置保持一致。仅山景、人像和街景六组采用相同计时流程。

以下命令需要 NumPy、SciPy、OpenCV 和 Numba。输入两张同尺寸 8 位 RGB 图，宽高均为 4 的倍数。每个尺度独立提取边缘并按方向和距离约束做一对一最大匹配。空间分数为三个尺度 F1 的算术均值乘 100，角点保留率另计。该过程不配准图像。[完整参数](spatial/protocol.json)包含平滑、阈值和跟踪约束。

```sh
python paper/spatial/score_pair.py native.png candidate.png
python paper/spatial/geometry.py
python paper/spatial/pairing.py
```

| 数据表 | 复核方法 |
|---|---|
| [成图汇总](data/h3_images.csv) | `boundary_f1`、`ssim` 范围为 0 至 1，`mae_pct` 为百分数。保留率为 `near8 / corners`，分母含追踪失败点。空白计时或分配峰值表示未纳入同批比较。 |
| [轮廓匹配](data/h3_contours.csv) | 每张候选图有 3 个尺度和 4 组配置。主指标选择 `standard`、半径 2，各尺度 F1 为 `2 * matched / (n_ref + n_test)`。标准半径 1、3 以及更高检测阈值用于敏感性分析。 |
| [局部窗口](data/h3_regions.csv) | 坐标为 4K 原图像素，原点在左上。以观察后选定的窗口重新提取边缘，局部得分仅用于解释全图差异。 |
| [锚点干预](data/h3_ablation.csv) | `keepA` 在 INT8C 重建后恢复 A。`swapA` 在 K20 完成预测后替换 A，`fitA` 在预测前替换 A。替代值均由 INT8C 给出。`detail` 使用街景大窗口，`focus` 使用下文的小窗口。 |

店招 OPEN 的字框在横坐标 [500, 1640)、纵坐标 [1620, 2240) 内提取。选择灰度低于 110、面积大于 500 像素且不触边的连通分量，宽度 25 至 164、高度 71 至 224 像素。按横坐标排序，对前四个字母取联合外接框。中心位移计算相对原生框的欧氏距离。局部 MAE 使用的小窗口为屋顶 (1760, 776, 200, 188) 和店招 (640, 1740, 480, 340)，依次为左上角坐标、宽和高。`dark_sky_pct` 为屋顶小窗口中灰度低于 140 的像素比例。

本目录含[街景局部对比](figures/street.png)。另外提供山景 370102 的原生与六种候选输出。其余完整图像、原始特征张量、模型权重和本地运行环境不随包提供。复核表格不需要下载模型。使用自备图像或特征可以复用同一测量方法，绝对数值会随输入变化。

## 第 3 版新增的 H3 Image 复测

第 11 至 13 节使用原四个题材各两颗种子，另加猞猁 370017。参照为归档的九份原生 BF16 KV 潜变量，本轮统一重新解码。六种路径均重新采样，V 固定原生。INT8C 和 K32 为基线，S20 在减去 A 后拟合跨度 π 的三点正弦，Q20 保留 1/4 的局部相位并使用 K20。P32 在四点编码前保留 1/2 的局部相位，并在重建后恢复。K20 直接使用原相位。

在 [4K 示例](../examples/AFKV_H3_Image_4K.json) 中，选择本地 H3 Image INT8 ConvRot、Qwen3-VL 32B NVFP4 AWQ 与 H3 Image FP16 VAE 文件。用[提示词](data/h3_prompts.json)和逐图表的种子，固定 Euler、simple、6 步、denoise 1、批量 1。将 `AFKVH3Image` 依次设为 OFF、K20、P32 可对照三种输出。基准复用预先计算的提示条件，桌面工作流重新编码提示词，载入、显存管理和时间口径可能不同。六方案表记录实验实现的时间，正式节点的复跑只用于检查数值。

| 文件 | 口径 |
|---|---|
| [54 条逐图记录](data/h3_six.csv) | `serial` 是全局次序，`position` 是该输入内的次序。`total_s = seconds + rgb_s + save_s`，依次为采样、VAE 解码含 RGB 转换、保存 PNG。解码在独立进程执行，`vae_s` 已计入 `rgb_s`。预热、模型加载和进程切换均排除。 |
| [同一张表的显存和指标](data/h3_six.csv) | `peak_mib` 取 NVML 的采样与解码峰值较大者。`alloc_mib` 是采样阶段 PyTorch 分配峰值。MAE、潜变量相对 L2、`near8` 为百分数，三尺度 F1 和均值 `contour` 为百分制。SHA-256 分别对应参照 PNG、候选 PNG 和最终潜变量。既有结果对照列空白表示没有历史同配置数据。 |
| [24 条局部记录](data/h3_windows.csv) | 四个历史窗口各六种配置。坐标原点为 4096 × 4096 原图左上角，在各裁切内独立评分。 |
| [2.3.0 核验记录](data/h3_release.json) | 采样步号从 0 计数。两档各 15 份真实切片，每份 8 头 × 16384 位置 × 128 通道。另有两档各两次正式采样，核对最终潜变量的连续内存字节 SHA-256。 |

运行 `python paper/verify.py` 可用标准库复算表格并检查记录间的一致性。[新增核验脚本](verify_six.py)分开报告原八组、去掉调参瓷器的六组、九图等权和五题材等权。另在本机安装目录从示例 API 的文本编码运行到 VAE 解码，山景 370102 的 K20 提示条件和潜变量与存档一致。按实验口径将 RGB 限制到 [0, 1]，乘 255 后取最近整数，4096 × 4096 图像的全部通道值一致。此项未比较 SaveImage 的 PNG 编码或元数据。核验哈希记录无需模型，重新测量图像或潜变量需要原始输入。原八组为既有样本，每个配置计时一次。局部窗口在观察历史差异后选定，不参与全图均值。

## English summary

Revision 3 adds a local half-phase variant, P32, and compares six key reconstructions on the original eight inputs plus one supplementary lynx case. On the eight inputs, P32 reduced mean RGB MAE by 11.68% versus K32, with lower error in four pairs. K20 had the best mean MAE and contour score. Equal weighting of five topics shifts the MAE lead to P32. The released K20 and P32 node reproduced four recorded latent hashes. Full-frame timings come from the experimental harness.

The [paired observations](data/paired.csv) compare three key codecs at fixed INT8C values, using one reference pair and three seeds. Run `python paper/verify.py` from the repository root to check the tables. The BF16 image reference was captured in a separate cached run. Model weights were kept at INT8 ConvRot throughout. Error is measured against same-seed BF16 KV images. Source images and model weights are excluded. With your own inputs you can reproduce the protocol and test sensitivity to content.

Revision 2 separates the H3 experiments from the reference-cache benchmark. On 15 slices from one 4K trajectory, K20 reduced the mean relative error of adjacent differences by 70.1% versus scaled E4M3FN. INT8C had lower overall key and difference errors than K20. In that revision, only K20 and INT8C were evaluated against native KV for the eight paired 4K renders. K20 improved the contour score in seven pairs, with a mean gain of 2.50 points on a 100-point scale. Excluding the largest gain left a 0.54-point average. The experiment does not establish that anchor preservation alone explains this difference.

Use `python paper/run_slice.py` to test the synthetic example on a CUDA GPU with Triton. The optional file argument takes a torch-saved dictionary of image-only post-RoPE BF16 tensors named `k` and `q`, both of shape [heads, side², 128]. Use `python paper/spatial/score_pair.py native.png candidate.png` with NumPy, SciPy, OpenCV and Numba to score an unregistered pair. The package includes measured tables and a comparison crop. Seven full-resolution mountain images are available as a separate download. Other full images, model weights and captured features are excluded.

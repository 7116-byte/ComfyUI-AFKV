# AFKV 论文与实验数据

[中文 PDF](AFKV.zh-CN.pdf) · [可编辑 HTML](AFKV.zh-CN.html) · [论文数值复核](verify.py) · [CPU 编解码测试](../tests/test_codec.py)

这是一篇随 2.2.0 源码公开的技术报告，未经同行评审。源文件包含排版、公式和矢量图。用安装了 Noto Sans SC 或微软雅黑的 Chromium 打开 HTML，选择 A4 纸、100% 缩放、无页边距和背景图形，关闭浏览器页眉页脚，即可打印成 PDF。

## 可独立核对的部分

在仓库根目录运行以下两条命令。第一条仅用 Python 标准库，第二条需 PyTorch。复核脚本对公开测量数据做统计和一致性检查，无法重新测出原始图片的像素指标。

```sh
python paper/verify.py
python tests/test_codec.py
```

| 数据文件 | 来源及字段说明 |
|---|---|
| [paired.csv](data/paired.csv) | 本次 2.2.0 三档轮换对照，每行一次完整采样。order 从 1 开始。rgb_mae 为 0 到 1 标度，SSIM 按 RGB 通道计算。秒数仅含采样。 |
| [cached_bf16.csv](data/cached_bf16.csv) | 同一对输入、同种子、同权重的历史 BF16 KV 驻留记录。alloc 是 PyTorch 分配峰值，driver 是整卡观测峰值，cache 是持久缓存，单位均为 MiB。该组另行测量。 |
| [exponents.csv](data/exponents.csv) | 表 1 的切片均值。e2 到 e5 指短码位数。每组尝试最大指数与均值加偏移后的候选，2、3、4、5 位对应的偏移范围为 −1 至 3、1 至 4、4 至 7、8 至 11。 |
| [anchors.csv](data/anchors.csv) | 两档各四次，种子 20261212。BF16 仅指完整锚点，E3 为自适应锚点。两组的非锚点和 V 均已量化。 |
| [kernel_pilot.csv](data/kernel_pilot.csv) | 早期 2.0 直读原型与还原后计算方案的汇总。n 为重复数，mae_2_0_pct 以相同档位的原始路径为参照。该原型不在本次插件中。 |
| [release.csv](data/release.csv) | 2.2.0 对 2.1.0 的输出一致性记录。steps 为 2 的四组只比较潜变量，未解码成图，故 png_equal 留空。 |

## 复现实验设计

- 本机环境为 RTX 5070 Ti 16 GB、ComfyUI 0.48.0、PyTorch 2.13.0+cu130、Triton 3.5.1、scikit-image 0.26.0。模型为 Qwen Image 2.1 INT8 ConvRot，文本编码器 Qwen3-VL 8B INT8 ConvRot，VAE 为 BF16。
- 参考[双图工作流](../examples/AFKV2_qwen21_2ref.json)。使用自有的两张 1024 × 1024 图，第一张提供主体，第二张提供物品。保持提示和负面提示固定。Euler，simple，25 步，CFG 1，denoise 1，批量 1。
- V 固定 INT8C。对种子 20261212、20261213、20261214 依次按 INT8C/K20/K32、K20/K32/INT8C、K32/INT8C/K20 的顺序执行。每组预热一步，清空统计后重新采样。用同一种子下的 BF16 KV 成图作参照。双 OFF 走原生策略，原生若未驻留则不能用作同驻留耗时对照。
- 本次使用独立进程内的 ComfyUI 调用，三档在同一进程轮换。记录每次采样的 PyTorch 峰值和整卡观测值，两者不可互换。计时涵盖首步写入和 24 步复用，不含提示编码、权重加载、VAE、磁盘写入。缓存容量按张量实际字节求和，不计分配器对齐。
- 对输出 PNG 解码为 RGB，转 float32 并除以 255。先逐图计算 `mean(abs(test - reference))`、`structural_similarity(reference, test, channel_axis=-1, data_range=1.0)` 与 PSNR，再跨种子取平均。六张 K20/K32 输出另与历史同档文件逐一核对了 SHA-256。
- 公开资料只含代码、示例和数值记录。未分发原图、模型、特征张量或运行环境。更换参考图、后端或权重可能改变误差和缓存占用。

## English summary

The [paired observations](data/paired.csv) compare three key codecs at fixed INT8C values, using one reference pair and three seeds. Run `python paper/verify.py` from the repository root to check the tables. The BF16 image reference was captured in a separate cached run. Model weights were kept at INT8 ConvRot throughout. Error is measured against same-seed BF16 KV images. Source images and model weights are excluded. With your own inputs you can reproduce the protocol and test sensitivity to content.

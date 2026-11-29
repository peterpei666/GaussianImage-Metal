# GaussianImage-Metal

[English](README.md) | [简体中文](README.zh-CN.md)

基于 ECCV 2024 [GaussianImage](https://github.com/Xinjie-Q/GaussianImage) 的 CPU / Apple Metal 移植，用二维 Gaussian 表示、拟合和重建单张图像。支持 Cholesky、Scale-Rotation（RS）和 3DGS 对照，以及两种 2D 模型的量化感知训练与重建。

本文采用 **2026-11-29 完整测速**：15 个配置、2,580 次 50K 步训练，共 1.29 亿步；另复用 344 份权重完成 1,032 项推理测量。默认配置保持保守数值设置，速度优先可选 `fast-combined`。

## 重建效果示例

Kodak `kodim01`，768 × 512，Cholesky / `current` / FP32，训练 50,000 步。这里使用 Kodak 首图及其现有测速权重展示效果。

| 原图 | 重建图 |
| --- | --- |
| ![Kodak kodim01 原图](docs/images/kodim01-original.png) | ![30,000 个 Gaussian 的 Cholesky 重建图](docs/images/kodim01-reconstruction.png) |

| Gaussian 点数 | PSNR | 训练耗时 | 渲染耗时 |
| --- | --- | --- | --- |
| 30,000 | 34.45 dB | 41.52 s | 0.488 ms/帧（2,047 FPS） |

耗时引用原 Apple M4 / Metal 测量：训练为拟合循环时间，渲染包含 GPU 完成等待与 CPU 图像输出。本次仅从已有权重导出图片，没有重新训练或测速。PSNR 在导出 8 位 PNG 前计算。点击图片可查看原始分辨率；另附 [指标与 SHA-256 来源记录](docs/images/kodim01-example.json)。

## 安装

在项目根目录执行。需要 Python 3.11、C++17 编译器；Metal 需要 macOS，本项目在 Apple Silicon / Apple M4 上验证。CPU 后端无需 CUDA。依赖版本以 [requirements.txt](requirements.txt) 为准。

```sh
git clone https://github.com/peterpei666/GaussianImage-Metal.git
cd GaussianImage-Metal

xcode-select --install  # macOS: install Command Line Tools if needed
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

首次调用自动构建 CPU 动态库或 Metal 原生库并编译着色器，缓存到 `.gsplat-build/`；用 `GSPLAT_BUILD_DIR` 指定独立缓存。首次编译与热态测速分开。完整数据集、权重、运行结果及虚拟环境不随 Git 分发。

## 使用方式

```sh
# Fit one image with Metal
python -m gaussianimage train photo.png --backend metal --model cholesky \
  --points 30000 --iterations 50000 -o runs/photo

# Reconstruct and evaluate the fitted checkpoint
python -m gaussianimage render --backend metal \
  --checkpoint runs/photo/gaussian_model.pth.tar -o runs/photo.png
python -m gaussianimage evaluate photo.png --backend metal \
  --checkpoint runs/photo/gaussian_model.pth.tar --benchmark 100 -o runs/photo-eval

# Fit a directory: one checkpoint per image
python -m gaussianimage train ./photos --backend metal --model rs \
  --points 5000 --iterations 3000 -o runs/rs

# Optional quantization-aware fine-tuning of a fitted 2D checkpoint
python -m gaussianimage quantize photo.png --backend metal \
  --checkpoint runs/photo/gaussian_model.pth.tar --iterations 1000 -o runs/photo-qat
```

命令默认后端为 `cpu`；加 `--backend metal` 使用 GPU。`train` 默认 Cholesky、2,000 点、1,000 步，以上 30K/50K 为显式示例；`--model rs` / `3dgs` 切换模型。训练输出 checkpoint、重建图、损失与 PSNR 记录及指标。`--checkpoint` 可从未量化权重开始拟合，但 CLI 的权重热启动不等于恢复完整优化器状态。

`train`、`quantize`、`evaluate` 可接收目录，各图片文件名主干必须唯一。批量评估时 `--checkpoint` 指向运行根目录；用 `--checkpoint-name gaussian_model.best.pth.tar` 选择 QAT 最佳权重。`render` 读取无尺寸元数据的上游裸权重时需 `--size WIDTH HEIGHT`。短边 ≤160 时 MS-SSIM 记为 `null`。输入按 EXIF 方向加载并转换为 RGB。

### 选择执行配置

CLI 支持 `--metal-math precise|raster-fast|fast`、`--metal-sort stable|unordered`、`--metal-raster legacy|ellipse|subgroup16|ballot|balanced`、`--metal-training auto|gpu|autograd` 及 `--precision fp32|bf16`。默认训练为 precise / stable / balanced / auto / fp32；推理另用 fast 指数和 unordered 累加。`--metal-sort` 控制训练普通 tile 顺序，不等于强制稳定推理。

`fast-combined` 是 benchmark 的配置名：`math_mode=fast`、`sort_mode=unordered`、`training_exp=fast`。使用下方 `--profiles fast-combined` 命令可完整复现该配置；仅给 CLI 加 `--metal-math fast --metal-sort unordered` 不会同时切换训练指数。Python 接口可用 `gsplat.backend.use_metal_options(training_exp="fast", math_mode="fast", sorting="unordered")` 配置常驻训练。

## 设计与语义

2D Metal 路径把参数、目标、L2 损失、反向和 Adan 状态保留在 GPU，每批最多提交 16 步，并处理 StepLR 边界和尾批。FP32 反向按 Gaussian 归约，融合投影/打包及光栅/MSE，复用有界缓冲区与按字节核验的激活缓存。未量化 2D 默认使用常驻训练；`--metal-training autograd` 恢复 PyTorch 损失/优化器路径，QAT 与 3DGS 使用原路径。

主线 CPU/Metal 均保留 `upstream-first-256`：每 tile 首 256 个交点及对应反向成员、原 alpha 截止与梯度系数。`balanced` 组合保守椭圆覆盖、16 lane 反向归约与 ballot 掩码；`legacy` 关闭这三项，仍可使用其余主线优化。密集 tile 保留 CPU 兼容排序。浮点累加顺序可以改变舍入与训练轨迹。

Metal 原生接口接收 CPU FP32 参数，使用 16×16 tile。超出紧凑 ID 或 tile 容量时走通用路径；实际规模受内存限制。常驻训练器和渲染器捕获创建时的参数/选项，修改输入后需重建会话。带完整求和元数据的探索权重被主线拒绝；无元数据的旧裸权重需确认来源。

## 主要测速对比

数据来自 [最终完整报告](reports/paper-final-results-20261129.md) 与 [结构化结果](reports/paper-final-results-20261129.json)。本机 Apple M4 / Metal；原论文 NVIDIA V100 / CUDA。仅对照论文有匹配速度参考的四组：Table 1 的 Kodak-24 / DIV2K X2-100 Cholesky 70K，Table 3 的 Kodak-24 Cholesky/RS 30K。每配置 172 个拟合场景，对应 124 张不同原图；50,000 步、L2、Adan、lr=0.001，每 20K 步减半，官方连续 RNG 初始化。

| 配置 | 数据集/模型/点数 | 本机训练 s | 论文训练 s | 论文/本机时间 | FPS | 论文 FPS 比例 | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current | kodak/cholesky/70K | 69.25 | 106.59 | 1.539× | 1291.4 | 61.7% | 44.13765 | 0.9984964 |
| current | div2k/cholesky/70K | 83.42 | 120.76 | 1.448× | 1118.8 | 64.4% | 39.52532 | 0.9975191 |
| current | kodak/cholesky/30K | 42.42 | 91.06 | 2.147× | 2011.2 | 78.4% | 38.56505 | 0.9960795 |
| current | kodak/rs/30K | 41.48 | 98.55 | 2.376× | 2027.7 | 87.4% | 38.83597 | 0.9963574 |
| fast-combined | kodak/cholesky/70K | 62.49 | 106.59 | 1.706× | 1362.6 | 65.1% | 44.04869 | 0.9984556 |
| fast-combined | div2k/cholesky/70K | 76.66 | 120.76 | 1.575× | 1077.4 | 62.0% | 39.52259 | 0.9975212 |
| fast-combined | kodak/cholesky/30K | 38.87 | 91.06 | 2.343× | 2030.8 | 79.2% | 38.57382 | 0.9960859 |
| fast-combined | kodak/rs/30K | 38.05 | 98.55 | 2.590× | 2017.5 | 86.9% | 38.84046 | 0.9963701 |


表中时间为每图训练循环均值，排除构造、编译、导出和写盘；`fit_ready_seconds` / `export_seconds` 在原始结果单列。FPS 是逐图 FPS 的算术均值，每种设置先做一次质量评估，再计时 100 次完整 `model()`，包含 GPU 等待和 CPU 图像输出；并非预处理复用或 GPU 批次吞吐。本机按字节验证并缓存未变参数的 CPU 激活。跨硬件比值仅表示达到论文报告数值的程度，不能解释为同硬件代码加速。

DIV2K 30K 仅有匹配质量参考，不补造速度对照。内存 RSS 与 Metal 分配量口径不同，不能相加。完整限制见 [测速边界](benchmarks/README.md#measurement-boundaries--计时边界)。

### 15 个主线训练配置

| 配置 | 相对 current 训练速度 | 组均 PSNR 差 dB | 最差单图 ΔPSNR | 下降 >0.1dB /172 |
| --- | --- | --- | --- | --- |
| current | 1.000–1.000× | +0.00000…+0.00000 | +0.00000 | 0 |
| single-step | 0.704–0.844× | -0.00000…+0.00000 | -0.00000 | 0 |
| batch-4 | 0.931–0.970× | -0.00000…-0.00000 | -0.00000 | 0 |
| batch-8 | 0.976–0.998× | -0.00000…-0.00000 | -0.00000 | 0 |
| stable-reduction | 0.999–1.013× | -0.00000…+0.00000 | -0.00000 | 0 |
| training-fast-exp | 1.027–1.049× | -0.03110…+0.00649 | -0.39285 | 6 |
| raster-fast | 0.855–0.943× | -0.00571…+0.00255 | -0.25972 | 9 |
| full-fast | 1.040–1.049× | -0.07804…+0.01351 | -0.53554 | 12 |
| unordered-training | 1.016–1.036× | -0.09384…+0.00230 | -0.42122 | 13 |
| fast-combined | 1.088–1.108× | -0.08896…+0.00878 | -0.44719 | 16 |
| bf16 | 0.521–0.565× | -0.11625…+0.01209 | -0.67252 | 14 |
| legacy-raster | 0.847–0.911× | -0.08092…+0.00318 | -0.34828 | 13 |
| ellipse-only | 0.983–1.043× | -0.03994…+0.00838 | -0.54132 | 9 |
| subgroup16-only | 0.778–0.815× | -0.04914…+0.00444 | -0.67709 | 7 |
| ballot-only | 0.860–0.915× | -0.08092…+0.00318 | -0.34828 | 13 |


`fast-combined` 在四组快 8.8%–10.8%，但最差单图 PSNR 下降 0.44719 dB，16/172 张下降超过 0.1 dB，因此保留为可选项。BF16 只压缩局部颜色/不透明度梯度，主参数、几何、损失和优化器仍为 FP32，本实现训练更慢。batch 16 优于 1/4/8。每种训练配置为单种子顺序测量，约 1% 的差距不宜解释为确定收益。

### 同权重推理与 24MP 历史记录

344 份权重各测 fast/unordered、fast/stable、precise/stable，顺序按图片轮换，不重复训练。相对 fast/unordered，stable 的成对速度几何均值为 current 权重 0.9742×、fast-combined 权重 1.0088×；precise/stable 为 0.9265× / 0.9634×。最大 PSNR 绝对差 <1e-6 dB；排序无一致优势，保留 fast/unordered 推理默认。

较早的 [24MP 全尺寸测试](reports/final-results-20261126.md) 覆盖 11 张图、50K/100K/200K 点、20K 步，平均 PSNR 为 30.642/32.970/34.910 dB，同步 FPS 为 166.0/137.3/132.1。100K 存在密集 tile 异常图且仅 10/11 张可测 GPU 批次；这是历史代码与自动选路结果，不代表当前主线。后续 [密集 tile 修复](reports/dense-tiles-20261127.json) 的单 checkpoint 配对短测为训练 127.3→75.1 ms/步、同步推理 12.8→6.5 ms；不能替代整套 24MP 重测。

### CPU / Metal 移植基线（历史版本）

早期 [CPU/Metal 配对矩阵](reports/performance.md) 在同一 M4、相同初始权重下测量 30K 点，预热 5 次后计时 20 次。下列为普通计时中位数，展示移植起点；尚未包含后续常驻训练等优化，不能与上方最终 50K 结果直接相除。

| 场景 | CPU ms | Metal ms |
| --- | --- | --- |
| Kodak Cholesky 初始训练 | 227.042 | 16.653 |
| Kodak Cholesky 初始渲染 | 125.220 | 5.883 |
| DIV2K Cholesky 初始训练 | 212.389 | 19.494 |
| DIV2K Cholesky 初始渲染 | 125.517 | 9.030 |

## 复现与验证

准备 Kodak 的 `dataset/kodak/kodim01.png`…`kodim24.png`，以及 DIV2K validation bicubic X2 的 `dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png`…`0900x2.png`。数据需自行取得，benchmark 校验文件名、尺寸与哈希。

```sh
# Inspect the plan; no training
python benchmarks/run.py --dry-run --profiles current fast-combined

# Small functional run; never a full paper comparison
python benchmarks/run.py --smoke --profiles current --output runs/paper-smoke-docs

# New complete run of selected profiles; expensive
python benchmarks/run.py --profiles current fast-combined --output runs/paper-reproduce

# Rebuild the completed local report without training (requires existing run artifacts)
python benchmarks/run.py --report-only --output runs/paper-mainline-options-20261127 \
  --report-dir runs/paper-mainline-options-20261127/reviewed-report

# Regression suites
python -m unittest discover -s tests
GI_TEST_METAL=1 python -m unittest discover -s tests
```

原始全量结果位于被 Git 忽略的 `runs/paper-mainline-options-20261127/`。主线只保留 [一个完整测速脚本](benchmarks/README.md)，默认范围即最终 15 个训练配置，以及 current / fast-combined 的同权重推理；不再运行已排除的控制组、诊断、QAT/codec 和额外大图实验。新实验使用新目录和独立协议；旧结果仅可审计，不续写、不改标来源。原测量驱动保留在 Git 提交 `0d7db5b`，详见测速说明。

## 目录与分支文档

| 路径 | 用途 |
| --- | --- |
| `gaussianimage.py` | 训练、量化、重建与评估 CLI |
| `gaussianimage_cholesky.py`, `gaussianimage_rs.py` | 2D 模型与优化器入口 |
| `gsplat/` | Python 绑定、CPU/Metal 内核、常驻训练/推理 |
| `benchmarks/` | 单脚本完整测速、论文协议与审计 |
| `reports/` | 版本化结果、CSV 和来源记录 |
| `docs/branches/` | 所有本地分支的中英文设计与结果 |
| `tests/` | CPU / Metal 正确性与边界验证 |


26 个本地分支（主线、24 个探索、1 个证据归档）见 [分支索引](docs/branches/README.zh-CN.md)。每个分支有自己的中英文 README、设计思路、数值结果、复现方式与局限；源码提交及摘要证据以 `results.json` 记录。探索分支仍是历史快照，不能套用本次主线 50K 结果。过程脚本和开发记录保留在 Git 历史提交 `0d7db5b`，主线保留最终文档与关键结果。

## 来源与许可

基于 [GaussianImage 官方仓库](https://github.com/Xinjie-Q/GaussianImage) 与论文 [GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting](https://arxiv.org/abs/2403.08551)。论文对照数值按仓库记录的 v5 Table 1 / Table 3 汇总；完整来源见报告。沿用 [MIT License](LICENSE)。

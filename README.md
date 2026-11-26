# GaussianImage Metal & CPU

基于 ECCV 2024 的 [GaussianImage](https://github.com/Xinjie-Q/GaussianImage/tree/main)，在 macOS 上可用 Metal GPU 或纯 CPU 训练和重建。保留 Cholesky、Scale-Rotation 和 3DGS 三种模型。两种 2D 模型支持上游的量化感知训练和重建。

## 安装

需要 Python 3.11 和 C++17 编译器。macOS 可用 `xcode-select --install` 安装 Command Line Tools。Metal 后端通过系统 Metal 框架在首次调用时编译着色器。C++ 后端只构建 CPU 动态库。首次运行会将动态库缓存到项目的 `.gsplat-build/`，可用 `GSPLAT_BUILD_DIR` 指定其他目录。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

命令默认使用 C++ 后端。macOS 上可在任意子命令中加 `--backend metal`。

## 单图训练、量化和重建

```sh
python -m gaussianimage train photo.png -o runs/photo --points 2000 --iterations 1000

python -m gaussianimage quantize photo.png -o runs/photo-quantized \
  --checkpoint runs/photo/gaussian_model.pth.tar --iterations 1000

python -m gaussianimage render --backend metal \
  --checkpoint runs/photo-quantized/gaussian_model.best.pth.tar -o runs/photo.png

python -m gaussianimage evaluate photo.png -o runs/photo-eval \
  --checkpoint runs/photo-quantized/gaussian_model.best.pth.tar --benchmark 10
```

- `train` 默认用 Cholesky。用 `--model rs` 选择 Scale-Rotation，或用 `--model 3dgs` 运行 3DGS 对照。可用 `--checkpoint` 从已有的未量化权重开始拟合。训练保存权重、重建 PNG、逐步损失和 PSNR，以及最终指标。
- Metal 上未量化的 Cholesky/RS 训练默认将参数、目标图像、MSE 和 Adan 状态保留在 GPU，每步只回读损失及状态，结束后同步权重用于保存。`--metal-training autograd` 选择原来的 PyTorch 损失/优化器路径。默认精度为 FP32。
- `train --backend metal --precision bf16` 可试验 BF16 颜色/不透明度局部梯度存储；几何梯度、主参数、优化器状态、损失和计算仍为 FP32。BF16 保持可选，默认 FP32。量化和 3DGS 继续使用原训练路径。
- `quantize` 从已拟合的 2D 模型开始训练，保存最终权重和训练期间 PSNR 最高的权重。量化评估使用上游的无熵编码路径，bpp 由量化参数和索引估算。
- `render` 直接从 checkpoint 重建。上游的裸 `state_dict` 缺少分辨率，使用这类文件时需传入 `--size WIDTH HEIGHT`。
- `evaluate` 用原图计算 PSNR 和 MS-SSIM，并保存重建图和 `metrics.json`。短边不超过 160 像素时，MS-SSIM 在 JSON 中记为 `null`。可选的 `--benchmark` 报告重建端到端的耗时。

通用模型入口按输入文件的实际尺寸和点数工作。论文数据集的文件名、尺寸校验位于独立 benchmark 中。合成输入已覆盖单像素、单行/列、奇数尺寸、4K，以及 0–100K Gaussian，另用原始 24MP 相机图检查 50K–200K Gaussian。超过 16 位 ID 时，至多 8192 个 tile 的推理可使用 32 位固定列表；超出该 tile 工作集或每 tile 列表容量时，使用 32 位通用 GPU 路径。

输入图像转为三通道 RGB，支持常规 PNG/JPEG/TIFF、灰度、RGBA 颜色通道、16 位灰度和归一化浮点 TIFF，并处理 EXIF 方向。Metal 模型参数使用 CPU float32 张量，内核采用 16×16 tile 及图像边界检查。

常驻 MetalTrainer 用于未量化 2D、L2、单组 Adan 和 StepLR。其他损失、优化器及冻结参数可用普通自动求导训练。协方差偏移支持标量、逐通道和逐 Gaussian 广播；这些布局以及非连续参数也可使用按字节核验的推理激活缓存。`step_many(n)` 按最多 16 步自动分块。常驻训练期间 CPU 模型为镜像，目标和辅助缓冲区在会话创建时快照，改变这些输入后创建新会话。

2D RGB sum 默认使用 `balanced` 光栅组合：GPU 完整交点累加、椭圆覆盖界、16 lane 反向归约和 ballot 覆盖掩码。密集场景不再为重现 CPU 平局排列而同步排序；点数或 tile 数超出固定列表容量时，自动改用 32 位通用 GPU 分桶。FP32 常驻训练按最多 16 步提交，任意剩余步数和 StepLR 边界会自动拆批；CLI 默认使用这一批次接口。

后续前向优化尝试了八种方案，最终仅采用有明确收益的 32 位固定列表扩展：对超过 65535 点、至多 8192 个 tile 的完整求和推理，把投影、分桶和光栅流水线从六个 dispatch 减至四个，列表占用最多 8 MiB。任何 tile 超过 256 个已接受条目时，会丢弃未完成输出并使用通用 GPU 列表继续执行；不会改成 CPU 排序，也不会截断贡献。训练与反向内核沿用此前实现。`--metal-forward baseline` 或 `use_metal_options(forward_mode="baseline")` 可单独关闭本轮前向扩展。

七份固定权重的六轮交错复测中，70K Cholesky 同步完整前向为 0.822→0.733 ms（约 1.12 倍），完整 GPU 流水线为 0.348→0.305 ms（约 1.14 倍）。低点数及 24MP 对照保持原路径；宽列表扩展到 24MP 的原型出现降速，未纳入默认。四组 20,017 步普通图训练、24MP Cholesky 6,001 步拟合和密集 RS 5,001 步续训，共新增 91,070 步，定期对照同一份权重的前向、GPU 批次、梯度和优化器有限值。短窗口有新旧相同路径交替出现的延迟尖峰，原始样本保留。普通图训练随高斯覆盖扩大，后期每步耗时比前段增加约 15–51%，对应半径及交点数增长，采样的批次路径没有变化；密集续训窗口耗时仅增加约 0.7%。完整结果、异常/切路记录及八项方案见[前向长跑与集中度复核](reports/forward-validation-20261127.json)。

这里有一项明确的数值语义变化：`balanced` 累加全部交点，取消上游 RGB sum 每 tile 首 256 个交点的截断。它不只是改变累加顺序。在真实图片上的质量差异很小，但人为将大量高斯集中到单像素时，差异可以明显增大。需要复现旧权重/旧输出的截断和成员选择时，使用 `--metal-raster legacy`，或 Python 的 `use_metal_options(raster_mode="legacy")`。CPU 的默认 sum 也使用完整交点，保持两后端一致；BF16 常驻训练暂保留 legacy 实现。

本轮实测六种方案，采用上述四项组合；FP16 前向暂存没有稳定提速，提高 alpha 截断门槛导致密集图 MS-SSIM 下降约 0.00579，两者均未纳入生产路径。最终生产源码在 Kodak/DIV2K、Cholesky/RS、30K/50K/70K 点的 3000 步对照中，默认精确训练数学加速 1.138–1.220 倍（平均 1.167 倍），PSNR 最多下降 0.01543 dB，MS-SSIM 最多下降 0.0000320；fast math 下加速 1.111–1.121 倍，PSNR 最多下降 0.03656 dB。另有两个 seed 的 3000 步原型对照，最大 MS-SSIM 下降为 0.0000659。真实 24MP／100K 密集 RS checkpoint 续训 200 步，默认数学为 74.31→21.92 ms/步（3.39 倍），PSNR +0.000427 dB、MS-SSIM +0.0000136；fast math 为 72.09→20.01 ms/步（3.60 倍）。24MP／200K 另一张图为 19.43→19.85 ms/步，没有提速。同步前向结果有涨有跌，不能据此宣称所有输入都更快。85 项 CPU/Metal 回归通过，另有 32 组边界前后测速。测量范围、六项方案、默认数学复核和原始记录见[光栅组合优化复测](reports/raster-optimization-20261127.json)。

极端集中输入确实可能产生大差异：在 256×256、4096 个同中心、尺度 4、每点颜色为 0.5/N 的受控测试中，完整求和峰值为 0.5，legacy 为 0.03125，最大像素差 0.46875，图像间 MS-SSIM 约 0.9317。检查现有 Kodak/DIV2K 与大图的 405 份 checkpoint，共 4,047,798 个 tile，只有一个 tile 的包围盒交点超过 256（266 个），未发现任一像素有超过 256 个有效贡献。进一步将密集 RS 续训至 25,001 步后，有 4 个 tile 出现超过 256 个有效贡献，最高 326；这些 tile 共 244 个像素超过该贡献数上限；同权重完整求和比 legacy 的 PSNR 高 0.01355 dB、MS-SSIM 高约 0.000100，但局部最大像素差达 0.5813，1705 个像素的差超过 1/255。既有 405 份权重的结果不能作为后续训练或任意输入的保证；完整求和与旧截断的差别应与普通舍入误差区分。

固定权重的 `MetalRenderer.benchmark_full()` 支持普通和密集场景。balanced 每帧重做 GPU 投影、计数、分桶及光栅化，整批只等待一次，`dense_sort_replay=false`；不需要准备 CPU 兼容排列。legacy 密集批次仍可在构造时保存精确 CPU 排列，逐帧在 GPU 核验覆盖并重建列表，以 `dense_sort_replay=true` 标明。构造和最终图像回读不计入批次吞吐，固定参数快照改变后应重建渲染器。

复测命令（GPU 任务顺序执行，默认使用 fast math；加 `--math-mode precise --training-exp precise` 检查默认精确训练数学）：

```sh
.venv/bin/python benchmarks/raster_search.py --variants base balanced-ballot \
  --iterations 3000 --output runs/performance/raster-recheck
.venv/bin/python benchmarks/raster_search.py --cases dense-r large-r \
  --variants base balanced-ballot --iterations 200 --output runs/performance/raster-big-recheck
.venv/bin/python benchmarks/raster_boundaries.py --output runs/performance/raster-boundaries.json
```

benchmark 中 `balanced-ballot` 是当前公共 `balanced` 的四项组合；历史实验标签 `balanced` 只包含前三项。被淘汰的 half/cutoff 实现保存在本机 `runs/performance/raster-search-20261127/experiment-source-v2`，可用 `--source-root` 指定快照复测。

投影、光栅和球谐入口检查 CPU FP32 属性与逐点张量形状，投影和光栅使用 16×16 tile 布局；半径与 tile 计数使用 int32，错误布局会在调用原生代码前报错。图像尺寸须为正整数，像素总数须能用原生 32 位索引表示，实际可处理规模还受内存限制。球谐支持 0–4 阶及任意匹配的批次维度，包括非连续与空批次输入。空场景输出背景，alpha 为零。

较早的[兼容性复核](reports/compatibility-review-20261127.json) 记录 74 项 CPU/Metal 回归、20 个合成边界场景及密集 24MP checkpoint 的交错复测。该 checkpoint 的热态同步推理由 56.6 ms 降至 13.3 ms，两轮新版本的完整 FP32 输出均与旧版逐位一致；首次排序和几何变化的训练不包含这项缓存收益。

此前保持 legacy 语义的[密集 tile 训练与 GPU 批次复测](reports/dense-tiles-20261127.json) 以这份代码为基线。在真实 24MP／100K checkpoint 的 64 步交错续训中，训练从 127.3 降到 75.1 ms/步，同步推理从 12.8 降到 6.5 ms；损失、梯度、主参数及 Adan/StepLR 状态逐位一致。此前不可用的密集 GPU 批次现可运行，16 帧批次约 143 FPS，按上述 `dense_sort_replay` 边界计时。79 项回归通过，另覆盖两张真实 24MP 图、200K 点、Kodak 与 ID/tile/单像素边界；普通路径没有统一提速结论。

复测使用匹配的源码快照，避免把旧原生库与新的 Metal 状态协议混用；不匹配时会明确报错。`GSPLAT_METAL_COMPAT_SORT=torch` 可强制原排序用于诊断。原始样本、源码指纹、独立训练内存和小图扩展复测均在报告中。复跑密集大图对照：

```sh
.venv/bin/python benchmarks/dense_tiles.py \
  --baseline-root runs/performance/dense-tiles-20261127/baseline-source \
  --cases real-dense real-dense-fast --frames 64 --steps 64 \
  --output runs/performance/dense-tiles-recheck
```


## 批量运行

`train`、`quantize` 和 `evaluate` 都接受图片目录。每张图单独拟合，结果位于输出目录的同名子目录下。批量加载权重时，`--checkpoint` 指向原运行目录。用 `--checkpoint-name` 选取每张图目录中的最佳权重。

```sh
python -m gaussianimage train ./photos --backend metal --model rs \
  --points 5000 --iterations 3000 -o runs/rs

python -m gaussianimage quantize ./photos --backend metal \
  --checkpoint runs/rs --iterations 3000 -o runs/rs-quantized

python -m gaussianimage evaluate ./photos --backend metal \
  --checkpoint runs/rs-quantized --checkpoint-name gaussian_model.best.pth.tar -o runs/rs-eval
```

## 移植与验证

- C++ 和 Metal 共享投影、分块、球谐、光栅化及其反向计算源码。2D Metal 渲染路径保留中间数据，前向和反向各提交、等待一次。CLI 的未量化 2D Metal 训练进一步将参数变换、L2 损失、反向和 Adan 串入每批最多 16 步的一次提交、等待；量化和其他损失保留 PyTorch 路径。
- 保留上游公式、alpha 阈值和反向传播系数。默认 balanced 取消 RGB sum 首 256 个交点截断，legacy 可恢复旧语义。GPU 梯度并行归约、数学设置和累加顺序也会造成浮点差异。
- Python 中可通过 `with use_backend("metal"):` 选择后端，函数从 `gsplat.backend` 导入。原生算子接收 CPU 张量、使用 float32 数据，并按 16×16 分块。
- 本项目在 Apple Silicon 上验证。运行 `python -m unittest discover -s tests` 检查 C++ 路径，或运行 `GI_TEST_METAL=1 python -m unittest discover -s tests` 对照同一输入在 CPU 和 Metal 上的渲染与梯度。

### 算子级测速

`benchmarks/benchmark.py` 在独立进程中测量训练或渲染，报告端到端 median / p95、原生算子耗时、Metal GPU 时间戳、缓冲区分配与复制、进程 RSS 和 PyTorch 算子内存事件。首次调用与预热耗时另记，稳态计时默认预热 5 次、测量 20 次。PyTorch 的详细 profiler 单独执行 3 次。

```sh
.venv/bin/python benchmarks/benchmark.py dataset/kodak/kodim01.png \
  --backend metal --phase train --points 30000 --threads 2 \
  --output runs/performance/kodak-metal-train.json

.venv/bin/python benchmarks/suite.py
.venv/bin/python benchmarks/report.py
```

完整矩阵覆盖两张真实图、三种模型、CPU 与 Metal 的训练和渲染，另含已有的 1,000 步 Cholesky 权重。已训练场景读取 `runs/reproduction/metal-precise-*/step-1000.pth.tar`。矩阵逐个执行 32 个短时场景，原始计时及 Chrome trace 位于 `runs/performance/full/`，汇总报告和 CSV 位于 `reports/`。

### Metal 优化

优化前的代码和测速报告保存在提交 `59342d5`，标签为 `metal-performance-baseline`。当前 Metal RGB 光栅器使用 tile 缓存和寄存器累加。2D 求和反向采用 SIMD 局部归约与按 Gaussian 的二次合并，3DGS 反向采用 SIMD 归约。共享缓冲区按调用线程缓存复用。

2D balanced 使用 GPU 分桶和无序求和，不需要密集 CPU 排序。legacy 为保留旧结果，在密集求和 tile 或超出 GPU 排序容量时保留兼容排序；3DGS 的有序 alpha 混合仍使用原路径。以下报告记录的是各自历史版本。

优化前后的耗时、内存及画质对照见 [Metal 优化报告](reports/metal-optimization.md)。单独复测 Metal 可运行以下命令。

```sh
.venv/bin/python benchmarks/validate_metal.py
.venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/optimized
.venv/bin/python benchmarks/compare_metal.py
```

在提交 `7912ec3` 的基础上，2D 模型的普通训练、量化训练和解码均使用 GPU 驻留路径。计算图持有前向状态，反向结束后可复用缓冲区；交点容量不足会增加同步，legacy 的密集兼容排序也会增加同步。公开的 `xys`、`radii`、最终图像和参数梯度继续通过 CPU 张量接口返回。3DGS 保留上一轮路径。

复制与同步次数、算子 GPU 耗时、RSS / Metal 资源占用和 1,000 步画质结果见 [中间数据驻留报告](reports/metal-residency.md)。驻留减少往返复制，同时增加需要保留到反向的 Metal 资源。普通测速每个方向只提交一次；分段诊断为了获取 GPU 时间戳，按阶段提交并在最后统一等待。

```sh
.venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/resident
.venv/bin/python benchmarks/validate_metal.py --output runs/performance/resident-validation.json
.venv/bin/python benchmarks/compare_resident.py
```

交错复测由 `benchmarks/paired_resident.py --baseline-root /path/to/7912ec3-source` 执行，需要一份从基线提交导出的源码；每轮交换新旧版本的执行顺序。原始测量和训练文件保存在 `runs/performance/`，Git 中保存代码与汇总报告。

### 全 GPU 训练与精度实验

基于 `e5f80c3` 的损失/优化器迁移、算子时间、内存和重复 1,000 步画质测试见 [全 GPU 训练与 BF16 报告](reports/metal-training.md)。报告同时记录 FP32 运行波动，以及 BF16 引入的额外舍入。

```sh
GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/validate_training.py
.venv/bin/python benchmarks/benchmark.py dataset/kodak/kodim01.png \
  --backend metal --phase train --training-engine gpu --precision fp32 \
  --output runs/performance/gpu-training.json
```

Python 中可在 `use_backend("metal")` 范围内使用 `with MetalTrainer(model, target) as trainer:`，从 `gsplat.training` 导入。调用 `trainer.step()` 不更新 CPU 模型镜像；需要读参数或调用模型重建时，先调用 `trainer.sync()`。正常离开上下文会导出参数和 Adan 状态。训练器支持未量化的 2D L2、单参数组 Adan（不含梯度裁剪）和 StepLR。

`trainer.step_many(8)` 在支持固定 tile 列表的 FP32 场景中每步使用 10 个 dispatch，math/sort 选项保持该路径，整批提交并等待一次。固定列表用 16 位 ID，遇到密集 tile 时从首个未完成的步骤改走通用分桶；balanced 全程留在 GPU，legacy 使用兼容排序。`trainer.geometry()` 在导出时重建连续的 32 位列表。

FP32 训练初始化时建立一次按图像位置排序的反传工作表。光栅反传按这张表访问 Gaussian，参数和梯度仍按原始 ID 存放。默认允许更多具有有限保守覆盖界的 Gaussian 使用紧凑像素遍历，减少无贡献遍历并改变部分 FP32 求和顺序。使用 `use_metal_options(training_reduction="stable")` 可恢复此前较严格的条件数门槛。

未量化 2D Metal 推理默认使用快速 FP32 指数、FMA 和普通固定 tile 内的无序累加。默认 balanced 密集 tile 累加全部交点。可用 `use_metal_options(inference_exp="precise")` 选择精确指数、分离乘加；若还需要旧 first-256 成员及顺序，同时选择 `raster_mode="legacy", inference_sort="stable"`。常驻训练默认使用精确指数，`use_metal_options(training_exp="fast")` 可试验训练快速指数。此前保持 legacy 截断的 108 个正式 checkpoint 快速渲染实验中，图像最大绝对差为 6.56e-7，采样的 8 位 RGB 每张最多 18 个通道值相差一级；这不是当前 balanced 的全输入误差界。无序累加的末位可随调度变化。

### FP32 光栅反向与排序

在 `60bf689` 基础上，2D 排序省去冗余的 64 位深度键，使用 SIMD 前缀和与寄存器内 ID 排序；光栅化使用对齐的 Gaussian 参数缓存，反向复用横坐标计算并跳过精确无贡献的像素。该历史版本保留原 alpha 门槛、首批 256 交点和密集排序回退；当前默认 balanced 的变化见上文，默认精度仍为 FP32。

[FP32 光栅反向与排序报告](reports/metal-raster-sort.md) 包含两轮交错测速、排序子阶段时间、RSS/Metal 资源峰值、1,000 步画质以及与旧 GPU 实现的逐位中间结果对照。报告中的单步接口每步提交并等待一次，回读 52 字节。

```sh
.venv/bin/python benchmarks/raster_sort_suite.py --baseline-root /path/to/60bf689-source
.venv/bin/python benchmarks/compare_raster_sort.py
```

### 论文画质实验

```text
dataset/
├── kodak/                      # kodim01.png 至 kodim24.png
├── DIV2K_valid_HR/              # 0801.png 至 0900.png，验证集原图
└── DIV2K_valid_LR_bicubic/X2/   # 0801x2.png 至 0900x2.png，论文评估输入
```

论文的 DIV2K 画质实验使用官方 bicubic ×2 验证集。论文表 5 使用 Cholesky、30,000 个高斯和 50,000 步 Adan 训练。下面用相同模型、点数和初始种子做 1,000 步短期对照。参见 [arXiv v5 表 5](https://arxiv.org/html/2403.08551v5#A3.T5) 和 [DIV2K 数据集主页](https://data.vision.ee.ethz.ch/cvl/DIV2K/)。

```sh
for backend in cpu metal; do
  python -m gaussianimage train dataset/kodak/kodim01.png --backend "$backend" \
    --model cholesky --points 30000 --iterations 1000 --seed 1 -o "runs/quality/kodim01-$backend"
  python -m gaussianimage train dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png --backend "$backend" \
    --model cholesky --points 30000 --iterations 1000 --seed 1 -o "runs/quality/0801x2-$backend"
done

python -m gaussianimage evaluate dataset/kodak/kodim01.png --backend cpu \
  --checkpoint runs/quality/kodim01-metal/gaussian_model.pth.tar -o runs/quality/kodim01-cpu-eval
```

上游版本为 [GaussianImage `d53393b`](https://github.com/Xinjie-Q/GaussianImage/tree/d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1) 和其子模块 [gsplat `bcca3ec`](https://github.com/XingtongGe/gsplat/tree/bcca3ecae966a052e3bf8dd1ff9910cf7b8f851d)。保留 [GaussianImage 的 MIT 许可](LICENSE)、[gsplat 的 Apache-2.0 许可](gsplat/LICENSE) 和 [GLM 许可](gsplat/native/glm-LICENSE)。

引用请使用原论文 [GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting](https://arxiv.org/abs/2403.08551)。


### 无原子链表反向与常驻前向渲染

FP32 2D 反向现在由每个 SIMD group 独占一个 Gaussian，直接归约并写出梯度，删除生产路径的 tile partial、原子 Heads/Next 链表和二次归约。前向采用 64 线程、每线程四像素、64 Gaussian 分批暂存，复用参数读取和横坐标计算。该历史版本默认保留 FP32 精确数学与稳定 ID 顺序。详细算子时间、内存、排序/fast math 消融和两数据集 1000 步结果见 [前向与反向优化报告](reports/metal-forward-backward.md)。

可分别试验快速数学与无序累加：

```sh
python gaussianimage.py train dataset/kodak/kodim01.png --backend metal \
  --iterations 1000 --metal-math raster-fast -o runs/raster-fast
python gaussianimage.py train dataset/kodak/kodim01.png --backend metal \
  --iterations 1000 --metal-math fast --metal-sort unordered -o runs/fast-unordered
```

`--metal-math precise` 是默认值；`raster-fast` 仅加速光栅内核，`fast` 对常驻训练/渲染的全部内核启用快速 FP32 数学函数、FMA 和编译器浮点优化。它们没有切换到 BF16。训练指标记录运行选项，非默认模式额外报告 `precise_reference`，用精确渲染器评估最终 FP32 权重。

在 legacy 中，`--metal-sort unordered` 只跳过普通 tile 的 ID 排序，密集 tile 仍保留 first-256 的兼容排序。balanced 本身允许 GPU 无序累加并处理全部交点。FP32 加法次序会影响舍入与训练轨迹；3DGS 的透明度合成继续按深度排序。

固定权重连续渲染可复用投影和分桶结果：

```python
from gsplat.backend import use_backend, use_metal_options
from gsplat.rendering import MetalRenderer

# model 是已加载权重的未量化 Cholesky/RS CPU float32 模型。
with use_backend("metal"), use_metal_options(math_mode="precise"):
    with MetalRenderer(model) as renderer:
        renderer.render(readback=False)  # 像素留在 GPU；本接口每帧仍等待完成
        image = renderer.readback()      # 需要时再取 CPU NCHW 图像
        rates = renderer.benchmark(200)  # 批量 GPU 栅格吞吐，排除准备、回读和显示
```

`MetalRenderer` 捕获创建时的权重；训练更新后需重建。`evaluate --benchmark N` 继续报告含投影、排序、回读的 `rendering_fps`，另外报告复用预处理的 `prepared_gpu_fps` 和批量 wall time，二者测量范围不同。Python 创建的训练器、渲染器和 autograd 图会保留创建时的数学/排序选项。

## Metal 深度性能诊断

[深度测速与瓶颈报告](reports/metal-deep-profile.md) 包含 GPU pass 时间戳、CPU 提交/排队/唤醒、真实分配与复制字节、Xcode 硬件缓存 miss/带宽/occupancy、固定几何回放，以及桌面争用对尾延迟的影响。正式延迟不启用分阶段采样；诊断单独运行，并测量诊断扰动。

```sh
.venv/bin/python benchmarks/deep_profile.py --suite --rounds 3 --repeats 100 \
  --output runs/performance/deep-profile/reproduction
.venv/bin/python benchmarks/report_deep_profile.py \
  --input runs/performance/deep-profile/reproduction --output reports/metal-deep-profile-data
MTL_CAPTURE_ENABLED=1 .venv/bin/python benchmarks/deep_profile.py \
  dataset/kodak/kodim01.png --rounds 1 --repeats 10 --capture-mode passes \
  --capture runs/performance/training-passes.gputrace --output runs/performance/capture.json
```

`GSPLAT_METAL_PROFILE_MODE` 只在 `profile_kernels` 范围内生效：`production` 保留单 encoder，`passes` 用单 command buffer 的多个 encoder，`counters` 在这些 encoder 边界采样 GPU 时间戳，`split` 则逐阶段提交（原诊断行为，默认）。M4 公开 API 只支持 pass 边界时间戳；更完整的硬件计数器需在 Xcode 打开 `.gputrace`，勾选 **Profile after replay**，进入 Performance → Counters → Share → Export Encoder Counters。硬件回放会改变调度和缓存状态，不能代替普通延迟。

`benchmarks/benchmark.py --preheat 200` 可在重置权重前额外预热，减少 GPU 频率爬升对短时测速的影响。完整消融使用 `benchmarks/run_raster_ablation.py`，报告由 `benchmarks/compare_raster_ablation.py` 生成。`trainer.geometry()` 在 FP32 下按需重算诊断局部梯度，额外分配和 GPU 工作不属于生产训练路径。


### 主线前向与训练优化

[主线优化与数值验收报告](reports/metal-mainline-optimization.md) 记录 Cholesky/RS 的前向、训练和量化解码对照。光栅前向用行列覆盖位图减少无贡献计算，训练融合光栅与 MSE 图像梯度，推理直接输出连续 NCHW。最终争用窗口中 Cholesky 完整前向加速约 1.64–1.97 倍，默认每步 16 个 dispatch。四组 1,000 步训练的最终权重和重建均与旧版逐位一致，量化链路也完成逐位验收。完整计时边界、原始样本和标量 loss 舍入差异见报告。

### Kodak 30K 前向渲染测速

完整跑 Kodak-24、DIV2K bicubic ×2 验证集 100 张及 Cholesky/RS 两种模型，可使用 `benchmarks/paper_full_suite.py`。对应论文表 3、表 5 加 0.5 模型行的 30K/50K 设置从头训练共 248 个场景。全部正式测量先完成，再启动独立诊断进程；汇总内存只取正式进程，诊断不进入整体计时或峰值。支持逐场景续跑。启动命令、计时边界与内存口径见[完整测试说明](benchmarks/PAPER_FULL_SUITE.md)。

Cholesky 与 Scale-Rotation 均支持共享输入和完整推理。标准 30K 稀疏场景的 precise、stable 路径使用四个 dispatch。CPU 激活按原始参数逐字节检查后复用，参数变化立即重算，每帧仍重新投影、分桶和光栅化；balanced tile 使用 GPU 无序累加；legacy 普通 tile 执行 GPU 排序，密集 tile 可复用严格核验的 CPU 排列。30K 参数快照约增加 0.57 MiB。输出池最多保留 8 个空闲图像 allocation；容量按设备推荐工作集的 1/32 限制在 64–512 MiB，支持复用完整 24MP FP32 输出。闲置原生会话另按相同预算限制，较大点数也可保留几何资源和激活快照。历史测量、消融和数值验证见[CPU 参数与提交等待优化](reports/metal-latency-forward.md)。

两种模型使用同一命令顺序测速，默认读取现有的 Kodak kodim01 30K、50,000 步权重，使用 precise FP32。

```sh
.venv/bin/python benchmarks/benchmark_render.py --both --paper --threads 1 \
  --wait-mode spin --breakdown --output runs/performance/dual-render-latest.json
```

使用 --paper 按论文采用外层计时器测量每轮 100 次完整 model()，--breakdown 在普通计时结束后单独采集 CPU/native 与 GPU pass 诊断。--wait-mode spin 主动等待最多 2 ms 后转为阻塞，会增加 CPU 占用；默认 blocking，可用同一脚本对照。--parameter-cache off 可测每帧重算 CPU 激活。

可加 --full-gpu-batch 测量每批 1/4/16/100 帧的完整 GPU 流水线。支持固定列表的场景每帧重做四个 dispatch，其余场景使用通用分桶，批末统一等待一次。该项使用构造时快照的 CPU 参数、只保留最后一帧回读，单独记录为 full_gpu_batches。提交策略和历史批次曲线见[提交和完成通知实验](reports/metal-submission-latency.md)。

去掉 --both 并加 --all 可测 Cholesky 全部 24 张。--checkpoint 可指定单模型权重，--rs-checkpoint 可覆盖统一命令中的 RS 权重。--both --all 需要同时提供 --rs-checkpoint-root，目录应含 kodim01 至 kodim24 的已训练 RS 权重。脚本分别汇总两种模型。

脚本默认预热 100 次，测量 5 轮，每轮 200 帧，保存均值 FPS、median/p95/p99 延迟、逐次样本、权重/代码指纹和设备状态。结果写入 runs/performance/render-benchmark.json。

- full_cpu_output 为完整 model() 前向，逐帧检查 CPU 参数内容、按需重算激活，并执行投影、分桶/排序、光栅和完成等待，返回可直接访问的 CPU NCHW 图像。
- prepared_cpu_output 复用固定模型的 GPU 预处理，每帧绘制、等待并复制出独立 CPU 图像。
- prepared_gpu_batch 每批绘制 100 帧，报告 GPU 平均单帧耗时和吞吐。

[本轮前向优化记录](reports/metal-render-forward.md) 说明共享内存输出、投影/打包融合和覆盖掩码缓存。完整前向的 CPU 图像直接持有完成后的 Metal Shared allocation，Tensor 和切片决定其存储生命周期；后续渲染使用独立 allocation。MetalRenderer 构造时快照权重并预计算覆盖掩码，每帧继续执行 Gaussian 的 exp、颜色加权和累加。

### Kodak 全集：论文设置及 fast math 对照

手动启动（默认顺序运行 precise、raster-fast、fast，全部 FP32）：

```sh
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python benchmarks/kodak_paper.py
```

默认对齐论文表 3：Kodak 原分辨率 24 张、Cholesky、30,000 Gaussian、50,000 步、L2/Adan、初始 lr=0.001，每 20,000 步减半。50,000 Gaussian 是上游代码的默认参数，不是表 3 的点数；如需这一预算，用 `--points 50000 --output runs/kodak-50k`，脚本不会将其自动与表 3 比较。

- `--dry-run` 仅检查文件存在并打印配置，不训练、不创建结果目录。
- `--math precise` 只跑精确组；默认三组各自独立进程、相同 seed 和图像顺序，禁止并发 GPU 测速。该历史三组协议使用 stable ID 排序；当前 balanced 允许重排，复现原协议时需用 `GSPLAT_METAL_RASTER=legacy`。
- 按上游仅在全集开始时设 seed，图像之间连续使用随机数流。已完成图像保存 RNG 状态；重复相同命令会跳过它们并恢复随机数流。中断中的那张图从头重跑，避免把分段训练时间误当完整时间。
- 训练计时只含完整训练循环及每 10 步的进度更新、必要 GPU 完成等待；编译预热使用丢弃模型并恢复 RNG，初始化/目标上传、最终参数导出、评估、读写盘均在区间外。
- 前向先做一次质量评估，再对完整 `model()` 渲染 100 次取平均，包含每次投影、分桶/排序、光栅、等待和 CPU 图像回读/布局转换，不复用预处理，不计磁盘操作。CUDA 原版输出留在 GPU，且上游计时未显式 synchronize；本脚本保留同步完成与 CPU 回读，因此不把异步提交或仅 GPU 栅格当作论文 FPS。
- 每组既报告自身渲染器的 PSNR/MS-SSIM，也统一用 precise 渲染最终 FP32 权重，报告 `reference_psnr/reference_ms_ssim`。跨模式质量比较使用后者。

结果默认在 `runs/kodak-paper-table3/`。各模式保存逐图权重、重建 PNG、`metrics.json`、`summary.json/summary.csv`；三组完成后根目录生成 `comparison.json/comparison.csv`，列出精确参考画质差异、训练加速比与 FPS 比。全集 FPS 按上游取逐图 FPS 的算术平均，同时另列平均延迟的倒数。配置、输入文件和代码指纹不同会拒绝混用旧输出目录。只有 24 张全部完成且设置匹配时，才生成论文表 3 的比较项；M4 与 V100 的硬件差异仍需保留。


### 原始 24MP 大图测试

统一入口 `./benchmarks/run_paper_comparison.sh` 在未量化表示和可选路径比较完成后，追加 `dataset/big_images` 的原始分辨率测试。也可单独启动：

```sh
./benchmarks/run_big_images.sh
```

默认 11 张 × 50K/100K/200K Gaussian × 20K 步，共 33 组；每 2000 步保存权重和全尺寸 PNG，计算 PSNR/MS-SSIM、同步渲染 FPS、完整 GPU 批次 FPS，并记录训练/评估的耗时与内存，共 330 个快照。各 Gaussian 预算自动测速选择模型及通过 50K 画质对照的路径，保留快速推理优化。全分辨率 MS-SSIM 分条计算，不预先缩小图像。支持恢复最后一个完整快照的 Adan/StepLR 状态。设置、测量口径、内存定义和短跑预估见 [大图测试说明](benchmarks/BIG_IMAGES.md)。

量化模型的无梯度 `forward_quantize()` 和 `decompress_wo_ec()` 也使用固定/通用列表、快速指数与 FMA 的推理路径。用 `use_metal_options(inference_exp="precise", inference_sort="stable")` 可恢复精确渲染选项，量化训练的可微前向保留其训练选项。

正式入口会实时显示编码进度，同时保留 worker 日志。大图进度条显示当前场景、Gaussian 点数、轮次、速度、预计剩余时间，以及编码、保存、画质评估和渲染测速阶段。可用 `benchmarks/portability_audit.py --output runs/portable-check.json` 对独立于数据集的合成边界输入复查路径、分配和画质。

统一完整测速入口已移除 QAT 与量化 codec 阶段，仅运行未量化表示训练、执行路径对照及原始大图测试。独立量化 API 和历史实验代码保留。

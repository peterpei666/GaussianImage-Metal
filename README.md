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

- C++ 和 Metal 共享投影、分块、球谐、光栅化及其反向计算源码。2D Metal 渲染路径保留中间数据，前向和反向各提交、等待一次。CLI 的未量化 2D Metal 训练进一步将参数变换、L2 损失、反向和 Adan 串为每步一次提交、等待；量化和其他损失保留 PyTorch 路径。
- 保留上游公式、阈值和分支，包括 RGB 求和光栅器每个 tile 只处理首批 256 个交点，以及原有的反向传播系数。GPU 梯度并行累加、设备数学函数和同深度交点排序可能造成浮点差异。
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

常规路径的 Gaussian 分桶和排序在 GPU 上执行。为保留原结果，密集求和 tile、超出 GPU tile 排序容量的输入，以及影响 alpha 混合的相同深度，会自动回退到原有排序。全零深度的常规 tile 按 Gaussian ID 打破平局，浮点累加顺序可能产生微小差异。

优化前后的耗时、内存及画质对照见 [Metal 优化报告](reports/metal-optimization.md)。单独复测 Metal 可运行以下命令。

```sh
.venv/bin/python benchmarks/validate_metal.py
.venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/optimized
.venv/bin/python benchmarks/compare_metal.py
```

在提交 `7912ec3` 的基础上，2D 模型的普通训练、量化训练和解码均使用 GPU 驻留路径。计算图持有前向状态，反向结束后可复用缓冲区；交点容量不足和密集 tile 的兼容排序会增加同步。公开的 `xys`、`radii`、最终图像和参数梯度继续通过 CPU 张量接口返回。3DGS 保留上一轮路径。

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

### FP32 光栅反向与排序

在 `60bf689` 基础上，2D 排序省去冗余的 64 位深度键，使用 SIMD 前缀和与寄存器内 ID 排序；光栅化使用对齐的 Gaussian 参数缓存，反向复用横坐标计算并跳过精确无贡献的像素。保留原 alpha 门槛、首批 256 交点和密集排序回退，默认精度仍为 FP32。

[FP32 光栅反向与排序报告](reports/metal-raster-sort.md) 包含两轮交错测速、排序子阶段时间、RSS/Metal 资源峰值、1,000 步画质以及与旧 GPU 实现的逐位中间结果对照。参数缓存增加少量内存；常规训练仍每步一次提交/等待，仅回读 52 字节。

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

FP32 2D 反向现在由每个 SIMD group 独占一个 Gaussian，直接归约并写出梯度，删除生产路径的 tile partial、原子 Heads/Next 链表和二次归约。前向采用 64 线程、每线程四像素、64 Gaussian 分批暂存，复用参数读取和横坐标计算。默认保留 FP32 精确数学与稳定 ID 顺序。详细算子时间、内存、排序/fast math 消融和两数据集 1000 步结果见 [前向与反向优化报告](reports/metal-forward-backward.md)。

可分别试验快速数学与无序累加：

```sh
python gaussianimage.py train dataset/kodak/kodim01.png --backend metal \
  --iterations 1000 --metal-math raster-fast -o runs/raster-fast
python gaussianimage.py train dataset/kodak/kodim01.png --backend metal \
  --iterations 1000 --metal-math fast --metal-sort unordered -o runs/fast-unordered
```

`--metal-math precise` 是默认值；`raster-fast` 仅加速光栅内核，`fast` 对常驻训练/渲染的全部内核启用快速 FP32 数学函数、FMA 和编译器浮点优化。它们没有切换到 BF16。训练指标记录运行选项，非默认模式额外报告 `precise_reference`，用精确渲染器评估最终 FP32 权重。

`--metal-sort unordered` 仅跳过普通 tile 的 ID 排序。sum 渲染在数学上无序，但 FP32 加法次序会影响舍入与训练轨迹；超过 256 交点的 tile 仍兼容排序，保持原 first-256 选择。两项实验仅用于 2D 模型，3DGS 的透明度合成继续按深度排序。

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

`benchmarks/benchmark.py --preheat 200` 可在重置权重前额外预热，减少 GPU 频率爬升对短时测速的影响。完整消融使用 `benchmarks/run_raster_ablation.py`，报告由 `benchmarks/compare_raster_ablation.py` 生成。`trainer.geometry()` 在 FP32 下按需重算诊断局部梯度，额外分配和 GPU 工作不属于生产训练路径。


### Kodak 全集：论文设置及 fast math 对照

手动启动（默认顺序运行 precise、raster-fast、fast，全部 FP32）：

```sh
OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python benchmarks/kodak_paper.py
```

默认对齐论文表 3：Kodak 原分辨率 24 张、Cholesky、30,000 Gaussian、50,000 步、L2/Adan、初始 lr=0.001，每 20,000 步减半。50,000 Gaussian 是上游代码的默认参数，不是表 3 的点数；如需这一预算，用 `--points 50000 --output runs/kodak-50k`，脚本不会将其自动与表 3 比较。

- `--dry-run` 仅检查文件存在并打印配置，不训练、不创建结果目录。
- `--math precise` 只跑精确组；默认三组各自独立进程、相同 seed 和图像顺序，禁止并发 GPU 测速。默认保持 stable ID 排序，隔离 fast math 的影响。
- 按上游仅在全集开始时设 seed，图像之间连续使用随机数流。已完成图像保存 RNG 状态；重复相同命令会跳过它们并恢复随机数流。中断中的那张图从头重跑，避免把分段训练时间误当完整时间。
- 训练计时只含完整训练循环及每 10 步的进度更新、必要 GPU 完成等待；编译预热使用丢弃模型并恢复 RNG，初始化/目标上传、最终参数导出、评估、读写盘均在区间外。
- 前向先做一次质量评估，再对完整 `model()` 渲染 100 次取平均，包含每次投影、分桶/排序、光栅、等待和 CPU 图像回读/布局转换，不复用预处理，不计磁盘操作。CUDA 原版输出留在 GPU，且上游计时未显式 synchronize；本脚本保留同步完成与 CPU 回读，因此不把异步提交或仅 GPU 栅格当作论文 FPS。
- 每组既报告自身渲染器的 PSNR/MS-SSIM，也统一用 precise 渲染最终 FP32 权重，报告 `reference_psnr/reference_ms_ssim`。跨模式质量比较使用后者。

结果默认在 `runs/kodak-paper-table3/`。各模式保存逐图权重、重建 PNG、`metrics.json`、`summary.json/summary.csv`；三组完成后根目录生成 `comparison.json/comparison.csv`，列出精确参考画质差异、训练加速比与 FPS 比。全集 FPS 按上游取逐图 FPS 的算术平均，同时另列平均延迟的倒数。配置、输入文件和代码指纹不同会拒绝混用旧输出目录。只有 24 张全部完成且设置匹配时，才生成论文表 3 的比较项；M4 与 V100 的硬件差异仍需保留。

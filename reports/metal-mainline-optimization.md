# GaussianImage 主线模型的 Metal 优化

2026-11-22。优先 Cholesky，同时覆盖 Scale-Rotation、量化训练和解码。Apple M4、10 核 GPU、16 GiB。Kodak 为 768×512，DIV2K 为 1020×678，每场景 30,000 个 Gaussian，默认 FP32、precise 数学和 stable ID 顺序。

## 完整前向和训练

最终代码四轮交替测试，每轮每版本每场景计时 60 次，下表为 240 次的中位数，单位 ms。完整前向调用 no_grad 下的 model()，包含 CPU 参数激活、投影、分桶排序、光栅、提交等待和 CPU 图像回读，返回 clamp 后的连续 NCHW 图像。训练调用默认 MetalTrainer.step()，包含一次提交和完成等待。

| 场景 | 前向原版 | 前向优化 | 加速 | 训练原版 | 训练优化 | 加速 |
|---|---:|---:|---:|---:|---:|---:|
| Kodak Cholesky 1000步 | 2.791 | 1.701 | 1.64× | 3.965 | 2.230 | 1.78× |
| Kodak Cholesky 初始 | 2.615 | 1.578 | 1.66× | 3.421 | 1.828 | 1.87× |
| Kodak RS 初始 | 2.207 | 1.717 | 1.29× | 2.956 | 1.962 | 1.51× |
| DIV2K Cholesky 1000步 | 3.727 | 1.889 | 1.97× | 4.613 | 2.629 | 1.75× |
| DIV2K Cholesky 初始 | 3.183 | 1.918 | 1.66× | 3.592 | 2.190 | 1.64× |
| DIV2K RS 初始 | 3.428 | 1.971 | 1.74× | 3.271 | 2.360 | 1.39× |

最终窗口有明显桌面 GPU 争用。此前较低争用窗口的 Cholesky 完整前向中位数为 Kodak 1.268→0.772 ms（初始）、1.340→0.853 ms（已训练），DIV2K 1.681→0.957 ms（初始）、1.704→0.947 ms（已训练）。之后补上了大半径反向裁剪的 tile 边界保护，最终复测使用保护后的代码。两窗口的逐轮统计、p95 和全部样本均已保留。

## 光栅前向

复用投影与排序，每提交绘制 16 帧，按 GPU 起止时间计算平均单帧耗时。优化后的 MetalRenderer 直接输出 clamped NCHW。下表共 240 个批次/场景/版本。

| 场景 | 原版 GPU ms/帧 | 优化 GPU ms/帧 | 加速 |
|---|---:|---:|---:|
| Kodak Cholesky 1000步 | 0.520 | 0.224 | 2.32× |
| Kodak Cholesky 初始 | 0.473 | 0.187 | 2.53× |
| Kodak RS 初始 | 0.405 | 0.177 | 2.29× |
| DIV2K Cholesky 1000步 | 0.605 | 0.282 | 2.15× |
| DIV2K Cholesky 初始 | 0.471 | 0.250 | 1.88× |
| DIV2K RS 初始 | 0.428 | 0.234 | 1.83× |

每个 16×16 tile 由 64 个线程处理，每线程四个像素改为相邻 2×2。每批 64 个 Gaussian，两个 SIMD group 分别生成 16 行和 16 列的覆盖位图。线程合并四个像素的行列掩码后，按最低有效位顺序遍历候选 Gaussian，减少无贡献区域的 sigma、exp 和分支指令。像素按原 Gaussian 顺序执行 FP32 累加。

更紧的覆盖界来自 conic 椭圆在两条坐标轴上的投影，并保留余量。仅在正定、条件数和数值范围满足保护条件时启用，其余使用已有保守界。框内继续执行原 sigma、exp 和 alpha 判断。反向复用覆盖界，同时保持 lane 归属和有效像素的累加顺序，大半径回归检查原投影 tile 边界。

普通前向、量化前向、无熵解码和熵解码统一经过 image_output=True。推理时 GPU 直接 clamp 并写连续 NCHW，需要 autograd 时使用可微的 PyTorch clamp/布局转换。MetalRenderer 初始化省去首次图像与几何的无用 CPU 回读。

## 训练、调度和内存

训练光栅核直接从像素累加器计算 clamp/MSE 图像梯度，并写出每个 SIMD group 的 loss 部分和，省去原 RGB 图像的写回及下一阶段重读。默认训练移除了独立 MSE-gradient dispatch。raster-fast 模式使用独立 precise loss 算子。

MSE 最终归约改成 256 线程、SIMD 局部求和和一次 threadgroup 同步。scan blocks 使用两层 SIMD 前缀和，threadgroup barrier 从 17 次降到 2 次。以下为独立 counters 诊断的 pass 中位数，单位 µs。

| 场景 | 原 MSE 最终归约 | 优化 | 原直接反向 | 优化 |
|---|---:|---:|---:|---:|
| Kodak Cholesky 1000步 | 134.1 | 8.5 | 912.1 | 641.5 |
| Kodak Cholesky 初始 | 136.4 | 10.1 | 614.6 | 563.6 |
| Kodak RS 初始 | 128.5 | 9.4 | 499.4 | 580.3 |
| DIV2K Cholesky 1000步 | 233.3 | 11.3 | 937.6 | 1070.4 |
| DIV2K Cholesky 初始 | 230.9 | 13.1 | 741.2 | 662.0 |
| DIV2K RS 初始 | 236.1 | 16.4 | 618.1 | 601.9 |

counters 模式会改变 encoder 边界，算子时间也会受争用影响。端到端时间使用普通模式单独测量，各阶段中位数采用各自的采样口径。

FP32 直接反向省去 FinalT/FinalIdx 的生产分配与写入，BF16 所需索引继续输出，geometry() 在 FP32 下按需重建索引。常规 2D 分桶省去原始键和 ID 缓冲区，密集回退在已完成的共享几何上按原顺序生成排序输入。投影和投影反向显式覆盖被裁剪 Gaussian 的输出，因此每步只需清空 tile counts。

默认训练由 18 个 dispatch/17 个 barrier 降为 16/15。每步一次 command buffer、一次 CPU 完成等待、0 B 输入复制、52 B 状态/损失回读，预热后新增分配为零。

| 模型/分辨率 | 原 Metal 资源 MiB | 优化 MiB | 减少 |
|---|---:|---:|---:|
| Kodak Cholesky 1000步 | 25.17 | 20.79 | 4.38 MiB |
| Kodak RS 初始 | 24.94 | 20.57 | 4.38 MiB |
| DIV2K Cholesky 1000步 | 34.31 | 27.66 | 6.65 MiB |
| DIV2K RS 初始 | 34.08 | 27.43 | 6.65 MiB |

资源取训练预热后、诊断重建之前。Kodak/DIV2K 每步 GPU fill 覆盖 8/12 KiB（含页对齐空间），原 Kodak Cholesky 为 2.09 MiB。

## 精度和压缩链路

最终代码通过 24 项 Metal/CPU 回归，覆盖密集回退、容量重试、奇数尺寸、空图像、clamp、不同 opacity、FP32/BF16、数学选项、恢复训练和大半径 tile 边界。纯 CPU 运行通过 6 项，其余 18 项按设备条件跳过。

六组真实图像/权重与旧版快照逐项对照。前向图像、投影、排序 ID/bins、图像梯度、局部梯度、最终参数梯度、Adan 状态和单步更新全部逐位一致。标量 loss 使用新的归约树，最大绝对差 2.6823e-7，验收容限 5e-7。

Kodak/DIV2K × Cholesky/RS 各从 seed=1 训练 1,000 步，四组最终权重和重建张量的 SHA-256 均与旧版相同。此结论对应已测场景与步数。

四组量化对照固定同一份量化器初始状态，检查前向、全部参数梯度、5 步训练后的参数/量化器状态、量化推理和无熵解码，全部逐位一致。Cholesky 额外完成熵编解码图像的逐位验收。

| 量化场景 | 原完整无熵解码 ms | 优化 ms | 加速 |
|---|---:|---:|---:|
| kodak-cholesky | 3.081 | 1.636 | 1.88× |
| kodak-rs | 2.711 | 1.820 | 1.49× |
| div2k-cholesky | 3.365 | 2.265 | 1.49× |
| div2k-rs | 3.426 | 2.285 | 1.50× |

解码包括码本查表、参数恢复和完整渲染。此表每版本预热 8 次、计时 40 次，只有一轮顺序对照，仍受桌面争用影响。

## 补充路径与剩余瓶颈

已完成的 3DGS 补充优化包括按像素可见性判断等深排序回退、SIMD tile 前缀和、减少排序/球谐输出搬运，以及将 SSIM 的同一组 PyTorch 运算移到 MPS。两轮初始图像逐位一致，参数梯度相对 L2 差异约 1.7e-6–6.6e-6，数据保存在 JSON 补充字段中。

主线目前仍有计数/scatter 的整数原子操作、参数打包、串行 block-offset 扫描、直接反向、Adan 和同步 CPU 张量接口带来的排队及唤醒。旧硬件 cache miss 与寄存器 spill 计数属于优化前实现，本轮收益按端到端和 GPU 时间戳评估，尚未重新采集 Xcode 硬件计数器。

## 数据和复跑

[全部样本和逐轮统计](metal-mainline-optimization.json) · [延迟汇总 CSV](metal-mainline-optimization.csv) · [优化前瓶颈报告](metal-deep-profile.md)

基线为本轮开始时的工作区快照，含上轮 profiling 改动，基于 HEAD 3e505e198eace0bd3fdaf800100c100d70685467。原始目录 runs/performance/hotspot-opt/ 中，baseline/ 保存源码，reference/ 保存六组张量。

原生源码 SHA-256，按文件名排序拼接内容

- baseline 829d5df1067c3f993368890afc44f75d64c159ca97eb1f16015c0724850b013b
- optimized f413aa9210dd21b71dcff3da7c66bd01e176184b8c8121c29fb37536f103ca53

```sh
GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/compare_hotspots.py --baseline runs/performance/hotspot-opt/baseline --output runs/performance/hotspot-opt/recheck
.venv/bin/python benchmarks/validate_raster_sort.py --reference runs/performance/hotspot-opt/reference --loss-atol 5e-7 --output runs/performance/hotspot-opt/numeric-recheck.json
.venv/bin/python benchmarks/validate_hotspot_codec.py --reference runs/performance/hotspot-opt/codec-reference --output runs/performance/hotspot-opt/codec-recheck.json
```

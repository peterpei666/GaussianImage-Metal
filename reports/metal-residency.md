# Metal 中间数据驻留优化

测试设备为 Apple M4、16 GiB 统一内存。本轮以前一轮提交 7912ec3 为基线，重点优化 Cholesky 与 Scale-Rotation 两种 2D 模型。采用同一输入与初始权重，PyTorch 2 线程、5 次预热，完整矩阵每场景测 20 次。3DGS 继续使用上一轮的 Metal 路径，列入矩阵作为对照。

## 数据流

- 常规 2D 前向在一个 command buffer 中完成投影、GPU 交点前缀和、交点生成、分桶、排序和光栅化。GPU 通过 indirect dispatch 使用交点数量，主机在前向结束时才读取状态。
- 反向在一个 command buffer 中完成像素梯度局部归约、按 Gaussian 合并及投影反向。投影、排序及光栅器状态由自动求导计算图持有，跨前后向保留在 Metal 缓冲区中。
- 中间缓冲区的清零使用 GPU blit。常规输入、最终图像、公开的 xys/radii 属性和最终参数梯度仍通过 CPU 张量接口交换，PyTorch 损失与优化器继续在 CPU 上执行。
- 每个计算图独立拥有缓冲区，支持多个前向并存和 retain_graph 重复反向。每个线程最多缓存一份已释放状态，每份缓存限 64 MiB。输入及公开投影输出通过 PyTorch 版本计数检查原地修改。
- 交点容量不足时，读取所需容量并重试。密集 tile 仍通过原排序保留首批 256 个交点的选择，这条回退路径增加一次排序结果上传和一次同步。

## 交错复测

为观察不同时段的波动，从 7912ec3 导出独立源码，与当前代码交错测两轮，第二轮交换先后顺序。每轮每版本取 30 次普通计时，下表为合计 60 个样本的中位数。

| 数据 | 模式 | 上一轮 ms | 驻留路径 ms | 加速 |
|---|---|---|---|---|
| kodak | train | 8.026 | 6.315 | 1.27× |
| kodak | render | 2.459 | 1.594 | 1.54× |
| div2k | train | 10.957 | 8.949 | 1.22× |
| div2k | render | 3.244 | 2.108 | 1.54× |

## 复制、同步和内存

复制量来自 native memcpy 计数，包含最终图像、最终梯度和公开属性。RSS 是普通计时与分段计时期间每 2 ms 采样的进程峰值，包含 Python、PyTorch、测试快照与缓存。Metal 资源为 currentAllocatedSize 的观测峰值，两项在统一内存上有重叠。

| 数据 | 模式 | 复制 MiB/次 | 同步/次 | RSS MiB | Metal 资源 MiB |
|---|---|---|---|---|---|
| kodak | train | 30.81 → 11.40 | 5 → 2 | 364.7 → 358.0 | 20.62 → 36.64 |
| kodak | render | 15.85 → 5.87 | 3 → 1 | 339.7 → 324.2 | 11.61 → 12.86 |
| div2k | train | 43.85 → 18.23 | 5 → 2 | 400.1 → 392.7 | 30.31 → 48.80 |
| div2k | render | 22.01 → 9.29 | 3 → 1 | 351.0 → 341.2 | 17.50 → 18.59 |

驻留使图状态的 Metal 资源峰值增加。CPU 张量和往返复制减少后，采样 RSS 整体较低。

## 算子耗时

普通计时使用每个方向一次提交；GPU 分段诊断将各阶段拆成串行 command buffer 后统一等待，用于取得设备时间戳。诊断仍只有每个方向一次 CPU 等待，但提交数增加。因此分段时间与普通延迟分别阅读，前向投影和反向局部归约阶段包含相应的 GPU 清零。

| 数据 | 阶段 | GPU mean ms | GPU median ms |
|---|---|---|---|
| kodak | project | 0.063 | 0.027 |
| kodak | intersection_scan | 0.072 | 0.021 |
| kodak | bin_and_sort | 0.325 | 0.314 |
| kodak | raster_forward | 0.551 | 0.501 |
| kodak | raster_backward_partials | 0.965 | 0.743 |
| kodak | raster_backward_reduce | 0.041 | 0.037 |
| kodak | project_backward | 0.024 | 0.020 |
| div2k | project | 0.040 | 0.033 |
| div2k | intersection_scan | 0.035 | 0.035 |
| div2k | bin_and_sort | 0.792 | 0.860 |
| div2k | raster_forward | 1.110 | 1.117 |
| div2k | raster_backward_partials | 1.349 | 1.368 |
| div2k | raster_backward_reduce | 0.066 | 0.061 |
| div2k | project_backward | 0.046 | 0.030 |

下表按原算子边界合并本轮阶段；交点前缀和原先位于 CPU，本轮并入 GPU。分段提交和测量时段影响设备时间，部分 GPU 阶段计时更高，应结合普通端到端交错复测评估本轮减少复制和等待的收益。

| 数据 | 算子 | 上一轮 GPU mean ms | 本轮分段 GPU mean ms |
|---|---|---|---|
| kodak | 投影 | 0.043 | 0.063 |
| kodak | 交点与排序 | 0.343 | 0.397 |
| kodak | 光栅前向 | 0.557 | 0.551 |
| kodak | 光栅反向 | 0.852 | 1.006 |
| kodak | 投影反向 | 0.051 | 0.024 |
| div2k | 投影 | 0.043 | 0.040 |
| div2k | 交点与排序 | 0.454 | 0.827 |
| div2k | 光栅前向 | 0.602 | 1.110 |
| div2k | 光栅反向 | 1.121 | 1.415 |
| div2k | 投影反向 | 0.023 | 0.046 |

| 数据 | 原生边界 | 上一轮合计 ms | 驻留调用 ms |
|---|---|---|---|
| kodak | 前向 | 2.498 | 1.743 |
| kodak | 反向 | 2.172 | 1.893 |
| div2k | 前向 | 2.959 | 2.980 |
| div2k | 反向 | 2.589 | 2.315 |

CPU 范围自身耗时如下，已扣除被单独记录的子范围；backward.autograd 包含损失及参数变换反向。

| 数据 | CPU 范围 | 上一轮 self mean ms | 本轮 self mean ms |
|---|---|---|---|
| kodak | forward.model | 0.533 | 0.455 |
| kodak | backward.autograd | 1.511 | 1.438 |
| kodak | loss.total | 0.326 | 0.299 |
| kodak | optimizer.step | 0.796 | 0.733 |
| div2k | forward.model | 0.725 | 0.735 |
| div2k | backward.autograd | 2.473 | 2.489 |
| div2k | loss.total | 0.567 | 0.600 |
| div2k | optimizer.step | 0.719 | 0.709 |

剩余 GPU 时间主要集中在光栅反向局部归约、光栅前向和分桶排序；CPU 反向、优化器与图像布局转换仍占据明显时间。下一步可将损失及参数更新迁到 GPU，进一步缩小前后向之间的 CPU 边界。

## 短期画质验证

相同随机种子、30,000 个 Cholesky Gaussian，分别独立训练 1,000 步。

| 数据 | 上一轮 PSNR | 本轮 PSNR | 差值 dB | 上一轮 MS-SSIM | 本轮 MS-SSIM |
|---|---|---|---|---|---|
| kodak | 28.749416 | 28.747503 | -0.001913 | 0.977826 | 0.977808 |
| div2k | 23.508113 | 23.498534 | -0.009579 | 0.909846 | 0.909515 |

8 组真实图像和权重均通过与 C++ 参考实现的渲染及梯度对照。13 项回归测试通过，覆盖图生命周期、多图并存、重复反向、公开输出单独求导、容量重试、密集排序前后向、量化训练与解码、设备能力回退、奇数图像尺寸、空交点和原地修改检查。完整数值误差见 metal-residency.json。

## 完整 16 场景矩阵

以下保留单次矩阵原始结果，其中部分训练场景存在时段波动。上述交错复测提供代表场景的再次比较。

| 场景 | 上一轮 median ms | 本轮 median ms | 本轮 p95 ms |
|---|---|---|---|
| kodak-cholesky-initial-train-metal | 8.592 | 7.988 | 8.532 |
| kodak-cholesky-initial-render-metal | 3.477 | 2.024 | 3.305 |
| kodak-cholesky-trained1000-train-metal | 8.528 | 6.270 | 6.490 |
| kodak-cholesky-trained1000-render-metal | 2.949 | 1.619 | 4.033 |
| kodak-rs-initial-train-metal | 7.867 | 7.210 | 8.151 |
| kodak-rs-initial-render-metal | 2.962 | 2.067 | 2.447 |
| kodak-3dgs-initial-train-metal | 102.118 | 101.209 | 110.986 |
| kodak-3dgs-initial-render-metal | 8.391 | 8.965 | 10.611 |
| div2k-cholesky-initial-train-metal | 10.183 | 11.000 | 18.395 |
| div2k-cholesky-initial-render-metal | 4.253 | 2.326 | 2.735 |
| div2k-cholesky-trained1000-train-metal | 10.859 | 11.778 | 13.335 |
| div2k-cholesky-trained1000-render-metal | 4.862 | 2.519 | 2.585 |
| div2k-rs-initial-train-metal | 10.280 | 8.455 | 10.612 |
| div2k-rs-initial-render-metal | 3.036 | 2.234 | 2.436 |
| div2k-3dgs-initial-train-metal | 194.985 | 183.525 | 198.262 |
| div2k-3dgs-initial-render-metal | 11.084 | 10.548 | 13.711 |

## 复跑与文件

```sh
.venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/resident
.venv/bin/python benchmarks/validate_metal.py --output runs/performance/resident-validation.json
.venv/bin/python benchmarks/compare_resident.py
```

原始算子事件与 Chrome trace 位于 runs/performance/resident/，交错复测位于 runs/performance/resident-paired/，短期训练权重位于 runs/performance/resident-quality/。参数的 CPU 激活函数、图像布局转换、损失函数和优化器，以及 3DGS 路径的数据往返，仍是后续可优化的边界。

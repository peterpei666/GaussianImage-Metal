# GaussianImage 算子级性能与内存报告

## 测量设置

- macOS 26.5.2，PyTorch 2.15.0，float32。设备、GPU 核数、物理内存及编译器信息见 performance-environment.json。
- 输入为 Kodak kodim01（768×512）与官方 DIV2K bicubic ×2 的 0801x2（1020×678）。每个模型使用 30,000 个高斯，随机种子为 1。
- 测试 Cholesky、Scale-Rotation、3DGS 的初始化分布，并加入已有 1,000 步 Cholesky 权重。3DGS 使用 3 阶球谐及上游的 L1+SSIM 损失，两种 2D 模型使用 L2 损失。
- 32 个场景顺序运行，每个场景使用独立 Python 进程。PyTorch intra-op 为 2 线程，interop 为 1 线程，C++ 自定义内核采用现有串行实现。CPU 与 Metal 的每对场景验证了相同的初始权重 SHA-256。
- 每个场景先执行首次调用，再恢复初始参数并预热 5 次，随后分别运行 20 次普通计时和 20 次分段计时。训练计时包含正常参数更新，各计时轮次从同一预热后状态开始，轮内连续执行 20 个训练步骤。渲染使用 eval 与 no_grad。
- 整体延迟取普通计时的 median / p95。细分耗时取分段计时的每步均值，嵌套作用域用 self 耗时避免重复归因。另开 3 步 torch.profiler 采集 ATen 算子和内存事件，结果在独立 CSV 与 trace 中。

普通计时和分段计时分别执行，二者的均值比在本次矩阵中为 0.933–1.051。该比例包含测量工具开销、运行波动及连续训练步骤的差异。主延迟表使用普通计时，细分表使用分段计时。

## 端到端延迟

| 场景 | median ms | p95 ms | 步/秒或 FPS | 采样峰值 RSS MiB |
|---|---|---|---|---|
| kodak-cholesky-initial-train-cpu | 227.042 | 232.566 | 4.40 | 339.1 |
| kodak-cholesky-initial-train-metal | 16.653 | 17.838 | 60.05 | 368.6 |
| kodak-cholesky-initial-render-cpu | 125.220 | 126.238 | 7.99 | 310.4 |
| kodak-cholesky-initial-render-metal | 5.883 | 6.458 | 169.98 | 332.1 |
| kodak-cholesky-trained1000-train-cpu | 259.048 | 264.423 | 3.86 | 341.9 |
| kodak-cholesky-trained1000-train-metal | 23.523 | 25.481 | 42.51 | 390.2 |
| kodak-cholesky-trained1000-render-cpu | 131.751 | 132.854 | 7.59 | 312.0 |
| kodak-cholesky-trained1000-render-metal | 7.936 | 8.540 | 126.01 | 334.9 |
| kodak-rs-initial-train-cpu | 203.470 | 205.063 | 4.91 | 339.4 |
| kodak-rs-initial-train-metal | 16.891 | 17.834 | 59.20 | 369.0 |
| kodak-rs-initial-render-cpu | 111.145 | 112.359 | 9.00 | 308.7 |
| kodak-rs-initial-render-metal | 5.977 | 6.559 | 167.31 | 331.5 |
| kodak-3dgs-initial-train-cpu | 430.834 | 440.531 | 2.32 | 608.2 |
| kodak-3dgs-initial-train-metal | 117.862 | 131.238 | 8.48 | 639.1 |
| kodak-3dgs-initial-render-cpu | 169.761 | 170.989 | 5.89 | 413.1 |
| kodak-3dgs-initial-render-metal | 11.683 | 13.084 | 85.59 | 437.4 |
| div2k-cholesky-initial-train-cpu | 212.389 | 218.999 | 4.71 | 370.9 |
| div2k-cholesky-initial-train-metal | 19.494 | 22.461 | 51.30 | 407.9 |
| div2k-cholesky-initial-render-cpu | 125.517 | 129.493 | 7.97 | 321.8 |
| div2k-cholesky-initial-render-metal | 9.030 | 9.977 | 110.74 | 349.3 |
| div2k-cholesky-trained1000-train-cpu | 289.712 | 296.153 | 3.45 | 368.6 |
| div2k-cholesky-trained1000-train-metal | 29.318 | 29.878 | 34.11 | 410.1 |
| div2k-cholesky-trained1000-render-cpu | 149.994 | 154.667 | 6.67 | 323.1 |
| div2k-cholesky-trained1000-render-metal | 8.481 | 9.038 | 117.91 | 352.4 |
| div2k-rs-initial-train-cpu | 189.408 | 193.986 | 5.28 | 365.0 |
| div2k-rs-initial-train-metal | 19.436 | 19.965 | 51.45 | 408.5 |
| div2k-rs-initial-render-cpu | 112.482 | 113.394 | 8.89 | 321.6 |
| div2k-rs-initial-render-metal | 7.455 | 9.568 | 134.14 | 349.7 |
| div2k-3dgs-initial-train-cpu | 657.800 | 676.938 | 1.52 | 729.8 |
| div2k-3dgs-initial-train-metal | 228.960 | 257.395 | 4.37 | 779.6 |
| div2k-3dgs-initial-render-cpu | 273.266 | 279.512 | 3.66 | 436.0 |
| div2k-3dgs-initial-render-metal | 13.739 | 15.249 | 72.78 | 460.2 |

## 已训练 Cholesky 的训练分段

| 数据 | 后端 | 前向总计 ms | 损失函数 ms | 反向总计 ms | Adan 更新 ms | 梯度清零 ms | 学习率调度 ms | 分段/普通均值 |
|---|---|---|---|---|---|---|---|---|
| kodak | cpu | 133.312 | 0.396 | 126.470 | 0.846 | 0.023 | 0.008 | 1.004× |
| kodak | metal | 7.085 | 0.359 | 14.867 | 0.805 | 0.021 | 0.007 | 0.998× |
| div2k | cpu | 152.596 | 0.630 | 138.831 | 0.813 | 0.022 | 0.008 | 1.010× |
| div2k | metal | 8.566 | 0.564 | 18.636 | 0.730 | 0.017 | 0.006 | 0.990× |

## 已训练 Cholesky 的原生算子

API 总耗时包含 Python 参数处理、输出张量分配和原生调用。native 是 ctypes 调用区间，C++ 内核在这个区间内执行。GPU 是每个 Metal command buffer 的设备时间戳区间。

### kodak

| 算子 | C++ API ms | C++ native ms | Metal API ms | Metal native ms | GPU ms | 调用网格大小 |
|---|---|---|---|---|---|---|
| get_tile_bin_edges | 0.100 | 0.059 | 0.703 | 0.662 | 0.043 | 87022 |
| map_gaussian_to_intersects | 0.318 | 0.270 | 0.431 | 0.387 | 0.009 | 30000 |
| project_gaussians_2d_backward | 0.221 | 0.113 | 0.778 | 0.716 | 0.101 | 30000 |
| project_gaussians_2d_forward | 0.169 | 0.116 | 0.695 | 0.645 | 0.023 | 30000 |
| raster_backward | 124.590 | 124.464 | 12.543 | 12.446 | 10.897 | 393216 |
| raster_forward | 129.971 | 129.796 | 2.668 | 2.498 | 1.088 | 393216 |

### div2k

| 算子 | C++ API ms | C++ native ms | Metal API ms | Metal native ms | GPU ms | 调用网格大小 |
|---|---|---|---|---|---|---|
| get_tile_bin_edges | 0.121 | 0.074 | 0.740 | 0.699 | 0.016 | 96158 |
| map_gaussian_to_intersects | 0.276 | 0.225 | 0.441 | 0.395 | 0.009 | 30000 |
| project_gaussians_2d_backward | 0.207 | 0.114 | 0.651 | 0.593 | 0.014 | 30000 |
| project_gaussians_2d_forward | 0.172 | 0.117 | 0.851 | 0.798 | 0.015 | 30000 |
| raster_backward | 136.014 | 135.894 | 15.502 | 15.408 | 13.374 | 691560 |
| raster_forward | 148.641 | 148.382 | 3.299 | 3.034 | 1.208 | 691560 |

## 已训练 Cholesky 的渲染分段

| 数据 | 后端 | 互斥归因 | self ms | 占分段总耗时 |
|---|---|---|---|---|
| kodak | cpu | dispatch.raster_forward | 128.262 | 97.4% |
| kodak | cpu | torch.sort | 2.041 | 1.6% |
| kodak | cpu | forward.model | 0.533 | 0.4% |
| kodak | cpu | dispatch.map_gaussian_to_intersects | 0.284 | 0.2% |
| kodak | cpu | dispatch.project_gaussians_2d_forward | 0.135 | 0.1% |
| kodak | cpu | native_api._raster_forward | 0.111 | 0.1% |
| kodak | metal | dispatch.raster_forward | 2.915 | 39.6% |
| kodak | metal | torch.sort | 1.952 | 26.5% |
| kodak | metal | dispatch.get_tile_bin_edges | 0.613 | 8.3% |
| kodak | metal | dispatch.project_gaussians_2d_forward | 0.598 | 8.1% |
| kodak | metal | forward.model | 0.483 | 6.6% |
| kodak | metal | dispatch.map_gaussian_to_intersects | 0.458 | 6.2% |
| div2k | cpu | dispatch.raster_forward | 144.941 | 97.3% |
| div2k | cpu | torch.sort | 2.404 | 1.6% |
| div2k | cpu | forward.model | 0.711 | 0.5% |
| div2k | cpu | dispatch.map_gaussian_to_intersects | 0.233 | 0.2% |
| div2k | cpu | native_api._raster_forward | 0.177 | 0.1% |
| div2k | cpu | dispatch.project_gaussians_2d_forward | 0.132 | 0.1% |
| div2k | metal | dispatch.raster_forward | 3.518 | 40.6% |
| div2k | metal | torch.sort | 2.251 | 26.0% |
| div2k | metal | dispatch.project_gaussians_2d_forward | 0.727 | 8.4% |
| div2k | metal | dispatch.get_tile_bin_edges | 0.701 | 8.1% |
| div2k | metal | forward.model | 0.609 | 7.0% |
| div2k | metal | dispatch.map_gaussian_to_intersects | 0.451 | 5.2% |

## Metal 主机端细分

下表将已训练 Cholesky 每训练步内的原生调用相加。GPU 区间位于提交和同步等待区间内，两列存在包含关系。统一内存上的两个复制阶段执行的是 memcpy。

| 数据 | pipeline 查找 ms | 分配缓冲区 ms | CPU → shared buffer 复制 ms | 创建及编码命令 ms | 提交和同步等待（含 GPU 执行） ms | shared buffer → CPU 复制 ms | GPU 时间戳执行区间 ms |
|---|---|---|---|---|---|---|---|
| kodak | 0.010 | 0.318 | 1.928 | 0.053 | 14.454 | 0.428 | 12.161 |
| div2k | 0.011 | 0.335 | 2.651 | 0.052 | 17.246 | 0.463 | 14.636 |

## 内存占用

RSS 通过 macOS proc_pidinfo 的 resident_size 每 2 ms 采样，采样峰值覆盖普通计时和分段计时。OS 高水位 ru_maxrss 覆盖该进程启动至分段计时结束，可能包含编译及预热。torch.profiler 在内存测量结束后运行，它自身引入的内存另记于 JSON。

Metal currentAllocatedSize 为各次命令编码完成前采集的设备资源占用，表中取最大值。单调用 buffer_bytes 是该次调用分配的共享缓冲区逻辑长度总和。Apple Silicon 使用统一内存，RSS 与 Metal 资源占用应分别阅读。进程 RSS 还包括 Python、PyTorch、动态库、缓存及基准保存的状态快照。

| 数据 | 模式 | 后端 | 计时前 RSS | 采样峰值 RSS | OS 峰值 RSS | Metal 资源峰值 | 单次缓冲区峰值 | 参数 | 优化器状态 | 基准快照 |
|---|---|---|---|---|---|---|---|---|---|---|
| kodak | train | cpu | 334.9 | 341.9 | 341.9 | 0.00 | 0.00 | 0.92 | 3.66 | 4.69 |
| kodak | train | metal | 344.0 | 390.2 | 390.2 | 12.56 | 12.06 | 0.92 | 3.66 | 4.69 |
| kodak | render | cpu | 310.1 | 312.0 | 312.0 | 0.00 | 0.00 | 0.92 | 0.00 | 1.03 |
| kodak | render | metal | 333.1 | 334.9 | 335.0 | 10.02 | 9.53 | 0.92 | 0.00 | 1.03 |
| div2k | train | cpu | 364.2 | 368.6 | 368.6 | 0.00 | 0.00 | 0.92 | 3.66 | 4.69 |
| div2k | train | metal | 372.0 | 410.1 | 410.3 | 19.52 | 18.99 | 0.92 | 3.66 | 4.69 |
| div2k | render | cpu | 322.4 | 323.1 | 323.1 | 0.00 | 0.00 | 0.92 | 0.00 | 1.03 |
| div2k | render | metal | 349.6 | 352.4 | 352.6 | 15.81 | 15.32 | 0.92 | 0.00 | 1.03 |

以上内存单位均为 MiB。copy_in_bytes 包括每次调用对零初始化输出缓冲区的复制。

## ATen 与其他 PyTorch 算子

以下取已训练 Cholesky 每个场景中 self CPU 耗时最高的 8 个 ATen 算子。原生自定义函数还会显示在 autograd Function 的 self CPU 区间，完整记录在 CSV。内存列是 3 次采集的净分配变化，负数表示释放。预热阶段已分配的张量，其释放事件可能缺少分配大小。此列应结合 RSS 和 trace 阅读。

### kodak / cpu

| 算子 | self CPU ms/步 | 3 步调用数 | 净分配 MiB |
|---|---|---|---|
| aten::sort | 2.020 | 3 | 1.992 |
| aten::where | 0.560 | 3 | 13.500 |
| aten::mse_loss | 0.465 | 6 | 0.000 |
| aten::fill_ | 0.336 | 78 | 0.000 |
| aten::mse_loss_backward | 0.245 | 6 | 0.000 |
| aten::add_ | 0.233 | 54 | -0.000 |
| aten::copy_ | 0.231 | 105 | 0.000 |
| aten::logical_and | 0.184 | 3 | 0.000 |

### kodak / metal

| 算子 | self CPU ms/步 | 3 步调用数 | 净分配 MiB |
|---|---|---|---|
| aten::sort | 1.874 | 3 | 1.992 |
| aten::where | 0.533 | 3 | 13.500 |
| aten::mse_loss | 0.421 | 6 | 0.000 |
| aten::fill_ | 0.333 | 78 | 0.000 |
| aten::mse_loss_backward | 0.231 | 6 | 0.000 |
| aten::copy_ | 0.197 | 105 | 0.000 |
| aten::add_ | 0.196 | 54 | -0.000 |
| aten::logical_and | 0.173 | 3 | 0.000 |

### div2k / cpu

| 算子 | self CPU ms/步 | 3 步调用数 | 净分配 MiB |
|---|---|---|---|
| aten::sort | 2.317 | 3 | 2.197 |
| aten::where | 1.059 | 3 | 23.743 |
| aten::mse_loss | 0.836 | 6 | 0.000 |
| aten::fill_ | 0.440 | 78 | 0.000 |
| aten::mse_loss_backward | 0.411 | 6 | 0.000 |
| aten::copy_ | 0.391 | 105 | 0.000 |
| aten::logical_and | 0.294 | 3 | 0.000 |
| aten::gt | 0.277 | 3 | 5.936 |

### div2k / metal

| 算子 | self CPU ms/步 | 3 步调用数 | 净分配 MiB |
|---|---|---|---|
| aten::sort | 2.298 | 3 | 2.197 |
| aten::where | 1.043 | 3 | 23.743 |
| aten::mse_loss | 0.798 | 6 | 0.000 |
| aten::fill_ | 0.481 | 78 | 0.000 |
| aten::mse_loss_backward | 0.405 | 6 | 0.000 |
| aten::copy_ | 0.382 | 105 | 0.000 |
| aten::logical_and | 0.307 | 3 | 0.000 |
| aten::gt | 0.278 | 3 | 5.936 |

## 瓶颈依据

- kodak / cpu 最大的互斥耗时项为 dispatch.raster_forward 129.82 ms（49.6%），dispatch.raster_backward 124.50 ms（47.6%），torch.sort 2.04 ms（0.8%）。
- kodak / metal 最大的互斥耗时项为 dispatch.raster_backward 12.48 ms（53.0%），dispatch.raster_forward 2.51 ms（10.7%），torch.sort 1.95 ms（8.3%）。
- div2k / cpu 最大的互斥耗时项为 dispatch.raster_forward 148.40 ms（50.5%），dispatch.raster_backward 135.93 ms（46.3%），backward.autograd 2.61 ms（0.9%）。
- div2k / metal 最大的互斥耗时项为 dispatch.raster_backward 15.44 ms（53.0%），dispatch.raster_forward 3.05 ms（10.5%），backward.autograd 2.48 ms（8.5%）。

## 3DGS 的损失与反向开销

| 数据 | 后端 | 损失函数 ms | 反向总计 ms | 反向中 PyTorch / autograd self ms | 光栅反向 native ms |
|---|---|---|---|---|---|
| kodak | cpu | 54.605 | 201.467 | 24.109 | 175.502 |
| kodak | metal | 56.177 | 50.535 | 24.639 | 22.864 |
| div2k | cpu | 110.884 | 322.621 | 51.296 | 269.365 |
| div2k | metal | 118.752 | 94.270 | 54.512 | 36.802 |

## 优化优先级

1. C++ 优先处理 raster_forward / raster_backward。两者当前按像素串行扫描 tile 中的高斯，内层重复计算 Gaussian 指数及梯度。可从像素并行和 tile 数据复用着手。
2. Metal 2D 训练优先处理 raster_backward。当前每个像素对每个有效高斯执行多次全局梯度累加，实现使用 atomic_uint 的 CAS 循环。按 SIMD / threadgroup 归约减少原子操作是可验证的优化方向。本次测量确定了内核耗时占比，原子冲突比例仍需 GPU 硬件计数器进一步确认。
3. Metal 渲染的 GPU 计算时间较短，缓冲区复制、同步与 CPU 排序已占据较大比例。持久化缓冲区、减少输出零缓冲区的主机复制、合并命令提交可以直接针对这些实测开销。
4. 3DGS 需关注 CPU 端的 SSIM 卷积及其反向传播。改善自定义 Metal 内核只能降低它所占的部分耗时。
5. get_tile_bin_edges 当前分配 max(交点数, tile 数)×2 的 int32 表，后续 raster 只按图像 tile ID 访问。交点数明显大于 tile 数时，缩减有效分配范围可减少常驻张量及每次上传的数据。

## 数据与复跑

- 全部场景、算子、CPU 内存事件分别保存在 performance-summary.json、performance-operators.csv、performance-metal.csv 和 performance-pytorch.csv。
- 每次原始计时、每步分段和 Chrome trace 位于 runs/performance/full/。trace 可在 Perfetto 中载入，名称为 *.trace.json。
- 本次使用训练 1,000 步后的两份现有权重做已训练场景。初始化状态的短测覆盖前 5 次预热后的连续 20 步。分布与图像内容会影响交点数量、排序及反向原子累加。
- first_use_seconds 包含首次 native/shader 使用的开销。动态库磁盘缓存由各进程共享，运行顺序会影响首次编译是否命中缓存，因此该值单独保存在 JSON。

```sh
.venv/bin/python benchmarks/suite.py
.venv/bin/python benchmarks/report.py
```

GPU 时间戳与资源计数的定义见 [Apple GPUStartTime](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) 和 [currentAllocatedSize](https://developer.apple.com/documentation/metal/mtldevice/currentallocatedsize)。

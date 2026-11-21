# Metal 优化对照

优化前代码和完整测速报告已保存于 Git 提交 59342d5，标签为 metal-performance-baseline。本轮使用相同的两张真实图、30,000 点、模型初始权重、2 个 PyTorch 线程、5 次预热和 20 次测量。16 个 Metal 场景逐个运行，每场景使用独立进程。基线来自已保存的完整测速矩阵。

## 实现

- 2D RGB 求和反向采用每个 SIMD group 处理一个 tile/Gaussian 对的方式，相邻 lane 读取连续像素梯度，SIMD 归约后写出一个局部结果。第二次 dispatch 按 Gaussian 合并各 tile 结果。浮点全局原子累加已消除，每个交点保留一次整型原子交换，用于登记局部结果的位置。
- RGB 前向将 tile 内高斯参数加载到 threadgroup 内存，像素颜色保存在寄存器中，最后统一写回。3DGS 反向同样复用 tile 数据，并在 SIMD group 内归约，把有贡献的像素组的全局原子写入最多减少 32 倍。
- 排序采用 GPU 直方图、前缀和、scatter 与 tile 内 bitonic sort，在同一 command buffer 中完成。tile bin 表按真实 tile 数分配。
- 共享缓冲区按调用线程复用，减少反复分配。前向完整覆盖的输出和求和反向完整写回的梯度，省去原有零初始化 CPU 输出缓冲区的上传。

## 端到端测速

| 场景 | 原 median ms | 优化 median ms | 加速 | 原 p95 ms | 优化 p95 ms |
|---|---|---|---|---|---|
| kodak-cholesky-initial-train-metal | 16.653 | 8.592 | 1.94× | 17.838 | 11.230 |
| kodak-cholesky-initial-render-metal | 5.883 | 3.477 | 1.69× | 6.458 | 5.226 |
| kodak-cholesky-trained1000-train-metal | 23.523 | 8.528 | 2.76× | 25.481 | 9.955 |
| kodak-cholesky-trained1000-render-metal | 7.936 | 2.949 | 2.69× | 8.540 | 4.715 |
| kodak-rs-initial-train-metal | 16.891 | 7.867 | 2.15× | 17.834 | 8.786 |
| kodak-rs-initial-render-metal | 5.977 | 2.962 | 2.02× | 6.559 | 4.275 |
| kodak-3dgs-initial-train-metal | 117.862 | 102.118 | 1.15× | 131.238 | 106.681 |
| kodak-3dgs-initial-render-metal | 11.683 | 8.391 | 1.39× | 13.084 | 10.417 |
| div2k-cholesky-initial-train-metal | 19.494 | 10.183 | 1.91× | 22.461 | 11.386 |
| div2k-cholesky-initial-render-metal | 9.030 | 4.253 | 2.12× | 9.977 | 6.249 |
| div2k-cholesky-trained1000-train-metal | 29.318 | 10.859 | 2.70× | 29.878 | 11.709 |
| div2k-cholesky-trained1000-render-metal | 8.481 | 4.862 | 1.74× | 9.038 | 6.335 |
| div2k-rs-initial-train-metal | 19.436 | 10.280 | 1.89× | 19.965 | 10.745 |
| div2k-rs-initial-render-metal | 7.455 | 3.036 | 2.46× | 9.568 | 3.769 |
| div2k-3dgs-initial-train-metal | 228.960 | 194.985 | 1.17× | 257.395 | 214.011 |
| div2k-3dgs-initial-render-metal | 13.739 | 11.084 | 1.24× | 15.249 | 12.921 |

## 已训练 Cholesky 的算子耗时

native 时间包含 CPU 侧缓冲区操作、提交、同步和 GPU 执行。GPU 时间为 command buffer 的设备时间戳区间。排序的新时间包含交点生成、分桶和 tile 内排序，旧时间包含交点生成、CPU sort/gather 与 tile 边界生成。

| 数据 | 算子 | 原 native ms | 优化 native ms | 原 GPU ms | 优化 GPU ms |
|---|---|---|---|---|---|
| kodak | 交点与排序 | 3.055 | 0.778 | — | 0.343 |
| kodak | raster_forward | 2.498 | 1.140 | 1.088 | 0.557 |
| kodak | raster_backward | 12.446 | 1.739 | 10.897 | 0.852 |
| div2k | 交点与排序 | 3.536 | 0.868 | — | 0.454 |
| div2k | raster_forward | 3.034 | 1.320 | 1.208 | 0.602 |
| div2k | raster_backward | 15.408 | 2.235 | 13.374 | 1.121 |

## 内存与复制

RSS 是 2 ms 间隔的进程采样峰值，包含 Python、PyTorch、模型和测试快照。Metal 资源为 currentAllocatedSize 的采样最大值，包含缓存的复用缓冲区。两项在统一内存架构上有重叠。复制量统计的是 memcpy 的逻辑字节数。

| 数据 | 模式 | 原 RSS MiB | 优化 RSS MiB | 原 Metal MiB | 优化 Metal MiB | 原复制 MiB/次 | 优化复制 MiB/次 |
|---|---|---|---|---|---|---|---|
| kodak | train | 390.2 | 364.7 | 12.56 | 20.62 | 40.62 | 30.81 |
| kodak | render | 334.9 | 339.7 | 10.02 | 11.61 | 23.98 | 15.85 |
| div2k | train | 410.1 | 400.1 | 19.52 | 30.31 | 59.45 | 43.85 |
| div2k | render | 352.4 | 351.0 | 15.81 | 17.50 | 35.87 | 22.01 |

## 正确性与兼容行为

- 六组模型初始化与两组已有训练权重，共八组真实图像验证，比较渲染、PSNR/MS-SSIM 和全部参数梯度。结果见 metal-optimization.json 的 validation。
- 覆盖 1 / 31 / 32 / 33 / 256 / 257 / 1024 / 1025 个交点、稀疏 tile、零深度、相同非零深度、多批次 alpha 合成、非 16 倍数图像及跨线程缓冲区使用。
- 保留上游 RGB 求和路径每个 tile 首批 256 个交点的行为。全零深度且单 tile 超过 256 个交点时，使用原有 torch.sort 选择。一般深度单 tile 超过 1024 个交点或出现相同深度时也回退到原排序，保留 alpha 混合顺序。
- 本次 3DGS 场景仍触发了兼容排序回退，CPU sort 约为 2.5–2.8 ms/步。本次两种 2D 模型的常规测试路径已消除 CPU sort。
- 常规全零深度排序按 Gaussian ID 打破平局，归约顺序也随并行实现变化，因此浮点结果使用误差容限验证。3DGS 初始化的尺度各向同性，旋转梯度接近零，相对误差应结合其约 1e-12 的绝对误差阅读。

从相同随机种子独立训练 1,000 步的画质对照如下。

| 数据 | 原 PSNR | 优化 PSNR | 差值 dB | 原 MS-SSIM | 优化 MS-SSIM |
|---|---|---|---|---|---|
| kodak | 28.747086 | 28.749416 | +0.002330 | 0.977804 | 0.977826 |
| div2k | 23.514065 | 23.508113 | -0.005952 | 0.909588 | 0.909846 |

## 归档基线复测

从基线标签导出独立源码，并在优化后重新执行同样的已训练 Cholesky 场景。用于观察不同时段的运行波动。

| 场景 | 原记录 median ms | 归档复测 median ms | 优化 median ms |
|---|---|---|---|
| div2k-cholesky-trained1000-render-metal | 8.481 | 8.534 | 4.862 |
| div2k-cholesky-trained1000-train-metal | 29.318 | 29.927 | 10.859 |
| kodak-cholesky-trained1000-render-metal | 7.936 | 11.639 | 2.949 |
| kodak-cholesky-trained1000-train-metal | 23.523 | 26.046 | 8.528 |

## 复跑

```sh
GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/validate_metal.py
.venv/bin/python benchmarks/suite.py --backends metal --output runs/performance/optimized
.venv/bin/python benchmarks/compare_metal.py
```

新的完整算子记录和 trace 位于 runs/performance/optimized/。基线原始数据位于 runs/performance/full/。主要剩余开销包括 CPU 上的 PyTorch 损失与自动求导、共享缓冲区复制和逐算子同步，3DGS 的 SSIM 卷积仍占较高比例。

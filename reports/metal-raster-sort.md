# Metal FP32 光栅反向与排序优化

基线为完整 GPU 训练提交 60bf689。本轮训练、测速和画质验证均使用 FP32，未改变公式、alpha 门槛、首批 256 交点规则和密集 tile 的兼容排序。测试设备 Apple M4、16 GiB 统一内存。

## 实现

1. 2D 投影深度恒为零，排序改为只处理 Gaussian ID。按 Gaussian 直接计数、SIMD 前缀和、直接 scatter，省去常规路径中 64 位深度键及未排序 ID 数组的写入/读取。密集 tile 才物化原始键与 ID，保留原 torch.sort 的输入顺序和首批交点选择。一般深度的 3DGS 排序路径未改动。
2. 每个 SIMD group 排一个 tile，按交点数选用每 lane 1/2/4/8 个 ID 寄存器。组内用 simd_shuffle_xor，跨寄存器交换在本线程完成。四个 tile 共用 128 线程的 threadgroup，没有 tile 排序的 threadgroup 暂存和逐级 threadgroup barrier。
3. GPU 将每个 Gaussian 的中心、conic、颜色及 opacity 打包到每个 48 字节、按 16 字节对齐的记录，由两次 float4 读取与一次 opacity 标量读取替代四条分散数组流，前向与反向共用。保留原 FP32 计算与累加顺序，不使用会重新结合运算的 dot 或 fast math。
   2D 求和前向专用为原有的最多 256 交点单批次，去掉未使用的 alpha 混合控制流及该单批次末尾的多余同步。
4. 反向保留 tile 级的图像梯度暂存及逐像素条件跳过，横坐标差和部分 conic 乘积提升到像素行循环外复用，固定八行循环展开。精确为零的 RGB 输入梯度折入 final-index 掩码，跳过后续无贡献算术。
5. 在原 alpha 规则下，0≤opacity≤1 且 sigma>6 时有 opacity·exp(-sigma)<1/255，可以在 exp 前严格判定该像素不贡献。6 是保守界限，原 exp/alpha 判断仍处理边界区间，没有用新半径或近似函数替换原来的支持范围。opacity>1 等情况走原判断，测试覆盖到 1000。

### Apple GPU 与统一内存的取舍

常规训练仍为一条 command buffer、一次 CPU 等待、52 字节状态/损失回读。参数打包是 GPU 内部的顺序读写；它增加一份小缓冲区，以减少两个光栅阶段对多条离散数据流的重复访问。没有加入 CPU 排序或每阶段 CPU 同步。

排序交点载荷的逻辑读写从约 68 字节/交点降到 12 字节/交点；该估算仅计键/ID 的生成、scatter 和排序读写，不含参数读取、原子计数和缓存行放大，不是物理 DRAM 带宽计数。

曾试验将每 lane 的八个像素常驻寄存器并做 float4 像素计算，分别用每 tile 一个和四个 SIMD group。本机初测反向约 0.77–0.79 ms，原路径约 0.65 ms，未采用。该写法跨 Gaussian 保留约 40 个像素数据标量，且宽向量会对原本可被 alpha 条件跳过的像素执行更多 Jacobian 算术。最终保留有收益的参数向量读取与条件计算。

[Apple 的 Metal 优化说明](https://developer.apple.com/videos/play/tech-talks/10580/)讨论了寄存器、threadgroup 内存与占用率之间的关系；[Apple MSL 规范](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)提供 SIMD shuffle 与前缀和语义。上述方案选择以本机实测为依据，没有把 CUDA 的暂存方式直接视为 Metal 的最优方案。

## 端到端训练

同一图像、模型权重与随机种子，每场景 30,000 点，PyTorch 2 线程，预热 5 次。两轮交换新旧版本先后顺序，每轮每版本测 30 次，表中为 60 个普通单 command buffer 样本的中位数。

| 场景 | 基线 ms/步 | 本轮 ms/步 | 加速 |
|---|---|---|---|
| kodak-cholesky-initial | 2.090 | 2.023 | 1.033× |
| kodak-cholesky-trained1000 | 2.246 | 1.949 | 1.153× |
| kodak-rs-initial | 1.991 | 1.654 | 1.204× |
| div2k-cholesky-initial | 2.352 | 1.938 | 1.213× |
| div2k-cholesky-trained1000 | 2.735 | 2.333 | 1.172× |
| div2k-rs-initial | 2.307 | 1.872 | 1.233× |

## GPU 算子耗时

下表是分段诊断的设备时间均值。普通路径整步一次提交；诊断按阶段拆分 command buffer 后统一等待，新排序还细分为四段。分段耗时用于定位，不能直接相加当作上表的普通训练延迟。

| 数据 | 阶段 | 基线 GPU ms | 本轮 GPU ms |
|---|---|---|---|
| kodak | parameter_transform | 0.0270 | 0.0272 |
| kodak | project | 0.0143 | 0.0140 |
| kodak | intersection_scan | 0.0164 | 0.0161 |
| kodak | parameter_pack | — | 0.0213 |
| kodak | bin_and_sort | 0.2970 | 0.0582 |
| kodak | raster_forward | 0.5081 | 0.4705 |
| kodak | mse_gradient | 0.1698 | 0.1695 |
| kodak | mse_reduce | 0.0990 | 0.0948 |
| kodak | raster_backward_partials | 0.6636 | 0.6081 |
| kodak | raster_backward_reduce | 0.0429 | 0.0441 |
| kodak | project_backward | 0.0210 | 0.0235 |
| kodak | parameter_backward | 0.0186 | 0.0185 |
| kodak | adan_update | 0.1088 | 0.0962 |
| div2k | parameter_transform | 0.0308 | 0.0317 |
| div2k | project | 0.0138 | 0.0130 |
| div2k | intersection_scan | 0.0163 | 0.0159 |
| div2k | parameter_pack | — | 0.0202 |
| div2k | bin_and_sort | 0.4564 | 0.0699 |
| div2k | raster_forward | 0.5796 | 0.5246 |
| div2k | mse_gradient | 0.2772 | 0.2845 |
| div2k | mse_reduce | 0.1622 | 0.1650 |
| div2k | raster_backward_partials | 0.7497 | 0.7189 |
| div2k | raster_backward_reduce | 0.0441 | 0.0443 |
| div2k | project_backward | 0.0193 | 0.0224 |
| div2k | parameter_backward | 0.0174 | 0.0178 |
| div2k | adan_update | 0.0891 | 0.0938 |

排序细分如下；bin_and_sort 是这四段的合计，统计时不重复求和。

| 数据 | 排序阶段 | GPU mean ms | GPU median ms |
|---|---|---|---|
| kodak | bin2d_count | 0.0149 | 0.0146 |
| kodak | bin2d_prefix | 0.0116 | 0.0112 |
| kodak | bin2d_scatter | 0.0200 | 0.0198 |
| kodak | bin2d_simd_sort | 0.0117 | 0.0114 |
| div2k | bin2d_count | 0.0159 | 0.0154 |
| div2k | bin2d_prefix | 0.0195 | 0.0190 |
| div2k | bin2d_scatter | 0.0223 | 0.0219 |
| div2k | bin2d_simd_sort | 0.0122 | 0.0118 |

## 内存与同步

取两轮进程峰值的较大者。RSS 每 2 ms 采样，包含 Python、PyTorch、CPU 镜像与测试快照，排除后续 torch.profiler。Metal 资源是 currentAllocatedSize 的观测峰值；统一内存上的两项重叠，不能相加。

| 数据 | 版本 | RSS MiB | Metal MiB | 复制/步 | 等待/步 |
|---|---|---|---|---|---|
| kodak | baseline | 333.34 | 29.95 | 52 B | 1 |
| kodak | optimized | 335.59 | 30.41 | 52 B | 1 |
| div2k | baseline | 352.44 | 39.11 | 52 B | 1 |
| div2k | optimized | 354.25 | 39.56 | 52 B | 1 |

删除 64 位 sorted-key 缓冲区，增加 48 字节/Gaussian 参数缓存，本次 30,000 点的 Metal 资源净增约 0.45 MiB。新缓存仅存放 FP32 原值，没有压缩或低精度量化。

## 1,000 步画质

每次从 seed=1 独立训练恰好 1,000 步；Cholesky 每版本三次，RS 每版本一次。最后统一用 FP32 渲染器计算指标。

| 数据/模型 | 次数 | 基线平均 PSNR | 本轮平均 PSNR | 差值 dB | 基线 MS-SSIM | 本轮 MS-SSIM |
|---|---|---|---|---|---|---|
| kodak-cholesky | 3 | 28.750288 | 28.750229 | -0.000060 | 0.977875 | 0.977881 |
| kodak-rs | 1 | 28.963220 | 28.964225 | +0.001005 | 0.979410 | 0.979409 |
| div2k-cholesky | 3 | 23.505608 | 23.511678 | +0.006071 | 0.909472 | 0.909606 |
| div2k-rs | 1 | 23.608471 | 23.607502 | -0.000970 | 0.911814 | 0.911773 |

完整重复运行范围及指标见 JSON。末级 Gaussian 梯度按原有原子链表顺序相加，调度变化仍会产生微小舍入差异，训练轨迹未要求逐位相同。

## 数值验证

18 项回归测试通过，包括 1/2/31/32/33/63/64/65/127/128/129/255/256/257 个交点，稀疏 tile、密集回退、容量重试、奇数尺寸、clamp、零梯度及不同 opacity 的前后向。另完成 12 组 C++/PyTorch 分层对照（含原有 BF16 兼容性回归，性能与短训全部 FP32）。

从 60bf689 直接捕获六组真实图像/权重的 GPU 状态，与本轮逐位比较。激活和投影、排序 ID/bins、前向像素、MSE 图像梯度、final index 以及每个 Gaussian/tile 的九个局部梯度均逐位相同。最终梯度的差异来自原末级归约的并行累加顺序，记录如下。

| 场景 | 前向/局部缓冲区逐位一致 | 最终梯度 max abs | 最终梯度相对 L2 |
|---|---|---|---|
| kodak-cholesky-initial | 是 | 1.16e-10 | 1.03e-08 |
| kodak-cholesky-trained1000 | 是 | 3.64e-12 | 1.29e-08 |
| kodak-rs-initial | 是 | 2.33e-10 | 1.11e-08 |
| div2k-cholesky-initial | 是 | 1.16e-10 | 1.2e-08 |
| div2k-cholesky-trained1000 | 是 | 1.89e-11 | 2.83e-08 |
| div2k-rs-initial | 是 | 1.16e-10 | 1.14e-08 |

## 复跑

```sh
GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/validate_training.py --output runs/performance/raster-sort-validation.json
.venv/bin/python benchmarks/validate_raster_sort.py --source-root /path/to/60bf689-source \
  --capture runs/performance/raster-sort-reference
.venv/bin/python benchmarks/validate_raster_sort.py --reference runs/performance/raster-sort-reference
.venv/bin/python benchmarks/raster_sort_suite.py --baseline-root /path/to/60bf689-source
.venv/bin/python benchmarks/compare_raster_sort.py
```

原始时间戳、JSON、Chrome trace、1,000 步权重与重建 PNG 位于 runs/performance/raster-sort/；直接逐位对照的基线张量位于 runs/performance/raster-sort-reference/。

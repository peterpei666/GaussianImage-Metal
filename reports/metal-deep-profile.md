# Metal 前向、反传与训练的深度测速

依据这些瓶颈完成的主线代码优化和前后对照见[主线优化报告](metal-mainline-optimization.md)。本报告保留优化前的测量记录。

2026-11-22，Apple M4（10 GPU 核、16 GiB），macOS 26.5.2，Xcode 26.6，PyTorch 2.15.0。源码基线 `3e505e198eace0bd3fdaf800100c100d70685467`，本次增加诊断代码；生产着色器的渲染、梯度与更新公式保持原样。

主要结论：**默认 2D GPU 训练的热点是光栅计算、单线程 MSE 最终归约，以及每步 CPU/GPU 完成依赖。缓存 miss 确实存在，但当前光栅器的指令与线程启动限制比缓存带宽限制明显。3DGS 的主要问题则是 CPU SSIM 卷积和旧路径的数据往返。** 系统争用会让整步延迟翻倍以上，必须与算子自身耗时分开。

## 测量范围和可信边界

- 默认 FP32、precise、stable、30,000 Gaussian，Cholesky/RS；Kodak `kodim01`（768×512）和 DIV2K `0801x2`（1020×678）。每张图测 Cholesky 初始、Cholesky 已训练 1,000 步、RS 初始，共六种状态。
- 每种状态测完整 native 前向、准备完成后的光栅前向、完整 GPU 训练。两个完整测量窗口合计 **36 个独立 worker、43,200 个计时样本**。另有代表场景复核、固定几何回放和 14 个补充路径 worker。
- 每个 worker 首次使用和编译另记；预热 200 次后重置模型、优化器及 scheduler，每个模式前再重置并预热 10 次。每模式三轮、每轮 100 次，轮换执行顺序。PyTorch 2 个计算线程、1 个 interop 线程。保留全部样本，没有剪掉慢样本。
- 每轮内各模式的训练轨迹从相同状态开始；100 次训练会更新权重，因此阶段分布包含这 100 步内的几何变化。固定几何 replay 另存。初始权重哈希、每轮中位数、条件 block-bootstrap 95% CI、p95/p99、热状态和资源表均保存在 JSON。
- 所有 GPU benchmark 作业串行。机器有正常桌面活动，**没有独占 GPU，也没有锁定生产模式的 GPU 频率**。两个窗口热状态均为 nominal、低电量模式关闭；这不能排除系统争用或正常 DVFS。第二窗口没有出现预期的安静条件，原始目录虽然叫 `clean`，报告按高争用窗口处理。

| 模式 | command buffer / 常规步 | compute encoder | 用途 |
|---|---:|---:|---|
| plain | 1 | 1 | 正式端到端延迟，不安装 Python profiling callback |
| passes | 1 | 18 | 单独量化拆 encoder 的扰动 |
| counters | 1 | 18 | compute pass 边界 GPU 时间戳，完成后统一等待与解析 |
| split | 18 | 18 | 原有分阶段提交方法，量化提交扰动 |

以上均另有一个清零 blit encoder；没有把 blit 计入 compute encoder 数。常规 plain 路径有 18 次 dispatch、17 个 encoder 内 buffer barrier。容量重试、BF16 和密集排序回退的次数会不同。

M4 实测公开 `MTLCounterSet` 只有 `timestamp/GPUTimestamp`，只支持 stage boundary。时间戳用前后两次 `sampleTimestamps` 校准；CPU 参考值本来就是纳秒，不能再乘 `mach_timebase`。GPU pass 的区间和并集分别统计，避免窗口重叠时重复计时。时间戳分辨率不等于测量误差。[Apple 时间转换说明](https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time)

## 较低争用窗口的普通延迟

单位 ms；每格普通延迟来自 300 个样本。GPU 列为整条生产 command buffer 的 `GPUEndTime-GPUStartTime`，包括其中的清零、依赖和空隙。不是 GPU shader 活跃时间。

| 场景 | 训练 median | 训练 p95 | 整步 GPU median | native 完整前向 median | prepared 前向 wall median | prepared GPU median |
|---|---:|---:|---:|---:|---:|---:|
| Kodak / Cholesky 初始 | 1.602 | 1.987 | 1.275 | 1.424* | 0.657 | 0.353 |
| Kodak / Cholesky 1000 | 1.740 | 2.669 | 1.413 | 0.993 | 0.674 | 0.404 |
| Kodak / RS 初始 | 1.450 | 2.225 | 1.135 | 0.868 | 0.543 | 0.302 |
| DIV2K / Cholesky 初始 | 1.789 | 2.257 | 1.457 | 1.038 | 0.668 | 0.357 |
| DIV2K / Cholesky 1000 | 2.031 | 2.118 | 1.706 | 1.136 | 0.752 | 0.446 |
| DIV2K / RS 初始 | 1.645 | 1.724 | 1.319 | 0.988 | 0.521 | 0.303 |

`native 完整前向` 包括上传、投影、scan、分桶排序、光栅及 CPU 输出复制，复用已分配的 CPU 输出，不含模型的 CPU 参数激活、输出 clamp/布局转换。`prepared` 固定权重并复用投影与排序，只画一帧，不读回，但每帧仍等待 GPU。

\* Kodak Cholesky 初始前向的三轮中位数为 **0.804 / 1.432 / 1.431 ms**，存在显著漂移，不能把合并值当作稳定的算法固有延迟。DIV2K RS prepared 的三轮也有 **0.520 / 0.515 / 0.705 ms** 波动。全部保留，完整表见[逐轮数据](metal-deep-profile-data.md)。补充 worker 测到的完整 Python 模型前向见后面的路径表，其测量边界更宽。

## 同一次提交中的 GPU 阶段时间

单位 ms，`counters` 模式 300 次的阶段中位数。拆 pass、采样和 Python 事件处理均有扰动；六个训练场景中，`passes` 相对 plain 的 wall 中位数增加约 **1.0–4.2%**，`counters` 增加 **9.1–13.6%**。这是该窗口中观察到的组合扰动，不是可以固定扣除的常数。

| 场景 | 光栅前向 | 光栅直接反向 | MSE/图像梯度 | MSE 最终归约 | Adan |
|---|---:|---:|---:|---:|---:|
| Kodak / Cholesky 初始 | 0.3511 | 0.4207 | 0.1653 | 0.0868 | 0.0913 |
| Kodak / Cholesky 1000 | 0.4095 | 0.4912 | 0.1655 | 0.0864 | 0.0908 |
| Kodak / RS 初始 | 0.3060 | 0.3267 | 0.1656 | 0.0869 | 0.0888 |
| DIV2K / Cholesky 初始 | 0.3561 | 0.4275 | 0.2762 | 0.1480 | 0.0769 |
| DIV2K / Cholesky 1000 | 0.4516 | 0.5774 | 0.2747 | 0.1482 | 0.0766 |
| DIV2K / RS 初始 | 0.3144 | 0.3377 | 0.2735 | 0.1480 | 0.0733 |

投影、参数 pack、scan 的三个 dispatch、分桶 count/prefix/scatter/sort、empty-image 检查、投影反向和参数反向均有独立时间。不要将各阶段中位数相加，当成某次迭代的耗时；不要把同阶段的原 `split` 数据与本次 pass 数据混用。[全部阶段及 p95](metal-deep-profile-data.md)

### 已确认的计算与并行度瓶颈

1. **光栅前向和反向是默认 2D 的首要计算热点。** 反向每个 Gaussian 占一个 SIMD group，四个 Gaussian 组成 128 线程组；不同半径、条件数和覆盖范围会产生不同循环长度与分支。前向每线程处理四像素，64 个 Gaussian 分批暂存于 2.5 KiB threadgroup 内存。硬件结果支持继续减少指令、分支和无贡献像素工作；没有证据支持仅凭 miss 比例就重写为更大的缓存。
2. **MSE 最终归约明确串行。** [training_mse_reduce](../gsplat/native/metal_training.inc#L66) 用一个 GPU 线程顺序累加全部 block loss：Kodak 1,536 项、DIV2K 2,702 项。时间约 0.087 / 0.148 ms，硬件 occupancy 仅 0.10%、ALU utilization 0.04%。这是长依赖链，不是设备带宽饱和。并行化可优先验证；改变 FP32 求和树会改变末位，需要数值回归。
3. **MSE 梯度阶段有内存和同步成本。** 每像素读 image 与 target、写 image gradient，逻辑流量 36 B/像素，另有 256 线程组内共享内存归约和九次 barrier。它的 CPU/GPU 迁移已经完成，继续优化应聚焦 GPU 归约结构和流量。
4. **scan offsets 和 tile prefix 也有串行部分。** 前者一个线程扫描约 118 个 block total，后者一个 SIMD group 扫描整张 tile 表；代表 capture 的 occupancy 分别为 0.06% / 0.07%。它们当前耗时小于 MSE reduce，不应按低 occupancy 百分比单独决定优先级。
5. **排序 scatter 有原子操作及 stack 访问。** 硬件记录 `bin2d_scatter` 原子读、写各 4,669,888 B，stack L1 读/写约 13.07 / 13.12 GiB/s；Instruments 也为 Python 进程记录到 16 B 的 compiler-spill 事件值。应检查编译器寄存器分配、局部变量和 spill；事件值不是全步总流量，也不代表每次都重新编译。尚不能定位到具体源码变量。稳定 ID sort 的整数/条件限制器约 48.56%，但整个分桶排序的时间仍明显小于光栅。

## 实际缓存、带宽与 occupancy 硬件数据

通过程序生成 `.gputrace`，在完整 Xcode 中 Replay + Profile，分别导出了生产单 compute encoder 和 18 个独立 compute pass 的完整 counter CSV。下面是 **Kodak Cholesky、更新到第 111 步的代表 capture**；不是六种场景的硬件统计平均。

Xcode 的详细 counter 采集会隔离 pass 并使用其性能状态设置；它与生产时并行、热缓存和 DVFS 条件不同。这里用于定位原因，普通延迟仍以上面的无采样路径为准。[Apple GPU counter 说明](https://developer.apple.com/documentation/xcode/analyzing-apple-gpu-performance-using-counter-statistics)、[GPU profiler 的并发与隔离测量](https://developer.apple.com/documentation/xcode/optimizing-gpu-performance)

| pass | Buffer L1 miss % | GPU LLC miss % | kernel occupancy % | 设备带宽 GiB/s | 指令吞吐 limiter % | L1 limiter % | LLC limiter % |
|---|---:|---:|---:|---:|---:|---:|---:|
| 光栅前向 | 24.10 | 68.57 | 25.60 | 13.65 | 78.91 | 1.85 | 5.17 |
| 光栅直接反向 | 55.00 | 61.16 | 29.42 | 27.97 | 76.33 | 1.93 | 9.53 |
| MSE/图像梯度 | 40.03 | 84.21 | 33.32 | 54.92 | 17.18 | 3.24 | 21.49 |
| MSE 最终归约 | 6.50 | 99.55 | 0.10 | 0.07 | 0.14 | 0.01 | 0.02 |
| Adan | 54.82 | 76.10 | 28.89 | 54.28 | 18.27 | 1.79 | 20.61 |

- 光栅前/反向 F32 limiter 为 **55.01% / 53.58%**，整数/条件 limiter 为 **54.11% / 43.75%**；control-flow limiter 为 **25.50% / 24.30%**。这是指令、控制流和可同时运行的工作量相互作用，不能把几个 limiter 相加为 100%。
- compute shader launch limiter 为 **75.32% / 95.75%**。这是 GPU 内部 shader 启动指标，**不是 Python dispatch 或 CPU command buffer 提交次数**。occupancy 约 26–29% 也不能单独证明寄存器耗尽；仍需结合 limiter、线程组结构和 shader profiling。[Apple occupancy 解释](https://developer.apple.com/documentation/xcode/finding-your-metal-apps-gpu-occupancy)
- 单 compute encoder 的生产 capture：Buffer L1 miss **37.79%**、LLC miss **59.23%**、occupancy **25.81%**、设备带宽 **32.60 GiB/s**。它与隔离 pass 的加权和不必一致。
- 光栅前向隔离计数约读 **2.57 MB**、写 **5.82 MB** 设备内存；反向约读 **19.74 MB**、写 **0.60 MB**。这是硬件观察到的设备流量，和 CPU memcpy 字节、着色器逻辑读写量、cache writeback 的口径不同。
- 光栅前/反向的 stack 带宽在此 capture 中显示为 0，MMU TLB miss 为 **0.69% / 0.44%**。未发现它们的主要瓶颈是 TLB 或 stack 流量的证据。不能据单次 capture 推广为所有几何条件下绝无 spill。
- 极小 pass 的派生比率可能失真；例如 empty-image 的原始 L1 miss 显示 **106.38%**。原 CSV 原样保留，此值不用于结论，也没有人为裁剪到 100%。

固定几何 replay 同时测了单次和单提交 20 次执行，并分别在目标 kernel 之前完成 4 / 64 MiB streaming 流量。stream 用另一条 command buffer 完成后，才提交目标，避免不同资源的 encoder 并发使“驱逐”失效。该实验没有得到所有场景一致的缓存惩罚，部分长批次受系统争用显著拖慢，**不能据此给出精确的每次 cache miss 代价**。较稳定的代表诊断中，64 MiB 扰动使前向约 355→362 µs、反向约 420→435 µs；这仍同时改变缓存、频率和提交间隙。正式依据是上述硬件 miss 与 limiter 的联合结果。

硬件原表：[单 encoder](metal-deep-profile-production-hardware.csv)、[全部 19 个 encoder/pass](metal-deep-profile-pass-hardware.csv)。CSV 中的重复列名和厂商原始值均保留。

## 内存搬运、资源与隐性成本

| 路径 | 每步/帧 native 复制 | 常规 CPU 等待 | 主要原因 |
|---|---:|---:|---|
| 2D 全 GPU 训练 | 0 B 输入 + 52 B 输出 | 1 | metadata 44 B、sort flag 4 B、loss 4 B |
| prepared GPU 渲染，不读回 | 0 B | 1/帧 | 复用投影和排序，但仍同步完成 |
| Kodak 2D autograd 训练 | 11.40 MiB | 2 | CPU 参数/图像、图像梯度、参数梯度往返 |
| DIV2K 2D autograd 训练 | 18.23 MiB | 2 | 同上，图像更大 |
| Kodak 3DGS 训练 | 57.47 MiB | 至少 7 | 各 native API 独立上传/执行/回读，另有 CPU 排序回退 |
| DIV2K 3DGS 训练 | 72.07 MiB | 至少 7 | 同上 |

字节计数是 native memcpy，不包括 `setBytes` 小参数、GPU 内部读写、GPU 清零及 CPU tensor 布局转换。Apple 统一内存上的 memcpy 仍消耗 CPU 时间和共享带宽，不是 PCIe H2D/D2H 传输。

默认 FP32 训练稳态 **新 GPU buffer 分配数为 0**，每步仍有 pool 查询；资源约 **24.94–25.17 MiB（Kodak）/34.08–34.31 MiB（DIV2K）**。每步 GPU fill 约 **1.98–2.09 MiB**，不是 CPU 上传。Metal 的 `currentAllocatedSize` 还会包括其他 session、driver 和诊断资源，不能与 RSS 相加。

可检查的浪费点：

- [FinalT 与 FinalIdx](../gsplat/native/metal_resident_host.h#L256) 在 FP32 直接反向中不再被读取，但前向仍写出 8 B/像素，占 **3.00 / 5.28 MiB** 资源与逐帧写流量。BF16/兼容分支和诊断导出仍需要其中部分数据，删除前需按路径区分。
- 容量默认 `max(1024, 4N)`；本轮六场景交点约 **68k–96k**，低于 120k 初始容量。`RawKeys/RawIds` 为密集回退预留，普通 tile 并不使用；直接删掉会破坏回退，适合评估延迟分配或重试策略。
- 所测真实几何没有 >256 Gaussian 的 dense tile；没有触发容量重试与 CPU 排序。已有密集测试验证了容量不足、全局 CPU 排序和重执行，会达到三次 CPU 等待，不能把常规单次等待推广到极端密集数据。
- BF16 路径仍走旧 tile partial + 链表 + 二次 reduce，FP32 已改为直接反向。因此当前 BF16 相对 FP32 **多占约 3.79 MiB** 资源，不能把它理解为相同算法的纯精度/带宽对比。其资源为 28.95 / 38.09 MiB，复制仍为 52 B。

## CPU 调度与系统争用

普通路径按同一原始样本记录 commit→GPU start、GPU 执行、GPU end→CPU 返回。`waitUntilCompleted` 包含这些等待，**不能把 wait 时间再与 GPU 时间相加**。Metal 的 `kernelStartTime/kernelEndTime` 是 CPU 内核/驱动的调度区间，也不是某个 GPU kernel 耗时。[Apple kernelStartTime 定义](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime)

较低争用窗口中，每步 CPU 编码均值约 **21–27 µs**，其中 pipeline 查询/绑定通常约 9–12 µs（已包含于编码）。提交排队均值 **111–133 µs**，GPU 完成到 CPU 返回 **162–178 µs**，52 B memcpy 通常不足 1 µs。默认 2D 的主要主机成本是同步完成依赖，而不是那 52 B 的复制本身。

| 场景 | 低争用训练 median | 高争用训练 median | 高争用 p95 | 低/高争用排队均值 |
|---|---:|---:|---:|---:|
| Kodak / Cholesky 初始 | 1.602 | 3.622 | 7.608 | 0.133 / 1.471 |
| Kodak / Cholesky 1000 | 1.740 | 3.752 | 7.611 | 0.124 / 1.367 |
| Kodak / RS 初始 | 1.450 | 3.528 | 7.936 | 0.113 / 1.372 |
| DIV2K / Cholesky 初始 | 1.789 | 3.619 | 7.516 | 0.114 / 1.445 |
| DIV2K / Cholesky 1000 | 2.031 | 4.512 | 8.834 | 0.114 / 1.533 |
| DIV2K / RS 初始 | 1.645 | 3.585 | 7.291 | 0.111 / 1.199 |

高争用排队 p95 达 **4.0–4.54 ms**，同时 GPU 区间和 CPU 唤醒也变长。采样时 WindowServer CPU 约 74.8%；另一次 GPU registry 观察到 device/renderer/tiler utilization 为 **75/71/72%**。这些观测支持系统同时有图形负载，不能把所有额外耗时精确归因于某一个进程。随后代表场景复核三轮中位数仍为 **2.400 / 2.604 / 2.028 ms**，没有声称恢复了独占或稳定低负载。

系统轨迹直接确认了竞争来源：在 Python GPU 作业覆盖的约 9.43 秒区间内，**Codex 客户端 Fragment 活动区间并集约 1.754 秒，WindowServer 约 0.505 秒**。它们各占该区间约 18.6% / 5.36%；不同 GPU 引擎可以并行，不能直接相加解释为丢失的 wall time。分析界面自身也在使用 GPU，因此之后做性能验收应把捕获、UI 分析和正式计时分开。[系统 GPU 活动与 spill 摘要](metal-deep-profile-system-trace.json)

两个完整窗口分别保留：[较低争用窗口](metal-deep-profile-data.md)、[高争用窗口](metal-deep-profile-desktop.md)。用于可相加的耗时分解应取**逐样本分解的均值**，不能拿独立中位数相减。条件 bootstrap CI 只描述当前窗口，不能涵盖跨窗口系统状态变化。

## 其他训练/渲染路径

下表是补充窗口每 worker 预热 100 次、正式 100 次；CPU operator profiler 另跑 3 次。窗口之间有争用差异，因此不据此计算 FP32/BF16 或不同模型的严格加速比。2D 默认 L2；3DGS 默认 **0.7 L1 + 0.3 SSIM**，训练损失不同。

| 路径 | Kodak median / p95 ms | DIV2K median / p95 ms |
|---|---:|---:|
| Cholesky 1000，完整 Python 模型前向 | 1.475 / 5.357 | 1.787 / 5.868 |
| RS 初始，完整 Python 模型前向 | 1.359 / 5.893 | 1.856 / 6.628 |
| Cholesky 1000，autograd 训练 | 8.253 / 11.325 | 10.340 / 16.901 |
| RS 初始，autograd 训练 | 8.768 / 13.432 | 9.228 / 16.179 |
| Cholesky 1000，GPU BF16 训练 | 4.077 / 7.693 | 5.415 / 7.714 |
| 3DGS 初始，完整模型前向 | 13.928 / 16.831 | 16.526 / 17.667 |
| 3DGS 初始，训练 | 115.817 / 130.265 | 230.113 / 261.391 |

**3DGS 当前主要不是 Metal 光栅前向慢。** 分层诊断中 CPU loss self 中位数约 **63.05 / 134.77 ms**，autograd backward self 约 **29.97 / 62.82 ms**；CPU profiler 的 `aten::_slow_conv2d_forward/backward` 居前，来源是 SSIM。Kodak 的光栅反向 GPU 约 5.19 ms，也值得优化，但不是 116 ms 训练步的主要来源。另有 CPU `torch.sort` 回退、七个同步 native API 以及大数组复制。这里的诊断 self 与正式整步计时来自不同 pass，不能逐项相加要求等于正式中位数。

2D autograd 还包含 CPU clamp/MSE、激活反向、Adan、CHW/HWC 转换和完整图像回读；默认全 GPU 训练已消除绝大多数这些工作。[路径数据、CPU 算子与内存](metal-deep-profile-paths.json)

## 后续优化顺序

| 优先级 | 具体工作 | 已有证据与限制 |
|---|---|---|
| 1 | 继续减少光栅前/反向的像素工作、整数/控制指令及线程不均衡 | 两阶段合计约 0.63–1.03 ms；指令 limiter 高，缓存 limiter 较低；保持当前精确数学、阈值与 dense first-256 语义 |
| 1 | 将 MSE 最终归约并行化 | 单线程、0.087–0.148 ms、occupancy 0.1%；需验证 FP32 归约次序变化 |
| 1（3DGS） | 迁移/改进 CPU SSIM 及其反向，减少逐 native API 往返 | CPU 卷积几十至上百 ms；收益尺度远大于微调光栅前向 |
| 2 | 优化 MSE 梯度的归约/barrier、图像流量；评估 Adan 的内存访问 | 隔离带宽约 55 GiB/s，LLC/MMU 限制比光栅更明显 |
| 2 | 对吞吐场景批量提交，降低逐步 loss 回读/CPU 等待频率 | 低争用完成依赖约 0.28–0.31 ms；改变 loss 可见时机和 API 行为，不能把吞吐改善当单步延迟改善 |
| 2 | FP32 路径按需写 FinalT/FinalIdx，检查重复 clear 与 fallback 预留 | 可去掉最多 8 B/像素的辅助写和 3–5.28 MiB 资源，需保留兼容分支 |
| 3 | 处理 scatter stack/spill、原子竞争、单 SIMD prefix，或融合小投影/pack kernel | 已看到硬件证据，但当前时间份额较小；先做小范围消融 |
| 条件项 | 继续 BF16 必须先让它与 FP32 使用可比反向算法 | 当前算法不同，减少 partial 字节不代表整个训练会更快 |

本轮完成的是测量与定位，没有据诊断结果擅自改训练精度、数学近似或优化器行为。未测量量化训练的完整矩阵；未取得 CPU cache miss、精确逐源码行 stall 或每次 cache miss 的绝对延迟。动态频率、背景图形任务和 Xcode 隔离回放是本次精度的实际边界。

## 文件与复跑

- [测速脚本](../benchmarks/deep_profile.py)、[汇总脚本](../benchmarks/report_deep_profile.py)、[运行说明](../README.md#metal-深度性能诊断)。运行需能访问 Metal GPU；受限沙箱内可能返回 `No Metal compute device is available`。
- [环境与计时口径](metal-deep-profile-environment.json)、[低争用结构化数据](metal-deep-profile-data.json)、[高争用结构化数据](metal-deep-profile-desktop.json)、[逐指标 CSV](metal-deep-profile-data.csv)。
- 原始逐次样本、cProfile、Chrome trace、Instruments `.trace` 和两份 `.gputrace` 位于 `runs/performance/deep-profile/`；正式统计不包含失败的 smoke/pilot 文件，也不包含 capture worker 的 wall time。`suite/` 是第一个窗口，`clean/` 实际为高争用窗口，`paths/` 是补充路径。
- **完整 21 项回归通过**；最终补测 profiling 模式与 dense/BF16 回退两项通过。新回归比较 production/passes/counters/split 连续两步后的参数、全部梯度与优化器状态，并验证分配数、18 dispatch、单次等待、52 B 回读及时间戳区间约束。

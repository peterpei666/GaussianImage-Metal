# Metal FP32 前向与无原子链表反向优化

基线为 `72a7ed1`。Apple M4、16 GiB 统一内存；两张真实图、30,000 点、seed=1、PyTorch 2 个计算线程。全部参数、缓存、算术和优化器均为 FP32。默认仍为 precise + stable，fast math 与无序累加是可选实验。

## 实现与取舍

反向改为每个 32-lane SIMD group 独占一个 Gaussian，四个 Gaussian 共用 128 线程的 threadgroup。中心、conic、颜色与 opacity 保留在寄存器，横坐标相关乘积跨像素行复用；沿图像行连续读取有效 RGB 梯度。九个梯度直接 SIMD 归约后写入该 Gaussian 的唯一输出位置。FP32 主路径删除 tile/Gaussian partial 数组、Heads/Next 原子链表、清空链表和二次归约阶段。分桶仍有整数计数/scatter 原子操作，BF16 兼容路径仍沿用旧梯度流程。

对 conic 用 Gershgorin 下界 λ=min(a−|b|, c−|b|)，仅当 opacity∈[0,1]、值有限且 λ>0.001·(max(a,c)+|b|) 时启用保守包围方框：ceil(sqrt(16/λ))+1。框外精确二次型对应 sigma>8，而原有零贡献捷径是 sigma>6，保留充足 FP32 舍入余量。框内仍执行原 sigma、exp、alpha≥1/255 判断，未改为近似支持范围。

条件更好的 conic（上述比例>0.05），且所有覆盖 tile 不超过 256 个 Gaussian 时，用紧凑像素矩形减少空像素工作并跨 tile 一次 SIMD 归约。病态、细长或密集 Gaussian 保留原逐 tile 的像素归约树；密集 tile 仍检查原 first-256 的成员资格。紧凑路径与最终 tile 累加顺序会改变 FP32 加法舍入，不承诺训练权重逐位相同。

前向改为 64 线程处理一个 16×16 tile，每线程四个同列像素，四个 RGB 累加器留在寄存器。每批 64 个 Gaussian 用两组 float4 和 opacity/包围界加载到 2.5 KiB threadgroup 内存；四个像素共用参数加载和横坐标乘积。相比原 256 线程/9 KiB 单批暂存，减少片上存储与重复读取；批次间保留必要 barrier。Gaussian 访问顺序、阈值及最多 256 个交点规则保持一致。

常规全 GPU 训练仍每步一条 command buffer、一次 CPU 等待、0 字节输入复制和 52 字节状态/损失回读。统一内存避免独立显存传输，但仍需要考虑缓存、内存带宽和 CPU/GPU 完成依赖。没有增加逐算子 CPU 同步。

本轮也试验过按交点复制参数、连续 partial 归约、SIMD shuffle 广播及前向可见性缓存。约 121 MiB 的 FP32 可见性/位图缓存虽然省去反向 exp，却引入额外写入和不规则读取；Kodak 初测前向/反向约 0.612/0.846 ms，没有收益。连续 partial 方案预热后反向约 0.703+0.040 ms，最终直接归约约 0.500 ms。上述未胜出的原型未纳入默认实现；原型单次数字仅说明拒绝理由，不与正式两轮统计混算。

## 测量方法

每个进程先执行首次编译/初始化，额外预热 200 次后重置初始权重与优化器逐参数状态，再预热 5 次、普通测量 60 次。两轮版本顺序相反，共 120 个普通延迟样本/场景/版本、96 个独立测速进程。所有 GPU 作业串行。初始化权重 SHA-256 在同一场景各版本完全相同。

普通延迟包含一次提交/等待；GPU 算子诊断将阶段拆成独立 command buffer，最后统一等待。这会改变调度与开销，分段时间不能直接相加当作普通训练/渲染延迟。JSON 保存每轮中位数、p95、全部 GPU 阶段、CPU 编码/等待/复制，以及 PyTorch 算子摘要；CSV 供进一步分析。

## 普通训练延迟（ms/步）

| 场景 | baseline | precise | unordered | raster-fast | fast | raster-fast-unordered |
|---|---|---|---|---|---|---|
| div2k-cholesky-initial | 1.933 | 1.785 | 1.806 | 1.768 | 1.751 | 1.746 |
| div2k-cholesky-trained1000 | 2.275 | 2.040 | 2.084 | 1.983 | 2.064 | 1.992 |
| div2k-rs-initial | 1.880 | 1.660 | 1.645 | 1.655 | 1.680 | 1.635 |
| kodak-cholesky-initial | 1.801 | 1.591 | 1.649 | 1.619 | 1.577 | 1.833 |
| kodak-cholesky-trained1000 | 1.979 | 1.770 | 1.784 | 1.685 | 1.707 | 2.210 |
| kodak-rs-initial | 1.670 | 1.519 | 1.456 | 1.475 | 1.778 | 1.472 |

默认 precise 相对基线的加速：

| 场景 | 加速 | 基线两轮 ms | 本轮两轮 ms |
|---|---|---|---|
| div2k-cholesky-initial | 1.083× | [1.938, 1.924] | [1.778, 1.792] |
| div2k-cholesky-trained1000 | 1.115× | [2.267, 2.304] | [2.065, 2.032] |
| div2k-rs-initial | 1.133× | [1.976, 1.868] | [1.682, 1.648] |
| kodak-cholesky-initial | 1.132× | [1.795, 1.86] | [1.556, 1.635] |
| kodak-cholesky-trained1000 | 1.118× | [1.987, 1.976] | [1.807, 1.755] |
| kodak-rs-initial | 1.099× | [1.669, 1.67] | [1.746, 1.472] |

## 已训练 Cholesky 的 GPU 算子时间（ms）

先列出抗离群点影响的阶段中位数；反向合计为同一诊断迭代的直接反向，或旧 partial+reduce 两段之和。它不是整步延迟。

| 数据 | 版本 | 前向 median ms | 反向合计 median ms |
|---|---|---|---|
| kodak | baseline | 0.4579 | 0.6475 |
| kodak | precise | 0.4208 | 0.4918 |
| kodak | raster-fast | 0.4063 | 0.4704 |
| div2k | baseline | 0.5289 | 0.7331 |
| div2k | precise | 0.4703 | 0.5752 |
| div2k | raster-fast | 0.4528 | 0.5472 |

分阶段均值如下。分桶合计与其子阶段是包含关系；高延迟样本使部分均值明显高于中位数，原始样本没有剔除。

| 数据 | 阶段 | baseline | precise | raster-fast | fast |
|---|---|---|---|---|---|
| kodak | bin_and_sort | 0.0644 | 0.0622 | 0.0592 | 0.0602 |
| kodak | project | 0.0152 | 0.0151 | 0.0134 | 0.0126 |
| kodak | intersection_scan | 0.0268 | 0.0182 | 0.0163 | 0.0166 |
| kodak | raster_forward | 0.5747 | 0.4422 | 0.4069 | 0.4075 |
| kodak | raster_backward_partials | 0.7354 | — | — | — |
| kodak | raster_backward_reduce | 0.0556 | — | — | — |
| kodak | project_backward | 0.0241 | 0.0248 | 0.0218 | 0.0232 |
| kodak | parameter_transform | 0.0431 | 0.0545 | 0.0259 | 0.0356 |
| kodak | mse_gradient | 0.2145 | 0.1777 | 0.1649 | 0.1683 |
| kodak | mse_reduce | 0.1126 | 0.1041 | 0.0970 | 0.0941 |
| kodak | parameter_backward | 0.0209 | 0.0197 | 0.0186 | 0.0189 |
| kodak | adan_update | 0.0958 | 0.1174 | 0.0929 | 0.0940 |
| kodak | parameter_pack | 0.0218 | 0.0223 | 0.0229 | 0.0223 |
| kodak | raster_backward_direct | — | 0.5739 | 0.4724 | 0.5001 |
| div2k | bin_and_sort | 0.0796 | 0.0751 | 0.0715 | 0.0817 |
| div2k | project | 0.0150 | 0.0161 | 0.0141 | 0.0149 |
| div2k | intersection_scan | 0.0175 | 0.0186 | 0.0165 | 0.0210 |
| div2k | raster_forward | 0.6169 | 0.5116 | 0.4544 | 0.4964 |
| div2k | raster_backward_partials | 0.8113 | — | — | — |
| div2k | raster_backward_reduce | 0.0563 | — | — | — |
| div2k | project_backward | 0.0290 | 0.0224 | 0.0211 | 0.0370 |
| div2k | parameter_transform | 0.0441 | 0.0370 | 0.0278 | 0.0476 |
| div2k | mse_gradient | 0.3142 | 0.2928 | 0.2736 | 0.2836 |
| div2k | mse_reduce | 0.1653 | 0.1703 | 0.1569 | 0.1721 |
| div2k | parameter_backward | 0.0191 | 0.0245 | 0.0171 | 0.0176 |
| div2k | adan_update | 0.0987 | 0.0887 | 0.0801 | 0.0851 |
| div2k | parameter_pack | 0.0214 | 0.0215 | 0.0218 | 0.0214 |
| div2k | raster_backward_direct | — | 0.6693 | 0.5500 | 0.6560 |

## 完整渲染与预处理复用

完整渲染包含 CPU 参数激活、投影、分桶/排序、GPU 栅格、等待、CPU 图像回读/布局转换，下面为普通延迟。它与仅计 GPU 栅格的 FPS 测量范围不同。

| 数据 | baseline | precise | unordered | raster-fast | fast | raster-fast-unordered |
|---|---|---|---|---|---|---|
| kodak | 1.351 | 1.311 | 1.316 | 1.305 | 1.335 | 1.274 |
| div2k | 1.897 | 2.239 | 1.725 | 1.998 | 1.719 | 1.611 |

DIV2K 完整渲染有明显波动，原矩阵中 precise 的合并中位数出现回退，不能据此宣称端到端渲染加速。追加三对交错测试、每进程 200 帧，所有结果保留：

| 版本 | 600 帧 median ms | p95 ms | 各轮 median ms |
|---|---|---|---|
| baseline | 1.822 | 3.434 | [2.562, 1.749, 1.69] |
| precise | 2.222 | 3.876 | [1.713, 2.447, 2.451] |

精确模式的 GPU 栅格在两图都有收益；含 CPU 回读的 DIV2K 完整路径没有得到稳定的改善。CPU 返回图像、布局整理及提交等待仍是需要继续优化的部分。


新增 `MetalRenderer` 冻结当前权重，将投影参数与 tile 列表留在 GPU。`render(readback=False)` 不复制像素到 CPU，但每帧仍等待一次；`readback()` 单独读取最后一帧。批量测量将 200 次栅格放入一个 command buffer，五批取中位数，提供 GPU 栅格吞吐与含编码的批量每帧耗时。没有窗口显示、交换链或实时播放 FPS 的测量。

| 数据 | 版本 | 一次准备 ms | GPU ms/帧 | GPU FPS | 批量 wall ms/帧 | 单帧提交等待 ms | 单独回读/整理 ms |
|---|---|---|---|---|---|---|---|
| kodak | precise | 1.871 | 0.4458 | 2243 | 0.4490 | 0.8090 | 0.2735 |
| div2k | precise | 1.912 | 0.5142 | 1945 | 0.5160 | 0.8881 | 0.8842 |
| kodak | unordered | 3.321 | 0.4367 | 2290 | 0.4388 | 0.7099 | 0.2526 |
| div2k | unordered | 1.747 | 0.5151 | 1941 | 0.5174 | 0.8322 | 0.5769 |
| kodak | raster-fast | 2.139 | 0.4323 | 2313 | 0.4347 | 0.7157 | 0.2381 |
| div2k | raster-fast | 1.652 | 0.4892 | 2044 | 0.4942 | 0.7516 | 0.5175 |
| kodak | fast | 3.046 | 0.4261 | 2347 | 0.4283 | 0.6917 | 0.3034 |
| div2k | fast | 1.918 | 0.5033 | 1987 | 0.5051 | 0.7400 | 0.5277 |
| kodak | raster-fast-unordered | 5.386 | 0.4323 | 2313 | 0.4346 | 0.6660 | 0.2521 |
| div2k | raster-fast-unordered | 1.992 | 0.4642 | 2154 | 0.4660 | 0.7228 | 0.5239 |

## 内存

RSS 为每 2 ms 采样的普通/分段运行进程峰值，包含 Python/PyTorch、CPU 镜像和测试状态快照，排除后续较重的 torch.profiler。Metal 为 currentAllocatedSize 观测峰值，另外列出本 session 的缓冲区总容量。两者使用同一统一内存，不能相加。

| 数据 | 版本 | RSS MiB | Metal MiB | 缓冲区 MiB |
|---|---|---|---|---|
| kodak | baseline | 335.77 | 30.41 | 29.87 |
| kodak | precise | 335.66 | 25.69 | 25.17 |
| kodak | unordered | 335.58 | 25.69 | 25.17 |
| kodak | raster-fast | 336.00 | 25.69 | 25.17 |
| kodak | fast | 335.66 | 25.69 | 25.17 |
| kodak | raster-fast-unordered | 336.02 | 25.69 | 25.17 |
| div2k | baseline | 354.81 | 39.56 | 39.01 |
| div2k | precise | 355.16 | 34.84 | 34.31 |
| div2k | unordered | 354.61 | 34.84 | 34.31 |
| div2k | raster-fast | 355.33 | 34.84 | 34.31 |
| div2k | fast | 356.53 | 34.84 | 34.31 |
| div2k | raster-fast-unordered | 354.84 | 34.84 | 34.31 |

`trainer.geometry()` 为保留调试能力，会额外生成 tile 参数和局部梯度，并进行额外 GPU 工作与回读；这些数组不再是生产反向保存的中间结果。正式性能/内存测试不调用 geometry。

## 1000 步画质

每次从 seed=1 独立训练恰好 1000 步；Cholesky 每组重复三次，RS 每组一次，共 48 次短训。各模式训练后导出相同的 FP32 主参数，统一在 precise + stable 渲染器上评估，避免用更宽松的评估器掩盖训练误差。JSON 同时保存各自运行模式的指标和全部重复范围。这里只验证两张代表图的短期质量，不能作为完整论文数据集或收敛质量的复现结论。

| 数据/模型 | 版本 | 次数 | 平均 PSNR | 相对基线 dB | MS-SSIM | PSNR 范围 |
|---|---|---|---|---|---|---|
| kodak-cholesky | baseline | 3 | 28.750073 | +0.000000 | 0.977870 | 28.749625–28.750505 |
| kodak-cholesky | precise | 3 | 28.750027 | -0.000046 | 0.977859 | 28.750027–28.750027 |
| kodak-cholesky | unordered | 3 | 28.749985 | -0.000088 | 0.977853 | 28.749647–28.750403 |
| kodak-cholesky | raster-fast | 3 | 28.748214 | -0.001859 | 0.977832 | 28.748214–28.748214 |
| kodak-cholesky | fast | 3 | 28.750413 | +0.000340 | 0.977815 | 28.750413–28.750413 |
| kodak-cholesky | raster-fast-unordered | 3 | 28.749136 | -0.000937 | 0.977844 | 28.748876–28.749598 |
| kodak-rs | baseline | 1 | 28.963395 | +0.000000 | 0.979406 | 28.963395–28.963395 |
| kodak-rs | precise | 1 | 28.965872 | +0.002478 | 0.979421 | 28.965872–28.965872 |
| kodak-rs | unordered | 1 | 28.966875 | +0.003480 | 0.979433 | 28.966875–28.966875 |
| kodak-rs | raster-fast | 1 | 28.963897 | +0.000502 | 0.979436 | 28.963897–28.963897 |
| kodak-rs | fast | 1 | 28.967236 | +0.003841 | 0.979446 | 28.967236–28.967236 |
| kodak-rs | raster-fast-unordered | 1 | 28.963164 | -0.000230 | 0.979409 | 28.963164–28.963164 |
| div2k-cholesky | baseline | 3 | 23.505743 | +0.000000 | 0.909578 | 23.501868–23.510146 |
| div2k-cholesky | precise | 3 | 23.505576 | -0.000167 | 0.909721 | 23.505576–23.505576 |
| div2k-cholesky | unordered | 3 | 23.505654 | -0.000089 | 0.909582 | 23.503208–23.507048 |
| div2k-cholesky | raster-fast | 3 | 23.512773 | +0.007030 | 0.909884 | 23.512773–23.512773 |
| div2k-cholesky | fast | 3 | 23.512208 | +0.006465 | 0.909751 | 23.512208–23.512208 |
| div2k-cholesky | raster-fast-unordered | 3 | 23.505870 | +0.000127 | 0.909652 | 23.500007–23.510369 |
| div2k-rs | baseline | 1 | 23.603216 | +0.000000 | 0.911776 | 23.603216–23.603216 |
| div2k-rs | precise | 1 | 23.590537 | -0.012679 | 0.911481 | 23.590537–23.590537 |
| div2k-rs | unordered | 1 | 23.601353 | -0.001863 | 0.911609 | 23.601353–23.601353 |
| div2k-rs | raster-fast | 1 | 23.599041 | -0.004174 | 0.911408 | 23.599041–23.599041 |
| div2k-rs | fast | 1 | 23.601449 | -0.001767 | 0.911356 | 23.601449–23.601449 |
| div2k-rs | raster-fast-unordered | 1 | 23.597802 | -0.005413 | 0.911675 | 23.597802–23.597802 |

## 排序和 fast math 的意义

2D GaussianImage 的 sum 渲染是 RGB 加权相加，数学实数意义下不依赖 Gaussian 顺序；按 tile 分桶仍然必要。稳定 ID 排序固定前向 FP32 的累加次序；旧的反向原子链表属于另一个归约阶段，它原本就有调度相关的累加顺序。新反向去掉后者，与是否排序前向 tile 列表是两个独立问题。

`--metal-sort unordered` 仅跳过普通 tile 的局部 ID 排序；若某 tile 超过 256 个 Gaussian，仍全局兼容排序，保留原先选中的前 256 个 Gaussian，避免把改变加法次序变成改变模型选择。3DGS 的透明度合成依赖深度顺序，不支持这个实验选项。排序已是约十几微秒的小阶段，去掉它的端到端收益容易被频率和系统抖动淹没；以表中的两轮统计和 p95 为准。

`--metal-math raster-fast` 仅给 raster_* 内核启用 fast math，投影、参数变换、损失与优化器保持 precise；`fast` 对全部常驻内核启用。二者仍是 FP32，不是 BF16。fast 使用 MTLMathModeFast、快速 FP32 数学函数，并允许 FMA，可能重排运算、近似 exp 或改变边界判断，因此不承诺逐位一致。默认 precise 不启用这些近似。

Apple 将浮点算术优化策略与 FP32 数学函数精度分开配置，见 [mathMode](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathmode) 和 [mathFloatingPointFunctions](https://developer.apple.com/documentation/metal/mtlcompileoptions/mathfloatingpointfunctions)。本报告的质量结论来自实测；短训没有明显损失不意味着任意图像、长训和病态 conic 都安全。

## 数值验证

20 项 CPU/Metal 回归通过，覆盖奇数尺寸、空图、饱和/零梯度、opacity>1、密集 first-256、容量重试、保留计算图、训练状态/调度器恢复、FP32/BF16 兼容性及新渲染 API 的冻结权重/零像素复制。另有 12 组 CPU/PyTorch 分层对照。

分层 CPU 对照不等于所有原始梯度逐元素一致：Kodak 已训练 Cholesky 的完整 CPU/Metal 梯度相对 L2 差异仍约 7.65%；固定 Metal 几何后的 C++ 对照约 0.127%。CPU/GPU 激活和病态 conic 的浮点差异会放大到少量梯度分量，不能用平均 PSNR 相近掩盖这一限制。此次是否回归主要再用旧 GPU 的同输入逐层对照判断。

从基线直接捕获六个真实初始化/已训练状态。前向、投影/排序、MSE 图像梯度、final index 和诊断局部梯度逐位相同；直接归约的最终梯度只有 FP32 累加顺序差异。局部梯度由诊断内核重算，用于核对公式，不代表生产路径仍有 partial 缓冲区。

| 场景 | 最终梯度 max abs | 相对 L2 |
|---|---|---|
| kodak-cholesky-initial | 3.49e-10 | 6.21e-08 |
| kodak-cholesky-trained1000 | 1.46e-10 | 2.73e-07 |
| kodak-rs-initial | 3.49e-10 | 7.01e-08 |
| div2k-cholesky-initial | 2.62e-10 | 7.75e-08 |
| div2k-cholesky-trained1000 | 5.46e-11 | 2.57e-07 |
| div2k-rs-initial | 3.49e-10 | 8.51e-08 |

## 复跑

```sh
mkdir -p /path/to/baseline
git archive 72a7ed1 | tar -x -C /path/to/baseline
GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/run_raster_ablation.py timings --baseline-source /path/to/baseline
.venv/bin/python benchmarks/run_raster_ablation.py quality --baseline-source /path/to/baseline
.venv/bin/python benchmarks/run_raster_ablation.py prepared --baseline-source /path/to/baseline
.venv/bin/python benchmarks/validate_training.py --output runs/performance/forward-backward/layered.json
.venv/bin/python benchmarks/validate_raster_sort.py --source-root /path/to/baseline --capture runs/performance/forward-backward/reference
.venv/bin/python benchmarks/validate_raster_sort.py --reference runs/performance/forward-backward/reference --output runs/performance/forward-backward/direct.json
.venv/bin/python benchmarks/compare_raster_ablation.py
```

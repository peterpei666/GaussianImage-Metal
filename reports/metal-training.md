# Metal 全 GPU 训练与 BF16 实验

基线为提交 e5f80c3，已经使用 GPU 驻留渲染，但损失、激活函数反向和 Adan 在 CPU 上。本轮测试设备为 Apple M4、16 GiB 统一内存。每场景 30,000 点、2 个 PyTorch 线程，预热 5 次后测量 30 次，两轮反转版本执行顺序，表中为合计 60 个样本的中位数。六种场景、三个版本、两轮，共 36 次独立进程测速；所有对应场景的初始权重哈希一致。

## 实现与使用

- 未量化 Cholesky/RS 的参数变换、投影、GPU 前缀和、排序、光栅化、clamp/MSE、反向、Adan 更新串在一个 command buffer 中，常规每步一次提交和一次 CPU 等待。
- 目标图像、FP32 主参数、全部梯度、Adan 的四份历史状态长期保留在 Metal 资源中。常规步只回读 44 字节交点控制信息、4 字节排序状态和 4 字节 MSE。复制计数统计 native memcpy；setBytes 的少量配置参数不在此计数中。
- 主机保留迭代控制、StepLR 和少量偏差修正系数计算。偏差修正沿用原 Python 双精度标量计算，转成 FP32 配置后传入 Metal；参数和优化器数组的更新均在 GPU。
- 保留原有公式、裁剪边界、alpha 阈值、首批 256 交点行为和精确数学编译选项。容量不足时整步重试；密集 tile 回退到原 CPU 排序，状态检查会阻止失败尝试修改参数及优化器历史。
- GPU 训练器独立持有状态，CPU 模型是用于保存和重建的镜像。训练结束显式同步一次主参数及优化器状态，支持继续在 CPU/autograd 或另一个 GPU 训练器上训练。StepLR 的步数和学习率同步推进。
- CLI 的 Metal 未量化 2D 训练默认使用新路径。量化、3DGS 和其他损失保留原路径。`--metal-training autograd` 可选回基线数据流。

clamp 在恰好 0/1 处的梯度由安装的 PyTorch 运行时探测。本环境 PyTorch 2.15 返回零边界梯度，GPU 与其一致；没有将旧版本的边界约定写死。

```sh
.venv/bin/python -m gaussianimage train dataset/kodak/kodim01.png --backend metal \
  --points 30000 --iterations 1000 --precision fp32 -o runs/gpu-fp32
.venv/bin/python -m gaussianimage train dataset/kodak/kodim01.png --backend metal \
  --points 30000 --iterations 1000 --precision bf16 -o runs/gpu-bf16
```

## 稳态训练耗时

| 场景 | 基线 ms | GPU FP32 ms | FP32 加速 | GPU BF16 ms | BF16 相对 FP32 |
|---|---|---|---|---|---|
| kodak-cholesky-initial | 6.955 | 2.578 | 2.70× | 2.080 | 1.240× |
| kodak-cholesky-trained1000 | 6.400 | 2.597 | 2.46× | 2.359 | 1.101× |
| kodak-rs-initial | 6.577 | 2.263 | 2.91× | 1.970 | 1.149× |
| div2k-cholesky-initial | 8.815 | 2.681 | 3.29× | 2.435 | 1.101× |
| div2k-cholesky-trained1000 | 10.407 | 2.834 | 3.67× | 2.809 | 1.009× |
| div2k-rs-initial | 8.992 | 2.352 | 3.82× | 2.502 | 0.940× |

最后一列大于 1 表示 BF16 更快。性能结论使用普通单 command buffer 计时，单独的诊断计时不混入这些样本。

跨进程的小幅精度收益受测量时段影响，因此另在同一进程内逐步交替执行 FP32/BF16，每场景两轮、每版本合计 120 个样本，轮换先后顺序。两套训练会话同时驻留，该设置只用于判断 BF16 相对收益，不替代上表单会话的绝对延迟和内存数据。

| 数据/模型 | FP32 ms | BF16 ms | BF16 加速 |
|---|---|---|---|
| kodak/cholesky | 3.021 | 2.996 | 1.008× |
| kodak/rs | 2.470 | 2.464 | 1.002× |
| div2k/cholesky | 3.438 | 3.317 | 1.037× |
| div2k/rs | 2.286 | 2.294 | 0.997× |

相邻交替测试中的 BF16 收益约为 −0.3% 至 +3.7%，没有明显、普遍的加速，保持 FP32 默认。

## 数据复制、同步与内存

下表使用已有 1,000 步权重继续训练的场景。RSS 为每 2 ms 采样的进程峰值，包含 Python、PyTorch、CPU 镜像和测试快照，排除后续 torch.profiler 阶段。Metal 资源为 currentAllocatedSize 的观测峰值。表中取两轮较高峰值，统一内存上的两项有重叠，不能相加。

| 数据 | 版本 | 复制/步 | 同步/步 | RSS MiB | Metal MiB |
|---|---|---|---|---|---|
| kodak | autograd | 11.40 MiB | 2 | 357.91 | 36.64 |
| kodak | fp32 | 52 B | 1 | 333.34 | 29.95 |
| kodak | bf16 | 52 B | 1 | 333.23 | 29.05 |
| div2k | autograd | 18.23 MiB | 2 | 392.59 | 48.83 |
| div2k | fp32 | 52 B | 1 | 352.47 | 39.11 |
| div2k | bf16 | 52 B | 1 | 352.70 | 38.20 |

GPU 训练器只保留一份可原位更新的训练会话，省去了多个自动求导图交替持有资源的峰值。尽管增加目标图像与 Adan 状态，本次资源峰值仍低于基线。初始上传与训练结束导出是一次性开销。

## GPU 算子耗时

诊断模式按阶段提交串行 command buffer，最后统一等待一次，以获取 GPU 时间戳；常规模式整步一次提交。下表是设备时间均值，基线分前/反向两次等待，新路径为一次。阶段边界和 GPU 清零归属有所变化，不能将分段耗时之和当作普通训练延迟。

| 数据 | 阶段 | 基线 GPU ms | FP32 GPU ms | BF16 GPU ms |
|---|---|---|---|---|
| kodak | parameter_transform | CPU | 0.0622 | 0.0346 |
| kodak | project | 0.0376 | 0.0156 | 0.0139 |
| kodak | intersection_scan | 0.0361 | 0.0192 | 0.0309 |
| kodak | bin_and_sort | 0.3197 | 0.3211 | 0.3146 |
| kodak | raster_forward | 0.5470 | 0.5943 | 0.5130 |
| kodak | mse_gradient | CPU | 0.1623 | 0.1779 |
| kodak | mse_reduce | CPU | 0.1033 | 0.1047 |
| kodak | raster_backward_partials | 0.7366 | 0.7140 | 0.7044 |
| kodak | raster_backward_reduce | 0.0423 | 0.0448 | 0.0358 |
| kodak | project_backward | 0.0338 | 0.0258 | 0.0212 |
| kodak | parameter_backward | CPU | 0.0243 | 0.0189 |
| kodak | adan_update | CPU | 0.1217 | 0.0932 |
| div2k | parameter_transform | CPU | 0.0335 | 0.0821 |
| div2k | project | 0.0383 | 0.0175 | 0.0165 |
| div2k | intersection_scan | 0.0293 | 0.0190 | 0.0207 |
| div2k | bin_and_sort | 0.6738 | 0.5471 | 0.5238 |
| div2k | raster_forward | 0.7838 | 0.6842 | 0.7165 |
| div2k | mse_gradient | CPU | 0.2786 | 0.2983 |
| div2k | mse_reduce | CPU | 0.1813 | 0.1691 |
| div2k | raster_backward_partials | 1.0596 | 0.8485 | 0.9544 |
| div2k | raster_backward_reduce | 0.0477 | 0.0541 | 0.0487 |
| div2k | project_backward | 0.0234 | 0.0203 | 0.0205 |
| div2k | parameter_backward | CPU | 0.0176 | 0.0326 |
| div2k | adan_update | CPU | 0.0914 | 0.0955 |

| 数据 | 迁移部分 | 基线 CPU self ms | 新路径 GPU ms |
|---|---|---|---|
| kodak | clamp/MSE 与图像梯度 | 0.3041 | 0.2656 |
| kodak | 参数激活反向（基线另含损失反向） | 1.4249 | 0.0243 |
| kodak | Adan | 0.7151 | 0.1217 |
| div2k | clamp/MSE 与图像梯度 | 0.6191 | 0.4599 |
| div2k | 参数激活反向（基线另含损失反向） | 2.4777 | 0.0176 |
| div2k | Adan | 0.7491 | 0.0914 |

上述 CPU/GPU 两列边界不完全相同，用于说明迁移后的耗时位置。剩余主要成本在光栅反向局部归约、光栅前向与分桶排序。

## 精度与 BF16 的范围

基线和本轮默认均为 FP32。Metal 使用 safe/precise 数学，且显式关闭 FMA contraction；没有新增截断、采样、Gaussian 筛选或近似指数函数。原项目量化训练中的 FP16 位置量化不属于本次未量化实验。

最终 BF16 实验将每个 tile/Gaussian 的 3 个颜色及 1 个不透明度局部梯度存为 BF16，2 个位置及 3 个 conic 局部梯度保留 FP32，每个交点从 36 字节降至 28 字节。采用 round-to-nearest-even 位转换；不依赖硬件 BF16 运算。读取后转换为 FP32，像素计算、局部归约、最终梯度归约、主参数、MSE 和 Adan 历史均为 FP32。因此它测试的是 BF16 存储的带宽收益，不代表全 BF16 算术性能。默认继续使用 FP32。

筛选时曾将 9 个局部梯度全部存为 BF16（18 字节）。该方案在从头 1,000 步训练的 PSNR 上看似接近，但已有 Kodak 权重的参数梯度相对 L2 误差约 88 倍、最大绝对误差约 0.121。局部 conic 梯度舍入会被逆协方差反向中的病态运算与抵消放大，因此放弃该方案，将几何梯度恢复 FP32。拒绝方案的验证数据保存在 JSON 的 rejected_all_partials_bf16 字段。

[Apple MSL 规范](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)列出了原生 bfloat 类型，但本实现使用显式位格式，以兼容现有着色器版本。

## 1,000 步画质与运行波动

所有运行从同一初始种子 1 独立训练，每次恰好 1,000 步。Cholesky 每版本重复三次，RS 各一次。最终都导出 FP32 主参数，并用相同 FP32 渲染器计算 PSNR 和 MS-SSIM。

| 数据/模型 | 版本 | 次数 | 平均 PSNR | PSNR 范围 | 相对基线 dB | 平均 MS-SSIM |
|---|---|---|---|---|---|---|
| kodak-cholesky | autograd | 3 | 28.749010 | 28.748695–28.749529 | +0.000000 | 0.977818 |
| kodak-cholesky | fp32 | 3 | 28.750290 | 28.750085–28.750621 | +0.001280 | 0.977864 |
| kodak-cholesky | bf16 | 3 | 28.750471 | 28.749937–28.751190 | +0.001461 | 0.977873 |
| kodak-rs | autograd | 1 | 28.967741 | 28.967741–28.967741 | +0.000000 | 0.979502 |
| kodak-rs | fp32 | 1 | 28.964047 | 28.964047–28.964047 | -0.003694 | 0.979402 |
| kodak-rs | bf16 | 1 | 28.963675 | 28.963675–28.963675 | -0.004067 | 0.979416 |
| div2k-cholesky | autograd | 3 | 23.507297 | 23.504443–23.510358 | +0.000000 | 0.909684 |
| div2k-cholesky | fp32 | 3 | 23.510975 | 23.508460–23.513259 | +0.003679 | 0.909588 |
| div2k-cholesky | bf16 | 3 | 23.508571 | 23.506145–23.509831 | +0.001275 | 0.909703 |
| div2k-rs | autograd | 1 | 23.600764 | 23.600764–23.600764 | +0.000000 | 0.911640 |
| div2k-rs | fp32 | 1 | 23.599702 | 23.599702–23.599702 | -0.001062 | 0.911651 |
| div2k-rs | bf16 | 1 | 23.592128 | 23.592128–23.592128 | -0.008636 | 0.911500 |

同种子仍可能出现微小差异：tile/Gaussian 梯度通过原子链表登记，再按链表顺序做 FP32 加和，线程调度会改变求和顺序；CPU/Metal 的数学函数与归约树也不同。浮点运算不满足结合律，参见 [PyTorch 数值精度说明](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)。本轮 GPU 参数激活与 MSE/Adan 迁移还改变了舍入发生的位置。

上一轮的 −0.009579 dB 相当于 MSE 增加约 0.221%，本身属于很小的变化；该轮保持 FP32，未使用 BF16 或新的数学近似。数值对照和重复训练支持其来自浮点/并行顺序差异，但单个 PSNR 差值不能独立证明实现正确，仍需结合梯度和优化器状态验证。本轮 BF16 明确引入了额外的量化舍入，应与 FP32 运行波动分开判断。

## 数值回归与复跑

12 组真实图像/权重/精度组合，对照 C++ 渲染、PyTorch clamp/MSE、自动求导与 Adan，记录损失、全部梯度、参数和四种优化器状态的误差。MSE 用原 FP32 Metal 渲染器的同一像素值在 CPU 求导对照；另导出 GPU 的几何、排序和图像梯度，在 C++ 中执行同一状态的反向，将前向舍入与损失/反向翻译分开检查；Adan 则额外用同一梯度在 CPU 更新作独立对照。BF16 格式与 PyTorch 的 BF16 转换逐位核对通过。16 项回归测试通过，覆盖连续更新、学习率边界、优化器导出与继续训练、空交点、clamp 零点和饱和区、容量重试、密集排序回退，以及单次等待/52 字节回读。完整误差见 metal-training.json。

逐元素容差为 atol=2e-6、rtol=2e-3；表中超容差数量针对未经中间状态对齐的原始 CPU/Metal 比较，不是将它当作严格逐元素通过。对齐后的 FP32 反向、同像素 MSE 及同梯度 Adan 则分别按其容差检查。

| 图像/模型/状态 | FP32 原始梯度 max abs | FP32 原始梯度相对 L2 | 超逐元素容差数 | 同状态梯度 max abs | 激活 means max abs |
|---|---|---|---|---|---|
| kodim01/cholesky/initial | 2.84e-07 | 2.68e-05 | 0 | 5.82e-10 | 1.19e-07 |
| kodim01/cholesky/trained1000 | 0.000121 | 0.0765 | 7 | 1.91e-06 | 1.19e-07 |
| kodim01/rs/initial | 3.45e-06 | 7.42e-05 | 1 | 5.82e-10 | 1.19e-07 |
| 0801x2/cholesky/initial | 5.65e-06 | 0.00019 | 3 | 4.07e-10 | 1.19e-07 |
| 0801x2/cholesky/trained1000 | 1.71e-06 | 0.00142 | 0 | 1.26e-09 | 1.19e-07 |
| 0801x2/rs/initial | 2.99e-06 | 0.000107 | 1 | 4.07e-10 | 1.19e-07 |

原始梯度列保留 CPU/Metal 分别执行参数变换后的差异，不将分支敏感的少量分量隐藏在均值中。激活及像素累加的末位舍入可在投影、alpha 阈值和 clamp 等分支附近放大；同状态对照用于检查这些分支之后的翻译。同梯度的 Adan 参数更新及四份历史状态均按独立 CPU 参考检查。

```sh
GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests
.venv/bin/python benchmarks/validate_training.py
.venv/bin/python benchmarks/training_suite.py --baseline-root /path/to/e5f80c3-source
.venv/bin/python benchmarks/paired_precision.py
.venv/bin/python benchmarks/compare_training.py
```

原始 JSON、Chrome trace、训练曲线、权重和 PNG 位于 runs/performance/metal-training-safe/。Git 保存源码、回归测试与汇总报告。

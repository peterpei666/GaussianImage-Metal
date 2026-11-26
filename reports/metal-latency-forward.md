# 两种模型的 CPU 参数与提交等待优化

2026-11-22，Apple M4，precise FP32、stable 排序、30,000 Gaussian、50,000 步权重。测量正常 `model()`，返回已经完成的 CPU NCHW Tensor。每帧重新执行投影、分桶、排序和光栅化，CPU 激活结果按参数内容检查后复用。

## 完整前向结果

| 测试范围 | 完整前向 FPS | 论文对应 FPS | 数值比例 |
|---|---:|---:|---:|
| Cholesky，Kodak 全部 24 张的平均图像 FPS | 1681.4 | 2565 | 65.6% |
| Cholesky，Kodak kodim01 | 1720.5 | 2565 | 67.1% |
| Scale-Rotation，Kodak kodim01 | 1746.2 | 2321 | 75.2% |

论文表 3 使用 Kodak、30K Gaussian、50K 步，实验设备为 NVIDIA V100。RS 当前只有已训练的代表图，表中 RS 比例不能作为 Kodak 全集平均值。Cholesky 全集的平均时延倒数为 1677.4 FPS，单图 FPS 范围为 1451.0–1778.3。[论文与表 3](https://arxiv.org/html/2403.08551v5#S4.T3)

本轮开始时的源码快照，两次 Kodak kodim01 对照分别为 Cholesky 1137.1/1138.9 FPS、RS 1121.5/1103.2 FPS。最终单图结果相对这两次基线的合并时延分别提高约 51% 和 57%。这些属于不同时间窗口，保留原始样本供复查。

| DIV2K 图像 | 分辨率 | Cholesky 完整 FPS | RS 完整 FPS |
|---|---|---:|---:|
| 0801x2 | 1020×678 | 1505.4 | 1441.1 |
| 0802x2 | 1020×678 | 1396.4 | — |
| 0803x2 | 1020×768 | 1300.3 | — |

DIV2K 测量的是三张现有 Cholesky 权重和一张现有 RS 权重。其分辨率与 Kodak 不同，未套用表 3 的 Kodak FPS 分母。

## CPU 参数路径

原生 CPU 路径调用当前安装 PyTorch 导出的同一个 `Sleef_tanhf4_u10`。启用前用 FP32 数值探测并比较所有位，包括正负零。符号缺失、架构不符或探测不一致时保留原 PyTorch 路径。Cholesky 偏移和 RS scale 的加法、绝对值使用 NEON。RS sigmoid 保留 PyTorch 实现。

位置、形状、bound、RS rotation 都保留原参数快照，每帧逐字节比较。内容相同时复用 CPU 激活缓冲区，改变时立即重算。该检查能够发现绕过 Tensor 版本计数的 `.data` 和 NumPy 修改。普通上传与共享输入写入会失效相应缓存。GPU 几何和图像不通过这个缓存复用。

独立 CPU 对照在 `_State` 创建结束到进入 native forward 之间取时，每项 500 帧，单线程。它包含参数准备、Tensor/绑定准备，不含 GPU 执行与完成等待。

| 模型 | 旧 PyTorch 共享输入 | 原生运算，每帧重算 | 原生运算，内容检查后复用 |
|---|---:|---:|---:|
| Cholesky | 239.3 µs | 148.2 µs | 17.2 µs |
| RS | 263.0 µs | 192.1 µs | 17.0 µs |

30K 模型的参数快照有效数据约 0.57 MiB。容器容量与模型切换可能额外保留少量空间。已有的空闲图像池上限仍为 8 个 allocation、合计 64 MiB，调用者持有的输出另计。CPU 后备路径、可微前向与训练接口继续可用。广播形状不符合标准逐列 bound 的输入使用原 PyTorch 运算。

## 提交与剩余开销

增加 `wait_mode="spin"`，提交后主动轮询命令完成，最多 2 ms，随后调用完成等待并检查错误。默认仍为 `blocking`。两种模式都保证 GPU 完成后才返回 CPU 图像。

主动等待会明显增加 CPU 占用。独立对照中阻塞等待约使用 118 µs 进程 CPU 时间/帧，主动等待约使用 693–847 µs/帧，后者可能包含驱动线程。主动等待在部分窗口更快，在部分窗口持平或更慢，因此保留显式开关。

最终两种 Kodak 单图的独立生产诊断均值如下。该诊断在普通 FPS 计时结束后采集，边界和插桩开销不同，各项不能与普通 FPS 的时延强行拼接。

| 诊断项 | Cholesky | RS |
|---|---:|---:|
| CPU 激活与内容检查 | 26.4 µs | 30.3 µs |
| 整个 helper 进入至 native forward 前 | 52.1 µs | 57.7 µs |
| 完整 GPU 流水线 | 309.7 µs | 295.4 µs |
| 提交时间点至 GPU 开始 | 101.5 µs | 105.9 µs |
| GPU 结束至完成等待返回 | 120.2 µs | 113.8 µs |
| 编码 | 11.6 µs | 12.6 µs |
| CPU 写入共享输入的复制 | 10.6 µs | 11.3 µs |
| 元数据、坐标和半径复制 | 8.7 µs | 9.1 µs |
| commit 调用 | 2.8 µs | 3.1 µs |

正常完整前向仍为 1 次提交、1 次同步、6 个 dispatch、5 个 barrier，诊断中的稳态新分配为 0。每帧复制 480,012 B 输入和 360,048 B 元数据/几何输出，图像 Tensor 直接持有 Metal Shared allocation。M4 上这些复制属于统一内存中的 CPU memcpy，不能当作独立显卡的 PCIe DMA。

prepared GPU 光栅分别为 6936.7/6692.1 FPS。该路径预先保留投影、排序、参数与覆盖信息，完整前向每帧仍生成这些数据。完整 GPU 执行、约 0.2 ms 的提交和完成通知开销，是当前与 prepared 光栅之间的主要差距。CPU 参数准备已经不再是最大项。

另试验了终端 `MTLSharedEvent`，GPU 信号同步所有先前写入后供 CPU 使用，语义依据 [Apple 同步文档](https://developer.apple.com/documentation/metal/synchronizing-events-between-a-gpu-and-the-cpu)。同进程交替测试 32 个百帧块，平均略快但配对结果方向混合，未观察到稳定优势，本轮未保留这一实验路径。原始实验和复现脚本保存在本轮数据目录。

## 数值与测速验收

- 27 项 Metal/CPU 回归通过，覆盖缓存命中、普通参数修改、NumPy 修改、bound 广播、两种等待方式、输出存储生命周期和训练。
- 全部 24 张已训练 Kodak Cholesky、Kodak RS 代表图、DIV2K 三张 Cholesky及一张 RS，推理与可微前向图像逐位一致。
- 六组真实快照的前向、几何、梯度和权重与旧参考逐位一致。标量 loss 与旧参考最大差异为 2.69e-7，来自此前的归约树调整。
- 四组量化训练、量化前向与解码参考全部逐位一致。

修正了测速的预热顺序。prepared renderer 创建后重新预热完整模型，析构后也先重新预热再取诊断，避免辅助测试占用/归还原生会话造成首帧混入。诊断不进入 FPS 区间。

`--paper` 每轮只用一个外层 wall timer 包住 100 次完整 `model()`，默认测 5 轮。其 p95/p99 是百帧块均值的轮间分位数。原官方实现输出留在 CUDA，计时区间没有显式 CUDA synchronize，当前接口包含逐帧完成等待并返回可直接读取的 CPU 图像。[官方计时位置](https://github.com/Xinjie-Q/GaussianImage/blob/d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1/train.py#L81-L87)

## 统一测速命令

在项目根目录，使用现有两种 Kodak kodim01 30K/50K 权重，统一设置顺序测量。

```sh
.venv/bin/python benchmarks/benchmark_render.py --both --paper --threads 1 \
  --wait-mode spin --breakdown --output runs/performance/dual-render-latest.json
```

读取各模型的 `full_cpu_output`。`--parameter-cache off` 可测每帧重算参数，`--wait-mode blocking` 可对照阻塞等待。JSON 保存代码和权重指纹、原始百帧块、两种模型各自的汇总、CPU/GPU 诊断及设备状态，不把两种模型混成一个平均数。

Cholesky Kodak 全集可去掉 `--both` 并加 `--all`。`--both --all` 需要通过 `--rs-checkpoint-root` 提供包含 kodim01 至 kodim24 的 RS 权重目录，脚本会检查模型类型和输入文件。

两种模型的 DIV2K 0801x2 统一命令为

```sh
.venv/bin/python benchmarks/benchmark_render.py --both --paper --threads 1 \
  --wait-mode spin --breakdown \
  --checkpoint runs/performance/div2k-render-samples/0801x2/gaussian_model.pth.tar \
  --rs-checkpoint runs/performance/dual-forward/div2k-rs50k/gaussian_model.pth.tar \
  --image dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png \
  --output runs/performance/dual-div2k-latest.json
```

[汇总与原始完整前向样本](metal-latency-forward.json) 收录最终结果、消融、CPU 对照和数值验证。完整逐帧辅助计时、源码基线、实验脚本、权重与日志位于 `runs/performance/latency-forward/` 及所引用的权重目录。

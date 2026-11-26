# Cholesky 与 Scale-Rotation 完整前向优化

本轮优先正常 model() 完整前向。FP32 precise、stable ID 顺序、30K Gaussian，输出为已经完成的 CPU NCHW Tensor。两种模型均使用 Kodak kodim01 和 DIV2K 0801x2 的 50,000 步权重。RS 权重本轮单独训练，seed=1。

## 当前结果

基线为本轮开始时的工作区源码快照。两轮交换基线/优化版的执行顺序，每轮每场景测量三个 100 次完整前向的计时块。表中 Cholesky 为两轮合并结果。RS 的最终复核增加了旋转常数折叠，使用五个 100 次计时块，属于后续测量窗口。

| 场景 | 基线完整前向 FPS | 优化后 FPS |
|---|---:|---:|
| Kodak Cholesky | 1087 | 1252 |
| DIV2K Cholesky | 905 | 1075 |
| Kodak RS | 1056 | 1172 |
| DIV2K RS | 614 | 996 |

RS 在旋转常数折叠前的两轮结果为 Kodak 1054 FPS、DIV2K 937 FPS，Kodak 的整体速度持平。最终复核与先前窗口仍存在系统状态差异，表中数值用于本轮观察，复跑会保存所有轮次。

独立生产诊断中，完整 GPU 流水线的均值从 Kodak Cholesky 433→316 µs、Kodak RS 398→325 µs、DIV2K Cholesky 595→401 µs、DIV2K RS 648→440 µs。诊断与普通计时分开，各阶段采用自己的采样边界。

## 改动

- 完整推理直接根据 tile histogram 生成 bins、容量状态和间接调度参数，省去逐 Gaussian 的 scan blocks、scan offsets、scan add 三个 dispatch。普通完整前向从 9 个 dispatch 降至 6 个。
- tile 前缀累加使用 64 位总量，SIMD 内通过高低 16 位分别求和保留溢出检查。容量不足时重试，密集 tile 按需在 CPU 共享几何上生成原顺序的 cumulative，再调用原排序回退。
- RS 接入与 Cholesky 共用的共享输入路径。位置、scale 和 rotation 的原 PyTorch 运算直接写入 Metal Shared buffer。旋转的乘二与乘 π 合并为一个 FP32 常数，利用 sigmoid 输出范围内乘二的精确性减少一遍 Tensor 运算。
- 增加有界共享输出池，最多保留 8 个闲置 allocation，总闲置空间不超过 64 MiB。Tensor 及其切片释放后才允许复用，仍被调用者持有的输出保留独立存储。形状匹配的后续帧可复用已经分配的 Metal buffer。
- 保留 Cholesky 专用 inference 函数名的兼容入口，两种模型正常调用 forward() 均使用统一路径。训练与量化接口继续可用。

内存上限对应空闲输出池。用户主动保留的图像 Tensor、session 资源和 prepared 覆盖缓存另计。Metal device allocated 统计会包含当前保留的设备 allocation。

## 验证

25 项 Metal/CPU 回归通过。加强了两种模型在逐帧修改位置、形状、旋转和颜色后的图像与生命周期验证。六组真实场景旧快照、四组量化链路和全部 24 张已训练 Kodak Cholesky 图像验收通过。RS 两组 50,000 步模型的正常前向、可微前向和缓存重绘逐位一致。

原始数据、训练权重、日志位于 runs/performance/dual-forward/。汇总含两轮原始时延、独立诊断和最终 RS 复核。

[完整汇总 JSON](metal-dual-forward.json)

## 测速

Cholesky Kodak 全集，使用论文式完整前向计时。

```sh
.venv/bin/python benchmarks/benchmark_render.py --all --paper --breakdown \
  --output runs/performance/cholesky-latest.json
```

RS 已训练的 Kodak 代表模型。

```sh
.venv/bin/python benchmarks/benchmark_render.py --paper --breakdown \
  --checkpoint runs/performance/dual-forward/kodak-rs50k/gaussian_model.pth.tar \
  --output runs/performance/rs-latest.json
```

若已有完整 RS Kodak 权重目录，可使用 --all --checkpoint-root 指定包含 kodim01 至 kodim24 子目录的根目录。脚本自动读取 checkpoint 中的模型类型，支持 Cholesky 和 RS。

计时使用单个外层 wall timer 连续运行 100 次完整 model()。论文 CUDA 输出留在 GPU，当前接口返回可读 CPU Tensor，因此保留完成等待。prepared 的两项 FPS 另行保存。配置仍为 FP32 precise，未通过改变数学精度换取速度。

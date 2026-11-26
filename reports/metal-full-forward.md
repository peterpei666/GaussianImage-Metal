# Cholesky 完整前向的额外开销与本轮优化

测量使用 Apple M4、Kodak kodim01、768×512、30K、50,000 步权重、precise FP32。

## 开销定位

优化前的独立诊断窗口中，CPU tanh 约 85 µs，Cholesky 偏移约 70 µs。native 内完整 GPU 流水线约 467 µs，提交到 GPU 开始约 146 µs，GPU 完成到 CPU 返回约 134 µs。输入复制约 21 µs，几何回读约 10 µs，编码约 12 µs。CPU profile 包含同步等待，各项采用各自测量边界。

后续 pass 诊断中，投影与打包约 27 µs，scan 三步约 17 µs，分桶/前缀/scatter/排序约 79 µs，普通光栅约 230 µs。此窗口与前一窗口不同，阶段中位数用于定位工作量。原始计数和各次事件位于 runs/performance/full-forward/breakdown.json。

批量 GPU 光栅复用了投影、排序、连续参数和覆盖掩码，并摊薄提交等待。完整前向还需要逐帧生成这些数据，CPU 参数运算、上传、状态检查及完成唤醒也进入计时。

## 已实现的优化

Cholesky 的 no_grad 前向用原 PyTorch tanh 和 add 直接写入 Metal Shared 输入缓冲区，省去中间结果的重复上传。每帧输入复制从 1,080,012 B 减少到 480,012 B。正常模型调用进入这一分支，参数变动后每帧重新计算完整流水线。训练和可微前向继续走计算图路径。

该分支直接调用 native 公共前向方法，省去无梯度场景的自定义 autograd Function 建图封装。稠密排序回退复用相同的方法，临时排序 Tensor 在 native 调用结束前保留。

同进程 12 组交替测试，每组 50 帧，原路径的组均值中位数为 2.444 ms，新路径为 2.263 ms，耗时降低约 7.4%，FPS 提升约 8.0%。这是本轮环境下的配对结果，原始数据见 runs/performance/full-forward/paired.json。跨进程短测存在相反方向的波动，也保存在同目录中，不能据此承诺清理后台后的固定 FPS。

曾试验 GPU tanh 与投影融合，但三组真实权重出现约 0.005–0.009 的最大像素差，已移除该试验。当前使用原 PyTorch 运算并通过精确图像验收。

25 项回归通过。新的共享输入路径已检查全部 24 张 Kodak 已训练模型，推理、可微前向和缓存重绘图像均逐位一致。

## 与论文对齐的计时

官方 train.py 用一个外层 wall timer 测 100 次完整 model()，输出留在 CUDA，计时区间没有显式 CUDA synchronize。新 --paper 参数沿用 100 次完整调用的外层计时方式，并保留最后一次输出至计时结束。每轮统计的是 100 帧平均延迟，p95/p99 对应轮间块均值。

当前公共模型接口返回已经完成的 CPU Tensor，状态检查、稠密回退和 CPU 读取依赖完成通知。Metal Shared 统一内存减少了数据复制，完成同步仍有成本。M4 与 V100 的 GPU、驱动和提交机制也不同。这些差异需与 FPS 一同报告。

```sh
.venv/bin/python benchmarks/benchmark_render.py --all --paper --breakdown
```

普通计时结束后，--breakdown 独立采集生产路径 CPU/native 诊断和 GPU pass 时间戳。诊断范围不进入普通 FPS。结果默认写入 runs/performance/render-benchmark.json，使用 --output 可指定其他文件并保留旧结果。

[官方计时代码](https://github.com/Xinjie-Q/GaussianImage/blob/d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1/train.py#L81-L87)

# 提交和完成通知还能降多少

2026-11-23，Apple M4，Cholesky 与 Scale-Rotation，30K Gaussian、50K 步权重，precise FP32、stable 排序。

此前约 220 µs 指提交时间点到 GPU 开始，以及 GPU 结束到 CPU 等待返回这两段之和。`commit` 调用本身通常只有几微秒。维持逐帧返回可读 CPU Tensor 的接口时，本轮没有找到能稳定大幅降低这两段等待的方法。

已落地两个改动：把独立的分桶计数清零 blit 融合进投影，以及新增完整 GPU 流水线的批次测速。前者改善正常 `model()`；后者验证减少同步次数能获得多少吞吐，分别统计。

## 普通完整前向

先前 `ResidentCommands` 在 compute encoder 之前，还会创建一个 blit encoder，清空 TileCounts。此前 encoder 计数只统计 compute encoder，没有把这个 blit 算进去。

现在投影 dispatch 中的线程同时清零 TileCounts，后续 dispatch 的缓冲区屏障保证清零先于 histogram 的 atomic add。投影线程数取 Gaussian 数量和 tile 数量的较大值，覆盖小点数、大图像的边界。正常前向仍为 6 个 dispatch、1 次提交、1 次同步，清零 blit 已移除。训练原有的清零路径继续保留。

同进程编译两种路径、交替顺序测试，每种模型 16 对，每个计时块 100 次完整 `model()`，两种路径均逐位验收。

| 模型 | 独立清零平均时延 | 融合清零平均时延 | 平均节省 | 改善的配对数 |
|---|---:|---:|---:|---:|
| Cholesky | 664.4 µs | 644.8 µs | 19.6 µs | 12/16 |
| RS | 673.5 µs | 637.2 µs | 36.3 µs | 13/16 |

独立诊断中 GPU 流水线平均约减少 30–31 µs。提交和通知的诊断值在 Cholesky 为 230→222 µs，RS 为 263→283 µs，没有显示两种模型共同、稳定的大幅降低。因此不能把整个前向的改善归功于降低驱动往返延迟。

另一个五轮统一入口复测窗口中，正常完整前向为 Cholesky 1599 FPS、RS 1697 FPS；此前基线窗口为 1697/1474 FPS。跨窗口结果方向不一致，优化判断以同进程配对实验和数值验证为依据，原始样本全部保存。

## 减少同步次数的实测

增加 `MetalRenderer.benchmark_full()`。它在每一帧重新执行投影、打包、分桶、前缀、scatter、排序与光栅，最终统一提交和等待。每帧 6 个 dispatch，一百帧为 600 个 dispatch，仍只有一次提交和同步。已准备的 GPU 几何与覆盖缓存不参与这条完整 GPU 路径。

CPU 参数在 renderer 构造时快照，批内不接收逐帧参数修改，图像在同一输出缓冲区覆盖，`readback()` 只返回最后一帧。它测量完整 GPU 流水线吞吐，不包含每帧 CPU 参数准备，不作为正常 `model()` 的 FPS。

Kodak kodim01 的最终统一入口结果如下，吞吐使用包含编码、提交、等待和状态检查的批次 wall time。

| 每批帧数 | Cholesky 提交/通知均摊 | RS 提交/通知均摊 | Cholesky 批次吞吐 | RS 批次吞吐 |
|---:|---:|---:|---:|---:|
| 1 | 227.6 µs/帧 | 225.1 µs/帧 | 1858 FPS | 1893 FPS |
| 4 | 58.0 µs/帧 | 85.3 µs/帧 | 2711 FPS | 2524 FPS |
| 16 | 22.3 µs/帧 | 19.1 µs/帧 | 2629 FPS | 2771 FPS |
| 100 | 4.7 µs/帧 | 3.5 µs/帧 | 2588 FPS | 2735 FPS |

这降低的是每帧均摊开销。批内图像需要等到批末才能从 CPU 读取，单帧等待时间没有变成 3–5 µs。大批次也不保证总吞吐单调提高。

DIV2K 0801x2、1020×678 的一百帧完整 GPU 批次分别为 Cholesky 2310 FPS、RS 2496 FPS，提交/通知分别均摊为 3.20/3.38 µs/帧。两种模型和所有批次的最后一帧均与普通前向逐位一致。

批次路径保留 GPU 完成等待、错误检查与容量检查。需要 CPU 密集排序回退的场景会明确拒绝 GPU 批次测速，普通 `model()` 仍支持该回退。

## 其他试验

- 提前 `enqueue`、不保留资源引用、提高当前线程 QoS，在真实完整前向交替测试中没有稳定降低提交和通知延迟，本轮未保留这些策略。
- 另做了独立的 Metal 4、完成回调和 SharedEvent 微基准。共享事件可更早告知 GPU 工作到达信号点，但新增同步也有成本，错误反馈和时间戳的可用时间还需另行处理。未将微基准信号时间作为保持现有接口语义的净收益，也未迁移完整渲染器到 Metal 4。
- [Apple 命令缓冲区建议](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/CommandBuffers.html)同样指出频繁提交和 CPU/GPU 同步可能造成停顿；[Metal 4 API 文档](https://developer.apple.com/documentation/metal/understanding-the-metal-4-core-api)说明其队列、allocator 与 residency 的变化。这些机制不能直接视作能消除本机全部驱动延迟的保证。

## 验证与复跑

28 项回归通过，增加了完整 GPU 批次的逐位图像、每帧 dispatch 数、单次同步、空场景、密集回退拒绝和 tile 数大于 Gaussian 数的检查。全部 24 张已训练 Kodak Cholesky、Kodak 两种模型、DIV2K 两种模型的完整前向验收通过。六组旧快照的前向、几何、梯度与权重逐位一致，已有的标量 loss 归约差异仍在 2.69e-7 以内。

统一命令同时保留普通完整前向与额外的批次曲线。

```sh
.venv/bin/python benchmarks/benchmark_render.py --both --paper --threads 1 \
  --wait-mode spin --breakdown --full-gpu-batch \
  --output runs/performance/dual-submit-latest.json
```

`full_cpu_output` 仍是正常同步模型。`full_gpu_batches` 是固定 CPU 参数的完整 GPU 批次，`prepared_gpu_batch` 是复用几何的光栅吞吐。三个口径分别保存。

[汇总与原始数据](metal-submission-latency.json) 包含配对时延、提交策略试验、最终单图与 DIV2K 批次、全集验收及回归日志。原始文件、基线和配对实验源码快照位于 `runs/performance/submission-latency/`。试验脚本使用同目录各自的源码快照，不修改当前生产代码。

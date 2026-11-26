# Kodak 30K 前向渲染优化

Apple M4，Cholesky、30,000 个 Gaussian、FP32 precise、stable ID 排序。默认脚本读取论文设置训练 50,000 步的 Kodak 权重。kodim01 为 768×512，PSNR 34.445592 dB。

## 当前实测

下表来自最终保守掩码版本的复核，完整前向和 CPU 图像输出各计时 200 次。GPU 路径每批绘制 100 帧，共 8 批。FPS 使用总帧数除以总耗时，JSON 同时保存中位数对应的 FPS。

| 路径 | 均值 ms/帧 | FPS |
|---|---:|---:|
| 完整 model()，返回 CPU 图像 | 1.7633 | 567.1 |
| 复用 GPU 预处理，返回 CPU 图像 | 0.9020 | 1108.7 |
| 复用 GPU 预处理，批量 GPU 绘制 | 0.2201 | 4542.9 |

较早的 160 帧短测窗口中，完整前向为 1102.6 FPS，复用预处理并输出 CPU 图像为 1866.9 FPS，批量 GPU 绘制为 6326.5 FPS。交付脚本供清理后台后正式复测。

## 代码改动

1. 完整推理直接把已经完成的 Metal Shared image allocation 交给 CPU Tensor，减少每帧 4.5 MiB 图像 memcpy。Tensor 的 buffer 和 finalizer 共同持有 allocation，切片继续持有存储，后续 frame 分配独立图像。native 完成等待后才暴露指针。公开输出为连续 NCHW、float32 CPU Tensor。
2. 推理把 2D 投影与参数打包融合成一个 dispatch，复用 CPU/Metal 共用的投影函数和原 FP32 运算顺序，完整前向由 10 个 dispatch 降到 9 个。
3. ResidentSession 缓存本 session 使用的 pipeline，减少字典键构造和全局锁访问。
4. 纯图像内核省去无用的最终 Gaussian 索引寄存器。需要索引的 BF16 和诊断路径使用带索引输出的内核。
5. MetalRenderer 在构造时把 tile/Gaussian 参数连续排放，并缓存每个 2×2 像素组的候选 Gaussian 位图。保守 sigma=6 界及消去误差余量保留边缘候选，每帧按原顺序重新计算 exp、颜色加权与累加。

本次 kodim01 的 prepared Metal 资源为 17.35 MiB。额外缓存包含每 tile 2 KiB 位图和每交点 48 B 参数。准备耗时单独记录在 prepared_setup_ms，首次准备也可能包含 pipeline 编译。

完整前向逐帧执行 CPU 参数激活、上传、投影、分桶排序、光栅和完成等待。prepared_cpu_output 每帧完成 GPU 绘制后复制出独立 CPU 图像。prepared_gpu_batch 按一批帧的 GPU 起止时间计算吞吐。

## 精度验证

- 25 项 Metal/CPU 回归通过，包括新输出在 session 复用、Tensor 切片和释放后的生命周期检查。
- 六组 Kodak/DIV2K 初始和已训练权重与旧快照对照，图像、梯度和优化器状态继续逐位一致。标量 loss 沿用上一轮归约树变更的舍入差异。
- 四组量化训练、无熵解码和 Cholesky 熵解码图像对照通过。
- 全部 24 张已训练 Kodak 30K 模型均检查了推理和 autograd-compatible 前向逐位一致，并检查实际使用覆盖缓存重新绘制后的图像逐位一致。全集最终检查采用极少计时样本，用于功能验收。

## 运行

[测速脚本](../benchmarks/benchmark_render.py) 默认测 kodim01。

```sh
.venv/bin/python benchmarks/benchmark_render.py
```

清理后台后测量全部 24 张图。

```sh
.venv/bin/python benchmarks/benchmark_render.py --all
```

默认预热 100 次，5 轮，每轮完整渲染 200 帧，prepared GPU 每轮 10 批×100 帧。输出 runs/performance/render-benchmark.json。结果包含逐图/逐轮原始时延、mean/median/p95/p99、权重和代码指纹、GPU 名称、温度状态、准备耗时、资源用量和独立的生产路径诊断。全集同时报告逐图 FPS 的算术平均及平均时延的倒数。

可用 --checkpoint、--image、--rounds、--repeats、--warmup、--batch、--batches、--threads 和 --output 调整运行。编译、载入权重、图像一致性验证和预热位于计时之外。

## 原始记录

- [最终单图复核](../runs/performance/render-forward/final-conservative.json)
- [较快短测窗口](../runs/performance/render-forward/image-only.json)
- [24 张 30K 模型图像验收](../runs/performance/render-forward/kodak24-final-validation.json)
- [六组数值对照](../runs/performance/render-forward/numeric.json)
- [量化链路对照](../runs/performance/render-forward/codec.json)

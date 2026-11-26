# 论文计时范围与 DIV2K 三图渲染实测

论文表 3 的 Kodak 30K Cholesky 为 V100 上 2,565 FPS。官方 train.py 在 no_grad 下调用完整 model() 100 次，用 wall time 计算平均每帧耗时，再对逐图 FPS 取算术平均。forward 包含参数变换、投影、光栅前的分桶排序、光栅、clamp 和 NCHW 整理。输出留在 CUDA，计时区间没有显式 torch.cuda.synchronize()。

因此，本项目应使用 full_cpu_output 对照论文的完整前向范围。该路径逐帧等待完成并返回 CPU 图像。prepared_cpu_output 和 prepared_gpu_batch 复用了预处理，计时边界更窄。

[论文表 3](https://arxiv.org/html/2403.08551v5#S4.T3) · [官方计时](https://github.com/Xinjie-Q/GaussianImage/blob/d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1/train.py#L81-L87) · [官方 forward](https://github.com/Xinjie-Q/GaussianImage/blob/d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1/gaussianimage_cholesky.py#L67-L73)

用户本次 Kodak 全集输出保存于 runs/performance/render-benchmark.json，完整前向逐图 FPS 均值为 1,185，逐图范围约 1,150–1,212。复用预处理并返回 CPU 图像的逐图 FPS 均值约 1,950，批量 GPU 绘制约 6,715 FPS。设备为 Apple M4。

DIV2K 使用官方 bicubic ×2 验证图像。三张图各自从 seed=1 训练 Cholesky 30K、50,000 步、L2/Adan、FP32 precise。测速默认预热 100 次，5 轮×200 帧，GPU 每轮 10 批×100 帧。均值 FPS 如下。

| 图像 | 分辨率 | PSNR dB | 完整前向 FPS | 复用预处理并输出 CPU 图像 FPS | 批量 GPU FPS |
|---|---|---:|---:|---:|---:|
| 0801x2 | 1020×678 | 33.108 | 706.3 | 1200.0 | 4152.7 |
| 0802x2 | 1020×678 | 37.942 | 680.9 | 1177.3 | 4090.0 |
| 0803x2 | 1020×768 | 43.007 | 609.1 | 955.3 | 3345.9 |

三张图均通过正常前向、推理和实际缓存重绘的逐位一致性检查。这是三张图的抽样结果。训练权重、图像和原始计时位于 runs/performance/div2k-render-samples/，汇总保存在[JSON](metal-div2k-render.json)。

重新测量 0801，0802/0803 可替换同名路径。

```sh
.venv/bin/python benchmarks/benchmark_render.py \
  --image dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png \
  --checkpoint runs/performance/div2k-render-samples/0801x2/gaussian_model.pth.tar \
  --output runs/performance/div2k-render-samples/0801x2-benchmark.json
```

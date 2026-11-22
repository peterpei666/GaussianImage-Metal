# 论文表 3 设置：两张代表图完整训练

基于提交 4ee3ed3，Apple M4，FP32 precise/stable。每图 30000 Gaussian，Cholesky、L2、Adan，50000 步，lr=0.001，每 20000 步减半，seed=1。Kodak 使用 kodim01；DIV2K 使用官方 bicubic ×2 的 0801x2。

## 设置核对

论文没有统一使用一个 Gaussian 数。表 3 明确为 30000 点、50000 步；上游 train.py 的 num_points 默认值为 50000。本轮对齐表 3，不能与主表不同参数预算混比。

来源：[论文表 3 与实验设置](https://arxiv.org/html/2403.08551v5#S4.T3)、[上游 train.py](https://github.com/Xinjie-Q/GaussianImage/blob/main/train.py)。

## 计时范围

训练：编译预热使用丢弃的模型，随后重新初始化正式模型。只计 50000 次 trainer.step()，包含前后向、损失、Adan、调度和每步完成等待；排除读图、初始化/上传目标、编译、末尾权重导出、质量评估、写盘。上游同样将计时放在训练循环外侧。Python 循环/进度显示细节仍不完全相同，不能作为逐周期严格等价测速。

渲染：按上游方式对完整 model() 前向取 100 次平均，排除读写盘及质量评估。当前完整前向会回读 CPU 图像，上游 CUDA 保留 GPU 图像；额外 GPU 栅格吞吐又排除了预处理，因此两项均不能宣称与论文 FPS 完全同口径。上游循环中未显式 CUDA synchronize，其计时同步行为也应在真实 CUDA 环境核验。

| 图像 | PSNR dB | MS-SSIM | 训练循环 s | 完整前向 FPS | GPU 栅格 FPS |
|---|---|---|---|---|---|
| kodak | 34.445592 | 0.995191 | 122.951 | 606.4 | 1549.7 |
| div2k | 33.107851 | 0.993405 | 142.666 | 483.7 | 1328.0 |

## 与原文的关系

论文表 3 的 Kodak 全集均值为 PSNR 38.57 dB、MS-SSIM 0.9961、训练 91.06 s、2565 FPS。单张 kodim01 相对这个均值低 4.124 dB；完整前向 FPS 为其 23.6%，GPU 栅格为其 60.4%。这些仅是数值参照：图像样本、设备和图像驻留位置不同，不能视为算法复现率。

论文表 5 的 DIV2K Cholesky 全集均值为 34.51 dB / 0.9924；本次 0801x2 的 PSNR 低于均值而 MS-SSIM 高于均值，说明单图与全集不能直接判定等价质量。PSNR 是对数指标，不计算“PSNR 百分比”。

两次独立完整训练的图像质量一致。此前 runs/paper-pair 的时间包含初始化/退出同步，仅作预跑保留；正式数值来自 runs/paper-pair-aligned。尚未运行完整 24+100 张，不作全数据集复现结论。

复跑：`OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 .venv/bin/python benchmarks/paper_pair.py quality --output runs/paper-pair-aligned/results.json`。权重与重建图位于该目录。

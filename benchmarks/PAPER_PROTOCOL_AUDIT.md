# 论文协议核对

[性能比较边界](PAPER_COMPARISON_LIMITS.md) 单独说明哪些指标可能因口径误用显得过于乐观，以及训练循环、权重导出和权重可用总耗时的区别。

本套实验具体对应论文表 3 的 Cholesky/RS 比较，以及补充表 5 中加 0.5 的两种模型。表 5 明确使用 Kodak 与 DIV2K、30K 点和 50K 步。此前把 DIV2K 30K 称为自行扩展不准确，现已纠正。未声称覆盖表 1、量化压缩实验或不加 0.5 的消融行。

核对来源为[论文及补充材料](https://arxiv.org/html/2403.08551v5)和官方提交 `d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1`。官方文件、许可证和 SHA256 保存于 `paper_reference/`。

| 项目 | 已锁定的设置 |
|---|---|
| Kodak | kodim01–24，RGB PNG，原始 768×512 或旋转尺寸 |
| DIV2K | 验证集 0801–0900，RGB PNG，官方 bicubic ×2 图像 |
| 模型 | Cholesky、Scale-Rotation；累计相加，合并颜色/opacity |
| 点数/步数 | 30,000 / 50,000 |
| 损失 | L2 |
| 优化器 | Adan，lr=0.001，betas=(0.98,0.92,0.99)，eps=1e-8，weight_decay=0，no_prox=False，max_grad_norm=0 |
| 学习率 | StepLR，每 20,000 步 ×0.5 |
| 初始化 | 官方均匀分布与 atanh 位置初始化；协方差对角/scale 加 0.5 |
| 随机数 | 每个数据集/模型 seed=1 一次，之后逐图连续，已核对构造器 RNG 消耗 |
| 质量 | 重建后的 PSNR、MS-SSIM，data_range=1 |
| 输入布局 | 与官方 ToTensor 一致的 FP32、连续 NCHW，8 位通道值除以 255 |
| 论文前向计时顺序 | 训练后一次质量评估，再用 time.time 包住连续 100 次普通 model()；无额外预热或批处理 |
| 全集统计 | 每张图 FPS 的算术平均，另记平均时延倒数 |

`paper_timing` 是上述百次计时；额外预热、多轮时延分布、分阶段计数器、完整 GPU 批次及内存查询不进入此区间。汇总 FPS 已改用 `paper_timing`，不使用附加诊断的五轮结果。

## 无法声称完全相同的部分

- 论文为 NVIDIA V100/CUDA，本机为 Apple M4/Metal。
- 官方返回 CUDA Tensor，计时循环没有显式 CUDA synchronize；本机接口逐帧等待并返回可读 CPU Tensor。
- 本机采用优化过的融合 Metal 训练器和 CPU 激活复用。官方 tqdm 每 10 步更新、逐步 PSNR/步数列表和训练计时边界已复刻；内核执行和参数导出仍属于不同后端实现，不能当作同一执行程序的硬件比较。
- 论文 GPU Mem、Metal 已分配量和进程 RSS 不是同一个统计口径。
- 论文没有给出足以锁定整个运行环境的全部软件/驱动细节；不能从未披露的信息承诺逐位复现论文数字。

结果永久保留 `strict_reproduction=false`，并逐项记录差异；不能仅因训练为 50K 就标成严格复现。需要连硬件、CUDA 输出及执行路径也相同，必须在 V100 上使用固定版本官方 CUDA 实现，当前 Metal 脚本无法满足这一字面要求。

## 正式测量与诊断隔离

全部 248 个正式测量先完成，然后才启动独立的诊断进程。正式进程只训练实际模型，质量评估后连续测 100 次完整前向，保存 checkpoint 后记录整体内存并退出；没有诊断克隆、prepared renderer 或批次测试。训练计时和百次前向内部不调用 Python 内存查询、不启用 GPU counter 采样。Metal 高水位沿用后端固有资源统计点的轻量记账，不能当作零开销的硬件瞬时峰值计量。

正式内存取自 `measurement.json.overall_memory`，诊断内存只留在 `diagnostics` 中，不进入 CSV/汇总峰值。诊断校验 checkpoint 和正式结果文件的 SHA256 未变化。断点续跑可跳过已完成正式测量，不为补做诊断而重测 FPS。

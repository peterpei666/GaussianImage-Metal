# 两个数据集、两种模型的完整测试

当前全主线选项入口为 `./benchmarks/run_mainline_paper.sh`，默认 20 个配置只覆盖有原文速度参照的预算：70K Cholesky 的 Kodak/DIV2K 和 30K Cholesky/RS 的 Kodak，排除仅有质量数据的 DIV2K 30K，说明见项目 README。下文保留较早的产品入口和底层单配置工具；旧产品入口仅对附加选项抽取四个场景。所有主线现已恢复首 256 交点语义。

最终产品与论文性能对照使用新的统一入口。

```sh
./benchmarks/run_paper_comparison.sh
```

默认输出 runs/paper-products-20261126。入口覆盖 30K Cholesky/RS 的 248 个场景、70K Cholesky 的 124 个场景，QAT 与量化 codec 已从统一入口移除，不再运行它们的 4K/8K 拟合和量化微调。14 个数值或执行选项各选 Kodak/DIV2K 第一张、两种模型，共 56 个补充场景，也运行 50K 步。输入 SHA256、代码指纹、软件版本与设置写入各级 manifest，重复命令可续跑。编码进度同时实时显示在终端并保留在各 worker 日志中，包含轮次、速度和预计剩余时间。

主表的 70K 预算由 560K 标量参数除以每 Gaussian 8 个参数得到。该预算记录在产品 manifest。当前流程不再生成论文表 2、4 的量化压缩对照。

comparison.json 按同点数、同数据集、同模型匹配论文行，输出 FPS 达到原文的百分比、训练速度倍数及 PSNR/MS-SSIM 差值。30K DIV2K 的表 5 只提供质量，保留其质量对照。子集或短跑不生成全集性能比例。

全量前可用 --dry-run 检查计划，--smoke 做 16 步短跑并标记为短跑，--paths current 可只保留当前执行路径。正式默认运行未量化表示任务及上述补充路径，最后追加原始 24MP 大图测试。`--skip-big-images` 可跳过大图阶段，`--big-images /path/to/images` 可指定其他图片目录。各子运行的 summary.json/summary.csv 和逐算子数据保留原始结果。全量涉及数百个 50K 训练阶段，耗时会明显增加。

[逐项协议核对与不可消除的差异](PAPER_PROTOCOL_AUDIT.md) 明确区分实验参数对齐与完全相同的 CUDA/V100 运行环境；当前 Metal 实验不标为严格复现。

在项目根目录启动，覆盖 Kodak 24 张和 DIV2K 验证集 bicubic ×2 的 100 张，每张分别训练 Cholesky 和 RS，共 248 个场景。先运行全部 248 个正式测量进程，完成后才运行 248 个独立诊断进程；两阶段顺序执行，不并发。

2026-11-26 优化版入口包含 50K 训练、逐帧同步渲染、1/4/16/100 帧 GPU 批次、逐算子诊断和 roofline，训练批次为 8。

```sh
./benchmarks/run_full_benchmark.sh
```

默认写入 runs/full50k-kodak-div2k-20261126，再次执行同一命令可续跑已完成的场景。运行期间使用 caffeinate -i 防止空闲休眠。加 --dry-run 检查完整计划，加 --output 可更换目录。代码或运行环境改变后使用新目录。

默认训练使用 FP32、精确指数和扩大的紧凑归约。推理使用快速指数、FMA 和无序累加；全部主线模式均保留首 256 个交点及密集 CPU 兼容排序。指数、归约、排序和 FMA 设置单独写入 manifest 与 checkpoint 配置。

```sh
.venv/bin/python benchmarks/paper_full_suite.py \
  --output runs/paper-tables3-5-30k-isolated
```

仅检查数据、尺寸、指纹和运行计划，不训练也不测速：

```sh
.venv/bin/python benchmarks/paper_full_suite.py --dry-run
```

对应[论文表 3 与补充表 5](https://arxiv.org/html/2403.08551v5#S4.T3)的默认模型行（加 0.5）：30,000 Gaussian、50,000 步、L2、Adan，betas=(0.98,0.92,0.99)、eps=1e-8、weight_decay=0、lr=0.001，每 20,000 步减半。表 5 明确覆盖两个数据集及两种模型，因此 DIV2K 30K 有对应实验。不是表 1 或图像压缩表的复现，也不运行表 5 的“不加 0.5”消融行。

官方源码固定到 `d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1`，文件及许可证在 `benchmarks/paper_reference/`，运行前检查 SHA256。CPU 参数按官方构造器初始化；seed=1 在每个数据集/模型开始时设置一次，逐图连续消耗随机数。独立 worker 通过推进前序构造器随机数保持相同初始化序列。正式进程只构造实际训练模型，不用假模型或诊断克隆暖机。不是逐图重新 seed=1。

默认从头训练全部场景，不自动混用其他实验目录权重。正式测量完成后写入 `measurement.json`，该场景可跳过训练和正式计时；诊断失败后续跑只重做缺失诊断。中断中的正式训练场景从头训练。代码、参数、软件版本或图像指纹改变时需要新的输出目录。

## 耗时和质量

- 训练循环按固定版本官方脚本使用 time.time 计时，包含训练调用、逐步 PSNR/步数列表维护和每 10 步的进度更新，同时另记各 5K 区间耗时。构造、权重导出、checkpoint 和历史文件保存不进入训练计时。Metal 首次使用成本可能反映在首步内。
- 另记 `training.export_seconds` 和 `training.fit_ready_seconds`：后者从实际模型构造开始，到训练结束并将权重/优化器状态导出为可用 CPU 模型，覆盖必要的 Metal 导出成本，不含数据加载及磁盘保存。CSV 分列 `training_seconds`（仅 loop）、`training_ready_seconds` 和 `training_export_seconds`，不能把 loop 当成端到端耗时。
- 训练阶段的 production 诊断和逐 pass GPU 时间戳，覆盖参数激活、投影、分桶、排序、光栅、图像梯度、反传、归约和 Adan 更新。使用训练完成后的独立克隆，不改变验收权重。
- `paper_timing` 按官方 train.py 顺序：训练、一次质量评估、`time.time()` 外层计时器包住连续 100 次完整 `model()`；不额外预热、不批处理。汇总 FPS 使用该字段。
- 当前正常推理会逐字节检查参数并复用未变化的 CPU 激活结果。这是固定权重推理下的真实优化，成本在计时内；每帧仍重算 GPU 投影、分桶、排序与光栅。它不能描述为“CPU 参数激活也每帧等量重算”。
- `render` 是另外的辅助诊断，预热 100 次、5 轮 × 100 次，并记录 CPU 参数准备、复制、编码、提交、GPU 执行、完成等待及 GPU pass 时间戳。辅助诊断不进入 `paper_timing`。
- PSNR、MS-SSIM；推理与可微前向按 atol=2e-6、rtol=2e-5 验收，并记录最大绝对差、RMS 和 8 位 RGB 差异通道数。
- prepared 光栅吞吐单独记录。加 `--full-gpu-batch` 时另记完整 GPU 批次曲线，CPU 参数固定、只保留最后一帧，不能当作同步 `model()` FPS。密集场景复用构造时准备的精确 CPU 兼容排列，以 `dense_sort_replay=true` 标明，准备过程不计入批次吞吐。

**这仍不能称为完全相同的运行环境或严格数值/速度复现。** 论文使用 V100/CUDA，当前是 M4/Metal。普通前向保留逐帧完成等待和 CPU 图像输出，官方返回 CUDA 图像且计时区间无显式同步。融合训练器和 CPU 激活复用属于当前优化实现。这些写入结果，`strict_reproduction=false`，不会把设置对齐标为整体严格复现。`spin` 会增加 CPU 使用，可改为 `--wait-mode blocking`，两种模式都写入运行配置。

## 内存统计

每个场景的正式测量和诊断分别启动新进程，避免其他图像或诊断的高水位污染。正式进程在记录整体内存后退出，随后才允许启动诊断。

- `process_lifetime_peak_rss_bytes`：macOS 内核统计的工作进程截至查询时累计峰值 RSS，单位字节。正式进程包含 Python、PyTorch、启动/JIT、实际模型、输入输出、训练历史、质量评估、100 次前向与正常 checkpoint 保存，不包含诊断。它不是各阶段独立的 RSS 峰值，也不是 phys_footprint。
- `metal_current_bytes`：Metal device 当前已分配量，包含缓存。
- `metal_observed_peak_bytes`：上次 reset 后在 resident dispatch 资源统计点及查询时观察到的最大 Metal 已分配量。正式进程只在开始时 reset 一次，保留全程高水位；诊断进程可按辅助阶段独立 reset。它不是驱动不可见的精确瞬时峰值，也不是 CUDA allocator 指标。

`measurement.json` 的 `overall_memory` 是汇总唯一的整体内存来源，覆盖正式进程的正常工作。`paper_workload_memory` 另记 checkpoint I/O 前的快照。正式进程没有诊断克隆、prepared renderer、批次测试或计数器采样。

诊断进程内存只存于 `diagnostic.json` / `result.json.diagnostics`，无论多高都不进入汇总峰值。RSS 无法重置的问题通过进程隔离解决，不靠“清空缓存”伪装。M4 统一内存的 RSS 与 Metal 统计不能相加。控制器不在工作进程 RSS 中；没有后台内存轮询线程。

## 输出与复跑

`manifest.json` 保存全量输入 SHA256、代码指纹、软件版本、设置与范围。每个 `数据集/模型/图像/` 下有 `measure.log`、`diagnose.log`、checkpoint、训练历史、`measurement.json`、`diagnostic.json` 和合并的 `result.json`。诊断前后校验正式测量文件与 checkpoint 的 SHA256，记录不同的 PID 和进程起止时刻。

`summary.json`、`summary.csv` 随场景完成更新，质量、FPS、训练时间和整体内存均只取正式测量。`measurements_complete` 与 `diagnostics_complete` 分开标记，二者完成后 `complete=true`。原始分阶段诊断保留在独立诊断结果中。

完整结果应有 Kodak 每模型 24 张、DIV2K 每模型 100 张。`--limit 1 --iterations 2 --rounds 1 --warmup 2 --batches 1` 可做快速冒烟；子集和非 50K 训练会明确标记，不能作为全集论文结果。


## 最后的原始分辨率大图阶段

统一产品入口最后调用 `benchmarks/big_images.py`，默认读取 `dataset/big_images` 的 11 张 24MP JPEG。50K/100K/200K Gaussian 各训练 20K 步，每 2K 步保存完整模型、全尺寸 PNG、PSNR/MS-SSIM、渲染 FPS、耗时与内存，共 33 组、330 次快照。它是额外的扩展性实验，独立于前面的论文比例比较。自动选择路径会参考前面已完成的 50K 数值选项对照。说明与单独入口见 [BIG_IMAGES.md](BIG_IMAGES.md)。`--smoke` 的大图阶段保留第一张原尺寸图片，使用 64 Gaussian、2 步和两个快照，验证 I/O 与全分辨率指标。

# Final benchmark / 最终测速

[`run.py`](run.py) is the only benchmark executable on main. It handles planning,
serial training, checkpoint reuse for inference, validated resume, integrity auditing,
and JSON/CSV/Markdown export. Run it from the repository root with the installed
Python environment. It requires macOS/Metal for measurements; planning and reporting
perform no GPU work.

主线只保留 `run.py` 一个测速脚本，覆盖计划、串行训练、同权重推理、续跑校验、完整性审计和报告导出。
测速需要 macOS/Metal；计划检查和已有结果审计不使用 GPU。

```sh
# Validate inputs and inspect the complete plan; create no output files
python benchmarks/run.py --dry-run

# Functional check: first image per group, 16 training steps
python benchmarks/run.py --smoke --profiles current fast-combined --output runs/benchmark-smoke

# Full final scope: 15 profiles, 2,580 fits, 129M steps, 1,032 reused-weight inference measurements
python benchmarks/run.py --output runs/paper-benchmark

# A smaller selection; the same command resumes completed images after interruption
python benchmarks/run.py --profiles current fast-combined --tables table3 --output runs/kodak-30k

# Audit and export an existing new-protocol run without training
python benchmarks/run.py --report-only --output runs/paper-benchmark

# Audit the original completed run against its archived source; export derived reports separately
python benchmarks/run.py --report-only --output runs/paper-mainline-options-20261127 \
  --report-dir runs/paper-mainline-options-20261127/reviewed-report
```

## Scope / 测试范围

- Table 1: Kodak-24 and DIV2K validation bicubic X2-100, Cholesky 70K.
- Table 3: Kodak-24, Cholesky and RS 30K.
- Every formal fit: 50,000 steps, L2, Adan, lr=0.001 halved every 20K steps.
  Each dataset/model restarts seed=1 and consumes the upstream continuous constructor RNG stream.
- Fifteen training profiles: `current`, `single-step`, `batch-4`, `batch-8`,
  `stable-reduction`, `training-fast-exp`, `raster-fast`, `full-fast`,
  `unordered-training`, `fast-combined`, `bf16`, `legacy-raster`, `ellipse-only`,
  `subgroup16-only`, `ballot-only`.
- Checkpoints from selected `current` / `fast-combined` profiles are reused, each with
  fast/unordered, fast/stable and precise/stable inference. No extra fitting is performed.
  Evaluation order rotates by image index. Other profiles do not duplicate these evaluations.
- No autograd/cache-off/spin-wait control runs, auxiliary profilers, QAT/codec,
  historical 24MP extensions, or DIV2K 30K rows without published speed references.

正式范围与已完成的最终测量一致，排除后来取消的控制组、诊断和额外实验。
`--smoke` 或 `--limit N` 的子集结果不生成论文速度比；每组图像数量由实际计划确定。

Dataset paths default to `dataset/kodak/kodim01.png`–`kodim24.png` and
`dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png`–`0900x2.png`.
Use `--kodak` / `--div2k` for other locations. Full runs require all original RGB PNGs
and validate dimensions and hashes. Subset runs need only the selected leading files.
Dataset files and weights are not bundled.

## Resume and reports / 续跑与报告

`benchmark_manifest.json` binds a new run to its source, runtime, inputs and settings.
Completed per-image results are reused only after identity and checkpoint SHA-256 checks.
An interrupted image without a completed measurement restarts that image; optimizer state
is not restored mid-image. One output-directory lock prevents two runners writing the same run.
Training and inference workers run serially in separate processes. All training completes
before reused-weight inference begins. Changed settings require a fresh output directory.

A run writes checkpoints, histories, logs and per-image `measurement.json` / `inference.json`.
The final exports are `report.json`, `report.md`, `training.csv`, `options.csv` and `inference.csv`.
Reports include paired per-image quality extrema, training/export/ready time, arithmetic mean
FPS and inverse mean latency, and paired geometric mean inference speed.
RSS and Metal observations are separate. New report exports use LF line endings.

新协议不续写旧目录。2026-11-29 的旧队列仅可通过 `--report-only` 审计：脚本从 Git 提交
`0d7db5b` 读取并校验原测速源码和续跑驱动，核对原始图片、2,580 份权重与 344 项同权重推理记录，
只输出派生报告，不修改旧 measurement、checkpoint 或来源哈希。该历史审计需要完整 Git 历史和本地
`runs/` 产物；公开报告不依赖这些大文件即可阅读。

The archived source is available without keeping obsolete executables on main:

```sh
git ls-tree --name-only 0d7db5b:benchmarks
git show 0d7db5b:benchmarks/continuations/paper_20261129.py
```

## Measurement boundaries / 计时边界

Training time covers the actual loop, including its progress/history overhead. Construction,
JIT, parameter export and disk I/O are outside this timer. `fit_ready_seconds` separately
covers construction through CPU-usable weights; `export_seconds` measures final trainer export.
No diagnostic clones, profiler counters or GPU batch renderers enter the formal worker.

FPS follows one quality evaluation and 100 complete `model()` calls, measured with
`time.time()` to preserve the recorded protocol. Each call reprojects/bins/rasters,
waits for GPU completion and returns a CPU image. Unchanged CPU parameter activations
are byte-validated and cached. It does not reuse a completed image or report prepared/GPU-batch throughput.
Dataset FPS is the arithmetic mean of per-image rates; paired inference speed uses a geometric mean.

Published V100/CUDA figures and local M4/Metal results have different hardware and synchronization.
Their ratio is a comparison of reported numbers, not a same-device implementation speedup.
All modes retain upstream-first-256 semantics. Faster math/reduction can change rounding and
training trajectories. A single-seed group mean does not guarantee per-image quality;
the report includes the worst image and the count losing more than 0.1 dB.
No per-step gradient/path audit is claimed. Dense CPU compatibility sorting remains permitted.

训练循环、权重可用总耗时、同步 FPS 与历史 GPU 批次吞吐分别解释。论文硬件与同步边界不同，
不声称严格硬件复现。RSS 和 Metal 分配量不能相加；单种子顺序测量不能证明约 1% 差距具有统计显著性。
数据集均值不替代逐图画质检查。

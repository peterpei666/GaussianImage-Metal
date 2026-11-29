# GaussianImage-Metal

[English](README.md) | [简体中文](README.zh-CN.md)

A CPU and Apple Metal port of ECCV 2024 [GaussianImage](https://github.com/Xinjie-Q/GaussianImage), fitting and reconstructing individual images with Gaussian representations. Includes Cholesky, Scale-Rotation (RS), a 3DGS baseline, and quantization-aware fitting/reconstruction for the two 2D models.

Results reflect the **2026-11-29 completed benchmark**: 15 configurations, 2,580 fits of 50K steps (129 million steps), plus 1,032 inference measurements reusing 344 checkpoints. The default retains conservative arithmetic; `fast-combined` is available when training speed takes priority.

## Reconstruction example

Kodak `kodim01`, 768 × 512, Cholesky / `current` / FP32, 50,000 training steps. The first Kodak image is shown using its existing benchmark checkpoint.

| Original | Reconstruction |
| --- | --- |
| ![Original Kodak kodim01](docs/images/kodim01-original.png) | ![Cholesky reconstruction with 30,000 Gaussians](docs/images/kodim01-reconstruction.png) |

| Gaussians | PSNR | Training time | Rendering time |
| --- | --- | --- | --- |
| 30,000 | 34.45 dB | 41.52 s | 0.488 ms/frame (2,047 FPS) |

Times come from the original Apple M4 / Metal measurement: training covers the fitting loop; rendering includes GPU completion and CPU image output. The existing checkpoint was rendered without retraining or retiming. PSNR is measured before 8-bit PNG export. Click either image for full resolution; [metrics and SHA-256 provenance](docs/images/kodim01-example.json) are included.

## Installation

Run from the repository root. Requires Python 3.11 and a C++17 compiler. Metal requires macOS and has been validated on Apple Silicon / Apple M4. The CPU backend needs no CUDA. Dependencies are listed in [requirements.txt](requirements.txt).

```sh
git clone https://github.com/peterpei666/GaussianImage-Metal.git
cd GaussianImage-Metal

xcode-select --install  # macOS: install Command Line Tools if needed
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The first call builds the CPU or Metal native library and compiles Metal shaders, caching artifacts in `.gsplat-build/`. Set `GSPLAT_BUILD_DIR` for an isolated cache. First-use compilation is separate from steady-state timing. Full datasets, checkpoints, run outputs and virtual environments are not distributed through Git.

## Usage

```sh
# Fit one image with Metal
python -m gaussianimage train photo.png --backend metal --model cholesky \
  --points 30000 --iterations 50000 -o runs/photo

# Reconstruct and evaluate the fitted checkpoint
python -m gaussianimage render --backend metal \
  --checkpoint runs/photo/gaussian_model.pth.tar -o runs/photo.png
python -m gaussianimage evaluate photo.png --backend metal \
  --checkpoint runs/photo/gaussian_model.pth.tar --benchmark 100 -o runs/photo-eval

# Fit a directory: one checkpoint per image
python -m gaussianimage train ./photos --backend metal --model rs \
  --points 5000 --iterations 3000 -o runs/rs

# Optional quantization-aware fine-tuning of a fitted 2D checkpoint
python -m gaussianimage quantize photo.png --backend metal \
  --checkpoint runs/photo/gaussian_model.pth.tar --iterations 1000 -o runs/photo-qat
```

Commands default to `--backend cpu`; add `--backend metal` for GPU execution. `train` defaults to Cholesky, 2,000 points and 1,000 iterations; the 30K/50K example sets these explicitly. Select `--model rs` or `3dgs` for another model. Training saves a checkpoint, reconstruction, loss/PSNR history and metrics. `--checkpoint` warm-starts fitted unquantized weights; this CLI warm start does not restore the entire optimizer state.

`train`, `quantize` and `evaluate` accept directories with unique image filename stems. For batch evaluation, point `--checkpoint` to the run root; use `--checkpoint-name gaussian_model.best.pth.tar` for the best QAT weights. Rendering an upstream bare state dict without size metadata requires `--size WIDTH HEIGHT`. MS-SSIM is `null` when the short side is ≤160 pixels. Images are EXIF-oriented and converted to RGB.

### Selecting execution settings

The CLI exposes `--metal-math precise|raster-fast|fast`, `--metal-sort stable|unordered`, `--metal-raster legacy|ellipse|subgroup16|ballot|balanced`, `--metal-training auto|gpu|autograd` and `--precision fp32|bf16`. Training defaults to precise / stable / balanced / auto / fp32; inference separately uses fast exponentials and unordered accumulation. `--metal-sort` controls ordinary-tile training order and does not force stable inference.

`fast-combined` is a benchmark profile: `math_mode=fast`, `sort_mode=unordered`, `training_exp=fast`. Use the `--profiles fast-combined` command below to reproduce all its settings. Passing only `--metal-math fast --metal-sort unordered` to the CLI does not also switch training exponentials. Python callers can configure resident training through `gsplat.backend.use_metal_options(training_exp="fast", math_mode="fast", sorting="unordered")`.

## Design and semantics

The 2D Metal path keeps parameters, targets, L2 loss, backward work and Adan state on the GPU, submitting up to 16 steps per batch while respecting StepLR boundaries and tail batches. FP32 backward reduces per Gaussian; fused projection/packing and raster/MSE, bounded buffer reuse and byte-validated activation caching reduce overhead. Unquantized 2D fitting uses resident training by default. `--metal-training autograd` selects the PyTorch loss/optimizer path; QAT and 3DGS retain their existing path.

Both mainline backends preserve `upstream-first-256`: the first 256 intersections per tile, matching backward membership, original alpha cutoff and gradient coefficients. `balanced` combines conservative ellipse bounds, 16-lane backward reduction and ballot masks. `legacy` disables these three while retaining other mainline optimizations. Dense tiles retain CPU-compatible sorting. Floating-point accumulation order can change rounding and training trajectories.

Native Metal interfaces take CPU FP32 parameters and use 16×16 tiles. Inputs beyond compact ID/tile capacity use a general path; practical limits depend on memory. Resident trainers and renderers capture parameters/options at creation; rebuild sessions after changing captured inputs. Mainline rejects exploration checkpoints tagged with full-sum semantics. Untagged old state dicts require source verification.

## Main benchmark comparison

Source: [completed report](reports/paper-final-results-20261129.md) and [structured results](reports/paper-final-results-20261129.json). Local Apple M4 / Metal is compared with published NVIDIA V100 / CUDA results. Only four groups have matching speed references: Table 1 Kodak-24 / DIV2K X2-100 Cholesky 70K, and Table 3 Kodak-24 Cholesky/RS 30K. Each configuration has 172 fits from 124 distinct source images: 50,000 steps, L2, Adan, lr=0.001 halved every 20K steps, and the official continuous RNG initialization sequence.

| Profile | Dataset/model/points | Local train s | Paper train s | Paper/local time | FPS | % paper FPS | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| current | kodak/cholesky/70K | 69.25 | 106.59 | 1.539× | 1291.4 | 61.7% | 44.13765 | 0.9984964 |
| current | div2k/cholesky/70K | 83.42 | 120.76 | 1.448× | 1118.8 | 64.4% | 39.52532 | 0.9975191 |
| current | kodak/cholesky/30K | 42.42 | 91.06 | 2.147× | 2011.2 | 78.4% | 38.56505 | 0.9960795 |
| current | kodak/rs/30K | 41.48 | 98.55 | 2.376× | 2027.7 | 87.4% | 38.83597 | 0.9963574 |
| fast-combined | kodak/cholesky/70K | 62.49 | 106.59 | 1.706× | 1362.6 | 65.1% | 44.04869 | 0.9984556 |
| fast-combined | div2k/cholesky/70K | 76.66 | 120.76 | 1.575× | 1077.4 | 62.0% | 39.52259 | 0.9975212 |
| fast-combined | kodak/cholesky/30K | 38.87 | 91.06 | 2.343× | 2030.8 | 79.2% | 38.57382 | 0.9960859 |
| fast-combined | kodak/rs/30K | 38.05 | 98.55 | 2.590× | 2017.5 | 86.9% | 38.84046 | 0.9963701 |


Times are mean training-loop seconds per image, excluding construction, compilation, export and disk I/O; raw results separately record `fit_ready_seconds` and `export_seconds`. FPS is the arithmetic mean of per-image rates: one quality evaluation precedes 100 complete `model()` calls including GPU completion and CPU image output. It is separate from prepared-render or GPU-batch throughput. Unchanged CPU activations are byte-validated and cached locally. Cross-device ratios describe reported values, not same-hardware implementation speedups.

DIV2K 30K has matching quality references only, so no speed reference is invented. Process RSS and Metal allocations measure different things and must not be added. See [comparison boundaries](benchmarks/README.md#measurement-boundaries--计时边界).

### All 15 mainline training profiles

| Profile | Train speed vs current | Group mean ΔPSNR dB | Worst image ΔPSNR | Loss >0.1dB /172 |
| --- | --- | --- | --- | --- |
| current | 1.000–1.000× | +0.00000…+0.00000 | +0.00000 | 0 |
| single-step | 0.704–0.844× | -0.00000…+0.00000 | -0.00000 | 0 |
| batch-4 | 0.931–0.970× | -0.00000…-0.00000 | -0.00000 | 0 |
| batch-8 | 0.976–0.998× | -0.00000…-0.00000 | -0.00000 | 0 |
| stable-reduction | 0.999–1.013× | -0.00000…+0.00000 | -0.00000 | 0 |
| training-fast-exp | 1.027–1.049× | -0.03110…+0.00649 | -0.39285 | 6 |
| raster-fast | 0.855–0.943× | -0.00571…+0.00255 | -0.25972 | 9 |
| full-fast | 1.040–1.049× | -0.07804…+0.01351 | -0.53554 | 12 |
| unordered-training | 1.016–1.036× | -0.09384…+0.00230 | -0.42122 | 13 |
| fast-combined | 1.088–1.108× | -0.08896…+0.00878 | -0.44719 | 16 |
| bf16 | 0.521–0.565× | -0.11625…+0.01209 | -0.67252 | 14 |
| legacy-raster | 0.847–0.911× | -0.08092…+0.00318 | -0.34828 | 13 |
| ellipse-only | 0.983–1.043× | -0.03994…+0.00838 | -0.54132 | 9 |
| subgroup16-only | 0.778–0.815× | -0.04914…+0.00444 | -0.67709 | 7 |
| ballot-only | 0.860–0.915× | -0.08092…+0.00318 | -0.34828 | 13 |


`fast-combined` trains 8.8%–10.8% faster across the four groups, but the worst image loses 0.44719 dB PSNR and 16/172 images lose more than 0.1 dB, so it remains optional. BF16 compresses only local color/opacity gradients; master parameters, geometry, loss and optimizer remain FP32, and this implementation trains more slowly. Batch 16 outperforms 1/4/8. Training configurations were measured sequentially with one seed; differences near 1% do not establish a reliable benefit.

### Same-checkpoint inference and historical 24MP results

Each of 344 checkpoints was evaluated with fast/unordered, fast/stable and precise/stable in rotated order, with no retraining. Against fast/unordered, paired geometric mean speed is 0.9742× / 1.0088× for stable on current / fast-combined weights, and 0.9265× / 0.9634× for precise/stable. Maximum absolute PSNR change is <1e-6 dB. Stable ordering has no consistent advantage; inference retains fast/unordered defaults.

Large-image support was also checked on 11 unpublished 24MP photographs taken by the project author, covering 50K/100K/200K Gaussians, 20K training steps, and full-resolution export, quality evaluation and rendering. This is a support check rather than a public dataset benchmark; the photographs and their reconstructions are not distributed, and per-image external reproduction is not claimed. Dense tiles may use compatibility sorting; performance depends on coverage, point count and options. See the [24MP support check](reports/final-results-20261126.md) for scope and historical aggregates.

### CPU / Metal port baseline (historical version)

The early [paired CPU/Metal matrix](reports/performance.md) measured 30K points on the same M4 with matching initial weights, five warmups and 20 timed calls. These ordinary-timing medians describe the port’s starting point, before later resident-training optimizations; do not divide them by the final 50K results above.

| Case | CPU ms | Metal ms |
| --- | --- | --- |
| Kodak Cholesky initial training | 227.042 | 16.653 |
| Kodak Cholesky initial rendering | 125.220 | 5.883 |
| DIV2K Cholesky initial training | 212.389 | 19.494 |
| DIV2K Cholesky initial rendering | 125.517 | 9.030 |

## Reproduction and validation

Provide Kodak at `dataset/kodak/kodim01.png`…`kodim24.png`, and DIV2K validation bicubic X2 at `dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png`…`0900x2.png`. Obtain these datasets separately; benchmarks validate filenames, sizes and hashes.

```sh
# Inspect the plan; no training
python benchmarks/run.py --dry-run --profiles current fast-combined

# Small functional run; never a full paper comparison
python benchmarks/run.py --smoke --profiles current --output runs/paper-smoke-docs

# New complete run of selected profiles; expensive
python benchmarks/run.py --profiles current fast-combined --output runs/paper-reproduce

# Rebuild the completed local report without training (requires existing run artifacts)
python benchmarks/run.py --report-only --output runs/paper-mainline-options-20261127 \
  --report-dir runs/paper-mainline-options-20261127/reviewed-report

# Regression suites
python -m unittest discover -s tests
GI_TEST_METAL=1 python -m unittest discover -s tests
```

Raw results live in Git-ignored `runs/paper-mainline-options-20261127/`. Mainline retains [one complete benchmark script](benchmarks/README.md), defaulting to the final 15 training profiles plus same-checkpoint inference on current / fast-combined weights. Excluded controls, diagnostics, QAT/codec and extra large-image experiments are no longer scheduled. New runs use fresh directories and a distinct protocol; historical results are audit-only and keep their original provenance. The measured driver remains in Git commit `0d7db5b`; see the benchmark guide.

## Repository and branch documentation

| Path | Purpose |
| --- | --- |
| `gaussianimage.py` | Training, quantization, rendering and evaluation CLI |
| `gaussianimage_cholesky.py`, `gaussianimage_rs.py` | 2D models and optimizer integration |
| `gsplat/` | Python bindings, CPU/Metal kernels, resident training/rendering |
| `benchmarks/` | One complete benchmark, paper protocol and audit |
| `reports/` | Versioned results, CSV exports and provenance |
| `docs/branches/` | Bilingual design/results for every local branch |
| `tests/` | CPU / Metal correctness and boundary checks |


See the [branch index](docs/branches/README.md) for all 26 local branches: main, 24 explorations and one evidence archive. Each has bilingual documentation describing design, measurements, reproduction and limitations, with source commits and summarized evidence in `results.json`. Exploration branches remain historical snapshots and do not inherit the mainline 50K results. Process scripts and development notes remain in Git commit `0d7db5b`; mainline retains final documentation and key results.

## Attribution and license

Based on the [official GaussianImage repository](https://github.com/Xinjie-Q/GaussianImage) and [GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting](https://arxiv.org/abs/2403.08551). Published comparison values follow the repository’s recorded v5 Table 1 / Table 3 references; see reports for provenance. Distributed under the [MIT License](LICENSE).

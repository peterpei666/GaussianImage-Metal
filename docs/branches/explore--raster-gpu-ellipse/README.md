# explore/raster-gpu-ellipse

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `48aa5d053071595939895e3305adc9643456a5b3`.

## Design

Combine full GPU summation with conservative ellipse bounds.

Branch preset override: `{"raster": 3072}`. On this branch balanced selects this candidate; Set the environment variable `GSPLAT_METAL_RASTER=legacy` to disable this raster candidate; this historical CLI has no `--metal-raster` option.

These sources are historical snapshots. Full summation changes contribution membership relative to mainline first-256 truncation, beyond floating-point order. For individual raster presets, bit 1024 determines gpu_all; forward exploration defaults to a full-sum raster balanced preset. Historical balanced is different from mainline balanced.

## Measured results

Apple M4; ordinary cases use 1,000 steps and dense cases 200, as listed. These runs use fast math, unordered sorting and fast training exp, rather than paper conservative defaults. Absolute values are preserved; separate experiment batches are not treated as paired causal speedups.

| Case | Steps | Train ms/step | Full forward ms | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| kodak-c | 1000 | 0.6812 | 0.4630 | 28.75157 | 0.9778203 |
| kodak-r | 1000 | 0.6439 | 0.4864 | 29.55157 | 0.9826247 |
| div-c | 1000 | 1.4577 | 0.8738 | 31.10653 | 0.9804688 |
| div-r | 1000 | 1.1759 | 0.5878 | 28.23729 | 0.9200540 |


Historical adopt/reject decisions apply to those experiments. Mainline later restored first-256 constraints and ran full 50K comparisons; historical adoption is not a validation of this branch against current mainline.

## Installation and usage

Check out this branch in a separate directory, with Python 3.11, C++17 and macOS Metal. First use builds this branch’s native library; use an isolated virtual environment and build cache. The train example selects this branch preset; it does not reproduce every numeric option of the original screen.

```sh
xcode-select --install  # macOS: install Command Line Tools if needed
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

```sh
export GSPLAT_BUILD_DIR="$PWD/.gsplat-build/branch-docs"
python -m gaussianimage train photo.png --backend metal --points 30000 \
  --iterations 1000 -o runs/branch-demo
python -m gaussianimage evaluate photo.png --backend metal \
  --checkpoint runs/branch-demo/gaussian_model.pth.tar --benchmark 100 -o runs/branch-eval
```

## Reproduce the experiment

```sh
.venv/bin/python benchmarks/raster_search.py --variants base gpu-ellipse --iterations 1000 --output runs/branch-recheck
```

The 24MP checks used unpublished private photographs taken by the project author, solely to validate large-image support. Neither the photographs nor their reconstructions are distributed, so those cases are not a reproducible public benchmark. Historical harnesses contain local Kodak/DIV2K/private-24MP paths; forward experiments also require historical checkpoints listed in CASES. Datasets and runs/ artifacts are not included, so complete reproduction requires supplying them. Match native libraries to the source snapshot; later-version tests are not claimed compatible.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.

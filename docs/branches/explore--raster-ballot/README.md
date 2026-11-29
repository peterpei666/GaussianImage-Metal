# explore/raster-ballot

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `bd25ade8199ae567a27e8f27e52463cc0df9e1e7`.

## Design

Construct coverage masks directly with SIMD ballot to reduce mask generation/traversal overhead.

Branch preset override: `{"raster": 32768}`. On this branch balanced selects this candidate; Set the environment variable `GSPLAT_METAL_RASTER=legacy` to disable this raster candidate; this historical CLI has no `--metal-raster` option.

These sources are historical snapshots. Full summation changes contribution membership relative to mainline first-256 truncation, beyond floating-point order. For individual raster presets, bit 1024 determines gpu_all; forward exploration defaults to a full-sum raster balanced preset. Historical balanced is different from mainline balanced.

## Measured results

Apple M4; ordinary cases use 1,000 steps and dense cases 200, as listed. These runs use fast math, unordered sorting and fast training exp, rather than paper conservative defaults. Absolute values are preserved; separate experiment batches are not treated as paired causal speedups.

| Case | Steps | Train ms/step | Full forward ms | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| kodak-c | 1000 | 0.6964 | 0.4912 | 28.75133 | 0.9778243 |
| kodak-r | 1000 | 0.6257 | 0.4350 | 29.55257 | 0.9826322 |
| div-c | 1000 | 1.5552 | 0.8684 | 31.11327 | 0.9805901 |
| div-r | 1000 | 1.2645 | 0.6530 | 28.23121 | 0.9200376 |


Within-report comparison against same-batch legacy on four ordinary cases: training speed ratio 0.885–1.084×; ΔPSNR -0.00005…+0.00430 dB. Historical decision: adopt: direct ballot coverage masks; small mixed timing benefit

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
.venv/bin/python benchmarks/raster_search.py --variants base ballot --iterations 1000 --output runs/branch-recheck
```

The 24MP checks used unpublished private photographs taken by the project author, solely to validate large-image support. Neither the photographs nor their reconstructions are distributed, so those cases are not a reproducible public benchmark. Historical harnesses contain local Kodak/DIV2K/private-24MP paths; forward experiments also require historical checkpoints listed in CASES. Datasets and runs/ artifacts are not included, so complete reproduction requires supplying them. Match native libraries to the source snapshot; later-version tests are not claimed compatible.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.

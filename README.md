# explore/forward-pair

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `2b26f62922021cf20464edc4e731b3809c3e4847`.

## Design

Process two pixels per thread to reuse Gaussian parameters and change register pressure.

Branch preset override: `{"forward": 1048576}`. On this branch balanced selects this candidate; Set the environment variable `GSPLAT_METAL_FORWARD=baseline` to disable this forward candidate; this historical CLI has no `--metal-forward` option. Raster selection is separately controlled by `--metal-raster`.

These sources are historical snapshots. Full summation changes contribution membership relative to mainline first-256 truncation, beyond floating-point order. For individual raster presets, bit 1024 determines gpu_all; forward exploration defaults to a full-sum raster balanced preset. Historical balanced is different from mainline balanced.

## Measured results

Apple M4, frozen checkpoints measured interleaved against baseline. Full synchronous forward includes projection, binning, raster and CPU output. Ratios >1 mean faster; GPU batching is separate. These are this prototype’s screening measurements, not final integrated or full-corpus 50K results.

| Case | Full-forward speedup | GPU speedup | Max pixel error | ΔPSNR dB |
| --- | --- | --- | --- | --- |
| kodak-c | 0.9706× | 0.7007× | 4.05e-05 | -6.98e-09 |
| kodak-r | 0.9685× | 0.8264× | 4.36e-05 | +3.12e-08 |
| div-c | 0.9619× | 0.9214× | 0.00208 | +2.7e-06 |
| div-r | 0.9268× | 0.8899× | 5.59e-07 | -2.14e-08 |
| large-c | 0.9519× | 1.0027× | 0.00171 | +6.09e-10 |
| large-r | 0.9373× | 0.9076× | 0.000481 | +9.65e-09 |
| dense-r | 0.8990× | 0.8727× | 0.00265 | +6.43e-09 |


Decision: this specific prototype did not become a mainline default. A final 8 MiB bounded version of wide lists was adopted only in the integrated full-sum branch; mainline omits extensions dependent on full-sum semantics. Screening shows gains and regressions, so the fastest isolated case is insufficient. Pair/pixel variants also change threshold-order rounding.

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
.venv/bin/python benchmarks/forward_search.py --modes baseline pair --output runs/branch-recheck
```

The 24MP checks used unpublished private photographs taken by the project author, solely to validate large-image support. Neither the photographs nor their reconstructions are distributed, so those cases are not a reproducible public benchmark. Historical harnesses contain local Kodak/DIV2K/private-24MP paths; forward experiments also require historical checkpoints listed in CASES. Datasets and runs/ artifacts are not included, so complete reproduction requires supplying them. Match native libraries to the source snapshot; later-version tests are not claimed compatible.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.

# explore/forward-wide-batch32

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `e856a2279849ec3499941d98b44b2deb07de0a3d`.

## Design

Combine wide 32-bit fixed lists with 32-Gaussian staging to test the cost of a larger working set.

Branch preset override: `{"forward": 8912896}`. On this branch balanced selects this candidate; Set the environment variable `GSPLAT_METAL_FORWARD=baseline` to disable this forward candidate; this historical CLI has no `--metal-forward` option. Raster selection is separately controlled by `--metal-raster`.

These sources are historical snapshots. Full summation changes contribution membership relative to mainline first-256 truncation, beyond floating-point order. For individual raster presets, bit 1024 determines gpu_all; forward exploration defaults to a full-sum raster balanced preset. Historical balanced is different from mainline balanced.

## Measured results

Apple M4, frozen checkpoints measured interleaved against baseline. Full synchronous forward includes projection, binning, raster and CPU output. Ratios >1 mean faster; GPU batching is separate. These are this prototype’s screening measurements, not final integrated or full-corpus 50K results.

| Case | Full-forward speedup | GPU speedup | Max pixel error | ΔPSNR dB |
| --- | --- | --- | --- | --- |
| kodak-c | 1.0488× | 1.0373× | 1.19e-07 | -2.51e-10 |
| kodak-r | 1.1718× | 0.9924× | 1.19e-07 | +4.91e-09 |
| div-c | 1.0643× | 1.1898× | 1.19e-07 | +1.6e-10 |
| div-r | 0.9662× | 1.0003× | 1.79e-07 | -1.13e-08 |
| large-c | 1.0774× | 1.0519× | 5.96e-08 | -2.01e-12 |
| large-r | 0.9580× | 0.8926× | 2.38e-07 | +4.25e-10 |
| dense-r | 1.0405× | 1.0735× | 5.36e-07 | +1.2e-10 |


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
.venv/bin/python benchmarks/forward_search.py --modes baseline wide,batch32 --output runs/branch-recheck
```

The 24MP checks used unpublished private photographs taken by the project author, solely to validate large-image support. Neither the photographs nor their reconstructions are distributed, so those cases are not a reproducible public benchmark. Historical harnesses contain local Kodak/DIV2K/private-24MP paths; forward experiments also require historical checkpoints listed in CASES. Datasets and runs/ artifacts are not included, so complete reproduction requires supplying them. Match native libraries to the source snapshot; later-version tests are not claimed compatible.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.

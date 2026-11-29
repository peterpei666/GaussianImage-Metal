# explore/full-sum-forward-20261127

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `754696287f29c21655889b718d90cb0a94203689`.

## Design

Preserve the integrated full-sum/forward snapshot from before mainline cleanup, including the final bounded 32-bit inference lists. It supports research into contribution semantics, geometry workload and GPU routing; it is a historical implementation.

These sources are historical snapshots. Full summation changes contribution membership relative to mainline first-256 truncation, beyond floating-point order. For individual raster presets, bit 1024 determines gpu_all; forward exploration defaults to a full-sum raster balanced preset. Historical balanced is different from mainline balanced.

## Measured results

Final frozen-checkpoint comparison: div-c, with >65535 points and ≤8192 tiles, is eligible for the new bounded lists; 24MP keeps the general GPU route. The final forward optimization leaves training/backward shaders unchanged.

| Case | baseline ms | Integrated ms | Speedup | Max pixel error |
| --- | --- | --- | --- | --- |
| kodak-c | 0.4651 | 0.4645 | 1.0011× | 1.19e-07 |
| kodak-r | 0.4599 | 0.4562 | 1.0081× | 1.19e-07 |
| div-c | 0.8218 | 0.7328 | 1.1215× | 1.19e-07 |
| div-r | 0.6569 | 0.6536 | 1.0051× | 1.19e-07 |
| large-c | 4.4577 | 4.6122 | 0.9665× | 5.96e-08 |
| large-r | 6.7442 | 6.6000 | 1.0218× | 2.38e-07 |
| dense-r | 6.5493 | 6.8185 | 0.9605× | 5.36e-07 |


This isolates inference-list routing; it is not a quality/speed comparison between full sum and mainline first-256. Dense constructed cases produce substantive image differences between the two semantics.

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
.venv/bin/python benchmarks/forward_search.py --modes baseline balanced --output runs/branch-recheck
```

The 24MP checks used unpublished private photographs taken by the project author, solely to validate large-image support. Neither the photographs nor their reconstructions are distributed, so those cases are not a reproducible public benchmark. Historical harnesses contain local Kodak/DIV2K/private-24MP paths; forward experiments also require historical checkpoints listed in CASES. Datasets and runs/ artifacts are not included, so complete reproduction requires supplying them. Match native libraries to the source snapshot; later-version tests are not claimed compatible.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.

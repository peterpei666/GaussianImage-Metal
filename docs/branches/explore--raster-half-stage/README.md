# explore/raster-half-stage

[English](README.md) | [简体中文](README.zh-CN.md)

Documentation date: 2026-11-29. Documented source commit: `09aa23ea817f577b886442281db90935607facdd`.

## Design

Use half-precision local staging to reduce bandwidth/shared-memory pressure while retaining FP32 master parameters; distinct from mainline BF16 gradient storage.

Branch preset override: `{"raster": 8192}`. On this branch balanced selects this candidate; Set the environment variable `GSPLAT_METAL_RASTER=legacy` to disable this raster candidate; this historical CLI has no `--metal-raster` option.

These sources are historical snapshots. Full summation changes contribution membership relative to mainline first-256 truncation, beyond floating-point order. For individual raster presets, bit 1024 determines gpu_all; forward exploration defaults to a full-sum raster balanced preset. Historical balanced is different from mainline balanced.

## Measured results

Apple M4; ordinary cases use 1,000 steps and dense cases 200, as listed. These runs use fast math, unordered sorting and fast training exp, rather than paper conservative defaults. Absolute values are preserved; separate experiment batches are not treated as paired causal speedups.

| Case | Steps | Train ms/step | Full forward ms | PSNR dB | MS-SSIM |
| --- | --- | --- | --- | --- | --- |
| kodak-c | 1000 | 0.7187 | 0.4818 | 28.73703 | 0.9776905 |
| kodak-r | 1000 | 0.6899 | 0.5126 | 29.54180 | 0.9825339 |
| div-c | 1000 | 1.5967 | 0.8221 | 31.06287 | 0.9801962 |
| div-r | 1000 | 1.1718 | 0.6194 | 28.23057 | 0.9197538 |
| dense-r | 200 | 73.6434 | 7.1239 | 33.41597 | 0.9462903 |


Within-report comparison against same-batch legacy on four ordinary cases: training speed ratio 0.955–1.041×; ΔPSNR -0.05046…+0.00366 dB. Historical decision: reject: no stable gain; worse quality; prototype archive only

Half staging has no stable speed gain and loses up to about 0.05046 dB PSNR on ordinary cases; historically rejected.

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
.venv/bin/python benchmarks/raster_search.py --variants base half --iterations 1000 --output runs/branch-recheck
```

The 24MP checks used unpublished private photographs taken by the project author, solely to validate large-image support. Neither the photographs nor their reconstructions are distributed, so those cases are not a reproducible public benchmark. Historical harnesses contain local Kodak/DIV2K/private-24MP paths; forward experiments also require historical checkpoints listed in CASES. Datasets and runs/ artifacts are not included, so complete reproduction requires supplying them. Match native libraries to the source snapshot; later-version tests are not claimed compatible.

## Evidence and limitations

See [results.json](results.json) for numeric excerpts and source paths. This documents existing records without rerunning training or claiming hardware equivalence. Full synchronous forward, GPU batches and training loops have distinct boundaries; RSS and Metal allocation figures must not be added.

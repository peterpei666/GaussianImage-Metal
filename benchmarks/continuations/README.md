# 2026-11-29 paper-run continuation

**Status (2026-11-29): all 15 training profiles and all 1,032 inference measurements are complete.**
The queue description below records the original continuation plan; there are no remaining fits in this completed run.

Use this entry point for the existing `runs/paper-mainline-options-20261127` run:

```sh
./benchmarks/continuations/run_paper_20261129.sh --dry-run
./benchmarks/continuations/run_paper_20261129.sh
```

The default skips completed work; the original queue resumed four raster training profiles, then evaluated
existing `current` and `fast-combined` checkpoints. It does not run auxiliary diagnostics.
`--inference-only`, `--training-only`, `--report-only`, and `--validate` are also supported.
`--validate` evaluates only the first checkpoint of each of the four paper groups for
each source profile; its files are explicitly excluded from formal results.

The revised queue kept the original 11 completed configurations, plus `legacy-raster`,
`ellipse-only`, `subgroup16-only`, and `ballot-only`: 688 additional 50K-step fits, now complete.
Autograd, disabled activation caching, and spin waiting are excluded from new work.
Their existing data is preserved. Quantization/QAT/codec is already excluded.

`stable-render` and `precise-render` change only inference controls. They reuse 344
checkpoints from `current` and `fast-combined` (172 each) and train zero steps.
Each fresh checkpoint worker evaluates those two settings and a fast reference
with the same weights, rotating the evaluation order by image index. Each setting
uses one preceding quality evaluation and 100 full-model completed CPU-output calls,
as in the existing measurement worker. This is 344 workers / 1,032 short inference
measurements, not 1,032 training scenes. Loading/JIT are outside the inference timer.
Do not merge inference-only RSS with the original training measurements.

`--prepare` was already applied once: it backs up the root manifest/comparison,
filters the original stages without changing per-stage options, preserves all old
measurement JSON bytes, and writes `continuation-plan.json`. It never relabels
or changes old source hashes. The measured implementation and original training
worker remain unchanged. This continuation lives in a subdirectory outside the
original `benchmarks/*.py` source fingerprint; its own SHA-256 is recorded separately
for inference-result resume validation. Any model/native/original worker change
still invalidates the existing run. Do not use the original all-options entry point
for this revised queue.

Resume checks source/runtime, image, source measurement, checkpoint and continuation
driver hashes. Completed training stages are skipped; incomplete stages use the
original worker's per-image resume. An interrupted image restarts that image only.
The root run lock prevents concurrent continuation launches.

Reports are `completed-results-20261129.{md,csv,json}` in the run directory. They
contain only complete paper groups, including per-image quality-delta extrema.
Inference reuse is collected separately in `inference-reuse/summary.json`, with
completion counts and explicit zero training steps.

## Completed-run report

All 15 retained training profiles and all reused inference evaluations are complete.
The final audited report is `reports/paper-final-results-20261129.md`, with separate
training/inference/options CSV exports and a JSON containing all 60 paper groups.
Rebuild it without training or changing measured sources using:

```sh
.venv/bin/python benchmarks/continuations/report_paper_completed.py
```

The earlier `reports/paper-results-20261129.*` files are the 11-profile interim snapshot.

`--report-only` rebuilds the continuation-era report under `runs/`; its narrative retains interim wording. Use `report_paper_completed.py` above for the final audited report.

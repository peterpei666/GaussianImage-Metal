"""Rebuild the raster experiment report from the saved serial worker results."""
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"runs/performance/raster-search-20261127"
sys.path.insert(0, str(ROOT))
from benchmarks.raster_search import CASES


def load(folder):
    value = json.loads((DATA/folder/"results.json").read_text())
    assert value["complete"], folder
    return value["rows"]


def pair(before, after):
    return dict(case=after["case"], model=after["model"], size=after["size"], points=after["points"],
                iterations=after["iterations"], seed=after["seed"], options=after["options"],
                train_ms=[r["training"]["ms_per_step"] for r in (before, after)],
                train_speedup=before["training"]["ms_per_step"]/after["training"]["ms_per_step"],
                forward_ms=[r["final_forward"]["mean_ms"] for r in (before, after)],
                quality=[r["quality"] for r in (before, after)],
                quality_delta={k: after["quality"][k]-before["quality"][k] for k in ("psnr", "ms_ssim")},
                reference_quality_delta={k: after["reference_quality"][k]-before["reference_quality"][k]
                                         for k in ("psnr", "ms_ssim")},
                process_lifetime_peak_rss_bytes=[r["process_lifetime_peak_rss_bytes"] for r in (before, after)],
                full_gpu_batch_fps=[statistics.median(b["full_gpu_fps"] for b in r["gpu_batches"])
                                    for r in (before, after)],
                balanced_batch_replays_cpu_sort=any(b["dense_sort_replay"] for b in after["gpu_batches"]),
                balanced_batch_max_error=after["batch_difference"],
                code_sha256=[r.get("code_sha256") for r in (before, after)])


def pairs(rows, variant="balanced-ballot"):
    return [pair(next(b for b in rows if b["case"] == r["case"] and b["variant"] == "base"), r)
            for r in rows if r["variant"] == variant]


def summary(rows):
    return dict(train_speedup_mean=statistics.mean(r["train_speedup"] for r in rows),
                train_speedup_range=[min(r["train_speedup"] for r in rows), max(r["train_speedup"] for r in rows)],
                quality_delta_range={k: [min(r["quality_delta"][k] for r in rows),
                                         max(r["quality_delta"][k] for r in rows)] for k in ("psnr", "ms_ssim")})


def main():
    screen = load("screen")
    decisions = {"gpu": "adopt: full GPU accumulation; explicit first-256 semantic change",
                 "ellipse": "adopt: tighter opacity/ellipse bounds and compact backward traversal",
                 "subgroup": "adopt: two 16-lane Gaussian reductions per SIMD32",
                 "ballot": "adopt: direct ballot coverage masks; small mixed timing benefit",
                 "half": "reject: no stable gain; worse quality; prototype archive only",
                 "cutoff": "reject: modest gain does not justify dense MS-SSIM loss; prototype archive only"}
    independent = {}
    for mode, decision in decisions.items():
        rows = load("combinations") if mode == "ballot" else screen
        compared = [pair(next(b for b in screen if b["case"] == r["case"] and b["variant"] == "base"), r)
                    for r in rows if r["variant"] == mode]
        independent[mode] = dict(decision=decision, summary=summary(compared), cases=compared)
    long = pairs(load("long-s1"))+pairs(load("long-s2"))
    final_fast = pairs(load("final-common")); final_precise = pairs(load("final-common-precise"))
    boundary = json.loads((DATA/"boundaries.json").read_text())
    assert boundary["complete"] and len(boundary["rows"]) == 32
    report = dict(
        date="2026-11-27", device="Apple M4 / macOS / FP32", status="complete",
        scope="Ordinary image sizes, Gaussian counts, iteration counts and Cholesky/RS; not paper ablation coverage",
        inputs={name: {"image": case["image"],
                       "image_sha256": hashlib.sha256((ROOT/case["image"]).read_bytes()).hexdigest(),
                       "checkpoint": case.get("checkpoint"),
                       "checkpoint_sha256": hashlib.sha256((ROOT/case["checkpoint"]).read_bytes()).hexdigest()
                                            if case.get("checkpoint") else None}
                for name, case in CASES.items()},
        default=dict(preset="balanced", flags=39936, benchmark_label="balanced-ballot",
                     components=["gpu_all", "ellipse", "subgroup16", "ballot"],
                     legacy="--metal-raster legacy or use_metal_options(raster_mode='legacy')",
                     precision="FP32; optional BF16 resident training retains legacy implementation"),
        semantics=["balanced sums every tile intersection; legacy selects only the first 256 RGB sum intersections",
                   "This changes membership, not just floating-point order; CPU default uses the same full sum",
                   "Alpha cutoff remains 1/255; original gradient coefficients remain unchanged",
                   "GPU unordered accumulation/reduction is not bitwise deterministic",
                   "513 identical Gaussians on one pixel have a 0.0200154 image difference at feature=0.0001; this is expected full-sum versus truncation, not a small rounding error"],
        measurement_boundaries=dict(
            training="Serial processes, same seed/initial weights; disposable 3-step warmup; timed step_many blocks <=16; excludes compilation, initialization, final export, metrics, I/O and later profiling",
            forward="Synchronous complete model() returning CPU NCHW; every frame reprojects/bins/rasters; raw samples saved",
            gpu_batch="16 frames, fresh GPU projection/binning/raster per frame; one wait, final frame only; excludes constructor/readback; not synchronous model() FPS",
            quality="FP32 own renderer PSNR and full-resolution five-scale MS-SSIM; also common precise legacy renderer at final weights",
            ordering="Second seed reverses baseline/combination order; workers never run concurrently on GPU",
            rss="Process-lifetime OS high-water RSS includes evaluation and post-timing diagnostic step; not isolated training RSS; do not add to Metal allocation"),
        independent_six_schemes=independent,
        dense_independent=pairs(load("dense-screen"), "gpu"),
        dense_rejected_cutoff=pairs(load("dense-screen"), "cutoff"),
        combinations_raw=str((DATA/"combinations/results.json").relative_to(ROOT)),
        two_seed_3000_step_prototypes=dict(summary=summary(long), cases=long),
        final_source_fast_3000=dict(summary=summary(final_fast), cases=final_fast),
        final_source_default_precise_3000=dict(summary=summary(final_precise), cases=final_precise),
        final_source_dense_default_precise=pairs(load("final-dense-precise")),
        final_source_large_images=pairs(load("large-cholesky"))+pairs(load("final-big-rs")),
        precise_math_200_step_check=pairs(load("default-math")),
        boundary_validation=dict(cases=16, before_after_measurements=32,
                                 raw=str((DATA/"boundaries.json").relative_to(ROOT)),
                                 all_balanced_batches_use_gpu_lists=all(not r["batch"]["dense_sort_replay"] for r in boundary["rows"] if r["raster"] == "balanced")),
        regression=dict(command="GI_TEST_METAL=1 .venv/bin/python -m unittest discover -s tests -v",
                        total=85, passed=85, log=str((DATA/"final-metal-tests.log").relative_to(ROOT)),
                        coverage="Legacy exact contract plus default all-contribution analytic image/gradients, CPU all-parameter VJP comparison, CLI both models, scheduler boundaries, odd/empty/row/column/4K, >65535 IDs and >8192 tiles"),
        limitations=["No new complete 50K-step dataset run: common images trained 3000 steps, 24MP Cholesky 1000 steps, existing 20K RS checkpoints resumed 200 steps",
                     "Full forward is not consistently faster; 24MP 200K RS training also showed a small slowdown",
                     "Single-pixel timings are dominated by submission/host overhead and use only 20 samples; not a universal speed claim",
                     "Six-scheme screening and early combinations used archived experimental shader versions; final-source fast/precise and big-RS cases separately validate production flags",
                     "Small quality differences measured on natural images do not bound every possible concentrated input; choose legacy for exact old truncation semantics",
                     "Pass-counter diagnostics run after timing; one-step counter outliers are not used as stable operator speedups"],
        source_snapshots={name: str((DATA/name).relative_to(ROOT)) for name in
                          ("baseline-source", "experiment-source", "experiment-source-v2", "final-source")},
        artifacts=str(DATA.relative_to(ROOT)),
        reproduce=[".venv/bin/python benchmarks/raster_search.py --variants base balanced-ballot --iterations 3000 --output runs/performance/raster-recheck",
                   ".venv/bin/python benchmarks/raster_search.py --variants base balanced-ballot --iterations 3000 --math-mode precise --training-exp precise --output runs/performance/raster-precise-recheck",
                   ".venv/bin/python benchmarks/raster_search.py --cases dense-r large-r --variants base balanced-ballot --iterations 200 --output runs/performance/raster-big-recheck",
                   ".venv/bin/python benchmarks/raster_search.py --source-root runs/performance/raster-search-20261127/experiment-source-v2 --variants half cutoff --output runs/performance/raster-rejected-recheck",
                   ".venv/bin/python benchmarks/raster_boundaries.py --output runs/performance/raster-boundaries.json"])
    files = [p for p in DATA.rglob("*.json") if "source" not in str(p.relative_to(DATA))]
    report["raw_json_sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    path = ROOT/"reports/raster-optimization-20261127.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(path)


if __name__ == "__main__":
    main()

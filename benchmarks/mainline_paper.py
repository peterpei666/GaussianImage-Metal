"""Paper representation budgets across every retained mainline execution option."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.paper_full_suite import fingerprint, runtime, save
from benchmarks.paper_products import compare_group, REFERENCES
from benchmarks.live_progress import run_lock, run_logged

BASE = dict(training_engine="gpu", precision="fp32", math_mode="precise", sort_mode="stable",
            training_exp="precise", training_reduction="compact", inference_exp="fast",
            inference_sort="unordered", parameter_cache="on", wait_mode="blocking",
            train_batch=16, raster_mode="balanced")
PROFILES = {
    "current": {},
    "single-step": dict(train_batch=1),
    "batch-4": dict(train_batch=4),
    "batch-8": dict(train_batch=8),
    "stable-reduction": dict(training_reduction="stable"),
    "training-fast-exp": dict(training_exp="fast"),
    "raster-fast": dict(math_mode="raster-fast"),
    "full-fast": dict(math_mode="fast"),
    "unordered-training": dict(sort_mode="unordered"),
    "fast-combined": dict(math_mode="fast", sort_mode="unordered", training_exp="fast"),
    "bf16": dict(precision="bf16", train_batch=1),
    "autograd": dict(training_engine="autograd", train_batch=1),
    "precise-render": dict(inference_exp="precise", inference_sort="stable"),
    "stable-render": dict(inference_sort="stable"),
    "uncached-activations": dict(parameter_cache="off"),
    "spin-wait": dict(wait_mode="spin"),
    "legacy-raster": dict(raster_mode="legacy"),
    "ellipse-only": dict(raster_mode="ellipse"),
    "subgroup16-only": dict(raster_mode="subgroup16"),
    "ballot-only": dict(raster_mode="ballot"),
}
TABLES = {"table1": dict(points=70000, models=["cholesky"], datasets=["kodak", "div2k"]),
          "table3": dict(points=30000, models=["cholesky", "rs"], datasets=["kodak"])}
OPTION_VALUES = {"training_engine": ("gpu", "autograd"), "precision": ("fp32", "bf16"),
    "math_mode": ("precise", "raster-fast", "fast"), "sort_mode": ("stable", "unordered"),
    "training_exp": ("precise", "fast"), "training_reduction": ("stable", "compact"),
    "inference_exp": ("precise", "fast"), "inference_sort": ("stable", "unordered"),
    "parameter_cache": ("on", "off"), "wait_mode": ("blocking", "spin"),
    "train_batch": (1, 4, 8, 16), "raster_mode": ("legacy", "ellipse", "subgroup16", "ballot", "balanced")}


def plan(args, datasets):
    profiles = list(PROFILES) if args.profiles == ["all"] else args.profiles
    iterations, limit = (16, 1) if args.smoke else (50000, args.limit)
    stages = []
    for name in profiles:
        options = {**BASE, **PROFILES[name]}
        for table in args.tables:
            spec = TABLES[table]
            for dataset in spec["datasets"]:
                for model in spec["models"]:
                    reference = REFERENCES.get((spec["points"], dataset+"/"+model), {})
                    if not {"fps", "training_seconds", "psnr", "ms_ssim"} <= reference.keys():
                        raise ValueError(f"No matching paper speed and quality reference: {table}/{dataset}/{model}")
            folder = args.output/name/table
            command = [sys.executable, str(ROOT/"benchmarks/paper_full_suite.py"),
                "--output", str(folder), "--iterations", str(iterations), "--limit", str(limit),
                "--points", str(spec["points"]), "--models", *spec["models"],
                "--datasets", *spec["datasets"],
                "--kodak", str(args.kodak.resolve()), "--div2k", str(args.div2k.resolve()),
                "--threads", str(args.threads), "--rounds", str(args.rounds),
                "--warmup", str(args.warmup), "--batch", str(args.batch),
                "--batches", str(args.batches), "--operator-samples", str(args.operator_samples),
                "--full-gpu-batch"]
            for key, value in options.items(): command += ["--"+key.replace("_", "-"), str(value)]
            scenes = sum(min(limit or len(datasets[name]), len(datasets[name])) for name in spec["datasets"])*len(spec["models"])
            stages.append(dict(profile=name, table=table, options=options, points=spec["points"],
                               models=spec["models"], datasets=spec["datasets"], scenes=scenes, command=command, output=str(folder)))
    return dict(protocol="paper-mainline-speed-references-v2", raster_semantics="upstream-first-256",
        iterations=iterations, smoke=args.smoke, limit=limit, stages=stages,
        scenes=sum(s["scenes"] for s in stages),
        training_steps=iterations*sum(s["scenes"] for s in stages),
        code_sha256=fingerprint(), runtime=runtime(), datasets=datasets,
        coverage={key: sorted({str(s["options"][key]) for s in stages}) for key in OPTION_VALUES},
        scope="Speed-reference rows only: Table 1 70K Cholesky on Kodak/DIV2K X2; Table 3 30K Cholesky/RS on Kodak only. Excludes DIV2K 30K (quality-only Table 5), codec/QAT, extra ablations and 24MP.",
        phase_order="All official measurements across all profiles/tables, then all auxiliary diagnostics",
        paper_url="https://arxiv.org/html/2403.08551v5")


def collect(args, manifest):
    rows, option_comparisons = [], []
    measured = diagnosed = 0
    for stage in manifest["stages"]:
        path = Path(stage["output"])/"summary.json"
        if not path.exists(): continue
        summary = json.loads(path.read_text())
        measured += bool(summary["measurements_complete"])
        diagnosed += bool(summary["diagnostics_complete"])
        for group, values in summary["groups"].items():
            rows.append({**compare_group(stage["points"], group, values, summary["full_corpus"], manifest["iterations"]),
                         "profile": stage["profile"], "table": stage["table"], "group": group})
    for row in rows:
        baseline = next((b for b in rows if b["profile"] == "current" and b["table"] == row["table"] and b["group"] == row["group"]), None)
        if baseline and row["observed"]["completed"] == baseline["observed"]["completed"]:
            a, b = baseline["observed"], row["observed"]
            option_comparisons.append(dict(profile=row["profile"], table=row["table"], group=row["group"],
                training_speedup=a["mean_training_seconds"]/b["mean_training_seconds"],
                rendering_speedup=b["mean_image_fps"]/a["mean_image_fps"],
                psnr_delta=b["mean_psnr"]-a["mean_psnr"], ms_ssim_delta=b["mean_ms_ssim"]-a["mean_ms_ssim"]))
    result = dict(complete=measured == len(manifest["stages"]) and (args.measure_only or diagnosed == len(manifest["stages"])),
        measurement_stages=measured, diagnostic_stages=diagnosed, stages=len(manifest["stages"]),
        smoke=manifest["smoke"], raster_semantics=manifest["raster_semantics"],
        paper_comparisons=rows, option_comparisons=option_comparisons,
        memory="Official measurement process RSS/Metal only; diagnostics remain separate",
        hardware="Apple Metal completed CPU output differs from the paper V100 asynchronous CUDA output")
    save(args.output/"comparison.json", result)
    flat = [dict(profile=r["profile"], table=r["table"], group=r["group"],
                 **r["observed"], paper_psnr=r["paper"]["psnr"], paper_ms_ssim=r["paper"]["ms_ssim"],
                 paper_fps=r["paper"]["fps"], paper_training_seconds=r["paper"]["training_seconds"],
                 psnr_delta_db=r.get("psnr_delta_db"), ms_ssim_delta=r.get("ms_ssim_delta"),
                 fps_percent_of_paper=r.get("fps_percent_of_paper"),
                 training_speed_vs_paper=r.get("training_speed_vs_paper"),
                 paper_comparison_complete=r["comparison_complete"]) for r in rows]
    if flat:
        with (args.output/"comparison.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    return result


def main(args):
    args.output = args.output.resolve()
    if "all" in args.profiles and args.profiles != ["all"]: raise ValueError("Use all alone or list profile names")
    if len(set(args.profiles)) != len(args.profiles): raise ValueError("Duplicate profiles")
    if len(set(args.tables)) != len(args.tables): raise ValueError("Duplicate tables")
    preflight = subprocess.run([sys.executable, str(ROOT/"benchmarks/paper_full_suite.py"), "--dry-run",
        "--kodak", str(args.kodak.resolve()), "--div2k", str(args.div2k.resolve()),
        "--datasets", *sorted({d for table in args.tables for d in TABLES[table]["datasets"]})],
        cwd=ROOT, capture_output=True, text=True, check=True)
    manifest = plan(args, json.loads(preflight.stdout)["identity"]["datasets"])
    if args.dry_run:
        print(json.dumps(dict(training_started=False, diagnostics_requested=not args.measure_only, **manifest), indent=2)); return
    with run_lock(args.output):
        path = args.output/"mainline_manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Source, input, settings or selected profiles changed; use a new --output")
        save(path, manifest)
        phases = ["measure"] if args.measure_only else ["measure", "diagnose"]
        for phase in phases:
            for index, stage in enumerate(manifest["stages"], 1):
                print(f"[{phase} {index}/{len(manifest['stages'])}] {stage['profile']}/{stage['table']}", flush=True)
                Path(stage["output"]).mkdir(parents=True, exist_ok=True)
                run_logged(stage["command"]+["--phase", phase], Path(stage["output"])/f"{phase}-suite.log", cwd=ROOT)
                collect(args, manifest)
        print("Saved", args.output/"comparison.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT/"runs/paper-mainline-options-20261127")
    p.add_argument("--kodak", type=Path, default=ROOT/"dataset/kodak")
    p.add_argument("--div2k", type=Path, default=ROOT/"dataset/DIV2K_valid_LR_bicubic/X2")
    p.add_argument("--profiles", nargs="+", choices=["all", *PROFILES], default=["all"])
    p.add_argument("--tables", nargs="+", choices=TABLES, default=list(TABLES))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke", action="store_true", help="16 steps, first image of each dataset; never a paper result")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--measure-only", action="store_true", help="Defer diagnostics; later run without this flag in the same output")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--operator-samples", type=int, default=3)
    a = p.parse_args()
    if min(a.threads, a.rounds, a.batch, a.batches, a.operator_samples) < 1 or min(a.limit, a.warmup) < 0: p.error("Invalid counts")
    main(a)

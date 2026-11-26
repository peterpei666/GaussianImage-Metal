"""Long training with fixed-weight forward comparisons at regular checkpoints."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from gaussianimage import _load_image, _model, _read_checkpoint, _save_checkpoint
from gsplat import backend
from gsplat.training import MetalTrainer
from gsplat.rendering import MetalRenderer
from benchmarks.raster_search import CASES
from benchmarks.concentration_audit import occupancy
from benchmarks.large_image_metrics import full_resolution_metrics


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


@torch.no_grad()
def evaluate(model, target, step, quality):
    rows, reference = {}, None
    modes = ["baseline", "balanced"] if (step//2000)%2 else ["balanced", "baseline"]
    for mode in modes:
        with backend.use_metal_options(forward_mode=mode):
            for _ in range(30): model()
            samples = []
            for _ in range(60):
                start = perf_counter(); image = model()["render"]; samples.append(perf_counter()-start)
            events = []
            with backend.profile_kernels(events.append): model()
            native = next(e for e in events if e["name"] == "resident_forward")
            row = dict(mean_ms=statistics.mean(samples)*1000, samples_seconds=samples,
                       dispatches=native["dispatches"], submissions=native["submissions"],
                       synchronizations=native["synchronizations"], retries=native["capacity_retries"],
                       fixed_tile_id_bytes=native["fixed_tile_id_bytes"])
            if reference is None: reference = image.clone()
            row["difference_from_other_mode"] = float((image-reference).abs().max())
            if quality: row["quality"] = full_resolution_metrics(image, target)
            with MetalRenderer(model) as renderer:
                batches = [renderer.benchmark_full(16) for _ in range(3)]
                row["gpu_batches"] = batches
                row["batch_error"] = float((renderer.readback()-image).abs().max())
            rows[mode] = row
    if quality:
        with backend.use_metal_options(raster_mode="legacy", forward_mode="baseline"):
            image = model()["render"]
            rows["legacy_quality"] = full_resolution_metrics(image, target)
    rows["occupancy"] = occupancy(model, 4 if quality else 0)
    rows["process_lifetime_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--steps", type=int, default=20017)
    p.add_argument("--interval", type=int, default=2000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.manual_seed(271127)
    os.environ["GSPLAT_METAL_PROFILE_MODE"] = "production"
    case = CASES[args.case]; target = _load_image(ROOT/case["image"])
    config = dict(model=case["model"], points=case["points"], quantized=False, size=[target.shape[-1], target.shape[-2]])
    model = _model(config, config["size"])
    if case.get("checkpoint"):
        state, config = _read_checkpoint(ROOT/case["checkpoint"])
        model = _model(config, config["size"]); model.load_state_dict(state)
        resume = (ROOT/case["checkpoint"]).parent/"resume.pt"
        if resume.exists():
            values = torch.load(resume, map_location="cpu", weights_only=True)
            model.optimizer.load_state_dict(values["optimizer"]); model.scheduler.load_state_dict(values["scheduler"])
    result = dict(case=args.case, model=config["model"], points=config["points"], size=config["size"],
                  steps=args.steps, seed=271127, checkpoints=[], training_blocks=[], complete=False)
    with backend.use_backend("metal"), backend.use_metal_options():
        result["checkpoints"].append(dict(step=0, **evaluate(model, target, 0, False)))
        with MetalTrainer(model, target) as trainer:
            # Sorting on the CPU is not permitted in the balanced long run.
            def no_cpu_sort(): raise AssertionError("Unexpected CPU sort during balanced soak")
            trainer._state.sort_indices = no_cpu_sort
            endpoints = sorted(set([*range(args.interval, args.steps+1, args.interval), args.steps]))
            for end in endpoints:
                while trainer._completed_steps < end:
                    count = min(16, end-trainer._completed_steps)
                    events = []
                    diagnostic = trainer._completed_steps+count == end
                    start = perf_counter()
                    if diagnostic:
                        with backend.profile_kernels(events.append): losses = trainer.step_many(count, profile_batches=True)
                    else: losses = trainer.step_many(count)
                    seconds = perf_counter()-start
                    result["training_blocks"].append(dict(last=trainer._completed_steps, steps=count,
                        seconds=seconds, diagnostic=diagnostic, loss_min=min(float(x) for x, _ in losses),
                        loss_max=max(float(x) for x, _ in losses), events=events))
                values = trainer.snapshot(gradients=True)
                assert all(torch.isfinite(x).all() for x in values.values()), end
                trainer.sync()
                metrics = evaluate(model, target, end, end == args.steps)
                row = dict(step=end, lr=trainer.group["lr"], **metrics)
                result["checkpoints"].append(row)
                save(args.output, result)
                recent = [r for r in result["training_blocks"] if r["last"] > end-args.interval and not r["diagnostic"]]
                print(json.dumps(dict(case=args.case, step=end,
                    train_ms=sum(r["seconds"] for r in recent)/sum(r["steps"] for r in recent)*1000,
                    baseline_ms=row["baseline"]["mean_ms"], balanced_ms=row["balanced"]["mean_ms"],
                    dispatches=row["balanced"]["dispatches"], bbox_max=row["occupancy"]["bbox_max"])), flush=True)
        config.update(forward_mode="balanced", steps=args.steps)
        _save_checkpoint(args.output.with_suffix(".pt"), config, model)
    result["complete"] = True
    save(args.output, result)


if __name__ == "__main__": main()

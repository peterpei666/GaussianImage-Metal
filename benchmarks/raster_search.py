"""Measure independent raster changes and combinations using training quality."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "base": "legacy", "gpu": "gpu_all", "ellipse": "ellipse", "subgroup": "subgroup16",
    "half": "half_stage", "cutoff": "cutoff", "ballot": "ballot",
    "gpu-ellipse": "gpu_all,ellipse", "gpu-subgroup": "gpu_all,subgroup16",
    "balanced": "gpu_all,ellipse,subgroup16",
    "balanced-half": "gpu_all,ellipse,subgroup16,half_stage",
    "aggressive": "gpu_all,ellipse,subgroup16,cutoff",
    "all": "gpu_all,ellipse,subgroup16,half_stage,cutoff",
    "balanced-ballot": "gpu_all,ellipse,subgroup16,ballot",
}
CASES = {
    "kodak-c": dict(image="dataset/kodak/kodim01.png", model="cholesky", points=30000),
    "kodak-r": dict(image="dataset/kodak/kodim05.png", model="rs", points=30000),
    "div-c": dict(image="dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", model="cholesky", points=70000),
    "div-r": dict(image="dataset/DIV2K_valid_LR_bicubic/X2/0803x2.png", model="rs", points=50000),
    "dense-r": dict(image="dataset/big_images/IMG_0960.JPG", model="rs", points=100000,
                    checkpoint="runs/paper-products-final-20261126/big-images/IMG_0960/100000/step_20000/gaussian_model.pth.tar"),
    "large-c": dict(image="dataset/big_images/8037.JPG", model="cholesky", points=50000),
    "large-r": dict(image="dataset/big_images/8037.JPG", model="rs", points=200000,
                    checkpoint="runs/paper-products-final-20261126/big-images/8037/200000/step_20000/gaussian_model.pth.tar"),
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def worker(args):
    source = (args.source_root or ROOT).resolve()
    sys.path.insert(0, str(source))
    import resource
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint, _save_checkpoint
    from gsplat import backend
    from gsplat.training import MetalTrainer
    from gsplat.rendering import MetalRenderer
    # Metrics are independent of the renderer source snapshot.
    sys.path.append(str(ROOT))
    from benchmarks.large_image_metrics import full_resolution_metrics

    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1); torch.manual_seed(args.seed)
    mode = VARIANTS[args.variant]
    os.environ["GSPLAT_METAL_RASTER"] = mode
    case = CASES[args.case]
    target = _load_image(ROOT/case["image"])
    config = dict(model=case["model"], points=args.points or case["points"], quantized=False,
                  size=[target.shape[-1], target.shape[-2]])
    model = _model(config, config["size"])
    resumed = False
    if case.get("checkpoint") and not args.fresh:
        weights, config = _read_checkpoint(ROOT/case["checkpoint"])
        model = _model(config, config["size"])
        model.load_state_dict(weights)
        continuation = (ROOT/case["checkpoint"]).parent/"resume.pt"
        if continuation.exists():
            state = torch.load(continuation, weights_only=True, map_location="cpu")
            model.optimizer.load_state_dict(state["optimizer"]); model.scheduler.load_state_dict(state["scheduler"])
            resumed = True
    initial_optimizer = deepcopy(model.optimizer.state_dict())
    initial_scheduler = deepcopy(model.scheduler.state_dict())
    digest = hashlib.sha256()
    for path in sorted([*source.glob("*.py"), *(source/"gsplat").rglob("*")]):
        if path.is_file() and path.suffix in (".py", ".inc", ".h", ".mm", ".cpp"):
            digest.update(str(path.relative_to(source)).encode()); digest.update(path.read_bytes())
    result = dict(case=args.case, variant=args.variant, raster_flags=mode, model=config["model"], code_sha256=digest.hexdigest(),
                  points=config["points"], size=config["size"], iterations=args.iterations, seed=args.seed,
                  resumed=resumed, source_root=str(source), threads=args.threads,
                  options=dict(math_mode=args.math_mode, sorting="unordered", training_exp=args.training_exp, inference_exp="fast"))
    context = result["options"]

    @torch.no_grad()
    def forward_timing():
        for _ in range(args.warmup): model()
        samples = []
        for _ in range(args.frames):
            start = perf_counter(); model(); samples.append(perf_counter()-start)
        return dict(mean_ms=statistics.mean(samples)*1000, median_ms=statistics.median(samples)*1000,
                    fps=1/statistics.mean(samples), samples_seconds=samples)

    with backend.use_backend("metal"), backend.use_metal_options(**context):
        result["initial_forward"] = forward_timing()
        trainer = MetalTrainer(model, target)
        for _ in range(3): trainer.step()
        trainer.close(sync=False)
        model.optimizer.load_state_dict(initial_optimizer); model.scheduler.load_state_dict(initial_scheduler)
        del trainer
        losses, blocks = [], []
        with MetalTrainer(model, target) as trainer:
            for start in range(0, args.iterations, 16):
                count = min(16, args.iterations-start)
                started = perf_counter(); values = trainer.step_many(count); elapsed = perf_counter()-started
                blocks.append(dict(first=start+1, steps=count, seconds=elapsed))
                losses.extend(float(loss) for loss, _ in values)
        elapsed = sum(block["seconds"] for block in blocks)
        result["training"] = dict(seconds=elapsed, ms_per_step=elapsed/args.iterations*1000,
                                  steps_per_second=args.iterations/elapsed, blocks=blocks,
                                  first_loss=losses[0], final_loss=losses[-1])
        result["final_forward"] = forward_timing()
        with torch.no_grad():
            native = model()["render"]
            torch.set_num_threads(args.metric_threads)
            result["quality"] = full_resolution_metrics(native, target)
            reference_options = dict(math_mode="precise", sorting="stable", training_exp="precise",
                                     inference_exp="precise", inference_sort="stable")
            if hasattr(backend, "_raster_flags"): reference_options["raster_mode"] = "legacy"
            with backend.use_metal_options(**reference_options):
                reference = model()["render"]
                result["reference_quality"] = full_resolution_metrics(reference, target)
            difference = native-reference
            result["renderer_difference"] = dict(max_abs=float(difference.abs().max()), rms=float(difference.square().mean().sqrt()))
            del reference, difference
            torch.set_num_threads(args.threads)
            with MetalRenderer(model) as renderer:
                renderer.benchmark_full(args.batch)
                result["gpu_batches"] = [renderer.benchmark_full(args.batch) for _ in range(3)]
                actual = renderer.readback()
                result["batch_difference"] = float((actual-native).abs().max())
            del native
        config.update(raster_mode=args.variant, raster_flags=mode)
        _save_checkpoint(args.output.with_suffix(".pt"), config, model)
        result["weights_sha256"] = hashlib.sha256(args.output.with_suffix(".pt").read_bytes()).hexdigest()
        # One separate diagnostic step, after all official timing and quality.
        events = []
        diagnostic = MetalTrainer(model, target)
        os.environ["GSPLAT_METAL_PROFILE_MODE"] = "counters"
        with backend.profile_kernels(events.append): diagnostic.step()
        diagnostic.close(sync=False)
        result["diagnostics"] = events
        result["process_lifetime_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save(args.output, result)
    print(json.dumps(dict(case=args.case, variant=args.variant, steps=args.iterations,
                         train_ms=result["training"]["ms_per_step"], forward_ms=result["final_forward"]["mean_ms"],
                         psnr=result["quality"]["psnr"], ms_ssim=result["quality"]["ms_ssim"],
                         reference_psnr=result["reference_quality"]["psnr"])), flush=True)


def run(args):
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        for variant in args.variants:
            path = args.output/f"{case}-{variant}-s{args.seed}.json"
            if path.exists() and args.resume:
                rows.append(json.loads(path.read_text())); continue
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--case", case,
                       "--variant", variant, "--output", str(path), "--iterations", str(args.iterations),
                       "--frames", str(args.frames), "--warmup", str(args.warmup), "--threads", str(args.threads),
                       "--metric-threads", str(args.metric_threads), "--seed", str(args.seed), "--batch", str(args.batch)]
            command += ["--math-mode", args.math_mode, "--training-exp", args.training_exp]
            if args.source_root: command += ["--source-root", str(args.source_root.resolve())]
            if args.points: command += ["--points", str(args.points)]
            if args.fresh: command += ["--fresh"]
            subprocess.run(command, check=True, cwd=ROOT)
            rows.append(json.loads(path.read_text()))
            save(args.output/"results.json", dict(complete=False, rows=rows))
    save(args.output/"results.json", dict(complete=True, rows=rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=CASES, default=["kodak-c", "kodak-r", "div-c", "div-r"])
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=["base", "gpu", "ellipse", "subgroup", "ballot", "balanced-ballot"])
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--frames", type=int, default=40)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--metric-threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--math-mode", choices=("precise", "fast"), default="fast")
    p.add_argument("--training-exp", choices=("precise", "fast"), default="fast")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--points", type=int)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--source-root", type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    p.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    a = p.parse_args()
    if min(a.iterations, a.frames, a.warmup, a.threads, a.metric_threads, a.batch) < 1: p.error("counts must be positive")
    if a.worker: worker(a)
    else: a.output=a.output.resolve(); run(a)

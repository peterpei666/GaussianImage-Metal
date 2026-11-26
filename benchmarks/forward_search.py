"""Frozen-weight, interleaved full-forward and GPU-batch raster experiments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
OLD = "runs/performance/raster-search-20261127"
CASES = {
    "kodak-c": (f"{OLD}/final-common-precise/kodak-c-balanced-ballot-s1.pt", "dataset/kodak/kodim01.png"),
    "kodak-r": (f"{OLD}/final-common-precise/kodak-r-balanced-ballot-s1.pt", "dataset/kodak/kodim05.png"),
    "div-c": (f"{OLD}/final-common-precise/div-c-balanced-ballot-s1.pt", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png"),
    "div-r": (f"{OLD}/final-common-precise/div-r-balanced-ballot-s1.pt", "dataset/DIV2K_valid_LR_bicubic/X2/0803x2.png"),
    "large-c": (f"{OLD}/large-cholesky/large-c-balanced-ballot-s1.pt", "dataset/big_images/8037.JPG"),
    "large-r": (f"{OLD}/final-big-rs/large-r-balanced-ballot-s1.pt", "dataset/big_images/8037.JPG"),
    "dense-r": (f"{OLD}/final-big-rs/dense-r-balanced-ballot-s1.pt", "dataset/big_images/IMG_0960.JPG"),
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def stats(values):
    return dict(mean_ms=statistics.mean(values)*1000, median_ms=statistics.median(values)*1000,
                p95_ms=sorted(values)[int(.95*(len(values)-1))]*1000, seconds=values)


def worker(args):
    source = (args.source_root or ROOT).resolve()
    sys.path.insert(0, str(source))
    import torch
    from gaussianimage import _model, _read_checkpoint, _load_image
    from gsplat import backend
    from gsplat.rendering import MetalRenderer
    sys.path.append(str(ROOT))
    from benchmarks.large_image_metrics import full_resolution_metrics
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    checkpoint, image = CASES[args.case]
    state, config = _read_checkpoint(ROOT/checkpoint)
    model = _model(config, config["size"]); model.load_state_dict(state); model.eval()
    target = _load_image(ROOT/image)
    result = dict(case=args.case, model=config["model"], points=config["points"], size=config["size"],
                  checkpoint=checkpoint, checkpoint_sha256=hashlib.sha256((ROOT/checkpoint).read_bytes()).hexdigest(),
                  source_root=str(source), rows=[])
    digest = hashlib.sha256()
    for path in sorted([*source.glob("*.py"), *(source/"gsplat").rglob("*")]):
        if path.is_file() and path.suffix in (".py", ".inc", ".h", ".mm", ".cpp"):
            digest.update(str(path.relative_to(source)).encode()); digest.update(path.read_bytes())
    result["code_sha256"] = digest.hexdigest()
    with backend.use_backend("metal"), torch.no_grad():
        images = None
        for repeat in range(args.rounds):
            modes = args.modes if repeat%2 == 0 else list(reversed(args.modes))
            for mode in modes:
                os.environ["GSPLAT_METAL_FORWARD"] = mode
                with backend.use_metal_options():
                    for _ in range(args.warmup): model()
                    samples = []
                    for _ in range(args.frames):
                        start = perf_counter(); actual = model()["render"]; samples.append(perf_counter()-start)
                    row = dict(mode=mode, repeat=repeat, full=stats(samples))
                    if repeat == 0:
                        if images is None: images = actual.clone()
                        delta = actual-images
                        row["difference"] = dict(max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()))
                        row["quality"] = full_resolution_metrics(actual, target)
                    with MetalRenderer(model) as renderer:
                        renderer.benchmark_full(args.batch)
                        batches = [renderer.benchmark_full(args.batch) for _ in range(args.batches)]
                        row["batches"] = batches
                        row["batch_max_abs"] = float((renderer.readback()-actual).abs().max())
                    assert torch.isfinite(actual).all()
                    result["rows"].append(row)
                    print(json.dumps(dict(case=args.case, mode=mode, repeat=repeat,
                                          full_ms=row["full"]["mean_ms"],
                                          gpu_ms=statistics.median(b["full_gpu_seconds"] for b in batches)*1000)), flush=True)
        result["summary"] = {}
        for mode in args.modes:
            rows = [r for r in result["rows"] if r["mode"] == mode]
            result["summary"][mode] = dict(full=stats([s for r in rows for s in r["full"]["seconds"]]),
                gpu=stats([b["full_gpu_seconds"] for r in rows for b in r["batches"]]),
                quality=rows[0]["quality"], difference=rows[0]["difference"],
                max_batch_error=max(r["batch_max_abs"] for r in rows))
    save(args.output, result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--modes", nargs="+", default=["baseline", "balanced"])
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--batches", type=int, default=3)
    p.add_argument("--source-root", type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    args = p.parse_args()
    if min(args.rounds, args.warmup, args.frames, args.batch, args.batches) < 1: p.error("counts must be positive")
    if args.worker: worker(args); return
    args.output = args.output.resolve(); args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in args.cases:
        path = args.output/f"{case}.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--case", case, "--output", str(path),
                   "--modes", *args.modes, "--rounds", str(args.rounds), "--frames", str(args.frames),
                   "--warmup", str(args.warmup), "--batch", str(args.batch), "--batches", str(args.batches)]
        if args.source_root: command += ["--source-root", str(args.source_root.resolve())]
        subprocess.run(command, check=True, cwd=ROOT)
        rows.append(json.loads(path.read_text()))
        save(args.output/"results.json", dict(complete=False, rows=rows))
    save(args.output/"results.json", dict(complete=True, rows=rows))


if __name__ == "__main__": main()

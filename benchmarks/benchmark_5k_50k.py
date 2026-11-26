"""Train fresh 5K models and benchmark independent, verified 50K checkpoints."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean, median
import subprocess
import sys
from time import perf_counter

from paper_full_suite import ROOT, fingerprint, save, sha256

DEFAULT_SOURCE = ROOT / "runs/paper-tables3-5-30k-isolated"
DATASETS = {
    "kodak": ("dataset/kodak", [f"kodim{i:02d}" for i in range(1, 25)]),
    "div2k": ("dataset/DIV2K_valid_LR_bicubic/X2", [f"{i:04d}x2" for i in range(801, 901)]),
}


def percentile(values, q):
    ordered = sorted(values)
    index = q * (len(ordered) - 1)
    lo = int(index)
    fraction = index - lo
    return ordered[lo] * (1 - fraction) + ordered[min(lo + 1, len(ordered) - 1)] * fraction


def worker(args):
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint, _save_checkpoint
    from gsplat import backend
    from gsplat.training import MetalTrainer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1)
    folder, names = DATASETS[args.dataset]
    image = ROOT / folder / (args.scene + ".png")
    target = _load_image(image).contiguous()
    size = (target.shape[-1], target.shape[-2])
    scene_dir = Path(args.dataset, args.model, args.scene)
    output = args.output / scene_dir
    with backend.use_backend("metal"), backend.use_metal_options(wait_mode="blocking"):
        if args.phase == "train":
            for _ in range(names.index(args.scene)):
                torch.rand(30000, 2)
                if args.model == "cholesky":
                    torch.rand(30000, 3)
                else:
                    torch.rand(30000, 2)
                    torch.rand(30000, 1)
                torch.rand(30000, 3)

            config = dict(model=args.model, points=30000, quantized=False, iterations=5000,
                          size=list(size), seed=1, image_index=names.index(args.scene),
                          training_precision="fp32", metal_math="precise", metal_sort="stable")
            begin = perf_counter()
            model = _model(config, size).train()
            with MetalTrainer(model, target) as trainer:
                start = perf_counter()
                while trainer.steps < 5000:
                    if args.train_batch == 1:
                        loss, psnr = trainer.step()
                    else:
                        loss, psnr = trainer.step_many(min(args.train_batch, 5000 - trainer.steps))[-1]
                loop_seconds = perf_counter() - start
            ready_seconds = perf_counter() - begin
            output.mkdir(parents=True, exist_ok=True)
            _save_checkpoint(output / "fresh-5000.pth.tar", config, model)
            save(output / "train.json", dict(steps=5000, batch=args.train_batch,
                 loop_seconds=loop_seconds, ready_seconds=ready_seconds, steps_per_second=5000 / loop_seconds,
                 final_loss=loss.item(), last_step_psnr_db=psnr))
        else:
            checkpoint = args.source / scene_dir / "gaussian_model.pth.tar"
            measurement = json.loads(checkpoint.with_name("measurement.json").read_text())
            expected = measurement["identity"]["config"]
            digest = sha256(checkpoint)
            if (expected["iterations"] != 50000 or expected["model"] != args.model or
                    digest != measurement["checkpoint_sha256"] or
                    sha256(image) != measurement["identity"]["image_sha256"]):
                raise ValueError(f"50K checkpoint or image provenance mismatch: {checkpoint}")

            state, config = _read_checkpoint(checkpoint)
            model = _model(config, size).eval()
            model.load_state_dict(state)
            samples = []
            block_fps = []
            with torch.no_grad():
                model()
                for _ in range(args.warmup):
                    model()
                for _ in range(args.rounds):
                    block_start = perf_counter()
                    for _ in range(args.frames):
                        start = perf_counter()
                        frame = model()["render"]
                        samples.append((perf_counter() - start) * 1e6)
                    block_fps.append(args.frames / (perf_counter() - block_start))
            if sha256(checkpoint) != digest:
                raise RuntimeError(f"Source checkpoint changed during timing: {checkpoint}")
            save(output / "render.json", dict(checkpoint=str(checkpoint), checkpoint_sha256=digest,
                 checkpoint_steps=50000, output="completed CPU tensor", median_us=median(samples),
                 mean_us=fmean(samples), p95_us=percentile(samples, .95), fps=fmean(block_fps),
                 sampled_us=samples, block_fps=block_fps, shape=list(frame.shape)))


def run(args):
    jobs = [(dataset, model, scene) for dataset, (_, names) in DATASETS.items()
            if args.dataset in ("all", dataset) for model in ("cholesky", "rs")
            if args.model in ("all", model) for scene in names[:args.limit or None]]
    phases = ("train", "render") if args.phase == "both" else (args.phase,)
    if "render" in phases:
        if json.loads((args.source / "manifest.json").read_text())["iterations"] != 50000:
            raise ValueError("--source must point to the original 50K run")
    for dataset, model, scene in jobs:
        folder = ROOT / DATASETS[dataset][0]
        source = args.source / dataset / model / scene
        required = [folder / (scene + ".png")]
        if "render" in phases:
            required += [source / name for name in ("gaussian_model.pth.tar", "measurement.json")]
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)

    if args.output.is_relative_to(args.source):
        raise ValueError("--output must be outside the original 50K run")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", dict(jobs=jobs, phases=phases, source=str(args.source),
         training_steps=5000, train_batch=args.train_batch, frames=args.frames, rounds=args.rounds,
         extra_render_warmup=args.warmup, code_sha256=fingerprint()))
    results = defaultdict(lambda: defaultdict(list))
    for phase in phases:
        for index, (dataset, model, scene) in enumerate(jobs, 1):
            command = [sys.executable, __file__, "--worker", "--phase", phase, "--scene", scene,
                       "--dataset", dataset, "--model", model, "--output", str(args.output),
                       "--source", str(args.source), "--train-batch", str(args.train_batch),
                       "--frames", str(args.frames), "--rounds", str(args.rounds),
                       "--warmup", str(args.warmup)]
            subprocess.run(command, check=True)
            record = json.loads((args.output / dataset / model / scene / f"{phase}.json").read_text())
            results[f"{dataset}/{model}"][phase].append(record)
            message = (f"{record['loop_seconds']:.3f} s" if phase == "train"
                       else f"{record['median_us']:.1f} us median")
            print(f"[{phase} {index}/{len(jobs)}] {dataset}/{model}/{scene}  {message}", flush=True)
    summary = {}
    for group, phases in results.items():
        row = summary[group] = {}
        for phase, records in phases.items():
            keys = ("loop_seconds", "ready_seconds", "steps_per_second") if phase == "train" else (
                "median_us", "mean_us", "p95_us", "fps")
            row[phase] = {"scenes": len(records), **{k: fmean(r[k] for r in records) for k in keys}}
    save(args.output / "summary.json", summary)
    print(args.output / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dataset", choices=("all", "kodak", "div2k"), default="all")
    parser.add_argument("--model", choices=("all", "cholesky", "rs"), default="all")
    parser.add_argument("--phase", choices=("both", "train", "render"), default="both")
    parser.add_argument("--limit", type=int, default=0, help="Per dataset; 0 runs every image")
    parser.add_argument("--train-batch", type=int, choices=(1, 4, 8, 16), default=8)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=0, help="Extra frames after the initial render")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scene", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.frames, args.rounds) < 1 or min(args.limit, args.warmup) < 0:
        parser.error("Invalid sample counts")
    args.source = args.source.resolve()
    if args.output is None:
        args.output = ROOT / "runs" / datetime.now().strftime("metal-5k-50k-%Y%m%d-%H%M%S")
    args.output = args.output.resolve()
    (worker if args.worker else run)(args)


if __name__ == "__main__":
    main()

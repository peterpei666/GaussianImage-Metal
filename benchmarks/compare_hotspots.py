"""Paired Metal measurements against a source snapshot (including uncommitted files)."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SCENES = (("kodak", "dataset/kodak/kodim01.png", "kodim01"),
          ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "0801x2"))


def measure(args):
    os.environ["GI_BENCH_SOURCE_ROOT"] = str(args.source.resolve())
    from deep_profile import MetalRenderer, MetalTrainer, NativeForward, _load_image, _model, _read_checkpoint
    from gsplat import backend
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    records = {}
    for dataset, path, tag in SCENES:
        target = _load_image(ROOT / path)
        for kind, trained in (("cholesky", True), ("cholesky", False), ("rs", False)):
            torch.manual_seed(1)
            model = _model(dict(model=kind, points=30000, quantized=False), (target.shape[3], target.shape[2]))
            if trained:
                checkpoint = ROOT / f"runs/reproduction/metal-precise-{tag}/step-1000.pth.tar"
                model.load_state_dict(_read_checkpoint(checkpoint)[0])
            name = f"{dataset}-{kind}-{'trained' if trained else 'initial'}"
            row = {}
            with backend.use_backend("metal"), torch.no_grad():
                with MetalRenderer(model) as renderer:
                    for _ in range(5):
                        renderer.benchmark(16)
                    row["raster_gpu"] = [renderer.benchmark(16)["prepared_gpu_seconds"]*1000
                                         for _ in range(args.samples)]
                for _ in range(20):
                    model()
                row["model_wall"] = []
                for _ in range(args.samples):
                    start = perf_counter()
                    model()
                    row["model_wall"].append((perf_counter()-start)*1000)
                forward = NativeForward(model)
                trainer = MetalTrainer(model, target)
                for phase, obj in (("forward", forward), ("train", trainer)):
                    for _ in range(20):
                        obj.step()
                    wall, gpu = [], []
                    for _ in range(args.samples):
                        start = perf_counter()
                        obj.step()
                        wall.append((perf_counter()-start)*1000)
                        gpu.append(obj._state.profile()[0].summary.gpu_seconds*1000)
                    row[phase+"_wall"] = wall
                    row[phase+"_gpu"] = gpu
                row["resources_bytes"] = trainer._state.profile()[0].summary.buffer_bytes
                os.environ["GSPLAT_METAL_PROFILE_MODE"] = "counters"
                stages = {}
                with backend.profile_kernels(lambda event: None):
                    for _ in range(12):
                        trainer.step()
                        profile = trainer._state.profile()[0]
                        for key, value in enumerate(profile.stages):
                            if value:
                                stages.setdefault(key, []).append(value*1000)
                row["stages_ms"] = stages
                trainer.close(sync=False)
                forward.close()
            records[name] = row
            print(name, {k: round(statistics.median(v), 3) for k, v in row.items()
                         if isinstance(v, list)}, flush=True)
            args.output.write_text(json.dumps(records) + "\n")
            if args.quick:
                return


def measure_outcomes(args):
    import hashlib
    from gaussianimage import _load_image, _metrics, _model
    from gsplat import backend
    from gsplat.training import MetalTrainer
    from utils import loss_fn
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    records = {}
    for dataset, path, _ in SCENES:
        target = _load_image(ROOT / path)
        size = target.shape[3], target.shape[2]
        for kind in (("cholesky", "rs", "3dgs") if args.round_index == 0 else ("3dgs",)):
            torch.manual_seed(1)
            model = _model(dict(model=kind, points=30000, sh_degree=3, quantized=False), size)
            row = {}
            with backend.use_backend("metal"):
                if kind != "3dgs":
                    with MetalTrainer(model, target) as trainer:
                        for _ in range(1000):
                            trainer.step()
                    with torch.no_grad():
                        image = model()["render"]
                    row.update(_metrics(image, target))
                    row["render_sha256"] = hashlib.sha256(image.numpy().tobytes()).hexdigest()
                    weights = b"".join(p.detach().numpy().tobytes() for p in model.parameters())
                    row["weights_sha256"] = hashlib.sha256(weights).hexdigest()
                else:
                    with torch.no_grad():
                        row["render_ms"] = sample_wall(model, args.samples)
                    image = model()["render"]
                    loss = loss_fn(image, target, model.loss_type)
                    loss.backward()
                    if args.round_index == 0:
                        tensors = {"image": image.detach(), "loss": loss.detach(),
                                   "gradient": torch.cat([p.grad.flatten() for p in model.parameters()])}
                        checkpoint = args.output.parent / f"{dataset}-3d-reference.pt"
                        if args.version == "baseline":
                            torch.save(tensors, checkpoint)
                        else:
                            reference = torch.load(checkpoint, weights_only=True)
                            row["errors"] = {}
                            for key, value in tensors.items():
                                diff = (value-reference[key]).double()
                                row["errors"][key] = {
                                    "max_abs": diff.abs().max().item(),
                                    "relative_l2": (diff.norm()/reference[key].double().norm()).item(),
                                }
                    model.optimizer.zero_grad(set_to_none=True)
                    row["train_ms"] = sample_wall(lambda: model.train_iter(target), args.samples)
                    with torch.no_grad():
                        row.update(_metrics(model()["render"], target))
            records[f"{dataset}-{kind}"] = row
            args.output.write_text(json.dumps(records, indent=2)+"\n")
            print(args.version, args.round_index, dataset, kind, row["psnr"], flush=True)


def sample_wall(action, samples):
    for _ in range(8):
        action()
    elapsed = []
    for _ in range(samples):
        start = perf_counter()
        action()
        elapsed.append((perf_counter()-start)*1000)
    return elapsed


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(args.rounds):
        versions = [("baseline", args.baseline), ("optimized", ROOT)]
        for version, source in (reversed(versions) if i % 2 else versions):
            run = [sys.executable, str(Path(__file__).resolve()), "--source", str(source),
                   "--samples", str(args.samples), "--output", str(args.output / f"{version}-{i}.json")]
            if args.outcomes:
                run.extend(["--outcomes", "--round-index", str(i), "--version", version])
            if args.quick:
                run.append("--quick")
            subprocess.run(run, check=True, cwd=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--samples", type=int, default=60)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--outcomes", action="store_true", help="Compare 1000-step 2D quality and 3DGS render/train")
    p.add_argument("--version", choices=("baseline", "optimized"))
    p.add_argument("--round-index", type=int, default=0)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.samples, args.rounds) < 1:
        p.error("rounds and samples must be positive")
    if args.source:
        sys.path.insert(0, str(args.source.resolve()))
        if args.outcomes:
            measure_outcomes(args)
        else:
            measure(args)
    elif args.baseline:
        main(args)
    else:
        p.error("a baseline source snapshot is required")

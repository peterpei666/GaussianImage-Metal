"""Serial source A/B for dense training and frozen full-GPU rendering.

Example: python benchmarks/dense_tiles.py --baseline-root /path/to/source-snapshot
Raw timings, complete training-state comparisons and setup boundaries are saved.
"""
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
BIG = ROOT/"runs/paper-products-final-20261126/big-images"
CASES = {
    "real-dense": dict(checkpoint=BIG/"IMG_0960/100000/step_20000/gaussian_model.pth.tar", image=ROOT/"dataset/big_images/IMG_0960.JPG"),
    "real-dense-fast": dict(checkpoint=BIG/"IMG_0960/100000/step_20000/gaussian_model.pth.tar", image=ROOT/"dataset/big_images/IMG_0960.JPG", math="fast", sorting="unordered", training_exp="fast"),
    "real-before-dense": dict(checkpoint=BIG/"IMG_0960/100000/step_18000/gaussian_model.pth.tar", image=ROOT/"dataset/big_images/IMG_0960.JPG"),
    "real-200k": dict(checkpoint=BIG/"8037/200000/step_20000/gaussian_model.pth.tar", image=ROOT/"dataset/big_images/8037.JPG"),
    "kodak-30k": dict(checkpoint=ROOT/"runs/paper-products-final-20261126/representation-30k/kodak/cholesky/kodim01/gaussian_model.pth.tar", image=ROOT/"dataset/kodak/kodim01.png"),
    "id-boundary": dict(size=(769, 513), points=65537, model="cholesky", bound="row", strided=True),
    "tile-boundary": dict(size=(2049, 1025), points=257, model="rs", bound="full", strided=True),
    "single-pixel": dict(size=(1, 1), points=257, model="cholesky", bound="scalar"),
}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def source_hash(root):
    digest = hashlib.sha256()
    for path in sorted([*root.glob("*.py"), *(root/"gsplat").rglob("*")]):
        if path.is_file() and path.suffix in (".py", ".h", ".inc", ".mm", ".cpp"):
            digest.update(str(path.relative_to(root)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def summary(values):
    return dict(mean_ms=statistics.mean(values)*1000, median_ms=statistics.median(values)*1000,
                fps=1/statistics.mean(values), samples_seconds=values)


def worker(args):
    sys.path.insert(0, str(args.source_root))
    import ctypes as c
    import platform
    import resource
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint
    from gsplat import backend, resident
    from gsplat.training import MetalTrainer
    from gsplat.rendering import MetalRenderer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(271127)
    case = CASES[args.case]
    if "checkpoint" in case:
        weights, config = _read_checkpoint(case["checkpoint"])
        model = _model(config, config["size"])
        model.load_state_dict(weights)
        target = _load_image(case["image"])
        continuation = case["checkpoint"].parent/"resume.pt"
        if continuation.exists():
            state = torch.load(continuation, map_location="cpu", weights_only=True)
            model.optimizer.load_state_dict(state["optimizer"])
            model.scheduler.load_state_dict(state["scheduler"])
        resumed = continuation.exists()
    else:
        model = _model(dict(model=case["model"], points=case["points"], quantized=False), case["size"])
        count = case["points"]
        dimensions = 3 if case["model"] == "cholesky" else 2
        key = "cholesky_bound" if dimensions == 3 else "bound"
        bound_shape = {"scalar": (), "row": (count, 1), "full": (count, dimensions)}[case["bound"]]
        setattr(model, key, torch.full(bound_shape, .31))
        with torch.no_grad():
            model._xyz.zero_()
            raw = model._cholesky if dimensions == 3 else model._scaling
            raw.copy_(-getattr(model, key).expand_as(raw))
            raw[-257:] += torch.tensor([.75, 0., .75] if dimensions == 3 else [.75, .75])
            model._features_dc.mul_(.002)
            model._opacity.fill_(.55)
            if case.get("strided"):
                for parameter in model.parameters():
                    storage = torch.empty((*parameter.shape[:-1], parameter.shape[-1]*2))[..., ::2]
                    storage.copy_(parameter)
                    parameter.data = storage
        target = torch.rand(1, 3, model.H, model.W)
        resumed = False
    assert target.shape == (1, 3, model.H, model.W)
    options = dict(math_mode=case.get("math", "precise"), sorting=case.get("sorting", "stable"),
                   training_exp=case.get("training_exp", "precise"))
    # This historical benchmark compares the exact compatibility contract.
    if hasattr(backend, "_raster_flags"):
        options["raster_mode"] = "legacy"
    result = dict(case=args.case, source_root=str(args.source_root), code_sha256=source_hash(args.source_root),
                  model=model.__class__.__name__,
                  compat_sort_request=os.environ.get("GSPLAT_METAL_COMPAT_SORT", "auto"),
                  size=[model.W, model.H], points=model.init_num_points, options=options,
                  threads=args.threads, resumed_optimizer=resumed, frames=args.frames, training_steps=args.steps,
                  warmup_frames=args.warmup_frames, warmup_training_steps=args.warmup_steps,
                  runtime=dict(python=sys.version, torch=torch.__version__, macos=platform.mac_ver()[0]))
    if "checkpoint" in case:
        result["checkpoint_sha256"] = hashlib.sha256(case["checkpoint"].read_bytes()).hexdigest()

    def memory():
        library = backend._library("metal")
        library.gi_metal_memory.argtypes = [c.c_int, c.POINTER(c.c_size_t)]
        library.gi_metal_memory.restype = None
        values = (c.c_size_t*2)()
        library.gi_metal_memory(0, values)
        return dict(process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    metal_current_bytes=values[0], metal_observed_peak_bytes=values[1])

    with backend.use_backend("metal"), backend.use_metal_options(**options):
        with torch.no_grad():
            started = perf_counter(); model(); result["first_forward_including_compile_seconds"] = perf_counter()-started
            for _ in range(args.warmup_frames):
                model()
            samples = []
            for _ in range(args.frames):
                started = perf_counter(); image = model()["render"]; samples.append(perf_counter()-started)
            result["synchronous_forward"] = summary(samples)
            result["initial_image_sha256"] = hashlib.sha256(image.numpy().tobytes()).hexdigest()
            del image
            started = perf_counter()
            with MetalRenderer(model) as renderer:
                result["renderer_setup_seconds"] = perf_counter()-started
                expected = renderer.render()
                result["full_gpu_batches"] = []
                for batch in (1, 4, 16):
                    try:
                        renderer.benchmark_full(batch)  # Exclude pipeline warmup.
                        records = [renderer.benchmark_full(batch) for _ in range(3)]
                        actual = renderer.readback()
                        error = float((actual-expected).abs().max())
                        dense = records[0].get("dense_sort_replay", False)
                        torch.testing.assert_close(actual, expected, atol=0 if dense else 2e-6, rtol=0 if dense else 2e-5)
                        result["full_gpu_batches"].append(dict(batch=batch, records=records, max_abs_error=error,
                                                               bitwise_equal=bool(torch.equal(actual, expected))))
                        del actual
                    except RuntimeError as error:
                        result["full_gpu_batch_unavailable"] = str(error)
                        break
                del expected
            result["render_memory"] = memory()
        model.train()
        with MetalTrainer(model, target) as trainer:
            for _ in range(args.warmup_steps):
                trainer.step()
            initial = trainer.snapshot(optimizer=False)["parameters"]
            timings, losses = [], []
            for start in range(0, args.steps, 16):
                count = min(16, args.steps-start)
                started = perf_counter(); values = trainer.step_many(count); elapsed = perf_counter()-started
                timings.extend([elapsed/count]*count)
                losses.extend(float(loss) for loss, _ in values)
            result["training"] = summary(timings)
            result["training"]["losses"] = losses
            result["training_memory"] = memory()
            final = trainer.snapshot(gradients=True)
            artifact = dict(initial=initial, losses=torch.tensor(losses), state=final,
                            scheduler=model.scheduler.state_dict(), lr=model.optimizer.param_groups[0]["lr"])
            torch.save(artifact, args.artifact)
            if args.reference:
                expected = torch.load(args.reference, map_location="cpu", weights_only=True)
                differences = {name: float((value-expected["state"][name]).abs().max()) for name, value in final.items()}
                result["comparison"] = dict(initial_bitwise_equal=bool(torch.equal(initial, expected["initial"])),
                                            all_state_bitwise_equal=all(torch.equal(value, expected["state"][name]) for name, value in final.items()),
                                            state_max_abs_differences=differences,
                                            losses_bitwise_equal=bool(torch.equal(artifact["losses"], expected["losses"])))
                torch.testing.assert_close(artifact, expected, atol=0, rtol=0)
        result["native_library"] = resident._library()._name
        result["native_compat_sort_verified"] = resident._compat_sort_supported() if hasattr(resident, "_compat_sort_supported") else False
    save(args.output, result)
    print(json.dumps(dict(case=args.case, source=str(args.source_root), train_ms=result["training"]["mean_ms"],
                         forward_ms=result["synchronous_forward"]["mean_ms"],
                         full_gpu_available="full_gpu_batch_unavailable" not in result,
                         comparison=result.get("comparison"))), flush=True)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in args.cases:
        reference = args.output/f"{case}-before-1.pt"
        for phase, number in (("before", 1), ("after", 1), ("after", 2), ("before", 2)):
            source = args.baseline_root if phase == "before" else ROOT
            output = args.output/f"{case}-{phase}-{number}.json"
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--case", case,
                       "--source-root", str(source), "--output", str(output),
                       "--artifact", str(output.with_suffix(".pt")), "--threads", str(args.threads),
                       "--frames", str(args.frames), "--steps", str(args.steps),
                       "--warmup-frames", str(args.warmup_frames), "--warmup-steps", str(args.warmup_steps)]
            if not (phase == "before" and number == 1):
                command += ["--reference", str(reference)]
            subprocess.run(command, check=True, cwd=ROOT)
            rows.append(json.loads(output.read_text()))
            save(args.output/"results.json", dict(complete=False, order="before/after/after/before per case", rows=rows))
    save(args.output/"results.json", dict(complete=True, order="before/after/after/before per case", rows=rows,
        measurement="Synchronous forward includes CPU output. Training uses identical checkpoints/optimizer histories and excludes warmup/export. GPU batches freeze CPU activations, exclude setup/readback and report dense_sort_replay when reusing the exact CPU tie permutation. All GPU jobs execute serially."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT/"runs/performance/dense-tiles-20261127")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--warmup-frames", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--case", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--source-root", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--artifact", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads, args.frames, args.steps) < 1:
        parser.error("threads, frames and steps must be positive")
    if min(args.warmup_frames, args.warmup_steps) < 0:
        parser.error("warmup counts must be nonnegative")
    if args.worker:
        worker(args)
    elif args.baseline_root is None:
        parser.error("--baseline-root is required for source A/B")
    else:
        args.baseline_root = args.baseline_root.resolve()
        args.output = args.output.resolve()
        run(args)

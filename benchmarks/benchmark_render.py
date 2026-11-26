"""Measure synchronous Kodak 30K rendering with CPU output and prepared GPU throughput."""

import argparse
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("GI_BENCH_SOURCE_ROOT", ROOT)).resolve()
sys.path.insert(0, str(SOURCE))

import torch
from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat import backend
from gsplat.rendering import MetalRenderer


def summarize(seconds):
    ordered = sorted(seconds)
    def percentile(q):
        position = q*(len(ordered)-1)
        lo = int(position)
        hi = min(lo+1, len(ordered)-1)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(position-lo)
    mean = statistics.mean(seconds)
    return dict(samples=len(seconds), mean_ms=mean*1000, median_ms=statistics.median(seconds)*1000,
                p95_ms=percentile(.95)*1000, p99_ms=percentile(.99)*1000,
                fps=1/mean, median_fps=1/statistics.median(seconds), raw_seconds=seconds)


def timed(action, repeats, block=False):
    if block:
        start = perf_counter()
        for _ in range(repeats):
            frame = action()
        elapsed = perf_counter()-start
        return [elapsed/repeats]
    values = []
    for _ in range(repeats):
        start = perf_counter()
        action()
        values.append(perf_counter()-start)
    return values


@torch.no_grad()
def benchmark(checkpoint, image_path, args, expected_model=None):
    state, config = _read_checkpoint(checkpoint)
    if expected_model is not None and config["model"] != expected_model:
        raise ValueError(f"--both requires {expected_model} here, but {checkpoint} contains {config['model']}")
    if config["model"] not in ("cholesky", "rs") or config["quantized"]:
        raise ValueError("This benchmark requires an unquantized Cholesky/RS checkpoint with a positive Gaussian count")
    target = _load_image(image_path)
    model = _model(config, (target.shape[3], target.shape[2]))
    model.load_state_dict(state)
    model.eval()
    # Compile and compare the ordinary autograd-compatible and inference outputs.
    with torch.enable_grad():
        reference = model()["render"].detach()
    actual = model()["render"]
    torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
    from gsplat import resident
    native_cpu_math = getattr(resident, "_cpu_tanh_function", lambda: None)() is not None
    mse = float((actual-target).square().mean())
    row = dict(model=config["model"], checkpoint=str(checkpoint.resolve()), image=str(image_path.resolve()),
               width=model.W, height=model.H, points=config["points"],
               native_cpu_activation_math=native_cpu_math,
               cpu_parameter_cache_enabled=native_cpu_math and args.parameter_cache == "on",
               checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
               psnr_db=-10*math.log10(mse) if mse else None,
               inference_vs_autograd_max_abs=float((actual-reference).abs().max()),
               inference_vs_autograd_rms=float((actual-reference).square().mean().sqrt()),
               inference_vs_autograd_rgb8_changed=int(
                   ((actual*255).round() != (reference*255).round()).sum()),
               inference_validation_tolerance=dict(atol=2e-6, rtol=2e-5),
               timing_unit="100-frame block mean" if args.paper else "individual frame",
               frames_per_round=args.repeats, rounds=[])
    # Compilation, preparation, validation and preheating stay outside timed work.
    preparation_start = perf_counter()
    with MetalRenderer(model) as renderer:
        row["prepared_setup_ms"] = (perf_counter()-preparation_start)*1000
        torch.testing.assert_close(renderer.render(), actual, atol=2e-6, rtol=2e-5)
        for _ in range(3):
            renderer.benchmark(args.batch)
        # The prepared renderer takes ownership of the previously idle native
        # session. Warm the complete model after that ownership transfer.
        for _ in range(args.warmup):
            model()
        for index in range(args.rounds):
            measurements = {}
            actions = [
                ("full_cpu_output", lambda: timed(model, args.repeats, args.paper)),
                ("prepared_cpu_output", lambda: timed(renderer.render, args.repeats)),
                ("prepared_gpu_batch", lambda: [renderer.benchmark(args.batch) for _ in range(args.batches)]),
            ]
            if index % 2:
                actions.reverse()
            for name, action in actions:
                values = action()
                if name == "prepared_gpu_batch":
                    measurements[name] = dict(
                        gpu=summarize([v["prepared_gpu_seconds"] for v in values]),
                        wall=summarize([v["prepared_batch_seconds_per_frame"] for v in values]),
                        frames_per_batch=args.batch, batches=values)
                else:
                    measurements[name] = summarize(values)
            row["rounds"].append(measurements)
        row["prepared_resource_bytes"] = renderer._state.profile()[0].summary.buffer_bytes
        if args.full_gpu_batch:
            row["full_gpu_batches"] = []
            for frames in sorted({1, 4, 16, args.batch}):
                renderer.benchmark_full(frames)
                values = [renderer.benchmark_full(frames) for _ in range(args.batches)]
                torch.testing.assert_close(renderer.readback(), actual, atol=2e-6, rtol=2e-5)
                row["full_gpu_batches"].append(dict(
                    frames=frames, gpu=summarize([v["full_gpu_seconds"] for v in values]),
                    dense_sort_replay=values[0].get("dense_sort_replay", False),
                    wall=summarize([v["full_batch_seconds_per_frame"] for v in values]),
                    submit_notification=summarize([v["submit_notification_seconds_per_frame"] for v in values]),
                    batches=values, final_image_max_abs=float((renderer.readback()-actual).abs().max())))
        row["summary"] = {}
        for name in ("full_cpu_output", "prepared_cpu_output"):
            row["summary"][name] = summarize([x for r in row["rounds"] for x in r[name]["raw_seconds"]])
        row["summary"]["prepared_gpu_batch"] = {
            kind: summarize([x for r in row["rounds"] for x in r["prepared_gpu_batch"][kind]["raw_seconds"]])
            for kind in ("gpu", "wall")
        }
    # Closing the prepared renderer returns its session to the idle cache.
    # Warm the full model again so diagnostics describe steady-state activation
    # reuse, rather than averaging one stale-session cache miss into ten frames.
    for _ in range(3):
        model()
    row["diagnostic_warmup_frames"] = 3
    # Diagnostic callback overhead is excluded from the ordinary timings.
    events = []
    previous = os.environ.get("GSPLAT_METAL_PROFILE_MODE")
    os.environ["GSPLAT_METAL_PROFILE_MODE"] = "production"
    try:
        with backend.profile_kernels(events.append):
            for _ in range(10 if args.breakdown else 1):
                model()
        if args.breakdown:
            stages = []
            os.environ["GSPLAT_METAL_PROFILE_MODE"] = "counters"
            with backend.profile_kernels(stages.append):
                for _ in range(10):
                    model()
            row["pass_diagnostic"] = stages
    finally:
        if previous is None:
            os.environ.pop("GSPLAT_METAL_PROFILE_MODE", None)
        else:
            os.environ["GSPLAT_METAL_PROFILE_MODE"] = previous
    row["production_diagnostic"] = [event for event in events if not event.get("stage_only")]
    return row


def device_state():
    library = backend._library("metal")
    library.gi_metal_diagnostics.argtypes = [c.c_void_p, c.POINTER(c.c_char_p)]
    library.gi_metal_diagnostics.restype = c.c_char_p
    output = c.c_char_p()
    error = library.gi_metal_diagnostics(None, c.byref(output))
    if error:
        raise RuntimeError(error.decode())
    state = json.loads(output.value)
    return {key: state[key] for key in ("device", "thermal_state", "low_power_mode")}


def main(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.all:
        if args.both and args.rs_checkpoint_root is None:
            raise ValueError("--both --all requires --rs-checkpoint-root with 24 trained RS checkpoints")
        cases = [(args.checkpoint_root/f"kodim{i:02d}/gaussian_model.pth.tar",
                  ROOT/f"dataset/kodak/kodim{i:02d}.png") for i in range(1, 25)]
    else:
        cases = [(args.checkpoint, args.image)]
    primary_count = len(cases)
    if args.both:
        if args.all:
            cases += [(args.rs_checkpoint_root/f"kodim{i:02d}/gaussian_model.pth.tar",
                       ROOT/f"dataset/kodak/kodim{i:02d}.png") for i in range(1, 25)]
        else:
            cases.append((args.rs_checkpoint, args.image))
    for checkpoint, image in cases:
        if not checkpoint.is_file() or not image.is_file():
            raise FileNotFoundError(f"Required input missing: {checkpoint} or {image}")
    digest = hashlib.sha256()
    for file in sorted((SOURCE/"gsplat").rglob("*")):
        if file.suffix in (".py", ".inc", ".mm", ".h", ".cpp") and file.is_file():
            digest.update(str(file.relative_to(SOURCE)).encode())
            digest.update(file.read_bytes())
    for name in ("gaussianimage.py", "gaussianimage_cholesky.py", "gaussianimage_rs.py"):
        digest.update(name.encode())
        digest.update((SOURCE/name).read_bytes())
    digest.update(Path(__file__).read_bytes())
    result = dict(source_root=str(SOURCE), code_sha256=digest.hexdigest(),
                  python=sys.version, torch=torch.__version__, macos=platform.mac_ver()[0],
                  threads=args.threads, wait_mode=args.wait_mode, parameter_cache=args.parameter_cache, math="precise", sorting="stable", precision="fp32",
                  warmup=args.warmup, results=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result["device_before"] = device_state()
    options = {}
    if args.wait_mode != "blocking":
        options["wait_mode"] = args.wait_mode
    if args.parameter_cache == "off":
        options["parameter_cache"] = False
    with backend.use_backend("metal"), backend.use_metal_options(**options):
        for index, (checkpoint, image) in enumerate(cases):
            expected_model = ("cholesky" if index < primary_count else "rs") if args.both else None
            row = benchmark(checkpoint, image, args, expected_model)
            result["results"].append(row)
            args.output.write_text(json.dumps(result, indent=2)+"\n")
            psnr = f"{row['psnr_db']:.3f}" if row["psnr_db"] is not None else "inf"
            print(f"{image.stem}  {row['width']}x{row['height']}  {row['model']} 30K  PSNR {psnr} dB", flush=True)
            for name in ("full_cpu_output", "prepared_cpu_output"):
                s = row["summary"][name]
                print(f"  {name:24s} {s['fps']:9.1f} FPS  mean {s['mean_ms']:.4f} ms  "
                      f"median {s['median_ms']:.4f} ms  p95 {s['p95_ms']:.4f} ms", flush=True)
            s = row["summary"]["prepared_gpu_batch"]["gpu"]
            print(f"  {'prepared_gpu_batch':24s} {s['fps']:9.1f} FPS  GPU {s['mean_ms']:.4f} ms/frame", flush=True)
            for batch in row.get("full_gpu_batches", []):
                print(f"  full_gpu_batch {batch['frames']:3d} frames {batch['wall']['fps']:9.1f} FPS wall, "
                      f"{batch['submit_notification']['mean_ms']*1000:.2f} us/frame submit+notification", flush=True)
    result["device_after"] = device_state()
    result["aggregate_by_model"] = {}
    for kind in sorted({r["model"] for r in result["results"]}):
        rows = [r for r in result["results"] if r["model"] == kind]
        aggregate = dict(
            images=len(rows),
            mean_image_fps=statistics.mean(r["summary"]["full_cpu_output"]["fps"] for r in rows),
            reciprocal_mean_latency=1000/statistics.mean(r["summary"]["full_cpu_output"]["mean_ms"] for r in rows))
        result["aggregate_by_model"][kind] = aggregate
        print(f"{kind} full rendering over {len(rows)} image(s): "
              f"mean image FPS {aggregate['mean_image_fps']:.1f}, "
              f"reciprocal mean latency {aggregate['reciprocal_mean_latency']:.1f} FPS", flush=True)
    if len(result["aggregate_by_model"]) == 1:
        result["aggregate_full_fps"] = next(iter(result["aggregate_by_model"].values()))
    args.output.write_text(json.dumps(result, indent=2)+"\n")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT/"runs/kodak-paper-table3/precise/kodim01/gaussian_model.pth.tar")
    p.add_argument("--both", action="store_true", help="Measure Cholesky and RS sequentially, using the same timing settings")
    p.add_argument("--rs-checkpoint", type=Path,
                   default=ROOT/"runs/performance/dual-forward/kodak-rs50k/gaussian_model.pth.tar")
    p.add_argument("--rs-checkpoint-root", type=Path, help="Root of trained RS kodim01..kodim24 folders for --both --all")
    p.add_argument("--checkpoint-root", type=Path, default=ROOT/"runs/kodak-paper-table3/precise",
                   help="Root of kodim01..kodim24 checkpoint folders, for either 2D model")
    p.add_argument("--image", type=Path, default=ROOT/"dataset/kodak/kodim01.png")
    p.add_argument("--full-gpu-batch", action="store_true", help="Also measure all GPU stages with frozen CPU parameters and one wait per batch; separate from model() FPS")
    p.add_argument("--breakdown", action="store_true", help="Record separate CPU/native and GPU pass diagnostics after timing")
    p.add_argument("--paper", action="store_true", help="Time each complete 100-forward loop with one outer wall timer")
    p.add_argument("--all", action="store_true", help="Measure all 24 trained Kodak checkpoints sequentially")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=200)
    p.add_argument("--batch", type=int, default=100)
    p.add_argument("--batches", type=int, default=10)
    p.add_argument("--parameter-cache", choices=("on", "off"), default="on", help="Byte-checked CPU activation reuse, independent of GPU geometry and raster work")
    p.add_argument("--wait-mode", choices=("blocking", "spin"), default="blocking", help="Spin waits actively for up to 2 ms per GPU submission before blocking")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", type=Path, default=ROOT/"runs/performance/render-benchmark.json")
    args = p.parse_args()
    if args.paper:
        args.repeats = 100
    if min(args.rounds, args.repeats, args.batch, args.batches, args.threads) < 1 or args.warmup < 0:
        p.error("counts must be positive, and warmup must be nonnegative")
    main(args)

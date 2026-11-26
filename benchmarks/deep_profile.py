"""Reproducible Metal latency, pass timestamps, traffic and replay diagnostics.

Run --suite for isolated real-image workers. Raw samples are always retained.
No timing in this file subtracts independent medians or removes outliers.
"""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import cProfile
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import platform
import pstats
import random
import re
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(os.environ.get("GI_BENCH_SOURCE_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat import backend
from gsplat.resident import _State, _buffers, _check, _STAGE_NAMES
from gsplat.training import MetalTrainer
from gsplat.rendering import MetalRenderer


def summary(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return dict(count=0, **dict.fromkeys(("mean", "median", "p05", "p95", "p99", "min", "max", "std")))
    return dict(count=len(a), mean=float(a.mean()), median=float(np.median(a)),
                p05=float(np.quantile(a, .05)), p95=float(np.quantile(a, .95)),
                p99=float(np.quantile(a, .99)), min=float(a.min()), max=float(a.max()),
                std=float(a.std()))


def block_ci(values, block=10):
    """Conditional bootstrap CI retaining short-range serial correlation."""
    rng = random.Random(20261122)
    blocks = [values[i:i+block] for i in range(0, len(values), block)]
    estimates = [statistics.median([x for b in rng.choices(blocks, k=len(blocks)) for x in b])
                 for _ in range(1000)]
    return np.quantile(estimates, [.025, .975]).tolist()


def native_api(lib):
    signatures = {
        "gi_metal_diagnostics": [c.c_void_p, c.POINTER(c.c_char_p)],
        "gi_metal_diagnostic_buffer": [c.c_void_p, c.c_uint, c.POINTER(backend._Buffer)],
        "gi_metal_replay": [c.c_void_p, c.c_uint, c.c_uint, c.c_uint, c.c_int],
        "gi_metal_capture_begin": [c.c_char_p],
    }
    for name, signature in signatures.items():
        getattr(lib, name).argtypes = signature
        getattr(lib, name).restype = c.c_char_p
    lib.gi_metal_capture_end.argtypes = []
    lib.gi_metal_capture_end.restype = None


def diagnostics(state):
    output = c.c_char_p()
    _check(state.library.gi_metal_diagnostics(state.handle, c.byref(output)))
    result = json.loads(output.value)
    source = (ROOT/"gsplat/native/metal_resident_host.h").read_text()
    slots = re.search(r"enum ResidentBuffer : unsigned \{(.*?)\};", source, re.S)[1]
    names = [s.strip() for s in slots.split(",") if s.strip()]
    for resource in result.get("resources", []):
        resource["name"] = names[resource["slot"]]
    return result


def geometry(state, n, width, height, precision):
    def read(slot, shape, dtype):
        result = np.empty(shape, dtype=dtype)
        buffer = backend._Buffer(result.ctypes.data, result.nbytes, 1)
        _check(state.library.gi_metal_diagnostic_buffer(state.handle, slot, c.byref(buffer)))
        return result
    tiles = ((width+15)//16)*((height+15)//16)
    radii = read(8, n, np.int32)
    conic = read(9, (n, 3), np.float32)
    hits = read(10, n, np.int32)
    bins = read(19, (tiles, 2), np.int32)
    counts = bins[:, 1]-bins[:, 0]
    off = abs(conic[:, 1])
    lower = np.minimum(conic[:, 0]-off, conic[:, 2]-off)
    upper = np.maximum(conic[:, 0], conic[:, 2])+off
    valid = radii > 0
    bounded = valid & np.isfinite(upper) & (lower > upper*.001)
    compact_candidate = bounded & (lower > upper*.05)
    active = int(valid.sum())
    capped = np.minimum(counts, 256)
    return dict(active_gaussians=active, culled_gaussians=n-active,
                radii=summary(radii[valid]), tiles=tiles, empty_tiles=int((counts == 0).sum()),
                intersections=int(hits.sum()), intersections_per_gaussian=summary(hits),
                gaussians_per_tile=summary(counts), dense_tiles_over_256=int((counts > 256).sum()),
                bounded_gaussians=int(bounded.sum()), compact_candidate_gaussians=int(compact_candidate.sum()),
                compact_note="candidate count; dense-tile checks can disable the compact path",
                forward_tile_pixel_candidate_upper_bound=int(capped.sum())*256,
                parameter_gather_logical_bytes=int(capped.sum())*48,
                forward_output_logical_bytes=width*height*(16 if precision == "bf16" else 12),
                fused_target_read_logical_bytes=width*height*12,
                backward_gradient_output_bytes=n*36,
                histogram=np.histogram(counts, bins=[0, 1, 32, 64, 128, 257, 2**31])[0].tolist(),
                histogram_edges=[0, 1, 32, 64, 128, 257, 2**31])


def profile_dict(p):
    result = {name: getattr(p.summary, name) for name, _ in p.summary._fields_}
    result.update({name: getattr(p, name) for name, _ in p._fields_ if name not in ("summary", "stages")})
    result["stages_seconds"] = {name: value for name, value in zip(_STAGE_NAMES, p.stages) if value}
    if "raster_backward_partials" in result["stages_seconds"] and not p.stages[5]:
        result["stages_seconds"]["raster_backward_direct"] = result["stages_seconds"].pop("raster_backward_partials")
    return result


class NativeForward:
    def __init__(self, model):
        kind = int(hasattr(model, "_scaling"))
        rotation = model.get_rotation if kind else torch.empty(0)
        shape = model.get_scaling if kind else model.get_cholesky_elements
        self.inputs = tuple(t.detach().contiguous() for t in (
            model.get_xyz, shape, rotation, model.get_features, model._opacity, model.background))
        self.outputs = (torch.empty((model.H, model.W, 3)), torch.empty((model.init_num_points, 2)),
                        torch.empty(model.init_num_points, dtype=torch.int32))
        self._state = _State(model.init_num_points, model.W, model.H, kind)

    def step(self):
        status = c.c_int()
        detailed = int(backend._PROFILE_SINK.get() is not None)
        _check(self._state.library.gi_resident_forward(self._state.handle, _buffers(self.inputs),
            _buffers(self.outputs), detailed, c.byref(status)))
        if status.value:
            _, count = self._state.profile()
            keys = torch.empty(count, dtype=torch.int64)
            ids = torch.empty(count, dtype=torch.int32)
            _check(self._state.library.gi_resident_intersections(self._state.handle, _buffers((keys, ids))))
            _, order = torch.sort(keys)
            sorted_ids = ids[order].contiguous()
            _check(self._state.library.gi_resident_render_sorted(self._state.handle, _buffers((sorted_ids,)),
                _buffers(self.outputs), detailed))

    def close(self):
        self._state.close()


def worker(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image = _load_image(args.image)
    config = dict(model=args.model, points=args.points, quantized=False, sh_degree=3)
    state = None
    if args.checkpoint:
        state, config = _read_checkpoint(args.checkpoint)
    model = _model(config, (image.shape[3], image.shape[2]))
    if state is not None:
        model.load_state_dict(state)
    initial = deepcopy(model.state_dict())
    optimizer = deepcopy(model.optimizer.state_dict())
    scheduler = deepcopy(model.scheduler.state_dict())
    digest = hashlib.sha256(b"".join(t.numpy().tobytes() for _, t in sorted(initial.items()))).hexdigest()
    result = dict(image=str(args.image), checkpoint=str(args.checkpoint), model=config["model"],
                  points=config["points"], width=model.W, height=model.H, phase=args.phase,
                  python=sys.version, torch=torch.__version__, macos=platform.mac_ver()[0],
                  state_sha256=digest, blocks=[], preheat=args.preheat, warmup=args.warmup,
                  threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads())
    fingerprint = hashlib.sha256()
    for source in sorted((ROOT/"gsplat/native").iterdir()):
        if source.is_file(): fingerprint.update(source.read_bytes())
    result["native_source_sha256"] = fingerprint.hexdigest()

    def create():
        model.load_state_dict(initial)
        model.optimizer.load_state_dict(deepcopy(optimizer))
        model.scheduler.load_state_dict(scheduler)
        model.optimizer.zero_grad(set_to_none=True)
        if args.phase == "train": return MetalTrainer(model, image, args.precision)
        if args.phase == "forward": return NativeForward(model)
        return MetalRenderer(model)

    def action(obj):
        return obj.render(readback=False) if args.phase == "prepared" else obj.step()

    with backend.use_backend("metal"):
        first = perf_counter()
        obj = create()
        native_api(obj._state.library)
        action(obj)
        result["first_use_seconds"] = perf_counter()-first
        for _ in range(args.preheat): action(obj)
        obj.close(sync=False) if args.phase == "train" else obj.close()
        modes = ["plain", "counters", "passes", "split"]
        for round_index in range(args.rounds):
            order = modes[round_index % len(modes):]+modes[:round_index % len(modes)]
            if round_index % 2: order.reverse()
            for mode in order:
                obj = create()
                for _ in range(args.warmup): action(obj)
                before = diagnostics(obj._state)
                os.environ["GSPLAT_METAL_PROFILE_MODE"] = mode if mode != "plain" else "production"
                context = backend.profile_kernels(lambda event: None) if mode != "plain" else nullcontext()
                raw = []
                with context:
                    for i in range(args.repeats):
                        started = perf_counter()
                        action(obj)
                        elapsed = perf_counter()-started
                        p, _ = obj._state.profile()  # Read profile outside the latency interval.
                        raw.append(dict(iteration=i, wall_seconds=elapsed, **profile_dict(p)))
                after = diagnostics(obj._state)
                fields = [k for k in raw[0] if k != "stages_seconds"]
                block = dict(round=round_index, mode=mode, before=before, after=after, raw=raw,
                             summary={k: summary([r[k] for r in raw]) for k in fields},
                             stages={k: summary([r["stages_seconds"].get(k, 0) for r in raw])
                                     for k in sorted({k for r in raw for k in r["stages_seconds"]})},
                             wall_median_block_bootstrap_ci95=block_ci([r["wall_seconds"] for r in raw]))
                result["blocks"].append(block)
                args.output.write_text(json.dumps(result, indent=2)+"\n")
                print(args.output.stem, round_index, mode, round(block["summary"]["wall_seconds"]["median"]*1000, 4), "ms", flush=True)
                obj.close(sync=False) if args.phase == "train" else obj.close()

        if args.phase == "train":
            obj = create()
            for _ in range(args.warmup): action(obj)
            result["geometry"] = geometry(obj._state, config["points"], model.W, model.H, args.precision)
            profiler = cProfile.Profile()
            profiler.enable()
            for _ in range(100): action(obj)
            profiler.disable()
            profiler.dump_stats(str(args.output.with_suffix(".prof")))
            stats = pstats.Stats(profiler)
            result["cpu_profile"] = [dict(file=k[0], line=k[1], function=k[2], calls=v[1], self_seconds=v[2], total_seconds=v[3])
                                     for k, v in sorted(stats.stats.items(), key=lambda item: -item[1][2])[:40]]
            result["replays"] = []
            os.environ["GSPLAT_METAL_PROFILE_MODE"] = "counters"
            for operation in (1, 2, 3, 0):  # Backward must run before forward overwrites grad_image.
                for evict in ((0, 4*2**20, 64*2**20) if operation in (0, 1) else (0,)):
                    for batch in ((1, 20) if evict == 0 else (1,)):
                        samples = []
                        for i in range(25):
                            _check(obj._state.library.gi_metal_replay(obj._state.handle, operation, batch, evict, 1))
                            p, _ = obj._state.profile()
                            if i >= 5: samples.append(profile_dict(p))
                        result["replays"].append(dict(operation=operation, batch=batch, stream_bytes=evict, raw=samples))
            if args.capture:
                os.environ["GSPLAT_METAL_PROFILE_MODE"] = args.capture_mode
                _check(obj._state.library.gi_metal_capture_begin(str(args.capture.resolve()).encode()))
                try:
                    with backend.profile_kernels(lambda event: None) if args.capture_mode != "production" else nullcontext():
                        action(obj)
                finally: obj._state.library.gi_metal_capture_end()
                result["capture"] = str(args.capture)
            obj.close(sync=False)
        args.output.write_text(json.dumps(result, indent=2)+"\n")


def suite(args):
    manifest = []
    cases = [(dataset, image, model, trained)
             for dataset, image in (("kodak", "dataset/kodak/kodim01.png"),
                                    ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png"))
             for model, trained in (("cholesky", False), ("cholesky", True), ("rs", False))]
    for dataset, image, model, trained in cases:
        for phase in ("train", "forward", "prepared"):
            name = f"{dataset}-{model}-{'trained1000' if trained else 'initial'}-{phase}"
            output = args.output/(name+".json")
            command = [sys.executable, str(Path(__file__).resolve()), str(ROOT/image), "--model", model,
                       "--phase", phase, "--output", str(output), "--rounds", str(args.rounds),
                       "--repeats", str(args.repeats), "--preheat", str(args.preheat)]
            if trained:
                tag = "kodim01" if dataset == "kodak" else "0801x2"
                command += ["--checkpoint", str(ROOT/f"runs/reproduction/metal-precise-{tag}/step-1000.pth.tar")]
            subprocess.run(command, check=True, cwd=ROOT)
            manifest.append(dict(name=name, output=str(output)))
            (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?")
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "forward", "prepared"), default="train")
    parser.add_argument("--model", choices=("cholesky", "rs"), default="cholesky")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--points", type=int, default=30000)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--preheat", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--capture-mode", choices=("production", "passes"), default="production")
    args = parser.parse_args()
    if min(args.points, args.rounds, args.repeats, args.warmup) < 1 or args.preheat < 0:
        parser.error("counts must be positive; preheat may be zero")
    if args.suite:
        args.output.mkdir(parents=True, exist_ok=True)
        suite(args)
    elif args.image:
        worker(args)
    else:
        parser.error("provide an image or --suite")

"""Profile native GaussianImage training and rendering in an isolated process."""

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
import ctypes
import importlib
import json
import os
from pathlib import Path
import platform
import hashlib
import resource
import statistics
import sys
import threading
from time import perf_counter
from unittest.mock import patch

# Support running this script directly from the repository checkout.
SOURCE_ROOT = Path(os.environ.get("GI_BENCH_SOURCE_ROOT", Path(__file__).resolve().parents[1])).resolve()
sys.path.insert(0, str(SOURCE_ROOT))

import torch

from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat import backend


def summarize(values):
    data = sorted(values)
    position = (len(data) - 1) * 0.95
    lower = int(position)
    upper = min(lower + 1, len(data) - 1)
    return {
        "count": len(data), "mean": statistics.mean(data), "median": statistics.median(data),
        "p95": data[lower] + (data[upper] - data[lower]) * (position - lower),
        "min": data[0], "max": data[-1],
    }


class MemorySampler:
    """Sample RSS independently and retain the OS high-water mark."""

    def __init__(self):
        if sys.platform != "darwin":
            raise RuntimeError("This benchmark's RSS sampler currently supports macOS")
        self.libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
        self.libproc.proc_pidinfo.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int,
        ]
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = None

    def rss(self):
        info = ctypes.create_string_buffer(96)
        size = self.libproc.proc_pidinfo(os.getpid(), 4, 0, info, ctypes.sizeof(info))
        if size != 96:
            raise RuntimeError("Could not read proc_taskinfo resident_size")
        return (ctypes.c_uint64 * 2).from_buffer(info)[1]

    def start(self):
        self.samples.append(self.rss())

        def sample():
            while not self.stop_event.wait(0.002):
                self.samples.append(self.rss())

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def finish(self):
        self.stop_event.set()
        self.thread.join()
        self.samples.append(self.rss())
        return {
            "rss_before_bytes": self.samples[0], "rss_after_bytes": self.samples[-1],
            "rss_sampled_peak_bytes": max(self.samples), "rss_samples": len(self.samples),
            "rss_sample_interval_seconds": 0.002,
            "process_lifetime_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }


class Timings:
    def __init__(self):
        self.spans = []
        self.kernels = []
        self.stack = []
        self.iteration = 0

    @contextmanager
    def span(self, name):
        frame = [name, 0.0]
        self.stack.append(frame)
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            self.stack.pop()
            if self.stack:
                self.stack[-1][1] += elapsed
            self.spans.append({
                "name": name, "iteration": self.iteration,
                "inclusive_seconds": elapsed, "self_seconds": max(0, elapsed - frame[1]),
            })

    def wrap(self, function, name):
        def wrapped(*args, **kwargs):
            with self.span(name):
                return function(*args, **kwargs)
        return wrapped

    def kernel(self, event):
        self.kernels.append({**event, "iteration": self.iteration})

    @contextmanager
    def instrument(self, model):
        with ExitStack() as stack:
            native_functions = [
                name for name in dir(backend)
                if name.startswith(("project_gaussians", "compute_sh", "compute_cov2d"))
            ] + ["bin_and_sort", "map_gaussian_to_intersects", "get_tile_bin_edges", "_raster_forward", "_raster_backward"]
            for name in native_functions:
                stack.enter_context(patch.object(
                    backend, name, self.wrap(getattr(backend, name), "native_api." + name),
                ))
            original_run = backend._run

            def dispatch(name, *args, **kwargs):
                with self.span("dispatch." + name):
                    return original_run(name, *args, **kwargs)

            stack.enter_context(patch.object(backend, "_run", dispatch))
            for name in ("cumsum", "sort", "gather"):
                stack.enter_context(patch.object(torch, name, self.wrap(
                    getattr(torch, name), "torch." + name,
                )))
            for name in ("rasterize", "rasterize_sum"):
                module = importlib.import_module("gsplat." + name)
                sort = "raster_bins" if hasattr(module, "raster_bins") else "bin_and_sort_gaussians"
                for function in ("compute_cumulative_intersects", sort):
                    stack.enter_context(patch.object(module, function, self.wrap(
                        getattr(module, function), function,
                    )))
            for obj, name, label in (
                (model, "forward", "forward.model"),
                (torch.autograd, "backward", "backward.autograd"),
                (model.optimizer, "step", "optimizer.step"),
                (model.optimizer, "zero_grad", "optimizer.zero_grad"),
                (model.scheduler, "step", "scheduler.step"),
                (sys.modules[type(model).__module__], "loss_fn", "loss.total"),
            ):
                stack.enter_context(patch.object(obj, name, self.wrap(getattr(obj, name), label)))
            resident = importlib.import_module("gsplat.resident")
            model_module = sys.modules[type(model).__module__]
            if hasattr(model_module, "render_2d"):
                stack.enter_context(patch.object(
                    model_module, "render_2d", self.wrap(model_module.render_2d, "resident.forward"),
                ))
                stack.enter_context(patch.object(
                    resident._Render2d, "backward",
                    staticmethod(self.wrap(resident._Render2d.backward, "resident.backward")),
                ))
            stack.enter_context(backend.profile_kernels(self.kernel))
            yield

    def summary(self, iterations):
        names = sorted({event["name"] for event in self.spans})
        rows = {}
        for name in names:
            events = [event for event in self.spans if event["name"] == name]
            per_iteration = [
                sum(event["inclusive_seconds"] for event in events if event["iteration"] == i) * 1000
                for i in range(iterations)
            ]
            own = [
                sum(event["self_seconds"] for event in events if event["iteration"] == i) * 1000
                for i in range(iterations)
            ]
            rows[name] = {
                "calls": len(events), "per_iteration_ms": summarize(per_iteration),
                "self_per_iteration_ms": summarize(own),
            }
        kernels = {}
        for name in sorted({event["name"] for event in self.kernels if not event.get("stage_only")}):
            events = [event for event in self.kernels if event["name"] == name]
            counters = ("invocations", "submissions", "production_submissions", "synchronizations", "capacity_retries")
            fields = [key for key in events[0] if key.endswith(("_seconds", "_bytes")) or key in counters]
            kernels[name] = {
                "calls": len(events),
                **{field: summarize([event[field] for event in events]) for field in fields},
            }
        stages = {}
        for event in self.kernels:
            if event.get("stage_only"):
                stages.setdefault(event["name"], []).append(event["gpu_seconds"])
        return {
            "spans": rows, "kernels": kernels, "raw_spans": self.spans, "raw_kernels": self.kernels,
            "resident_stages": {name: summarize(values) for name, values in stages.items()},
        }


def torch_operators(action, output, iterations):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True, record_shapes=True,
    ) as profiler:
        for _ in range(iterations):
            with torch.profiler.record_function("gaussianimage.iteration"):
                action()
    profiler.export_chrome_trace(str(output))
    operators = []
    for event in profiler.key_averages(group_by_input_shape=True):
        operators.append({
            "name": event.key, "input_shapes": event.input_shapes, "calls": event.count,
            "self_cpu_ms_per_iteration": event.self_cpu_time_total / 1000 / iterations,
            "inclusive_cpu_ms_per_iteration": event.cpu_time_total / 1000 / iterations,
            "self_cpu_memory_bytes": event.self_cpu_memory_usage,
            "inclusive_cpu_memory_bytes": event.cpu_memory_usage,
        })
    return sorted(operators, key=lambda row: row["self_cpu_ms_per_iteration"], reverse=True)


def tensor_bytes(values):
    storages = {}
    for value in values:
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, dict):
            # Optimizer states are dictionaries whose leaves are tensors.
            for tensor in value.values():
                if isinstance(tensor, torch.Tensor):
                    storage = tensor.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
    return sum(storages.values())


def run(args):
    if args.preheat < 0:
        raise ValueError("preheat must be nonnegative")
    if args.backend != "metal" and (args.metal_math != "precise" or args.metal_sort != "stable"):
        raise ValueError("Metal math/sort options require the Metal backend")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    memory = MemorySampler()
    rss_imports = memory.rss()
    load_start = perf_counter()
    image = _load_image(args.image)
    image_load_seconds = perf_counter() - load_start
    size = (image.shape[3], image.shape[2])
    if args.checkpoint:
        state, config = _read_checkpoint(args.checkpoint)
        if config["quantized"]:
            raise ValueError("Use an unquantized checkpoint for this train/render benchmark")
        if tuple(config.get("size", size)) != size:
            raise ValueError("Input image and checkpoint dimensions differ")
    else:
        state = None
        config = {
            "model": args.model, "points": args.points, "quantized": False, "sh_degree": 3,
        }
    if config["model"] == "3dgs" and (args.metal_math != "precise" or args.metal_sort != "stable"):
        raise ValueError("Metal math/sort options currently apply to 2D models only")
    model_start = perf_counter()
    model = _model(config, size)
    if state is not None:
        model.load_state_dict(state)
    model_init_seconds = perf_counter() - model_start
    initial_state = deepcopy(model.state_dict())
    initial_optimizer = deepcopy(model.optimizer.state_dict())
    initial_scheduler = deepcopy(model.scheduler.state_dict())
    state_hash = hashlib.sha256()
    for name, tensor in sorted(initial_state.items()):
        state_hash.update(name.encode())
        state_hash.update(tensor.contiguous().numpy().tobytes())
    initial_state_sha256 = state_hash.hexdigest()

    trainer = None

    def train():
        return trainer.step() if trainer is not None else model.train_iter(image)

    def create_trainer():
        if args.training_engine == "gpu":
            from gsplat.training import MetalTrainer

            return MetalTrainer(model, image, args.precision)
        return None

    @torch.no_grad()
    def render():
        return model()["render"]

    action = train if args.phase == "train" else render
    model.train(args.phase == "train")
    options = getattr(backend, "use_metal_options", None)
    if options is None and (args.metal_math != "precise" or args.metal_sort != "stable"):
        raise ValueError("The selected source root does not support Metal options")
    math_context = options(args.metal_math, args.metal_sort) if options else nullcontext()
    with backend.use_backend(args.backend), math_context:
        # First-use latency includes dynamic library / shader compilation as applicable.
        start = perf_counter()
        trainer = create_trainer()
        action()
        first_use = perf_counter() - start
        for _ in range(args.preheat):
            action()
        if trainer is not None:
            trainer.close(sync=False)
        model.load_state_dict(initial_state)
        del initial_state
        model.optimizer.load_state_dict(initial_optimizer)
        model.scheduler.load_state_dict(initial_scheduler)
        model.optimizer.zero_grad(set_to_none=True)
        del initial_optimizer, initial_scheduler
        trainer = create_trainer()
        for _ in range(args.warmup):
            action()

        if trainer is not None:
            trainer.sync()
        warmed_state = deepcopy(model.state_dict())
        warmed_optimizer = deepcopy(model.optimizer.state_dict())
        warmed_scheduler = deepcopy(model.scheduler.state_dict())

        def reset():
            nonlocal trainer
            if trainer is not None:
                trainer.close(sync=False)
            model.load_state_dict(warmed_state)
            model.optimizer.load_state_dict(deepcopy(warmed_optimizer))
            model.scheduler.load_state_dict(warmed_scheduler)
            model.optimizer.zero_grad(set_to_none=True)
            trainer = create_trainer()

        # The RSS measurement excludes the heavier torch.profiler pass.
        memory.start()
        baseline = []
        for _ in range(args.repeats):
            start = perf_counter()
            action()
            baseline.append((perf_counter() - start) * 1000)
        rss_baseline = memory.rss()
        reset()
        timings = Timings()
        with timings.instrument(model):
            for iteration in range(args.repeats):
                timings.iteration = iteration
                with timings.span("iteration"):
                    action()
        measured_memory = memory.finish()
        measured_memory["rss_after_baseline_bytes"] = rss_baseline
        measured_memory["unprofiled_and_instrumented_lifetime_peak_rss_bytes"] = measured_memory.pop("process_lifetime_peak_rss_bytes")
        measured_memory.update({
            "rss_after_imports_bytes": rss_imports,
            "parameters_bytes": tensor_bytes(model.parameters()),
            "buffers_bytes": tensor_bytes(model.buffers()),
            "optimizer_state_bytes": tensor_bytes(model.optimizer.state.values()),
            "target_image_bytes": image.nbytes,
            "benchmark_state_snapshot_bytes": tensor_bytes(warmed_state.values()) + tensor_bytes(warmed_optimizer["state"].values()),
        })
        reset()
        operators = torch_operators(action, output.with_suffix(".trace.json"), args.operator_repeats)
        measured_memory["rss_after_torch_profiler_bytes"] = memory.rss()
        measured_memory["lifetime_peak_including_torch_profiler_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if trainer is not None:
            trainer.close(sync=False)

    result = {
        "source_root": str(SOURCE_ROOT), "preheat": args.preheat,
        "initial_state_sha256": initial_state_sha256,
        "image": str(args.image), "size": size, "model": config["model"],
        "points": config["points"], "backend": args.backend, "phase": args.phase,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "training_engine": args.training_engine, "precision": args.precision,
        "metal_math": args.metal_math, "metal_sort": args.metal_sort,
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "warmup": args.warmup, "repeats": args.repeats,
        "operator_repeats": args.operator_repeats, "seed": args.seed,
        "startup": {
            "image_load_seconds": image_load_seconds, "model_init_seconds": model_init_seconds,
            "first_use_seconds": first_use,
        },
        "baseline_ms": summarize(baseline), "baseline_raw_ms": baseline,
        "memory": measured_memory, "operators": operators,
        **timings.summary(args.repeats),
        "environment": {"python": sys.version, "torch": torch.__version__, "macos": platform.mac_ver()[0]},
    }
    result["profiling_overhead_ratio"] = result["spans"]["iteration"]["per_iteration_ms"]["mean"] / result["baseline_ms"]["mean"]
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.backend} {config['model']} {args.phase} {args.image.name}: "
          f"{result['baseline_ms']['median']:.3f} ms median, "
          f"RSS peak {measured_memory['rss_sampled_peak_bytes'] / 2**20:.1f} MiB", flush=True)


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("image", type=Path)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--backend", choices=("cpu", "metal"), required=True)
    result.add_argument("--phase", choices=("train", "render"), required=True)
    result.add_argument("--model", choices=("cholesky", "rs", "3dgs"), default="cholesky")
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--points", type=int, default=30000)
    result.add_argument("--threads", type=int, default=2)
    result.add_argument("--warmup", type=int, default=5)
    result.add_argument("--preheat", type=int, default=0, help="GPU warmup iterations, discarded before resetting all model/optimizer state")
    result.add_argument("--repeats", type=int, default=20)
    result.add_argument("--operator-repeats", type=int, default=3)
    result.add_argument("--seed", type=int, default=1)
    result.add_argument("--training-engine", choices=("autograd", "gpu"), default="autograd")
    result.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    result.add_argument("--metal-math", choices=("precise", "raster-fast", "fast"), default="precise")
    result.add_argument("--metal-sort", choices=("stable", "unordered"), default="stable")
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    if min(arguments.points, arguments.threads, arguments.warmup, arguments.repeats, arguments.operator_repeats) < 1:
        raise SystemExit("All counts must be positive")
    if arguments.training_engine == "gpu" and (arguments.backend != "metal" or arguments.phase != "train"):
        raise SystemExit("GPU training requires --backend metal --phase train")
    if arguments.precision == "bf16" and arguments.training_engine != "gpu":
        raise SystemExit("BF16 requires GPU training")
    run(arguments)

"""PyTorch tensor bindings for the C++ and Metal kernels."""

import ctypes as c
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from time import perf_counter

import torch


_NATIVE = Path(__file__).with_name("native")
_BACKEND = ContextVar("gsplat_backend", default="cpu")
_PROFILE_SINK = ContextVar("gsplat_profile_sink", default=None)
_METAL_OPTIONS = ContextVar("gsplat_metal_options", default=0)
_FAST_INFERENCE_EXP = ContextVar("gsplat_fast_inference_exp", default=True)
_UNORDERED_INFERENCE = ContextVar("gsplat_unordered_inference", default=True)
_FAST_TRAINING_EXP = ContextVar("gsplat_fast_training_exp", default=False)
_RELAXED_TRAINING_REDUCTION = ContextVar("gsplat_relaxed_training_reduction", default=True)
_RASTER_FLAGS = ContextVar("gsplat_raster_flags", default=None)
_RASTER_EXPERIMENTS = {"gpu_all": 1024, "ellipse": 2048, "subgroup16": 4096,
                       "ballot": 32768}
_RASTER_PRESETS = {"legacy": 0, "balanced": 1024 | 2048 | 4096 | 32768}
_DEFAULT_RASTER_MODE = "balanced"
_FORWARD_FLAGS = ContextVar("gsplat_forward_flags", default=None)
_FORWARD_EXPERIMENTS = {"small": 65536, "quad": 131072, "exp2": 262144, "batch32": 524288,
                        "pair": 1048576, "pixel": 2097152, "tight": 4194304, "wide": 8388608}
_FORWARD_PRESETS = {"baseline": 0, "balanced": 4718592}


def _forward_flags():
    flags = _FORWARD_FLAGS.get()
    if flags is not None:
        return flags
    mode = os.environ.get("GSPLAT_METAL_FORWARD", "balanced")
    if mode in _FORWARD_PRESETS:
        return _FORWARD_PRESETS[mode]
    try:
        return sum(_FORWARD_EXPERIMENTS[name] for name in set(mode.split(",")) if name)
    except KeyError as error:
        raise ValueError(f"Unknown forward optimization {error.args[0]!r}") from error


def _raster_flags():
    flags = _RASTER_FLAGS.get()
    if flags is not None:
        return flags
    mode = os.environ.get("GSPLAT_METAL_RASTER", _DEFAULT_RASTER_MODE)
    if mode in _RASTER_PRESETS:
        return _RASTER_PRESETS[mode]
    try:
        return sum(_RASTER_EXPERIMENTS[name] for name in set(mode.split(",")) if name)
    except KeyError as error:
        raise ValueError(f"Unknown raster optimization {error.args[0]!r}") from error


@contextmanager
def use_metal_options(math_mode="precise", sorting="stable", wait_mode="blocking", parameter_cache=True,
                      *, inference_exp="fast", inference_sort=None,
                      training_exp=None, training_reduction=None, raster_mode=None, forward_mode=None):
    """Configure Metal arithmetic, sorting, waiting, activations and raster exponentials."""
    math_modes = {"precise": 0, "raster-fast": 2, "fast": 4}
    sort_modes = {"stable": 0, "unordered": 1}
    if math_mode not in math_modes or sorting not in sort_modes:
        raise ValueError("Unknown Metal math or sorting mode")
    if wait_mode not in ("blocking", "spin"):
        raise ValueError("Unknown Metal wait mode")
    if inference_exp not in ("fast", "precise"):
        raise ValueError("Unknown Metal inference exponential mode")
    if inference_sort not in (None, "stable", "unordered"):
        raise ValueError("Unknown Metal inference sorting mode")
    if training_exp not in (None, "fast", "precise"):
        raise ValueError("Unknown Metal training exponential mode")
    if training_reduction not in (None, "compact", "stable"):
        raise ValueError("Unknown Metal training reduction mode")
    options = math_modes[math_mode] | sort_modes[sorting]
    options |= 16 if wait_mode == "spin" else 0
    options |= 0 if parameter_cache else 32
    if raster_mode is not None and raster_mode not in _RASTER_PRESETS:
        raise ValueError("Unknown Metal raster mode")
    raster_flags = _raster_flags() if raster_mode is None else _RASTER_PRESETS[raster_mode]
    if forward_mode is not None and forward_mode not in _FORWARD_PRESETS:
        raise ValueError("Unknown Metal forward mode")
    forward_flags = _forward_flags() if forward_mode is None else _FORWARD_PRESETS[forward_mode]
    token = _METAL_OPTIONS.set(options)
    exp_token = _FAST_INFERENCE_EXP.set(inference_exp == "fast")
    inference_sort_token = _UNORDERED_INFERENCE.set(
        inference_exp == "fast" if inference_sort is None else inference_sort == "unordered")
    training_token = _FAST_TRAINING_EXP.set(
        _FAST_TRAINING_EXP.get() if training_exp is None else training_exp == "fast")
    reduction_token = _RELAXED_TRAINING_REDUCTION.set(
        _RELAXED_TRAINING_REDUCTION.get() if training_reduction is None else training_reduction == "compact")
    raster_token = _RASTER_FLAGS.set(raster_flags)
    forward_token = _FORWARD_FLAGS.set(forward_flags)
    try:
        yield
    finally:
        _FORWARD_FLAGS.reset(forward_token)
        _RASTER_FLAGS.reset(raster_token)
        _UNORDERED_INFERENCE.reset(inference_sort_token)
        _RELAXED_TRAINING_REDUCTION.reset(reduction_token)
        _FAST_TRAINING_EXP.reset(training_token)
        _FAST_INFERENCE_EXP.reset(exp_token)
        _METAL_OPTIONS.reset(token)


_INT32_BUFFERS = {
    "bin_and_sort": (3, 4, 9, 11, 12, 13),
    "project_gaussians_forward": (14, 16),
    "project_gaussians_backward": (10,),
    "project_gaussians_2d_forward": (8, 10),
    "project_gaussians_2d_backward": (4,),
    "project_gaussians_2d_scale_rot_forward": (9, 11),
    "project_gaussians_2d_scale_rot_backward": (5,),
    "map_gaussian_to_intersects": (3, 4, 8),
    "get_tile_bin_edges": (2,),
    "raster_forward": (1, 2, 13),
    "raster_backward": (1, 2, 12),
}
_INT64_BUFFERS = {"bin_and_sort": (8, 10), "map_gaussian_to_intersects": (7,), "get_tile_bin_edges": (1,)}


@contextmanager
def use_backend(name):
    """Select the native backend within the current context."""
    if name not in ("cpu", "metal"):
        raise ValueError(f"Unknown backend {name!r}")
    if name == "metal" and sys.platform != "darwin":
        raise RuntimeError("The Metal backend requires macOS")
    token = _BACKEND.set(name)
    try:
        yield
    finally:
        _BACKEND.reset(token)


def record_backend(forward):
    @wraps(forward)
    def wrapped(ctx, *args):
        ctx.native_backend = _BACKEND.get()
        return forward(ctx, *args)

    return wrapped


def restore_backend(backward):
    @wraps(backward)
    def wrapped(ctx, *args):
        with use_backend(ctx.native_backend):
            return backward(ctx, *args)

    return wrapped


class _Buffer(c.Structure):
    _fields_ = [("data", c.c_void_p), ("bytes", c.c_size_t), ("writable", c.c_int)]


class _KernelProfile(c.Structure):
    _fields_ = [
        *((name, c.c_double) for name in (
            "pipeline_seconds", "allocation_seconds", "copy_in_seconds", "encoding_seconds",
            "submit_wait_seconds", "copy_out_seconds", "gpu_seconds",
        )),
        *((name, c.c_size_t) for name in (
            "buffer_bytes", "copy_in_bytes", "copy_out_bytes", "device_allocated_bytes",
        )),
    ]


@contextmanager
def profile_kernels(sink):
    """Send synchronous per-kernel timings and Metal resource counters to a callback."""
    library = _library(_BACKEND.get())
    previous = _PROFILE_SINK.get()
    token = _PROFILE_SINK.set(sink)
    library.gi_set_profiling(1)
    try:
        yield
    finally:
        _PROFILE_SINK.reset(token)
        library.gi_set_profiling(int(previous is not None))


class _RasterParams(c.Structure):
    _fields_ = [
        *((name, c.c_uint) for name in (
            "width", "height", "block_width", "block_height", "tiles_x", "channels", "mode"
        )),
        ("time", c.c_float),
        ("visibility_threshold", c.c_float),
    ]


@lru_cache
def _library(backend):
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    fingerprint = hashlib.sha256(repr((compiler, sys.platform, backend)).encode())
    for source in sorted(_NATIVE.iterdir()):
        if source.is_file():
            fingerprint.update(source.read_bytes())

    build = Path(os.environ.get("GSPLAT_BUILD_DIR", _NATIVE.parents[1] / ".gsplat-build")).resolve()
    build.mkdir(parents=True, exist_ok=True)
    suffix = "dylib" if sys.platform == "darwin" else "so"
    output = build / f"{backend}-{fingerprint.hexdigest()[:16]}.{suffix}"
    if not output.exists():
        command = [*compiler, "-std=c++17", "-O2", "-ffp-contract=off"]
        command += ["-dynamiclib"] if sys.platform == "darwin" else ["-shared", "-fPIC"]
        if backend == "cpu":
            command += ["-DGSPLAT_CPU_ONLY"]
        command += [str(_NATIVE / "dispatch.cpp")]
        if backend == "metal":
            command += [
                "-fobjc-arc", str(_NATIVE / "metal.mm"),
                "-framework", "Foundation", "-framework", "Metal",
            ]
        with tempfile.TemporaryDirectory(dir=build) as directory:
            temporary = Path(directory) / output.name
            result = subprocess.run([*command, "-o", str(temporary)], text=True, capture_output=True)
            if result.returncode:
                raise RuntimeError(f"Failed to build the {backend} backend\n{result.stderr}")
            temporary.replace(output)
    library = c.CDLL(str(output))
    library.gi_run.argtypes = [c.c_char_p, c.c_char_p, c.c_uint, c.POINTER(_Buffer), c.c_size_t]
    library.gi_run.restype = c.c_char_p
    library.gi_set_profiling.argtypes = [c.c_int]
    library.gi_set_profiling.restype = None
    library.gi_get_profile.argtypes = [c.POINTER(_KernelProfile)]
    library.gi_get_profile.restype = None
    return library


@lru_cache
def _metal_source():
    sources = ("platform", "projection", "raster", "metal_raster", "metal_sort", "metal_resident", "metal_training", "metal_2d")
    return b"\n".join((_NATIVE / f"{name}.inc").read_bytes() for name in sources)


def _run(name, count, inputs, outputs, *, extra_inputs=()):
    if not count:
        return
    sink = _PROFILE_SINK.get()
    start = perf_counter() if sink is not None else 0
    arguments = []
    buffers = []
    signature = "bin_and_sort" if name == "bin_and_sort_raster" else name
    for values, writable in ((inputs, False), (outputs, True), (extra_inputs, False)):
        for value in values:
            if isinstance(value, torch.Tensor):
                index = len(buffers)
                dtype = torch.float32
                if index in _INT32_BUFFERS.get(signature, ()):
                    dtype = torch.int32
                elif index in _INT64_BUFFERS.get(signature, ()):
                    dtype = torch.int64
                if value.device.type != "cpu" or value.dtype != dtype:
                    raise TypeError(f"{name} argument {index} must be a CPU {dtype} tensor")
                value = value.contiguous()
                buffers.append(_Buffer(value.data_ptr(), value.nbytes, writable))
            else:
                buffers.append(_Buffer(c.addressof(value), c.sizeof(value), False))
            arguments.append(value)  # Keep contiguous copies and scalar storage alive.
    backend = _BACKEND.get()
    source = _metal_source() if backend == "metal" else None
    library = _library(backend)
    dispatch_start = perf_counter() if sink is not None else 0
    failure = library.gi_run(
        source, name.encode(), count, (_Buffer * len(buffers))(*buffers), len(buffers)
    )
    if sink is not None:
        end = perf_counter()
        event = {
            "name": name, "backend": backend, "invocations": count,
            "prepare_seconds": dispatch_start - start,
            "native_seconds": end - dispatch_start,
            "total_seconds": end - start,
            "argument_bytes": sum(buffer.bytes for buffer in buffers),
            "output_bytes": sum(buffer.bytes for buffer in buffers if buffer.writable),
        }
        if backend == "metal":
            profile = _KernelProfile()
            library.gi_get_profile(c.byref(profile))
            event.update({field: getattr(profile, field) for field, _ in profile._fields_})
        sink(event)
    if failure:
        raise RuntimeError(f"{backend} {name}: {failure.decode()}")


def _dims(width, height, depth=1):
    return (c.c_uint * 3)(width, height, depth)


def _zeros(*shapes):
    return tuple(torch.zeros(shape, dtype=torch.float32) for shape in shapes)


def _projection_outputs(n):
    return (
        torch.zeros((n, 2), dtype=torch.float32),
        torch.zeros(n, dtype=torch.float32),
        torch.zeros(n, dtype=torch.int32),
        torch.zeros((n, 3), dtype=torch.float32),
        torch.zeros(n, dtype=torch.int32),
    )


def compute_cov2d_bounds(n, covariance):
    outputs = _zeros((n, 3), (n, 1))
    _run("compute_cov2d_bounds", n, (c.c_uint(n), covariance), outputs)
    return outputs


def project_gaussians_forward(n, means, scales, glob_scale, quats, view, proj,
                              fx, fy, cx, cy, height, width, tiles, clip):
    outputs = (*_zeros((n, 6)), *_projection_outputs(n))
    _run("project_gaussians_forward", n, (
        c.c_uint(n), means, scales, c.c_float(glob_scale), quats, view, proj,
        (c.c_float * 4)(fx, fy, cx, cy), _dims(width, height), _dims(*tiles), c.c_float(clip),
    ), outputs)
    return outputs


def project_gaussians_backward(n, means, scales, glob_scale, quats, view, proj,
                               fx, fy, cx, cy, height, width, cov3d, radii,
                               conics, grad_xy, grad_depth, grad_conic):
    outputs = _zeros((n, 3), (n, 6), (n, 3), (n, 3), (n, 4))
    _run("project_gaussians_backward", n, (
        c.c_uint(n), means, scales, c.c_float(glob_scale), quats, view, proj,
        (c.c_float * 4)(fx, fy, cx, cy), _dims(width, height), cov3d, radii,
        conics, grad_xy, grad_depth, grad_conic,
    ), outputs)
    return outputs


def project_gaussians_2d_forward(n, means, elements, height, width, tiles, clip):
    outputs = _projection_outputs(n)
    _run("project_gaussians_2d_forward", n, (
        c.c_uint(n), means, elements, _dims(width, height), _dims(*tiles), c.c_float(clip),
    ), outputs)
    return outputs


def project_gaussians_2d_backward(n, means, elements, height, width, radii,
                                  conics, grad_xy, grad_depth, grad_conic):
    outputs = _zeros((n, 3), (n, 2), (n, 3))
    _run("project_gaussians_2d_backward", n, (
        c.c_uint(n), means, elements, _dims(width, height),
        radii, conics, grad_xy, grad_depth, grad_conic,
    ), outputs)
    return outputs


def project_gaussians_2d_scale_rot_forward(n, means, scales, rotation, height, width, tiles, clip):
    outputs = _projection_outputs(n)
    _run("project_gaussians_2d_scale_rot_forward", n, (
        c.c_uint(n), means, scales, rotation, _dims(width, height), _dims(*tiles), c.c_float(clip),
    ), outputs)
    return outputs


def project_gaussians_2d_scale_rot_backward(n, means, scales, rotation, height, width,
                                            radii, conics, grad_xy, grad_depth, grad_conic):
    outputs = _zeros((n, 3), (n, 2), (n, 2), tuple(rotation.shape))
    _run("project_gaussians_2d_scale_rot_backward", n, (
        c.c_uint(n), means, scales, rotation, _dims(width, height),
        radii, conics, grad_xy, grad_depth, grad_conic,
    ), outputs)
    return outputs


def compute_sh_forward(n, degree, degrees_to_use, directions, coefficients):
    output, = _zeros((n, 3))
    _run("compute_sh_forward", n, (
        c.c_uint(n), c.c_uint(degree), c.c_uint(degrees_to_use), directions, coefficients,
    ), (output,))
    return output


def compute_sh_backward(n, degree, degrees_to_use, directions, grad_colors):
    output, = _zeros((n, (degree + 1) ** 2, 3))
    _run("compute_sh_backward", n, (
        c.c_uint(n), c.c_uint(degree), c.c_uint(degrees_to_use), directions, grad_colors,
    ), (output,))
    return output


def map_gaussian_to_intersects(n, intersections, centers, depths, radii, counts, tiles):
    if centers.shape != (n, 2) or any(x.numel() != n for x in (depths, radii, counts)):
        raise ValueError("Projection tensors must contain one entry per Gaussian")
    outputs = (
        torch.zeros(intersections, dtype=torch.int64),
        torch.zeros(intersections, dtype=torch.int32),
    )
    _run("map_gaussian_to_intersects", n, (
        c.c_uint(n), centers, depths, radii, counts, _dims(*tiles), c.c_int(intersections),
    ), outputs)
    return outputs


def bin_and_sort(n, intersections, centers, depths, radii, counts, tiles, *, raster_only=False, alpha_inputs=()):
    """Metal histogram/scatter and tile sort, with an exact dense-tile fallback."""
    if _BACKEND.get() != "metal":
        return None
    tile_count = tiles[0] * tiles[1]
    keys = torch.zeros(intersections, dtype=torch.int64)
    ids = torch.zeros(intersections, dtype=torch.int32)
    sorted_keys = torch.empty_like(keys)
    sorted_ids = torch.empty_like(ids)
    bins = torch.zeros((tile_count, 2), dtype=torch.int32)
    overflow = torch.zeros(1, dtype=torch.int32)
    # At equal depths, all splats contribute to a sum except when the upstream
    # first-256 cutoff is reached. Preserve torch.sort's selection in that case.
    limit = 256 if torch.all(depths == 0).item() else 1024
    if intersections:
        operation = "bin_and_sort_raster" if raster_only else "bin_and_sort"
        _run(operation, n, (
            c.c_uint(n), centers, depths, radii, counts, _dims(*tiles),
            c.c_int(intersections), c.c_uint(limit),
        ), (keys, ids, sorted_keys, sorted_ids, bins, overflow), extra_inputs=alpha_inputs)
    if overflow.item():
        sorted_keys, permutation = torch.sort(keys)
        sorted_ids = torch.gather(ids, 0, permutation)
    if raster_only:
        return sorted_ids, bins
    return keys, ids, sorted_keys, sorted_ids, bins


def get_tile_bin_edges(n, ids, tile_count=None):
    if ids.numel() != n:
        raise ValueError("Intersection count does not match the sorted IDs")
    last_tile = int(ids.reshape(-1)[-1]) >> 32 if n else -1
    if tile_count is None:
        tile_count = last_tile + 1
    if n and (int(ids.reshape(-1)[0]) < 0 or last_tile >= tile_count):
        raise ValueError("Sorted intersection IDs reference a tile outside the image")
    bins = torch.zeros((tile_count, 2), dtype=torch.int32)
    _run("get_tile_bin_edges", n, (c.c_uint(n), ids), (bins,))
    return bins


def _raster_forward(mode, tiles, block, image, ids, bins, xy, conics, colors, opacities,
                    background, *, beta=None, means_t=None, decay=None, time=0, threshold=0):
    width, height, _ = image
    channels = colors.shape[-1]
    params = _RasterParams(width, height, *block[:2], tiles[0], channels, mode, time, threshold)
    outputs = (*_zeros((height, width, channels), (height, width)),
               torch.zeros((height, width), dtype=torch.int32))
    empty = torch.empty(0, dtype=torch.float32)
    extra = tuple(empty if x is None else x for x in (beta, means_t, decay))
    _run("raster_forward", width * height, (
        params, ids, bins, xy, conics, colors, opacities, background, *extra,
    ), outputs)
    return outputs


def _raster_backward(mode, height, width, block_h, block_w, ids, bins, xy, conics,
                     colors, opacities, background, final_t, final_idx, grad_image, grad_alpha,
                     *, beta=None, means_t=None, decay=None, time=0, threshold=0):
    n, channels = colors.shape
    tiles_x = (width + block_w - 1) // block_w
    params = _RasterParams(width, height, block_w, block_h, tiles_x, channels, mode, time, threshold)
    outputs = _zeros((n, 2), (n, 3), (n, channels), tuple(opacities.shape))
    extra = tuple(torch.empty(0, dtype=torch.float32) if x is None else x for x in (beta, means_t, decay))
    grad_extra = tuple(torch.zeros_like(x) for x in extra)
    workspace, = _zeros((height, width, channels) if channels != 3 and mode in (0, 3) else (0,))
    _run("raster_backward", width * height, (
        params, ids, bins, xy, conics, colors, opacities, background,
        *extra, final_t, final_idx, grad_image, grad_alpha,
    ), (*outputs, *grad_extra, workspace))
    return (*outputs, *(x for x in grad_extra if x.numel()))


def rasterize_forward(*args):
    return _raster_forward(0, *args)


def rasterize_backward(*args):
    return _raster_backward(0, *args)


def rasterize_sum_forward(*args):
    return _raster_forward(4 if _raster_flags() & 1024 else 1, *args)


def rasterize_sum_backward(*args):
    return _raster_backward(4 if _raster_flags() & 1024 else 1, *args)


def rasterize_general_forward(*args, beta):
    return _raster_forward(2, *args, beta=beta)


def rasterize_general_backward(*args, beta):
    return _raster_backward(2, *args, beta=beta)


def rasterize_video_forward(*args, means_t, decay, time, threshold):
    return _raster_forward(3, *args, means_t=means_t, decay=decay, time=time, threshold=threshold)


def rasterize_video_backward(*args, means_t, decay, time, threshold):
    return _raster_backward(3, *args, means_t=means_t, decay=decay, time=time, threshold=threshold)

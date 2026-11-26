"""Fused 2D Metal rendering with graph-owned intermediate buffers."""

import ctypes as c
import math
import operator
import os
from pathlib import Path
import platform
from functools import lru_cache
from time import perf_counter
import weakref

import torch

from . import backend
from ._validation import image_size


_STAGE_NAMES = (
    "project", "intersection_scan", "bin_and_sort", "raster_forward",
    "raster_backward_partials", "raster_backward_reduce", "project_backward", "unused",
    "parameter_transform", "mse_gradient", "mse_reduce", "parameter_backward", "adan_update",
    "parameter_pack", "bin2d_count", "bin2d_prefix", "bin2d_scatter", "bin2d_simd_sort",
    "tile_parameter_gather", "scan_offsets", "scan_add", "empty_image", "raster_forward_mse_gradient", "training_batch_record",
)


class _Profile(c.Structure):
    _fields_ = [
        ("summary", backend._KernelProfile),
        ("stages", c.c_double * 24),
        ("submissions", c.c_size_t), ("synchronizations", c.c_size_t), ("retries", c.c_size_t),
        *((name, c.c_double) for name in (
            "commit_seconds", "wait_seconds", "counter_resolve_seconds", "profiling_setup_seconds",
            "counter_seconds", "gpu_span_seconds", "commit_to_gpu_seconds", "gpu_to_return_seconds", "driver_schedule_seconds",
            "counter_union_seconds", "counter_overlap_seconds",
        )),
        *((name, c.c_size_t) for name in (
            "encoders", "dispatches", "barriers", "clear_bytes", "allocated_buffers", "allocated_bytes", "profiling_mode",
            "fixed_tile_id_bytes", "backward_work_order_bytes",
        )),
    ]


@lru_cache
def _library():
    lib = backend._library("metal")
    version = getattr(lib, "gi_resident_protocol_version", None)
    if version is not None:
        version.argtypes = []
        version.restype = c.c_uint
    if version is None or version() != 3:
        raise RuntimeError("Resident library/source protocol mismatch; use a matching source snapshot for baseline benchmarks")
    pointer = c.POINTER(backend._Buffer)
    signatures = {
        "gi_resident_supported": [c.c_char_p, c.POINTER(c.c_int)],
        "gi_resident_create": [c.c_char_p, c.c_uint, c.c_uint, c.c_uint, c.c_uint, c.c_uint, c.POINTER(c.c_void_p)],
        "gi_resident_forward": [c.c_void_p, pointer, pointer, c.c_int, c.POINTER(c.c_int)],
        "gi_resident_intersections": [c.c_void_p, pointer],
        "gi_resident_render_sorted": [c.c_void_p, pointer, pointer, c.c_int],
        "gi_resident_backward": [c.c_void_p, pointer, pointer, c.c_int],
        "gi_resident_full_redraw": [c.c_void_p, c.c_uint, c.c_int],
        "gi_resident_redraw": [c.c_void_p, pointer, c.c_uint, c.c_int],
        "gi_resident_activate": [c.c_void_p, pointer, c.c_void_p, c.POINTER(c.c_void_p)],
        "gi_resident_input": [c.c_void_p, c.c_uint, c.c_size_t, c.POINTER(c.c_void_p)],
        "gi_resident_prepare_raster": [c.c_void_p],
        "gi_resident_take_image": [c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)],
    }
    for name, types in signatures.items():
        getattr(lib, name).argtypes = types
        getattr(lib, name).restype = c.c_char_p
    for name, types in {
        "gi_resident_compat_probe": [pointer, pointer, c.c_uint],
        "gi_resident_compat_sort": [c.c_void_p, c.c_uint],
        "gi_resident_full_batch_info": [c.c_void_p, c.POINTER(c.c_uint)],
    }.items():
        if hasattr(lib, name):
            getattr(lib, name).argtypes = types
            getattr(lib, name).restype = c.c_char_p
    lib.gi_cpu_tanh.argtypes = [c.c_void_p, c.c_void_p, c.c_uint, c.c_void_p]
    lib.gi_cpu_tanh.restype = None
    lib.gi_resident_release.argtypes = [c.c_void_p]
    lib.gi_resident_release.restype = None
    lib.gi_resident_image_release.argtypes = [c.c_void_p]
    lib.gi_resident_image_release.restype = None
    lib.gi_resident_profile.argtypes = [c.c_void_p, c.POINTER(_Profile), c.POINTER(c.c_uint)]
    lib.gi_resident_profile.restype = None
    return lib


def _check(error):
    if error:
        raise RuntimeError(error.decode())


@lru_cache
def _supported():
    supported = c.c_int()
    _check(_library().gi_resident_supported(backend._metal_source(), c.byref(supported)))
    return bool(supported.value)


def _buffers(tensors):
    return (backend._Buffer * len(tensors))(*(
        backend._Buffer(tensor.data_ptr(), tensor.nbytes, 1) if tensor is not None
        else backend._Buffer(None, 0, 1) for tensor in tensors
    ))


@lru_cache
def _compat_sort_supported():
    """Check unstable tie order against this installed torch/SDK combination.

    Use a local generator: capability detection must not consume training RNG.
    An unknown runtime keeps the original torch.sort fallback.
    """
    library = _library()
    if not hasattr(library, "gi_resident_compat_probe"):
        return False
    generator = torch.Generator().manual_seed(271126)
    try:
        for count in (0, 1, 5, 23, 24, 25, 127, 128, 129, 256, 257, 65535, 65536, 65537, 131073):
            random = torch.randint(0, 94000, (count,), generator=generator, dtype=torch.int32)
            ramp = torch.arange(count, dtype=torch.int32)
            patterns = (random, random % 3, torch.zeros_like(random), random.sort().values,
                        random.sort(descending=True).values, ramp % 257, torch.minimum(ramp, count-ramp))
            for keys in patterns:
                expected = torch.sort(keys.to(torch.int64)).indices
                output = torch.empty_like(keys)
                for workers in (1, 4):
                    _check(library.gi_resident_compat_probe(_buffers((keys,)), _buffers((output,)), workers))
                    if not torch.equal(output.to(torch.int64), expected):
                        return False
    except RuntimeError:
        return False
    return True


class _State:
    def __init__(self, count, width, height, kind, planar=False, inference=False, fast_exp=False):
        self.handle = c.c_void_p()
        count, width, height = map(operator.index, (count, width, height))
        if count < 0 or min(width, height) < 1:
            raise ValueError("Gaussian count must be nonnegative and image dimensions positive")
        image_size(height, width)
        self.library = _library()
        options = (backend._METAL_OPTIONS.get() | backend._raster_flags() | backend._forward_flags()
                   | (8 if planar else 0) | (64 if inference else 0))
        if (inference or fast_exp) and backend._FAST_INFERENCE_EXP.get():
            options |= 128
        if (inference or fast_exp) and backend._UNORDERED_INFERENCE.get():
            options |= 512
        _check(self.library.gi_resident_create(
            backend._metal_source(), count, width, height, kind, options, c.byref(self.handle),
        ))

    def __del__(self):
        self.close()

    def close(self):
        if self.handle:
            self.library.gi_resident_release(self.handle)
            self.handle = None

    def profile(self):
        profile, count = _Profile(), c.c_uint()
        self.library.gi_resident_profile(self.handle, c.byref(profile), c.byref(count))
        return profile, count.value

    def forward(self, inputs, outputs, detailed):
        status = c.c_int()
        _check(self.library.gi_resident_forward(
            self.handle, _buffers(inputs), _buffers(outputs), detailed, c.byref(status),
        ))
        if status.value:
            sorted_ids = self.sort_indices()
            _check(self.library.gi_resident_render_sorted(
                self.handle, _buffers((sorted_ids,)), _buffers(outputs), detailed,
            ))

    def sort_indices(self):
        """Return torch IDs, or None when exact IDs were written natively."""
        if os.environ.get("GSPLAT_METAL_COMPAT_SORT", "auto") != "torch" and _compat_sort_supported():
            _check(self.library.gi_resident_compat_sort(self.handle, torch.get_num_threads()))
            return None
        _, count = self.profile()
        keys = torch.empty(count, dtype=torch.int64)
        ids = torch.empty(count, dtype=torch.int32)
        _check(self.library.gi_resident_intersections(self.handle, _buffers((keys, ids))))
        _, permutation = torch.sort(keys)
        return ids[permutation].contiguous()

    def take_image(self, height, width):
        allocation, data = c.c_void_p(), c.c_void_p()
        _check(self.library.gi_resident_take_image(self.handle, c.byref(allocation), c.byref(data)))
        memory = (c.c_float * (height*width*3)).from_address(data.value)
        weakref.finalize(memory, self.library.gi_resident_image_release, allocation)
        # frombuffer retains memory and its finalizer for the storage lifetime,
        # including views. Metal has completed before exposing this CPU tensor.
        return torch.frombuffer(memory, dtype=torch.float32).view(1, 3, height, width)

    def record(self, name, started, profile, **extra):
        sink = backend._PROFILE_SINK.get()
        if sink is None:
            return
        seconds = perf_counter() - started
        event = {
            "name": name, "backend": "metal", "invocations": 1,
            "prepare_seconds": 0, "native_seconds": seconds, "total_seconds": seconds,
            **{field: getattr(profile.summary, field) for field, _ in profile.summary._fields_},
            "submissions": profile.submissions,
            "production_submissions": profile.synchronizations,
            "synchronizations": profile.synchronizations,
            "capacity_retries": profile.retries,
            **{field: getattr(profile, field) for field, _ in profile._fields_[5:]},
        }
        event.update(extra)
        sink(event)
        sorting = sum(profile.stages[14:18])
        if sorting:
            sink({"name": "resident_stage.bin_and_sort", "backend": "metal", "invocations": 1,
                  "gpu_seconds": sorting, "stage_only": True, "aggregate": True})
        for stage, seconds in zip(_STAGE_NAMES, profile.stages):
            if stage == "raster_backward_partials" and profile.stages[5] == 0:
                stage = "raster_backward_direct"
            if seconds:
                sink({
                    "name": "resident_stage." + stage, "backend": "metal", "invocations": 1,
                    "gpu_seconds": seconds, "stage_only": True,
                })


class _Render2d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, means, shape, rotation, colors, opacity, background, kind, height, width, planar):
        ctx.set_materialize_grads(False)
        # Decoded/quantized attributes already have CPU activations applied.
        # Completed NCHW inference can still use the same GPU fast paths.
        state = _State(means.shape[0], width, height, kind, planar, inference=planar)
        ctx.state = state
        outputs = (
            None if planar else means.new_empty((height, width, 3)), torch.empty_like(means),
            torch.empty(means.shape[0], dtype=torch.int32),
        )
        inputs = tuple(value.contiguous() for value in (means, shape, rotation, colors, opacity, background))
        detailed = int(backend._PROFILE_SINK.get() is not None)
        started = perf_counter()
        state.forward(inputs, outputs, detailed)
        if planar:
            outputs = (state.take_image(height, width), *outputs[1:])
        if detailed:
            profile, _ = state.profile()
            state.record("resident_forward", started, profile)
        ctx.save_for_backward(means, shape, rotation, colors, opacity, background, outputs[1], outputs[2])
        ctx.mark_non_differentiable(outputs[2])
        return outputs

    @staticmethod
    def backward(ctx, grad_image, grad_xy, grad_radii):
        means, shape, rotation, colors, opacity, _, _, _ = ctx.saved_tensors
        inputs = tuple(value.contiguous() if value is not None else None for value in (grad_image, grad_xy))
        outputs = tuple(torch.empty_like(value) for value in (means, shape, rotation, colors, opacity))
        detailed = int(backend._PROFILE_SINK.get() is not None)
        started = perf_counter()
        _check(ctx.state.library.gi_resident_backward(
            ctx.state.handle, _buffers(inputs), _buffers(outputs), detailed,
        ))
        if detailed:
            profile, _ = ctx.state.profile()
            ctx.state.record("resident_backward", started, profile)
        return (*outputs, None, None, None, None, None)


def render_2d(means, shape, colors, opacity, height, width, background, rotation=None, *, image_output=False):
    """Return image, centers and radii. image_output requests clamped, contiguous NCHW."""
    kind = int(rotation is not None)
    if rotation is None:
        rotation = means.new_empty(0)
    tensors = (means, shape, rotation, colors, opacity, background)
    if any(value.device.type != "cpu" or value.dtype != torch.float32 for value in tensors):
        raise TypeError("Resident rendering requires CPU float32 input tensors")
    n = means.shape[0]
    expected = ((n, 2), (n, 2 if kind else 3), (n, 3))
    if (means.shape, shape.shape, colors.shape) != expected or opacity.numel() != n or background.shape != (3,):
        raise ValueError("Invalid 2D Gaussian parameter shapes")
    if kind and rotation.numel() != n:
        raise ValueError("Each Gaussian requires one rotation angle")
    image_size(height, width)
    tiles = ((width + 15) // 16, (height + 15) // 16, 1)
    if backend._BACKEND.get() != "metal" or n == 0 or not _supported():
        from .project_gaussians_2d import project_gaussians_2d
        from .project_gaussians_2d_scale_rot import project_gaussians_2d_scale_rot
        from .rasterize_sum import rasterize_gaussians_sum

        if kind:
            projection = project_gaussians_2d_scale_rot(means, shape, rotation, height, width, tiles)
        else:
            projection = project_gaussians_2d(means, shape, height, width, tiles)
        image = rasterize_gaussians_sum(
            *projection, colors, opacity, height, width, background=background,
        )
        xy, radii = projection[0], projection[2]
    else:
        planar = image_output and not torch.is_grad_enabled()
        image, xy, radii = _Render2d.apply(*tensors, kind, height, width, planar)
        if planar:
            return image, xy, radii
    if image_output:
        image = image.clamp(0, 1).permute(2, 0, 1).unsqueeze(0).contiguous()
    return image, xy, radii


@lru_cache
def _cpu_tanh_function():
    # Use the installed PyTorch's own vector function only when it matches
    # that build's CPU tanh. Other builds retain the ordinary PyTorch path.
    if platform.machine() not in ("arm64", "aarch64"):
        return None
    try:
        library = c.CDLL(str(Path(torch.__file__).parent/"lib/libtorch_cpu.dylib"))
        function = c.cast(library.Sleef_tanhf4_u10, c.c_void_p)
    except (OSError, AttributeError):
        return None
    probe = torch.cat((torch.linspace(-20, 20, 4096, dtype=torch.float32), torch.tensor(
        [0., -0., 1.e-30, -1.e-30, 90., -90., float("inf"), -float("inf")], dtype=torch.float32)))
    actual = torch.empty_like(probe)
    _library().gi_cpu_tanh(probe.data_ptr(), actual.data_ptr(), probe.numel(), function)
    if not torch.equal(actual.view(torch.int32), torch.tanh(probe).view(torch.int32)):
        return None
    return library, function


def render_2d_inference(model):
    """Reuse byte-checked CPU activations and recompute the full GPU forward."""
    if backend._BACKEND.get() != "metal" or torch.is_grad_enabled():
        return None
    detailed = int(backend._PROFILE_SINK.get() is not None)
    entered = perf_counter() if detailed else 0
    kind = int(hasattr(model, "_scaling"))
    count = model._xyz.shape[0]
    raw_shape = model._scaling if kind else model._cholesky
    bound = model.bound if kind else model.cholesky_bound
    tensors = (model._xyz, raw_shape, model.get_features, model._opacity, model.background)
    if kind:
        tensors += (model._rotation,)
    if (not count or any(t.device.type != "cpu" or t.dtype != torch.float32 for t in tensors)
            or bound.device.type != "cpu" or bound.dtype != torch.float32
            or not _supported()):
        return None
    expected = ((count, 2), (count, 2 if kind else 3), (count, 3))
    if (tuple(t.shape for t in tensors[:3]) != expected or model._opacity.numel() != count
            or model.background.shape != (3,)
            or (kind and (model._rotation.numel() != count or model.rotation_activation is not torch.sigmoid))):
        return None
    state = _State(count, model.W, model.H, kind, planar=True, inference=True)
    def shared_input(slot, shape, count):
        pointer = c.c_void_p()
        _check(state.library.gi_resident_input(state.handle, slot, count*4, c.byref(pointer)))
        memory = (c.c_float*count).from_address(pointer.value)
        memory._state = state
        return torch.frombuffer(memory, dtype=torch.float32).view(shape)
    activation_started = perf_counter() if detailed else 0
    cpu_math = _cpu_tanh_function()
    dimensions = 2 if kind else 3
    rotation_pointer = c.c_void_p()
    if cpu_math is not None:
        if tuple(bound.shape) in ((dimensions,), (1, dimensions)):
            packed_bound = bound.contiguous()
        else:
            expanded = torch.broadcast_to(bound, (count, dimensions))
            packed_bound = expanded[0].contiguous() if expanded.stride(0) == 0 else expanded.contiguous()
        activation_inputs = (model._xyz.contiguous(), raw_shape.contiguous(), packed_bound,
                             model._rotation.contiguous() if kind else None)
        _check(state.library.gi_resident_activate(
            state.handle, _buffers(activation_inputs), cpu_math[1], c.byref(rotation_pointer)))
        means = shape = None
    else:
        means = shared_input(0, model._xyz.shape, model._xyz.numel())
        shape = shared_input(1, raw_shape.shape, raw_shape.numel())
        torch.tanh(model._xyz, out=means)
        torch.add(raw_shape, bound, out=shape)
        if kind:
            shape.abs_()
    rotation = None
    if kind:
        if cpu_math is not None:
            if rotation_pointer.value:
                memory = (c.c_float*model._rotation.numel()).from_address(rotation_pointer.value)
                rotation = torch.frombuffer(memory, dtype=torch.float32).view_as(model._rotation)
        else:
            rotation = shared_input(2, model._rotation.shape, model._rotation.numel())
        if rotation is not None:
            torch.sigmoid(model._rotation, out=rotation)
            # Multiplication by two is exact for sigmoid's [0, 1] FP32 output.
            rotation.mul_(2*math.pi)
        # Native activations already reside in the session's Rotation buffer.
        if cpu_math is not None:
            rotation = None
    activation_seconds = perf_counter()-activation_started if detailed else 0
    inputs = (means, shape, rotation, *(t.contiguous() for t in tensors[2:5]))
    outputs = (None, torch.empty_like(model._xyz), torch.empty(count, dtype=torch.int32))
    started = perf_counter()
    state.forward(inputs, outputs, detailed)
    image = state.take_image(model.H, model.W)
    if detailed:
        profile, intersections = state.profile()
        state.record("resident_forward", started, profile, intersections=intersections,
                     cpu_parameter_seconds=activation_seconds,
                     cpu_prepare_seconds=started-entered,
                     helper_total_seconds=perf_counter()-entered)
    state.close()
    return image, outputs[1], outputs[2]

# Compatibility for callers of the Cholesky-specific inference entry point.
render_cholesky_inference = render_2d_inference

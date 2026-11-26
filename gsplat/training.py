"""Explicit GPU-owned training state for unquantized 2D GaussianImage models.

The CPU model is a checkpoint/render mirror. Call sync() before reading its
parameters; step() reads back only status and the scalar pre-update MSE.
"""

import ctypes as c
from functools import lru_cache
import math
import operator
from time import perf_counter

import torch

from optimizer import Adan
from . import backend
from .resident import _State, _buffers, _check, _library, _supported


class _Options(c.Structure):
    _fields_ = [
        *((name, c.c_uint) for name in ("count", "kind", "step", "bf16")),
        *((name, c.c_float) for name in (
            "lr", "beta1", "beta2", "beta3", "eps", "weight_decay",
            "step_size", "step_size_diff", "correction3_sqrt",
        )),
        ("no_prox", c.c_uint),
        *((name, c.c_float) for name in ("complement1", "complement2", "complement3", "decay_factor")),
        ("clamp_mask", c.c_uint),
        ("bound_stride", c.c_uint),
    ]


@lru_cache
def _clamp_mask():
    with torch.enable_grad():
        boundaries = torch.tensor([0., 1.], dtype=torch.float32, requires_grad=True)
        gradient, = torch.autograd.grad(boundaries.clamp(0, 1).sum(), (boundaries,))
    return int(gradient[0] != 0) | (int(gradient[1] != 0) << 1)


@lru_cache
def _training_library():
    lib = _library()
    pointer = c.POINTER(backend._Buffer)
    signatures = {
        "gi_training_create": [c.c_char_p, c.c_uint, c.c_uint, c.c_uint, c.c_uint, c.c_uint, pointer, c.POINTER(c.c_void_p)],
        "gi_training_step": [c.c_void_p, c.POINTER(_Options), c.c_int, c.POINTER(c.c_float), c.POINTER(c.c_int)],
        "gi_training_batch": [c.c_void_p, c.POINTER(_Options), c.c_uint, c.c_int, c.POINTER(c.c_float), c.POINTER(c.c_uint)],
        "gi_training_sorted": [c.c_void_p, pointer, c.POINTER(_Options), c.c_int, c.POINTER(c.c_float)],
        "gi_training_snapshot": [c.c_void_p, pointer],
        "gi_training_geometry": [c.c_void_p, pointer],
    }
    for name, types in signatures.items():
        getattr(lib, name).argtypes = types
        getattr(lib, name).restype = c.c_char_p
    lib.gi_training_release.argtypes = [c.c_void_p]
    lib.gi_training_release.restype = None
    return lib


class _TrainingState(_State):
    def __init__(self, count, width, height, kind, inputs):
        self.handle = c.c_void_p()
        self.library = _training_library()
        _check(self.library.gi_training_create(
            backend._metal_source(), count, width, height, kind,
            backend._METAL_OPTIONS.get() | (128 if backend._FAST_TRAINING_EXP.get() else 0)
            | (256 if backend._RELAXED_TRAINING_REDUCTION.get() else 0),
            _buffers(inputs), c.byref(self.handle),
        ))

    def __del__(self):
        self.close()

    def close(self):
        if self.handle:
            self.library.gi_training_release(self.handle)
            self.handle = c.c_void_p()


class MetalTrainer:
    """Train L2 + Adan on Metal; FP32 by default, optional BF16 partial storage.

    Target, master parameters, gradients and Adan state remain Metal resources.
    BF16 rounds only tile/Gaussian color/opacity partials. Geometry gradients,
    arithmetic and the optimizer remain FP32. Quantization and SSIM use autograd.
    """

    def __init__(self, model, target, precision="fp32"):
        if precision not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16")
        if backend._BACKEND.get() != "metal" or not _supported():
            raise ValueError("MetalTrainer requires the supported Metal backend")
        if getattr(model, "quantize", True) or getattr(model, "loss_type", None) != "L2":
            raise ValueError("MetalTrainer supports unquantized 2D models with L2 loss")
        if not isinstance(model.optimizer, Adan) or len(model.optimizer.param_groups) != 1:
            raise ValueError("MetalTrainer requires a single Adan parameter group")
        if model.optimizer.defaults["max_grad_norm"] != 0:
            raise ValueError("MetalTrainer does not support gradient clipping")
        if not isinstance(model.scheduler, torch.optim.lr_scheduler.StepLR):
            raise ValueError("MetalTrainer requires StepLR scheduling")
        self.model, self.precision = model, precision
        self.kind = int(hasattr(model, "_scaling"))
        self.parameters = [model._xyz, model._scaling, model._rotation, model._features_dc] if self.kind else [
            model._xyz, model._cholesky, model._features_dc,
        ]
        self.group = model.optimizer.param_groups[0]
        if {id(p) for p in self.parameters} != {id(p) for p in self.group["params"]}:
            raise ValueError("Unexpected parameters in the optimizer")
        if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in self.parameters):
            raise ValueError("CPU float32 checkpoint parameters are required")
        self.count = model.init_num_points
        if self.count < 1 or any(not p.requires_grad for p in self.parameters):
            raise ValueError("Training requires nonempty trainable parameters")
        dimensions = 2 if self.kind else 3
        shapes = [(self.count, 2), (self.count, dimensions)]
        if self.kind:
            shapes.append((self.count, 1))
        shapes.append((self.count, 3))
        if [tuple(p.shape) for p in self.parameters] != shapes:
            raise ValueError("Training parameter shapes must agree with init_num_points")
        if self.kind and model.rotation_activation is not torch.sigmoid:
            raise ValueError("MetalTrainer requires sigmoid rotation; use model.train_iter for custom activations")
        if target.shape != (1, 3, model.H, model.W) or target.device.type != "cpu" or target.dtype != torch.float32:
            raise ValueError("Target must be CPU float32 with shape (1, 3, H, W)")
        self.steps = self.group.get("step", 0)
        self.state_names = ("exp_avg", "exp_avg_sq", "exp_avg_diff", "neg_pre_grad")
        initial = [self._flatten(self.parameters)]
        for name in self.state_names:
            initial.append(self._flatten([
                model.optimizer.state[p].get(name, torch.zeros_like(p)) for p in self.parameters
            ]))
        bound = model.bound if self.kind else model.cholesky_bound
        buffers = (model._opacity, model.background, bound)
        if any(t.device.type != 'cpu' or t.dtype != torch.float32 or t.requires_grad for t in buffers):
            raise ValueError("Opacity, background and covariance offsets must be frozen CPU float32 tensors")
        if model._opacity.numel() != self.count or model.background.shape != (3,):
            raise ValueError("Invalid opacity or background shape")
        try:
            expanded_bound = torch.broadcast_to(bound, (self.count, dimensions))
        except RuntimeError as error:
            raise ValueError("Covariance offsets must broadcast to the Gaussian shape parameters") from error
        self.bound_stride = 0 if self.count == 1 or expanded_bound.stride(0) == 0 else dimensions
        native_bound = expanded_bound.contiguous() if self.bound_stride else expanded_bound[0].contiguous()
        initial += [model._opacity.contiguous(), model.background.contiguous(), native_bound,
                    target[0].permute(1, 2, 0).contiguous()]
        work_order = None
        if precision == "fp32":
            # Visit nearby Gaussian centers together so their gradient reads
            # can share cache lines. Each Gaussian retains its original ID.
            size = model._xyz.new_tensor((model.W, model.H))
            centers = (model._xyz.detach().tanh()*0.5+0.5)*size
            cells = (centers/8).to(torch.int64).clamp_min_(0)
            key = cells[:, 1]*((model.W+7)//8+1) + cells[:, 0]
            work_order = torch.argsort(key, stable=True).to(torch.int32)
        initial.append(work_order)
        self._state = _TrainingState(self.count, model.W, model.H, self.kind, initial)
        self._closed = False
        self._completed_steps = 0

    @staticmethod
    def _flatten(values):
        return torch.cat([value.detach().reshape(-1) for value in values])

    def _options(self, step=None, lr=None):
        beta1, beta2, beta3 = self.group["betas"]
        step = self.steps + 1 if step is None else step
        lr = self.group["lr"] if lr is None else lr
        decay = self.group["weight_decay"]
        return _Options(
            self.count, self.kind, step, self.precision == "bf16",
            lr, beta1, beta2, beta3, self.group["eps"], decay,
            lr/(1-beta1**step), lr*beta2/(1-beta2**step), math.sqrt(1-beta3**step),
            self.group["no_prox"], 1-beta1, 1-beta2, 1-beta3,
            1-lr*decay if self.group["no_prox"] else 1+lr*decay,
            _clamp_mask(),
            self.bound_stride,
        )

    def step(self):
        if self._closed:
            raise RuntimeError("MetalTrainer is closed")
        state, options = self._state, self._options()
        detailed = int(backend._PROFILE_SINK.get() is not None)
        loss, status = c.c_float(), c.c_int()
        started = perf_counter()
        _check(state.library.gi_training_step(
            state.handle, c.byref(options), detailed, c.byref(loss), c.byref(status),
        ))
        if status.value:
            _, count = state.profile()
            keys, ids = torch.empty(count, dtype=torch.int64), torch.empty(count, dtype=torch.int32)
            _check(state.library.gi_resident_intersections(state.handle, _buffers((keys, ids))))
            _, permutation = torch.sort(keys)
            sorted_ids = ids[permutation].contiguous()
            _check(state.library.gi_training_sorted(
                state.handle, _buffers((sorted_ids,)), c.byref(options), detailed, c.byref(loss),
            ))
        if detailed:
            profile, _ = state.profile()
            state.record("training_step", started, profile, steps_requested=1, steps_completed=1)
        return self._accept_step(loss.value)

    def _accept_step(self, loss):
        self.steps += 1
        self._completed_steps += 1
        self.group["step"] = self.steps
        scheduler = self.model.scheduler
        scheduler.last_epoch += 1
        scheduler._step_count += 1
        if scheduler.last_epoch % scheduler.step_size == 0:
            self.group["lr"] *= scheduler.gamma
        scheduler._last_lr = [self.group["lr"]]
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite Metal training loss")
        psnr = -10*math.log10(loss) if loss else float("inf")
        return torch.tensor(loss, dtype=torch.float32), psnr

    def step_many(self, count, *, profile_batches=False):
        """Advance count steps, using at most 16 FP32 steps per submission."""
        if self._closed:
            raise RuntimeError("MetalTrainer is closed")
        count = operator.index(count)
        if count < 1:
            raise ValueError("count must be positive")
        if count > 16:
            results = []
            for start in range(0, count, 16):
                results.extend(self.step_many(min(16, count-start), profile_batches=profile_batches))
            return results
        profiling = backend._PROFILE_SINK.get() is not None
        if self.precision != "fp32" or (profiling and not profile_batches):
            return [self.step() for _ in range(count)]

        scheduler = self.model.scheduler
        lr = self.group["lr"]
        options = (_Options * count)()
        for i in range(count):
            options[i] = self._options(self.steps + i + 1, lr)
            if (scheduler.last_epoch + i + 1) % scheduler.step_size == 0:
                lr *= scheduler.gamma

        losses, completed = (c.c_float * count)(), c.c_uint()
        state = self._state
        started = perf_counter() if profiling else 0
        _check(state.library.gi_training_batch(
            state.handle, options, count, int(profiling), losses, c.byref(completed)))
        if profiling:
            profile, intersections = state.profile()
            state.record("training_batch", started, profile, steps_requested=count,
                         steps_completed=completed.value, intersections=intersections)
        results = [self._accept_step(losses[i]) for i in range(completed.value)]
        results.extend(self.step() for _ in range(count - completed.value))
        return results

    def snapshot(self, optimizer=True, gradients=False):
        if self._closed:
            raise RuntimeError("MetalTrainer is closed")
        outputs = [torch.empty(self.count*8, dtype=torch.float32)]
        outputs += [torch.empty_like(outputs[0]) if optimizer else None for _ in range(4)]
        outputs.append(torch.empty_like(outputs[0]) if gradients else None)
        _check(self._state.library.gi_training_snapshot(self._state.handle, _buffers(outputs)))
        return dict(zip(("parameters", *self.state_names, "gradients"), outputs))

    def geometry(self):
        """Download pre-update geometry, image gradients and scratch for diagnostics."""
        if self._closed or self._completed_steps < 1:
            raise RuntimeError("Geometry requires a completed training step")
        n = self.count
        _, intersections = self._state.profile()
        outputs = [torch.empty((n, 2), dtype=torch.float32),
                   torch.empty((n, 2 if self.kind else 3), dtype=torch.float32),
                   torch.empty((n, 1), dtype=torch.float32) if self.kind else None,
                   torch.empty((n, 2), dtype=torch.float32),
                   torch.empty(n, dtype=torch.int32), torch.empty((n, 3), dtype=torch.float32),
                   torch.empty((self.model.H, self.model.W, 3), dtype=torch.float32),
                   torch.empty((self.model.H, self.model.W), dtype=torch.int32),
                   torch.empty(intersections, dtype=torch.int32),
                   torch.empty((((self.model.H+15)//16)*((self.model.W+15)//16), 2), dtype=torch.int32),
                   torch.empty((intersections, 14 if self.precision == "bf16" else 9),
                               dtype=torch.uint16 if self.precision == "bf16" else torch.float32)]
        _check(self._state.library.gi_training_geometry(self._state.handle, _buffers(outputs)))
        return dict(zip(("means", "shape", "rotation", "xy", "radii", "conic", "image_gradient", "final_idx", "ids", "bins", "partials"), outputs))

    @torch.no_grad()
    def sync(self, optimizer=True):
        """Refresh the CPU model for rendering/checkpointing or CPU continuation."""
        values = self.snapshot(optimizer)
        offset = 0
        for parameter in self.parameters:
            end = offset + parameter.numel()
            parameter.copy_(values["parameters"][offset:end].view_as(parameter))
            parameter.grad = None
            if optimizer:
                for name in self.state_names:
                    self.model.optimizer.state[parameter][name] = values[name][offset:end].view_as(parameter).clone()
            offset = end

    def close(self, sync=True):
        if not self._closed:
            if sync:
                self.sync()
            self._state.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close(sync=kind is None)

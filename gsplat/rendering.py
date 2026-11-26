"""Prepared GPU rendering for a frozen unquantized 2D image representation."""

import ctypes as c
import operator
from time import perf_counter

import torch

from . import backend
from .resident import _State, _buffers, _check, _supported


def _repeats(value):
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError("repeats must be an integer between 1 and 2**32-1") from error
    if not 1 <= value <= 0xffffffff:
        raise ValueError("repeats must be an integer between 1 and 2**32-1")
    return value


class MetalRenderer:
    """Keep projected parameters, tile lists and coverage masks on GPU.

    The model is copied at construction; reconstruct this renderer after changing
    its weights. render(readback=False) leaves pixels on GPU; readback() retrieves
    the latest frame. benchmark() measures cached raster throughput, excluding
    preprocessing, CPU image copying and presentation.
    """

    @torch.no_grad()
    def __init__(self, model):
        if backend._BACKEND.get() != "metal" or not _supported():
            raise ValueError("MetalRenderer requires the supported Metal backend")
        if getattr(model, "quantize", True) or not (hasattr(model, "_cholesky") or hasattr(model, "_scaling")):
            raise ValueError("MetalRenderer requires an unquantized 2D model")
        self.height, self.width = model.H, model.W
        kind = int(hasattr(model, "_scaling"))
        shape = model.get_scaling if kind else model.get_cholesky_elements
        rotation = model.get_rotation if kind else torch.empty(0, dtype=torch.float32)
        inputs = tuple(t.detach().contiguous() for t in (
            model.get_xyz, shape, rotation, model.get_features, model._opacity, model.background,
        ))
        if any(t.device.type != "cpu" or t.dtype != torch.float32 for t in inputs):
            raise ValueError("CPU float32 model parameters are required")
        count = model.init_num_points
        if (tuple(t.shape for t in inputs[:2]) != ((count, 2), (count, 2 if kind else 3))
                or inputs[3].shape != (count, 3) or inputs[4].numel() != count
                or inputs[5].shape != (3,) or (kind and inputs[2].numel() != count)):
            raise ValueError("Renderer parameter shapes must agree with init_num_points")
        self._state = _State(count, self.width, self.height, kind, planar=True, fast_exp=True)
        outputs = (None, None, None)  # The first frame stays resident until readback.
        state, status = self._state, c.c_int()
        _check(state.library.gi_resident_forward(state.handle, _buffers(inputs), _buffers(outputs), 0, c.byref(status)))
        if status.value:
            sorted_ids = state.sort_indices()
            _check(state.library.gi_resident_render_sorted(
                state.handle, _buffers((sorted_ids,)), _buffers(outputs), 0,
            ))
        _check(state.library.gi_resident_prepare_raster(state.handle))
        compat = c.c_uint()
        if hasattr(state.library, "gi_resident_full_batch_info"):
            _check(state.library.gi_resident_full_batch_info(state.handle, c.byref(compat)))
        self._dense_sort_replay = bool(compat.value)
        self._closed = False

    def _draw(self, repeats, readback, detailed):
        if self._closed:
            raise RuntimeError("MetalRenderer is closed")
        output = torch.empty((1, 3, self.height, self.width), dtype=torch.float32) if readback else None
        _check(self._state.library.gi_resident_redraw(self._state.handle, _buffers((output,)), repeats, detailed))
        return output

    def render(self, readback=True):
        started = perf_counter()
        detailed = int(backend._PROFILE_SINK.get() is not None)
        output = self._draw(1, readback, detailed)
        if detailed:
            profile, _ = self._state.profile()
            self._state.record("resident_render", started, profile)
        return output

    def readback(self):
        return self._draw(0, True, False)

    def benchmark(self, repeats=100):
        repeats = _repeats(repeats)
        started = perf_counter()
        self._draw(repeats, False, False)
        elapsed = perf_counter()-started
        profile, _ = self._state.profile()
        gpu = profile.summary.gpu_seconds/repeats
        return dict(prepared_gpu_seconds=gpu, prepared_gpu_fps=1/gpu,
                    prepared_batch_seconds_per_frame=elapsed/repeats,
                    prepared_benchmark_frames=repeats)

    def benchmark_full(self, repeats=100):
        """Recompute every GPU stage per frame, then wait once for the batch.

        CPU activations are frozen at construction. Intermediate images remain
        on the GPU and are overwritten; readback() returns the final frame.
        Dense scenes replay the exact CPU tie permutation established at setup;
        every frame validates tile membership and reconstructs the sorted IDs.
        This reuse is reported as dense_sort_replay in the returned metrics.
        This reports GPU pipeline throughput, not synchronous model() FPS.
        """
        if self._closed:
            raise RuntimeError("MetalRenderer is closed")
        repeats = _repeats(repeats)
        detailed = int(backend._PROFILE_SINK.get() is not None)
        started = perf_counter()
        _check(self._state.library.gi_resident_full_redraw(self._state.handle, repeats, detailed))
        elapsed = perf_counter()-started
        profile, _ = self._state.profile()
        if detailed:
            self._state.record("resident_full_batch", started, profile)
        gpu = profile.summary.gpu_seconds/repeats
        return dict(full_gpu_seconds=gpu, full_gpu_fps=1/gpu,
                    full_batch_seconds_per_frame=elapsed/repeats,
                    submit_notification_seconds_per_frame=(profile.commit_to_gpu_seconds+profile.gpu_to_return_seconds)/repeats,
                    frames=repeats, dispatches=profile.dispatches,
                    submissions=profile.submissions, synchronizations=profile.synchronizations,
                    dense_sort_replay=self._dense_sort_replay)

    def close(self):
        if not self._closed:
            self._state.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()

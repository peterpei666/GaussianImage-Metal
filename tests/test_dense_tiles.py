"""Dense ordering, training continuation and frozen GPU batch contracts."""
import ctypes as c
import os
import unittest
from unittest.mock import patch

import torch

from gaussianimage import _model
from gsplat import backend, resident
from gsplat.rendering import MetalRenderer
from gsplat.training import MetalTrainer
from optimizer import Adan


def dense_model(kind, size, count, *, layout="channel", strided=False):
    model = _model(dict(model=kind, points=count, quantized=False), size)
    dimensions = 3 if kind == "cholesky" else 2
    key = "cholesky_bound" if kind == "cholesky" else "bound"
    shape = {"scalar": (), "channel": (1, dimensions), "row": (count, 1), "full": (count, dimensions)}[layout]
    setattr(model, key, torch.full(shape, .31))
    with torch.no_grad():
        model._xyz.zero_()
        raw = model._cholesky if kind == "cholesky" else model._scaling
        raw.copy_(-getattr(model, key).expand_as(raw))
        active = min(count, 513)
        if active:
            raw[-active:] += torch.tensor([.75, 0., .75] if kind == "cholesky" else [.75, .75])
        model._features_dc.mul_(.002)
        model._opacity.fill_(.55)
        model.background.copy_(torch.tensor([.2, .3, .4]))
        if strided:
            for parameter in model.parameters():
                storage = torch.empty((*parameter.shape[:-1], parameter.shape[-1]*2))[..., ::2]
                storage.copy_(parameter)
                parameter.data = storage
    return model


@unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
class DenseTiles(unittest.TestCase):
    def setUp(self):
        # Pin the original tie/member contract; optimized modes have separate
        # coverage/gradient tests and real-image quality measurements.
        options = backend.use_metal_options(raster_mode="legacy")
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    def test_comparison_sort_matches_torch_at_parallel_boundaries(self):
        library = resident._library()
        generator = torch.Generator().manual_seed(731127)
        for count in (23, 24, 127, 128, 256, 257, 65535, 65536, 65537, 131073, 1000000):
            keys = torch.randint(0, 94000, (count,), generator=generator, dtype=torch.int32)
            for values in (keys, keys % 3, keys.sort().values, keys.sort(descending=True).values):
                expected = values.long().sort().indices
                for workers in (1, 2, 4):
                    actual = torch.empty_like(values)
                    resident._check(library.gi_resident_compat_probe(
                        resident._buffers((values,)), resident._buffers((actual,)), workers))
                    torch.testing.assert_close(actual.long(), expected, rtol=0, atol=0)

    def test_runtime_probe_preserves_training_rng_and_has_safe_fallback(self):
        resident._library.cache_clear()
        with patch.object(backend, "_library", return_value=object()):
            with self.assertRaisesRegex(RuntimeError, "protocol mismatch"):
                resident._library()
        rng = torch.get_rng_state().clone()
        resident._compat_sort_supported.cache_clear()
        resident._compat_sort_supported()
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        with backend.use_backend("metal"), torch.no_grad():
            model = dense_model("rs", (39, 41), 257)
            with patch.object(resident, "_compat_sort_supported", return_value=False), patch.object(torch, "sort", wraps=torch.sort) as sort:
                actual = model()["render"]
                self.assertEqual(sort.call_count, 1)
                with MetalRenderer(model) as renderer:
                    reference = renderer.readback()
                    with patch.object(torch, "sort", side_effect=AssertionError("CPU sort inside fallback GPU batch")):
                        self.assertTrue(renderer.benchmark_full(2)["dense_sort_replay"])
                    torch.testing.assert_close(renderer.readback(), reference, atol=0, rtol=0)
            with torch.enable_grad():
                expected = model()["render"]
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_dense_training_matches_original_torch_sort_and_optimizer_state(self):
        cases = [((1, 1), 257, "scalar", False), ((37, 35), 513, "row", True),
                 ((33, 31), 65537, "full", False), ((2049, 1025), 257, "channel", False)]
        options = [("precise", "stable", "fp32"), ("precise", "unordered", "fp32"),
                   ("raster-fast", "stable", "fp32"), ("fast", "unordered", "fp32"),
                   ("precise", "stable", "bf16")]
        with backend.use_backend("metal"):
            for kind in ("cholesky", "rs"):
                for size, count, layout, strided in cases:
                    torch.manual_seed(2711)
                    initial = dense_model(kind, size, count, layout=layout, strided=strided)
                    weights = {k: v.clone() for k, v in initial.state_dict().items()}
                    del initial
                    target = torch.rand(1, 3, size[1], size[0])
                    for math, sorting, precision in options:
                        with self.subTest(kind=kind, size=size, count=count, math=math, sort=sorting, precision=precision), backend.use_metal_options(math, sorting):
                            results = []
                            for implementation in ("torch", "auto"):
                                model = dense_model(kind, size, count, layout=layout, strided=strided)
                                model.load_state_dict(weights)
                                model.optimizer = Adan(model.parameters(), lr=.002, betas=(.8, .7, .9), eps=1e-6,
                                                       weight_decay=.03, no_prox=kind == "rs")
                                model.scheduler = torch.optim.lr_scheduler.StepLR(model.optimizer, step_size=2, gamma=.6)
                                with patch.dict(os.environ, GSPLAT_METAL_COMPAT_SORT=implementation), MetalTrainer(model, target, precision) as trainer:
                                    losses = trainer.step_many(3)
                                    results.append((torch.stack([x[0] for x in losses]), trainer.snapshot(gradients=True),
                                                    model.scheduler.get_last_lr()))
                            if precision == "fp32":
                                torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
                            else:
                                # BF16's existing linked partial reduction has
                                # nondeterministic atomic insertion order.
                                torch.testing.assert_close(results[0][0], results[1][0], atol=2e-7, rtol=2e-6)
                                for name in results[0][1]:
                                    torch.testing.assert_close(results[0][1][name], results[1][1][name],
                                                               atol=2e-7 if name == "parameters" else 1e-10, rtol=1e-4)
                                self.assertEqual(results[0][2], results[1][2])

    def test_full_gpu_batches_rebuild_dense_ids_across_limits_and_options(self):
        cases = [((1, 1), 0), ((1, 1), 1), ((257, 1), 256), ((1, 263), 257),
                 ((37, 35), 513), ((33, 31), 65535), ((33, 31), 65536),
                 ((33, 31), 65537), ((2049, 1025), 257)]
        with backend.use_backend("metal"), torch.no_grad():
            for kind in ("cholesky", "rs"):
                for size, count in cases:
                    model = dense_model(kind, size, count, layout="scalar", strided=True)
                    options = (("precise", "stable", "precise", "stable"), ("precise", "stable", "fast", "stable"),
                               ("precise", "unordered", "fast", "unordered"), ("raster-fast", "unordered", "precise", "stable"),
                               ("fast", "stable", "fast", "unordered"), ("fast", "unordered", "precise", "unordered"))
                    for math, sorting, exponential, inference_sort in options:
                        with self.subTest(kind=kind, size=size, count=count, math=math, sorting=sorting, exp=exponential, inference_sort=inference_sort), backend.use_metal_options(
                                math, sorting, inference_exp=exponential, inference_sort=inference_sort):
                            with MetalRenderer(model) as renderer:
                                expected = renderer.readback()
                                for _ in range(2):
                                    with patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE="production"), patch.object(torch, "sort", side_effect=AssertionError("CPU sort inside GPU batch")):
                                        events = []
                                        with backend.profile_kernels(events.append):
                                            metrics = renderer.benchmark_full(3)
                                    self.assertEqual(metrics["synchronizations"], 1)
                                    self.assertEqual(metrics["submissions"], 1)
                                    self.assertEqual(events[0]["copy_in_bytes"], 0)
                                    self.assertEqual(metrics["dense_sort_replay"], count > 256)
                                    # Ordinary tiles retain their optional
                                    # unordered accumulation. Dense replay is exact.
                                    tolerance = dict(atol=0, rtol=0) if metrics["dense_sort_replay"] else dict(atol=2e-6, rtol=2e-5)
                                    torch.testing.assert_close(renderer.readback(), expected, **tolerance)
                                    torch.testing.assert_close(renderer.render(), expected, **tolerance)
                                if count == 257 and math == "precise":
                                    resident._check(renderer._state.library.gi_resident_prepare_raster(renderer._state.handle))
                                    self.assertTrue(renderer.benchmark_full(2)["dense_sort_replay"])
                                    torch.testing.assert_close(renderer.readback(), expected, atol=0, rtol=0)

    def test_dense_batch_rejects_mutated_private_geometry(self):
        with backend.use_backend("metal"), torch.no_grad():
            with MetalRenderer(dense_model("rs", (47, 43), 257)) as renderer:
                state = renderer._state
                pointer = c.c_void_p()
                resident._check(state.library.gi_resident_input(state.handle, 0, 257*8, c.byref(pointer)))
                means = (c.c_float*(257*2)).from_address(pointer.value)
                means[0] = .99
                with self.assertRaisesRegex(RuntimeError, "validated"):
                    renderer.benchmark_full(2)
                with self.assertRaises(RuntimeError):
                    renderer.readback()


if __name__ == "__main__":
    unittest.main()

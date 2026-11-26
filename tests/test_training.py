import os
import unittest
from unittest.mock import patch

import torch

from gaussianimage import _model
from gsplat.backend import profile_kernels, use_backend, use_metal_options
from gsplat.training import MetalTrainer


@unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
class MetalTraining(unittest.TestCase):
    def setUp(self):
        # Pin the original tie/member contract; optimized modes have separate
        # coverage/gradient tests and real-image quality measurements.
        options = use_metal_options(raster_mode="legacy")
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    def test_wide_prefix_handles_sparse_capacity_and_int32_overflow(self):
        from gsplat import backend
        from gsplat.resident import _buffers, _check
        with use_backend('metal'):
            for values,capacity,status in (([0,1,255,256,2],1024,0),
                                            ([0,257,2],1024,4),
                                            ([0,1,255,256,2],16,2),
                                            ([1 << 30]*2,0x7fffffff,3),
                                            ([1 << 30]*1024,0x7fffffff,3)):
                counts=torch.tensor(values,dtype=torch.int32)
                bins=torch.full((len(values),2),-1,dtype=torch.int32)
                cursors=torch.full_like(counts,-1)
                overflow=torch.zeros(1,dtype=torch.int32)
                metadata=torch.zeros(11,dtype=torch.int32)
                scalar=lambda value: torch.tensor([value],dtype=torch.int32)
                inputs=(scalar(len(values)),counts,bins,cursors,scalar(256),
                        overflow,scalar(capacity),metadata,scalar(300))
                buffers=_buffers(inputs)
                _check(backend._library('metal').gi_run(backend._metal_source(),
                    b'bin2d_prefix_parallel_wide',128,buffers,9))
                self.assertEqual(metadata[1].item(),status)
                if status:
                    self.assertEqual(metadata[2].item(),0)
                    self.assertEqual(metadata[8].item(),0)
                    self.assertEqual(overflow.item(),1)
                else:
                    prefix=counts.cumsum(0)-counts
                    torch.testing.assert_close(cursors,prefix.to(torch.int32))
                    expected=torch.stack((prefix,prefix+counts),dim=1).to(torch.int32)
                    expected[counts==0]=0
                    torch.testing.assert_close(bins,expected)
                    self.assertEqual(metadata[0].item(),sum(values))

    def test_dense_inference_modes_preserve_first_256_members(self):
        model = _model({"model": "cholesky", "points": 257, "quantized": False}, (19, 17))
        with use_backend("metal"), torch.no_grad():
            model._xyz.zero_()
            model._cholesky.copy_(-model.cholesky_bound.expand_as(model._cholesky))
            model._cholesky.add_(torch.tensor([0.75, 0.0, 0.75]))
            model._features_dc.zero_()
            model._features_dc[-1].fill_(1)
            for mode in ("precise", "raster-fast", "fast"):
                for order in ("stable", "unordered"):
                    with self.subTest(mode=mode, order=order), use_metal_options(math_mode=mode, sorting=order):
                        actual = model()["render"]
                        self.assertEqual(torch.count_nonzero(actual).item(), 0)

    def test_generic_inference_above_16_bit_id_limit(self):
        model = _model({"model": "cholesky", "points": 65536, "quantized": False}, (19, 17))
        with use_backend("metal"), torch.no_grad():
            model._xyz.zero_()
            model._cholesky.copy_(-model.cholesky_bound.expand_as(model._cholesky))
            model._cholesky[-64:].add_(torch.tensor([0.75, 0.0, 0.75]))
            model._features_dc.fill_(0.003)
            with torch.enable_grad():
                expected = model()["render"].detach()
            with patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE="counters"):
                events = []
                with profile_kernels(events.append):
                    actual = model()["render"]
            event = next(e for e in events if e["name"] == "resident_forward")
            self.assertEqual(event["fixed_tile_id_bytes"], 0)
            self.assertEqual(event["capacity_retries"], 0)
            self.assertGreater(torch.count_nonzero(actual).item(), 0)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_profiling_keeps_fixed_tile_algorithm(self):
        model = _model({"model": "rs", "points": 64, "quantized": False}, (35, 37))
        with use_backend("metal"), torch.no_grad():
            expected = model()["render"].clone()
            for mode in (None, "split", "production", "passes", "counters"):
                with self.subTest(mode=mode), patch.dict(os.environ):
                    os.environ.pop("GSPLAT_METAL_PROFILE_MODE", None)
                    if mode is not None:
                        os.environ["GSPLAT_METAL_PROFILE_MODE"] = mode
                    events = []
                    with profile_kernels(events.append):
                        actual = model()["render"]
                    event = next(e for e in events if e["name"] == "resident_forward")
                    self.assertEqual(event["fixed_tile_id_bytes"], 2)
                    self.assertEqual(event["dispatches"], 4)
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_math_and_sort_options_keep_fixed_tile_paths(self):
        from gsplat.rendering import MetalRenderer

        torch.manual_seed(2611)
        for kind in ("cholesky", "rs"):
            model = _model({"model": kind, "points": 64, "quantized": False}, (35, 37))
            initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
            with use_backend("metal"), torch.no_grad():
                with use_metal_options(inference_exp="precise"):
                    expected = model()["render"].clone()
                for math_mode in ("precise", "raster-fast", "fast"):
                    for sorting in ("stable", "unordered"):
                        with (
                            self.subTest(kind=kind, math=math_mode, sorting=sorting),
                            use_metal_options(math_mode=math_mode, sorting=sorting),
                            patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE="production"),
                        ):
                            model.load_state_dict(initial)
                            events = []
                            with profile_kernels(events.append):
                                actual = model()["render"]
                            forward = next(e for e in events if e["name"] == "resident_forward")
                            self.assertEqual(forward["fixed_tile_id_bytes"], 2)
                            self.assertEqual(forward["dispatches"], 4)
                            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
                            with MetalRenderer(model) as renderer:
                                result = renderer.benchmark_full(2)
                                self.assertEqual(result["dispatches"], 8)
                            events = []
                            with MetalTrainer(model, torch.zeros_like(actual)) as trainer:
                                with profile_kernels(events.append):
                                    losses = trainer.step_many(2, profile_batches=True)
                            event = next(e for e in events if e["name"] == "training_batch")
                            self.assertEqual(event["fixed_tile_id_bytes"], 2)
                            self.assertTrue(all(torch.isfinite(loss) for loss, _ in losses))

    def test_training_batch_matches_step_at_scheduler_and_retry_boundaries(self):
        torch.manual_seed(123)
        for dense in (False, True):
            with self.subTest(dense=dense), use_backend("metal"):
                width, height = (96, 96) if dense else (35, 37)
                count = 257 if dense else 64
                config = {"model": "cholesky", "points": count, "quantized": False}
                target = torch.rand(1, 3, height, width)
                reference, batched = [_model(config, (width, height)) for _ in range(2)]
                if dense:
                    with torch.no_grad():
                        reference._xyz.zero_()
                        reference._cholesky.copy_(torch.tensor([99.5, 0., 99.5]).repeat(count, 1))
                        reference._features_dc.mul_(0.001)
                batched.load_state_dict(reference.state_dict())
                reference.scheduler.step_size = batched.scheduler.step_size = 5
                with MetalTrainer(reference, target) as a, MetalTrainer(batched, target) as b:
                    expected = [a.step() for _ in range(8)]
                    self.assertEqual(expected, b.step_many(8))
                    self.assertEqual(a.steps, b.steps)
                    self.assertEqual(reference.scheduler.get_last_lr(), batched.scheduler.get_last_lr())
                    actual = b.snapshot(gradients=True)
                    for name, value in a.snapshot(gradients=True).items():
                        torch.testing.assert_close(value, actual[name], atol=0, rtol=0)
                    actual_geometry = b.geometry()
                    for name, value in a.geometry().items():
                        if value is not None:
                            torch.testing.assert_close(value, actual_geometry[name], atol=0, rtol=0)

    def test_batch_stops_updating_after_nonfinite_loss(self):
        torch.manual_seed(130)
        config = {"model": "rs", "points": 64, "quantized": False}
        target = torch.full((1, 3, 23, 19), float("nan"))
        a, b = [_model(config, (19, 23)) for _ in range(2)]
        b.load_state_dict(a.state_dict())
        with use_backend("metal"), MetalTrainer(a, target) as reference, MetalTrainer(b, target) as batched:
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                reference.step()
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                batched.step_many(8)
            self.assertEqual(reference.steps, 1)
            self.assertEqual(batched.steps, 1)
            actual = batched.snapshot(gradients=True)
            for name, value in reference.snapshot(gradients=True).items():
                torch.testing.assert_close(value, actual[name], atol=0, rtol=0, equal_nan=True)

    def test_fixed_tile_forward_preserves_dense_fallback(self):
        torch.manual_seed(137)
        config = {"model": "cholesky", "points": 257, "quantized": False}
        model = _model(config, (33, 35)).eval()
        with use_backend("metal"), torch.no_grad():
            # Raw count exceeds 256 even when candidates are filtered.
            model._xyz.zero_()
            model._cholesky.copy_(torch.tensor([12., 0., 12.]).repeat(257, 1))
            model._features_dc.mul_(0.002)
            actual = model()["render"]
            with torch.enable_grad():
                expected = model()["render"].detach()
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_profile_ordered_batch_keeps_a_single_submission(self):
        torch.manual_seed(149)
        config = {"model": "cholesky", "points": 64, "quantized": False}
        target = torch.rand(1, 3, 35, 37)
        with use_backend("metal"), MetalTrainer(_model(config, (37, 35)), target) as trainer:
            trainer.step()
            events = []
            with patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE="counters"), profile_kernels(events.append):
                trainer.step_many(8, profile_batches=True)
        primary = next(e for e in events if e["name"] == "training_batch")
        self.assertEqual(primary["steps_completed"], 8)
        self.assertEqual(primary["submissions"], 1)
        self.assertEqual(primary["dispatches"], 8 * 10)
        self.assertEqual(primary["fixed_tile_id_bytes"], 2)
        self.assertEqual(primary["backward_work_order_bytes"], 64*4)
        self.assertTrue(any(e["name"] == "resident_stage.training_batch_record" for e in events))

    def test_profiling_modes_preserve_updates_and_submission_counts(self):
        torch.manual_seed(109)
        target = torch.rand((1, 3, 35, 35))
        original = _model({"model": "cholesky", "points": 64, "quantized": False}, (35, 35))
        reference = None
        for mode in ("production", "passes", "counters", "split"):
            with self.subTest(mode=mode), use_backend("metal"), patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE=mode):
                model = _model({"model": "cholesky", "points": 64, "quantized": False}, (35, 35))
                model.load_state_dict(original.state_dict())
                trainer = MetalTrainer(model, target)
                try:
                    trainer.step()  # Allocate and warm all production resources.
                    events = []
                    with profile_kernels(events.append):
                        trainer.step()
                    event = next(e for e in events if e["name"] == "training_step")
                    self.assertEqual(event["submissions"], 11 if mode == "split" else 1)
                    self.assertEqual(event["synchronizations"], 1)
                    self.assertEqual(event["allocated_buffers"], 0)
                    self.assertEqual(event["copy_in_bytes"], 0)
                    self.assertEqual(event["copy_out_bytes"], 52)
                    self.assertEqual(event["dispatches"], 11)
                    if mode == "counters":
                        self.assertGreater(event["counter_seconds"], 0)
                        self.assertLess(event["counter_union_seconds"], event["gpu_seconds"]*1.2+5e-6)
                        self.assertEqual(len([e for e in events if e.get("stage_only") and not e.get("aggregate")]), 11)
                    actual = trainer.snapshot(gradients=True)
                    if reference is None: reference = actual
                    else:
                        for name in actual:
                            torch.testing.assert_close(actual[name], reference[name], atol=2e-6, rtol=2e-4)
                finally:
                    trainer.close(sync=False)

    def test_math_sort_session_capture_and_dense_selection(self):
        torch.manual_seed(91)
        target = torch.rand((1, 3, 19, 19))
        for math_mode in ("precise", "raster-fast", "fast"):
            for sorting in ("stable", "unordered"):
                with self.subTest(math=math_mode, sort=sorting), use_backend("metal"):
                    model = _model({"model": "cholesky", "points": 257, "quantized": False}, (19, 19))
                    with torch.no_grad():
                        model._xyz.zero_()
                        model._cholesky.zero_()
                        model._features_dc.mul_(0.01)
                    with use_metal_options(math_mode, sorting):
                        trainer = MetalTrainer(model, target)
                    # Options belong to the created session, even after context exit.
                    with trainer:
                        loss, _ = trainer.step()
                        geometry = trainer.geometry()
                        self.assertTrue(torch.isfinite(loss))
                        selected = torch.sort(torch.zeros(257, dtype=torch.int64)).indices[:256].int()
                        for start, end in geometry["bins"].tolist():
                            if end > start:
                                torch.testing.assert_close(geometry["ids"][start:start+256], selected, atol=0, rtol=0)

    def test_metal_ssim_loss_and_image_gradient(self):
        from utils import loss_fn

        torch.manual_seed(72)
        target = torch.rand(1, 3, 65, 69)
        for pixels in (torch.rand_like(target), (target+0.002).clamp(0, 1)):
            results = []
            for mode in ("cpu", "metal"):
                with use_backend(mode):
                    pred = pixels.detach().requires_grad_()
                    loss = loss_fn(pred, target, "Fusion2")
                    gradient, = torch.autograd.grad(loss, pred)
                    self.assertEqual(loss.device, pred.device)
                    results.append((loss, gradient))
            torch.testing.assert_close(results[1][0], results[0][0], atol=4e-7, rtol=1e-5)
            torch.testing.assert_close(results[1][1], results[0][1], atol=2e-8, rtol=1e-3)

    def test_prepared_renderer_snapshot_and_gpu_only_draw(self):
        from gsplat.rendering import MetalRenderer

        torch.manual_seed(82)
        for case in ("ordinary", "dense", "empty", "rs"):
            with self.subTest(case=case), use_backend("metal"):
                model = _model({"model": "rs" if case == "rs" else "cholesky", "points": 257, "quantized": False}, (35, 19))
                with torch.no_grad():
                    model._features_dc.mul_(0.01)
                    if case == "dense":
                        model._xyz.zero_()
                    if case == "empty":
                        model._cholesky.copy_(-model.cholesky_bound.expand_as(model._cholesky))
                    with torch.enable_grad():
                        expected = model()["render"].detach()
                    torch.testing.assert_close(model()["render"], expected, atol=2e-6, rtol=2e-5)
                with MetalRenderer(model) as renderer:
                    with torch.no_grad():
                        model._features_dc.zero_()
                    torch.testing.assert_close(renderer.render(), expected, atol=2e-6, rtol=2e-5)
                    events = []
                    with profile_kernels(events.append):
                        self.assertIsNone(renderer.render(readback=False))
                    event = next(e for e in events if e["name"] == "resident_render")
                    self.assertEqual(event["copy_in_bytes"], 0)
                    self.assertEqual(event["copy_out_bytes"], 0)
                    self.assertEqual(event["synchronizations"], 1)
                    torch.testing.assert_close(renderer.readback(), expected, atol=2e-6, rtol=2e-5)
                    self.assertGreater(renderer.benchmark(4)["prepared_gpu_fps"], 0)
                    with patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE="production"):
                        events = []
                        with profile_kernels(events.append):
                            metrics = renderer.benchmark_full(4)
                    self.assertEqual(metrics["dispatches"], 20 if case == "dense" else 16)
                    self.assertEqual(metrics["dense_sort_replay"], case == "dense")
                    self.assertEqual(metrics["submissions"], 1)
                    self.assertEqual(metrics["synchronizations"], 1)
                    self.assertGreater(metrics["full_gpu_seconds"], 0)
                    self.assertEqual(events[0]["clear_bytes"], 0)
                    torch.testing.assert_close(renderer.readback(), expected, atol=2e-6, rtol=2e-5)
                    torch.testing.assert_close(renderer.render(), expected, atol=2e-6, rtol=2e-5)

    def test_shared_inference_image_survives_session_and_tensor_views(self):
        import gc

        torch.manual_seed(93)
        retained = []
        with use_backend("metal"), torch.no_grad():
            for kind in ("cholesky", "rs"):
                model = _model({"model": kind, "points": 64, "quantized": False}, (35, 19))
                for _ in range(4):
                    model._features_dc.mul_(0.7)
                    model._xyz.add_(0.1)
                    if kind == "rs":
                        model._scaling.add_(0.05)
                        model._rotation.add_(0.1)
                    else:
                        model._cholesky.add_(0.03)
                    with torch.enable_grad():
                        expected = model()["render"].detach().clone()
                    image = model()["render"]
                    retained.append((image[:, :, ::2, ::2], expected[:, :, ::2, ::2]))
                    del image
                del model
            gc.collect()
            for image, expected in retained:
                torch.testing.assert_close(image, expected, atol=2e-6, rtol=2e-5)
            retained[0][0].zero_()
            for image, expected in retained[1:]:
                torch.testing.assert_close(image, expected, atol=2e-6, rtol=2e-5)

    def test_inference_opacity_specialization_tracks_shared_input_mutations(self):
        torch.manual_seed(223)
        with use_backend("metal"), torch.no_grad():
            for kind in ("cholesky", "rs"):
                model = _model({"model": kind, "points": 65, "quantized": False}, (35, 19))
                model._features_dc.fill_(0.25)
                opacity = model._opacity.detach().numpy()
                opaque = model()["render"]
                self.assertGreater(torch.count_nonzero(opaque).item(), 0)
                opacity.fill(0)
                clear = model()["render"]
                self.assertEqual(torch.count_nonzero(clear).item(), 0)
                opacity[::2] = 1
                mixed = model()["render"]
                with torch.enable_grad():
                    expected = model()["render"].detach()
                torch.testing.assert_close(mixed, expected, atol=2e-6, rtol=2e-5)
                opacity.fill(1)
                torch.testing.assert_close(model()["render"], opaque, atol=2e-6, rtol=2e-5)

    def test_activation_cache_detects_mutations_and_fallback_writes(self):
        from gsplat import resident

        torch.manual_seed(194)
        for kind in ("cholesky", "rs"):
            for wait, cache in (("blocking", True), ("spin", True), ("spin", False)):
                with self.subTest(kind=kind, wait=wait, cache=cache), use_backend("metal"), \
                        use_metal_options(wait_mode=wait, parameter_cache=cache), torch.no_grad():
                    model = _model({"model": kind, "points": 65, "quantized": False}, (35, 19))
                    shape = model._scaling if kind == "rs" else model._cholesky
                    bound = model.bound if kind == "rs" else model.cholesky_bound

                    def check():
                        # Render before the reference can overwrite the cached session.
                        actual = model()["render"]
                        xy, radii = model.xys.clone(), model.radii.clone()
                        with torch.enable_grad():
                            expected = model()["render"].detach()
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                        torch.testing.assert_close(xy, model.xys, atol=0, rtol=0)
                        torch.testing.assert_close(radii, model.radii, atol=0, rtol=0)
                        # Refill and hit the CPU cache without a generic forward.
                        first = model()["render"]
                        torch.testing.assert_close(model()["render"], first, atol=2e-6, rtol=2e-5)

                    check()
                    model._xyz.data.add_(0.13)
                    check()
                    # NumPy writes bypass PyTorch's tensor version counter.
                    model._xyz.detach().numpy()[::2, 0] -= 0.22
                    check()
                    shape.detach().numpy()[::2] += 0.07
                    check()
                    bound.add_(0.03)
                    check()
                    if kind == "rs":
                        model._rotation.detach().numpy()[::2] += 0.41
                        check()
                    with patch.object(resident, "_cpu_tanh_function", return_value=None):
                        model._xyz.add_(0.09)
                        model()["render"]
                    check()

    def test_inference_preserves_broadcast_bound_math(self):
        for kind, dimensions in (("cholesky", 3), ("rs", 2)):
            with self.subTest(kind=kind), use_backend("metal"), torch.no_grad():
                model = _model({"model": kind, "points": dimensions, "quantized": False}, (35, 19))
                # A valid per-row broadcast must retain the ordinary PyTorch path.
                bound = torch.linspace(0.2, 0.9, dimensions).view(dimensions, 1)
                if kind == "rs":
                    model.bound = bound
                else:
                    model.cholesky_bound = bound
                actual = model()["render"]
                with torch.enable_grad():
                    expected = model()["render"].detach()
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)

    def test_projection_clears_more_tiles_than_gaussians(self):
        from gsplat.rendering import MetalRenderer

        for kind in ("cholesky", "rs"):
            with self.subTest(kind=kind), use_backend("metal"), torch.no_grad():
                model = _model({"model": kind, "points": 2, "quantized": False}, (65, 49))
                model._xyz.zero_()
                with torch.enable_grad():
                    expected = model()["render"].detach()
                self.assertGreater(torch.count_nonzero(expected), 0)
                with MetalRenderer(model) as renderer:
                    for repeats in (1, 3, 8):
                        metrics = renderer.benchmark_full(repeats)
                        self.assertEqual(metrics["dispatches"], repeats*4)
                        torch.testing.assert_close(renderer.readback(), expected, atol=2e-6, rtol=2e-5)

    def test_fixed_lists_preserve_ids_above_signed_16_bit_range(self):
        count = 65535
        config = {"model": "cholesky", "points": count, "quantized": False}
        with use_backend("metal"), torch.no_grad():
            model = _model(config, (19, 17))
            model._xyz.zero_()
            model._cholesky.copy_(-model.cholesky_bound.expand_as(model._cholesky))
            model._cholesky[-1].add_(torch.tensor([0.75, 0.0, 0.75]))
            model._features_dc.zero_()
            model._features_dc[-1].fill_(0.25)
            with torch.enable_grad():
                expected = model()["render"].detach()
            self.assertGreater(torch.count_nonzero(expected).item(), 0)
            torch.testing.assert_close(model()["render"], expected, atol=2e-6, rtol=2e-5)
            with MetalTrainer(model, torch.zeros_like(expected)) as trainer:
                trainer.step_many(2)
                ids = trainer.geometry()["ids"]
                self.assertGreater(ids.numel(), 0)
                self.assertTrue(torch.all(ids == count-1).item())

    def test_paired_planar_output_on_partial_tiles(self):
        config = {"model": "cholesky", "points": 65, "quantized": False}
        with use_backend("metal"), torch.no_grad():
            model = _model(config, (20, 17))
            model._features_dc.fill_(0.15)
            model.background.fill_(0.2)
            for empty in (False, True):
                if empty:
                    model._cholesky.copy_(-model.cholesky_bound.expand_as(model._cholesky))
                with torch.enable_grad():
                    expected = model()["render"].detach()
                torch.testing.assert_close(model()["render"], expected, atol=2e-6, rtol=2e-5)
                with use_metal_options(inference_exp="precise"):
                    torch.testing.assert_close(model()["render"], expected, atol=0, rtol=0)

    def test_simd_tile_sort_sizes(self):
        target = torch.rand((1, 3, 19, 19))
        for n in (1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257):
            with self.subTest(count=n), use_backend("metal"):
                model = _model({"model": "cholesky", "points": n, "quantized": False}, (19, 19))
                with torch.no_grad():
                    model._xyz.zero_()
                    model._cholesky.zero_()
                with MetalTrainer(model, target) as trainer:
                    trainer.step()
                    geometry = trainer.geometry()
                expected = torch.arange(n, dtype=torch.int32) if n <= 256 else torch.sort(
                    torch.zeros(n, dtype=torch.int64),
                ).indices.to(torch.int32)
                for start, end in geometry["bins"].tolist():
                    if end > start:
                        torch.testing.assert_close(geometry["ids"][start:end], expected, atol=0, rtol=0)

    def test_fp32_updates_states_scheduler_and_resume(self):
        torch.manual_seed(37)
        target = torch.rand((1, 3, 19, 35))
        for kind in ("cholesky", "rs"):
            for no_prox in (False, True):
                with self.subTest(model=kind, no_prox=no_prox), use_backend("metal"):
                    reference = _model({"model": kind, "points": 96, "quantized": False}, (35, 19))
                    with torch.no_grad():
                        reference._features_dc.mul_(0.2).sub_(0.03)
                        if kind == "rs":
                            reference._scaling[::2] -= 2
                    model = _model({"model": kind, "points": 96, "quantized": False}, (35, 19))
                    model.load_state_dict(reference.state_dict())
                    for item in (reference, model):
                        item.optimizer.param_groups[0].update(weight_decay=0.03, no_prox=no_prox)
                        item.scheduler.step_size = 3
                    with MetalTrainer(model, target) as trainer:
                        for step in range(6):
                            image = reference()["render"]
                            loss = (image-target).square().mean()
                            loss.backward()
                            gradients = trainer._flatten([p.grad for p in reference.parameters()])
                            reference.optimizer.step()
                            reference.optimizer.zero_grad(set_to_none=True)
                            reference.scheduler.step()
                            actual, _ = trainer.step()
                            snapshot = trainer.snapshot(gradients=True)
                            torch.testing.assert_close(actual, loss, atol=2e-7, rtol=2e-5)
                            torch.testing.assert_close(snapshot["gradients"], gradients, atol=2e-7, rtol=3e-3)
                            torch.testing.assert_close(snapshot["parameters"], trainer._flatten(reference.parameters()),
                                                       atol=2e-5, rtol=2e-4)
                            for name in trainer.state_names:
                                expected = trainer._flatten([reference.optimizer.state[p][name] for p in reference.parameters()])
                                torch.testing.assert_close(snapshot[name], expected, atol=2e-7, rtol=3e-3)
                            self.assertEqual(model.optimizer.param_groups[0]["lr"], reference.optimizer.param_groups[0]["lr"])
                    # Synchronization exports usable optimizer history for CPU/autograd continuation.
                    model.train_iter(target)
                    reference.train_iter(target)
                    torch.testing.assert_close(tuple(model.parameters()), tuple(reference.parameters()), atol=2e-5, rtol=2e-4)
                    with MetalTrainer(model, target) as resumed:
                        resumed.step()
                    reference.train_iter(target)
                    torch.testing.assert_close(tuple(model.parameters()), tuple(reference.parameters()), atol=2e-5, rtol=2e-4)

    def test_dense_retry_bf16_and_single_wait(self):
        torch.manual_seed(4)
        target = torch.rand((1, 3, 96, 96))
        original = _model({"model": "cholesky", "points": 257, "quantized": False}, (96, 96))
        with torch.no_grad():
            original._cholesky.copy_(torch.tensor([99.5, 0., 99.5]).repeat(257, 1))
            original._xyz.zero_()
            original._features_dc.mul_(0.001)
        for precision in ("fp32", "bf16"):
            with self.subTest(precision=precision), use_backend("metal"):
                reference = _model({"model": "cholesky", "points": 257, "quantized": False}, (96, 96))
                model = _model({"model": "cholesky", "points": 257, "quantized": False}, (96, 96))
                reference.load_state_dict(original.state_dict())
                model.load_state_dict(original.state_dict())
                expected, _ = reference.train_iter(target)
                with MetalTrainer(model, target, precision) as trainer:
                    events = []
                    with profile_kernels(events.append):
                        actual, _ = trainer.step()
                    primary = next(e for e in events if e["name"] == "training_step")
                    self.assertGreater(primary["capacity_retries"], 0)
                    self.assertEqual(primary["synchronizations"], 3)
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(tuple(model.parameters()), tuple(reference.parameters()),
                                           atol=1e-4 if precision == "bf16" else 2e-5, rtol=2e-4)

        with use_backend("metal"):
            model = _model({"model": "cholesky", "points": 24, "quantized": False}, (96, 96))
            with MetalTrainer(model, target) as trainer:
                events = []
                with profile_kernels(events.append):
                    trainer.step()
                primary = next(e for e in events if e["name"] == "training_step")
                self.assertEqual(primary["synchronizations"], 1)
                self.assertEqual(primary["copy_in_bytes"], 0)
                self.assertEqual(primary["copy_out_bytes"], 52)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                trainer.step()

    def test_empty_and_clamp_gradients(self):
        torch.manual_seed(6)
        target = torch.rand((1, 3, 19, 35))
        for mode in ("empty", "zero", "saturated"):
            with self.subTest(mode=mode), use_backend("metal"):
                reference = _model({"model": "cholesky", "points": 32, "quantized": False}, (35, 19))
                with torch.no_grad():
                    if mode == "empty":
                        reference._cholesky.copy_(-reference.cholesky_bound.expand_as(reference._cholesky))
                    elif mode == "zero":
                        reference._features_dc.zero_()
                    else:
                        reference._features_dc.copy_(torch.tensor([-10., 10., 0.]).expand_as(reference._features_dc))
                model = _model({"model": "cholesky", "points": 32, "quantized": False}, (35, 19))
                model.load_state_dict(reference.state_dict())
                image = reference()["render"]
                loss = (image-target).square().mean()
                loss.backward()
                expected = MetalTrainer._flatten([p.grad for p in reference.parameters()])
                with MetalTrainer(model, target) as trainer:
                    actual, _ = trainer.step()
                    snapshot = trainer.snapshot(gradients=True)
                torch.testing.assert_close(actual, loss, atol=2e-7, rtol=2e-5)
                torch.testing.assert_close(snapshot["gradients"], expected, atol=2e-7, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()

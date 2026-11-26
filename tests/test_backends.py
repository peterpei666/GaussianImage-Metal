import os
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

import torch

from gsplat.backend import (
    compute_cov2d_bounds,
    profile_kernels,
    project_gaussians_2d_forward,
    rasterize_general_backward,
    rasterize_general_forward,
    rasterize_sum_backward,
    rasterize_sum_forward,
    rasterize_video_backward,
    rasterize_video_forward,
    use_backend,
    use_metal_options,
)
from gsplat.utils import bin_and_sort_gaussians


class NativeBackends(unittest.TestCase):
    def setUp(self):
        # Pin the original tie/member contract; optimized modes have separate
        # coverage/gradient tests and real-image quality measurements.
        options = use_metal_options(raster_mode="legacy")
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    backends = ("cpu", "metal") if os.environ.get("GI_TEST_METAL") == "1" else ("cpu",)

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_resident_alpha_cutoff_and_zero_gradient(self):
        from gsplat.resident import render_2d

        torch.manual_seed(29)
        probe = torch.rand((19, 35, 3))-0.5
        probe[:, :9] = 0
        for opacity in (-0.1, 0., 0.7, 1., 1.01, 1000.):
            values = (
                torch.tensor([[0., 0.], [0.1, -0.2]]),
                torch.tensor([[3., 0., 3.], [2., 0.2, 2.]]),
                torch.tensor([[0.02, 0.03, 0.01], [0.01, 0.01, 0.02]]),
                torch.full((2, 1), opacity),
            )
            results = []
            for mode in ("cpu", "metal"):
                parameters = tuple(v.clone().requires_grad_() for v in values)
                with use_backend(mode):
                    image, _, _ = render_2d(*parameters, 19, 35, torch.ones(3))
                gradients = torch.autograd.grad((image*probe).sum(), parameters)
                results.append((image, gradients))
            with self.subTest(opacity=opacity):
                torch.testing.assert_close(*results, atol=2e-5, rtol=2e-4)

    def test_kernel_profiling_preserves_results(self):
        covariance = torch.tensor([[1., 0.25, 2.]])
        for backend in self.backends:
            with self.subTest(backend=backend), use_backend(backend):
                expected = compute_cov2d_bounds(1, covariance)
                events = []
                with profile_kernels(events.append):
                    actual = compute_cov2d_bounds(1, covariance)
                compute_cov2d_bounds(1, covariance)
                self.assertEqual(len(events), 1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertGreater(events[0]["native_seconds"], 0)
                if backend == "metal":
                    event = events[0]
                    self.assertGreater(event["gpu_seconds"], 0)
                    self.assertEqual(event["copy_in_bytes"], event["argument_bytes"])
                    self.assertEqual(event["copy_out_bytes"], event["output_bytes"])
                    self.assertGreaterEqual(event["device_allocated_bytes"], event["buffer_bytes"])

    def test_narrow_gaussian_projection(self):
        # A fused multiply-add moves this center by one float32 unit at 768 px.
        means = torch.tensor([[0.9947848916053772, -0.019556794315576553]])
        elements = torch.tensor([[0.0016488134860992432, 0.6068407893180847, 1.0835151672363281]])
        projected = []
        for backend in self.backends:
            with use_backend(backend):
                projected.append(
                    project_gaussians_2d_forward(1, means, elements, 512, 768, (48, 32, 1), 0.01)
                )
        if len(projected) == 2:
            torch.testing.assert_close(*projected, rtol=0, atol=0)

    def test_sparse_tile_bins(self):
        for backend in self.backends:
            with self.subTest(backend=backend), use_backend(backend):
                results = bin_and_sort_gaussians(
                    1, 1, torch.tensor([[46., 46.]]), torch.zeros(1),
                    torch.ones(1, dtype=torch.int32), torch.ones(1, dtype=torch.int32),
                    (3, 3, 1),
                )
                self.assertEqual(results[-1].tolist(), [[0, 0]] * 8 + [[0, 1]])

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_alpha_sort_only_skips_invisible_depth_ties(self):
        from gsplat.utils import raster_bins

        for coords, needs_sort in (([2., 13.], False), ([5., 5.], True), ([1., 8., 15.], True)):
            n = len(coords)
            centers = torch.tensor([[x, 8.] for x in coords])
            conics = torch.tensor([[4., 0., 4.]]).repeat(n, 1)
            ids = torch.arange(1, n+1, dtype=torch.int32)
            radii = torch.full_like(ids, 2)
            args = n, n, centers, torch.ones(n), radii, ids, (1, 1, 1)
            with self.subTest(coords=coords), use_backend("metal"):
                with patch.object(torch, "sort", wraps=torch.sort) as sort:
                    sorted_ids, bins = raster_bins(*args, alpha_inputs=(conics, torch.ones(n)))
                    self.assertEqual(sort.called, needs_sort)
                self.assertEqual(bins.tolist(), [[0, n]])
                self.assertEqual(sorted(sorted_ids.tolist()), list(range(n)))

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_compact_gradient_stays_inside_projected_tiles(self):
        from gsplat.resident import render_2d

        parameters = tuple(t.requires_grad_() for t in (
            torch.zeros(1, 2), torch.tensor([[80., 0., 80.]]),
            torch.full((1, 3), 0.1), torch.ones(1, 1),
        ))
        with use_backend("metal"):
            image, _, _ = render_2d(*parameters, 512, 1024, torch.ones(3))
            gradients = torch.autograd.grad(image[256, 250].sum(), parameters)
        self.assertEqual(image[256, 250].sum().item(), 0)
        for gradient in gradients:
            self.assertEqual(torch.count_nonzero(gradient).item(), 0)

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_gpu_sort_boundaries_and_dense_fallback(self):
        for n in (1, 31, 32, 33, 256, 257, 1024, 1025):
            for depth_mode in ("distinct", "zero", "positive_ties"):
                with self.subTest(n=n, depth_mode=depth_mode):
                    torch.manual_seed(n)
                    if depth_mode == "zero":
                        depth = torch.zeros(n)
                    elif depth_mode == "positive_ties":
                        depth = (torch.arange(n) % 3).float() + 1
                    else:
                        depth = torch.randperm(n).float() / n + 1
                    args = (
                        n, n, torch.zeros((n, 2)), depth, torch.ones(n, dtype=torch.int32),
                        torch.arange(1, n + 1, dtype=torch.int32), (1, 1, 1),
                    )
                    with use_backend("cpu"):
                        reference = bin_and_sort_gaussians(*args)
                    with use_backend("metal"):
                        actual = bin_and_sort_gaussians(*args)
                    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
                    torch.testing.assert_close(actual[2], reference[2], rtol=0, atol=0)
                    if depth_mode != "zero" or n > 256:
                        torch.testing.assert_close(actual[3], reference[3], rtol=0, atol=0)
                    else:
                        torch.testing.assert_close(actual[3], torch.arange(n, dtype=torch.int32))
                    torch.testing.assert_close(actual[4], reference[4], rtol=0, atol=0)

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_pool_isolated_between_calling_threads(self):
        def project(n):
            covariance = torch.tensor([[1., 0.25, 2.]]).repeat(n, 1)
            with use_backend("cpu"):
                reference = compute_cov2d_bounds(n, covariance)
            with use_backend("metal"):
                for _ in range(3):
                    actual = compute_cov2d_bounds(n, covariance)
                    torch.testing.assert_close(actual, reference)
            return actual

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(project, (1, 3000, 31, 100)))

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_composited_multiple_batches(self):
        from gsplat.backend import rasterize_backward, rasterize_forward

        n = 600
        torch.manual_seed(7)
        args = (
            torch.arange(n, dtype=torch.int32), torch.tensor([[0, n]], dtype=torch.int32),
            torch.zeros((n, 2)), torch.tensor([[1., 0., 1.]]).repeat(n, 1),
            torch.rand((n, 3)), torch.full((n, 1), 0.005), torch.ones(3),
        )
        results = []
        for backend in self.backends:
            with use_backend(backend):
                image, final_t, final_idx = rasterize_forward(
                    (1, 1, 1), (16, 16, 1), (5, 3, 1), *args,
                )
                gradients = rasterize_backward(
                    3, 5, 16, 16, *args, final_t, final_idx,
                    torch.ones_like(image), torch.ones_like(final_t),
                )
                results.append((image, final_t, final_idx, gradients))
        torch.testing.assert_close(*results, atol=2e-5, rtol=2e-4)

    def test_rgb_sum_preserves_upstream_first_batch(self):
        count = 257
        ids = torch.arange(count, dtype=torch.int32)
        bins = torch.tensor([[0, count]], dtype=torch.int32)
        centers = torch.zeros((count, 2))
        conics = torch.tensor([[1., 0., 1.]]).repeat(count, 1)
        colors = torch.full((count, 3), 0.125)
        opacity = torch.ones((count, 1))
        inputs = (ids, bins, centers, conics, colors, opacity, torch.ones(3))
        for backend in self.backends:
            with self.subTest(backend=backend), use_backend(backend):
                image, transmittance, final = rasterize_sum_forward(
                    (1, 1, 1), (16, 16, 1), (1, 1, 1), *inputs
                )
                torch.testing.assert_close(image, torch.full((1, 1, 3), 32.))
                self.assertEqual(final.item(), 255)
                gradients = rasterize_sum_backward(
                    1, 1, 16, 16, *inputs, transmittance, final,
                    torch.ones_like(image), torch.zeros_like(transmittance),
                )
                torch.testing.assert_close(gradients[2][:-1], torch.ones((256, 3)))
                torch.testing.assert_close(gradients[2][-1], torch.zeros(3))

    def test_model_forward_and_backward(self):
        from gaussianimage import _model

        for name in ("cholesky", "rs", "3dgs"):
            outputs = []
            for backend in self.backends:
                with self.subTest(model=name, backend=backend), use_backend(backend):
                    torch.manual_seed(13)
                    model = _model({
                        "model": name, "points": 24, "sh_degree": 4, "quantized": False,
                    }, (35, 31))
                    image = model()["render"]
                image.square().mean().backward()
                with self.subTest(model=name, backend=backend):
                    gradients = [p.grad for p in model.parameters()]
                    self.assertTrue(torch.isfinite(image).all())
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
                    self.assertTrue(any(torch.count_nonzero(g) for g in gradients))
                    outputs.append((image, gradients))
            if len(outputs) == 2:
                with self.subTest(model=name):
                    torch.testing.assert_close(outputs[0], outputs[1], atol=2e-6, rtol=2e-4)

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_resident_graph_lifetime_and_repeated_backward(self):
        from gsplat.resident import render_2d

        torch.manual_seed(42)
        original = (
            torch.rand((270, 2)) * 1.8 - 0.9,
            torch.rand((270, 3)) + torch.tensor([0.5, 0., 0.5]),
            torch.rand((270, 3)) * 0.05, torch.full((270, 1), 0.7),
        )
        results = []
        for backend in self.backends:
            parameters = tuple(value.clone().requires_grad_() for value in original)
            with use_backend(backend):
                image, centers, _ = render_2d(*parameters, 19, 35, torch.ones(3))
                # Keep another differently sized forward live across backward.
                other, _, _ = render_2d(*parameters, 17, 23, torch.ones(3))
            loss = image.square().mean() + centers.square().mean() * 1e-5
            first = torch.autograd.grad(loss, parameters, retain_graph=True)
            second = torch.autograd.grad(loss, parameters, retain_graph=True)
            torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-4)
            center_gradients = torch.autograd.grad(
                centers.square().mean(), parameters, allow_unused=True,
            )
            center_gradients = tuple(
                torch.zeros_like(parameter) if gradient is None else gradient
                for parameter, gradient in zip(parameters, center_gradients)
            )
            other_gradients = torch.autograd.grad(other.square().mean(), parameters)
            results.append((image, first, center_gradients, other_gradients))
        torch.testing.assert_close(*results, atol=2e-6, rtol=2e-4)

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_resident_dense_capacity_retry(self):
        from gsplat.resident import render_2d

        def run():
            torch.manual_seed(9)
            n = 257
            parameters = (
                torch.zeros((n, 2)), torch.tensor([[100., 0., 100.]]).repeat(n, 1),
                torch.rand((n, 3)) * 0.001, torch.ones((n, 1)),
            )
            parameters = tuple(value.requires_grad_() for value in parameters)
            with use_backend("cpu"):
                expected = render_2d(*parameters, 96, 96, torch.ones(3))[0]
            expected_gradients = torch.autograd.grad(expected.square().mean(), parameters)
            events = []
            with use_backend("metal"), profile_kernels(events.append):
                actual = render_2d(*parameters, 96, 96, torch.ones(3))[0]
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            forward = next(event for event in events if event["name"] == "resident_forward")
            self.assertGreaterEqual(forward["capacity_retries"], 1)
            self.assertEqual(forward["synchronizations"], 3)  # retry and dense-order continuation
            actual_gradients = torch.autograd.grad(actual.square().mean(), parameters)
            torch.testing.assert_close(actual_gradients, expected_gradients, rtol=2e-4, atol=2e-6)

        with ThreadPoolExecutor(max_workers=1) as executor:
            executor.submit(copy_context().run, run).result()

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_resident_empty_and_inplace_version_check(self):
        from gsplat.resident import render_2d

        for shape in (torch.zeros((1, 3)), torch.tensor([[1., 0., 1.]])):
            values = (
                torch.tensor([[100., 100.]], requires_grad=True), shape.requires_grad_(),
                torch.ones((1, 3), requires_grad=True), torch.ones((1, 1), requires_grad=True),
            )
            with use_backend("metal"):
                image, _, _ = render_2d(*values, 17, 19, torch.ones(3))
            torch.testing.assert_close(image, torch.ones((17, 19, 3)))
            gradients = torch.autograd.grad(image.sum(), values)
            self.assertTrue(all(torch.count_nonzero(value) == 0 for value in gradients))
        with use_backend("metal"):
            image, _, _ = render_2d(*values, 17, 19, torch.ones(3))
        with torch.no_grad():
            values[0].add_(1)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace"):
            image.sum().backward()

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_resident_quantization_and_device_fallback(self):
        from gaussianimage import _model, _reconstruct
        from gsplat import resident

        torch.manual_seed(5)
        target = torch.rand((1, 3, 19, 35))
        for name in ("cholesky", "rs"):
            with self.subTest(model=name):
                model = _model({"model": name, "points": 32, "quantized": True}, (35, 19))
                model._init_data()
                with use_backend("metal"):
                    for _ in range(2):
                        loss, _ = model.train_iter_quantize(target)
                        self.assertTrue(torch.isfinite(loss))
                    reference, _ = _reconstruct(model, True)
                    with patch.object(resident, "_supported", return_value=False):
                        fallback, _ = _reconstruct(model, True)
                torch.testing.assert_close(reference, fallback, atol=2e-5, rtol=2e-4)

    def test_general_and_video_kernels(self):
        ids = torch.tensor([0], dtype=torch.int32)
        bins = torch.tensor([[0, 1]], dtype=torch.int32)
        inputs = (
            ids, bins, torch.tensor([[0.25, 0.5]]), torch.tensor([[1., 0., 1.]]),
            torch.tensor([[0.2, 0.4, 0.6]]), torch.tensor([[0.7]]), torch.ones(3),
        )
        modes = [
            (rasterize_general_forward, rasterize_general_backward, {"beta": torch.tensor([2.])}),
            (rasterize_video_forward, rasterize_video_backward, {
                "means_t": torch.tensor([0.3]), "decay": torch.tensor([0.5]),
                "time": 0.8, "threshold": 2.,
            }),
        ]
        for forward, backward, extra in modes:
            results = []
            for backend in self.backends:
                with self.subTest(kernel=forward.__name__, backend=backend), use_backend(backend):
                    out, transmittance, index = forward(
                        (1, 1, 1), (16, 16, 1), (2, 2, 1), *inputs, **extra
                    )
                    grads = backward(
                        2, 2, 16, 16, *inputs, transmittance, index, torch.ones_like(out),
                        torch.zeros_like(transmittance), **extra,
                    )
                    self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                    results.append((out, transmittance, index, grads))
            if len(results) == 2:
                torch.testing.assert_close(results[0], results[1], atol=2e-6, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()

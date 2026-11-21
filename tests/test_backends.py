import os
from concurrent.futures import ThreadPoolExecutor
import unittest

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
)
from gsplat.utils import bin_and_sort_gaussians


class NativeBackends(unittest.TestCase):
    backends = ("cpu", "metal") if os.environ.get("GI_TEST_METAL") == "1" else ("cpu",)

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

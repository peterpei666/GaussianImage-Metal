"""Input layout regressions at the Python/native boundary."""

import os
import unittest
from unittest.mock import patch

import torch

from gaussianimage import _model
from gsplat import backend, project_gaussians, project_gaussians_2d, project_gaussians_2d_scale_rot
from gsplat.rasterize import rasterize_gaussians
from gsplat.rasterize_sum import rasterize_gaussians_sum
from gsplat.rendering import MetalRenderer
from gsplat.sh import num_sh_bases, spherical_harmonics
from gsplat.utils import compute_cov2d_bounds, compute_cumulative_intersects


class InputContracts(unittest.TestCase):
    def setUp(self):
        # Pin the original tie/member contract; optimized modes have separate
        # coverage/gradient tests and real-image quality measurements.
        options = backend.use_metal_options(raster_mode="legacy")
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    backends = ("cpu", "metal") if os.environ.get("GI_TEST_METAL") == "1" else ("cpu",)

    def test_sh_batch_layout_and_gradients(self):
        torch.manual_seed(731)
        for device in self.backends:
            for degree in range(5):
                with self.subTest(backend=device, degree=degree), backend.use_backend(device):
                    directions = torch.randn(2, 4, 3).transpose(0, 1)
                    coefficients = torch.randn(2, 4, 25, 3).transpose(0, 1).requires_grad_()
                    actual = spherical_harmonics(degree, directions, coefficients)
                    expected = spherical_harmonics(degree, directions.reshape(-1, 3), coefficients.reshape(-1, 25, 3))
                    torch.testing.assert_close(actual.reshape(-1, 3), expected, rtol=0, atol=0)
                    gradient, = torch.autograd.grad(actual.sum(), coefficients)
                    self.assertEqual(gradient.shape, coefficients.shape)
                    self.assertTrue(torch.isfinite(gradient).all())
                    empty = spherical_harmonics(degree, torch.empty(2, 0, 3), torch.empty(2, 0, 25, 3))
                    self.assertEqual(empty.shape, (2, 0, 3))

    def test_sh_invalid_inputs_stop_before_native(self):
        for degree in (-1, 5):
            with self.assertRaises(ValueError):
                num_sh_bases(degree)
        for directions, coefficients in ((torch.zeros(2, 3), torch.zeros(1, 25, 3)),
                                          (torch.zeros(2, 3), torch.zeros(2, 25, 1)),
                                          (torch.zeros(2, 3), torch.zeros(2, 2, 3))):
            with self.assertRaises(ValueError):
                spherical_harmonics(0, directions, coefficients)

    def test_empty_alpha_matches_empty_tiles(self):
        for device in self.backends:
            for raster in (rasterize_gaussians, rasterize_gaussians_sum):
                for n in (0, 1):
                    with self.subTest(backend=device, raster=raster.__name__, count=n), backend.use_backend(device):
                        xy = torch.zeros(n, 2, requires_grad=True)
                        conics = torch.zeros(n, 3, requires_grad=True)
                        colors = torch.zeros(n, 4, requires_grad=True)
                        opacity = torch.ones(n, 1, requires_grad=True)
                        image, alpha = raster(xy, torch.zeros(n), torch.zeros(n, dtype=torch.int32), conics,
                                              torch.zeros(n, dtype=torch.int32), colors, opacity, 3, 5,
                                              background=torch.tensor([.1, .2, .3, .4]), return_alpha=True)
                        torch.testing.assert_close(alpha, torch.zeros(3, 5))
                        torch.testing.assert_close(image, torch.tensor([.1, .2, .3, .4]).expand(3, 5, 4))
                        for gradient in torch.autograd.grad(image.sum() + alpha.sum(), (xy, conics, colors, opacity)):
                            self.assertEqual(torch.count_nonzero(gradient), 0)

    def test_malformed_raster_tensors_are_rejected(self):
        base = [torch.zeros(2, 2), torch.zeros(2), torch.zeros(2, dtype=torch.int32), torch.zeros(2, 3),
                torch.zeros(2, dtype=torch.int32), torch.ones(2, 3), torch.ones(2, 1)]
        bad = ((1, torch.zeros(1)), (2, torch.zeros(1, dtype=torch.int32)), (3, torch.zeros(2, 2)),
               (4, torch.zeros(1, dtype=torch.int32)), (5, torch.zeros(1, 3)), (6, torch.ones(1)))
        for raster in (rasterize_gaussians, rasterize_gaussians_sum):
            for index, replacement in bad:
                args = list(base)
                args[index] = replacement
                with self.subTest(raster=raster.__name__, index=index), patch.object(backend, "_run") as run:
                    with self.assertRaises(ValueError):
                        raster(*args, 3, 5)
                    run.assert_not_called()
            for size in ((0, 5), (3, -1), (3.5, 5), (65536, 65536)):
                with self.assertRaises(ValueError):
                    raster(*base, *size)
            with self.assertRaises(ValueError):
                raster(*base, 3, 5, background=torch.ones(1, 3))

    def test_bad_projection_layouts_and_tile_counts(self):
        conics, radii = compute_cov2d_bounds(torch.empty(0, 3))
        self.assertEqual(conics.shape, (0, 3))
        self.assertEqual(radii.shape, (0, 1))
        for kind in ("cholesky", "rs", "3dgs"):
            with self.assertRaises(ValueError):
                _model(dict(model=kind, points=4, quantized=False, sh_degree=0), (65536, 65536))
        with self.assertRaises(ValueError):
            _model(dict(model="typo", points=4, quantized=False), (19, 17))
        with self.assertRaises(ValueError):
            project_gaussians(torch.zeros(2, 3), torch.zeros(1, 3), 1, torch.zeros(2, 4),
                              torch.eye(4), torch.eye(4), 1, 1, 0, 0, 3, 5, (1, 1, 1))
        for value in (torch.tensor([-1, 2], dtype=torch.int32), torch.ones(2, 2, dtype=torch.int32),
                      torch.ones(2), torch.tensor([2**62, 2**62, 2**62, 2**62], dtype=torch.int64)):
            with self.assertRaises(ValueError):
                compute_cumulative_intersects(value)
        with self.assertRaises(ValueError):
            project_gaussians_2d(torch.zeros(2, 2), torch.ones(2, 3), 3.5, 5, (1, 1, 1))
        with self.assertRaises(ValueError):
            project_gaussians_2d_scale_rot(torch.zeros(2, 2), torch.ones(2, 2), torch.zeros(2, 1), 3, 5, (2, 1, 1))

    def test_renderer_repeats_do_not_wrap_at_the_native_boundary(self):
        # A bare instance is enough: validation must precede native work.
        renderer = object.__new__(MetalRenderer)
        renderer._closed = False
        for method in (renderer.benchmark, renderer.benchmark_full):
            for value in (0, -1, 1.5, 2**32):
                with self.subTest(method=method.__name__, value=value), self.assertRaises(ValueError):
                    method(value)

    @unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
    def test_dense_sort_cache_tracks_geometry_and_color_aliases(self):
        for kind in ("cholesky", "rs"):
            model = _model(dict(model=kind, points=257, quantized=False), (47, 43))
            with backend.use_backend("metal"), torch.no_grad():
                model._xyz.zero_()
                model._features_dc.fill_(.001)
                if kind == "cholesky":
                    model._cholesky.copy_(torch.tensor([1., 0., 1.]) - model.cholesky_bound)
                else:
                    model._scaling.copy_(1. - model.bound)
                with patch.dict(os.environ, GSPLAT_METAL_COMPAT_SORT="torch"), patch.object(torch, "sort", wraps=torch.sort) as sort:
                    first = model()["render"]
                    second = model()["render"]
                    self.assertEqual(sort.call_count, 1)
                    torch.testing.assert_close(first, second, rtol=0, atol=0)
                    model._features_dc.numpy()[...] *= 2
                    recolored = model()["render"]
                    self.assertEqual(sort.call_count, 1)
                    torch.testing.assert_close(recolored, first * 2, rtol=0, atol=0)
                    model._xyz.numpy()[...] += .2
                    changed = model()["render"]
                    self.assertEqual(sort.call_count, 2)
                    with torch.enable_grad():
                        reference = model()["render"]
                    torch.testing.assert_close(changed, reference, atol=2e-6, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()

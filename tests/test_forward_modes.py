"""Bounded 32-bit inference lists and their safe general-GPU continuation."""
import os
import unittest
from unittest.mock import patch

import torch
from gaussianimage import _model
from gsplat import backend, resident
from gsplat.rendering import MetalRenderer


class ForwardOptions(unittest.TestCase):
    def test_context_validation_restores_flags(self):
        with backend.use_metal_options(forward_mode="baseline"):
            self.assertEqual(backend._forward_flags(), 0)
            with self.assertRaises(ValueError):
                with backend.use_metal_options(forward_mode="invalid"): pass
            self.assertEqual(backend._forward_flags(), 0)
            with backend.use_metal_options(forward_mode="balanced"):
                self.assertEqual(backend._forward_flags(), 65536)
            self.assertEqual(backend._forward_flags(), 0)


@unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
class ForwardModes(unittest.TestCase):
    @torch.no_grad()
    def test_wide_ids_use_four_dispatches_and_match_original_forward(self):
        torch.manual_seed(271127)
        for kind in ("cholesky", "rs"):
            with self.subTest(kind=kind), backend.use_backend("metal"):
                model = _model(dict(model=kind, points=65537, quantized=False), (1024, 512))
                model._features_dc.mul_(.001)
                images, events = [], []
                for mode in ("baseline", "balanced"):
                    with backend.use_metal_options(forward_mode=mode):
                        model()
                        measured = []
                        with backend.profile_kernels(measured.append): images.append(model()["render"])
                        events.append(next(e for e in measured if e["name"] == "resident_forward"))
                        with MetalRenderer(model) as renderer:
                            batch = renderer.benchmark_full(3)
                            torch.testing.assert_close(renderer.readback(), images[-1], atol=2e-6, rtol=2e-5)
                            self.assertFalse(batch["dense_sort_replay"])
                torch.testing.assert_close(*images, atol=2e-6, rtol=2e-5)
                self.assertEqual(events[0]["fixed_tile_id_bytes"], 0)
                self.assertEqual(events[1]["fixed_tile_id_bytes"], 4)
                self.assertEqual(events[1]["dispatches"], 4)

    @torch.no_grad()
    def test_cluster_overflow_and_large_tile_grid_stay_on_gpu(self):
        with backend.use_backend("metal"), backend.use_metal_options():
            for kind in ("cholesky", "rs"):
                model = _model(dict(model=kind, points=65537, quantized=False), (37, 35))
                model._xyz.zero_(); model._features_dc.fill_(1.e-7)
                with patch.object(resident._State, "sort_indices", side_effect=AssertionError("CPU fallback")):
                    image = model()["render"]
                    with MetalRenderer(model) as renderer:
                        batch = renderer.benchmark_full(3)
                        torch.testing.assert_close(renderer.readback(), image, atol=2e-6, rtol=2e-5)
                        self.assertFalse(batch["dense_sort_replay"])
                    self.assertTrue(torch.isfinite(image).all())
                    model.W, model.H = 2049, 1025
                    model.tile_bounds = ((model.W+15)//16, (model.H+15)//16, 1)
                    image = model()["render"]
                    self.assertEqual(image.shape, (1, 3, 1025, 2049))
                    self.assertTrue(torch.isfinite(image).all())


if __name__ == "__main__": unittest.main()

"""Ordinary model/size/count/iteration support for the optimized raster path."""
import os
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout, redirect_stderr
import unittest
from unittest.mock import patch

import torch

from gaussianimage import _model
from gsplat import backend, resident
from gsplat.rendering import MetalRenderer
from gsplat.training import MetalTrainer

FAST = "balanced"


class CPUFirstBatch(unittest.TestCase):
    def test_default_preserves_first_256_feature_contributions(self):
        with backend.use_backend("cpu"), backend.use_metal_options(raster_mode="balanced"):
            model = _model(dict(model="cholesky", points=513, quantized=False), (1, 1))
            with torch.no_grad():
                model._xyz.zero_(); model._features_dc.fill_(.0001); model._opacity.fill_(.5)
                model._cholesky.copy_(torch.tensor([1., 0., 1.])-model.cholesky_bound)
            image = model()["render"]
            image.sum().backward()
            alpha = .5*torch.exp(torch.tensor(-.25))
            torch.testing.assert_close(image, torch.full_like(image, 256*.0001*alpha), atol=2e-6, rtol=2e-5)
            self.assertEqual(int((model._features_dc.grad[:, 0] != 0).sum()), 256)

    def test_full_sum_experiment_is_not_a_mainline_option(self):
        with self.assertRaises(ValueError):
            with backend.use_metal_options(raster_mode="gpu_all"): pass
        with patch.dict(os.environ, GSPLAT_METAL_RASTER="gpu_all"), self.assertRaises(ValueError):
            backend._raster_flags()


@unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
class RasterModes(unittest.TestCase):
    def test_balanced_render_and_all_parameter_gradients_match_cpu(self):
        # Odd SIMD group counts, correlated conics and clipped edge pixels.
        torch.manual_seed(271127)
        with backend.use_metal_options(raster_mode="balanced", inference_exp="precise"):
            for kind in ("cholesky", "rs"):
                for count in (1, 17, 33, 257):
                    model = _model(dict(model=kind, points=count, quantized=False), (37, 35))
                    with torch.no_grad():
                        model._features_dc.mul_(.001)
                        if kind == "cholesky":
                            model._cholesky.copy_(torch.tensor([1.6, 1.4, .5])-model.cholesky_bound)
                        else:
                            model._scaling.copy_(torch.tensor([.15, 2.2])-model.bound)
                    probe = torch.rand(1, 3, 35, 37)-.5
                    outputs = []
                    for device in ("cpu", "metal"):
                        with backend.use_backend(device):
                            image = model()["render"]
                            gradients = torch.autograd.grad((image*probe).sum(), tuple(model.parameters()))
                        outputs.append((image.detach(), gradients))
                    with self.subTest(kind=kind, count=count):
                        torch.testing.assert_close(*outputs, atol=3e-5, rtol=3e-4)

    def test_cli_common_model_and_iteration_settings(self):
        from PIL import Image
        from gaussianimage import main, _read_checkpoint
        with TemporaryDirectory() as directory:
            root = Path(directory); image = root/"input.png"
            Image.new("RGB", (47, 43), (80, 100, 130)).save(image)
            for kind in ("cholesky", "rs"):
                output = root/kind
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    main(["train", str(image), "--backend", "metal", "--model", kind,
                          "--points", "33", "--iterations", "17", "-o", str(output)])
                self.assertEqual(len(json.loads((output/"training.json").read_text())), 17)
                _, config = _read_checkpoint(output/"gaussian_model.pth.tar")
                self.assertEqual(config["training_batch"], 16)
                self.assertEqual(config["points"], 33)
                with Image.open(output/"reconstruction.png") as result:
                    self.assertEqual(result.size, (47, 43))

    def test_dense_forward_and_feature_gradients_preserve_first_256(self):
        with patch.dict(os.environ, GSPLAT_METAL_RASTER=FAST), backend.use_backend("metal"), backend.use_metal_options():
            for kind in ("cholesky", "rs"):
                model = _model(dict(model=kind, points=513, quantized=False), (1, 1))
                with torch.no_grad():
                    model._xyz.zero_(); model._features_dc.fill_(.0001); model._opacity.fill_(.5)
                    if kind == "cholesky": model._cholesky.copy_(torch.tensor([1., 0., 1.])-model.cholesky_bound)
                    else: model._scaling.copy_(1.-model.bound)
                with backend.use_backend("cpu"):
                    expected = model()["render"]
                    gradients = torch.autograd.grad(expected.sum(), model._features_dc)[0]
                image = model()["render"]
                image.sum().backward()
                torch.testing.assert_close(image, expected, atol=2e-6, rtol=2e-5)
                torch.testing.assert_close(model._features_dc.grad, gradients, atol=2e-6, rtol=2e-5)
                model.optimizer.zero_grad(set_to_none=True)
                with MetalTrainer(model, torch.full_like(image, .2)) as trainer:
                    trainer.step()
                    with patch.dict(os.environ, GSPLAT_METAL_PROFILE_MODE="production"):
                        events = []
                        with backend.profile_kernels(events.append):
                            losses = trainer.step_many(17, profile_batches=True)
                    self.assertTrue(all(torch.isfinite(loss) for loss, _ in losses))
                    batches = [e for e in events if e["name"] in ("training_batch", "training_step")]
                    self.assertEqual(sum(e["steps_completed"] for e in batches), 17)

    def test_common_sizes_counts_and_both_models(self):
        cases = [((1, 1), 0), ((257, 1), 33), ((1, 263), 257), ((37, 35), 513),
                 ((769, 513), 65537), ((2049, 1025), 4000), ((3840, 2160), 5000)]
        with patch.dict(os.environ, GSPLAT_METAL_RASTER=FAST), backend.use_backend("metal"), backend.use_metal_options():
            for kind in ("cholesky", "rs"):
                for size, count in cases:
                    with self.subTest(kind=kind, size=size, count=count):
                        model = _model(dict(model=kind, points=count, quantized=False), size)
                        with torch.no_grad(): model._features_dc.mul_(.001)
                        with torch.no_grad(), MetalRenderer(model) as renderer:
                            image = renderer.render()
                            result = renderer.benchmark_full(3)
                            torch.testing.assert_close(renderer.readback(), image, atol=2e-6, rtol=2e-5)
                            self.assertEqual(image.shape, (1, 3, size[1], size[0]))
                            self.assertTrue(torch.isfinite(image).all())
                            self.assertEqual(result["frames"], 3)
                        if count:
                            with MetalTrainer(model, torch.zeros(1, 3, size[1], size[0])) as trainer:
                                self.assertTrue(all(torch.isfinite(loss) for loss, _ in trainer.step_many(2)))

    def test_small_iteration_counts_and_scheduler_boundaries(self):
        with patch.dict(os.environ, GSPLAT_METAL_RASTER=FAST), backend.use_backend("metal"), backend.use_metal_options():
            for kind in ("cholesky", "rs"):
                for iterations in (1, 17, 33):
                    model = _model(dict(model=kind, points=33, quantized=False), (47, 43))
                    model.scheduler.step_size = 7
                    target = torch.rand(1, 3, 43, 47)
                    with MetalTrainer(model, target) as trainer:
                        values = trainer.step_many(iterations)
                        self.assertEqual(len(values), iterations)
                        self.assertEqual(trainer.steps, iterations)
                        self.assertEqual(model.optimizer.param_groups[0]["lr"], .001*.5**(iterations//7))


if __name__ == "__main__":
    unittest.main()

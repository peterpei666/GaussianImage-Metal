"""Mainline option coverage and original dense contribution membership."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import os
import unittest

import torch
from gaussianimage import _model, _read_checkpoint, _save_checkpoint
from gsplat import backend
from benchmarks.mainline_paper import BASE, PROFILES, OPTION_VALUES, plan


class PaperOptionPlan(unittest.TestCase):
    def test_mainline_checkpoints_are_tagged_and_exploration_metadata_is_rejected(self):
        config = dict(model="cholesky", points=2, quantized=False, size=[1, 1])
        model = _model(config, (1, 1))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"model.pt"
            _save_checkpoint(path, config, model)
            self.assertEqual(_read_checkpoint(path)[1]["raster_semantics"], "upstream-first-256")
            for extra in (dict(training_raster_flags=39936), dict(raster_flags="gpu_all,ellipse"),
                          dict(raster_semantics="full-sum")):
                torch.save(dict(format_version=1, config={**config, **extra}, state_dict=model.state_dict()), path)
                with self.assertRaisesRegex(ValueError, "Experimental full-sum checkpoint"):
                    _read_checkpoint(path)

    def args(self, **changes):
        values = dict(output=Path("/tmp/mainline-plan-test"), profiles=["all"], tables=["table1", "table3"],
                      smoke=False, limit=0, kodak=Path("dataset/kodak"), div2k=Path("dataset/div2k"),
                      threads=2, rounds=3, warmup=100, batch=100, batches=3, operator_samples=3)
        return SimpleNamespace(**{**values, **changes})

    def test_every_retained_option_value_is_covered(self):
        options = [{**BASE, **p} for p in PROFILES.values()]
        for key, values in OPTION_VALUES.items():
            self.assertEqual({p[key] for p in options}, set(values), key)
        self.assertTrue(all(not (value & 1024) for value in backend._RASTER_PRESETS.values()))

    def test_full_plan_has_complete_paper_corpora_for_all_profiles(self):
        datasets = {"kodak": list(range(24)), "div2k": list(range(100))}
        result = plan(self.args(), datasets)
        self.assertEqual(result["scenes"], 172*len(PROFILES))
        self.assertEqual(result["training_steps"], 50000*result["scenes"])
        self.assertEqual(result["raster_semantics"], "upstream-first-256")
        self.assertEqual({s["points"] for s in result["stages"]}, {30000, 70000})

    def test_smoke_is_explicit_and_never_claims_full_training(self):
        result = plan(self.args(smoke=True), {"kodak": list(range(24)), "div2k": list(range(100))})
        self.assertTrue(result["smoke"])
        self.assertEqual(result["iterations"], 16)
        self.assertEqual(result["scenes"], 4*len(PROFILES))

    def test_quality_only_div2k_30k_has_no_jobs(self):
        result = plan(self.args(), {"kodak": list(range(24)), "div2k": list(range(100))})
        for stage in result["stages"]:
            if stage["points"] == 30000:
                self.assertEqual(stage["datasets"], ["kodak"])
                self.assertEqual(stage["scenes"], 48)
            else:
                self.assertEqual(stage["scenes"], 124)


@unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
class MainlineDenseMembers(unittest.TestCase):
    def test_every_raster_option_keeps_original_members_at_capacity_boundaries(self):
        for kind in ("cholesky", "rs"):
            for count in (256, 257, 513, 4096):
                model = _model(dict(model=kind, points=count, quantized=False), (1, 1))
                with torch.no_grad():
                    model._xyz.zero_(); model._opacity.fill_(.5)
                    model._features_dc.copy_((torch.arange(count)[:, None]+1).expand(-1, 3)*1.e-8)
                    if kind == "cholesky": model._cholesky.copy_(torch.tensor([1., 0., 1.])-model.cholesky_bound)
                    else: model._scaling.copy_(1.-model.bound)
                with backend.use_backend("cpu"), backend.use_metal_options(raster_mode="legacy"):
                    reference = model()["render"]
                    reference_gradient = torch.autograd.grad(reference.sum(), model._features_dc)[0]
                self.assertEqual(int((reference_gradient[:, 0] != 0).sum()), 256)
                for raster_mode in backend._RASTER_PRESETS:
                    with self.subTest(kind=kind, count=count, raster=raster_mode), backend.use_backend("metal"), backend.use_metal_options(raster_mode=raster_mode):
                        image = model()["render"]
                        gradient = torch.autograd.grad(image.sum(), model._features_dc)[0]
                        torch.testing.assert_close(image, reference, atol=2e-6, rtol=2e-5)
                        torch.testing.assert_close(gradient, reference_gradient, atol=2e-6, rtol=2e-5)


if __name__ == "__main__": unittest.main()

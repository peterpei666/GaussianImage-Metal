import os
import unittest

import torch

from gaussianimage import _model
from gsplat.backend import profile_kernels, use_backend
from gsplat.training import MetalTrainer


@unittest.skipUnless(os.environ.get("GI_TEST_METAL") == "1", "requires Metal")
class MetalTraining(unittest.TestCase):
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

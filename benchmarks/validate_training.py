"""Compare full GPU loss/gradients/updates against C++ rendering and PyTorch Adan."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat.backend import use_backend
from gsplat import backend
from gsplat.resident import render_2d
from gsplat.training import MetalTrainer


def error(actual, reference):
    difference = (actual-reference).double()
    return dict(max_abs=difference.abs().max().item(), rmse=difference.square().mean().sqrt().item(),
                relative_l2=(difference.norm()/reference.double().norm().clamp_min(1e-30)).item())


def shared_geometry_gradient(model, target, geometry):
    means = geometry["means"]
    shape = geometry["shape"]
    rotation = geometry["rotation"]
    with use_backend("cpu"):
        xy, conic, color, _ = backend.rasterize_sum_backward(
            model.H, model.W, 16, 16, geometry["ids"], geometry["bins"], geometry["xy"], geometry["conic"],
            model._features_dc, model._opacity, model.background, torch.ones((model.H, model.W)),
            geometry["final_idx"], geometry["image_gradient"], torch.zeros((model.H, model.W)),
        )
        n = model.init_num_points
        if rotation is None:
            _, mean_gradient, shape_gradient = backend.project_gaussians_2d_backward(
                n, means, shape, model.H, model.W, geometry["radii"], geometry["conic"], xy, torch.zeros(n), conic,
            )
            gradients = [mean_gradient, shape_gradient, color]
        else:
            _, mean_gradient, shape_gradient, rotation_gradient = backend.project_gaussians_2d_scale_rot_backward(
                n, means, shape, rotation, model.H, model.W, geometry["radii"], geometry["conic"], xy, torch.zeros(n), conic,
            )
            gradients = [mean_gradient, shape_gradient, rotation_gradient, color]
    gradients[0] *= 1 - means.detach().square()
    if rotation is not None:
        gradients[1] *= (model._scaling.detach()+model.bound).sign()
        sigmoid = model._rotation.detach().sigmoid()
        gradients[2] = ((gradients[2]*torch.pi)*2)*(1-sigmoid)*sigmoid
    return MetalTrainer._flatten(gradients)


def loss_gradient_reference(model, target, geometry):
    # Use the original Metal renderer to obtain the identical FP32 pixel sum.
    with use_backend("metal"), torch.no_grad():
        raw, _, _ = render_2d(geometry["means"], geometry["shape"], model._features_dc, model._opacity,
                              model.H, model.W, model.background, geometry["rotation"])
    raw.requires_grad_()
    image = raw.clamp(0, 1).permute(2, 0, 1).unsqueeze(0).contiguous()
    loss = torch.nn.functional.mse_loss(image, target)
    gradient, = torch.autograd.grad(loss, (raw,))
    return loss, gradient


def main(output):
    torch.set_num_threads(2)
    records = []
    for image_path, checkpoint in (
        ("dataset/kodak/kodim01.png", "metal-precise-kodim01"),
        ("dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
    ):
        target = _load_image(Path(image_path))
        size = target.shape[-1], target.shape[-2]
        for kind, state_name in (("cholesky", "initial"), ("cholesky", "trained1000"), ("rs", "initial")):
            torch.manual_seed(1)
            config = dict(model=kind, points=30000, quantized=False)
            reference = _model(config, size)
            if state_name != "initial":
                state, _ = _read_checkpoint(Path("runs/reproduction")/checkpoint/"step-1000.pth.tar")
                reference.load_state_dict(state)
            initial = deepcopy(reference.state_dict())
            with use_backend("cpu"):
                loss = torch.nn.functional.mse_loss(reference()["render"], target)
                loss.backward()
            expected_gradient = MetalTrainer._flatten([p.grad for p in reference.parameters()])
            reference.optimizer.step()
            expected = dict(parameters=MetalTrainer._flatten(reference.parameters()), gradients=expected_gradient)
            for name in ("exp_avg", "exp_avg_sq", "exp_avg_diff", "neg_pre_grad"):
                expected[name] = MetalTrainer._flatten([reference.optimizer.state[p][name] for p in reference.parameters()])
            for precision in ("fp32", "bf16"):
                model = _model(config, size)
                model.load_state_dict(initial)
                with use_backend("metal"), MetalTrainer(model, target, precision) as trainer:
                    actual_loss, _ = trainer.step()
                    actual = trainer.snapshot(gradients=True)
                    geometry = trainer.geometry()
                    shared_gradient = shared_geometry_gradient(model, target, geometry)
                    shared_loss, image_gradient = loss_gradient_reference(model, target, geometry)
                    torch.testing.assert_close(geometry["image_gradient"], image_gradient, atol=1e-11, rtol=3e-6)
                    torch.testing.assert_close(actual_loss, shared_loss, atol=2e-7, rtol=2e-5)
                    activation_error = dict(means=error(geometry["means"], model.get_xyz.detach()),
                                            shape=error(geometry["shape"], (model.get_scaling if kind == "rs" else model.get_cholesky_elements).detach()))
                torch.testing.assert_close(actual_loss, loss, atol=2e-7, rtol=2e-5)
                if precision == "fp32":
                    # Isolate transforms from discontinuous culling/clamp branches.
                    torch.testing.assert_close(actual["gradients"], shared_gradient, atol=2e-6, rtol=2e-3)
                    partials = geometry["partials"]
                    expected_bf16_partials = torch.cat([
                        partials[:, :5].contiguous().view(torch.uint16),
                        partials[:, 5:].to(torch.bfloat16).view(torch.uint16),
                    ], dim=1)
                else:
                    torch.testing.assert_close(geometry["partials"], expected_bf16_partials, atol=0, rtol=0)
                assert all(torch.isfinite(value).all() for value in actual.values())
                isolated = _model(config, size)
                isolated.load_state_dict(initial)
                offset = 0
                for parameter in isolated.parameters():
                    parameter.grad = actual["gradients"][offset:offset+parameter.numel()].view_as(parameter).clone()
                    offset += parameter.numel()
                isolated.optimizer.step()
                isolated_expected = dict(parameters=MetalTrainer._flatten(isolated.parameters()))
                for name in trainer.state_names:
                    isolated_expected[name] = MetalTrainer._flatten([isolated.optimizer.state[p][name] for p in isolated.parameters()])
                for name, value in isolated_expected.items():
                    torch.testing.assert_close(actual[name], value, atol=3e-7, rtol=2e-5)
                record = dict(image=image_path, model=kind, state=state_name, precision=precision,
                              loss_cpu=loss.item(), loss_metal=actual_loss.item(),
                              errors={name: error(value, expected[name]) for name, value in actual.items()},
                              same_geometry_gradient_error=error(actual["gradients"], shared_gradient),
                              same_image_mse_gradient_error=error(geometry["image_gradient"], image_gradient),
                              bf16_storage_verified=precision == "bf16",
                              gradient_elements_outside_tolerance=int(((actual["gradients"]-expected_gradient).abs() >
                                                                      2e-6 + 2e-3*expected_gradient.abs()).sum()),
                              activation_errors=activation_error,
                              same_gradient_optimizer_errors={name: error(actual[name], value) for name, value in isolated_expected.items()})
                records.append(record)
                print(kind, state_name, precision, "raw", record["errors"]["gradients"],
                      "shared geometry", record["same_geometry_gradient_error"], flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/metal-training-validation.json"))
    main(parser.parse_args().output)

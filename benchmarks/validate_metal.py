"""Compare optimized Metal rendering and gradients against the C++ reference."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from gaussianimage import _load_image, _metrics, _model, _read_checkpoint
from gsplat.backend import use_backend
from utils import loss_fn


def difference(reference, actual):
    delta = actual - reference
    return {
        "max_abs": delta.abs().max().item(),
        "rmse": delta.square().mean().sqrt().item(),
        "relative_l2": (delta.norm() / reference.norm().clamp_min(1e-12)).item(),
    }


def validate(image_path, model_name, checkpoint):
    torch.manual_seed(1)
    target = _load_image(image_path)
    size = (target.shape[3], target.shape[2])
    if checkpoint:
        state, config = _read_checkpoint(checkpoint)
    else:
        config = {"model": model_name, "points": 30000, "sh_degree": 3, "quantized": False}
        state = None
    model = _model(config, size)
    if state is not None:
        model.load_state_dict(state)
    initial = deepcopy(model.state_dict())
    results = {}
    for backend in ("cpu", "metal"):
        model.load_state_dict(initial)
        model.zero_grad(set_to_none=True)
        with use_backend(backend):
            image = model()["render"]
            loss_fn(image, target, model.loss_type).backward()
        results[backend] = (
            image.detach().clone(),
            {name: parameter.grad.clone() for name, parameter in model.named_parameters()},
        )
    reference, actual = results["cpu"], results["metal"]
    torch.testing.assert_close(reference[0], actual[0], atol=2e-5, rtol=2e-4)
    for name in reference[1]:
        torch.testing.assert_close(reference[1][name], actual[1][name], atol=2e-6, rtol=2e-3)
    return {
        "image": str(image_path), "model": model_name,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "cpu": _metrics(reference[0], target), "metal": _metrics(actual[0], target),
        "render_difference": difference(reference[0], actual[0]),
        "gradient_difference": {name: difference(reference[1][name], actual[1][name]) for name in reference[1]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/optimized-validation.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root = Path(__file__).resolve().parents[1]
    records = []
    for image, trained in (
        ("dataset/kodak/kodim01.png", "runs/reproduction/metal-precise-kodim01/step-1000.pth.tar"),
        ("dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "runs/reproduction/metal-precise-0801x2/step-1000.pth.tar"),
    ):
        for model in ("cholesky", "rs", "3dgs"):
            record = validate(root / image, model, None)
            records.append(record)
            print(image, model, "initial", record["render_difference"], flush=True)
        record = validate(root / image, "cholesky", root / trained)
        records.append(record)
        print(image, "cholesky", "trained", record["render_difference"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")

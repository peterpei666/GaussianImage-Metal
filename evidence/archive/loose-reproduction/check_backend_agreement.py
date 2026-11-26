from argparse import ArgumentParser
import json
from pathlib import Path

import torch

from gaussianimage import _load_image, _metrics, _model, _read_checkpoint, _reconstruct
from gsplat.backend import use_backend
from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.utils import bin_and_sort_gaussians, compute_cumulative_intersects


def torch_reference(model, *, cap):
    """Evaluate upstream's Gaussian sum using PyTorch matrix products."""
    with use_backend("cpu"):
        xys, depths, radii, conics, counts = project_gaussians_2d(
            model.get_xyz, model.get_cholesky_elements, model.H, model.W, model.tile_bounds
        )
        total, cumulative = compute_cumulative_intersects(counts)
        _, _, _, ids, bins = bin_and_sort_gaussians(
            xys.shape[0], total, xys, depths, radii, cumulative, model.tile_bounds
        )
    image = torch.zeros((model.H, model.W, 3))
    tiles_x, tiles_y, _ = model.tile_bounds
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            lo, hi = bins[ty * tiles_x + tx].tolist()
            if cap:
                hi = min(hi, lo + cap)
            if lo == hi:
                continue
            selected = ids[lo:hi].long()
            px, py = 16 * tx, 16 * ty
            width, height = min(16, model.W - px), min(16, model.H - py)
            ys, xs = torch.meshgrid(torch.arange(py, py + height), torch.arange(px, px + width), indexing="ij")
            x, y = (xys[selected][None, :, :] - torch.stack((xs.flatten(), ys.flatten()), dim=-1)[:, None, :]).unbind(-1)
            a, b, c = conics[selected].unbind(-1)
            sigma = (a * x.square() + c * y.square()) * 0.5 + b * x * y
            visibility = torch.exp(-sigma).clamp_max(1)
            weights = torch.where((sigma >= 0) & (visibility >= 1 / 255), visibility, 0)
            pixels = weights @ model.get_features[selected]
            image[py:py+height, px:px+width] = pixels.reshape(height, width, 3)
    occupancy = bins[:tiles_x * tiles_y, 1] - bins[:tiles_x * tiles_y, 0]
    return image.clamp(0, 1).permute(2, 0, 1).unsqueeze(0), occupancy


def difference(a, b):
    delta = (a - b).abs()
    return {
        "max_abs": float(delta.max()),
        "rmse": float(delta.square().mean().sqrt()),
        "relative_l2": float(delta.norm() / a.norm().clamp_min(1e-12)),
    }


parser = ArgumentParser()
parser.add_argument("image", type=Path)
parser.add_argument("checkpoint", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
target = _load_image(args.image)
size = (target.shape[3], target.shape[2])
state, config = _read_checkpoint(args.checkpoint)
model = _model(config, size)
model.load_state_dict(state)
report = {"image": str(args.image), "checkpoint": str(args.checkpoint)}
outputs = {}
gradients = {}
for backend in ("cpu", "metal"):
    with use_backend(backend):
        if config["quantized"]:
            image, rates = _reconstruct(model, True)
            report[backend] = {**_metrics(image, target), **rates}
        else:
            model.zero_grad(set_to_none=True)
            image = model()["render"]
            torch.nn.functional.mse_loss(image, target).backward()
            report[backend] = _metrics(image.detach(), target)
            gradients[backend] = {name: p.grad.clone() for name, p in model.named_parameters()}
        outputs[backend] = image.detach()
report["render_difference"] = difference(outputs["cpu"], outputs["metal"])
if gradients:
    report["psnr_gap_db"] = abs(report["cpu"]["psnr"] - report["metal"]["psnr"])
    report["gradient_difference"] = {
        name: difference(gradients["cpu"][name], gradients["metal"][name])
        for name in gradients["cpu"]
    }
    with torch.no_grad():
        capped, hits = torch_reference(model, cap=256)
        full, _ = torch_reference(model, cap=None)
    report["pytorch_reference"] = _metrics(capped, target)
    report["pytorch_reference_difference"] = difference(capped, outputs["cpu"])
    report["pytorch_untruncated"] = _metrics(full, target)
    report["tile_occupancy"] = {
        "tiles": hits.numel(), "max": int(hits.max()), "above_256": int((hits > 256).sum())
    }
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))

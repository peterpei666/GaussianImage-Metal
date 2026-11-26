"""Measure real checkpoint tile occupancy and controlled first-256 truncation."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from gaussianimage import _model, _read_checkpoint
from gsplat import backend
from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.project_gaussians_2d_scale_rot import project_gaussians_2d_scale_rot
from benchmarks.large_image_metrics import full_resolution_metrics


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


@torch.no_grad()
def geometry(model):
    with backend.use_backend("cpu"):
        if hasattr(model, "_scaling"):
            return project_gaussians_2d_scale_rot(model.get_xyz, model.get_scaling, model.get_rotation,
                                                  model.H, model.W, model.tile_bounds)
        return project_gaussians_2d(model.get_xyz, model.get_cholesky_elements, model.H, model.W, model.tile_bounds)


@torch.no_grad()
def occupancy(model, effective_tiles=4):
    xy, _, radii, conics, _ = geometry(model)
    tx, ty, _ = model.tile_bounds
    first = torch.trunc(xy/16-radii[:, None]/16).long()
    end = torch.trunc(xy/16+radii[:, None]/16+1).long()
    first[:, 0].clamp_(0, tx); first[:, 1].clamp_(0, ty)
    end[:, 0].clamp_(0, tx); end[:, 1].clamp_(0, ty)
    valid = (radii > 0) & (end > first).all(1)
    a, b = first[valid], end[valid]
    diff = torch.zeros((ty+1)*(tx+1), dtype=torch.int64)
    one = torch.ones(a.shape[0], dtype=torch.int64)
    for x, y, value in ((a[:, 0], a[:, 1], one), (b[:, 0], a[:, 1], -one),
                        (a[:, 0], b[:, 1], -one), (b[:, 0], b[:, 1], one)):
        diff.index_add_(0, y*(tx+1)+x, value)
    counts = diff.view(ty+1, tx+1).cumsum(0).cumsum(1)[:ty, :tx].flatten()
    centers = torch.floor(xy/16).long()
    good = (radii > 0) & (centers[:, 0] >= 0) & (centers[:, 0] < tx) & (centers[:, 1] >= 0) & (centers[:, 1] < ty)
    centers = centers[good]
    center_counts = torch.bincount(centers[:, 1]*tx+centers[:, 0], minlength=tx*ty)
    if effective_tiles < 0:
        selected = torch.unique(torch.cat((counts.topk(min(4, counts.numel())).indices,
                                           (counts > 256).nonzero().flatten())))
    else:
        selected = counts.topk(min(effective_tiles, counts.numel())).indices
    effective = []
    for tile in selected:
        x, y = int(tile)%tx, int(tile)//tx
        choose = valid & (first[:, 0] <= x) & (end[:, 0] > x) & (first[:, 1] <= y) & (end[:, 1] > y)
        indexes = choose.nonzero().flatten()
        yy, xx = torch.meshgrid(torch.arange(y*16, min(model.H, y*16+16)),
                                 torch.arange(x*16, min(model.W, x*16+16)), indexing="ij")
        pixels = torch.stack((xx.flatten(), yy.flatten()), 1)
        active = torch.zeros(pixels.shape[0], dtype=torch.int32)
        for block in indexes.split(256):
            delta = xy[block, None]-pixels
            c = conics[block, None]
            sigma = .5*(c[..., 0]*delta[..., 0]**2+c[..., 2]*delta[..., 1]**2)+c[..., 1]*delta[..., 0]*delta[..., 1]
            alpha = (model._opacity[block]*torch.exp(-sigma)).clamp(max=1)
            active += ((sigma >= 0) & (alpha >= 1/255)).sum(0).int()
        effective.append(dict(tile=int(tile), bbox_count=int(counts[tile]),
                              max_active_per_pixel=int(active.max()), mean_active_per_pixel=float(active.float().mean()),
                              pixels_over_256=int((active > 256).sum())))
    return dict(tiles=counts.numel(), bbox_max=int(counts.max()), bbox_over_256=int((counts > 256).sum()),
                bbox_intersections=int(counts.sum()), center_max=int(center_counts.max()),
                center_over_256=int((center_counts > 256).sum()), radius_max=int(radii.max()),
                radius_median=float(radii.float().median()), densest_tile_pixel_samples=effective)


def real(args):
    root = ROOT/"runs/paper-products-final-20261126"
    paths = sorted([*(root/"representation-30k").glob("**/gaussian_model.pth.tar"),
                    *(root/"representation-70k").glob("**/gaussian_model.pth.tar"),
                    *(root/"big-images").glob("*/*/step_20000/gaussian_model.pth.tar")])
    rows = []
    for path in paths:
        weights, config = _read_checkpoint(path)
        model = _model(config, config["size"]); model.load_state_dict(weights)
        row = dict(checkpoint=str(path.relative_to(ROOT)), model=config["model"], points=config["points"],
                   size=config["size"], **occupancy(model))
        rows.append(row)
        if len(rows)%25 == 0: print("audited", len(rows), "/", len(paths), flush=True)
    save(args.output, dict(complete=True, method="CPU FP32 projection; conservative radius bbox; all 256 pixels in four densest bbox tiles; active means sigma>=0 and alpha>=1/255",
                          rows=rows))


@torch.no_grad()
def synthetic(args):
    rows = []
    for kind in ("cholesky", "rs"):
        for count in (256, 257, 513, 4096):
            for spread in (0., 1., 8., 64.):
                for scale in (1., 4.):
                    torch.manual_seed(271127)
                    model = _model(dict(model=kind, points=count, quantized=False), (256, 256))
                    means = torch.randn(count, 2)*spread/128
                    model._xyz.copy_(torch.atanh(means.clamp(-.99, .99)))
                    model._features_dc.fill_(.5/count)
                    if kind == "cholesky":
                        model._cholesky.copy_(torch.tensor([scale, 0., scale])-model.cholesky_bound)
                    else:
                        model._scaling.copy_(scale-model.bound)
                    with backend.use_backend("metal"), backend.use_metal_options(raster_mode="balanced", forward_mode="baseline"):
                        full = model()["render"]
                    with backend.use_backend("metal"), backend.use_metal_options(raster_mode="legacy", forward_mode="baseline"):
                        old = model()["render"]
                    delta = full-old
                    mse = float(delta.square().mean())
                    crop = delta[..., 120:136, 120:136]
                    row = dict(model=kind, points=count, spread_pixels=spread, gaussian_scale=scale,
                               max_abs=float(delta.abs().max()), rms=mse**.5,
                               image_psnr=-10*__import__('math').log10(mse) if mse else None,
                               center_16x16_rms=float(crop.square().mean().sqrt()),
                               full_peak=float(full.max()), legacy_peak=float(old.max()),
                               comparison_ms_ssim=full_resolution_metrics(old, full)["ms_ssim"],
                               occupancy=occupancy(model, 1))
                    rows.append(row)
                    print(kind,count,spread,scale,"delta",row["max_abs"], flush=True)
    save(args.output, dict(complete=True, method="256x256 FP32 image; identical positive features=0.5/N to avoid saturation hiding errors; Gaussian center spread is standard deviation in pixels; PSNR/MS-SSIM compare legacy with full sum, not reconstruction quality against a photograph", rows=rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("real", "synthetic", "checkpoint"))
    p.add_argument("--checkpoints", type=Path, nargs="+")
    p.add_argument("--render", action="store_true", help="Compare full-sum and legacy images for supplied checkpoints")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    with torch.no_grad():
        if args.phase == "checkpoint":
            if not args.checkpoints: p.error("checkpoint phase requires --checkpoints")
            rows = []
            for path in args.checkpoints:
                state, config = _read_checkpoint(path)
                model = _model(config, config["size"]); model.load_state_dict(state)
                row = dict(checkpoint=str(path), model=config["model"], points=config["points"],
                           size=config["size"], **occupancy(model, -1))
                if args.render:
                    with backend.use_backend("metal"), backend.use_metal_options(raster_mode="balanced"):
                        full = model()["render"]
                    with backend.use_backend("metal"), backend.use_metal_options(raster_mode="legacy"):
                        legacy = model()["render"]
                    error = (full-legacy).abs()
                    pixel_error = error.amax(1)
                    row["legacy_image_difference"] = dict(max_abs=float(error.max()),
                        rms=float(error.square().mean().sqrt()), pixels_over_1_over_255=int((pixel_error > 1/255).sum()),
                        pixels_over_001=int((pixel_error > .01).sum()),
                        comparison_quality=full_resolution_metrics(legacy, full))
                rows.append(row)
            save(args.output, dict(complete=True, method="CPU FP32; every pixel of every potentially dense bbox tile plus four densest tiles", rows=rows))
        else:
            (real if args.phase == "real" else synthetic)(args)


if __name__ == "__main__": main()

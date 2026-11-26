"""Serial legacy/balanced timing for ordinary input and dispatch boundaries."""
import argparse
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from gaussianimage import _model
from gsplat import backend
from gsplat.rendering import MetalRenderer
from gsplat.training import MetalTrainer

CASES = [
    ("empty", (1, 1), 0), ("dense-pixel", (1, 1), 513),
    ("column", (1, 263), 257), ("row", (257, 1), 33),
    ("odd", (37, 35), 513), ("wide-id", (769, 513), 65537),
    ("wide-tile", (2049, 1025), 33), ("4k", (3840, 2160), 5000),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    rows = []
    for kind in ("cholesky", "rs"):
        for name, size, count in CASES:
            initial_image = None
            for mode in ("legacy", "balanced"):
                torch.manual_seed(271127)
                with backend.use_backend("metal"), backend.use_metal_options(raster_mode=mode):
                    model = _model(dict(model=kind, points=count, quantized=False), size)
                    with torch.no_grad():
                        model._features_dc.mul_(.001)
                        if name == "dense-pixel":
                            model._xyz.zero_(); model._features_dc.fill_(.0001)
                            if kind == "cholesky":
                                model._cholesky.copy_(torch.tensor([1., 0., 1.])-model.cholesky_bound)
                            else:
                                model._scaling.copy_(1.-model.bound)
                        for _ in range(5): model()
                        samples = []
                        for _ in range(args.frames):
                            start = perf_counter(); image = model()["render"]
                            samples.append((perf_counter()-start)*1000)
                        difference = 0. if initial_image is None else float((image-initial_image).abs().max())
                        if initial_image is None: initial_image = image.clone()
                        assert torch.isfinite(image).all()
                        with MetalRenderer(model) as renderer:
                            batch = renderer.benchmark_full(3)
                            batch_error = float((renderer.readback()-image).abs().max())
                            assert batch_error < 1.e-4
                    train_ms = None
                    if count:
                        with MetalTrainer(model, torch.zeros_like(image)) as trainer:
                            trainer.step()
                            start = perf_counter(); losses = trainer.step_many(17)
                            train_ms = (perf_counter()-start)*1000/17
                            assert len(losses) == 17 and all(torch.isfinite(loss) for loss, _ in losses)
                    row = dict(case=name, model=kind, raster=mode, size=size, points=count,
                               forward_mean_ms=statistics.mean(samples), samples_ms=samples,
                               train_ms_per_step=train_ms, batch=batch, batch_error=batch_error,
                               max_abs_image_change=difference)
                    rows.append(row)
                    print(json.dumps({k: row[k] for k in ("case", "model", "raster", "forward_mean_ms", "train_ms_per_step")}), flush=True)
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    args.output.write_text(json.dumps(dict(complete=False, rows=rows), indent=2)+"\n")
    args.output.write_text(json.dumps(dict(complete=True, rows=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()

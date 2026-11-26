from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import torch

from gaussianimage import _load_image, _metrics, _model, _save_checkpoint, _save_image
from gsplat.backend import use_backend

parser = ArgumentParser()
parser.add_argument("image", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--backend", required=True, choices=("cpu", "metal"))
parser.add_argument("--milestones", type=int, nargs="+", required=True)
parser.add_argument("--points", type=int, default=30000)
parser.add_argument("--seed", type=int, default=1)
args = parser.parse_args()
torch.manual_seed(args.seed)
target = _load_image(args.image)
size = (target.shape[3], target.shape[2])
config = {
    "model": "cholesky", "points": args.points, "sh_degree": 0, "quantized": False, "size": size,
}
model = _model(config, size)
args.output.mkdir(parents=True, exist_ok=True)
elapsed = 0.0
snapshots = []
previous = 0
with use_backend(args.backend):
    for milestone in args.milestones:
        model.train()
        start = perf_counter()
        for step in range(previous + 1, milestone + 1):
            loss, psnr = model.train_iter(target)
            if step % 250 == 0:
                print(f"{args.image.name} {args.backend} {step}: {psnr:.5f} dB, "
                      f"{(step-previous)/(perf_counter()-start):.2f} steps/s", flush=True)
        elapsed += perf_counter() - start
        previous = milestone
        model.eval()
        with torch.no_grad():
            image = model()["render"]
        snapshot = _metrics(image, target)
        snapshot.update(step=milestone, training_seconds=elapsed)
        snapshots.append(snapshot)
        _save_checkpoint(args.output / f"step-{milestone}.pth.tar", config, model)
        if milestone >= 3000 or milestone == args.milestones[-1]:
            _save_image(args.output / f"step-{milestone}.png", image)
        (args.output / "metrics.json").write_text(json.dumps(snapshots, indent=2) + "\n")
        print(snapshot, flush=True)

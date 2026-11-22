"""Paper Table 3: two-image, 30000-Gaussian, 50000-step FP32 evaluation.

GI_BENCH_SOURCE_ROOT selects an archived implementation while sharing this
harness. Each quality repetition starts from seed 1, not the previous run.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ.get("GI_BENCH_SOURCE_ROOT", ROOT)).resolve()
sys.path.insert(0, str(SOURCE))
import torch
from gaussianimage import _load_image, _model, _read_checkpoint, _metrics, _save_image
from gsplat import backend
from gsplat.training import MetalTrainer

DATASETS = (
    ("kodak", "dataset/kodak/kodim01.png", "metal-precise-kodim01"),
    ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
)


def options(args, precise=False):
    factory = getattr(backend, "use_metal_options", None)
    return factory() if precise and factory else factory(args.math, args.sort) if factory else nullcontext()


def quality(args):
    records = []
    for dataset, image, _ in DATASETS:
        target = _load_image(ROOT/image)
        size = target.shape[-1], target.shape[-2]
        for kind in ("cholesky",):
            for repetition in range(1):
                torch.manual_seed(1)
                model = _model(dict(model=kind, points=30000, quantized=False), size)
                with backend.use_backend("metal"), options(args):
                    # Compile pipelines on a discarded model, then restore seed/weights.
                    initial = {k:v.clone() for k,v in model.state_dict().items()}
                    with MetalTrainer(model, target) as warmup:
                        warmup.step()
                    torch.manual_seed(1)
                    model = _model(dict(model=kind, points=30000, quantized=False), size)
                    model.load_state_dict(initial)
                    with MetalTrainer(model, target) as trainer:
                        start = perf_counter()
                        for _ in range(50000):
                            loss, _ = trainer.step()
                        elapsed = perf_counter()-start
                    with torch.no_grad():
                        runtime = model()["render"]
                    runtime_metrics = _metrics(runtime, target)
                    from gaussianimage import _save_checkpoint, _reconstruct
                    config = dict(model=kind, points=30000, quantized=False, size=size)
                    _save_checkpoint(args.output.parent/(dataset+"-50000.pth.tar"), config, model)
                    _, rates = _reconstruct(model, False, 100)
                    runtime_metrics.update(rates)
                    with options(args, precise=True), torch.no_grad():
                        reference = model()["render"]
                    common_metrics = _metrics(reference, target)
                row = dict(dataset=dataset, model=kind, repetition=repetition, steps=50000,
                           training_loop_seconds=elapsed, runtime=runtime_metrics,
                           precise_reference=common_metrics, last_loss=float(loss))
                records.append(row)
                if repetition == 0:
                    _save_image(args.output.parent/(args.output.stem+f"-{dataset}-{kind}.png"), reference)
                args.output.write_text(json.dumps(dict(source_root=str(SOURCE), math=args.math,
                                                      sort=args.sort, records=records), indent=2)+"\n")
                print(dataset, kind, repetition, common_metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quality",))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--math", choices=("precise", "raster-fast", "fast"), default="precise")
    parser.add_argument("--sort", choices=("stable", "unordered"), default="stable")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    quality(args)

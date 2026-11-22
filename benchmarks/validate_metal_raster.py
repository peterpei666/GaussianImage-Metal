"""Short quality ablations and prepared GPU rendering measurements.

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
        for kind in ("cholesky", "rs"):
            for repetition in range(args.repeats if kind == "cholesky" else 1):
                torch.manual_seed(1)
                model = _model(dict(model=kind, points=30000, quantized=False), size)
                with backend.use_backend("metal"), options(args):
                    start = perf_counter()
                    with MetalTrainer(model, target) as trainer:
                        for _ in range(1000):
                            loss, _ = trainer.step()
                    elapsed = perf_counter()-start
                    with torch.no_grad():
                        runtime = model()["render"]
                    runtime_metrics = _metrics(runtime, target)
                    with options(args, precise=True), torch.no_grad():
                        reference = model()["render"]
                    common_metrics = _metrics(reference, target)
                row = dict(dataset=dataset, model=kind, repetition=repetition, steps=1000,
                           seconds_including_setup_sync=elapsed, runtime=runtime_metrics,
                           precise_reference=common_metrics, last_loss=float(loss))
                records.append(row)
                if repetition == 0:
                    _save_image(args.output.parent/(args.output.stem+f"-{dataset}-{kind}.png"), reference)
                args.output.write_text(json.dumps(dict(source_root=str(SOURCE), math=args.math,
                                                      sort=args.sort, records=records), indent=2)+"\n")
                print(dataset, kind, repetition, common_metrics, flush=True)


def prepared(args):
    from gsplat.rendering import MetalRenderer
    from benchmark import MemorySampler, summarize
    records = []
    for dataset, image, checkpoint in DATASETS:
        target = _load_image(ROOT/image)
        size = target.shape[-1], target.shape[-2]
        model = _model(dict(model="cholesky", points=30000, quantized=False), size)
        model.load_state_dict(_read_checkpoint(ROOT/"runs/reproduction"/checkpoint/"step-1000.pth.tar")[0])
        with backend.use_backend("metal"), options(args), torch.no_grad():
            expected = model()["render"]
            start = perf_counter()
            renderer = MetalRenderer(model)
            setup = perf_counter()-start
            prepared_image = renderer.readback()
            difference = (expected-prepared_image).abs().max().item()
            if args.sort == "stable":
                assert torch.equal(expected, prepared_image), dataset
            else:
                # Two independent scatters may choose different FP32 sum order.
                torch.testing.assert_close(expected, prepared_image, atol=2e-6, rtol=2e-6)
            renderer.benchmark(200)
            memory = MemorySampler()
            memory.start()
            batches = [renderer.benchmark(200) for _ in range(5)]
            frames = []
            for _ in range(100):
                start = perf_counter()
                renderer.render(readback=False)
                frames.append(perf_counter()-start)
            profile, _ = renderer._state.profile()
            copies = []
            for _ in range(30):
                start = perf_counter()
                renderer.readback()
                copies.append(perf_counter()-start)
            measured = memory.finish()
            records.append(dict(dataset=dataset, setup_seconds=setup, batches=batches,
                                prepared_vs_full_max_abs=difference,
                                submit_wait_seconds=summarize(frames), readback_postprocess_seconds=summarize(copies),
                                memory=measured, metal_buffer_bytes=profile.summary.buffer_bytes))
            renderer.close()
        args.output.write_text(json.dumps(dict(source_root=str(SOURCE), math=args.math,
                                              sort=args.sort, records=records), indent=2)+"\n")
        print(dataset, "prepared GPU ms", statistics.median(b["prepared_gpu_seconds"] for b in batches)*1000, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quality", "prepared"))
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
    (quality if args.mode == "quality" else prepared)(args)

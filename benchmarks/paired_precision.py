"""Alternate FP32/BF16 updates within one process to reduce clock/time-of-run bias."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch

from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat.backend import use_backend
from gsplat.training import MetalTrainer


def main(output):
    torch.set_num_threads(2)
    results = []
    with use_backend("metal"):
        for dataset, image, checkpoint in (
            ("kodak", "dataset/kodak/kodim01.png", "metal-precise-kodim01"),
            ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
        ):
            target = _load_image(Path(image))
            size = target.shape[-1], target.shape[-2]
            for kind in ("cholesky", "rs"):
                torch.manual_seed(1)
                config = dict(model=kind, points=30000, quantized=False)
                original = _model(config, size)
                if kind == "cholesky":
                    state, _ = _read_checkpoint(Path("runs/reproduction")/checkpoint/"step-1000.pth.tar")
                    original.load_state_dict(state)
                state = deepcopy(original.state_dict())
                values = {"fp32": [], "bf16": []}
                rounds = []
                for round_number in range(2):
                    trainers = {}
                    try:
                        for precision in values:
                            model = _model(config, size)
                            model.load_state_dict(state)
                            trainers[precision] = MetalTrainer(model, target, precision)
                        for _ in range(5):
                            for trainer in trainers.values():
                                trainer.step()
                        samples = {precision: [] for precision in values}
                        for step in range(60):
                            order = ("fp32", "bf16") if (step+round_number)%2 == 0 else ("bf16", "fp32")
                            for precision in order:
                                start = perf_counter()
                                trainers[precision].step()
                                samples[precision].append((perf_counter()-start)*1000)
                        rounds.append({p: statistics.median(v) for p, v in samples.items()})
                        for precision in values:
                            values[precision] += samples[precision]
                    finally:
                        for trainer in trainers.values():
                            trainer.close(sync=False)
                medians = {p: statistics.median(v) for p, v in values.items()}
                result = dict(dataset=dataset, model=kind, initial_state="trained1000" if kind == "cholesky" else "initial",
                              median_ms=medians, raw_ms=values, round_medians_ms=rounds,
                              bf16_speedup=medians["fp32"]/medians["bf16"])
                results.append(result)
                print(dataset, kind, medians, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/metal-training-paired-precision.json"))
    main(parser.parse_args().output)

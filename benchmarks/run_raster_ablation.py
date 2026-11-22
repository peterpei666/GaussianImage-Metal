"""Run sequential, counterbalanced Metal raster/math/sort ablations.

Archive the baseline with git archive before using --baseline-source. All GPU
jobs run serially; timing preheat is discarded before resetting initial state.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = (
    ("precise", "precise", "stable"), ("unordered", "precise", "unordered"),
    ("raster-fast", "raster-fast", "stable"), ("fast", "fast", "stable"),
    ("raster-fast-unordered", "raster-fast", "unordered"),
)
DATASETS = (
    ("kodak", "dataset/kodak/kodim01.png", "metal-precise-kodim01"),
    ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
)


def main(args):
    variants = [("baseline", "precise", "stable"), *VARIANTS]
    def job(name, math, sort, command, output):
        output.parent.mkdir(parents=True, exist_ok=True)
        source = args.baseline_source if name == "baseline" else ROOT
        env = dict(os.environ, GI_BENCH_SOURCE_ROOT=str(source), OMP_NUM_THREADS="2", VECLIB_MAXIMUM_THREADS="2")
        with output.with_suffix(".log").open("w") as log:
            subprocess.run([sys.executable, *map(str, command), "--output", str(output)], cwd=ROOT,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output, flush=True)
    if args.mode == "quality":
        for name, math, sort in variants:
            job(name, math, sort, [ROOT/"benchmarks/validate_metal_raster.py", "quality", "--math", math, "--sort", sort],
                args.output/"quality"/(name+".json"))
    elif args.mode == "prepared":
        for name, math, sort in VARIANTS:
            job(name, math, sort, [ROOT/"benchmarks/validate_metal_raster.py", "prepared", "--math", math, "--sort", sort],
                args.output/"prepared"/(name+".json"))
    else:
        for round in range(args.rounds):
            order = variants if round % 2 == 0 else list(reversed(variants))
            for dataset, image, checkpoint in DATASETS:
                for kind, state, phase in (("cholesky", "initial", "train"), ("cholesky", "trained1000", "train"),
                                           ("rs", "initial", "train"), ("cholesky", "trained1000", "render")):
                    for name, math, sort in order:
                        command = [ROOT/"benchmarks/benchmark.py", ROOT/image, "--backend", "metal", "--phase", phase,
                                   "--model", kind, "--preheat", "200", "--repeats", str(args.repeats),
                                   "--metal-math", math, "--metal-sort", sort]
                        if phase == "train":command += ["--training-engine", "gpu"]
                        if state == "trained1000":command += ["--checkpoint", ROOT/"runs/reproduction"/checkpoint/"step-1000.pth.tar"]
                        output = args.output/"timings"/f"r{round}-{dataset}-{kind}-{state}-{phase}-{name}.json"
                        job(name, math, sort, command, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("timings", "quality", "prepared"))
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"runs/performance/forward-backward")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=60)
    args = parser.parse_args()
    if min(args.rounds, args.repeats) < 1:parser.error("rounds and repeats must be positive")
    args.output = args.output.resolve()
    args.baseline_source = args.baseline_source.resolve()
    main(args)

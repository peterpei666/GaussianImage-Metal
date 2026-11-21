"""Run the reproducible profiling matrix sequentially, one isolated process per case."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
IMAGES = {
    "kodak": ROOT / "dataset/kodak/kodim01.png",
    "div2k": ROOT / "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png",
}
CHECKPOINTS = {
    "kodak": ROOT / "runs/reproduction/metal-precise-kodim01/step-1000.pth.tar",
    "div2k": ROOT / "runs/reproduction/metal-precise-0801x2/step-1000.pth.tar",
}


def environment_metadata():
    commands = {
        "gpu": ["system_profiler", "SPDisplaysDataType"],
        "cpu_and_memory": ["sysctl", "hw.model", "hw.ncpu", "hw.memsize"],
        "power": ["pmset", "-g", "batt"],
        "compiler": ["c++", "--version"],
        "git_commit": ["git", "rev-parse", "HEAD"],
        "git_changes": ["git", "status", "--short"],
    }
    metadata = {"recorded_utc": datetime.now(timezone.utc).isoformat()}
    for name, command in commands.items():
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        metadata[name] = result.stdout.strip()
        if result.returncode:
            metadata[name + "_error"] = result.stderr.strip()
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/performance/full")
    parser.add_argument("--backends", nargs="+", choices=("cpu", "metal"), default=("cpu", "metal"))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--operator-repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "environment.json").write_text(json.dumps(environment_metadata(), indent=2) + "\n")
    cases = []
    for dataset, image in IMAGES.items():
        for model, state in (
            ("cholesky", "initial"), ("cholesky", "trained1000"),
            ("rs", "initial"), ("3dgs", "initial"),
        ):
            for phase in ("train", "render"):
                for backend in args.backends:
                    name = f"{dataset}-{model}-{state}-{phase}-{backend}"
                    destination = args.output / (name + ".json")
                    command = [
                        sys.executable, str(ROOT / "benchmarks/benchmark.py"), str(image),
                        "--model", model, "--backend", backend, "--phase", phase,
                        "--points", "30000", "--threads", str(args.threads),
                        "--warmup", str(args.warmup), "--repeats", str(args.repeats),
                        "--operator-repeats", str(args.operator_repeats),
                        "--output", str(destination),
                    ]
                    if state == "trained1000":
                        command += ["--checkpoint", str(CHECKPOINTS[dataset])]
                    started = perf_counter()
                    print(f"[{len(cases) + 1}/{16 * len(args.backends)}] {name}", flush=True)
                    with destination.with_suffix(".log").open("w") as log:
                        completed = subprocess.run(
                            command, cwd=ROOT,
                            env={**os.environ, "OMP_NUM_THREADS": str(args.threads),
                                 "VECLIB_MAXIMUM_THREADS": str(args.threads)},
                            stdout=log, stderr=subprocess.STDOUT,
                        )
                    case = {
                        "name": name, "command": command, "returncode": completed.returncode,
                        "wall_seconds": perf_counter() - started, "result": str(destination),
                    }
                    cases.append(case)
                    (args.output / "manifest.json").write_text(json.dumps(cases, indent=2) + "\n")
                    if completed.returncode:
                        raise RuntimeError(f"{name} failed, see {destination.with_suffix('.log')}")
                    print(destination.with_suffix(".log").read_text().splitlines()[-1], flush=True)


if __name__ == "__main__":
    main()

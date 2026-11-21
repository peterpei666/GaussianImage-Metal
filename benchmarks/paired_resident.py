"""Alternate archived and current Metal runs to check timing variability."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    for round_number in range(2):
        versions = ("baseline", "resident") if round_number == 0 else ("resident", "baseline")
        for dataset, image, checkpoint in (
            ("kodak", "dataset/kodak/kodim01.png", "metal-precise-kodim01"),
            ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
        ):
            for phase in ("train", "render"):
                for version in versions:
                    name = f"{dataset}-{phase}-{version}-{round_number}"
                    script = (args.baseline_root if version == "baseline" else ROOT) / "benchmarks/benchmark.py"
                    result = args.output / (name + ".json")
                    command = [
                        sys.executable, str(script), str(ROOT / image), "--backend", "metal",
                        "--phase", phase, "--checkpoint",
                        str(ROOT / "runs/reproduction" / checkpoint / "step-1000.pth.tar"),
                        "--repeats", "30", "--operator-repeats", "1",
                        "--output", str(result.resolve()),
                    ]
                    with result.with_suffix(".log").open("w") as log:
                        subprocess.run(command, cwd=ROOT, check=True, stdout=log,
                                       stderr=subprocess.STDOUT,
                                       env={**os.environ, "OMP_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"})
                    print(name, json.loads(result.read_text())["baseline_ms"]["median"], flush=True)
                    cases.append({"name": name, "dataset": dataset, "phase": phase,
                                  "version": version, "round": round_number, "result": str(result.resolve())})
                    (args.output / "manifest.json").write_text(json.dumps(cases, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/resident-paired"))
    main(parser.parse_args())

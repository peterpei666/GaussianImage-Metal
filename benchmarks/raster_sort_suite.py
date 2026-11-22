"""Counterbalanced FP32-only comparison with the preceding full GPU trainer."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA = (
    ("kodak", "dataset/kodak/kodim01.png", "metal-precise-kodim01"),
    ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
)


def run(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as file:
        subprocess.run(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"})


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(baseline_commit="60bf689", benchmarks=[], quality=[])

    def save():
        (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")

    for repetition in range(2):
        versions = ("baseline", "optimized") if repetition == 0 else ("optimized", "baseline")
        for dataset, image, checkpoint in DATA:
            for model, state in (("cholesky", "initial"), ("cholesky", "trained1000"), ("rs", "initial")):
                for version in versions:
                    source = args.baseline_root if version == "baseline" else ROOT
                    name = f"{dataset}-{model}-{state}-{version}-{repetition}"
                    result = (args.output/"timings"/(name+".json")).resolve()
                    command = [sys.executable, str(source/"benchmarks/benchmark.py"), str(ROOT/image),
                               "--backend", "metal", "--phase", "train", "--training-engine", "gpu",
                               "--precision", "fp32", "--model", model, "--points", "30000", "--threads", "2",
                               "--repeats", "30", "--operator-repeats", "1", "--output", str(result)]
                    if state == "trained1000":
                        command += ["--checkpoint", str(ROOT/"runs/reproduction"/checkpoint/"step-1000.pth.tar")]
                    run(command, result.with_suffix(".log"))
                    record = json.loads(result.read_text())
                    print(name, f"{record['baseline_ms']['median']:.3f} ms", flush=True)
                    manifest["benchmarks"].append(dict(name=name, dataset=dataset, model=model, state=state,
                                                        version=version, round=repetition, result=str(result)))
                    save()

    for repetition in range(3):
        versions = ("baseline", "optimized") if repetition%2 == 0 else ("optimized", "baseline")
        for dataset, image, _ in DATA:
            for model in (("cholesky", "rs") if repetition == 0 else ("cholesky",)):
                for version in versions:
                    source = args.baseline_root if version == "baseline" else ROOT
                    name = f"{dataset}-{model}-{version}-{repetition}"
                    output = (args.output/"quality"/name).resolve()
                    command = [sys.executable, str(source/"gaussianimage.py"), "train", str(ROOT/image),
                               "--backend", "metal", "--metal-training", "gpu", "--precision", "fp32",
                               "--model", model, "--points", "30000", "--iterations", "1000", "--seed", "1",
                               "-o", str(output)]
                    run(command, output.with_suffix(".log"))
                    metrics = json.loads((output/"metrics.json").read_text())
                    print(name, f"PSNR {metrics['psnr']:.6f}", flush=True)
                    manifest["quality"].append(dict(name=name, dataset=dataset, model=model, version=version,
                                                    repetition=repetition, output=str(output)))
                    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/raster-sort"))
    main(parser.parse_args())

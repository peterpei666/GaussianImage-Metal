"""Counterbalance Metal autograd/FP32/BF16 timings and repeat 1,000-step quality runs."""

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


def run(command, log, cwd):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as file:
        subprocess.run(command, cwd=cwd, stdout=file, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, "OMP_NUM_THREADS": "2", "VECLIB_MAXIMUM_THREADS": "2"})


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"baseline_commit": "e5f80c3", "benchmarks": [], "quality": []}

    def save():
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    versions = ("autograd", "fp32", "bf16")
    for round_number in range(2):
        order = versions if round_number == 0 else tuple(reversed(versions))
        for dataset, image, checkpoint in DATA:
            for model, state in (("cholesky", "initial"), ("cholesky", "trained1000"), ("rs", "initial")):
                for version in order:
                    name = f"{dataset}-{model}-{state}-{version}-{round_number}"
                    result = (args.output / "timings" / (name + ".json")).resolve()
                    script = (args.baseline_root if version == "autograd" else ROOT) / "benchmarks/benchmark.py"
                    command = [sys.executable, str(script), str(ROOT/image), "--backend", "metal",
                               "--phase", "train", "--model", model, "--points", "30000", "--threads", "2",
                               "--repeats", "30", "--operator-repeats", "1", "--output", str(result)]
                    if state == "trained1000":
                        command += ["--checkpoint", str(ROOT / "runs/reproduction" / checkpoint / "step-1000.pth.tar")]
                    if version != "autograd":
                        command += ["--training-engine", "gpu", "--precision", version]
                    run(command, result.with_suffix(".log"), ROOT)
                    record = json.loads(result.read_text())
                    print(name, f"{record['baseline_ms']['median']:.3f} ms", flush=True)
                    manifest["benchmarks"].append(dict(name=name, dataset=dataset, model=model,
                                                       state=state, version=version, round=round_number,
                                                       result=str(result)))
                    save()

    for repetition in range(3):
        order = versions[repetition:] + versions[:repetition]
        for dataset, image, _ in DATA:
            for model in (("cholesky", "rs") if repetition == 0 else ("cholesky",)):
                for version in order:
                    name = f"{dataset}-{model}-{version}-{repetition}"
                    output = (args.output / "quality" / name).resolve()
                    script = (args.baseline_root if version == "autograd" else ROOT) / "gaussianimage.py"
                    command = [sys.executable, str(script), "train", str(ROOT/image), "--backend", "metal",
                               "--model", model, "--points", "30000", "--iterations", "1000", "--seed", "1",
                               "-o", str(output)]
                    if version != "autograd":
                        command += ["--metal-training", "gpu", "--precision", version]
                    run(command, output.with_suffix(".log"), ROOT)
                    metrics = json.loads((output/"metrics.json").read_text())
                    print(name, f"PSNR {metrics['psnr']:.6f}", flush=True)
                    manifest["quality"].append(dict(name=name, dataset=dataset, model=model, version=version,
                                                    repetition=repetition, output=str(output)))
                    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/metal-training-safe"))
    main(parser.parse_args())

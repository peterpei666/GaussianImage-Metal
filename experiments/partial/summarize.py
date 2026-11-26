"""Combine the paper-quality runs and kernel comparisons recorded locally."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import torch


base = Path(__file__).resolve().parent
dataset = base.parent.parent / "dataset"
reference = {
    "url": "https://arxiv.org/html/2403.08551v5",
    "setup": "Table 5, Cholesky with +0.5 scale, 30000 Gaussians, 50000 Adan steps",
    "kodak_dataset_mean": {"psnr": 38.57, "ms_ssim": 0.9961},
    "div2k_bicubic_x2_dataset_mean": {"psnr": 34.51, "ms_ssim": 0.9924},
}
datasets = {
    "kodak": "kodak",
    "div2k_hr": "DIV2K_valid_HR",
    "div2k_bicubic_x2": "DIV2K_valid_LR_bicubic/X2",
}


def json_or_none(path):
    if path.exists():
        return json.loads(path.read_text())
    return None


def trajectory(name):
    return json_or_none(base / name / "metrics.json") or []


def comparison(name):
    return [json_or_none(path) for path in sorted(
        (base / name).glob("compare-*.json"),
        key=lambda path: int(path.stem.split("-")[-1]),
    )]


pairs = []
for image in ("kodim01", "0801x2"):
    cpu = trajectory(f"cpu-{image}")
    metal = [row for row in trajectory(f"metal-precise-{image}") if row["step"] <= 1000]
    matched = {}
    for cpu_step in cpu:
        for metal_step in metal:
            if cpu_step["step"] == metal_step["step"]:
                matched[str(cpu_step["step"])] = abs(cpu_step["psnr"] - metal_step["psnr"])
    pairs.append({
        "image": image, "metal": metal, "cpu": cpu, "independent_fit_gap_db": matched,
        "same_weights": comparison(f"metal-precise-{image}"),
    })

report = {
    "reference": reference,
    "protocol": {
        "image_selection": "First image by numeric basename in each benchmark dataset",
        "points": 30000, "comparison_steps": 1000, "seed": 1, "initial_lr": 0.001,
        "lr_decay": {"every_steps": 20000, "factor": 0.5},
        "optimizer": "Adan", "model": "Cholesky", "distortion": "RGB MSE",
    },
    "environment": {
        "machine": platform.machine(), "macos": platform.mac_ver()[0], "torch": torch.__version__,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    },
    "data": {
        name: {"directory": str(dataset / directory), "png_count": len(list((dataset / directory).glob("*.png")))}
        for name, directory in datasets.items()
    },
    "official_div2k_archive_sha256": "60eed9875c697df51204aa579e2a699e1d5215095788a097ff54dd17e2664d57",
    "unquantized": pairs,

}
for source in ("gsplat/native/platform.inc", "gsplat/native/projection.inc", "gsplat/native/raster.inc"):
    report["environment"].setdefault("source_sha256", {})[source] = hashlib.sha256(
        (base.parent.parent / source).read_bytes()
    ).hexdigest()
(base / "results.json").write_text(json.dumps(report, indent=2) + "\n")
for pair in pairs:
    print(pair["image"], "Metal", pair["metal"][-1:] or None, "CPU", pair["cpu"][-1:] or None)


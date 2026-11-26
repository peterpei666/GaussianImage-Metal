"""Summarize raw deep_profile workers without mixing diagnostic/ordinary times."""
import argparse
import csv
import json
from pathlib import Path
import statistics

from deep_profile import summary, block_ci


def build(directory):
    cases = []
    for path in sorted(directory.glob("*-*.json")):
        d = json.loads(path.read_text())
        if "blocks" not in d: continue
        modes = {}
        for mode in ("plain", "passes", "counters", "split"):
            blocks = [b for b in d["blocks"] if b["mode"] == mode]
            raw = [r for b in blocks for r in b["raw"]]
            modes[mode] = {
                "summary": {k: summary([r[k] for r in raw]) for k in raw[0] if k != "stages_seconds"},
                "stages": {k: summary([r["stages_seconds"].get(k, 0) for r in raw])
                           for k in sorted({k for r in raw for k in r["stages_seconds"]})},
                "round_median_wall_seconds": [b["summary"]["wall_seconds"]["median"] for b in blocks],
                "wall_median_block_bootstrap_ci95": block_ci([r["wall_seconds"] for r in raw]),
                "thermal_before_after": [[b["before"]["thermal_state"], b["after"]["thermal_state"]] for b in blocks],
            }
        replay = []
        for r in d.get("replays", []):
            replay.append({k:v for k,v in r.items() if k != "raw"} | {
                "gpu_seconds_per_replay": summary([x["gpu_seconds"]/r["batch"] for x in r["raw"]]),
                "stages_seconds_per_replay": {k:summary([x["stages_seconds"].get(k, 0)/r["batch"] for x in r["raw"]])
                    for k in sorted({k for x in r["raw"] for k in x["stages_seconds"]})},
            })
        cases.append(dict(name=path.stem, raw_file=str(path), modes=modes, replays=replay,
            geometry=d.get("geometry"), state_sha256=d["state_sha256"],
            native_source_sha256=d.get("native_source_sha256"), width=d["width"], height=d["height"],
            phase=d["phase"], device=d["blocks"][0]["before"]))
    return cases


def main(args):
    cases = build(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(cases, indent=2)+"\n")
    with args.output.with_suffix(".csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "mode", "metric", "count", "mean", "median", "p95", "p99", "min", "max"])
        for case in cases:
            for mode, data in case["modes"].items():
                for metric, values in (data["summary"] | {"stage."+k:v for k,v in data["stages"].items()}).items():
                    writer.writerow([case["name"], mode, metric, *[values[k] for k in
                        ("count", "mean", "median", "p95", "p99", "min", "max")]])
    lines = ["# Metal 深度性能测量数据", "", "单位：ms；普通延迟与诊断计时分别列出。", "",
             "| 场景 | 普通 median | p95 | p99 | GPU median | 三轮普通 median |", "|---|---:|---:|---:|---:|---|"]
    for case in cases:
        data = case["modes"]["plain"]
        s = data["summary"]
        values = [s["wall_seconds"][k]*1000 for k in ("median", "p95", "p99")]
        lines.append(f"| {case['name']} | " + " | ".join(f"{x:.4f}" for x in values) +
            f" | {s['gpu_seconds']['median']*1000:.4f} | " +
            ", ".join(f"{x*1000:.4f}" for x in data["round_median_wall_seconds"])+" |")
    lines += ["", "## 训练的单提交 GPU pass 计时", "",
              "| 场景 | 阶段 | median | p95 |", "|---|---|---:|---:|"]
    for case in cases:
        if case["phase"] != "train": continue
        for name, s in sorted(case["modes"]["counters"]["stages"].items(), key=lambda x:-x[1]["median"]):
            lines.append(f"| {case['name']} | {name} | {s['median']*1000:.5f} | {s['p95']*1000:.5f} |")
    args.output.with_suffix(".md").write_text("\n".join(lines)+"\n")
    print(f"Wrote {len(cases)} cases to {args.output}.[json,csv,md]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/performance/deep-profile/clean"))
    parser.add_argument("--output", type=Path, default=Path("reports/metal-deep-profile-data"))
    main(parser.parse_args())

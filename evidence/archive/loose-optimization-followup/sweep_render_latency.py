"""Short serial latency census over every stored 50K checkpoint."""
import json
from pathlib import Path
from statistics import fmean, median
import sys
from time import perf_counter

from benchmark import REPO, modules, load_case


def main(root, output):
    torch, image, model, checkpoint, backend, _ = modules(root)
    scenes = json.loads((REPO / "reports/paper-full-run-analysis.json").read_text())["rows"]
    out = []
    with backend.use_backend("metal"), backend.use_metal_options(wait_mode="blocking"), torch.no_grad():
        for row in scenes:
            case = (row["dataset"], row["model"], Path(row["image"]).stem)
            make, _ = load_case(case, image, model, checkpoint,
                                size=(row["width"], row["height"]), target=False)
            instance = make().eval()
            for _ in range(12):
                instance()
            samples = []
            for _ in range(100):
                start = perf_counter()
                frame = instance()["render"]
                samples.append((perf_counter() - start) * 1e6)
            out.append(dict(case=case, median_us=median(samples), mean_us=fmean(samples),
                            p95_us=sorted(samples)[94]))
    Path(output).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

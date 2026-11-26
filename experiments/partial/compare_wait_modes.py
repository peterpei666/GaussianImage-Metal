import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter, process_time

from benchmark import CASES, modules, load_case


def main(root, output):
    torch, load_image, model, read_checkpoint, backend, _ = modules(root)
    rows = []
    with backend.use_backend("metal"), torch.no_grad():
        for case in CASES:
            make, _ = load_case(case, load_image, model, read_checkpoint)
            instance = make().eval()
            results = {}
            for mode in ("blocking", "spin", "spin", "blocking", "spin", "blocking"):
                with backend.use_metal_options(wait_mode=mode):
                    for _ in range(15):
                        instance()
                    start_cpu = process_time()
                    samples = []
                    for _ in range(120):
                        start = perf_counter()
                        frame = instance()["render"]
                        samples.append((perf_counter() - start) * 1e6)
                    cpu = (process_time() - start_cpu) * 1e6 / 120
                results.setdefault(mode, []).append(dict(cpu_us=cpu, wall_us=samples))
            rows.append(dict(case=case, modes=results, median_us={
                mode: median(sample for block in entries for sample in block["wall_us"])
                for mode, entries in results.items()
            }))
    Path(output).write_text(json.dumps(rows) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Profile compute and native-blend paths in separate processes."""
import json
import os
from pathlib import Path
from statistics import median
import sys

from benchmark import CASES, load_case, modules


def main(root, output, native):
    torch, load_image, model, read_checkpoint, backend, _ = modules(root)
    names = {
        "resident_stage.raster_backward_partials": "native_vertex",
        "resident_stage.raster_backward_reduce": "native_fragment",
        "resident_stage.raster_forward": "texture_to_nchw",
    }
    rows = []
    with backend.use_backend("metal"), backend.use_metal_options(wait_mode="blocking"), torch.no_grad():
        for case in CASES:
            build, _ = load_case(case, load_image, model, read_checkpoint)
            instance = build().eval()
            for _ in range(40):
                instance()
            passes = {}
            for mode in ("production", "counters"):
                os.environ["GSPLAT_METAL_PROFILE_MODE"] = mode
                durations = {}
                with backend.profile_kernels(lambda event: durations.setdefault(event["name"], []).append(
                        event["gpu_seconds"] * 1e6)):
                    for _ in range(24):
                        instance()
                passes[mode] = {(names.get(name, name) if native else name): median(values)
                                for name, values in durations.items()}
            rows.append(dict(case=case, gpu_median_us=passes))
    Path(output).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] == "native")

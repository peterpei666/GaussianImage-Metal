"""Paired Metal benchmarks for the isolated optimization branches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys
from time import perf_counter

ARTIFACT = Path(__file__).resolve().parent
REPO = ARTIFACT.parents[2]
CORPUS = REPO / "runs/paper-tables3-5-30k-isolated"
CASES = [(d, m, i) for d, i in (("kodak", "kodim01"), ("div2k", "0801x2"))
         for m in ("cholesky", "rs")]


def modules(root):
    sys.path.insert(0, root)
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint
    from gsplat import backend
    from gsplat.training import MetalTrainer
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch, _load_image, _model, _read_checkpoint, backend, MetalTrainer


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def load_case(case, load_image, model, read_checkpoint, size=None, target=True):
    dataset, kind, image = case
    state, config = read_checkpoint(CORPUS / dataset / kind / image / "gaussian_model.pth.tar")
    if size is None or target:
        folder = "kodak" if dataset == "kodak" else "DIV2K_valid_LR_bicubic/X2"
        pixels = load_image(REPO / "dataset" / folder / (image + ".png"))
        size = (pixels.shape[3], pixels.shape[2])
    else:
        pixels = None

    def new_model():
        current = model(config, size)
        current.load_state_dict(state)
        return current

    return new_model, pixels


def worker(root, mode, batch, dataset, kind, image):
    torch, load_image, model, read_checkpoint, backend, trainer_type = modules(root)
    new_model, target = load_case((dataset, kind, image), load_image, model, read_checkpoint)

    def do_steps(trainer):
        if batch > 1 and hasattr(trainer, "step_many"):
            return trainer.step_many(batch)
        return [trainer.step() for _ in range(batch)]

    with backend.use_backend("metal"), torch.no_grad():
        if mode == "forward":
            instance = new_model().eval()
            frame = instance()["render"]
            fingerprint = [digest(t) for t in (frame, instance.xys, instance.radii)]
            for _ in range(40):
                instance()
        else:
            with trainer_type(new_model(), target) as trainer:
                for _ in range(32//batch):
                    do_steps(trainer)
                fingerprint = {k: digest(v) for k, v in trainer.snapshot(gradients=True).items()}
        print(json.dumps(fingerprint), flush=True)
        for count_text in sys.stdin:
            samples = []
            count = int(count_text)
            if mode == "forward":
                for _ in range(count):
                    start = perf_counter()
                    frame = instance()["render"]
                    samples.append(perf_counter() - start)
            else:
                with trainer_type(new_model(), target) as trainer:
                    for _ in range(24//batch):
                        do_steps(trainer)
                    for _ in range(count//batch):
                        start = perf_counter()
                        do_steps(trainer)
                        samples.append((perf_counter() - start)/batch)
            print(json.dumps(samples), flush=True)


def compare(base, candidate, mode, batch, output):
    rows = []
    for case in CASES:
        command = [sys.executable, __file__, "worker"]
        workers = []
        try:
            for root in (base, candidate):
                process = subprocess.Popen(
                    [*command, root, mode, str(batch), *case],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
                workers.append(process)
            checks = [json.loads(p.stdout.readline()) for p in workers]
            if checks[0] != checks[1]:
                raise ValueError(f"{case}: baseline output and candidate differ")
            runs = [[], []]
            for index in (0, 1, 1, 0, 1, 0, 0, 1):
                p = workers[index]
                p.stdin.write("120\n")
                p.stdin.flush()
                runs[index].append(json.loads(p.stdout.readline()))
            values = [sorted(v for block in blocks for v in block) for blocks in runs]
            row = dict(case=case, median_us=[median(v)*1e6 for v in values],
                       mean_us=[mean(v)*1e6 for v in values],
                       p95_us=[v[int(.95*(len(v)-1))]*1e6 for v in values],
                       checksums=checks[0], seconds=runs)
            rows.append(row)
            print(case[:2], [round(v, 1) for v in row["median_us"]], flush=True)
        finally:
            for p in workers:
                p.stdin.close()
            for p in workers:
                p.wait()
        Path(output).write_text(json.dumps(rows) + "\n")


def sweep(root, mode, output):
    torch, load_image, model, read_checkpoint, backend, trainer_type = modules(root)
    scenes = json.loads((REPO / "reports/paper-full-run-analysis.json").read_text())["rows"]
    records = {}
    os.environ["GSPLAT_METAL_PROFILE_MODE"] = "production"
    with backend.use_backend("metal"), torch.no_grad():
        for row in scenes:
            case = (row["dataset"], row["model"], row["image"].rsplit(".", 1)[0])
            new_model, target = load_case(case, load_image, model, read_checkpoint,
                                          (row["width"], row["height"]), mode == "training")
            instance = new_model().eval()
            if mode == "forward":
                image = instance()["render"]
                result = dict(checksums=[digest(t) for t in (image, instance.xys, instance.radii)])
            else:
                events = []
                with trainer_type(instance, target) as trainer:
                    trainer.step()
                    with backend.profile_kernels(events.append):
                        for _ in range(10):
                            trainer.step()
                    checks = {k: digest(v) for k, v in trainer.snapshot(gradients=True).items()}
                result = dict(checksums=checks, retries=sum(e["capacity_retries"] for e in events),
                              buffers=max(e["buffer_bytes"] for e in events))
            records[row["result_file"]] = result
    Path(output).write_text(json.dumps(records, indent=2) + "\n")
    print(len(records), "scenes", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        _, _, root, mode, batch, dataset, kind, image = sys.argv
        worker(root, mode, int(batch), dataset, kind, image)
    elif sys.argv[1] == "sweep":
        sweep(*sys.argv[2:])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("base")
        parser.add_argument("candidate")
        parser.add_argument("mode", choices=("forward", "training"))
        parser.add_argument("output")
        parser.add_argument("--batch", type=int, choices=(1, 4, 8), default=1)
        args = parser.parse_args()
        compare(args.base, args.candidate, args.mode, args.batch, args.output)

"""Native-resolution large-camera-image encoding, checkpoints and rendering."""
import argparse
import ctypes as c
import csv
import gc
import json
import math
from pathlib import Path
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import threading
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.paper_full_suite import fingerprint, runtime, save, sha256, memory
from benchmarks.large_image_metrics import full_resolution_metrics

# All modes keep FP32 master weights and all source pixels.
MODES = {
    "current": dict(math_mode="precise", sorting="stable", training_exp="precise"),
    "fast-exp": dict(math_mode="precise", sorting="stable", training_exp="fast"),
    "unordered": dict(math_mode="precise", sorting="unordered", training_exp="precise"),
    "raster-fast": dict(math_mode="raster-fast", sorting="stable", training_exp="precise"),
    "full-fast": dict(math_mode="fast", sorting="stable", training_exp="precise"),
    "fast-unordered": dict(math_mode="fast", sorting="unordered", training_exp="precise"),
    "bf16": dict(math_mode="precise", sorting="stable", training_exp="precise"),
}
PAPER_PATHS = {"fast-exp": "training-fast-exp", "raster-fast": "raster-fast",
               "full-fast": "full-fast", "fast-unordered": "full-fast-unordered", "bf16": "bf16",
               "unordered": "unordered-training"}


def precision(mode):
    return "bf16" if mode == "bf16" else "fp32"


def validated_modes(products, kind):
    """Require completed 50K quality comparisons before auto-enabling experimental math."""
    allowed = {"current"}
    if products is None:
        return allowed
    manifest = products/"products_manifest.json"
    if not manifest.exists() or json.loads(manifest.read_text())["iterations"] != 50000:
        return allowed
    baseline_path = products/"paths/current/summary.json"
    if not baseline_path.exists():
        return allowed
    baseline = json.loads(baseline_path.read_text())
    if not baseline["complete"]:
        return allowed
    for mode, path in PAPER_PATHS.items():
        source = products/"paths"/path/"summary.json"
        if not source.exists():
            continue
        data = json.loads(source.read_text())
        names = [name for name in baseline["groups"] if name.endswith("/"+kind)]
        if data["complete"] and len(names) == 2 and all(
            name in data["groups"] and
            data["groups"][name]["mean_psnr"] >= baseline["groups"][name]["mean_psnr"]-.05 and
            data["groups"][name]["mean_ms_ssim"] >= baseline["groups"][name]["mean_ms_ssim"]-.0002
            for name in names):
            allowed.add(mode)
    return allowed


class TaskInfo(c.Structure):
    _fields_ = [("virtual", c.c_uint64), ("resident", c.c_uint64), ("resident_max", c.c_uint64),
                ("user", c.c_int32*2), ("system", c.c_int32*2),
                ("policy", c.c_int32), ("suspended", c.c_int32)]


def rss_reader():
    if sys.platform != "darwin":
        return lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    lib = c.CDLL("/usr/lib/libSystem.B.dylib")
    lib.mach_task_self.restype = c.c_uint
    task = lib.mach_task_self()

    def read():
        info = TaskInfo()
        count = c.c_uint(c.sizeof(info)//4)
        status = lib.task_info(task, 20, c.byref(info), c.byref(count))
        if status:
            raise RuntimeError(f"task_info failed with {status}")
        return info.resident
    return read


class PeakRSS:
    def __enter__(self):
        self.read = rss_reader()
        self.peak = self.read()
        self.stop = threading.Event()

        def sample():
            while not self.stop.wait(.1):
                self.peak = max(self.peak, self.read())
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.peak = max(self.peak, self.read())


def inventory(directory):
    from PIL import Image
    from gaussianimage import _images
    rows = []
    for path in _images(directory):
        with Image.open(path) as image:
            width, height = image.size
            if image.getexif().get(274, 1) in (5, 6, 7, 8):
                width, height = height, width
        rows.append(dict(path=str(path.resolve()), name=path.stem, width=width, height=height,
                         pixels=width*height, sha256=sha256(path)))
    return rows


def atomic_torch_save(torch, value, path):
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory)/path.name
        torch.save(value, temp)
        temp.replace(path)


def save_png(image, path):
    from PIL import Image
    import numpy as np
    import torch
    # One byte image, filled stripe by stripe, avoids several full FP32 copies.
    _, _, height, width = image.shape
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    for start in range(0, height, 128):
        stripe = image[0, :, start:start+128].permute(1, 2, 0)
        pixels[start:start+128] = (stripe.clamp(0, 1)*255).to(dtype=torch.uint8).numpy()
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temp = Path(directory)/path.name
        Image.fromarray(pixels).save(temp, format="PNG", compress_level=1)
        temp.replace(path)


def render_timing(model, repeats, batch_frames):
    import torch
    from gsplat.rendering import MetalRenderer
    with torch.no_grad():
        model()
        started = perf_counter()
        for _ in range(repeats):
            image = model()["render"]
        seconds = (perf_counter()-started)/repeats
        del image
        result = dict(sync_seconds_per_frame=seconds, sync_fps=1/seconds, frames=repeats,
                      output="completed full-resolution CPU RGB tensor")
        with MetalRenderer(model) as renderer:
            try:
                values = [renderer.benchmark_full(batch_frames) for _ in range(3)]
                wall = statistics.median(v["full_batch_seconds_per_frame"] for v in values)
                gpu = statistics.median(v["full_gpu_seconds"] for v in values)
                result["full_gpu_batch"] = dict(frames=batch_frames, wall_seconds_per_frame=wall,
                    wall_fps=1/wall, gpu_seconds_per_frame=gpu, gpu_fps=1/gpu,
                    dense_sort_replay=values[0].get("dense_sort_replay", False),
                    output="GPU buffer reused; only final image retained")
            except RuntimeError as error:
                if not any(message in str(error) for message in ("non-dense", "tile capacity")):
                    raise
                result["full_gpu_batch_unavailable"] = str(error)
    return result


def initialize(torch):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1)
    random.seed(1)


def run_probe(args):
    import torch
    from tqdm import tqdm
    from gaussianimage import _model, _load_image
    from gsplat import backend
    from gsplat.training import MetalTrainer
    initialize(torch)
    target = _load_image(args.image).contiguous()
    height, width = target.shape[-2:]
    rows = []
    with backend.use_backend("metal"), tqdm(total=2*len(MODES)*(16+3*args.probe_block),
            desc="Tune encoding",unit="step",mininterval=.5,dynamic_ncols=True) as progress:
        for kind in ("cholesky", "rs"):
            for mode, options in MODES.items():
                progress.set_description(f"Tune {kind}/{mode} {args.points:,}")
                torch.manual_seed(1)
                model = _model(dict(model=kind, points=args.points, quantized=False), (width, height))
                with backend.use_metal_options(**options), PeakRSS() as peak:
                    with MetalTrainer(model, target,precision=precision(mode)) as trainer:
                        trainer.step_many(16)
                        progress.update(16)
                        times = []
                        for _ in range(3):
                            start = perf_counter()
                            trainer.step_many(args.probe_block)
                            times.append((perf_counter()-start)/args.probe_block)
                            progress.update(args.probe_block)
                        trainer.sync(optimizer=False)
                        with torch.no_grad():
                            image = model()["render"]
                            error = 0.
                            for start in range(0, height, 128):
                                d = image[:, :, start:start+128]-target[:, :, start:start+128]
                                error += d.square().sum(dtype=torch.float64).item()
                            psnr = -10*math.log10(error/image.numel())
                            del image
                        measured_memory = memory()
                rows.append(dict(model=kind, mode=mode, precision=precision(mode),points=args.points, psnr=psnr,
                    seconds_per_step=statistics.median(times), samples=times,
                    rss_peak_sampled_bytes=peak.peak, memory=measured_memory))
                tqdm.write(f"{kind}/{mode}: {rows[-1]['seconds_per_step']*1000:.3f} ms/step, PSNR {psnr:.5f}")
                del model
                gc.collect()
        # Pick modes with short-run PSNR within 0.01 dB of their same-model baseline.
        candidates = []
        for row in rows:
            base = next(r for r in rows if r["model"] == row["model"] and r["mode"] == "current")
            row["psnr_delta_vs_same_model"] = row["psnr"]-base["psnr"]
            row["long_run_quality_validated"] = row["mode"] in validated_modes(args.validated_products,row["model"])
            matches = (args.model == "auto" or row["model"] == args.model) and (args.mode == "auto" or row["mode"] == args.mode)
            acceptable = args.mode != "auto" or (row["long_run_quality_validated"] and row["psnr_delta_vs_same_model"] >= -.01)
            if matches and acceptable and math.isfinite(row["psnr"]):
                candidates.append(row)
        selected = min(candidates, key=lambda r: r["seconds_per_step"])
        save(args.output, dict(image=str(Path(args.image).resolve()), size=[width,height], resized=False,
             points=args.points, rows=rows, selected=dict(model=selected["model"],mode=selected["mode"]),
             selection_basis=f"Fastest eligible median of 3x{args.probe_block} steps after 16 warmup. "
                 "Same-model short-run PSNR loss <=0.01 dB. Experimental math requires completed "
                 "50K Kodak+DIV2K comparisons within 0.05 dB / 0.0002 MS-SSIM of current for both datasets. "
                 "Without those comparisons, auto selects the faster current FP32 model.",
             code_sha256=fingerprint(),runtime=runtime()))


def worker(args):
    import torch
    from tqdm import tqdm
    from gaussianimage import _load_image, _model, _read_checkpoint, _save_checkpoint
    from gsplat import backend
    from gsplat.training import MetalTrainer
    initialize(torch)
    target = _load_image(args.image).contiguous()
    height, width = target.shape[-2:]
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(model=args.model, points=args.points, size=[width,height], quantized=False,
        iterations=args.iterations, checkpoint_every=args.every, seed=1,
        training_precision=precision(args.mode), training_batch=16, source_pixels=width*height, resized=False,
        encoding="GPU-resident L2+Adan fit", options=MODES[args.mode],
        inference_exp="fast", inference_sort="unordered",
        measurement=dict(render_repeats=args.render_repeats,render_batch=args.render_batch,
                         metric_threads=args.metric_threads,stripe_rows=args.stripe_rows))
    identity = dict(config=config, image_sha256=sha256(Path(args.image)),
                    code_sha256=fingerprint(),runtime=runtime())
    manifest = folder/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Big-image manifest changed; choose a new output directory")
    save(manifest, identity)
    records = sorted(folder.glob("step_*/metrics.json"),key=lambda p: int(p.parent.name.split('_')[1]))
    start_step = 0
    elapsed_training = 0.
    model = _model(config,(width,height))
    if records:
        latest = json.loads(records[-1].read_text())
        state_path = records[-1].parent/"resume.pt"
        for path in records:
            record = json.loads(path.read_text())
            for filename,key in (("gaussian_model.pth.tar","checkpoint_sha256"),
                                 ("reconstruction.png","png_sha256")):
                if not (path.parent/filename).exists() or sha256(path.parent/filename) != record[key]:
                    raise ValueError(f"Saved {filename} is missing or was modified")
        state, _ = _read_checkpoint(records[-1].parent/"gaussian_model.pth.tar")
        if sha256(records[-1].parent/"gaussian_model.pth.tar") != latest["checkpoint_sha256"]:
            raise ValueError("Saved model checkpoint was modified")
        if latest["step"] == args.iterations:
            print(f"Already complete: {Path(args.image).name} {args.points:,}",flush=True)
            return
        if sha256(state_path) != latest["resume_sha256"]:
            raise ValueError("Resume state was modified")
        model.load_state_dict(state)
        continuation = torch.load(state_path,map_location="cpu",weights_only=True)
        model.optimizer.load_state_dict(continuation["optimizer"])
        model.scheduler.load_state_dict(continuation["scheduler"])
        start_step, elapsed_training = latest["step"], latest["training_seconds_cumulative"]
    with backend.use_backend("metal"), backend.use_metal_options(**MODES[args.mode]):
        memory(True)
        with PeakRSS() as initialization_peak:
            started = perf_counter()
            trainer = MetalTrainer(model,target,precision=precision(args.mode))
            initialization_seconds = perf_counter()-started
        save(folder/"initialization.json",dict(seconds=initialization_seconds,
             rss_sampled_peak_bytes=initialization_peak.peak,memory=memory(),resumed_from_step=start_step))
        label = f"Encode {getattr(args,'case_index',1)}/{getattr(args,'case_total',1)} {Path(args.image).name} {args.points:,}"
        with trainer, tqdm(total=args.iterations,initial=start_step,desc=label,unit="step",
                           mininterval=.5,dynamic_ncols=True) as progress:
            if trainer.steps != start_step:
                raise ValueError("Resume optimizer step mismatch")
            while trainer.steps < args.iterations:
                interval_started = perf_counter()
                stop = min(((trainer.steps//args.every)+1)*args.every,args.iterations)
                first = trainer.steps
                with PeakRSS() as train_peak:
                    started = perf_counter()
                    while trainer.steps < stop:
                        count = min(16,stop-trainer.steps)
                        results = trainer.step_many(count)
                        progress.update(count)
                        if trainer.steps % 256 < 16:
                            progress.set_postfix(stage="encode",PSNR=f"{results[-1][1]:.3f}",refresh=False)
                    block_seconds = perf_counter()-started
                    train_memory = memory()
                elapsed_training += block_seconds
                progress.set_postfix(stage=f"save@{stop}",refresh=True)
                started = perf_counter()
                trainer.sync()
                sync_seconds = perf_counter()-started
                checkpoint = folder/f"step_{stop:05d}"
                checkpoint.mkdir(exist_ok=True)
                started = perf_counter()
                _save_checkpoint(checkpoint/"gaussian_model.pth.tar",config,model)
                atomic_torch_save(torch,dict(optimizer=model.optimizer.state_dict(),
                    scheduler=model.scheduler.state_dict()),checkpoint/"resume.pt")
                state_save_seconds = perf_counter()-started
                with PeakRSS() as evaluation_peak, torch.no_grad():
                    started = perf_counter()
                    model.eval()
                    image = model()["render"]
                    render_seconds = perf_counter()-started
                    torch.set_num_threads(args.metric_threads)
                    progress.set_postfix(stage=f"quality@{stop}",refresh=True)
                    started = perf_counter()
                    quality = full_resolution_metrics(image,target,args.stripe_rows)
                    metric_seconds = perf_counter()-started
                    torch.set_num_threads(1)
                    started = perf_counter()
                    save_png(image,checkpoint/"reconstruction.png")
                    png_seconds = perf_counter()-started
                    del image
                    progress.set_postfix(stage=f"render FPS@{stop}",refresh=True)
                    started = perf_counter()
                    rendering = render_timing(model,args.render_repeats,args.render_batch)
                    render_benchmark_seconds = perf_counter()-started
                    evaluation_memory = memory()
                record = dict(step=stop, first_step=first+1, steps=stop-first,
                    width=width,height=height,pixels=width*height,resized=False,
                    **quality,training_block_seconds=block_seconds,
                    training_seconds_cumulative=elapsed_training, seconds_per_step=block_seconds/(stop-first),
                    export_seconds=sync_seconds,state_save_seconds=state_save_seconds,
                    first_render_seconds=render_seconds,metrics_seconds=metric_seconds,png_seconds=png_seconds,
                    render_benchmark_seconds=render_benchmark_seconds,rendering=rendering,
                    training_memory=train_memory,evaluation_memory=evaluation_memory,
                    training_rss_sampled_peak_bytes=train_peak.peak,
                    evaluation_rss_sampled_peak_bytes=evaluation_peak.peak,
                    checkpoint_sha256=sha256(checkpoint/"gaussian_model.pth.tar"),
                    resume_sha256=sha256(checkpoint/"resume.pt"),
                    png_sha256=sha256(checkpoint/"reconstruction.png"))
                record["checkpoint_interval_wall_seconds"] = perf_counter()-interval_started
                save(checkpoint/"metrics.json",record)
                # Commit the new checkpoint before retiring the preceding optimizer.
                for old in folder.glob("step_*/resume.pt"):
                    if old.parent != checkpoint:
                        old.unlink()
                tqdm.write(f"{Path(args.image).name} {args.points} {stop}/{args.iterations} "
                      f"PSNR={quality['psnr']} MS-SSIM={quality['ms_ssim']} "
                      f"step={record['seconds_per_step']*1000:.2f} ms")
                collect(folder.parent.parent, args.iterations,args.every)


def collect(output, iterations, every):
    records = []
    for path in sorted(output.glob("*/*/step_*/metrics.json")):
        row = json.loads(path.read_text())
        row.update(image=path.parents[2].name,points=int(path.parents[1].name),
                   checkpoint=str(path.parent.relative_to(output)))
        records.append(row)
    save(output/"summary.json",dict(iterations=iterations,checkpoint_every=every,
        resolution="original decoded pixel dimensions; EXIF orientation applied",records=records,
        memory="Sampled phase RSS peaks and process lifetime RSS; observed Metal allocations separately, not added."))
    if records:
        fields = ["image","points","step","width","height","psnr","ms_ssim","training_block_seconds",
                  "training_seconds_cumulative","seconds_per_step","checkpoint_interval_wall_seconds",
                  "metrics_seconds","png_seconds",
                  "training_rss_sampled_peak_bytes","evaluation_rss_sampled_peak_bytes"]
        with (output/"summary.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=fields+["sync_fps","batch_fps"])
            writer.writeheader()
            for row in records:
                flat = {key:row[key] for key in fields}
                flat["sync_fps"] = row["rendering"]["sync_fps"]
                flat["batch_fps"] = row["rendering"].get("full_gpu_batch",{}).get("wall_fps")
                writer.writerow(flat)
    return records


def main(args):
    started = perf_counter()
    if args.probe:
        run_probe(args)
        return
    if args.worker:
        worker(args)
        return
    images = inventory(args.images)
    if not images:
        raise ValueError("No big-image inputs")
    if args.limit:
        images = images[:args.limit]
    if args.iterations % args.every:
        raise ValueError("iterations must be divisible by checkpoint interval")
    plan = dict(code_sha256=fingerprint(),runtime=runtime(),images=images,points=args.point_counts,
        iterations=args.iterations,every=args.every,checkpoints_per_case=args.iterations//args.every,
        cases=len(images)*len(args.point_counts),resized=False,model=args.model,mode=args.mode,
        measurement=dict(render_repeats=args.render_repeats,render_batch=args.render_batch,
                         metric_threads=args.metric_threads,stripe_rows=args.stripe_rows),
        probe_block=args.probe_block,
        validated_products=str(args.validated_products.resolve()) if args.validated_products else None)
    if args.dry_run:
        print(json.dumps(plan,indent=2))
        return
    manifest = args.output/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != plan:
        raise ValueError("Big-image plan changed; choose a new output directory")
    save(manifest,plan)
    selections = {}
    for points in args.point_counts:
        selection = args.output/f"selection-{points}.json"
        if args.model=="auto" or args.mode=="auto":
            if not selection.exists():
                command = [sys.executable,__file__,"--probe","--image",images[0]["path"],
                    "--points",str(points),"--probe-block",str(args.probe_block),"--output",str(selection.resolve()),
                    "--model",args.model,"--mode",args.mode]
                if args.validated_products:
                    command += ["--validated-products",str(args.validated_products.resolve())]
                subprocess.run(command,cwd=ROOT,check=True)
            selections[str(points)] = json.loads(selection.read_text())["selected"]
        else:
            selections[str(points)] = dict(model=args.model,mode=args.mode)
    case_index = 0
    for item in images:
        for points in args.point_counts:
            case_index += 1
            chosen = selections[str(points)]
            directory = args.output/item["name"]/str(points)
            command = [sys.executable,__file__,"--worker","--image",item["path"],"--points",str(points),
                       "--output",str(directory.resolve()),"--iterations",str(args.iterations),
                       "--every",str(args.every),"--model",chosen["model"],"--mode",chosen["mode"],
                       "--render-repeats",str(args.render_repeats),"--render-batch",str(args.render_batch),
                       "--case-index",str(case_index),"--case-total",str(plan['cases']),
                       "--metric-threads",str(args.metric_threads),"--stripe-rows",str(args.stripe_rows)]
            subprocess.run(command,cwd=ROOT,check=True)
            collect(args.output,args.iterations,args.every)
    rows = collect(args.output,args.iterations,args.every)
    if len(rows)!=plan["cases"]*plan["checkpoints_per_case"]:
        raise RuntimeError("Missing big-image checkpoints")
    save(args.output/"complete.json",dict(complete=True,cases=plan["cases"],checkpoints=len(rows),selected_by_points=selections,
        invocation_wall_seconds=perf_counter()-started))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images",type=Path,default=ROOT/"dataset/big_images")
    p.add_argument("--output",type=Path,default=ROOT/"runs/big-images-20261126")
    p.add_argument("--point-counts",type=int,nargs="+",default=[50000,100000,200000])
    p.add_argument("--iterations",type=int,default=20000)
    p.add_argument("--every",type=int,default=2000)
    p.add_argument("--model",choices=["auto","cholesky","rs"],default="auto")
    p.add_argument("--mode",choices=["auto",*MODES],default="auto")
    p.add_argument("--render-repeats",type=int,default=10)
    p.add_argument("--render-batch",type=int,default=16)
    p.add_argument("--stripe-rows",type=int,default=128)
    p.add_argument("--metric-threads",type=int,default=4)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--dry-run",action="store_true")
    p.add_argument("--probe",action="store_true")
    p.add_argument("--worker",action="store_true")
    p.add_argument("--image",type=Path)
    p.add_argument("--points",type=int,default=100000)
    p.add_argument("--case-index",type=int,default=1)
    p.add_argument("--case-total",type=int,default=1)
    p.add_argument("--probe-block",type=int,default=128)
    p.add_argument("--validated-products",type=Path)
    args=p.parse_args()
    if min(args.iterations,args.every,args.render_repeats,args.render_batch,args.stripe_rows,
           args.metric_threads,args.probe_block,args.points,*args.point_counts)<1 or args.limit<0:
        p.error("Counts must be positive")
    if len(set(args.point_counts)) != len(args.point_counts):
        p.error("Gaussian counts must be distinct")
    if (args.probe or args.worker) and args.image is None:
        p.error("--probe and --worker require --image")
    if args.worker and (args.model=="auto" or args.mode=="auto"):
        p.error("Workers require an explicit model and mode")
    main(args)

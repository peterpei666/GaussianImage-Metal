"""Fit, quantize, render and evaluate GaussianImage checkpoints."""

import argparse
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
import random
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from pytorch_msssim import ms_ssim
from tqdm import trange

from gsplat.backend import use_backend, use_metal_options
from gsplat import backend as native_backend
from utils import psnr_from_mse


_IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_MODELS = ("cholesky", "rs", "3dgs")


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit one model per input image")
    quantize = commands.add_parser("quantize", help="Fine-tune a fitted checkpoint with quantization")
    evaluate = commands.add_parser("evaluate", help="Compare reconstruction against input images")
    render = commands.add_parser("render", help="Reconstruct a PNG directly from a checkpoint")
    for command in (train, quantize, evaluate, render):
        command.add_argument("--backend", choices=("cpu", "metal"), default="cpu")
        command.add_argument("--metal-math", choices=("precise", "raster-fast", "fast"), default="precise",
                             help="FP32 Metal math: precise, fast raster kernels, or all kernels fast")
        command.add_argument("--metal-sort", choices=("stable", "unordered"), default="stable",
                             help="Ordinary-tile order; dense tiles preserve the original CPU tie/member selection")
        command.add_argument("--metal-raster", choices=tuple(native_backend._RASTER_PRESETS), default="balanced",
                             help="Contribution-preserving raster optimizations; every mode retains the original first-256 rule")
        if command is not render:
            command.add_argument("input", type=Path, help="Image file or directory of images")
            command.add_argument("-o", "--output", type=Path, required=True, help="Output directory")
        else:
            command.add_argument("-o", "--output", type=Path, required=True, help="Output PNG")
        if command is not train:
            command.add_argument(
                "--checkpoint", type=Path, required=True,
                help="Checkpoint file or a directory containing one checkpoint per image",
            )
            command.add_argument("--checkpoint-name", default="gaussian_model.pth.tar",
                                 help="Filename under each image directory for batch input")
        if command in (train, quantize):
            command.add_argument("--iterations", type=_positive_int, default=1000)
            command.add_argument("--lr", type=float, default=1e-3)
            command.add_argument("--seed", type=int, default=1)
        if command in (evaluate, render):
            command.add_argument("--benchmark", type=_positive_int, metavar="REPEATS",
                                 help="Time repeated render calls")
    train.add_argument("--model", choices=_MODELS, default="cholesky")
    train.add_argument("--points", type=_positive_int, default=2000)
    train.add_argument("--sh-degree", type=int, choices=range(5), default=3)
    train.add_argument("--checkpoint", type=Path, help="Optional warm start from fitted weights")
    train.add_argument("--metal-training", choices=("auto", "gpu", "autograd"), default="auto",
                       help="Use GPU-owned L2/Adan training for 2D Metal models (auto by default)")
    train.add_argument("--precision", choices=("fp32", "bf16"), default="fp32",
                       help="BF16 stores local color/opacity gradients; geometry and master state stay FP32")
    render.add_argument("--size", type=_positive_int, nargs=2, metavar=("WIDTH", "HEIGHT"),
                        help="Image size for an upstream checkpoint")
    return parser


def _images(path):
    if path.is_file():
        return [path]
    images = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_TYPES)
    if not images:
        raise ValueError(f"No supported images in {path}")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("Each image in a batch needs a distinct filename stem")
    return images


def _load_image(path):
    with Image.open(path) as image:
        image_format = image.format
        if image.getexif().get(274, 1) != 1:
            image = ImageOps.exif_transpose(image)
        if image.mode.startswith("I;16") or (image.mode == "I" and image_format == "PNG"):
            gray = np.array(image, dtype=np.float32) / 65535
            return torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).expand(1, 3, *gray.shape).contiguous()
        if image.mode == "F":
            gray = np.array(image, dtype=np.float32)
            if not np.isfinite(gray).all() or gray.min() < 0 or gray.max() > 1:
                raise ValueError("Floating-point images must be finite and normalized to [0, 1]")
            return torch.from_numpy(gray).unsqueeze(0).unsqueeze(0).expand(1, 3, *gray.shape).contiguous()
        rgb = np.array(image.convert("RGB"))
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255


def _save_image(path, image):
    pixels = (image[0].permute(1, 2, 0).clamp(0, 1) * 255).to(torch.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.numpy()).save(path)


def _checkpoint_path(checkpoint, image, filename):
    if checkpoint.is_dir():
        return checkpoint / image.stem / filename
    return checkpoint


def _read_checkpoint(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if "state_dict" in data:
        if data.get("format_version") != 1:
            raise ValueError(f"Unsupported checkpoint format in {path}")
        state, config = data["state_dict"], data["config"]
    else:
        # Original GaussianImage saves a bare PyTorch state_dict.
        state = data
        if "_cholesky" in state:
            model, degree = "cholesky", 0
        elif state["_features_dc"].ndim == 3:
            model = "3dgs"
            degree = int((state["_features_rest"].shape[1] + 1) ** 0.5) - 1
        else:
            model, degree = "rs", 0
        config = dict(model=model, points=state["_xyz"].shape[0], sh_degree=degree,
                      quantized=any("quantizer." in key for key in state))
    if config["model"] in ("cholesky", "rs"):
        flags = config.get("training_raster_flags", 0)
        raster = config.get("raster_flags", "")
        full_sum = (isinstance(flags, int) and bool(flags & 1024))
        full_sum |= isinstance(raster, int) and bool(raster & 1024)
        full_sum |= isinstance(raster, str) and "gpu_all" in raster.split(",")
        full_sum |= config.get("raster_semantics") in ("full-sum", "full-contribution", "all-contributions")
        if full_sum:
            raise ValueError("Experimental full-sum checkpoint: use branch codex/explore/full-sum-forward-20261127; "
                             "mainline preserves upstream first-256 semantics")
        key = "cholesky_bound" if config["model"] == "cholesky" else "bound"
        dimensions = 3 if config["model"] == "cholesky" else 2
        if key in state and tuple(state[key].shape) != (1, dimensions):
            config = dict(config, covariance_bound_shape=list(state[key].shape))
    return state, config


def _model(config, size, lr=1e-3):
    kind = config["model"]
    if kind not in _MODELS:
        raise ValueError(f"Unknown model {kind!r}")
    kwargs = dict(
        num_points=config["points"], W=size[0], H=size[1], BLOCK_H=16, BLOCK_W=16,
        device=torch.device("cpu"), opt_type="adan", lr=lr,
    )
    if kind == "3dgs":
        if native_backend._METAL_OPTIONS.get():
            raise ValueError("Experimental Metal math/sorting modes currently support 2D models only")
        from gaussiansplatting_3d import Gaussian3D

        if kwargs["num_points"] < 4:
            raise ValueError("3DGS requires at least four points")
        return Gaussian3D(loss_type="Fusion2", sh_degree=config["sh_degree"], **kwargs)

    from gaussianimage_cholesky import GaussianImage_Cholesky
    from gaussianimage_rs import GaussianImage_RS

    model = GaussianImage_Cholesky if kind == "cholesky" else GaussianImage_RS
    result = model(loss_type="L2", quantize=config["quantized"], **kwargs)
    if "covariance_bound_shape" in config:
        key = "cholesky_bound" if kind == "cholesky" else "bound"
        setattr(result, key, getattr(result, key).new_zeros(config["covariance_bound_shape"]))
    return result


def _save_checkpoint(path, config, model, state=None):
    config = dict(config)
    if config["model"] in ("cholesky", "rs"):
        config.setdefault("raster_semantics", "upstream-first-256")
    checkpoint = {
        "format_version": 1, "config": config,
        "state_dict": model.state_dict() if state is None else state,
    }
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        torch.save(checkpoint, temporary)
        temporary.replace(path)


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _metrics(image, target):
    mse = F.mse_loss(image, target).item()
    score = ms_ssim(image, target, data_range=1).item() if min(image.shape[-2:]) > 160 else None
    return {"psnr": psnr_from_mse(mse) if mse else "inf", "ms_ssim": score}


@torch.no_grad()
def _reconstruct(model, quantized, repeats=None):
    model.eval()
    if quantized:
        encoding = model.compress_wo_ec()

        def render():
            return model.decompress_wo_ec(encoding)

        rates = {key: float(value) for key, value in model.analysis_wo_ec(encoding).items()}
    else:
        render = model
        rates = {}

    output = render()["render"]
    if repeats:
        start = time.perf_counter()
        for _ in range(repeats):
            render()
        elapsed = (time.perf_counter() - start) / repeats
        rates.update(rendering_seconds=elapsed, rendering_fps=1 / elapsed)
        if not quantized and native_backend._BACKEND.get() == "metal" and (hasattr(model, "_cholesky") or hasattr(model, "_scaling")):
            from gsplat.rendering import MetalRenderer
            with MetalRenderer(model) as renderer:
                rates.update(renderer.benchmark(repeats))
    return output, rates


def _fit(args, image_path, target, output, config, state):
    if args.backend == "metal":
        config["metal_training_exp"] = "fast" if native_backend._FAST_TRAINING_EXP.get() else "precise"
        config["metal_inference_exp"] = "fast" if native_backend._FAST_INFERENCE_EXP.get() else "precise"
        config["metal_inference_sort"] = "unordered" if native_backend._UNORDERED_INFERENCE.get() else "stable"
        config["metal_training_reduction"] = (
            "compact" if native_backend._RELAXED_TRAINING_REDUCTION.get() else "stable")
    size = (target.shape[3], target.shape[2])
    quantized = args.command == "quantize"
    if quantized and (config["model"] == "3dgs" or config["quantized"]):
        raise ValueError("Quantization requires a fitted, unquantized Cholesky or RS checkpoint")
    config = {**config, "size": size, "quantized": quantized}
    model = _model(config, size, args.lr)
    if state is not None:
        model.load_state_dict(state, strict=not quantized)
    if quantized:
        model._init_data()

    model.train()
    engine = getattr(args, "metal_training", "auto")
    precision = getattr(args, "precision", "fp32")
    eligible = args.backend == "metal" and config["model"] in ("cholesky", "rs") and not quantized
    if eligible and engine != "autograd":
        from gsplat.resident import _supported

        eligible = _supported()
    use_gpu = eligible and engine != "autograd"
    if engine == "gpu" and not use_gpu:
        raise ValueError("GPU training requires a supported Metal device and an unquantized 2D model")
    if precision == "bf16" and not use_gpu:
        raise ValueError("BF16 partial storage requires GPU training of an unquantized 2D Metal model")
    if use_gpu:
        from gsplat.training import MetalTrainer

        manager = MetalTrainer(model, target, precision)
    else:
        manager = nullcontext(None)
    config.update(training_engine="gpu" if use_gpu else "autograd", training_precision=precision,
                  metal_math=args.metal_math, metal_sort=args.metal_sort,
                  metal_raster=getattr(args, "metal_raster", "balanced"),
                  training_raster_flags=native_backend._raster_flags() if use_gpu and precision == "fp32" else 0,
                  training_batch=16 if use_gpu and precision == "fp32" else 1)
    best_psnr = float("-inf")
    best_state = None
    history = []
    start = time.perf_counter()
    with manager as trainer, trange(args.iterations, desc=image_path.name, unit="step") as progress:
        def train_steps():
            if trainer:
                for start in range(0, args.iterations, 16):
                    yield from trainer.step_many(min(16, args.iterations-start))
            else:
                step = model.train_iter_quantize if quantized else model.train_iter
                for _ in range(args.iterations):
                    yield step(target)
        for loss, psnr in train_steps():
            loss_value = float(loss.detach())
            if not np.isfinite(loss_value):
                raise RuntimeError(f"Non-finite training loss for {image_path}")
            history.append({"loss": loss_value, "psnr": psnr if np.isfinite(psnr) else "inf"})
            if quantized and psnr > best_psnr:
                best_psnr, best_state = psnr, deepcopy(model.state_dict())
            if len(history) % 10 == 0:
                progress.set_postfix(loss=f"{loss_value:.5f}", psnr=f"{psnr:.2f}")
            progress.update(1)

    elapsed = time.perf_counter() - start
    _save_checkpoint(output / "gaussian_model.pth.tar", config, model)
    image, rates = _reconstruct(model, quantized)
    summary = {**_metrics(image, target), **rates, "training_seconds": elapsed,
               "training_engine": config["training_engine"], "precision": precision}
    if args.backend == "metal" and not quantized and config["model"] != "3dgs" and (
            native_backend._METAL_OPTIONS.get() or native_backend._FAST_TRAINING_EXP.get()
            or native_backend._FAST_INFERENCE_EXP.get()):
        with use_metal_options(inference_exp="precise"):
            reference_image, _ = _reconstruct(model, False)
            summary["precise_reference"] = _metrics(reference_image, target)
    _save_image(output / "reconstruction.png", image)
    _write_json(output / "training.json", history)
    if best_state is not None:
        _save_checkpoint(output / "gaussian_model.best.pth.tar", config, model, best_state)
        model.load_state_dict(best_state)
        best_image, rates = _reconstruct(model, quantized)
        summary["best"] = {**_metrics(best_image, target), **rates}
        _save_image(output / "reconstruction.best.png", best_image)
    return summary


def _render_command(args):
    state, config = _read_checkpoint(args.checkpoint)
    size = args.size or config.get("size")
    if size is None:
        raise ValueError("Provide --size WIDTH HEIGHT for an upstream checkpoint")
    model = _model(config, size)
    model.load_state_dict(state)
    image, rates = _reconstruct(model, config["quantized"], args.benchmark)
    _save_image(args.output, image)
    print(args.output)
    if rates:
        print(json.dumps(rates, indent=2))


def _run_images(args):
    images = _images(args.input)
    if args.checkpoint and len(images) > 1 and not args.checkpoint.is_dir():
        raise ValueError("Batch input requires a checkpoint directory with one checkpoint per image")
    if args.command in ("train", "quantize"):
        if args.lr <= 0 or not np.isfinite(args.lr):
            raise ValueError("--lr must be finite and positive")
        torch.manual_seed(args.seed)
        np.random.seed(args.seed % (2 ** 32))
        random.seed(args.seed)

    summary = {}
    for path in images:
        target = _load_image(path)
        size = (target.shape[3], target.shape[2])
        state = None
        if args.checkpoint:
            location = _checkpoint_path(
                args.checkpoint, path, getattr(args, "checkpoint_name", "gaussian_model.pth.tar")
            )
            state, config = _read_checkpoint(location)
            if "size" in config and tuple(config["size"]) != size:
                raise ValueError(f"{path} has size {size}, checkpoint expects {tuple(config['size'])}")
        else:
            config = {
                "model": args.model, "points": args.points,
                "sh_degree": args.sh_degree, "quantized": False,
            }

        output = args.output / path.stem if args.input.is_dir() else args.output
        output.mkdir(parents=True, exist_ok=True)
        if args.command == "evaluate":
            model = _model(config, size)
            model.load_state_dict(state)
            image, rates = _reconstruct(model, config["quantized"], args.benchmark)
            results = {**_metrics(image, target), **rates}
            _save_image(output / "reconstruction.png", image)
        else:
            if args.command == "train" and config["quantized"]:
                raise ValueError("Training warm starts require an unquantized checkpoint")
            results = _fit(args, path, target, output, config, state)
        results.update(model=config["model"], backend=args.backend, width=size[0], height=size[1],
                       metal_math=args.metal_math, metal_sort=args.metal_sort, metal_raster=args.metal_raster)
        _write_json(output / "metrics.json", results)
        summary[path.name] = results
        print(f"{path.name}  PSNR {results['psnr']}  {output}")

    if args.input.is_dir():
        _write_json(args.output / "summary.json", summary)


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.backend != "metal" and (args.metal_math != "precise" or args.metal_sort != "stable"):
            raise ValueError("Metal math/sorting options require --backend metal")
        with use_backend(args.backend), use_metal_options(args.metal_math, args.metal_sort,
                raster_mode=args.metal_raster):
            if args.command == "render":
                _render_command(args)
            else:
                _run_images(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"gaussianimage: {error}\n")


if __name__ == "__main__":
    main()

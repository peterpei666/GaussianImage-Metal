"""Capture the previous GPU implementation, then compare unchanged FP32 intermediates."""

import argparse
import json
from pathlib import Path
import sys


def main(args):
    sys.path.insert(0, str(args.source_root.resolve()))
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint
    from gsplat.backend import use_backend
    from gsplat.training import MetalTrainer

    torch.set_num_threads(2)
    records = []
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    for dataset, image, checkpoint in (
        ("kodak", "dataset/kodak/kodim01.png", "metal-precise-kodim01"),
        ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "metal-precise-0801x2"),
    ):
        target = _load_image(Path(image))
        size = target.shape[-1], target.shape[-2]
        for kind, state in (("cholesky", "initial"), ("cholesky", "trained1000"), ("rs", "initial")):
            torch.manual_seed(1)
            model = _model(dict(model=kind, points=30000, quantized=False), size)
            if state == "trained1000":
                model.load_state_dict(_read_checkpoint(Path("runs/reproduction")/checkpoint/"step-1000.pth.tar")[0])
            name = f"{dataset}-{kind}-{state}"
            with use_backend("metal"):
                with torch.no_grad():
                    rendered = model()["render"]
                with MetalTrainer(model, target, "fp32") as trainer:
                    loss, _ = trainer.step()
                    snapshot = trainer.snapshot(gradients=True)
                    geometry = trainer.geometry()
            values = {key: value for key, value in geometry.items() if value is not None}
            values.update({"rendered": rendered, "loss": loss,
                           **{"snapshot."+key: value for key, value in snapshot.items()}})
            if args.capture:
                torch.save(values, args.capture/(name+".pt"))
                print("captured", name, flush=True)
                continue
            reference = torch.load(args.reference/(name+".pt"), weights_only=True)
            errors = {}
            for key, value in values.items():
                expected = reference[key]
                assert value.shape == expected.shape, key
                bitwise = torch.equal(value.contiguous().reshape(-1).view(torch.uint8),
                                      expected.contiguous().reshape(-1).view(torch.uint8))
                difference = (value.double()-expected.double())
                errors[key] = dict(bitwise_equal=bitwise, max_abs=difference.abs().max().item(),
                                   relative_l2=(difference.norm()/expected.double().norm().clamp_min(1e-30)).item())
                # Packing, key removal and conservative zero tests must preserve
                # every FP32 forward value and every tile/Gaussian partial.
                # Gaussian reduction uses scheduling-dependent linked-list order.
                if key == "loss" and args.loss_atol:
                    torch.testing.assert_close(value, expected, atol=args.loss_atol, rtol=0)
                elif not key.startswith("snapshot."):
                    assert bitwise, (name, key, errors[key])
                assert torch.isfinite(value).all(), (name, key)
            records.append(dict(name=name, errors=errors))
            print(name, "all forward/partial buffers bitwise equal", errors["snapshot.gradients"], flush=True)
    if not args.capture:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--loss-atol", type=float, default=0, help="Absolute tolerance for a changed FP32 scalar reduction tree")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", type=Path)
    mode.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/performance/raster-sort-direct-validation.json"))
    main(parser.parse_args())

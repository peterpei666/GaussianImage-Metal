"""Compare quantized training, inference and decoding with a saved source snapshot."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def main(args):
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint
    from gsplat import backend

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for dataset, image_path, tag in (
        ("kodak", "dataset/kodak/kodim01.png", "kodim01"),
        ("div2k", "dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png", "0801x2"),
    ):
        target = _load_image(ROOT / image_path)
        for kind in ("cholesky", "rs"):
            name = f"{dataset}-{kind}"
            reference_path = args.reference / f"{name}.pt"
            torch.manual_seed(1)
            model = _model(dict(model=kind, points=30000, quantized=True), (target.shape[3], target.shape[2]))
            if args.capture:
                if kind == "cholesky":
                    checkpoint = ROOT / f"runs/reproduction/metal-precise-{tag}/step-1000.pth.tar"
                    model.load_state_dict(_read_checkpoint(checkpoint)[0], strict=False)
                model._init_data()
                with backend.use_backend("metal"), torch.no_grad():
                    model.forward_quantize()  # Initialize the RVQ codebooks.
                initial = deepcopy(model.state_dict())
            else:
                saved = torch.load(reference_path, weights_only=True)
                initial = saved["initial"]
                model.load_state_dict(initial)

            tensors = {}
            with backend.use_backend("metal"):
                package = model.forward_quantize()
                tensors["training_image"] = package["render"].detach()
                loss = (package["render"]-target).square().mean()+package["vq_loss"]
                loss.backward()
                tensors["loss"] = loss.detach()
                for key, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        tensors["gradient."+key] = parameter.grad.detach().clone()
                model.zero_grad(set_to_none=True)
                # Reset quantizer EMA state before taking optimizer steps.
                model.load_state_dict(initial)
                for _ in range(5):
                    model.train_iter_quantize(target)
                for key, value in model.state_dict().items():
                    tensors["state."+key] = value.detach().clone()
                model.eval()
                with torch.no_grad():
                    tensors["quantized_image"] = model.forward_quantize()["render"]
                    encoded = model.compress_wo_ec()
                    tensors["decoded_image"] = model.decompress_wo_ec(encoded)["render"]
                    for _ in range(8):
                        model.decompress_wo_ec(encoded)
                    elapsed = []
                    for _ in range(40):
                        start = perf_counter()
                        model.decompress_wo_ec(encoded)
                        elapsed.append((perf_counter()-start)*1000)
                    if kind == "cholesky":
                        tensors["entropy_decoded_image"] = model.decompress(model.compress())["render"]
            if args.capture:
                args.reference.mkdir(parents=True, exist_ok=True)
                torch.save(dict(initial=initial, tensors=tensors), reference_path)
                errors = {}
            else:
                errors = {}
                for key, actual in tensors.items():
                    expected = saved["tensors"][key]
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-4)
                    delta = actual.double()-expected.double()
                    errors[key] = dict(bitwise_equal=torch.equal(actual, expected),
                                       max_abs=delta.abs().max().item())
            records.append(dict(case=name, decode_wall_ms=elapsed, errors=errors))
            args.output.write_text(json.dumps(records, indent=2)+"\n")
            print(name, "captured" if args.capture else "validated", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())

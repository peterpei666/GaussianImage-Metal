"""Short diagnostic only. Replays existing checkpoints and leaves their files intact."""
import json
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root/"benchmarks"), str(root)]
from metal_roofline import capture_training_work, summarize_run
from paper_full_suite import save, sha256
from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat import backend
from gsplat.training import MetalTrainer
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
output = Path(__file__).parent
source = root/"runs/paper-tables3-5-30k-isolated"
for dataset, scene, folder in (("kodak","kodim01","dataset/kodak"), ("div2k","0801x2","dataset/DIV2K_valid_LR_bicubic/X2")):
    target = _load_image(root/folder/f"{scene}.png")
    size = tuple(reversed(target.shape[-2:]))
    for kind in ("cholesky", "rs"):
        path = source/dataset/kind/scene/"gaussian_model.pth.tar"
        digest = sha256(path)
        state, config = _read_checkpoint(path)
        def new_model():
            model = _model(config, size)
            model.load_state_dict(state)
            return model
        with backend.use_backend("metal"), torch.no_grad():
            render = new_model().eval()
            train, work, render_work, forward = [], None, None, {}
            for mode in ("production", "counters"):
                os.environ["GSPLAT_METAL_PROFILE_MODE"] = mode
                training, rendering = [], []
                for _ in range(12):
                    render()
                with backend.profile_kernels(rendering.append):
                    for _ in range(12):
                        render()
                forward[mode] = rendering
                with MetalTrainer(new_model(), target) as trainer:
                    trainer.step()
                    if mode == "production":
                        render_work = capture_training_work(trainer)
                    with backend.profile_kernels(training.append):
                        for _ in range(10):
                            trainer.step_many(8, profile_batches=True)
                    if mode == "production":
                        work = capture_training_work(trainer)
                train.append(dict(mode=mode, events=training))
            assert sha256(path) == digest
        save(output/dataset/kind/scene/"diagnostic.json", dict(phases=dict(
            training_diagnostic=dict(events=train, work=work),
            render=dict(production_diagnostic=forward["production"], pass_diagnostic=forward["counters"], work=render_work))))
        print(dataset, kind, 'modeled', flush=True)
summarize_run(output, 4.0, 120.0)

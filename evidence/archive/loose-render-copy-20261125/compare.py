"""Compare synchronous rendered outputs and individual data-copy variants."""
import argparse
from pathlib import Path
import json
import os
import statistics as stats
import sys
from time import perf_counter

import torch

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from gaussianimage import _model, _read_checkpoint
from gsplat import backend

parser = argparse.ArgumentParser()
parser.add_argument('--pairs', type=int, default=12)
parser.add_argument('--diagnostic-pairs', type=int, default=0)
parser.add_argument('--experiment', choices=('host-copy', 'gpu-projection'), default='host-copy')

parser.add_argument('--cases', default='kodim01,kodim13,0801x2,0828x2')
args = parser.parse_args()
modes = {'baseline': 0, 'cached_appearance': 128, 'shared_geometry': 256}
if args.experiment == 'gpu-projection':
    modes = {'baseline': 0, 'sparse_projection': 512}

checkpoint_root = root/'runs/paper50k-kodak-div30-operators'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def event_samples(model, mode):
    os.environ['GSPLAT_METAL_PROFILE_MODE'] = mode
    samples = []
    with backend.profile_kernels(samples.append):
        for _ in range(20):
            model()
    os.environ.pop('GSPLAT_METAL_PROFILE_MODE')
    return samples


def output(model):
    image = model()['render']
    return image, model.xys, model.radii


def parity(actual, expected):
    for a, b in zip(actual, expected):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def run(dataset, name, scene):
    state, config = _read_checkpoint(checkpoint_root/dataset/name/scene/'gaussian_model.pth.tar')
    model = _model(config, tuple(config['size']))
    model.load_state_dict(state)
    model.eval()
    reference = tuple(t.clone() for t in output(model))
    blocks = []
    measurements = {}
    for candidate in modes:
        if candidate == 'baseline':
            continue
        for pair in range(args.pairs):
            order = ('baseline', candidate) if pair % 2 == 0 else (candidate, 'baseline')
            pair_result = {}
            for arm in order:
                backend._METAL_OPTIONS.set(modes[arm])
                parity(output(model), reference)
                for _ in range(8):
                    model()
                started = perf_counter()
                for _ in range(100):
                    model()
                pair_result[arm] = (perf_counter()-started)*10000
            blocks.append({'candidate': candidate, **pair_result})
    for arm, options in modes.items():
        backend._METAL_OPTIONS.set(options)
        held = output(model)
        for _ in range(25):
            model()
        measurements[arm] = {mode: event_samples(model, mode) for mode in ('production', 'counters')}
        parity(held, reference)
    diagnostic_pairs = []
    if args.diagnostic_pairs:
        for candidate in list(modes)[1:]:
            for pair in range(args.diagnostic_pairs):
                order = ('baseline', candidate) if pair % 2 == 0 else (candidate, 'baseline')
                row = {'candidate': candidate}
                for arm in order:
                    backend._METAL_OPTIONS.set(modes[arm])
                    for _ in range(8):
                        model()
                    row[arm] = {mode: event_samples(model, mode) for mode in ('production', 'counters')}
                diagnostic_pairs.append(row)
    for candidate in list(modes)[1:]:
        candidate_blocks = [r for r in blocks if r['candidate'] == candidate]
        print(dataset, name, scene, candidate,
              'wall', *(round(stats.median(r[arm] for r in candidate_blocks), 2) for arm in ('baseline', candidate)),
              'paired delta', round(stats.median(r[candidate]-r['baseline'] for r in candidate_blocks), 2), flush=True)
    # NumPy writes bypass the tensor version counter. Validate appearance cache and
    # retained output storage while subsequent frames use changed parameters.
    model._features_dc.detach().numpy()[::5] *= 0.7
    model._opacity.detach().numpy()[::9] *= 0.5
    model.background.detach().numpy()[:] = 0.25
    backend._METAL_OPTIONS.set(0)
    changed = output(model)
    for options in modes.values():
        backend._METAL_OPTIONS.set(options)
        parity(output(model), changed)
    parity(held, reference)
    backend._METAL_OPTIONS.set(0)
    return dict(dataset=dataset, model=name, scene=scene, blocks=blocks, measurements=measurements,
                diagnostic_pairs=diagnostic_pairs)


results = []
with backend.use_backend('metal'), torch.no_grad():
    for scene in args.cases.split(','):
        for name in ('cholesky', 'rs'):
            results.append(run('kodak' if scene.startswith('kodim') else 'div2k', name, scene))
            Path(__file__).with_name(args.experiment+'-paired.json').write_text(json.dumps(results, indent=2))

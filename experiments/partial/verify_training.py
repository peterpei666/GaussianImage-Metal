"""Verify the final full runs against the corresponding formal baseline."""
import json
from pathlib import Path
import sys

import torch

artifact = Path(__file__).resolve().parent
repo = artifact.parents[2]
baseline = repo/'runs/paper50k-kodak-div30-operators'
torch.set_num_threads(1)


def compare(a, b, location):
    if isinstance(a, torch.Tensor):
        assert a.shape == b.shape and a.dtype == b.dtype, location
        assert torch.equal(a.contiguous().view(-1).view(torch.uint8),
                           b.contiguous().view(-1).view(torch.uint8)), location
        return 1
    if isinstance(a, dict):
        assert a.keys() == b.keys(), location
        return sum(compare(a[k], b[k], (*location, k)) for k in a)
    if isinstance(a, (tuple, list)):
        assert len(a) == len(b), location
        return sum(compare(x, y, (*location, i)) for i, (x, y) in enumerate(zip(a, b)))
    assert a == b, (location, a, b)
    return 0


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


summary = []
for scene in sys.argv[1:]:
    ref, candidate = baseline/scene, artifact/'full-training'/scene
    weights = compare(load(ref/'gaussian_model.pth.tar')['state_dict'],
                      load(candidate/'gaussian_model.pth.tar')['state_dict'], (scene, 'model'))
    states = compare(load(ref/'optimizer-state.pth.tar'), load(candidate/'optimizer-state.pth.tar'),
                     (scene, 'optimizer'))
    phases = [json.loads((path/'measurement.json').read_text())['phases'] for path in (ref, candidate)]
    summary.append(dict(scene=scene, weights_equal=weights, optimizer_tensors_equal=states,
                        baseline_train_seconds=phases[0]['training']['loop_seconds'],
                        current_train_seconds=phases[1]['training']['loop_seconds']))
print(json.dumps(summary, indent=2))
(artifact/'verified-full-training.json').write_text(json.dumps(summary, indent=2))

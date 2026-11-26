"""Check final Metal inference against the differentiable forward, on 108 checkpoints."""
from pathlib import Path
import json
import sys

import torch

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from gaussianimage import _model, _read_checkpoint
from gsplat import backend

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
paths = sorted((root/'runs/paper50k-kodak-div30-operators').glob('*/*/*/gaussian_model.pth.tar'))
assert len(paths) == 108
rows = []
with backend.use_backend('metal'):
    for path in paths:
        state, config = _read_checkpoint(path)
        model = _model(config, tuple(config['size']))
        model.load_state_dict(state)
        model.eval()
        with torch.enable_grad():
            expected = model()['render'].detach(), model.xys.detach(), model.radii
        with torch.no_grad():
            actual = model()['render'], model.xys, model.radii
        for a, b in zip(actual, expected):
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), path
        rows.append({'scene': str(path.parent.relative_to(root)), 'image_xy_radii_bitwise': True})
Path(__file__).with_name('verified-checkpoints.json').write_text(json.dumps(rows, indent=2))
print(f'{len(rows)} check­points: image, XY and radii bitwise equal')

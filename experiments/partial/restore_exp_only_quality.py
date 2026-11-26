import json, shutil, subprocess, sys
from pathlib import Path
out=Path(__file__).resolve().parent
repo=out.parents[2]
sys.path.insert(0,'/private/tmp/gi-metal-near-exact/exp')
src=Path('/private/tmp/gi-metal-mse-reduction')
scenes=('kodak/kodim01','kodak/kodim13','div2k/0801x2','div2k/0828x2')
import torch
from gaussianimage import _model, _read_checkpoint
from gsplat import backend
import math
torch.set_num_threads(1)
root=repo/'runs/paper50k-kodak-div30-operators'
rows=[]
with backend.use_backend('metal'):
    for p in sorted(root.glob('*/*/*/gaussian_model.pth.tar')):
        sd,cfg=_read_checkpoint(p)
        m=_model(cfg,tuple(cfg['size']))
        m.load_state_dict(sd)
        m.eval()
        with torch.enable_grad():
            a=m()['render'].detach()
            xy, radii=m.xys.detach(),m.radii
        with torch.no_grad():
            b=m()['render']
        assert torch.equal(m.xys,xy) and torch.equal(m.radii,radii)
        d=(a-b).double()
        mse=d.square().mean().item()
        rgb8diff=((a*255).round()-(b*255).round()).abs()
        rows.append(dict(scene=str(p.parent.relative_to(root)), max_abs=d.abs().max().item(), mean_abs=d.abs().mean().item(), rgb8_changed=int((rgb8diff!=0).sum()), rgb8_max=rgb8diff.max().item(), psnr=-10*math.log10(mse) if mse else None))
assert len(rows)==108
(out/'checkpoint-quality.json').write_text(json.dumps(rows,indent=2)+'\n')
print(max(r['max_abs'] for r in rows), min(r['psnr'] for r in rows if r['psnr'] is not None), max(r['rgb8_changed'] for r in rows),max(r['rgb8_max'] for r in rows))

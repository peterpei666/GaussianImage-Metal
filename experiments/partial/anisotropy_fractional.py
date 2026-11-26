from pathlib import Path
import sys,json,math
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from gaussianimage import _model
from gsplat import backend
torch.set_num_threads(1)
rows=[]
with backend.use_backend('metal'),torch.no_grad():
 for kind in ('cholesky','rs'):
  for narrow in (.2,.02,.002):
   m=_model(dict(model=kind,points=1,quantized=False),(35,35))
   m._xyz.fill_(.017);m._features_dc.fill_(.3)
   if kind=='rs':
    m._scaling.copy_(torch.tensor([[5.,narrow]])-m.bound)
    m._rotation.fill_(math.log(.125/.875))
   else:m._cholesky.copy_(torch.tensor([[5.,5.,narrow]])-m.cholesky_bound)
   with backend.use_metal_options(inference_exp='precise'):
    ref=m()['render'].clone()
   actual=m()['render']
   d=(actual-ref).abs()
   rows.append(dict(kind=kind,narrow=narrow,max_abs=d.max().item(),rgb8_changed=int(((actual*255).round()!=(ref*255).round()).sum())))
Path(__file__).with_name('anisotropy-fractional.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)

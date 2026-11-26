from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
import torch
from gaussianimage import _model
from gsplat import backend
from gsplat.training import MetalTrainer
from gsplat.rendering import MetalRenderer
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(513)
cases=[(31,33,0),(1,1,1),(1,17,33),(17,1,65),(15,16,31),(16,15,32),(31,33,257),
       (129,97,2048),(19,17,65535),(19,17,65536),(129,97,100000),
       (2049,1025,65),(3840,2160,65)]
rows=[]
with backend.use_backend('metal'):
 for kind in ('cholesky','rs'):
  for w,h,n in cases:
   try:
    m=_model(dict(model=kind,points=n,quantized=False),(w,h))
    with torch.no_grad():m._features_dc.mul_(.1)
    with torch.enable_grad():
     reference=m()['render'].detach().clone()
    with torch.no_grad():
     actual=m()['render']
     torch.testing.assert_close(actual,reference,atol=2e-6,rtol=2e-5)
     with MetalRenderer(m) as renderer:
      torch.testing.assert_close(renderer.render(),reference,atol=2e-6,rtol=2e-5)
    if 0<n<=2048 or n>=65535:
     with MetalTrainer(m,torch.rand_like(actual)) as t:
      losses=t.step_many(3)
      assert all(torch.isfinite(loss) for loss,_ in losses)
    rows.append(dict(kind=kind,size=[w,h],points=n,ok=True))
   except Exception as e:rows.append(dict(kind=kind,size=[w,h],points=n,error=repr(e)))
   print(rows[-1],flush=True)
   (Path(__file__).with_name('results.json')).write_text(json.dumps(rows,indent=2)+'\n')

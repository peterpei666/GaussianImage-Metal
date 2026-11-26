import json,sys
from pathlib import Path
from time import perf_counter
import statistics,torch
from gaussianimage import _model
from gsplat import backend
from benchmarks.paper_full_suite import save
root=Path('runs/performance/portable-final-20261126')
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
rows=[]
for kind in ('cholesky','rs'):
 torch.manual_seed(431)
 model=_model(dict(model=kind,points=4000,quantized=True),(769,513))
 with backend.use_backend('metal'):
  model._init_data()
  model.train_iter_quantize(torch.rand(1,3,513,769))
  model.eval()
  with torch.enable_grad():reference=model.forward_quantize()['render'].detach()
  with torch.no_grad():
   encoding=model.compress_wo_ec()
   image=model.decompress_wo_ec(encoding)['render']
   error=(image-reference).abs().max().item()
   torch.testing.assert_close(image,reference,atol=2e-6,rtol=2e-5)
   times=[]
   for _ in range(4):
    started=perf_counter()
    for _ in range(16):image=model.decompress_wo_ec(encoding)['render']
    times.append((perf_counter()-started)/16)
   events=[]
   import os
   os.environ['GSPLAT_METAL_PROFILE_MODE']='production'
   with backend.profile_kernels(events.append):image=model.decompress_wo_ec(encoding)['render']
   event=next(x for x in events if x['name']=='resident_forward')
 rows.append(dict(model=kind,seconds_per_decode=statistics.median(times),samples=times,error=error,
                  dispatches=event['dispatches'],fixed_tile_id_bytes=event['fixed_tile_id_bytes']))
print(rows)
save(root/f'codec-{sys.argv[1]}.json',dict(rows=rows))

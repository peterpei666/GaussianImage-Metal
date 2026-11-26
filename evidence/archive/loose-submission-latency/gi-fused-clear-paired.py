import json,sys,os
from pathlib import Path
from time import perf_counter
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/"paired-source"))
from gsplat import backend
from gaussianimage import _model,_read_checkpoint
torch.set_num_threads(1);os.environ['GSPLAT_METAL_PROFILE_MODE']='production'
rows=[]
with backend.use_backend('metal'),backend.use_metal_options(wait_mode='spin'),torch.no_grad():
 for kind,path in [('cholesky','runs/kodak-paper-table3/precise/kodim01/gaussian_model.pth.tar'),('rs','runs/performance/dual-forward/kodak-rs50k/gaussian_model.pth.tar')]:
  state,cfg=_read_checkpoint(Path(path));m=_model(cfg,(768,512));m.load_state_dict(state)
  with torch.enable_grad(): reference=m()['render'].detach()
  original=backend._METAL_OPTIONS.get()
  for cycle in range(16):
   for legacy in ([True,False] if cycle%2==0 else [False,True]):
    token=backend._METAL_OPTIONS.set(original|(64 if legacy else 0))
    try:
     for _ in range(30 if cycle==0 else 5):m()
     torch.testing.assert_close(m()['render'],reference,atol=0,rtol=0)
     start=perf_counter()
     for _ in range(100):m()
     seconds=(perf_counter()-start)/100
     events=[]
     with backend.profile_kernels(events.append):
      for _ in range(3):m()
     rows.append(dict(model=kind,cycle=cycle,legacy=legacy,seconds=seconds,diagnostic=events))
    finally:backend._METAL_OPTIONS.reset(token)
Path('runs/performance/submission-latency/fused-clear-paired.json').write_text(json.dumps(rows,indent=2)+'\n')

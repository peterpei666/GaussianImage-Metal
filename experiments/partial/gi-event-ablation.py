import json, sys
from pathlib import Path
from time import perf_counter
import torch
sys.path.insert(0,str(Path.cwd()))
from gaussianimage import _read_checkpoint,_model
from gsplat import backend
torch.set_num_threads(1)
rows=[]
with backend.use_backend('metal'),torch.no_grad():
 for kind,path in [('cholesky','runs/kodak-paper-table3/precise/kodim01/gaussian_model.pth.tar'),('rs','runs/performance/dual-forward/kodak-rs50k/gaussian_model.pth.tar')]:
  state,config=_read_checkpoint(Path(path));m=_model(config,(768,512));m.load_state_dict(state)
  with torch.enable_grad(): reference=m()['render'].detach()
  for cycle in range(8):
   modes=['spin','event'] if cycle%2==0 else ['event','spin']
   for mode in modes:
    with backend.use_metal_options(wait_mode=mode):
     torch.testing.assert_close(m()['render'],reference,atol=0,rtol=0)
     for _ in range(20):m()
     start=perf_counter()
     for _ in range(100):m()
     elapsed=(perf_counter()-start)/100
     rows.append(dict(model=kind,cycle=cycle,wait=mode,seconds=elapsed))
 print(json.dumps(rows,indent=2))
Path('runs/performance/latency-forward/event-ablation.json').write_text(json.dumps(rows,indent=2)+'\n')

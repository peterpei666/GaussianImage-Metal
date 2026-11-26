import argparse,sys,time,json,statistics,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();sys.path.insert(0,a.source)
import torch
from gaussianimage import _read_checkpoint,_model
from gsplat import backend
from gsplat import resident

torch.set_num_threads(2);torch.set_num_interop_threads(1)
ck=Path('runs/paper-products-final-20261126/representation-30k/kodak/cholesky/kodim01/gaussian_model.pth.tar');state,cfg=_read_checkpoint(ck);m=_model(cfg,cfg['size']);m.load_state_dict(state)
with backend.use_backend('metal'),torch.no_grad():
 for _ in range(200):m()
 times=[]
 for _ in range(600):
  start=time.perf_counter();m();times.append(time.perf_counter()-start)
 os.environ['GSPLAT_METAL_PROFILE_MODE']='production';events=[]
 for _ in range(12):
  with backend.profile_kernels(events.append):m()
 result=dict(source=a.source,mean_ms=statistics.mean(times)*1000,median_ms=statistics.median(times)*1000,samples=times,events=events,lib=resident._library()._name)
 Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('samples','events')}))

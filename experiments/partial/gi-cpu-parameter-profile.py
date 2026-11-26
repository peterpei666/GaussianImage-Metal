import os, sys, json, statistics
from pathlib import Path
from time import perf_counter,process_time
root=Path.cwd();source=Path(os.environ.get('GI_BENCH_SOURCE_ROOT',root));sys.path.insert(0,str(source))
import torch
from gsplat import backend,resident
from gaussianimage import _model,_read_checkpoint
torch.set_num_threads(1)
original_init=resident._State.__init__;original_forward=resident._State.forward
prepares=[]
def init(self,*args,**kwargs):
 original_init(self,*args,**kwargs);self.cpu_prepare_started=perf_counter()
def forward(self,*args,**kwargs):
 prepares.append(perf_counter()-self.cpu_prepare_started)
 return original_forward(self,*args,**kwargs)
resident._State.__init__=init;resident._State.forward=forward
old=source!=root
results=[]
with backend.use_backend('metal'),torch.no_grad():
 for kind,path in [('cholesky','runs/kodak-paper-table3/precise/kodim01/gaussian_model.pth.tar'),('rs','runs/performance/dual-forward/kodak-rs50k/gaussian_model.pth.tar')]:
  state,config=_read_checkpoint(root/path);model=_model(config,(768,512));model.load_state_dict(state)
  choices=[('blocking',True)] if old else [('blocking',False),('blocking',True),('spin',True)]
  for wait,cache in choices:
   options={} if old else dict(wait_mode=wait,parameter_cache=cache)
   with backend.use_metal_options(**options):
    for _ in range(100):model()
    prepares.clear();wall_start=perf_counter();cpu_start=process_time()
    for _ in range(500):model()
    cpu=(process_time()-cpu_start)/500;wall=(perf_counter()-wall_start)/500
    results.append(dict(model=kind,wait_mode=wait,parameter_cache=cache and not old,cpu_prepare_seconds=prepares.copy(),mean_prepare_seconds=statistics.mean(prepares),process_seconds_per_frame=cpu,wall_seconds_per_frame=wall))
name='cpu-baseline.json' if old else 'cpu-current.json'
(root/'runs/performance/latency-forward'/name).write_text(json.dumps(dict(source_root=str(source),results=results),indent=2)+'\n')
for r in results:print(r['model'],r['wait_mode'],r['parameter_cache'],'prepare_us',r['mean_prepare_seconds']*1e6,'CPU_us',r['process_seconds_per_frame']*1e6,'wall_us',r['wall_seconds_per_frame']*1e6,flush=True)

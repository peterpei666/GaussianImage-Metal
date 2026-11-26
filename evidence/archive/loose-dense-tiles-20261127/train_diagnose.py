import argparse,sys,json,time,os,ctypes,resource,statistics
from pathlib import Path
from unittest.mock import patch
p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();sys.path.insert(0,a.source)
import torch
from gaussianimage import _load_image,_read_checkpoint,_model
from gsplat import backend,resident
from gsplat.training import MetalTrainer
torch.set_num_threads(2);torch.set_num_interop_threads(1)
ck=Path('runs/paper-products-final-20261126/big-images/IMG_0960/100000/step_20000/gaussian_model.pth.tar');state,cfg=_read_checkpoint(ck);m=_model(cfg,cfg['size']);m.load_state_dict(state);cont=torch.load(ck.parent/'resume.pt',weights_only=True);m.optimizer.load_state_dict(cont['optimizer']);m.scheduler.load_state_dict(cont['scheduler']);target=_load_image(Path('dataset/big_images/IMG_0960.JPG'))
events=[];sort_samples=[];intersections=[]
with backend.use_backend('metal'),backend.use_metal_options(math_mode='precise',sorting='stable'):
 with MetalTrainer(m,target) as t:
  for _ in range(3):t.step()
  os.environ['GSPLAT_METAL_PROFILE_MODE']='production'
  if hasattr(resident._State,'sort_indices'):
   original=resident._State.sort_indices
   def sort(self):
    start=time.perf_counter();r=original(self);sort_samples.append(time.perf_counter()-start);return r
   manager=patch.object(resident._State,'sort_indices',sort);measurement='fused CPU geometry mapping + comparison sort + native ID write'
  else:
   original=torch.sort
   def sort(*args,**kw):
    start=time.perf_counter();r=original(*args,**kw);sort_samples.append(time.perf_counter()-start);return r
   manager=patch.object(torch,'sort',sort);measurement='torch key/index comparison sort only; mapping/gather excluded'
  with manager:
   for _ in range(3):
    with backend.profile_kernels(events.append):t.step()
    intersections.append(t._state.profile()[1])
  memory=dict(isolated_training_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  library=resident._library();library.gi_metal_memory.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_size_t)];v=(ctypes.c_size_t*2)();library.gi_metal_memory(0,v);memory.update(metal_current_bytes=v[0],metal_observed_peak_bytes=v[1])
result=dict(source=a.source,events=events,sort_samples_seconds=sort_samples,sort_measurement=measurement,intersections=intersections,memory=memory)
Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(dict(source=a.source,sort_ms=statistics.mean(sort_samples)*1000,full_ms=statistics.mean(e['total_seconds'] for e in events if e['name']=='training_step')*1000,gpu_ms=statistics.mean(e['gpu_seconds'] for e in events if e['name']=='training_step')*1000,memory=memory,intersections=intersections)))

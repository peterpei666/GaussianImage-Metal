import ctypes as c
import json,os,statistics,subprocess,sys
from pathlib import Path
import torch
from gaussianimage import _load_image,_model,_read_checkpoint
from gsplat import backend
from benchmarks.big_images import render_timing
from benchmarks.paper_full_suite import save
root=Path('runs/performance/big-images-20261126')
if len(sys.argv)==1:
 for index,mode in enumerate(('old','new','new','old')):
  subprocess.run([sys.executable,__file__,mode,str(index)],check=True)
 rows=[json.loads(p.read_text()) for p in sorted(root.glob('prefix-ab-*.json'))]
 save(root/'prefix-ab.json',dict(records=rows,median_sync_fps={kind:statistics.median(r['timing']['sync_fps'] for r in rows if r['mode']==kind) for kind in ('old','new')}))
else:
 mode,index=sys.argv[1:]
 torch.set_num_threads(1)
 current=backend._library('metal')
 if mode=='old':
  library=c.CDLL((root/'prefix-baseline-library.txt').read_text())
  for name in ('gi_run','gi_set_profiling','gi_get_profile'):
   getattr(library,name).argtypes=getattr(current,name).argtypes
   getattr(library,name).restype=getattr(current,name).restype
  backend._library=lambda name:library
 from gsplat.training import MetalTrainer
 state,config=_read_checkpoint(root/'pilot-current/8037/100000/step_02000/gaussian_model.pth.tar')
 target=_load_image(Path('dataset/big_images/8037.JPG')).contiguous()
 model=_model(config,tuple(config['size']))
 model.load_state_dict(state)
 with backend.use_backend('metal'),MetalTrainer(model,target) as trainer,torch.no_grad():
  trainer.step()
  result=render_timing(model,30,16)
  events=[]
  if mode=='new' and index=='2':
   os.environ['GSPLAT_METAL_PROFILE_MODE']='counters'
   with backend.profile_kernels(events.append):
    image=model()['render']
  save(root/f'prefix-ab-{index}.json',dict(mode=mode,timing=result,events=events))
  print(mode,result,flush=True)

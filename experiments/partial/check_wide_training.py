import ctypes as c
import json,subprocess,sys,statistics
from pathlib import Path
from time import perf_counter
import torch
from gaussianimage import _load_image,_model,_read_checkpoint
from gsplat import backend
from benchmarks.paper_full_suite import save,memory
root=Path('runs/performance/big-images-20261126')
if len(sys.argv)==1:
 for image in ('8037.JPG','IMG_2932.JPG'):
  for mode in ('old','new'):
   subprocess.run([sys.executable,__file__,image,mode],check=True)
  first=torch.load(root/f'wide-train-{image}-old.pt',weights_only=True)
  second=torch.load(root/f'wide-train-{image}-new.pt',weights_only=True)
  torch.testing.assert_close(first['losses'],second['losses'],atol=2e-6,rtol=2e-5)
  torch.testing.assert_close(first['parameters'],second['parameters'],atol=2e-6,rtol=2e-5)
  print(image,'weights_bitwise_equal',torch.equal(first['parameters'],second['parameters']),flush=True)
else:
 image,mode=sys.argv[1:]
 torch.set_num_threads(1)
 current=backend._library('metal')
 if mode=='old':
  library=c.CDLL((root/'prefix-baseline-library.txt').read_text())
  for name in ('gi_run','gi_set_profiling','gi_get_profile'):
   getattr(library,name).argtypes=getattr(current,name).argtypes
   getattr(library,name).restype=getattr(current,name).restype
  backend._library=lambda name:library
 from gsplat.training import MetalTrainer
 state,config=_read_checkpoint(root/'pilot-budgets/8037/200000/step_06000/gaussian_model.pth.tar')
 target=_load_image(Path('dataset/big_images')/image).contiguous()
 model=_model(config,(target.shape[-1],target.shape[-2]))
 model.load_state_dict(state)
 with backend.use_backend('metal'),MetalTrainer(model,target) as trainer:
  started=perf_counter()
  losses=torch.stack([loss for loss,_ in trainer.step_many(32)])
  seconds=perf_counter()-started
  snapshot=trainer.snapshot(optimizer=False)
  torch.save(dict(parameters=snapshot['parameters'],losses=losses),root/f'wide-train-{image}-{mode}.pt')
  samples=[]
  for _ in range(3):
   started=perf_counter()
   trainer.step_many(32)
   samples.append((perf_counter()-started)/32)
  save(root/f'wide-train-{image}-{mode}.json',dict(size=[model.W,model.H],points=200000,steps=32,seconds=seconds,steady_seconds_per_step=statistics.median(samples),steady_samples=samples,memory=memory()))

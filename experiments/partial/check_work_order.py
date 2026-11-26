from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json,statistics,subprocess,sys
import torch
from gaussianimage import _load_image,_read_checkpoint,_model
from gsplat import backend
from gsplat.training import MetalTrainer
from benchmarks.paper_full_suite import save
root=Path('runs/performance/portable-final-20261126')
if len(sys.argv)==1:
 for index,mode in enumerate(('initial','current','current','initial')):
  subprocess.run([sys.executable,__file__,mode,str(index)],check=True)
 rows=[json.loads(p.read_text()) for p in sorted(root.glob('work-order-*.json'))]
 save(root/'work-order.json',dict(records=rows))
else:
 mode,index=sys.argv[1:]
 torch.set_num_threads(1)
 torch.set_num_interop_threads(1)
 state,config=_read_checkpoint(Path('runs/performance/big-images-20261126/pilot-budgets/8037/200000/step_06000/gaussian_model.pth.tar'))
 torch.manual_seed(1)
 model=_model(config,tuple(config['size']))
 dimensions=torch.tensor(config['size'])
 def order():
  cells=((model._xyz.detach().tanh()*.5+.5)*dimensions/8).to(torch.int64).clamp_min_(0)
  return torch.argsort(cells[:,1]*((model.W+7)//8+1)+cells[:,0],stable=True).to(torch.int32)
 initial=order()
 model.load_state_dict(state)
 current=order()
 target=_load_image(Path('dataset/big_images/8037.JPG')).contiguous()
 with backend.use_backend('metal'),patch('torch.argsort',return_value=initial if mode=='initial' else current):
  trainer=MetalTrainer(model,target)
 with trainer:
  trainer.step_many(16)
  times=[]
  for _ in range(3):
   started=perf_counter()
   trainer.step_many(32)
   times.append((perf_counter()-started)/32)
  snapshot=trainer.snapshot(optimizer=False)
  torch.save(snapshot['parameters'],root/f'work-order-weights-{index}.pt')
 save(root/f'work-order-{index}.json',dict(mode=mode,samples=times,seconds_per_step=statistics.median(times)))

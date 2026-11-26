import argparse,ctypes,hashlib,json,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from gaussianimage import _model,_read_checkpoint
from gsplat import backend

p=argparse.ArgumentParser();p.add_argument('--library');p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True);p.add_argument('--save-image');p.add_argument('--reference-image');p.add_argument('--threads',type=int,default=2);args=p.parse_args()
torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
lib=backend._library('metal')
if args.library:
 old=ctypes.CDLL(str(Path(args.library).resolve()))
 for name in ('gi_run','gi_set_profiling','gi_get_profile'):
  getattr(old,name).argtypes=getattr(lib,name).argtypes;getattr(old,name).restype=getattr(lib,name).restype
 original=backend._library
 backend._library=lambda name: old if name=='metal' else original(name)
 lib=old
state,config=_read_checkpoint(Path(args.checkpoint))
with backend.use_backend('metal'),torch.no_grad():
 model=_model(config,config['size']);model.load_state_dict(state)
 for _ in range(8):model()
 samples=[]
 for _ in range(40):
  start=time.perf_counter();image=model()['render'];samples.append(time.perf_counter()-start)
 original_sort=torch.sort;sort_seconds=[]
 def sorting(*a,**kw):
  start=time.perf_counter();r=original_sort(*a,**kw);sort_seconds.append(time.perf_counter()-start);return r
 with patch.object(torch,'sort',side_effect=sorting):
  for _ in range(3):model()
 result=dict(checkpoint=args.checkpoint,library=lib._name,threads=args.threads,seconds=samples,median_seconds=float(np.median(samples)),mean_seconds=float(np.mean(samples)),p95_seconds=float(np.percentile(samples,95)),sort_seconds=sort_seconds,sha256=hashlib.sha256(image.numpy().tobytes()).hexdigest(),shape=list(image.shape))
 if args.save_image:torch.save(image,args.save_image)
 if args.reference_image:
  expected=torch.load(args.reference_image,weights_only=True)
  result.update(bitwise_equal=bool(torch.equal(image,expected)),max_abs_diff=float((image-expected).abs().max()))
 Path(args.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('seconds','sort_seconds')}))

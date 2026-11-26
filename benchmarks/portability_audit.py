"""Synthetic boundary matrix for Metal rendering/training paths, independent of dataset names."""
import argparse
import ctypes as c
import gc
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.paper_full_suite import fingerprint,runtime,save

CASES=[
 dict(name='tiny',size=[1,1],points=1),
 dict(name='row',size=[257,1],points=33),
 dict(name='column',size=[1,263],points=33),
 dict(name='odd',size=[513,379],points=4000),
 dict(name='scalar-bound',size=[1023,769],points=100000,bound='scalar'),
 dict(name='per-point-bound',size=[1023,769],points=100000,bound='full'),
 dict(name='strided',size=[1023,769],points=100000,strided=True),
 dict(name='tile-limit',size=[2049,1025],points=4000),
 dict(name='id-limit',size=[513,379],points=65536),
 dict(name='large-state',size=[1603,1201],points=500000),
]


def model_for(torch,kind,case):
 from gaussianimage import _model
 torch.manual_seed(2831)
 model=_model(dict(model=kind,points=case['points'],quantized=False),tuple(case['size']))
 with torch.no_grad():
  model._features_dc.mul_(.015)
  dimensions=2 if kind=='rs' else 3
  key='bound' if kind=='rs' else 'cholesky_bound'
  if case.get('bound')=='scalar':setattr(model,key,torch.tensor(.31))
  elif case.get('bound')=='full':
   value=torch.linspace(.2,.4,case['points']*dimensions).reshape(-1,dimensions)
   setattr(model,key,value)
  if case.get('strided'):
   for parameter in model.parameters():
    data=torch.empty((*parameter.shape[:-1],parameter.shape[-1]*2))[...,::2]
    data.copy_(parameter)
    parameter.data=data
 return model


def main(args):
 import torch
 from gsplat import backend
 from gsplat import resident
 torch.set_num_threads(1)
 torch.set_num_interop_threads(1)
 if args.library:
  current=backend._library('metal')
  previous=c.CDLL(str(args.library.resolve()))
  for name in ('gi_run','gi_set_profiling','gi_get_profile'):
   getattr(previous,name).argtypes=getattr(current,name).argtypes
   getattr(previous,name).restype=getattr(current,name).restype
  backend._library=lambda name:previous
 cases=[case for case in CASES if not args.cases or case['name'] in args.cases.split(',')]
 if args.cases and set(args.cases.split(','))-{case['name'] for case in CASES}:
  raise ValueError('Unknown synthetic cases')
 rows=[]
 for kind in args.models:
  for case in cases:
   model=model_for(torch,kind,case)
   with backend.use_backend('metal'),torch.no_grad():
    # Keep a sampled reference from precise differentiable rendering.
    with backend.use_metal_options(inference_exp='precise',inference_sort='stable'):
     with torch.enable_grad():
      image=model()['render'].detach()
     reference=image[:,:,::max(1,model.H//43),::max(1,model.W//47)].clone()
     del image
    model()
    samples=[]
    for _ in range(args.rounds):
     started=perf_counter()
     for _ in range(args.repeats):image=model()['render']
     samples.append((perf_counter()-started)/args.repeats)
    actual=image[:,:,::max(1,model.H//43),::max(1,model.W//47)]
    error=(actual-reference).abs().max().item()
    torch.testing.assert_close(actual,reference,atol=2e-6,rtol=2e-5)
    del image,actual
    os.environ['GSPLAT_METAL_PROFILE_MODE']='production'
    events=[]
    with backend.profile_kernels(events.append):image=model()['render']
    del image
    event=next(e for e in events if e['name']=='resident_forward')
   row=dict(model=kind,case=case,seconds_per_frame=statistics.median(samples),samples=samples,
     max_sampled_absolute_error=error,profile={key:event[key] for key in (
      'allocated_bytes','allocated_buffers','copy_in_bytes','copy_out_bytes','fixed_tile_id_bytes',
      'dispatches','capacity_retries','cpu_parameter_seconds','intersections')})
   rows.append(row)
   print(kind,case['name'],f"{row['seconds_per_frame']*1e6:.1f} us",row['profile'],flush=True)
   del model
   gc.collect()
 save(args.output,dict(code_sha256=fingerprint(),runtime=runtime(),library=str(args.library) if args.library else None,
                      sampled_quality_tolerance=dict(atol=2e-6,rtol=2e-5),rows=rows))


if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--output',type=Path,required=True)
 p.add_argument('--cases')
 p.add_argument('--models',nargs='+',choices=('cholesky','rs'),default=['cholesky','rs'])
 p.add_argument('--rounds',type=int,default=3)
 p.add_argument('--repeats',type=int,default=8)
 p.add_argument('--library',type=Path)
 args=p.parse_args()
 if min(args.rounds,args.repeats)<1:p.error('Round/frame counts must be positive')
 main(args)

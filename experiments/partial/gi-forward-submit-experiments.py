import ctypes,os,sys,json,statistics
from pathlib import Path
from time import perf_counter
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/"policy-source"))
from gaussianimage import _model,_read_checkpoint
from gsplat import backend
torch.set_num_threads(1)
libc=ctypes.CDLL(None);libc.pthread_set_qos_class_self_np.argtypes=[ctypes.c_uint,ctypes.c_int]
rows=[]
with backend.use_backend('metal'),backend.use_metal_options(wait_mode='spin'),torch.no_grad():
 for kind,path in [('cholesky','runs/kodak-paper-table3/precise/kodim01/gaussian_model.pth.tar'),('rs','runs/performance/dual-forward/kodak-rs50k/gaussian_model.pth.tar')]:
  state,cfg=_read_checkpoint(Path(path));m=_model(cfg,(768,512));m.load_state_dict(state)
  with torch.enable_grad():reference=m()['render'].detach()
  cases=[(mode,qos) for qos in [0x15,0x21] for mode in ['plain','enqueue','unretained','unretained-enqueue']]
  for cycle in range(4):
   for mode,qos in (cases if cycle%2==0 else list(reversed(cases))):
    assert libc.pthread_set_qos_class_self_np(qos,0)==0
    os.environ['GI_SUBMIT_EXPERIMENT']=mode
    for _ in range(20):m()
    torch.testing.assert_close(m()['render'],reference,atol=0,rtol=0)
    start=perf_counter()
    for _ in range(100):m()
    seconds=(perf_counter()-start)/100
    events=[]
    os.environ['GSPLAT_METAL_PROFILE_MODE']='production'
    with backend.profile_kernels(events.append):
     for _ in range(5):m()
    rows.append(dict(model=kind,cycle=cycle,mode=mode,qos=qos,seconds=seconds,diagnostic=events))
    print(kind,cycle,mode,qos,round(seconds*1e6),flush=True)
Path('runs/performance/submission-latency/forward-experiments.json').write_text(json.dumps(rows,indent=2)+'\n')

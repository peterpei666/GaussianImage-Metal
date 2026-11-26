import json,sys,time,shutil
from pathlib import Path
out=Path(__file__).resolve().parent
repo=out.parents[2]
src=Path('/private/tmp/gi-metal-near-exact')
if len(sys.argv)>1:
 name,scene,kind=sys.argv[1:]
 sys.path.insert(0,str(src/name))
 import torch
 from gsplat import backend
 from gsplat.training import MetalTrainer
 from gaussianimage import _model,_read_checkpoint,_load_image
 torch.set_num_threads(1)
 ds='kodak' if scene.startswith('kodim') else 'div2k'
 cp=repo/'runs/paper50k-kodak-div30-operators'/ds/kind/scene
 sd,cfg=_read_checkpoint(cp/'gaussian_model.pth.tar')
 m=_model(cfg,tuple(cfg['size']));m.load_state_dict(sd)
 opt=torch.load(cp/'optimizer-state.pth.tar',weights_only=True)
 m.optimizer.load_state_dict(opt['optimizer']);m.scheduler.load_state_dict(opt['scheduler'])
 image=repo/'dataset'/('kodak' if ds=='kodak' else 'DIV2K_valid_LR_bicubic/X2')/(scene+'.png')
 target=_load_image(image)
 with backend.use_backend('metal'),torch.no_grad():
  start=time.perf_counter()
  with MetalTrainer(m,target) as tr:
   for _ in range(125): tr.step_many(8)
  elapsed=time.perf_counter()-start
 torch.save(dict(state=m.state_dict(),seconds=elapsed,cfg=cfg),out/f'train-{scene}-{kind}-{name}.pt')
else:
 import subprocess
 names=('precise','train-exp','raster-fast','fast','unordered','fast-unordered')
 shutil.copytree(src/'exp',src/'train-exp',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.so'))
 f=src/'train-exp/gsplat/native/metal_2d.inc'
 t=f.read_text().replace('op*precise::exp(-sigma)','op*fast::exp(-sigma)').replace('const float vis = exp(-sigma)', 'const float vis = fast::exp(-sigma)')
 f.write_text(t)
 for scene in ('kodim01','0828x2'):
  for kind in ('cholesky','rs'):
   for name in names:
    subprocess.run([sys.executable,__file__,name,scene,kind],check=True)
   print(scene,kind,'trained',flush=True)
 sys.path.insert(0,str(repo))
 import torch
 from gaussianimage import _model,_load_image
 from gsplat import backend
 torch.set_num_threads(1)
 rows=[]
 with backend.use_backend('metal'),backend.use_metal_options(inference_exp='precise'),torch.no_grad():
  for scene in ('kodim01','0828x2'):
   ds='kodak' if scene.startswith('kodim') else 'DIV2K_valid_LR_bicubic/X2'
   target=_load_image(repo/'dataset'/ds/(scene+'.png'))
   for kind in ('cholesky','rs'):
    a={}
    for name in names:
     data=torch.load(out/f'train-{scene}-{kind}-{name}.pt',weights_only=True)
     m=_model(data['cfg'],tuple(data['cfg']['size']));m.load_state_dict(data['state'])
     im=m()['render'];mse=(im-target).square().mean().item()
     a[name]=dict(seconds=data['seconds'],psnr=-10*__import__('math').log10(mse))
    rows.append(dict(scene=scene,model=kind,results=a))
 print(json.dumps(rows),flush=True)
 (out/'training-quality.json').write_text(json.dumps(rows,indent=2)+'\n')

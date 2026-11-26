from pathlib import Path
import json,sys
out=Path(__file__).resolve().parent
repo=out.parents[2]
sys.path.insert(0,str(repo))
import torch
from gsplat import backend
from gaussianimage import _read_checkpoint,_model,_metrics,_load_image
torch.set_num_threads(1)
rows=[]
with backend.use_backend('metal'),backend.use_metal_options(inference_exp='precise'),torch.no_grad():
 for scene in ('kodak/rs/kodim01','div2k/cholesky/0801x2'):
  dataset,kind,name=scene.split('/')
  target=_load_image(repo/'dataset'/('kodak' if dataset=='kodak' else 'DIV2K_valid_LR_bicubic/X2')/(name+'.png'))
  result={}
  for flavor,p in [('precise',repo/'runs/performance/raster-detail-20261125/full-training'/scene),('fast_exp',out/'full-training'/scene)]:
   sd,cfg=_read_checkpoint(p/'gaussian_model.pth.tar')
   m=_model(cfg,tuple(cfg['size']));m.load_state_dict(sd)
   im=m()['render'];metrics=_metrics(im,target)
   seconds=json.loads((p/'measurement.json').read_text())['phases']['training']['loop_seconds']
   result[flavor]=dict(metrics=metrics,train_seconds=seconds)
  rows.append(dict(scene=scene,results=result,psnr_delta=result['fast_exp']['metrics']['psnr']-result['precise']['metrics']['psnr']))
(out/'full-training-quality.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows,indent=2))

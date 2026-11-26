from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from gaussianimage import _model
from gsplat import backend
torch.set_num_threads(1)
torch.manual_seed(761)
rows=[]
with backend.use_backend('metal'):
 for kind,points,size,degree,optimizer in [
     ('cholesky',9,(37,23),0,'adam'),('rs',17,(23,37),0,'adam'),
     ('3dgs',4,(35,37),0,'adan'),('3dgs',33,(257,129),4,'adan')]:
  m=_model(dict(model=kind,points=points,quantized=False,sh_degree=degree),size)
  if optimizer=='adam':
   m.optimizer=torch.optim.Adam(m.parameters(),lr=.003)
   m.scheduler=torch.optim.lr_scheduler.StepLR(m.optimizer,step_size=2,gamma=.5)
  target=torch.rand(1,3,size[1],size[0])
  for _ in range(2):
   loss,_=m.train_iter(target)
   assert torch.isfinite(loss)
  with torch.no_grad():
   image=m()['render']
   assert image.shape==target.shape and torch.isfinite(image).all()
  rows.append(dict(model=kind,points=points,size=size,sh_degree=degree,optimizer=optimizer,ok=True))
Path(__file__).with_suffix('.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)

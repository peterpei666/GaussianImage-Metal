exec(open('runs/performance/near-exact-20261125/checkpoints.py').read().split('rows=[]')[0])
from gsplat import resident
from gsplat.rendering import MetalRenderer
import gsplat.native
p=root/'kodak/rs/kodim01/gaussian_model.pth.tar'
sd,cfg=_read_checkpoint(p)
m=_model(cfg,tuple(cfg['size'])); m.load_state_dict(sd)
print(resident.__file__,m.quantize)
refs=[torch.load(f'/private/tmp/gi-metal-mse-reduction/{x}-renders.pt',weights_only=True)['kodak/kodim01/rs'] for x in ('256','fast')]
with backend.use_backend('metal'),torch.no_grad():
 for mode in ('precise','fast'):
  with backend.use_metal_options(inference_exp=mode):
   ev=[]
   with backend.profile_kernels(ev.append):
    im=m()['render'].clone()
   print(mode,[x['name'] for x in ev],backend._FAST_INFERENCE_EXP.get(),[(im-q).abs().max().item() for q in refs])
   with MetalRenderer(m) as r:
    r.benchmark_full(8)
    out=r.readback()
    red=r.render()
   if mode=='precise': base=(im,out,red)
   else:
    for x,y in zip((im,out,red),base): print('diff',int(torch.count_nonzero(x-y)),(x-y).abs().max().item())

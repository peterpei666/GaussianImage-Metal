import torch
from gaussianimage import _load_image,_model,_read_checkpoint
from gsplat.backend import use_backend
from gsplat.project_gaussians_2d import project_gaussians_2d
from gsplat.rasterize_sum import rasterize_gaussians_sum

base='runs/reproduction/metal-kodim01'
state,cfg=_read_checkpoint(__import__('pathlib').Path(base)/'step-1000.pth.tar')
target=_load_image('dataset/kodak/kodim01.png')
m=_model(cfg,cfg['size']);m.load_state_dict(state)
def project():
    return project_gaussians_2d(m.get_xyz,m.get_cholesky_elements,m.H,m.W,m.tile_bounds)
results={}
for backend in ('cpu','metal'):
    with use_backend(backend):
        proj=project()
        raw=rasterize_gaussians_sum(*proj[:3], proj[3], proj[4], m.get_features,m._opacity,m.H,m.W,16,16)
        out=raw.clamp(0,1).permute(2,0,1).unsqueeze(0)
        params=(m._xyz,m._cholesky,m._features_dc)
        grad=torch.autograd.grad(torch.nn.functional.mse_loss(out,target), (*params,proj[0],proj[3]))
        results[backend]=(proj,[g.detach() for g in grad])
a, ga=results['cpu'];b,gb=results['metal']
for x,y in zip(a,b):
    dx=(x-y).abs()
    print('projection',tuple(x.shape),dx.max().item(), (dx>1e-5).sum().item())
for i,(x,y) in enumerate(zip(ga,gb)):
    diff=(x-y).abs().flatten()
    print('gradient',i,'rms',diff.square().mean().sqrt().item())
    for ix in torch.topk(diff,3).indices.tolist():
        g=ix//x.shape[1]
        print(ix,g,x.flatten()[ix].item(),y.flatten()[ix].item(), 'L',m.get_cholesky_elements[g].tolist(),
              'xy',a[0][g].tolist(),b[0][g].tolist(),'radius',a[2][g].item(),b[2][g].item(),
              'conic',a[3][g].tolist(),b[3][g].tolist())

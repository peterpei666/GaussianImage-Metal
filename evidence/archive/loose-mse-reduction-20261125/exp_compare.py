import json, shutil, subprocess, sys
from pathlib import Path
out=Path(__file__).resolve().parent
repo=out.parents[2]
src=Path('/private/tmp/gi-metal-mse-reduction')
scenes=('kodak/kodim01','kodak/kodim13','div2k/0801x2','div2k/0828x2')
if len(sys.argv)>1:
    sys.path.insert(0,sys.argv[1])
    import torch
    from gaussianimage import _model,_read_checkpoint
    from gsplat import backend
    torch.set_num_threads(1)
    tensors={}
    with backend.use_backend('metal'),torch.no_grad():
        for scene in scenes:
            dataset,name=scene.split('/')
            for model in ('cholesky','rs'):
                p=repo/'runs/paper50k-kodak-div30-operators'/dataset/model/name/'gaussian_model.pth.tar'
                sd,cfg=_read_checkpoint(p)
                m=_model(cfg,tuple(cfg['size']))
                m.load_state_dict(sd)
                m.eval()
                tensors[f'{scene}/{model}']=m()['render'].clone()
    torch.save(tensors,src/(Path(sys.argv[1]).name+'-renders.pt'))
else:
    shutil.copytree(src/'256',src/'fast',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.so'))
    shader=src/'fast/gsplat/native/metal_2d.inc'
    s=shader.read_text()
    start=s.index('template<bool Cached = false, bool Build = false>')
    end=s.index('inline uint2 raster_quad_pixel',start)
    old='op*exp(-sigma)'
    assert s[start:end].count(old)==1
    shader.write_text(s[:start]+s[start:end].replace(old,'op*fast::exp(-sigma)')+s[end:])
    for flavor in ('256','fast'):
        subprocess.run([sys.executable,__file__,str(src/flavor)],check=True)
    import torch
    import math
    torch.set_num_threads(1)
    base,fast=(torch.load(src/(f+'-renders.pt'),weights_only=True) for f in ('256','fast'))
    report={}
    for scene,a in base.items():
        b=fast[scene]; d=(a-b).double()
        mse=d.square().mean().item()
        report[scene]=dict(changed_floats=int((a!=b).sum()),values=a.numel(),max_abs=d.abs().max().item(),mean_abs=d.abs().mean().item(),rgb8_changed=int(((a*255).round()!=(b*255).round()).sum()),psnr_db=-10*math.log10(mse) if mse else None)
    (out/'render-fast-exp-quality.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)

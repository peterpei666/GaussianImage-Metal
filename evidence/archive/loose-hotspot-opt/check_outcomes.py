import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter

root = Path.cwd()
out = root/"runs/performance/hotspot-opt"
version, run = sys.argv[1], int(sys.argv[2])
source = out/"baseline" if version == "baseline" else root
sys.path.insert(0, str(source))
import torch
from gaussianimage import _model, _load_image, _metrics
from gsplat import backend
from gsplat.training import MetalTrainer
from utils import loss_fn

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
results = {}
for dataset, path in (("kodak","dataset/kodak/kodim01.png"),("div2k","dataset/DIV2K_valid_LR_bicubic/X2/0801x2.png")):
    target = _load_image(Path(path))
    size = target.shape[3], target.shape[2]
    for kind in ("cholesky", "rs", "3dgs") if run == 0 else ("3dgs",):
        torch.manual_seed(1)
        model = _model(dict(model=kind, points=30000, sh_degree=3, quantized=False), size)
        record = {}
        with backend.use_backend("metal"):
            if kind != "3dgs":
                with MetalTrainer(model,target) as trainer:
                    for i in range(1000):
                        trainer.step()
                with torch.no_grad(): image = model()["render"]
                record.update(_metrics(image,target))
                record["render_sha256"]=hashlib.sha256(image.numpy().tobytes()).hexdigest()
                record["weights_sha256"]=hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            else:
                with torch.no_grad():
                    for i in range(8): model()
                    wall=[]
                    for i in range(30):
                        start=perf_counter(); model(); wall.append((perf_counter()-start)*1000)
                record["render_ms"]=wall
                image = model()["render"]
                loss = loss_fn(image, target, model.loss_type)
                loss.backward()
                if run == 0:
                    tensors = {"image":image.detach(), "loss":loss.detach(),
                               "gradient":torch.cat([p.grad.flatten() for p in model.parameters()])}
                    dest=out/(dataset+"-3d-step.pt")
                    if version == "baseline":
                        torch.save(tensors,dest)
                    else:
                        ref=torch.load(dest,weights_only=True)
                        record["errors"]={}
                        for key,value in tensors.items():
                            diff=(value-ref[key]).double()
                            record["errors"][key]={"max_abs":diff.abs().max().item(),"relative_l2":(diff.norm()/ref[key].double().norm()).item()}
                model.optimizer.zero_grad(set_to_none=True)
                for i in range(8): model.train_iter(target)
                wall=[]
                for i in range(30):
                    start=perf_counter(); model.train_iter(target); wall.append((perf_counter()-start)*1000)
                record["train_ms"]=wall
                with torch.no_grad(): record.update(_metrics(model()["render"],target))
        results[dataset+"-"+kind]=record
        print(version,run,dataset,kind,record["psnr"],*[round(statistics.median(record[k]),3) for k in ("render_ms","train_ms") if k in record],flush=True)
        (out/f"outcomes-{version}-{run}.json").write_text(json.dumps(results,indent=2)+"\n")

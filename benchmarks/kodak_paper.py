"""Kodak-24 evaluation matching GaussianImage paper Table 3 (run manually)."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return value


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def main(args):
    import numpy as np
    import torch
    from tqdm import tqdm
    from gaussianimage import _load_image, _model, _metrics, _save_image, _save_checkpoint
    from gsplat.backend import use_backend, use_metal_options
    from gsplat.training import MetalTrainer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    images = [args.dataset/f'kodim{i:02}.png' for i in range(1,25)]
    missing = [str(p) for p in images if not p.is_file()]
    if missing:
        raise ValueError('Missing Kodak images: '+', '.join(missing))
    from PIL import Image
    for path in images:
        with Image.open(path) as im:
            if sorted(im.size) != [512,768]:
                raise ValueError(f'{path}: expected original 768x512 or rotated 512x768, got {im.size}')
    fingerprint = hashlib.sha256()
    for path in sorted((ROOT/'gsplat').glob('*.py')) + sorted((ROOT/'gsplat/native').glob('metal*')):
        fingerprint.update(path.read_bytes())
    fingerprint.update(Path(__file__).read_bytes())
    for name in ('gaussianimage.py','gaussianimage_cholesky.py','gaussianimage_rs.py','utils.py'):
        fingerprint.update((ROOT/name).read_bytes())
    for file in sorted((ROOT/'optimizer').rglob('*.py')):
        fingerprint.update(file.read_bytes())
    config = dict(model=args.model, points=args.points, iterations=args.iterations, lr=args.lr,
                  seed=args.seed, seed_schedule='seed once; continuous torch RNG across images',
                  precision='fp32', math=args.math[0], sorting='stable', render_repeats=args.render_repeats,
                  threads=args.threads, dataset=str(args.dataset.resolve()),
                  image_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
                  implementation_sha256=fingerprint.hexdigest())
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError('Existing output has different settings, data or code; choose a new --output')
    else:
        atomic_json(manifest, config)
    atomic_json(args.output/'environment.json', dict(python=sys.version, torch=torch.__version__,
                macos=platform.mac_ver()[0], git_commit=subprocess.check_output(
                    ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    records = []
    with use_backend('metal'), use_metal_options(math_mode=args.math[0]):
        # Discard compile warmup, preserving the official initialization RNG stream.
        rng = torch.get_rng_state()
        target = _load_image(images[0])
        warm = _model(dict(model=args.model,points=args.points,quantized=False), (768,512))
        if target.shape[-2:] != (512,768):
            warm = _model(dict(model=args.model,points=args.points,quantized=False),
                          (target.shape[-1],target.shape[-2]))
        with MetalTrainer(warm,target) as trainer:
            trainer.step()
        del warm, trainer, target
        torch.set_rng_state(rng)
        for path in images:
            folder = args.output/path.stem
            result_path = folder/'metrics.json'
            if result_path.exists():
                if not (folder/'rng.pt').exists() or not (folder/'gaussian_model.pth.tar').exists():
                    raise ValueError(f'Incomplete completed-image record: {folder}')
                records.append(json.loads(result_path.read_text()))
                torch.set_rng_state(torch.load(folder/'rng.pt',weights_only=True))
                print(f'{path.stem}: using completed result',flush=True)
                continue
            folder.mkdir(exist_ok=True)
            target = _load_image(path)
            size = (target.shape[-1],target.shape[-2])
            model_config = dict(model=args.model,points=args.points,quantized=False,size=size,
                                training_precision='fp32',metal_math=args.math[0],metal_sort='stable')
            model = _model(model_config,size,lr=args.lr)
            # Constructor/target upload and final CPU weight export are outside timer.
            with MetalTrainer(model,target,'fp32') as trainer:
                progress = tqdm(total=args.iterations,desc=path.stem,unit='step')
                started = perf_counter()
                for step in range(1,args.iterations+1):
                    loss, psnr = trainer.step()  # synchronous GPU completion each step
                    if step%10 == 0 or step == args.iterations:
                        progress.set_postfix(loss=f'{loss.item():.7f}',psnr=f'{psnr:.4f}')
                        progress.update(step-progress.n)
                training_seconds = perf_counter()-started
                progress.close()
            model.eval()
            with torch.no_grad():
                output = model()['render']  # quality pass before timing, as upstream
                metrics = _metrics(output,target)
                started = perf_counter()
                for _ in range(args.render_repeats):
                    frame = model()['render']  # complete forward incl. CPU readback/layout
                rendering_seconds = (perf_counter()-started)/args.render_repeats
            with use_metal_options(), torch.no_grad():
                reference = _metrics(model()['render'],target)
            row = dict(reference_psnr=reference['psnr'],reference_ms_ssim=reference['ms_ssim'],image=path.name,width=size[0],height=size[1],**metrics,
                       training_seconds=training_seconds,rendering_seconds=rendering_seconds,
                       rendering_fps=1/rendering_seconds,final_lr=model.optimizer.param_groups[0]['lr'])
            # No disk I/O or quality metrics enter either timing interval.
            _save_checkpoint(folder/'gaussian_model.pth.tar',model_config,model)
            _save_image(folder/'reconstruction.png',output)
            torch.save(torch.get_rng_state(),folder/'rng.pt')
            atomic_json(result_path,row)  # completion marker written last
            records.append(row)
            write_summary(args.output,records,args)
            print(json.dumps(row),flush=True)
        write_summary(args.output,records,args)
    print(f'Completed {len(records)}/24 images. Results: {args.output/"summary.json"}',flush=True)


def write_summary(output, records, args):
    keys = ('psnr','ms_ssim','reference_psnr','reference_ms_ssim','training_seconds','rendering_seconds','rendering_fps')
    means = {k:statistics.mean(r[k] for r in records) for k in keys}
    result = dict(completed_images=len(records),expected_images=24,complete=len(records)==24,
                  means=means,records=records,
                  timing='training loop only; complete model forward with CPU readback; no disk I/O',
                  mean_fps_definition='arithmetic mean of per-image FPS, matching upstream',
                  inverse_mean_render_seconds=1/means['rendering_seconds'])
    if (args.points==30000 and args.iterations==50000 and args.model=='cholesky'
            and args.lr==1e-3 and args.render_repeats==100 and args.seed==1):
        result['paper_table3_kodak'] = dict(psnr=38.57,ms_ssim=0.9961,training_seconds=91.06,rendering_fps=2565,
            source='https://arxiv.org/html/2403.08551v5#S4.T3')
        if len(records)==24:
            result['comparison'] = dict(psnr_delta_db=means['reference_psnr']-38.57,
                training_speed_ratio=91.06/means['training_seconds'],fps_ratio=means['rendering_fps']/2565,
                note='M4 vs V100; Metal returns CPU image; upstream CUDA forward timer has no explicit synchronize')
    atomic_json(output/'summary.json',result)
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--math',nargs='+',choices=('precise','raster-fast','fast'),default=['precise','raster-fast','fast'])
    parser.add_argument('--dry-run',action='store_true',help='Print run plan without training or writing results')
    parser.add_argument('--dataset',type=Path,default=ROOT/'dataset/kodak')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/kodak-paper-table3')
    parser.add_argument('--model',choices=('cholesky','rs'),default='cholesky')
    parser.add_argument('--points',type=positive,default=30000)
    parser.add_argument('--iterations',type=positive,default=50000)
    parser.add_argument('--lr',type=float,default=1e-3)
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--threads',type=positive,default=2)
    parser.add_argument('--render-repeats',type=positive,default=100)
    args=parser.parse_args()
    if args.lr<=0:parser.error('--lr must be positive')
    args.dataset=args.dataset.resolve()
    args.output=args.output.resolve()
    if len(set(args.math)) != len(args.math):parser.error('duplicate math mode')
    if args.dry_run:
        missing=[str(args.dataset/f'kodim{i:02}.png') for i in range(1,25) if not (args.dataset/f'kodim{i:02}.png').is_file()]
        if missing:parser.error('Missing images: '+', '.join(missing))
        print(json.dumps(dict(images=24,math_modes=args.math,points=args.points,iterations=args.iterations,
                              render_repeats=args.render_repeats,output=str(args.output),training_started=False),indent=2))
    elif len(args.math)>1:
        root_output=args.output
        for mode in args.math:
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'--math',mode,
                '--dataset',str(args.dataset),'--output',str(root_output/mode),
                '--model',args.model,'--points',str(args.points),'--iterations',str(args.iterations),
                '--lr',str(args.lr),'--seed',str(args.seed),'--threads',str(args.threads),
                '--render-repeats',str(args.render_repeats)],check=True)
        summaries={mode:json.loads((root_output/mode/'summary.json').read_text()) for mode in args.math}
        baseline=summaries.get('precise')
        comparison={mode:dict(complete=s['complete'],**s['means']) for mode,s in summaries.items()}
        if baseline:
            for mode,row in comparison.items():
                row['reference_psnr_delta_db']=row['reference_psnr']-baseline['means']['reference_psnr']
                row['training_speedup_vs_precise']=baseline['means']['training_seconds']/row['training_seconds']
                row['fps_ratio_vs_precise']=row['rendering_fps']/baseline['means']['rendering_fps']
        atomic_json(root_output/'comparison.json',comparison)
        with (root_output/'comparison.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['math',*next(iter(comparison.values())).keys()])
            writer.writeheader();writer.writerows(dict(math=m,**r) for m,r in comparison.items())
        print(json.dumps(comparison,indent=2),flush=True)
    else:
        main(args)

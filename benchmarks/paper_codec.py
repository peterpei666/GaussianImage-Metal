"""Final RVQ codec, official 50K fit + 50K QAT and 100-forward timing."""
import argparse
from copy import deepcopy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.paper_full_suite import fingerprint, runtime, save, sha256

REFERENCE = {
    4000: dict(bpp=.3221, psnr=25.6631, ms_ssim=.9154, encoding_fps=.00411, decoding_fps=1970.76),
    8000: dict(bpp=.6417, psnr=27.5656, ms_ssim=.9483, encoding_fps=.00473, decoding_fps=1980.54),
}


def atomic_torch_save(torch, value, path):
    temp = path.with_suffix('.tmp')
    torch.save(value, temp)
    temp.replace(path)


def worker(args):
    import numpy as np
    import torch
    from tqdm import tqdm
    from gaussianimage import _load_image, _model, _read_checkpoint, _metrics, _save_checkpoint
    from gsplat import backend

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(1)
    random.seed(1)
    np.random.seed(1)
    images = ([ROOT/'dataset/kodak'/f'kodim{i:02}.png' for i in range(1,25)]
              if args.dataset == 'kodak' else
              [ROOT/'dataset/DIV2K_valid_LR_bicubic/X2'/f'{i:04}x2.png' for i in range(801,901)])
    if args.limit:
        images = images[:args.limit]
    identity = dict(code_sha256=fingerprint(), runtime=runtime(), dataset=args.dataset,
                    points=args.points, iterations=args.iterations, seed=1,
                    inference_exp='fast',inference_sort='unordered',inference_fma=True,
                    images=[dict(path=str(p),sha256=sha256(p)) for p in images],
                    covariance_bits=6, rvq_stages=2, codebook_size=8, kmeans_iterations=5,
                    initializer='Official constructors; sequential QAT RNG across images, persisted on resume.')
    manifest = args.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError('Codec manifest changed; choose a new output directory')
    save(manifest, identity)
    with backend.use_backend('metal'), backend.use_metal_options(inference_exp='fast',inference_sort='unordered'):
        for image_index, image in enumerate(images):
            folder = args.output/image.stem
            result_path = folder/'result.json'
            if result_path.exists():
                result = json.loads(result_path.read_text())
                for name,digest in result['artifacts'].items():
                    if sha256(folder/name) != digest:
                        raise ValueError(f'Codec artifact modified: {folder/name}')
                continuation = torch.load(folder/'continuation.pt',map_location='cpu',weights_only=True)
                torch.set_rng_state(continuation['torch'])
                np.random.set_state(tuple(continuation['numpy'][:1]) +
                                    (np.array(continuation['numpy'][1],dtype=np.uint32),) +
                                    tuple(continuation['numpy'][2:]))
                random.setstate(continuation['python'])
                continue
            fit = folder/'fit'
            if not (fit/'measurement.json').exists():
                subprocess.run([sys.executable,str(ROOT/'benchmarks/paper_full_suite.py'),
                    '--worker','--role','measure','--image',str(image),'--image-index',str(image_index),
                    '--model','cholesky','--points',str(args.points),'--iterations',str(args.iterations),
                    '--train-batch','8','--output',str(fit)],cwd=ROOT,check=True)
            data = json.loads((fit/'measurement.json').read_text())
            if (data['identity']['code_sha256'] != identity['code_sha256']
                    or data['identity']['config']['iterations'] != args.iterations
                    or data['checkpoint_sha256'] != sha256(fit/'gaussian_model.pth.tar')):
                raise ValueError('Pre-fit checkpoint provenance mismatch')
            state, config = _read_checkpoint(fit/'gaussian_model.pth.tar')
            config = dict(config,quantized=True,training_engine='autograd',qat_iterations=args.iterations,
                          covariance_bits=6,rvq_stages=2,codebook_size=8,kmeans_iterations=5)
            target = _load_image(image)
            model = _model(config,tuple(config['size']))
            model.load_state_dict(state,strict=False)
            model._init_data()
            model.train()
            best_psnr = 0
            best = None
            history = []
            progress = tqdm(range(1,args.iterations+1),desc=f'QAT {args.dataset}/{args.points}/{image.stem}')
            started = time.time()
            for iteration in range(1,args.iterations+1):
                loss, psnr = model.train_iter_quantize(target)
                history.append(psnr)
                if best_psnr < psnr:
                    best_psnr = psnr
                    best = deepcopy(model.state_dict())
                with torch.no_grad():
                    if iteration % 10 == 0:
                        progress.set_postfix({'Loss':f'{loss.item():.7f}','PSNR':f'{psnr:.4f}',
                                              'Best PSNR':f'{best_psnr:.4f}'})
                        progress.update(10)
            qat_seconds = time.time()-started
            if progress.n < args.iterations:
                progress.update(args.iterations-progress.n)
            progress.close()
            model.eval()
            with torch.no_grad():
                last = _metrics(model.forward_quantize()['render'],target)
                _save_checkpoint(folder/'gaussian_model.pth.tar',config,model)
                if best is None:
                    raise RuntimeError('QAT produced no positive finite PSNR')
                model.load_state_dict(best)
                frame = model.forward_quantize()
                quality = _metrics(frame['render'],target)
                reported_bpp = sum(float(v) for v in frame['unit_bit'])/(model.W*model.H)
                _save_checkpoint(folder/'gaussian_model.best.pth.tar',config,model)
                started = time.time()
                for _ in range(100):
                    model.forward_quantize()
                seconds = (time.time()-started)/100
                # Product decode from packed attributes is an additional timer.
                encoding = model.compress_wo_ec()
                bpp = float(model.analysis_wo_ec(encoding)['bpp'])
                decoded = model.decompress_wo_ec(encoding)['render']
                torch.testing.assert_close(decoded,frame['render'],atol=2e-6,rtol=2e-5)
                started = time.time()
                for _ in range(100):
                    model.decompress_wo_ec(encoding)
                decode_seconds = (time.time()-started)/100
            np_state = np.random.get_state()
            continuation = dict(torch=torch.get_rng_state(),python=random.getstate(),
                numpy=(np_state[0],np_state[1].tolist(),*np_state[2:]))
            atomic_torch_save(torch,continuation,folder/'continuation.pt')
            atomic_torch_save(torch,history,folder/'training_history.pt')
            artifacts = {name:sha256(folder/name) for name in
                         ('gaussian_model.pth.tar','gaussian_model.best.pth.tar','continuation.pt','training_history.pt')}
            save(result_path,dict(image=image.stem,points=args.points,quality=quality,last_quality=last,
                bpp=bpp,forward_quantize_reported_bpp=reported_bpp,qat_seconds=qat_seconds,
                fit_seconds=data['phases']['training']['loop_seconds'],
                forward_quantize_seconds=seconds,forward_quantize_fps=1/seconds,
                unpacked_attribute_decode_seconds=decode_seconds,unpacked_attribute_decode_fps=1/decode_seconds,
                artifacts=artifacts))
            del model, best, frame, encoding, state, decoded
            collect(args.output.parent.parent,args.iterations)


def collect(output, iterations):
    rows = []
    for dataset in ('kodak','div2k'):
        expected = 24 if dataset == 'kodak' else 100
        for points in (4000,8000):
            files = sorted((output/dataset/str(points)).glob('*/result.json'))
            if not files:
                continue
            results = [json.loads(p.read_text()) for p in files]
            requested = len(json.loads((output/dataset/str(points)/'manifest.json').read_text())['images'])
            mean = lambda fn: sum(fn(r) for r in results)/len(results)
            row = dict(dataset=dataset,points=points,completed=len(results),expected=expected,requested=requested,
                psnr=mean(lambda r:r['quality']['psnr']),ms_ssim=mean(lambda r:r['quality']['ms_ssim']),
                bpp=mean(lambda r:r['bpp']),paper_forward_fps=mean(lambda r:r['forward_quantize_fps']),
                attribute_decode_fps=mean(lambda r:r['unpacked_attribute_decode_fps']),
                encoding_fps_fit_and_qat=mean(lambda r:1/(r['fit_seconds']+r['qat_seconds'])),
                encoding_fps_qat_only=mean(lambda r:1/r['qat_seconds']))
            if dataset=='div2k' and len(results)==expected and iterations==50000:
                ref=REFERENCE[points]
                row.update(paper=ref,psnr_delta_db=row['psnr']-ref['psnr'],
                           ms_ssim_delta=row['ms_ssim']-ref['ms_ssim'],
                           bpp_delta=row['bpp']-ref['bpp'],
                           forward_fps_percent_of_paper=100*row['paper_forward_fps']/ref['decoding_fps'])
            rows.append(row)
    save(output/'comparison.json',dict(groups=rows,
        complete=len(rows)==4 and all(r['completed']==r['requested'] for r in rows),
        codec='Final Cholesky, 6-bit covariance, FP16 positions, 2x8-entry RVQ, K-means=5.',
        timer_source='Official train_quantize.py at d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1, lines 56-100.',
        point_budget_basis='56*N+1728-bit payload matches DIV2K Table 2 low/high bpp to 4 decimals.',
        encoding_scope='Both QAT-only and fit+QAT reported. Published Table 2 does not unambiguously pin this timing scope.',
        attribute_decode_scope='Quantization/packing outside timer; supplemental to official forward_quantize timer.'))
    return rows


def main(args):
    if args.worker:
        worker(args)
        return
    for dataset in ('kodak','div2k'):
        for points in (4000,8000):
            subprocess.run([sys.executable,__file__,'--worker','--dataset',dataset,'--points',str(points),
                '--output',str((args.output/dataset/str(points)).resolve()),
                '--iterations',str(args.iterations),'--limit',str(args.limit)],cwd=ROOT,check=True)
    collect(args.output,args.iterations)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=50000)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--dataset',choices=('kodak','div2k'))
    parser.add_argument('--points',type=int,choices=(4000,8000))
    args=parser.parse_args()
    if args.iterations<1 or args.limit<0: parser.error('Invalid counts')
    main(args)

"""Paper Tables 3 and 5 (+0.5), both datasets/models; explicit Metal deviations."""
import argparse
from contextlib import nullcontext
import ctypes as c
import csv
import hashlib
from functools import lru_cache
from importlib.metadata import version
import json
import os
import platform
from pathlib import Path
import resource
import random
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.live_progress import run_logged


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2)+'\n')
    temp.replace(path)


def fingerprint():
    digest = hashlib.sha256()
    files = list((ROOT/'gsplat').rglob('*')) + list(ROOT.glob('*.py')) + list((ROOT/'benchmarks').glob('*.py')) + list((ROOT/'optimizer').rglob('*.py'))
    for p in sorted(files):
        if p.is_file() and p.suffix in ('.py', '.h', '.inc', '.mm', '.cpp'):
            digest.update(str(p.relative_to(ROOT)).encode()); digest.update(p.read_bytes())
    return digest.hexdigest()


def memory(reset=False):
    from gsplat import backend
    lib = backend._library('metal')
    lib.gi_metal_memory.argtypes = [c.c_int, c.POINTER(c.c_size_t)]
    lib.gi_metal_memory.restype = None
    values = (c.c_size_t*2)()
    lib.gi_metal_memory(reset, values)
    return dict(process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                metal_current_bytes=values[0], metal_observed_peak_bytes=values[1])


def runtime():
    return dict(python=sys.version, macos=platform.mac_ver()[0],
                packages={name:version(name) for name in ('torch','numpy','Pillow','pytorch-msssim')})



@lru_cache(maxsize=1024)
def read_json(path, modified_ns):
    return json.loads(path.read_text())


def worker(args):
    import time
    import torch
    import numpy as np
    from gaussianimage import _load_image, _model, _save_checkpoint, _metrics, _read_checkpoint
    from gsplat import backend
    from gsplat.training import MetalTrainer

    started_ns = time.monotonic_ns()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    os.environ.pop('GSPLAT_METAL_PROFILE_MODE', None)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder/'gaussian_model.pth.tar'
    training_state = folder/'optimizer-state.pth.tar'
    image = Path(args.image)
    config = dict(model=args.model, points=args.points, quantized=False, training_precision=args.precision,
                  metal_math=args.math_mode, metal_sort=args.sort_mode, iterations=args.iterations,
                  train_batch=args.train_batch, seed=1, threads=args.threads,
                  metal_parameter_cache=args.parameter_cache, metal_wait_mode=args.wait_mode,
                  seed_schedule='continuous per dataset/model', image_index=args.image_index)
    config.update(metal_training_exp=args.training_exp, metal_training_reduction=args.training_reduction,
                  metal_inference_exp=args.inference_exp, metal_inference_sort=args.inference_sort,
                  metal_inference_fma=args.inference_exp=='fast', training_engine=args.training_engine)
    config.update(metal_raster=args.raster_mode, raster_semantics='upstream-first-256',
                  training_raster_flags=backend._RASTER_PRESETS[args.raster_mode] if args.precision == 'fp32' else 0)
    target = _load_image(image).contiguous()  # torchvision ToTensor uses contiguous CHW
    config['size'] = [target.shape[-1], target.shape[-2]]
    expected = dict(config=config, image_sha256=sha256(image), code_sha256=fingerprint(), runtime=runtime())
    base = dict(complete=True, role=args.role, pid=os.getpid(), started_ns=started_ns,
                identity=expected, paper_settings_match=args.iterations==50000 and (args.points==30000 or (args.points==70000 and args.model=='cholesky')),
                strict_reproduction=False,
                implementation_differences=['M4/Metal instead of V100/CUDA',
                    'completed CPU output instead of asynchronous CUDA tensor',
                    'fused Metal kernels and CPU activation memoization',
                    'RSS/Metal allocation are not CUDA GPU Mem'],
                environment=dict(python=sys.version, torch=torch.__version__, macos=platform.mac_ver()[0]))
    with backend.use_backend('metal'), backend.use_metal_options(
            math_mode=args.math_mode, sorting=args.sort_mode, wait_mode=args.wait_mode,
            parameter_cache=args.parameter_cache == 'on', inference_exp=args.inference_exp,
            inference_sort=args.inference_sort, training_exp=args.training_exp,
            training_reduction=args.training_reduction, raster_mode=args.raster_mode):
        if args.role == 'measure':
            # Only constructor draws consume RNG in the unquantized upstream run.
            for _ in range(args.image_index):
                torch.rand(args.points, 2)
                if args.model == 'cholesky': torch.rand(args.points, 3)
                else:
                    torch.rand(args.points, 2); torch.rand(args.points, 1)
                torch.rand(args.points, 3)
            # No dummy trainer, diagnostic clone, prepared renderer or batch
            # exists in this process. Startup/JIT are part of its RSS scope.
            memory(True)
            fit_started = perf_counter()
            model = _model(config, tuple(config['size']))
            group = model.optimizer.param_groups[0]
            if (group['lr'] != .001 or tuple(group['betas']) != (.98,.92,.99)
                    or group['eps'] != 1e-8 or group['weight_decay'] != 0
                    or group['no_prox'] or group['max_grad_norm'] != 0
                    or model.scheduler.step_size != 20000 or model.scheduler.gamma != .5):
                raise ValueError('Optimizer/scheduler differ from official setup')
            from tqdm import tqdm
            psnr_list, iter_list = [], []
            model.train()
            manager = (MetalTrainer(model, target, args.precision)
                       if args.training_engine == 'gpu' else nullcontext(None))
            with manager as trainer:
                progress = tqdm(range(1, args.iterations+1), desc='Training progress')
                block_start = perf_counter()
                started = time.time()
                training_blocks = []
                for stop in range(5000, args.iterations+5000, 5000):
                    stop = min(stop, args.iterations)
                    block_first = len(iter_list) + 1
                    while len(iter_list) < stop:
                        count = min(args.train_batch, stop-len(iter_list)) if trainer else 1
                        if trainer:
                            results = [trainer.step()] if count == 1 else trainer.step_many(count)
                        else:
                            results = [model.train_iter(target)]
                        first = len(iter_list)+1
                        for iteration, (loss, psnr) in zip(range(first, first+count), results):
                            psnr_list.append(psnr)
                            iter_list.append(iteration)
                            with torch.no_grad():
                                if iteration % 10 == 0:
                                    progress.set_postfix({"Loss": f"{loss.item():.7f}",
                                                          "PSNR": f"{psnr:.4f},"})
                                    progress.update(10)
                    now = perf_counter()
                    training_blocks.append(dict(first=block_first, last=stop, seconds=now-block_start))
                    block_start = now
                elapsed = time.time()-started
                if progress.n < args.iterations:
                    progress.update(args.iterations-progress.n)
                progress.close()
                expected_lr = .001 * .5**(args.iterations//20000)
                if group['lr'] != expected_lr:
                    raise ValueError('Final learning rate differs from official StepLR schedule')
                training_memory = memory()
                export_started = perf_counter()
            export_seconds = perf_counter()-export_started
            fit_ready_seconds = perf_counter()-fit_started
            # Trainer export is a Metal bridge operation outside both timers.
            with torch.no_grad():
                model.eval()
                quality = _metrics(model()['render'], target)
                started = time.time()
                for _ in range(100):
                    frame = model()
                seconds = (time.time()-started)/100
            workload_memory = memory()
            # Save only after paper timing, matching the upstream order.
            _save_checkpoint(checkpoint, config, model)
            if args.roofline:
                torch.save(dict(optimizer=model.optimizer.state_dict(), scheduler=model.scheduler.state_dict()),
                           training_state)
                base['optimizer_state_sha256'] = sha256(training_state)
            torch.save(dict(iterations=iter_list, psnr=psnr_list), folder/'training_history.pt')
            base.update(phases=dict(
                training=dict(loop_seconds=elapsed, steps=args.iterations,
                              steps_per_second=args.iterations/elapsed, export_seconds=export_seconds,
                              fit_ready_seconds=fit_ready_seconds, final_lr=group['lr'], memory=training_memory, batch=args.train_batch, blocks=training_blocks),
                quality=quality,
                paper_timing=dict(seconds_per_frame=seconds, fps=1/seconds, repeats=100,
                                  warmup='one preceding quality evaluation',
                                  output='completed CPU tensor', cuda_sync_equivalent=False)),
                paper_workload_memory=workload_memory, overall_memory=memory(),
                checkpoint_sha256=sha256(checkpoint), ended_ns=time.monotonic_ns())
            save(folder/'measurement.json', base)
            return

        # Auxiliary diagnostics run in a fresh process, after EVERY scene has
        # completed its official measurement. They cannot alter the main HWM.
        measurement = json.loads((folder/'measurement.json').read_text())
        if measurement['identity'] != expected or measurement['checkpoint_sha256'] != sha256(checkpoint):
            raise ValueError('Measurement/checkpoint provenance mismatch')
        measurement_hash = sha256(folder/'measurement.json')
        state, stored_config = _read_checkpoint(checkpoint)
        optimizer_state = None
        if args.roofline:
            if measurement.get('optimizer_state_sha256') != sha256(training_state):
                raise ValueError('Optimizer state provenance mismatch')
            optimizer_state = torch.load(training_state, map_location='cpu', weights_only=True)
        memory(True)
        events = []
        work = None
        for mode in ('production', 'counters'):
            clone = _model(stored_config, tuple(config['size']))
            clone.load_state_dict(state)
            if optimizer_state is not None:
                # load_state_dict may reuse compatible tensor storage, so each
                # diagnostic mode gets its own independent optimizer snapshot.
                from copy import deepcopy
                clone.optimizer.load_state_dict(deepcopy(optimizer_state['optimizer']))
                clone.scheduler.load_state_dict(optimizer_state['scheduler'])
            os.environ['GSPLAT_METAL_PROFILE_MODE'] = mode
            manager = MetalTrainer(clone, target, args.precision) if args.training_engine == 'gpu' else nullcontext(None)
            with manager as trainer:
                if trainer: trainer.step()
                else: clone.train_iter(target)
                batch = []
                step_count = args.train_batch
                with backend.profile_kernels(batch.append):
                    for _ in range(args.operator_samples):
                        if trainer is None:
                            clone.train_iter(target)
                        elif step_count == 1:
                            trainer.step()
                        else:
                            trainer.step_many(step_count, profile_batches=True)
                if args.roofline and mode == 'production' and trainer is not None:
                    from metal_roofline import capture_training_work
                    # The counts use the last profiled pre-update geometry.
                    work = capture_training_work(trainer)
            events.append(dict(mode=mode, events=batch))
            del clone, trainer
        phases = dict(training_diagnostic=dict(events=events, memory=memory(), work=work,
                                               resumed_optimizer=optimizer_state is not None))
        os.environ.pop('GSPLAT_METAL_PROFILE_MODE', None)
        render_work = None
        if args.roofline:
            from metal_roofline import capture_training_work
            clone = _model(stored_config, tuple(config['size']))
            clone.load_state_dict(state)
            with MetalTrainer(clone, target, args.precision) as trainer:
                trainer.step()
                # Geometry is captured before the first optimizer update on the
                # original weights, using the training projection as a proxy.
                render_work = capture_training_work(trainer)
            del clone, trainer
        del state, target, optimizer_state
        from benchmark_render import benchmark
        memory(True)
        try:
            row = benchmark(checkpoint, image, args)
        except RuntimeError as error:
            if not args.full_gpu_batch or 'non-dense' not in str(error): raise
            args.full_gpu_batch = False
            row = benchmark(checkpoint, image, args)
            row['full_gpu_batch_unavailable'] = str(error)
        if render_work is not None:
            row['work'] = render_work
        phases['render'] = row
        phases['render_memory'] = memory()
        if (sha256(folder/'measurement.json') != measurement_hash or
                sha256(checkpoint) != measurement['checkpoint_sha256'] or
                (args.roofline and sha256(training_state) != measurement['optimizer_state_sha256'])):
            raise ValueError('Diagnostics modified measurement or checkpoint')
        base.update(phases=phases, diagnostic_memory=memory(),
                    measurement_sha256=measurement_hash,
                    checkpoint_sha256=measurement['checkpoint_sha256'], ended_ns=time.monotonic_ns())
        save(folder/'diagnostic.json', base)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(args, jobs, code_hash):
    records, flat = [], []
    diagnostic_count = 0
    for ds, kind, image_index, image in jobs:
        folder = args.output/ds/kind/image.stem
        path = folder/'measurement.json'
        if not path.exists(): continue
        record = read_json(path, path.stat().st_mtime_ns)
        if (not record['complete'] or record['role'] != 'measure'
                or record['identity']['code_sha256'] != code_hash):
            raise ValueError(f'Invalid measurement: {path}')
        result = dict(record, dataset=ds, model=kind, image=image.name)
        diagnostic = folder/'diagnostic.json'
        if diagnostic.exists():
            aux = read_json(diagnostic, diagnostic.stat().st_mtime_ns)
            if (aux['role'] != 'diagnose' or not aux['complete'] or aux['identity'] != record['identity']
                    or aux['measurement_sha256'] != sha256(path)
                    or aux['checkpoint_sha256'] != record['checkpoint_sha256']
                    or aux['pid'] == record['pid'] or aux['started_ns'] <= record['ended_ns']):
                raise ValueError(f'Invalid diagnostic isolation: {diagnostic}')
            result['diagnostics'] = aux
            diagnostic_count += 1
        result_path = folder/'result.json'
        newest = max(path.stat().st_mtime_ns, diagnostic.stat().st_mtime_ns if diagnostic.exists() else 0)
        if not result_path.exists() or result_path.stat().st_mtime_ns < newest:
            save(result_path, result)
        records.append(result)
        primary = record['overall_memory']
        flat.append(dict(dataset=ds, model=kind, image=image.name,
                         result_file=str(Path(ds)/kind/image.stem/'result.json'),
                         psnr=record['phases']['quality']['psnr'],
                         ms_ssim=record['phases']['quality']['ms_ssim'],
                         training_seconds=record['phases']['training']['loop_seconds'],
                         training_ready_seconds=record['phases']['training']['fit_ready_seconds'],
                         training_export_seconds=record['phases']['training']['export_seconds'],
                         full_fps=record['phases']['paper_timing']['fps'],
                         process_peak_rss_bytes=primary['process_lifetime_peak_rss_bytes'],
                         metal_peak_bytes=primary['metal_observed_peak_bytes'],
                         measurement_pid=record['pid'], diagnostics_complete=diagnostic.exists()))
    groups = {}
    for ds in ('kodak', 'div2k'):
        for kind in ('cholesky','rs'):
            rows = [r for r in flat if r['dataset']==ds and r['model']==kind]
            if rows:
                expected = sum(job[0] == ds and job[1] == kind for job in jobs)
                groups[f'{ds}/{kind}'] = dict(completed=len(rows), expected=expected,
                    mean_image_fps=statistics.mean(r['full_fps'] for r in rows),
                    inverse_mean_latency_fps=1/statistics.mean(1/r['full_fps'] for r in rows),
                    mean_psnr=statistics.mean(r['psnr'] for r in rows),
                    mean_ms_ssim=statistics.mean(r['ms_ssim'] for r in rows),
                    mean_training_seconds=statistics.mean(r['training_seconds'] for r in rows),
                    mean_training_ready_seconds=statistics.mean(r['training_ready_seconds'] for r in rows),
                    mean_training_export_seconds=statistics.mean(r['training_export_seconds'] for r in rows),
                    max_process_peak_rss_bytes=max(r['process_peak_rss_bytes'] for r in rows),
                    max_metal_observed_peak_bytes=max(r['metal_peak_bytes'] for r in rows))
    diagnostics_complete = diagnostic_count == len(jobs)
    only_measure = getattr(args, 'measure_only', False) or getattr(args, 'phase', 'all') == 'measure'
    summary = dict(complete=len(records)==len(jobs) and (only_measure or diagnostics_complete),
                   measurements_complete=len(records)==len(jobs),
                   diagnostics_complete=diagnostics_complete, full_corpus=args.limit==0 and not getattr(args, 'cases', None),
                   memory_source='measurement.json overall_memory ONLY; excludes all diagnostics',
                   groups=groups, records=flat)
    save(args.output/'summary.json', summary)
    if flat:
        with (args.output/'summary.csv').open('w', newline='') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader(); writer.writerows(flat)
    return summary


def main(args):
    images = {'kodak': [args.kodak/f'kodim{i:02d}.png' for i in range(1,25)],
              'div2k': [args.div2k/f'{i:04d}x2.png' for i in range(801,901)]}
    images = {name: paths for name, paths in images.items() if name in getattr(args, 'datasets', ('kodak','div2k'))}
    missing = [str(p) for group in images.values() for p in group if not p.is_file()]
    if missing: raise FileNotFoundError('Missing dataset images: '+', '.join(missing))
    from PIL import Image
    for dataset, paths in images.items():
        for path in paths:
            with Image.open(path) as im:
                if im.mode != 'RGB' or im.format != 'PNG':
                    raise ValueError(f'Expected original RGB PNG: {path}, got {im.mode}/{im.format}')
                if dataset=='kodak' and sorted(im.size)!=[512,768]: raise ValueError(f'Invalid Kodak size: {path}')
                if dataset=='div2k' and not (408<=min(im.size)<=1020 and max(im.size)<=1020): raise ValueError(f'Invalid DIV2K X2 size: {path}')
    cases = set(args.cases.split(',')) if args.cases else None
    jobs = [(ds, model, i, image) for ds, paths in images.items() for model in args.models
            for i,image in enumerate(paths[:args.limit or None]) if cases is None or image.stem in cases]
    if cases and cases != {job[3].stem for job in jobs}:
        raise ValueError('Some requested cases were not found')
    reference = json.loads((ROOT/'benchmarks/paper_reference/source.json').read_text())
    for name, digest in reference['sha256'].items():
        if hashlib.sha256((ROOT/'benchmarks/paper_reference'/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Official reference modified: {name}')
    identity = dict(runtime=runtime(), isolation='all measurements first; separate fresh diagnostic processes second', paper_timer=dict(rounds=1, repeats=100, preceding_evaluations=1),
                    adan=dict(betas=[0.98,0.92,0.99],eps=1e-8,weight_decay=0), upstream_reference=reference, strict_reproduction=False, protocol='Final L2 accumulated-blending models with +0.5 covariance offset; reference row depends on point count, model and dataset.',
                    points=args.points, models=args.models, cases=args.cases, training_engine=args.training_engine,
                    iterations=args.iterations, loss='L2', optimizer='Adan', lr=.001,
                    lr_decay='halve every 20000 steps', seed='1 once per dataset/model, continuous CPU constructor RNG stream',
                    math=args.math_mode, sorting=args.sort_mode,
                    metal_settings=dict(training_exp=args.training_exp, training_reduction=args.training_reduction,
                        inference_exp=args.inference_exp, inference_sort=args.inference_sort,
                        inference_fma=args.inference_exp=='fast', parameter_cache=args.parameter_cache,
                        raster_mode=args.raster_mode, raster_semantics='upstream-first-256'),
                    precision=args.precision, threads=args.threads,
                    wait_mode=args.wait_mode, rounds=args.rounds, repeats=100, warmup=args.warmup,
                    train_batch=args.train_batch, operator_samples=args.operator_samples, roofline=args.roofline,
                    peak_fp32_tflops=args.peak_fp32_tflops, peak_dram_gbs=args.peak_dram_gbs,
                    full_gpu_batch=args.full_gpu_batch, batch=args.batch, batches=args.batches,
                    datasets={k:[dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in v] for k,v in images.items()},
                    code_sha256=fingerprint(), jobs=len(jobs), full_corpus=args.limit==0 and not args.cases,
                    paper_url='https://arxiv.org/html/2403.08551v5#S4.T3')
    if args.dry_run:
        print(json.dumps(dict(identity=identity, training_started=False),indent=2));return
    manifest=args.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:
        raise ValueError('Output manifest differs; select a new --output')
    save(manifest,identity)
    phase = 'measure' if args.measure_only else args.phase
    roles = [('measure','measurement.json')] if phase != 'diagnose' else []
    if phase != 'measure': roles.append(('diagnose','diagnostic.json'))
    if phase == 'diagnose' and any(not (args.output/ds/model/image.stem/'measurement.json').exists()
                                   for ds,model,_,image in jobs):
        raise ValueError('All measurements must exist before diagnostics')
    for role, filename in roles:
        # This loop order forbids any auxiliary GPU workload before all official
        # measurements finish, including measurements on the other dataset.
        for index,(ds,model,image_index,image) in enumerate(jobs,1):
            folder=args.output/ds/model/image.stem
            destination=folder/filename
            if not destination.exists():
                folder.mkdir(parents=True,exist_ok=True)
                command=[sys.executable,str(Path(__file__).resolve()),'--worker','--role',role,
                         '--image',str(image.resolve()),'--model',model,'--image-index',str(image_index),
                         '--output',str(folder.resolve())]
                for key in ('iterations','threads','rounds','warmup','batch','batches','wait_mode','train_batch','operator_samples',
                            'points','precision','training_engine','math_mode','sort_mode','training_exp',
                            'training_reduction','inference_exp','inference_sort','parameter_cache','raster_mode'):
                    command += ['--'+key.replace('_','-'),str(getattr(args,key))]
                if args.full_gpu_batch: command+=['--full-gpu-batch']
                if args.roofline: command+=['--roofline']
                print(f'[{role} {index}/{len(jobs)}] {ds}/{model}/{image.stem}',flush=True)
                run_logged(command,folder/f'{role}.log',cwd=ROOT)
            collect(args, jobs, identity['code_sha256'])
    if args.roofline:
        from metal_roofline import summarize_run
        summarize_run(args.output, args.peak_fp32_tflops, args.peak_dram_gbs)
    print(f'Saved {args.output / "summary.json"}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'runs/paper-tables3-5-30k')
    p.add_argument('--kodak',type=Path,default=ROOT/'dataset/kodak')
    p.add_argument('--div2k',type=Path,default=ROOT/'dataset/DIV2K_valid_LR_bicubic/X2')
    p.add_argument('--datasets', nargs='+', choices=('kodak','div2k'), default=['kodak','div2k'])
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--limit',type=int,default=0,help='Smoke subset per dataset, 0 means complete corpus')
    p.add_argument('--points',type=int,default=30000)
    p.add_argument('--models',nargs='+',choices=('cholesky','rs'),default=['cholesky','rs'])
    p.add_argument('--cases',help='Comma-separated image stems for supplemental runs')
    p.add_argument('--measure-only',action='store_true')
    p.add_argument('--phase', choices=('all','measure','diagnose'), default='all')
    p.add_argument('--training-engine',choices=('gpu','autograd'),default='gpu')
    p.add_argument('--precision',choices=('fp32','bf16'),default='fp32')
    p.add_argument('--math-mode',choices=('precise','raster-fast','fast'),default='precise')
    p.add_argument('--sort-mode',choices=('stable','unordered'),default='stable')
    p.add_argument('--training-exp',choices=('precise','fast'),default='precise')
    p.add_argument('--training-reduction',choices=('stable','compact'),default='compact')
    p.add_argument('--inference-exp',choices=('precise','fast'),default='fast')
    p.add_argument('--inference-sort',choices=('stable','unordered'),default='unordered')
    p.add_argument('--parameter-cache',choices=('on','off'),default='on')
    p.add_argument('--raster-mode', choices=('legacy','ellipse','subgroup16','ballot','balanced'), default='balanced')
    p.add_argument('--iterations',type=int,default=50000)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--train-batch', type=int, choices=(1, 4, 8, 16), default=1)
    p.add_argument('--operator-samples', type=int, default=10, help='Training submissions per diagnostic mode')
    p.add_argument('--roofline', action='store_true', help='Model per-operator FP32 work and logical buffer traffic')
    p.add_argument('--peak-fp32-tflops', type=float, default=4.0, help='Assumed FP32 arithmetic peak')
    p.add_argument('--peak-dram-gbs', type=float, default=120.0, help='Unified-memory peak in decimal GB/s')
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--warmup',type=int,default=100)
    p.add_argument('--batch',type=int,default=100)
    p.add_argument('--batches',type=int,default=10)
    p.add_argument('--wait-mode',choices=('blocking','spin'),default='blocking')
    p.add_argument('--full-gpu-batch',action='store_true')
    p.add_argument('--role',choices=('measure','diagnose'),default='measure',help=argparse.SUPPRESS)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--image',help=argparse.SUPPRESS)
    p.add_argument('--image-index',type=int,default=0,help=argparse.SUPPRESS)
    p.add_argument('--model',choices=('cholesky','rs'),help=argparse.SUPPRESS)
    args=p.parse_args()
    args.paper=True;args.repeats=100;args.breakdown=True
    if min(args.points,args.iterations,args.threads,args.rounds,args.batch,args.batches,args.operator_samples)<1 or min(args.limit,args.warmup)<0:p.error('Invalid counts')
    if not (args.peak_fp32_tflops > 0 and args.peak_dram_gbs > 0): p.error('Peak rates must be positive')
    if args.precision == 'bf16' and args.training_engine != 'gpu': p.error('BF16 requires GPU training')
    if args.worker:worker(args)
    else:main(args)

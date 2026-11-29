#!/usr/bin/env python3
"""Reproduce the final 15-profile Metal benchmark, reuse inference weights, and audit reports."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
from importlib.metadata import version
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PROTOCOL = "gaussianimage-metal-paper-v3"
SOURCE_ARCHIVE = "0d7db5bdf5c719e3de946e0fc45e77321db5774c"
PAPER = "https://arxiv.org/html/2403.08551v5"
BASE = dict(precision="fp32", math_mode="precise", sort_mode="stable", training_exp="precise",
            training_reduction="compact", inference_exp="fast", inference_sort="unordered",
            parameter_cache="on", wait_mode="blocking", train_batch=16, raster_mode="balanced")
PROFILES = {
    "current": {}, "single-step": dict(train_batch=1), "batch-4": dict(train_batch=4),
    "batch-8": dict(train_batch=8), "stable-reduction": dict(training_reduction="stable"),
    "training-fast-exp": dict(training_exp="fast"), "raster-fast": dict(math_mode="raster-fast"),
    "full-fast": dict(math_mode="fast"), "unordered-training": dict(sort_mode="unordered"),
    "fast-combined": dict(math_mode="fast", sort_mode="unordered", training_exp="fast"),
    "bf16": dict(precision="bf16", train_batch=1), "legacy-raster": dict(raster_mode="legacy"),
    "ellipse-only": dict(raster_mode="ellipse"), "subgroup16-only": dict(raster_mode="subgroup16"),
    "ballot-only": dict(raster_mode="ballot"),
}
TABLES = {"table1": dict(points=70000, models=["cholesky"], datasets=["kodak", "div2k"]),
          "table3": dict(points=30000, models=["cholesky", "rs"], datasets=["kodak"])}
REFERENCES = {
    (70000, "kodak/cholesky"): dict(table="1", psnr=44.08, ms_ssim=.9985, training_seconds=106.59, fps=2092.17),
    (70000, "div2k/cholesky"): dict(table="1", psnr=39.53, ms_ssim=.9975, training_seconds=120.76, fps=1737.60),
    (30000, "kodak/cholesky"): dict(table="3", psnr=38.57, ms_ssim=.9961, training_seconds=91.06, fps=2565),
    (30000, "kodak/rs"): dict(table="3", psnr=38.83, ms_ssim=.9964, training_seconds=98.55, fps=2321),
}
SOURCES = ("current", "fast-combined")
VARIANTS = {"fast-reference": dict(inference_exp="fast", inference_sort="unordered"),
            "stable-render": dict(inference_exp="fast", inference_sort="stable"),
            "precise-render": dict(inference_exp="precise", inference_sort="stable")}


def load(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""): digest.update(block)
    return digest.hexdigest()


def fingerprint():
    paths = [*ROOT.glob("*.py"), *(ROOT/"gsplat").rglob("*"), Path(__file__), ROOT/"requirements.txt"]
    digest = hashlib.sha256()
    for p in sorted(set(paths)):
        if p.is_file() and p.suffix in (".py", ".h", ".inc", ".mm", ".cpp", ".txt"):
            digest.update(str(p.relative_to(ROOT)).encode()); digest.update(p.read_bytes())
    return digest.hexdigest()


def runtime():
    return dict(python=sys.version, macos=platform.mac_ver()[0], machine=platform.machine(),
                compiler=os.environ.get("CXX", "c++"),
                packages={name: version(name) for name in ("torch", "numpy", "Pillow", "pytorch-msssim")})


def memory(reset=False):
    import ctypes as c
    from gsplat import backend
    lib = backend._library('metal')
    lib.gi_metal_memory.argtypes = [c.c_int, c.POINTER(c.c_size_t)]
    lib.gi_metal_memory.restype = None
    values = (c.c_size_t*2)()
    lib.gi_metal_memory(reset, values)
    return dict(process_lifetime_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                metal_current_bytes=values[0], metal_observed_peak_bytes=values[1])



def run_logged(command, log_path, *, cwd, stream=None):
    target = stream if stream is not None else getattr(sys.stderr, 'buffer', sys.stderr)
    with log_path.open('wb') as log, subprocess.Popen(
            command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            while chunk := process.stdout.read1(65536):
                log.write(chunk)
                log.flush()
                try:
                    target.write(chunk)
                except TypeError:
                    target.write(chunk.decode('utf-8',errors='replace'))
                target.flush()
            result = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if result:
        raise subprocess.CalledProcessError(result,command)




@contextmanager
def run_lock(output):
    import fcntl
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.suite.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another experiment is running in {output}') from error
        try:
            yield
        finally:
            fcntl.flock(lock,fcntl.LOCK_UN)


def inventory(args):
    """Validate the requested corpus; a smoke/subset needs only its selected files."""
    from PIL import Image
    needed = {d for table in args.tables for d in TABLES[table]['datasets']}
    limit = 1 if args.smoke else args.limit
    datasets = {}
    for name in ('kodak', 'div2k'):
        if name not in needed: continue
        paths = ([args.kodak/f'kodim{i:02d}.png' for i in range(1, 25)] if name == 'kodak'
                 else [args.div2k/f'{i:04d}x2.png' for i in range(801, 901)])
        rows = []
        for index, path in enumerate(paths[:limit or None]):
            with Image.open(path) as im:
                if im.format != 'PNG' or im.mode != 'RGB':
                    raise ValueError(f'Expected original RGB PNG: {path}')
                if name == 'kodak' and sorted(im.size) != [512, 768]:
                    raise ValueError(f'Invalid Kodak dimensions: {path}')
                if name == 'div2k' and not (408 <= min(im.size) <= max(im.size) <= 1020):
                    raise ValueError(f'Invalid DIV2K X2 dimensions: {path}')
                size = list(im.size)
            rows.append(dict(path=str(path.resolve()), sha256=sha256(path), index=index, size=size))
        datasets[name] = rows
    return datasets


def plan(args, datasets):
    profiles = list(PROFILES) if args.profiles == ['all'] else list(dict.fromkeys(args.profiles))
    jobs = []
    for profile in profiles:
        for table in args.tables:
            spec = TABLES[table]
            for dataset in spec['datasets']:
                for model in spec['models']:
                    for image in datasets[dataset]:
                        jobs.append(dict(id=f"{profile}/{table}/{dataset}/{model}/{Path(image['path']).stem}",
                            profile=profile, table=table, dataset=dataset, model=model, points=spec['points'],
                            image=image, options={**BASE, **PROFILES[profile]},
                            iterations=16 if args.smoke else 50000, threads=args.threads))
    borrowed = sum(j['profile'] in SOURCES for j in jobs)
    return dict(protocol=PROTOCOL, identity=dict(code_sha256=fingerprint(), runtime=runtime()),
                profiles=profiles, tables=args.tables, smoke=args.smoke,
                full_corpus=not args.smoke and args.limit == 0,
                scenes=len(jobs), training_steps=sum(j['iterations'] for j in jobs),
                inference_checkpoints=borrowed, inference_measurements=3*borrowed, inference_training_steps=0,
                datasets=datasets, jobs=jobs, raster_semantics='upstream-first-256',
                strict_reproduction=False, paper_url=PAPER,
                excluded=['autograd', 'uncached-activations', 'spin-wait', 'auxiliary diagnostics',
                          'QAT/codec', '24MP historical experiments', 'DIV2K 30K quality-only rows'])


def configure(options):
    from gsplat.backend import use_metal_options
    return use_metal_options(math_mode=options['math_mode'], sorting=options['sort_mode'],
        training_exp=options['training_exp'], training_reduction=options['training_reduction'],
        inference_exp=options['inference_exp'], inference_sort=options['inference_sort'],
        parameter_cache=options['parameter_cache'] == 'on', wait_mode=options['wait_mode'],
        raster_mode=options['raster_mode'])


def config_for(job):
    o = job['options']
    from gsplat.backend import _RASTER_PRESETS
    return dict(model=job['model'], points=job['points'], size=job['image']['size'], quantized=False,
        iterations=job['iterations'], seed=1, image_index=job['image']['index'], threads=job['threads'],
        seed_schedule='continuous per dataset/model', training_engine='gpu', train_batch=o['train_batch'],
        training_precision=o['precision'], metal_math=o['math_mode'], metal_sort=o['sort_mode'],
        metal_training_exp=o['training_exp'], metal_training_reduction=o['training_reduction'],
        metal_inference_exp=o['inference_exp'], metal_inference_sort=o['inference_sort'],
        metal_inference_fma=o['inference_exp'] == 'fast', metal_parameter_cache=o['parameter_cache'],
        metal_wait_mode=o['wait_mode'], metal_raster=o['raster_mode'], raster_semantics='upstream-first-256',
        training_raster_flags=_RASTER_PRESETS[o['raster_mode']] if o['precision'] == 'fp32' else 0)


def expected_identity(job, manifest):
    return dict(**manifest['identity'], image_sha256=job['image']['sha256'], config=config_for(job))


def check_metrics(phases):
    train = phases['training']; quality = phases['quality']; timing = phases['paper_timing']
    if not all(math.isfinite(v) for v in (train['loop_seconds'], quality['psnr'], quality['ms_ssim'], timing['fps'])):
        raise ValueError('Non-finite final metrics')
    if train['loop_seconds'] <= 0 or timing['fps'] <= 0 or timing['repeats'] != 100:
        raise ValueError('Invalid timing boundary')
    if not math.isclose(train['final_lr'], .001 * .5**(train['steps']//20000), rel_tol=1e-12):
        raise ValueError('Incorrect final StepLR state')
    expected_first = 1
    for block in train['blocks']:
        if block['first'] != expected_first or block['last'] != min(expected_first+4999, train['steps']) or block['seconds'] <= 0:
            raise ValueError('Missing or overlapping training block')
        expected_first = block['last']+1
    if expected_first != train['steps']+1:
        raise ValueError('Incomplete training block coverage')


def valid_measurement(root, job, manifest):
    folder = root/job['id']; path = folder/'measurement.json'
    if not path.exists(): return None
    record = load(path)
    if (not record['complete'] or record['job'] != job or record['role'] != 'measure'
            or record['identity'] != expected_identity(job, manifest)
            or record['checkpoint_sha256'] != sha256(folder/'gaussian_model.pth.tar')
            or sha256(job['image']['path']) != job['image']['sha256']
            or record['phases']['training']['steps'] != job['iterations']):
        raise ValueError(f'Measurement/checkpoint/input mismatch: {path}')
    check_metrics(record['phases'])
    return record


def valid_inference(root, job, manifest):
    path = root/job['id']/'inference.json'
    if not path.exists(): return None
    record = load(path); folder = path.parent
    if (not record['complete'] or record['job'] != job or record['training_steps'] != 0
            or record['identity'] != expected_identity(job, manifest)
            or record['source_measurement_sha256'] != sha256(folder/'measurement.json')
            or record['checkpoint_sha256'] != sha256(folder/'gaussian_model.pth.tar')
            or sha256(job['image']['path']) != job['image']['sha256']
            or set(record['variants']) != set(VARIANTS)):
        raise ValueError(f'Inference provenance mismatch: {path}')
    for value in record['variants'].values():
        if value['fps'] <= 0 or not all(math.isfinite(value[k]) for k in ('fps', 'seconds_per_frame')):
            raise ValueError(f'Invalid inference timing: {path}')
        if not all(math.isfinite(value['quality'][k]) for k in ('psnr', 'ms_ssim')):
            raise ValueError(f'Invalid inference quality: {path}')
    return record


def train_worker(root, job, manifest):
    import numpy as np
    import torch
    from tqdm import tqdm
    from gaussianimage import _load_image, _model, _metrics, _save_checkpoint
    from gsplat.backend import use_backend
    from gsplat.training import MetalTrainer
    config = config_for(job); o = job['options']; folder = root/job['id']
    target = _load_image(Path(job['image']['path'])).contiguous()
    random.seed(1); np.random.seed(1); torch.manual_seed(1)
    # Reproduce upstream constructor RNG consumption for earlier images of this group.
    for _ in range(job['image']['index']):
        torch.rand(job['points'], 2)
        if job['model'] == 'cholesky': torch.rand(job['points'], 3)
        else:
            torch.rand(job['points'], 2); torch.rand(job['points'], 1)
        torch.rand(job['points'], 3)
    with use_backend('metal'), configure(o):
        memory(True)
        fit_started = time.perf_counter()
        model = _model(config, tuple(config['size']))
        group = model.optimizer.param_groups[0]
        if (group['lr'] != .001 or tuple(group['betas']) != (.98, .92, .99) or group['eps'] != 1e-8
                or group['weight_decay'] != 0 or group['no_prox'] or group['max_grad_norm'] != 0
                or model.scheduler.step_size != 20000 or model.scheduler.gamma != .5):
            raise ValueError('Optimizer/scheduler differ from the official setup')
        model.train(); psnrs, iterations, blocks = [], [], []
        with MetalTrainer(model, target, o['precision']) as trainer:
            progress = tqdm(total=job['iterations'], desc=job['id'])
            block_start = time.perf_counter(); started = time.time()
            try:
                for stop in range(5000, job['iterations']+5000, 5000):
                    stop = min(stop, job['iterations']); first = len(iterations)+1
                    while len(iterations) < stop:
                        count = min(o['train_batch'], stop-len(iterations))
                        results = [trainer.step()] if count == 1 else trainer.step_many(count)
                        for loss, psnr in results:
                            iterations.append(len(iterations)+1); psnrs.append(psnr)
                            if iterations[-1] % 10 == 0:
                                progress.set_postfix(Loss=f'{loss.item():.7f}', PSNR=f'{psnr:.4f}')
                                progress.update(10)
                    now = time.perf_counter()
                    blocks.append(dict(first=first, last=stop, seconds=now-block_start)); block_start = now
                elapsed = time.time()-started
                progress.update(job['iterations']-progress.n)
            finally:
                progress.close()
            training_memory = memory(); export_started = time.perf_counter()
        export_seconds = time.perf_counter()-export_started; ready = time.perf_counter()-fit_started
        with torch.no_grad():
            model.eval(); quality = _metrics(model()['render'], target)
            started = time.time()
            for _ in range(100): frame = model()
            seconds = (time.time()-started)/100
        overall = memory()
        phases = dict(training=dict(loop_seconds=elapsed, steps=job['iterations'],
            steps_per_second=job['iterations']/elapsed, export_seconds=export_seconds, fit_ready_seconds=ready,
            final_lr=group['lr'], memory=training_memory, batch=o['train_batch'], blocks=blocks),
            quality=quality, paper_timing=dict(seconds_per_frame=seconds, fps=1/seconds, repeats=100,
                warmup='one preceding quality evaluation', output='completed CPU tensor', cuda_sync_equivalent=False))
        check_metrics(phases)
        checkpoint = folder/'gaussian_model.pth.tar'
        _save_checkpoint(checkpoint, config, model)
        torch.save(dict(iterations=iterations, psnr=psnrs), folder/'training_history.pt')
        save(folder/'measurement.json', dict(complete=True, role='measure', pid=os.getpid(), job=job,
            identity=expected_identity(job, manifest), checkpoint_sha256=sha256(checkpoint),
            strict_reproduction=False, overall_memory=overall, phases=phases))


def inference_worker(root, job, manifest):
    import torch
    from gaussianimage import _load_image, _model, _metrics, _read_checkpoint
    from gsplat.backend import use_backend
    measurement = valid_measurement(root, job, manifest)
    if measurement is None: raise ValueError('Source training measurement is missing')
    folder = root/job['id']; path = folder/'measurement.json'; checkpoint = folder/'gaussian_model.pth.tar'
    measurement_hash = sha256(path); weight_hash = sha256(checkpoint)
    state, config = _read_checkpoint(checkpoint)
    if config != config_for(job): raise ValueError('Checkpoint config mismatch')
    target = _load_image(Path(job['image']['path'])).contiguous(); variants = {}
    names = list(VARIANTS); offset = job['image']['index'] % len(names); order = names[offset:]+names[:offset]
    for name in order:
        with use_backend('metal'), configure({**job['options'], **VARIANTS[name]}), torch.no_grad():
            model = _model(config, tuple(config['size'])); model.load_state_dict(state); model.eval()
            quality = _metrics(model()['render'], target)
            started = time.time()
            for _ in range(100): frame = model()
            seconds = (time.time()-started)/100
            variants[name] = dict(quality=quality, seconds_per_frame=seconds, fps=1/seconds)
            del frame, model
    for key in ('psnr', 'ms_ssim'):
        if abs(variants['fast-reference']['quality'][key]-measurement['phases']['quality'][key]) > 1e-6:
            raise ValueError(f'Source checkpoint fails to reproduce {key}')
    if sha256(path) != measurement_hash or sha256(checkpoint) != weight_hash:
        raise ValueError('Inference modified training evidence')
    save(folder/'inference.json', dict(complete=True, job=job, pid=os.getpid(), order=order,
        identity=expected_identity(job, manifest), source_measurement_sha256=measurement_hash,
        checkpoint_sha256=weight_hash, training_steps=0, variants=variants))


def archive_fingerprints():
    """Verify historical evidence against immutable Git source, without executing old scripts."""
    try:
        archive = subprocess.check_output(['git', 'archive', SOURCE_ARCHIVE], cwd=ROOT)
    except subprocess.CalledProcessError as error:
        raise ValueError(f'Historical audit needs Git commit {SOURCE_ARCHIVE}; use a checkout containing its history') from error
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        files = {m.name: tree.extractfile(m).read() for m in tree.getmembers() if m.isfile()}
    digest = hashlib.sha256()
    for name, content in sorted(files.items()):
        included = (name.startswith('gsplat/') or (name.count('/') == 0 and name.endswith('.py'))
                    or (name.startswith('benchmarks/') and name.count('/') == 1 and name.endswith('.py'))
                    or (name.startswith('optimizer/') and name.endswith('.py')))
        if included and Path(name).suffix in ('.py', '.h', '.inc', '.mm', '.cpp'):
            digest.update(name.encode()); digest.update(content)
    driver_hash = hashlib.sha256(files['benchmarks/continuations/paper_20261129.py']).hexdigest()
    return digest.hexdigest(), driver_hash


def legacy_records(root):
    """Read the completed 2026-11-29 run; never modify its measurements or source hashes."""
    old = load(root/'mainline_manifest.json')
    source_hash, driver_hash = archive_fingerprints()
    if source_hash != old['code_sha256']:
        raise ValueError('Historical measured source does not match its archived Git source')
    for images in old['datasets'].values():
        for image in images:
            if sha256(image['path']) != image['sha256']: raise ValueError('Historical input changed')
    jobs, training, inference = [], [], []
    profiles = list(dict.fromkeys(s['profile'] for s in old['stages']))
    if set(profiles) != set(PROFILES): raise ValueError('Expected the completed 15-profile historical queue')
    for stage in old['stages']:
        summary = load(Path(stage['output'])/'summary.json')
        if not summary['measurements_complete'] or not summary['full_corpus']:
            raise ValueError('Incomplete historical stage')
        expected = {(ds, model, Path(i['path']).stem) for ds in stage['datasets']
                    for model in stage['models'] for i in old['datasets'][ds]}
        actual = set()
        for row in summary['records']:
            key = (row['dataset'], row['model'], Path(row['image']).stem)
            if key in actual: raise ValueError('Duplicate historical scene')
            actual.add(key)
            folder = Path(stage['output'])/row['dataset']/row['model']/Path(row['image']).stem
            path = folder/'measurement.json'; record = load(path); config = record['identity']['config']
            images = old['datasets'][row['dataset']]
            image_index, image = next((i, im) for i, im in enumerate(images) if Path(im['path']).name == row['image'])
            job = dict(id=f"{stage['profile']}/{stage['table']}/{row['dataset']}/{row['model']}/{Path(row['image']).stem}",
                profile=stage['profile'], table=stage['table'], dataset=row['dataset'], model=row['model'],
                points=stage['points'], image={**image, 'index':image_index, 'size':config['size']},
                options={k:v for k,v in stage['options'].items() if k != 'training_engine'},
                iterations=old['iterations'], threads=config['threads'])
            identity = record['identity']
            if (not record['complete'] or record['role'] != 'measure' or identity['code_sha256'] != source_hash
                    or identity['runtime'] != old['runtime'] or identity['image_sha256'] != image['sha256']
                    or record['checkpoint_sha256'] != sha256(folder/'gaussian_model.pth.tar')
                    or config['iterations'] != 50000 or config['points'] != stage['points']
                    or config['quantized'] or config['raster_semantics'] != 'upstream-first-256'
                    or config['image_index'] != image_index or config['model'] != row['model']
                    or record['phases']['training']['steps'] != 50000):
                raise ValueError(f'Historical measurement provenance mismatch: {path}')
            check_metrics(record['phases'])
            jobs.append(job); training.append({**record, 'job':job})
            if job['profile'] not in SOURCES: continue
            legacy_job = dict(profile=stage['profile'], table=stage['table'], dataset=row['dataset'],
                model=row['model'], scene=str(folder), image=str(Path(image['path'])), index=config['image_index'],
                options=stage['options'], destination=str(root/'inference-reuse'/stage['profile']/stage['table']/
                                                       row['dataset']/row['model']/Path(image['path']).stem/'evaluation.json'))
            value = load(legacy_job['destination'])
            if (not value['complete'] or value['validation_only'] or value['training_steps'] != 0
                    or value['job'] != legacy_job or value['code_sha256'] != source_hash
                    or value['runtime'] != old['runtime'] or value['driver_sha256'] != driver_hash
                    or value['source_measurement_sha256'] != sha256(path)
                    or value['checkpoint_sha256'] != record['checkpoint_sha256'] or set(value['variants']) != set(VARIANTS)):
                raise ValueError('Historical inference provenance mismatch')
            for v in value['variants'].values():
                if v['fps'] <= 0 or not all(math.isfinite(v[k]) for k in ('fps', 'seconds_per_frame')):
                    raise ValueError('Invalid historical inference timing')
                if not all(math.isfinite(v['quality'][k]) for k in ('psnr', 'ms_ssim')):
                    raise ValueError('Invalid historical inference quality')
            inference.append({**value, 'job':job})
        if actual != expected: raise ValueError('Historical corpus membership mismatch')
    if len(training) != 2580 or len(inference) != 344: raise ValueError('Historical corpus incomplete')
    manifest = dict(protocol='historical-20261129', identity=dict(code_sha256=source_hash, runtime=old['runtime']),
        archive_commit=SOURCE_ARCHIVE, historical_driver_sha256=driver_hash, profiles=profiles,
        jobs=jobs, full_corpus=True, smoke=False, scenes=len(jobs), training_steps=129000000,
        inference_checkpoints=344, inference_measurements=1032)
    return manifest, training, inference


def compare_group(points, name, observed, full_corpus, iterations):
    reference = REFERENCES.get((points, name))
    corpus_size = 24 if name.split('/')[0] == 'kodak' else 100
    complete = bool(reference and full_corpus and iterations == 50000
                    and observed['completed'] == observed['expected'] == corpus_size)
    result = dict(points=points, group=name, observed=observed, paper=reference, comparison_complete=complete)
    if complete:
        result.update(psnr_delta_db=observed['mean_psnr']-reference['psnr'],
            ms_ssim_delta=observed['mean_ms_ssim']-reference['ms_ssim'],
            fps_percent_of_paper=100*observed['mean_image_fps']/reference['fps'],
            training_speed_vs_paper=reference['training_seconds']/observed['mean_training_seconds'])
    return result


def summarize(manifest, training, inference):
    groups = {}
    for record in training:
        j = record['job']; groups.setdefault((j['profile'], j['table'], j['dataset'], j['model']), []).append(record)
    comparisons, options = [], []
    for (profile, table, dataset, model), rows in groups.items():
        jobs = [j for j in manifest['jobs'] if (j['profile'],j['table'],j['dataset'],j['model']) == (profile,table,dataset,model)]
        mean = lambda f: statistics.mean(f(r) for r in rows)
        observed = dict(completed=len(rows), expected=len(jobs),
            mean_image_fps=mean(lambda r:r['phases']['paper_timing']['fps']),
            inverse_mean_latency_fps=1/mean(lambda r:1/r['phases']['paper_timing']['fps']),
            mean_psnr=mean(lambda r:r['phases']['quality']['psnr']),
            mean_ms_ssim=mean(lambda r:r['phases']['quality']['ms_ssim']),
            mean_training_seconds=mean(lambda r:r['phases']['training']['loop_seconds']),
            mean_training_ready_seconds=mean(lambda r:r['phases']['training']['fit_ready_seconds']),
            mean_training_export_seconds=mean(lambda r:r['phases']['training']['export_seconds']),
            max_process_peak_rss_bytes=max(r['overall_memory']['process_lifetime_peak_rss_bytes'] for r in rows),
            max_metal_observed_peak_bytes=max(r['overall_memory']['metal_observed_peak_bytes'] for r in rows))
        item = compare_group(jobs[0]['points'], dataset+'/'+model, observed, manifest['full_corpus'], jobs[0]['iterations'])
        item.update(profile=profile, table=table); comparisons.append(item)
        baseline = groups.get(('current', table, dataset, model), [])
        indexed = {r['job']['image']['index']:r for r in baseline}
        if len(rows) != len(jobs) or len(baseline) != len(jobs) or set(indexed) != {r['job']['image']['index'] for r in rows}: continue
        pairs = [(r,indexed[r['job']['image']['index']]) for r in rows]
        ds = [a['phases']['quality']['psnr']-b['phases']['quality']['psnr'] for a,b in pairs]
        ss = [a['phases']['quality']['ms_ssim']-b['phases']['quality']['ms_ssim'] for a,b in pairs]
        options.append(dict(profile=profile, table=table, group=dataset+'/'+model,
            training_speedup=sum(b['phases']['training']['loop_seconds'] for a,b in pairs)/sum(a['phases']['training']['loop_seconds'] for a,b in pairs),
            psnr_delta=statistics.mean(ds), ms_ssim_delta=statistics.mean(ss),
            worst_image_psnr_delta=min(ds), best_image_psnr_delta=max(ds), images_losing_over_01db=sum(d < -.1 for d in ds)))
    paired, inference_groups = [], []
    for profile in SOURCES:
        selected = [r for r in inference if r['job']['profile'] == profile]
        if not selected: continue
        for variant in VARIANTS:
            ratios = [r['variants'][variant]['fps']/r['variants']['fast-reference']['fps'] for r in selected]
            paired.append(dict(profile=profile, variant=variant, checkpoints=len(selected),
                fps_ratio_geomean=statistics.geometric_mean(ratios),
                max_abs_psnr_delta=max(abs(r['variants'][variant]['quality']['psnr']-r['variants']['fast-reference']['quality']['psnr']) for r in selected),
                max_abs_ms_ssim_delta=max(abs(r['variants'][variant]['quality']['ms_ssim']-r['variants']['fast-reference']['quality']['ms_ssim']) for r in selected)))
            for table, spec in TABLES.items():
                for ds in spec['datasets']:
                    for model in spec['models']:
                        records = [r for r in selected if (r['job']['table'],r['job']['dataset'],r['job']['model']) == (table,ds,model)]
                        if not records: continue
                        inference_groups.append(dict(profile=profile, table=table, dataset=ds, model=model, variant=variant,
                            checkpoints=len(records), fps=statistics.mean(r['variants'][variant]['fps'] for r in records),
                            paired_fps_ratio_geomean=statistics.geometric_mean(r['variants'][variant]['fps']/r['variants']['fast-reference']['fps'] for r in records)))
    done = len(training) == manifest['scenes'] and len(inference) == manifest['inference_checkpoints']
    return dict(protocol=manifest['protocol'], complete=done, full_corpus=manifest['full_corpus'],
        audit=dict(training_profiles=len(manifest['profiles']), completed_training_scenes=len(training),
            planned_training_scenes=manifest['scenes'], training_steps=sum(r['phases']['training']['steps'] for r in training),
            training_loop_hours=sum(r['phases']['training']['loop_seconds'] for r in training)/3600,
            inference_checkpoints=len(inference), inference_measurements=3*len(inference), inference_training_steps=0,
            measured_source_sha256=manifest['identity']['code_sha256'], archive_commit=manifest.get('archive_commit'),
            present_checkpoint_and_image_hashes_verified=True, strict_hardware_reproduction=False,
            limitations=['Sequential single-seed runs; small speed differences are not statistically established.',
                'Training loop excludes construction/export/I/O; FPS includes completed CPU output.',
                'No per-step path or finite-gradient audit; dense CPU compatibility sorting is allowed.',
                'RSS and Metal allocations are different measurements and must not be added.']),
        paper_comparisons=comparisons, options=options, inference_groups=inference_groups, inference_paired=paired)


def export_report(report, directory):
    directory.mkdir(parents=True, exist_ok=True)
    save(directory/'report.json', report)
    for name, rows in [('training', report['paper_comparisons']), ('options', report['options']),
                       ('inference', report['inference_groups'])]:
        with (directory/(name+'.csv')).open('w', newline='') as stream:
            flat = [{k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in row.items()} for row in rows]
            if flat:
                fields = list(dict.fromkeys(k for r in flat for k in r))
                writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
                writer.writeheader(); writer.writerows(flat)
    lines = ['# GaussianImage Metal benchmark', '',
        f"Complete selected queue: {report['complete']}; full corpus: {report['full_corpus']}.",
        f"Training scenes: {report['audit']['completed_training_scenes']}/{report['audit']['planned_training_scenes']}; "
        f"inference measurements: {report['audit']['inference_measurements']} (zero retraining steps).", '',
        'Local Metal and published V100/CUDA values have different hardware and output synchronization. '
        'Times exclude construction/export/I/O; FPS is the arithmetic mean of per-image completed CPU-output rates. '
        'Subset/smoke runs have no paper speed ratios. Training options are single-seed measurements.', '',
        '|Profile|Group|Points|Train s|FPS|PSNR|MS-SSIM|Paper/local time|% paper FPS|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in report['paper_comparisons']:
        o = r['observed']; speed = f"{r['training_speed_vs_paper']:.3f}×" if r['comparison_complete'] else 'N/A'
        fps = f"{r['fps_percent_of_paper']:.1f}%" if r['comparison_complete'] else 'N/A'
        lines.append(f"|{r['profile']}|{r['group']}|{r['points']}|{o['mean_training_seconds']:.2f}|{o['mean_image_fps']:.1f}|{o['mean_psnr']:.5f}|{o['mean_ms_ssim']:.7f}|{speed}|{fps}|")
    lines += ['', '## Paired training options', '',
        '|Profile|Group|Speed vs current|Mean ΔPSNR dB|Worst image ΔPSNR dB|Images losing >0.1 dB|',
        '|---|---|---:|---:|---:|---:|']
    for r in report['options']:
        lines.append(f"|{r['profile']}|{r['table']}/{r['group']}|{r['training_speedup']:.3f}×|{r['psnr_delta']:+.5f}|{r['worst_image_psnr_delta']:+.5f}|{r['images_losing_over_01db']}|")
    lines += ['', '## Same-checkpoint inference', '',
        '|Source profile|Setting|Checkpoints|Paired geometric mean speed|Max absolute ΔPSNR dB|',
        '|---|---|---:|---:|---:|']
    for r in report['inference_paired']:
        lines.append(f"|{r['profile']}|{r['variant']}|{r['checkpoints']}|{r['fps_ratio_geomean']:.4f}×|{r['max_abs_psnr_delta']:.3g}|")
    lines += ['', '## Limitations', '']+['- '+s for s in report['audit']['limitations']]
    (directory/'report.md').write_text('\n'.join(lines)+'\n')


def collect(root, manifest):
    training, inference = [], []
    for job in manifest['jobs']:
        record = valid_measurement(root, job, manifest)
        if record is None: continue
        training.append(record)
        if job['profile'] in SOURCES:
            evaluation = valid_inference(root, job, manifest)
            if evaluation is not None: inference.append(evaluation)
    return summarize(manifest, training, inference)


def check_manifest(saved, requested):
    if saved != requested:
        raise ValueError('Output identity changed (source/runtime/input/settings); choose a fresh --output')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'runs/paper-benchmark')
    p.add_argument('--kodak', type=Path, default=ROOT/'dataset/kodak')
    p.add_argument('--div2k', type=Path, default=ROOT/'dataset/DIV2K_valid_LR_bicubic/X2')
    p.add_argument('--profiles', nargs='+', choices=['all', *PROFILES], default=['all'])
    p.add_argument('--tables', nargs='+', choices=list(TABLES), default=list(TABLES))
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Validate inputs and print plan without writing files')
    modes.add_argument('--report-only', action='store_true', help='Audit existing artifacts and export reports; no GPU work')
    p.add_argument('--report-dir', type=Path, help='Report destination; defaults to --output')
    p.add_argument('--smoke', action='store_true', help='16 steps on the first image per group; never a paper result')
    p.add_argument('--limit', type=int, default=0, help='First N images per dataset; 0 is the full corpus')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--worker-job', type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.limit < 0 or args.threads < 1 or ('all' in args.profiles and args.profiles != ['all']):
        p.error('Use positive threads, nonnegative limit, and all without other profiles')
    args.tables = list(dict.fromkeys(args.tables))
    for name in ('GI_BENCH_SOURCE_ROOT', 'GSPLAT_METAL_PROFILE_MODE', 'GSPLAT_METAL_RASTER', 'GSPLAT_METAL_FORWARD'):
        os.environ.pop(name, None)
    root = args.output.resolve()
    if args.worker_job:
        payload = load(args.worker_job); manifest = payload['manifest']; job = payload['job']
        if manifest['identity'] != dict(code_sha256=fingerprint(), runtime=runtime()):
            raise ValueError('Worker source/runtime changed')
        if job not in manifest['jobs'] or sha256(job['image']['path']) != job['image']['sha256']:
            raise ValueError('Worker input changed')
        import torch
        torch.set_num_threads(job['threads']); torch.set_num_interop_threads(1)
        if payload['kind'] == 'train': train_worker(root, job, manifest)
        elif payload['kind'] == 'inference': inference_worker(root, job, manifest)
        else: raise ValueError('Unknown worker type')
        return
    if args.report_only:
        if (root/'benchmark_manifest.json').exists():
            manifest = load(root/'benchmark_manifest.json')
            if manifest['identity'] != dict(code_sha256=fingerprint(), runtime=runtime()):
                raise ValueError('Recorded source/runtime changed; audit with the matching source/runtime')
            report = collect(root, manifest)
        else:
            manifest, training, inference = legacy_records(root)
            report = summarize(manifest, training, inference)
        export_report(report, (args.report_dir or root).resolve())
        print(json.dumps(report['audit'], indent=2)); return
    manifest = plan(args, inventory(args))
    if args.dry_run:
        print(json.dumps({k:v for k,v in manifest.items() if k != 'jobs'} | {'training_started':False}, indent=2)); return
    if (root/'mainline_manifest.json').exists():
        raise ValueError('Historical runs are audit-only; use a new --output for this consolidated protocol')
    with run_lock(root):
        path = root/'benchmark_manifest.json'
        if path.exists(): check_manifest(load(path), manifest)
        save(path, manifest)
        # Complete every formal fit before any reused-weight inference process.
        for kind in ('train', 'inference'):
            jobs = manifest['jobs'] if kind == 'train' else [j for j in manifest['jobs'] if j['profile'] in SOURCES]
            for index, job in enumerate(jobs, 1):
                if (valid_measurement if kind == 'train' else valid_inference)(root, job, manifest) is not None: continue
                folder = root/job['id']; folder.mkdir(parents=True, exist_ok=True)
                job_file = folder/(kind+'-job.json')
                # Workers receive only this job, while keeping the same source/runtime identity.
                save(job_file, dict(kind=kind, job=job, manifest={'identity':manifest['identity'], 'jobs':[job]}))
                print(f'[{kind} {index}/{len(jobs)}] {job["id"]}', flush=True)
                run_logged([sys.executable, str(Path(__file__).resolve()), '--output', str(root),
                            '--worker-job', str(job_file)], folder/(kind+'.log'), cwd=ROOT)
        report = collect(root, manifest)
        if not report['complete']: raise ValueError('Selected benchmark queue is incomplete')
        export_report(report, (args.report_dir or root).resolve())
        print('Saved', (args.report_dir or root)/'report.md')


if __name__ == '__main__':
    main()

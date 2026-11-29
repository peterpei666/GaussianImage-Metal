"""Resume the existing paper run without retraining inference-only settings.

Kept outside the original fingerprint's benchmarks/*.py set: the measured model,
training worker and renderer remain byte-for-byte unchanged. This driver's own
hash is recorded separately for inference provenance. No legacy record is edited.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks import mainline_paper as mainline
from benchmarks.paper_full_suite import fingerprint, runtime, save, sha256
from benchmarks.live_progress import run_lock, run_logged

DEFAULT = ROOT/'runs/paper-mainline-options-20261127'
SKIP = {
    'autograd': 'Unrelated slow autograd reference; not an optimization candidate.',
    'uncached-activations': 'Disable-cache diagnostic control; omit full-corpus retraining.',
    'spin-wait': 'Host waiting policy; omit full-corpus retraining.',
}
REUSE = ('precise-render', 'stable-render')
SOURCES = ('current', 'fast-combined')
VARIANTS = {
    'fast-reference': dict(inference_exp='fast', inference_sort='unordered'),
    'stable-render': dict(inference_exp='fast', inference_sort='stable'),
    'precise-render': dict(inference_exp='precise', inference_sort='stable'),
}


def load(path):
    return json.loads(path.read_text())


def verify(root):
    manifest = load(root/'mainline_manifest.json')
    if manifest['code_sha256'] != fingerprint() or manifest['runtime'] != runtime():
        raise ValueError('Measured source/runtime changed; refusing to mix results.')
    return manifest


def reduced(manifest):
    result = dict(manifest)
    result['stages'] = [s for s in manifest['stages'] if s['profile'] not in {*SKIP, *REUSE}]
    result['scenes'] = sum(s['scenes'] for s in result['stages'])
    result['training_steps'] = result['scenes']*result['iterations']
    result['coverage'] = {key: sorted({str(s['options'][key]) for s in result['stages']})
                          for key in manifest['coverage']}
    return result


def inference_jobs(root, manifest):
    jobs = []
    for stage in manifest['stages']:
        if stage['profile'] not in SOURCES:
            continue
        folder = Path(stage['output'])
        summary = load(folder/'summary.json')
        if not summary['measurements_complete']:
            raise ValueError(f'Inference source incomplete: {folder}')
        for row in summary['records']:
            scene = folder/row['dataset']/row['model']/Path(row['image']).stem
            measurement = load(scene/'measurement.json')
            identity = measurement['identity']
            if identity['code_sha256'] != manifest['code_sha256'] or identity['runtime'] != manifest['runtime']:
                raise ValueError(f'Inference source provenance mismatch: {scene}')
            config = identity['config']
            if config['training_engine'] != 'gpu' or config['quantized']:
                raise ValueError('Only unquantized resident-GPU checkpoints may be reused')
            image = next(Path(p['path']) for p in manifest['datasets'][row['dataset']]
                         if Path(p['path']).name == row['image'])
            jobs.append(dict(profile=stage['profile'], table=stage['table'],
                             dataset=row['dataset'], model=row['model'], scene=str(scene),
                             image=str(image), index=config['image_index'], options=stage['options'],
                             destination=str(root/'inference-reuse'/stage['profile']/stage['table']/
                                             row['dataset']/row['model']/image.stem/'evaluation.json')))
    return jobs


def queue(root, manifest):
    stages = reduced(manifest)['stages']
    done = sum(len(list(Path(s['output']).glob('*/*/*/measurement.json'))) for s in stages)
    jobs = inference_jobs(root, manifest)
    return dict(protocol='paper-continuation-20261129-v1', source_sha256=manifest['code_sha256'],
                driver_sha256=sha256(Path(__file__)), removed_training_profiles=SKIP,
                inference_only_profiles=list(REUSE), reuse_sources=list(SOURCES),
                retained_training_profiles=list(dict.fromkeys(s['profile'] for s in stages)),
                completed_training_scenes=done, planned_training_scenes=sum(s['scenes'] for s in stages),
                remaining_training_scenes=sum(s['scenes'] for s in stages)-done,
                remaining_training_steps=(sum(s['scenes'] for s in stages)-done)*manifest['iterations'],
                inference_checkpoints=len(jobs), inference_variants=VARIANTS,
                inference_training_steps=0, diagnostics=False, jobs=jobs)


def prepare(root, manifest):
    with run_lock(root):
        original = {str(p): sha256(p) for p in root.glob('*/*/*/*/*/measurement.json')}
        for name in ('mainline_manifest.json', 'comparison.json', 'comparison.csv'):
            path = root/name
            backup = root/(path.stem+'.before-reuse-20261129'+path.suffix)
            if path.exists() and not backup.exists():
                backup.write_bytes(path.read_bytes())
        updated = reduced(manifest)
        save(root/'mainline_manifest.json', updated)
        mainline.collect(SimpleNamespace(output=root, measure_only=True), updated)
        plan = queue(root, updated)
        if any(sha256(Path(p)) != digest for p, digest in original.items()):
            raise ValueError('Existing measurements changed')
        save(root/'continuation-plan.json', {**plan, 'existing_measurements_preserved':len(original)})
        print(json.dumps({k:v for k,v in plan.items() if k != 'jobs'}, indent=2))


def evaluate(job, code_hash, validation=False):
    import os
    import time
    import torch
    from gaussianimage import _load_image, _read_checkpoint, _model, _metrics
    from gsplat import backend
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    scene = Path(job['scene'])
    checkpoint = scene/'gaussian_model.pth.tar'
    measure_path = scene/'measurement.json'
    measurement = load(measure_path)
    measure_hash = sha256(measure_path)
    weight_hash = sha256(checkpoint)
    if (fingerprint() != code_hash or measurement['identity']['code_sha256'] != code_hash
            or measurement['checkpoint_sha256'] != weight_hash
            or measurement['identity']['image_sha256'] != sha256(Path(job['image']))
            or measurement['identity']['runtime'] != runtime()):
        raise ValueError(f'Checkpoint/source/input mismatch: {scene}')
    state, config = _read_checkpoint(checkpoint)
    if config != measurement['identity']['config']:
        # _save_checkpoint adds the same semantics tag already present here.
        raise ValueError('Stored checkpoint config differs from measurement')
    target = _load_image(Path(job['image'])).contiguous()
    options = job['options']
    results = {}
    names = list(VARIANTS)
    offset = job['index'] % len(names)
    order = names[offset:]+names[:offset]
    for name in order:
        settings = {**options, **VARIANTS[name]}
        with backend.use_backend('metal'), backend.use_metal_options(
                math_mode=settings['math_mode'], sorting=settings['sort_mode'],
                wait_mode=settings['wait_mode'], parameter_cache=settings['parameter_cache']=='on',
                training_exp=settings['training_exp'], training_reduction=settings['training_reduction'],
                inference_exp=settings['inference_exp'], inference_sort=settings['inference_sort'],
                raster_mode=settings['raster_mode']), torch.no_grad():
            model = _model(config, tuple(config['size']))
            model.load_state_dict(state)
            model.eval()
            quality = _metrics(model()['render'], target)
            started = time.time()
            for _ in range(100):
                frame = model()
            seconds = (time.time()-started)/100
            results[name] = dict(quality=quality, fps=1/seconds, seconds_per_frame=seconds)
            del frame, model
    if sha256(checkpoint) != weight_hash or sha256(measure_path) != measure_hash:
        raise ValueError('Inference evaluation modified source')
    reference = results['fast-reference']
    original = measurement['phases']['quality']
    for key in ('psnr', 'ms_ssim'):
        if abs(reference['quality'][key]-original[key]) > 1e-6:
            raise ValueError(f'Loaded checkpoint does not reproduce original {key}')
    result = dict(complete=True, validation_only=validation, training_steps=0, job=job,
                  source_measurement_sha256=measure_hash, checkpoint_sha256=weight_hash,
                  code_sha256=code_hash, driver_sha256=sha256(Path(__file__)), runtime=runtime(),
                  pid=os.getpid(), order=order, variants=results,
                  timer='one quality evaluation then time.time over 100 full model CPU-output calls',
                  memory='separate inference-only process; never merged into official training RSS')
    destination = Path(job['destination'])
    if validation:
        destination = destination.with_name('validation.json')
    save(destination, result)


def valid_evaluation(job, manifest):
    path = Path(job['destination'])
    if not path.exists():
        return False
    result = load(path)
    scene = Path(job['scene'])
    if (not result['complete'] or result['validation_only'] or result['job'] != job
            or result['code_sha256'] != manifest['code_sha256']
            or result['driver_sha256'] != sha256(Path(__file__)) or result['runtime'] != runtime()
            or result['source_measurement_sha256'] != sha256(scene/'measurement.json')
            or result['checkpoint_sha256'] != sha256(scene/'gaussian_model.pth.tar')
            or load(scene/'measurement.json')['identity']['image_sha256'] != sha256(Path(job['image']))):
        raise ValueError(f'Inference resume identity mismatch: {path}')
    return True


def report(root):
    data = load(root/'comparison.json')
    rows = [r for r in data['paper_comparisons'] if r['comparison_complete']]
    profiles = list(dict.fromkeys(r['profile'] for r in rows))
    lines = ['# 已完成论文对照测试（2026-11-29）', '',
             '每项完整配置：172 张图、每张 50,000 步；仅纳入四个具有匹配速度/画质参照的论文组。',
             'M4/Metal 的完整 CPU 输出计时与论文 V100/CUDA 并非同硬件严格复现；FPS 保持原脚本口径。',
             'PSNR 和 MS-SSIM 差值均为数据集均值之差；不代表每张图都只变化这么多。', '',
             '## 各配置对当前默认的影响', '',
             '|配置|四组训练加速范围|PSNR 均值差范围/dB|MS-SSIM 均值差范围|',
             '|---|---:|---:|---:|']
    details = []
    for profile in profiles:
        comparisons = [r for r in data['option_comparisons'] if r['profile']==profile]
        def span(key, fmt):
            values = [r[key] for r in comparisons]
            return f'{min(values):{fmt}} ～ {max(values):{fmt}}'
        lines.append(f"|{profile}|{span('training_speedup','.3f')}×|{span('psnr_delta','+.5f')}|{span('ms_ssim_delta','+.7f')}|")
        for row in [r for r in rows if r['profile']==profile]:
            summary = load(root/profile/row['table']/'summary.json')
            baseline = load(root/'current'/row['table']/'summary.json')
            a = {(r['dataset'],r['model'],r['image']):r for r in baseline['records']}
            ds, kind = row['group'].split('/')
            pairs = [(r, a[(r['dataset'],r['model'],r['image'])]) for r in summary['records']
                     if r['dataset']==ds and r['model']==kind]
            deltas = [x['psnr']-y['psnr'] for x,y in pairs]
            ssim = [x['ms_ssim']-y['ms_ssim'] for x,y in pairs]
            details.append(dict(profile=profile,table=row['table'],group=row['group'],
                                training_seconds=row['observed']['mean_training_seconds'],
                                training_speed_vs_paper=row['training_speed_vs_paper'],
                                fps=row['observed']['mean_image_fps'],fps_percent_of_paper=row['fps_percent_of_paper'],
                                psnr=row['observed']['mean_psnr'],psnr_delta_paper=row['psnr_delta_db'],
                                ms_ssim=row['observed']['mean_ms_ssim'],ms_ssim_delta_paper=row['ms_ssim_delta'],
                                worst_image_psnr_delta_current=min(deltas),best_image_psnr_delta_current=max(deltas),
                                worst_image_ssim_delta_current=min(ssim),best_image_ssim_delta_current=max(ssim),
                                images_losing_over_01db=sum(d < -.1 for d in deltas)))
    lines += ['', '## 相对论文的完整分组结果', '',
              '|配置|数据集/模型/点数|训练秒|论文/本机训练倍数|FPS|论文FPS占比|PSNR差/dB|MS-SSIM差|',
              '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in details:
        group = r['group']+('/70K' if r['table']=='table1' else '/30K')
        lines.append(f"|{r['profile']}|{group}|{r['training_seconds']:.2f}|{r['training_speed_vs_paper']:.3f}×|{r['fps']:.1f}|{r['fps_percent_of_paper']:.1f}%|{r['psnr_delta_paper']:+.5f}|{r['ms_ssim_delta_paper']:+.7f}|")
    lines += ['', '## 建议与限制', '',
              '已完成配置中 fast-combined 四组训练全部最快，适合速度优先；current 保持保守数值设置。',
              'BF16、raster-fast 这次未带来训练提速。stable-reduction 与 current 的小幅差距不宜超出计时噪声下定论。',
              'fast-combined 相对 current 的逐图质量变化见 CSV 的 worst/best 列，不能用组均值代替逐图损失。',
              '渲染 FPS 受训练后几何分布和顺序测试的系统状态影响；纯推理选项改用相同权重成对重测。',
              '当前还没有全部四项光栅变体和同权重推理测试结果，因此推荐为阶段性结论。', '',
              '论文：https://arxiv.org/html/2403.08551v5 （Table 1、Table 3）。']
    target = root/'completed-results-20261129'
    target.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    with target.with_suffix('.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(details[0]))
        writer.writeheader(); writer.writerows(details)
    save(target.with_suffix('.json'), dict(complete_profiles=profiles,groups=details,
                                          source_comparison_sha256=sha256(root/'comparison.json')))
    # Inference reuse remains a separate result family with explicit borrowed training time.
    groups = {}
    manifest = verify(root)
    for job in inference_jobs(root, manifest):
        if not valid_evaluation(job, manifest):
            continue
        record = load(Path(job['destination']))
        for name, values in record['variants'].items():
            key = (job['profile'],job['table'],job['dataset'],job['model'],name)
            groups.setdefault(key,[]).append((values,record['variants']['fast-reference']))
    inference = []
    for key, values in groups.items():
        profile,table,dataset,kind,variant = key
        ref = mainline.REFERENCES[(mainline.TABLES[table]['points'],dataset+'/'+kind)]
        mean = lambda f: statistics.mean(f(v,b) for v,b in values)
        inference.append(dict(profile=profile,table=table,dataset=dataset,model=kind,variant=variant,
             completed=len(values),expected=100 if dataset=='div2k' else 24,
             fps=mean(lambda v,b:v['fps']),fps_percent_of_paper=100*mean(lambda v,b:v['fps'])/ref['fps'],
             psnr_delta_paper=mean(lambda v,b:v['quality']['psnr'])-ref['psnr'],
             ms_ssim_delta_paper=mean(lambda v,b:v['quality']['ms_ssim'])-ref['ms_ssim'],
             paired_psnr_delta=mean(lambda v,b:v['quality']['psnr']-b['quality']['psnr']),
             paired_ms_ssim_delta=mean(lambda v,b:v['quality']['ms_ssim']-b['quality']['ms_ssim']),
             paired_fps_ratio_geomean=statistics.geometric_mean(v['fps']/b['fps'] for v,b in values),
             training_steps=0,training_time='borrow source measurement; not timed/retrained here'))
    save(root/'inference-reuse'/'summary.json',dict(groups=inference,
          complete=bool(inference) and len(inference)==24 and all(r['completed']==r['expected'] for r in inference)))
    print('Report:',target.with_suffix('.md'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=DEFAULT)
    modes=p.add_mutually_exclusive_group()
    for name in ('dry-run','prepare','report-only','inference-only','training-only','validate'):
        modes.add_argument('--'+name,action='store_true')
    p.add_argument('--worker-job',type=Path)
    args=p.parse_args()
    root=args.output.resolve()
    manifest=verify(root)
    if args.worker_job:
        evaluate(load(args.worker_job),manifest['code_sha256'],args.validate); return
    if args.prepare:
        prepare(root,manifest); report(root); return
    plan=queue(root,manifest)
    if args.dry_run:
        print(json.dumps({k:v for k,v in plan.items() if k!='jobs'},indent=2)); return
    if args.report_only:
        report(root); return
    if manifest != reduced(manifest):
        raise ValueError('Run --prepare first; no training started')
    with run_lock(root):
        if not args.inference_only and not args.validate:
            for stage in manifest['stages']:
                summary=Path(stage['output'])/'summary.json'
                if summary.exists() and load(summary)['measurements_complete']:
                    continue
                Path(stage['output']).mkdir(parents=True,exist_ok=True)
                run_logged(stage['command']+['--phase','measure'],Path(stage['output'])/'measure-suite.log',cwd=ROOT)
                mainline.collect(SimpleNamespace(output=root,measure_only=True),manifest)
        if not args.training_only:
            jobs=plan['jobs']
            if args.validate:
                selected={}
                for job in jobs:
                    selected.setdefault((job['profile'],job['table'],job['dataset'],job['model']),job)
                jobs=list(selected.values())
            for index,job in enumerate(jobs,1):
                if not args.validate and valid_evaluation(job,manifest):
                    continue
                dest=Path(job['destination']); dest.parent.mkdir(parents=True,exist_ok=True)
                jobfile=dest.with_name('job.json'); save(jobfile,job)
                cmd=[sys.executable,str(Path(__file__).resolve()),'--output',str(root),'--worker-job',str(jobfile)]
                if args.validate: cmd+=['--validate']
                print(f'[reuse {index}/{len(jobs)}] {job["profile"]}/{job["table"]}/{job["image"]}',flush=True)
                run_logged(cmd,dest.with_name('validation.log' if args.validate else 'evaluation.log'),cwd=ROOT)
        report(root)


if __name__=='__main__':
    main()

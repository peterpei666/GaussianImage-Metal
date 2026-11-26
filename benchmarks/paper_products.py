"""Final GaussianImage products and a small execution-path comparison."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.paper_full_suite import fingerprint, runtime, save

PAPER = 'https://arxiv.org/html/2403.08551v5'
# 70K = Table 1's 560K scalar parameters / eight parameters per Gaussian.
REFERENCES = {
    (70000, 'kodak/cholesky'): dict(table='1', psnr=44.08, ms_ssim=.9985, training_seconds=106.59, fps=2092.17),
    (70000, 'div2k/cholesky'): dict(table='1', psnr=39.53, ms_ssim=.9975, training_seconds=120.76, fps=1737.60),
    (30000, 'kodak/cholesky'): dict(table='3', psnr=38.57, ms_ssim=.9961, training_seconds=91.06, fps=2565),
    (30000, 'kodak/rs'): dict(table='3', psnr=38.83, ms_ssim=.9964, training_seconds=98.55, fps=2321),
    (30000, 'div2k/cholesky'): dict(table='5 final row', psnr=34.51, ms_ssim=.9924),
    (30000, 'div2k/rs'): dict(table='5 final row', psnr=34.64, ms_ssim=.9927),
}
PATHS = {
    'current': [],
    'single-step': ['--train-batch', '1'],
    'stable-reduction': ['--training-reduction', 'stable'],
    'training-fast-exp': ['--training-exp', 'fast'],
    'raster-fast': ['--math-mode', 'raster-fast'],
    'full-fast': ['--math-mode', 'fast'],
    'unordered-training': ['--sort-mode', 'unordered'],
    'full-fast-unordered': ['--math-mode', 'fast', '--sort-mode', 'unordered'],
    'bf16': ['--precision', 'bf16', '--train-batch', '1'],
    'autograd': ['--training-engine', 'autograd', '--train-batch', '1'],
    'precise-render': ['--inference-exp', 'precise', '--inference-sort', 'stable'],
    'stable-render': ['--inference-sort', 'stable'],
    'uncached-activations': ['--parameter-cache', 'off'],
    'spin-wait': ['--wait-mode', 'spin'],
}


def compare_group(points, name, group, full_corpus, iterations):
    ref = REFERENCES.get((points, name))
    row = dict(points=points, group=name, observed=group, paper=ref,
               comparison_complete=bool(ref and full_corpus and iterations == 50000
                                        and group['completed'] == group['expected']))
    if row['comparison_complete']:
        row['psnr_delta_db'] = group['mean_psnr']-ref['psnr']
        row['ms_ssim_delta'] = group['mean_ms_ssim']-ref['ms_ssim']
        if 'fps' in ref:
            row['fps_percent_of_paper'] = 100*group['mean_image_fps']/ref['fps']
            row['training_speed_vs_paper'] = ref['training_seconds']/group['mean_training_seconds']
    return row


def collect(output, stages, iterations):
    rows, extras = [], {}
    completed_stages = 0
    for stage in stages:
        path = output/stage['name']/'summary.json'
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        completed_stages += bool(data['complete'])
        if stage['kind'] == 'representation':
            for name, group in data['groups'].items():
                rows.append(compare_group(stage['points'], name, group, data['full_corpus'], iterations))
        else:
            extras[stage['name']] = data
    # Optional paths are compared on the same four scene identities.
    baseline = extras.get('paths/current', {})
    comparisons = []
    for name, data in extras.items():
        if not name.startswith('paths/'):
            continue
        for group, measured in data['groups'].items():
            base = baseline.get('groups', {}).get(group)
            item = dict(path=name, group=group, measured=measured, baseline=base)
            if base:
                item.update(training_speed_vs_current=base['mean_training_seconds']/measured['mean_training_seconds'],
                            fps_vs_current=measured['mean_image_fps']/base['mean_image_fps'],
                            psnr_delta_db=measured['mean_psnr']-base['mean_psnr'],
                            ms_ssim_delta=measured['mean_ms_ssim']-base['mean_ms_ssim'])
            comparisons.append(item)
    manifest_path = output/'products_manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    big_required = bool(manifest.get('big_images'))
    big_path = output/'big-images/complete.json'
    big_complete = big_path.exists() and json.loads(big_path.read_text())['complete']
    complete = completed_stages == len(stages) and (not big_required or big_complete)
    save(output/'comparison.json', dict(complete=complete, paper_url=PAPER, representation=rows, execution_paths=comparisons,
        fps_definition='Arithmetic mean of per-image FPS, one quality evaluation then time.time over 100 model calls.',
        training_definition='time.time around all 50K steps, histories and every-10-step progress; export separately recorded.',
        memory_definition='RSS and observed Metal allocation reported separately.',
        qat_enabled=False,big_images_report='big-images/summary.json',
        big_images_complete=bool(big_complete)))
    return rows


def validate_reused_stage(folder, sources):
    from benchmarks.paper_full_suite import sha256
    summary=json.loads((folder/'summary.json').read_text())
    measurements=list(folder.glob('*/*/*/measurement.json'))
    if not summary['complete'] or len(measurements)!=sum(g['expected'] for g in summary['groups'].values()):
        raise ValueError(f'Incomplete reused stage: {folder}')
    for path in measurements:
        record=json.loads(path.read_text())
        if record['identity']['code_sha256'] not in sources or sha256(path.parent/'gaussian_model.pth.tar')!=record['checkpoint_sha256']:
            raise ValueError(f'Reused checkpoint provenance mismatch: {path}')


def main(args):
    if args.dry_run:
        return run_suite(args)
    from benchmarks.live_progress import run_lock
    with run_lock(args.output):
        return run_suite(args)


def run_suite(args):
    names = args.paths.split(',')
    unknown = set(names)-PATHS.keys()
    if unknown:
        raise ValueError(f'Unknown paths {unknown}')
    if 'current' not in names:
        names.insert(0, 'current')
    iterations = 16 if args.smoke else 50000
    limit = 1 if args.smoke else 0
    stages = [
        dict(name='representation-30k', kind='representation', points=30000, models=['cholesky','rs']),
        dict(name='representation-70k', kind='representation', points=70000, models=['cholesky']),
    ]
    for name in names:
        stages.append(dict(name='paths/'+name, kind='supplemental', points=30000, models=['cholesky','rs'],
                           options=PATHS[name], cases='kodim01,0801x2'))
    manifest = dict(code_sha256=fingerprint(), runtime=runtime(), paper_url=PAPER,
        iterations=iterations, limit=limit, stages=stages, codec=False,qat_enabled=False,
        excluded_stages=['qat','quantized-codec'],
        full_corpus=not args.smoke, optional_scenes_per_path=4,
        official_reference_commit='d53393bee7c9fbb24e3510614e3ff2c85b8fbbc1',
        point_budget_70k_basis='Table 1 560K parameters / 8')
    preflight = subprocess.run([sys.executable,str(ROOT/'benchmarks/paper_full_suite.py'),'--dry-run'],
                               cwd=ROOT,capture_output=True,text=True,check=True)
    manifest['datasets'] = json.loads(preflight.stdout)['identity']['datasets']
    manifest['representation_scenes'] = 6 if args.smoke else 372
    manifest['codec_scenes'] = 0
    manifest['supplemental_scenes'] = 4*len(names)
    big_command = [sys.executable,str(ROOT/'benchmarks/big_images.py'),
                   '--images',str(args.big_images.resolve()),
                   '--output',str((args.output/'big-images').resolve()),
                   '--validated-products',str(args.output.resolve())]
    if args.smoke:
        big_command += ['--limit','1','--point-counts','64','--iterations','2','--every','1',
                        '--model','cholesky','--mode','current','--render-repeats','2','--render-batch','2']
    if not args.skip_big_images:
        preflight = subprocess.run([*big_command,'--dry-run'],cwd=ROOT,capture_output=True,text=True,check=True)
        manifest['big_images'] = json.loads(preflight.stdout)
    else:
        manifest['big_images'] = None
    if args.dry_run:
        print(json.dumps(manifest,indent=2))
        return
    previous = args.output/'products_manifest.json'
    if previous.exists() and json.loads(previous.read_text()) != manifest:
        raise ValueError('Manifest changed; choose a new --output')
    save(previous, manifest)
    receipt_path=args.output/'resume-without-qat.json'
    receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    for stage in stages:
        if stage['name'] in receipt.get('completed_stages',{}):
            validate_reused_stage(args.output/stage['name'],receipt['completed_stages'][stage['name']])
            print(f"Reusing completed {stage['name']}",flush=True)
            collect(args.output,stages,iterations)
            continue
        command = [sys.executable,str(ROOT/'benchmarks/paper_full_suite.py'),
                   '--output',str((args.output/stage['name']).resolve()),
                   '--iterations',str(iterations),'--points',str(stage['points']),
                   '--models',*stage['models'],'--limit',str(limit),'--train-batch','8']
        if stage['kind'] == 'representation':
            command += ['--roofline','--full-gpu-batch']
        else:
            command += ['--cases',stage['cases'],'--measure-only',*stage['options']]
        if args.smoke:
            command += ['--rounds','1','--warmup','1','--batch','4','--batches','1','--operator-samples','1']
        print(f"Starting {stage['name']}",flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
        collect(args.output,stages,iterations)
    if not args.skip_big_images:
        print('Starting full-resolution big images',flush=True)
        subprocess.run(big_command,cwd=ROOT,check=True)
    collect(args.output,stages,iterations)
    print(f'Saved {args.output / "comparison.json"}',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/paper-products-20261126')
    parser.add_argument('--paths',default=','.join(PATHS))
    # Accept older launch commands; the QAT/codec stage has been removed.
    parser.add_argument('--skip-codec',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--skip-big-images',action='store_true')
    parser.add_argument('--big-images',type=Path,default=ROOT/'dataset/big_images')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())

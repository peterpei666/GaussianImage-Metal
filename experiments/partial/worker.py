"""Compare isolated source trees on the same checkpoints and optimizer state."""
import argparse
from pathlib import Path
import hashlib
import json
import os
from statistics import median
import subprocess
import sys
from time import perf_counter

root = Path(__file__).resolve().parents[3]
corpus = root/'runs/paper50k-kodak-div30-operators'


def worker(args):
    sys.path.insert(0, str(args.source))
    import torch
    from gaussianimage import _load_image, _model, _read_checkpoint
    from gsplat import backend
    from gsplat.rendering import MetalRenderer
    from gsplat.training import MetalTrainer

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = 'kodak' if args.scene.startswith('kodim') else 'div2k'
    model_dir = corpus/dataset/args.kind/args.scene
    state, config = _read_checkpoint(model_dir/'gaussian_model.pth.tar')
    image = root/'dataset'/('kodak' if dataset == 'kodak' else 'DIV2K_valid_LR_bicubic/X2')/(args.scene+'.png')
    target = _load_image(image)
    model = _model(config, tuple(config['size']))
    model.load_state_dict(state)
    model.eval()
    optimizer_path = model_dir/'optimizer-state.pth.tar'

    def train():
        model.load_state_dict(state)
        opt = torch.load(optimizer_path, weights_only=True, map_location='cpu')
        model.optimizer.load_state_dict(opt['optimizer'])
        model.scheduler.load_state_dict(opt['scheduler'])
        return MetalTrainer(model, target)

    def checksum(values):
        return {k: hashlib.sha256(v.contiguous().detach().numpy().tobytes()).hexdigest() for k,v in values.items()}

    def events(call, mode, count):
        os.environ['GSPLAT_METAL_PROFILE_MODE'] = mode
        samples = []
        with backend.profile_kernels(samples.append):
            for _ in range(count):
                call()
        stages = {name: median(s['gpu_seconds']*1e6/(args.batch if args.phase == 'train' else 1)
                               for s in samples if s['name'] == name)
                  for name in dict.fromkeys(s['name'] for s in samples)}
        if mode == 'production':
            name = 'training_batch' if args.phase == 'train' else 'resident_forward'
            main = [s for s in samples if s['name'] == name]
            for key in ('copy_in_bytes', 'copy_out_bytes', 'copy_in_seconds', 'copy_out_seconds',
                        'buffer_bytes', 'dispatches', 'fixed_tile_id_bytes'):
                stages[key] = median(s.get(key, 0) for s in main)
        return stages

    with backend.use_backend('metal'), torch.no_grad():
        if args.phase == 'batch':
            renderer = MetalRenderer(model)
            renderer.benchmark_full(args.batch)
            check = checksum({'image':renderer.readback(), 'prepared':renderer.render()})
        elif args.phase == 'render':
            frame = model()['render']
            check = checksum({'image': frame, 'xy': model.xys, 'radii': model.radii})
            for _ in range(32):
                model()
        else:
            with train() as trainer:
                losses = []
                for _ in range(32):
                    losses.extend(loss for loss, _ in trainer.step_many(args.batch))
                check = dict(snapshot=checksum(trainer.snapshot(gradients=True)), losses=[x.item() for x in losses])
        print(json.dumps(check), flush=True)
        for request in sys.stdin:
            count = int(request)
            if args.phase == 'batch':
                batches = [renderer.benchmark_full(args.batch) for _ in range(8)]
                row = dict(wall=1e6*median(b['full_batch_seconds_per_frame'] for b in batches),
                           gpu=dict(resident_forward=1e6*median(b['full_gpu_seconds'] for b in batches)),
                           stages={}, dispatches=batches[0]['dispatches'],
                           submissions=batches[0]['submissions'])
            elif args.phase == 'render':
                for _ in range(8):
                    model()
                started = perf_counter()
                for _ in range(count):
                    model()
                wall = (perf_counter()-started)*1e6/count
                row = dict(wall=wall, gpu=events(model, 'production', 10),
                           stages=events(model, 'counters', 10))
            else:
                with train() as trainer:
                    def batch():
                        return trainer.step_many(args.batch, profile_batches=True)
                    for _ in range(3):
                        batch()
                    started = perf_counter()
                    for _ in range(count):
                        batch()
                    wall = (perf_counter()-started)*1e6/(count*args.batch)
                    row = dict(wall=wall, gpu=events(batch, 'production', 3),
                               stages=events(batch, 'counters', 3))
            print(json.dumps(row), flush=True)


def compare(args):
    results = []
    for scene in args.cases.split(','):
        for kind in ('cholesky', 'rs'):
            workers = []
            try:
                for source in (args.base, args.source):
                    workers.append(subprocess.Popen(
                        [sys.executable, __file__, '--worker', '--source', str(source), '--scene', scene,
                         '--kind', kind, '--phase', args.phase, '--batch', str(args.batch)],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True))
                checks = [json.loads(proc.stdout.readline()) for proc in workers]
                if checks[0] != checks[1]:
                    mismatch = [k for k in checks[0] if checks[0][k] != checks[1][k]]
                    print(f'{scene} {kind} mismatch {mismatch}', flush=True)
                    results.append(dict(scene=scene, model=kind, mismatch=mismatch))
                    args.output.write_text(json.dumps(results, indent=2))
                    continue
                pairs = []
                for i in range(args.pairs):
                    row = [None, None]
                    for j in ((0, 1) if i % 2 == 0 else (1, 0)):
                        proc = workers[j]
                        proc.stdin.write(f'{32 if args.phase == "train" else 100}\n')
                        proc.stdin.flush()
                        row[j] = json.loads(proc.stdout.readline())
                    pairs.append(row)
                delta = lambda fn: round(median(fn(b)-fn(a) for a,b in pairs), 2)
                stages = {k: delta(lambda r:r['stages'][k]) for k in pairs[0][0]['stages']
                          if k.startswith('resident_stage.') and k in pairs[0][1]['stages']}
                native = 'training_batch' if args.phase == 'train' else 'resident_forward'
                summary = dict(wall=delta(lambda r:r['wall']), gpu=delta(lambda r:r['gpu'][native]), stages=stages)
                print(f'{scene} {kind} {summary}', flush=True)
                results.append(dict(scene=scene, model=kind, summary=summary, pairs=pairs, checksum=checks[0]))
                args.output.write_text(json.dumps(results, indent=2))
            finally:
                for proc in workers:
                    proc.stdin.close()
                for proc in workers:
                    proc.wait()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--base', type=Path, default=Path('/private/tmp/gi-metal-raster/base'))
    p.add_argument('--phase', choices=('train','render','batch'), default='train')
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--scene')
    p.add_argument('--kind')
    p.add_argument('--cases', default='kodim01,kodim13,0801x2,0828x2')
    p.add_argument('--pairs', type=int, default=8)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    (worker if args.worker else compare)(args)

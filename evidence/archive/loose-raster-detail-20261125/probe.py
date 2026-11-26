"""Fixed-geometry Metal raster ablations. Probe outputs are diagnostic only."""
import argparse
import ctypes as c
import json
from pathlib import Path
from random import Random
from statistics import median
import sys

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', default='/private/tmp/gi-metal-raster/probes')
p.add_argument('--cases', default='kodim01,0828x2')
p.add_argument('--repeats', type=int, default=16)
p.add_argument('--rounds', type=int, default=16)
args = p.parse_args()
sys.path.insert(0, args.source)
import torch
from gaussianimage import _load_image, _model, _read_checkpoint
from gsplat import backend
from gsplat.resident import _State, _buffers, _check
from gsplat.training import MetalTrainer

root = Path(__file__).resolve().parents[3]
corpus = root/'runs/paper50k-kodak-div30-operators'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
modes = {
    'render': (0, ('full','output_only','staging_masks_iteration','fast_exp','proxy_no_exp','single_channel_blend','cached_axis_masks')),
    'backward': (1, ('full','support_traversal','proxy_no_exp','rgb_only','proxy_no_grad_load','no_simd_reduction','fast_exp')),
    'render_mse': (2, ('full','mse_output_without_raster')),
}
random = Random(713)
results = []
with backend.use_backend('metal'), torch.no_grad():
    for scene in args.cases.split(','):
        dataset = 'kodak' if scene.startswith('kodim') else 'div2k'
        folder = 'kodak' if dataset == 'kodak' else 'DIV2K_valid_LR_bicubic/X2'
        target = _load_image(root/'dataset'/folder/(scene+'.png'))
        for kind in ('cholesky','rs'):
            weights, config = _read_checkpoint(corpus/dataset/kind/scene/'gaussian_model.pth.tar')
            model = _model(config, tuple(config['size']))
            model.load_state_dict(weights)
            model.eval()
            rs = kind=='rs'
            inputs = tuple(t.detach().contiguous() for t in (
                model.get_xyz, model.get_scaling if rs else model.get_cholesky_elements,
                model.get_rotation if rs else torch.empty(0), model.get_features, model._opacity, model.background))
            renderer = _State(model.init_num_points, model.W, model.H, rs, planar=True, inference=True)
            renderer.forward(inputs, (None,None,None), 0)
            assert renderer.profile()[0].fixed_tile_id_bytes == 2
            with MetalTrainer(model,target) as trainer:
                trainer.step_many(8)
                assert trainer._state.profile()[0].fixed_tile_id_bytes == 2
                call=renderer.library.gi_metal_raster_probe
                call.argtypes=[c.c_void_p,c.c_uint,c.c_uint,c.c_uint]
                call.restype=c.c_char_p
                samples_by_direction = {}
                for key in ('backward','render_mse','render'):
                    direction, names=modes[key]
                    state=renderer if key=='render' else trainer._state
                    def measure(i,repeats):
                        _check(call(state.handle,direction,repeats,i))
                        return 1e6*state.profile()[0].summary.gpu_seconds/repeats
                    variants = [*range(len(names))]
                    if key == 'render':
                        variants[-1] = 7
                    for i in variants:
                        measure(i,4)
                    if key == 'render':
                        download = state.library.gi_metal_diagnostic_buffer
                        download.argtypes = [c.c_void_p, c.c_uint, c.POINTER(backend._Buffer)]
                        download.restype = c.c_char_p
                        reference = torch.empty((3, model.H, model.W))
                        cached = torch.empty_like(reference)
                        measure(0,1)
                        _check(download(state.handle,23,_buffers((reference,))))
                        measure(7,1)
                        _check(download(state.handle,23,_buffers((cached,))))
                        assert torch.equal(reference.view(torch.uint8), cached.view(torch.uint8))
                    samples=[]
                    for _ in range(args.rounds):
                        order=list(range(len(names)))
                        random.shuffle(order)
                        row={}
                        for i in order:
                            row[names[i]]=measure(variants[i],args.repeats)
                        samples.append(row)
                    print(scene,kind,key,{n:round(median(row[n] for row in samples),1) for n in names},flush=True)
                    samples_by_direction[key]=samples
                results.append(dict(dataset=dataset,scene=scene,model=kind,repeats=args.repeats,samples=samples_by_direction))
            renderer.close()
            Path(__file__).with_name('inner-probes.json').write_text(json.dumps(results,indent=2))

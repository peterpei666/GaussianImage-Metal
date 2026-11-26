"""Fast-path composition for synthetic input shapes and decoded attributes."""
import os
import unittest
from unittest.mock import patch

import torch
from gaussianimage import _model
from gsplat import backend,resident
from gsplat.training import MetalTrainer


@unittest.skipUnless(os.environ.get('GI_TEST_METAL')=='1','requires Metal')
class PortableOptimizations(unittest.TestCase):
    def setUp(self):
        # Pin the original tie/member contract; optimized modes have separate
        # coverage/gradient tests and real-image quality measurements.
        options = backend.use_metal_options(raster_mode="legacy")
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    def test_broadcast_and_strided_activations_use_cache_and_track_alias_edits(self):
        if resident._cpu_tanh_function() is None:
            self.skipTest('native CPU activation function unavailable')
        torch.manual_seed(2646)
        with backend.use_backend('metal'):
            for kind in ('cholesky','rs'):
                dimensions=3 if kind=='cholesky' else 2
                for form in ('scalar','channel','row','full'):
                    with self.subTest(kind=kind,form=form):
                        model=_model(dict(model=kind,points=31,quantized=False),(37,35))
                        key='cholesky_bound' if kind=='cholesky' else 'bound'
                        shape={'scalar':(),'channel':(1,dimensions),'row':(31,1),'full':(31,dimensions)}[form]
                        bound=torch.full(shape,.23)
                        setattr(model,key,bound)
                        for parameter in model.parameters():
                            storage=torch.empty((*parameter.shape[:-1],parameter.shape[-1]*2))[...,::2]
                            storage.copy_(parameter.detach())
                            parameter.data=storage
                        with torch.enable_grad():reference=model()['render'].detach()
                        library=resident._library()
                        with patch.object(library,'gi_resident_activate',wraps=library.gi_resident_activate) as activate,torch.no_grad():
                            first=model()['render']
                            second=model()['render']
                            torch.testing.assert_close(first,reference,atol=2e-6,rtol=2e-5)
                            torch.testing.assert_close(second,reference,atol=2e-6,rtol=2e-5)
                            bound.numpy()[...] += .07
                            model._xyz.detach().numpy()[...] += .03
                            changed=model()['render']
                            self.assertEqual(activate.call_count,3)
                        with torch.enable_grad():expected=model()['render'].detach()
                        torch.testing.assert_close(changed,expected,atol=2e-6,rtol=2e-5)

    def test_math_sort_and_exponent_compose_above_both_fixed_limits(self):
        torch.manual_seed(2846)
        with backend.use_backend('metal'),patch.dict(os.environ,GSPLAT_METAL_PROFILE_MODE='production'):
            for kind in ('cholesky','rs'):
                for size,count in (((37,35),64),((769,513),65536),((2049,1025),64)):
                    model=_model(dict(model=kind,points=count,quantized=False),size)
                    with torch.no_grad():model._features_dc.mul_(.015)
                    with torch.enable_grad():expected=model()['render'].detach()
                    for math in ('precise','raster-fast','fast'):
                        for order in ('stable','unordered'):
                            for exponential in ('precise','fast'):
                                with self.subTest(kind=kind,size=size,count=count,math=math,order=order,exp=exponential),torch.no_grad(),backend.use_metal_options(
                                        math_mode=math,sorting=order,inference_sort=order,inference_exp=exponential):
                                    events=[]
                                    with backend.profile_kernels(events.append):image=model()['render']
                                    if math == 'fast':
                                        # Global fast projection can move a few samples across
                                        # the 1/255 alpha cutoff. Check the image-wide error too.
                                        torch.testing.assert_close(image,expected,atol=1e-4,rtol=1e-3)
                                        self.assertLess((image-expected).square().mean().sqrt().item(),2e-6)
                                    else:
                                        torch.testing.assert_close(image,expected,atol=2e-5,rtol=2e-4)
                                    event=next(x for x in events if x['name']=='resident_forward')
                                    self.assertEqual(event['fixed_tile_id_bytes'],2 if count==64 and size==(37,35) else 0)
                                    self.assertEqual(event['capacity_retries'],0)

    def test_general_training_keeps_batching_across_math_and_sort_options(self):
        torch.manual_seed(2946)
        with backend.use_backend('metal'),patch.dict(os.environ,GSPLAT_METAL_PROFILE_MODE='production'):
            for kind in ('cholesky','rs'):
                for size,count in (((769,513),65536),((2049,1025),64)):
                    model=_model(dict(model=kind,points=count,quantized=False),size)
                    initial={key:value.clone() for key,value in model.state_dict().items()}
                    target=torch.rand(1,3,size[1],size[0])
                    for math in ('precise','raster-fast','fast'):
                        for order in ('stable','unordered'):
                            model.load_state_dict(initial)
                            # Each run owns a fresh optimizer/scheduler and GPU state.
                            model.optimizer.state.clear()
                            model.optimizer.param_groups[0].pop('step',None)
                            model.scheduler=torch.optim.lr_scheduler.StepLR(model.optimizer,step_size=20000,gamma=.5)
                            with self.subTest(kind=kind,size=size,math=math,order=order),backend.use_metal_options(math_mode=math,sorting=order):
                                with MetalTrainer(model,target) as trainer:
                                    events=[]
                                    with backend.profile_kernels(events.append):
                                        losses=trainer.step_many(2,profile_batches=True)
                                event=next(x for x in events if x['name']=='training_batch')
                                self.assertEqual(event['fixed_tile_id_bytes'],0)
                                self.assertEqual(event['steps_completed'],2)
                                self.assertTrue(all(torch.isfinite(loss) for loss,_ in losses))

    def test_quantized_decode_uses_fast_inference_with_precise_override(self):
        torch.manual_seed(3046)
        with backend.use_backend('metal'),patch.dict(os.environ,GSPLAT_METAL_PROFILE_MODE='production'):
            for kind in ('cholesky','rs'):
                for size in ((37,35),(2049,1025)):
                    model=_model(dict(model=kind,points=33,quantized=True),size)
                    model._init_data()
                    model.train_iter_quantize(torch.rand(1,3,size[1],size[0]))
                    model.eval()
                    with torch.enable_grad():reference=model.forward_quantize()['render'].detach()
                    with torch.no_grad():encoding=model.compress_wo_ec()
                    for exponential in ('precise','fast'):
                        with torch.no_grad(),backend.use_metal_options(inference_exp=exponential):
                            events=[]
                            with backend.profile_kernels(events.append):image=model.decompress_wo_ec(encoding)['render']
                            torch.testing.assert_close(image,reference,atol=2e-6,rtol=2e-5)
                            event=next(x for x in events if x['name']=='resident_forward')
                            self.assertEqual(event['fixed_tile_id_bytes'],2 if size==(37,35) else 0)

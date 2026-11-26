"""Synthetic input coverage independent of the paper datasets."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from gaussianimage import _load_image, _model, _read_checkpoint, _save_checkpoint
from gsplat import backend
from gsplat.training import MetalTrainer


class ImageInputs(unittest.TestCase):
    def test_custom_covariance_offsets_roundtrip(self):
        with TemporaryDirectory() as directory,backend.use_backend('cpu'):
            for kind in ('cholesky','rs'):
                dimensions=3 if kind=='cholesky' else 2
                for shape in ((),(4,1),(4,dimensions)):
                    config=dict(model=kind,points=4,quantized=False,size=[17,19])
                    model=_model(config,(17,19))
                    key='cholesky_bound' if kind=='cholesky' else 'bound'
                    setattr(model,key,torch.full(shape,.31))
                    path=Path(directory)/'checkpoint.pt'
                    _save_checkpoint(path,config,model)
                    state,loaded_config=_read_checkpoint(path)
                    restored=_model(loaded_config,(17,19))
                    restored.load_state_dict(state)
                    torch.testing.assert_close(restored()['render'],model()['render'],atol=0,rtol=0)

    def test_codec_index_bit_widths(self):
        for kind in ('cholesky','rs'):
            model=_model(dict(model=kind,points=3,quantized=True),(17,19))
            indices=torch.zeros(3,2,dtype=torch.long)
            encoding=dict(feature_dc_index=indices)
            if kind=='cholesky':
                encoding['quant_cholesky_elements']=torch.zeros(3,3)
            else:
                encoding.update(quant_scaling=torch.zeros(3,2),quant_rotation=torch.zeros(3,1))
            base=model.analysis_wo_ec(encoding)['feature_dc_bpp']
            for maximum,width in ((1,1),(2,2),(4,3),(7,3)):
                indices[-1,-1]=maximum
                bits=model.analysis_wo_ec(encoding)['feature_dc_bpp']
                self.assertAlmostEqual(bits-base,indices.numel()*width/(17*19))

    def test_common_modes_and_high_bit_depth(self):
        with TemporaryDirectory() as directory:
            for mode in ('RGB','RGBA','L','P','CMYK'):
                path=Path(directory)/(mode+('.tiff' if mode=='CMYK' else '.png'))
                image=Image.new(mode,(13,7))
                image.save(path)
                actual=_load_image(path)
                self.assertEqual(actual.shape,(1,3,7,13))
                self.assertEqual(actual.dtype,torch.float32)
                self.assertTrue(torch.isfinite(actual).all())
            path=Path(directory)/'gray16.png'
            Image.fromarray(np.array([[0,32768,65535]],dtype=np.uint16)).save(path)
            torch.testing.assert_close(_load_image(path)[0,0,0],
                                       torch.tensor([0,32768/65535,1]))
            path=Path(directory)/'float.tiff'
            Image.fromarray(np.array([[0,.25,1]],dtype=np.float32)).save(path)
            torch.testing.assert_close(_load_image(path)[0,0,0],torch.tensor([0,.25,1]))
            Image.fromarray(np.array([[0,2]],dtype=np.float32)).save(path)
            with self.assertRaisesRegex(ValueError,'normalized'):
                _load_image(path)
            path=Path(directory)/'rotated.jpg'
            exif=Image.Exif()
            exif[274]=6
            Image.new('RGB',(13,7)).save(path,exif=exif)
            self.assertEqual(_load_image(path).shape,(1,3,13,7))

    def test_model_dimensions_fail_before_native_allocation(self):
        for kind in ('cholesky','rs'):
            for size,n in (((0,17),64),((17,-1),64),((17,19),-1)):
                with self.subTest(kind=kind,size=size,n=n),self.assertRaises(ValueError):
                    _model(dict(model=kind,points=n,quantized=False),size)


@unittest.skipUnless(os.environ.get('GI_TEST_METAL')=='1','requires Metal')
class GeneralMetal(unittest.TestCase):
    def setUp(self):
        # Pin the original tie/member contract; optimized modes have separate
        # coverage/gradient tests and real-image quality measurements.
        options = backend.use_metal_options(raster_mode="legacy")
        options.__enter__()
        self.addCleanup(options.__exit__, None, None, None)

    def test_large_step_request_is_chunked_at_scheduler_boundaries(self):
        torch.manual_seed(713)
        with backend.use_backend('metal'):
            reference,native=[_model(dict(model='rs',points=33,quantized=False),(19,17))
                              for _ in range(2)]
            native.load_state_dict(reference.state_dict())
            for model in (reference,native):
                model.scheduler=torch.optim.lr_scheduler.StepLR(model.optimizer,step_size=7,gamma=.6)
            target=torch.rand(1,3,17,19)
            with MetalTrainer(reference,target) as first,MetalTrainer(native,target) as second:
                expected=[first.step()[0] for _ in range(33)]
                actual=[loss for loss,_ in second.step_many(33)]
                torch.testing.assert_close(torch.stack(actual),torch.stack(expected),atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(second.snapshot()['parameters'],first.snapshot()['parameters'],
                                           atol=2e-5,rtol=2e-4)
                self.assertEqual(second.steps,33)
                self.assertEqual(second.group['lr'],first.group['lr'])

    def test_empty_models_render_background(self):
        from gsplat.rendering import MetalRenderer
        with backend.use_backend('metal'),torch.no_grad():
            for kind in ('cholesky','rs'):
                model=_model(dict(model=kind,points=0,quantized=False),(31,33))
                expected=torch.ones(1,3,33,31)
                torch.testing.assert_close(model()['render'],expected)
                with MetalRenderer(model) as renderer:
                    torch.testing.assert_close(renderer.render(),expected)

    def test_noncontiguous_parameters_and_target(self):
        torch.manual_seed(431)
        with backend.use_backend('metal'),backend.use_metal_options(
                inference_exp='precise',training_reduction='stable'):
            for kind in ('cholesky','rs'):
                reference,native=[_model(dict(model=kind,points=31,quantized=False),(23,19))
                                  for _ in range(2)]
                native.load_state_dict(reference.state_dict())
                for p in native.parameters():
                    shape=(*p.shape[:-1],2*p.shape[-1])
                    storage=torch.empty(shape)[...,::2]
                    storage.copy_(p.detach())
                    p.data=storage
                for name in ('_opacity','background'):
                    value=getattr(native,name)
                    shape=(*value.shape[:-1],2*value.shape[-1])
                    storage=torch.full(shape,float('nan'))[...,::2]
                    storage.copy_(value)
                    setattr(native,name,storage)
                target=torch.rand(1,3,23,19).transpose(-1,-2)
                with MetalTrainer(native,target) as trainer:
                    for _ in range(2):
                        loss,_=reference.train_iter(target)
                        actual,_=trainer.step()
                        torch.testing.assert_close(actual,loss,atol=2e-6,rtol=2e-4)
                torch.testing.assert_close(tuple(native.parameters()),tuple(reference.parameters()),
                                           atol=2e-5,rtol=3e-3)

    def test_single_gaussian_codec(self):
        with backend.use_backend('metal'):
            for kind in ('cholesky','rs'):
                model=_model(dict(model=kind,points=1,quantized=True),(17,19))
                model._init_data()
                target=torch.rand(1,3,19,17)
                loss,_=model.train_iter_quantize(target)
                self.assertTrue(torch.isfinite(loss))
                with torch.no_grad():
                    model.eval()
                    image=model.forward_quantize()['render']
                    encoding=model.compress_wo_ec()
                    actual=model.decompress_wo_ec(encoding)['render']
                    torch.testing.assert_close(actual,image,atol=2e-6,rtol=2e-5)
                    self.assertTrue(model.analysis_wo_ec(encoding)['bpp']>0)

    def test_broadcast_offsets_and_nondefault_optimizer(self):
        from optimizer import Adan
        torch.manual_seed(261126)
        with backend.use_backend('metal'),backend.use_metal_options(
                training_reduction='stable',inference_exp='precise'):
            for kind in ('cholesky','rs'):
                n=3 if kind=='cholesky' else 2
                for form in ('scalar','row','per_gaussian'):
                    with self.subTest(kind=kind,form=form):
                        models=[_model(dict(model=kind,points=n,quantized=False),(23,19)) for _ in range(2)]
                        for m in models:
                            dimensions=3 if kind=='cholesky' else 2
                            bound=(torch.tensor(.31) if form=='scalar' else
                                   torch.linspace(.2,.4,n).view(n,1) if form=='row' else
                                   torch.linspace(.2,.6,n*dimensions).view(n,dimensions))
                            if kind=='cholesky':m.cholesky_bound=bound
                            else:m.bound=bound
                            m.optimizer=Adan(m.parameters(),lr=.002,betas=(.8,.7,.9),eps=1e-6,
                                             weight_decay=.03,no_prox=True)
                            m.scheduler=torch.optim.lr_scheduler.StepLR(m.optimizer,step_size=2,gamma=.6)
                        reference,native=models
                        native.load_state_dict(reference.state_dict())
                        target=torch.rand(1,3,19,23)
                        with MetalTrainer(native,target) as trainer:
                            for _ in range(4):
                                expected,_=reference.train_iter(target)
                                actual,_=trainer.step()
                                torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-4)
                        torch.testing.assert_close(tuple(native.parameters()),tuple(reference.parameters()),
                                                   atol=2e-5,rtol=3e-3)
                        self.assertEqual(native.optimizer.param_groups[0]['lr'],
                                         reference.optimizer.param_groups[0]['lr'])

    def test_invalid_auxiliary_inputs_are_rejected(self):
        with backend.use_backend('metal'):
            m=_model(dict(model='rs',points=4,quantized=False),(17,19))
            target=torch.zeros(1,3,19,17)
            m.background=m.background.double()
            with self.assertRaisesRegex(ValueError,'float32'):
                MetalTrainer(m,target)
            m.background=m.background.float()
            m.rotation_activation=torch.tanh
            with self.assertRaisesRegex(ValueError,'sigmoid'):
                MetalTrainer(m,target)

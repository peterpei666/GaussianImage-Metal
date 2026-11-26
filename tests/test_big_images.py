"""Full-resolution metric equivalence and conservative automatic path selection."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from pytorch_msssim import ms_ssim
from benchmarks.big_images import inventory, validated_modes
from benchmarks.large_image_metrics import full_resolution_metrics


class BigImages(unittest.TestCase):
    def test_stripes_preserve_all_full_resolution_ssim_centers(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            generator = torch.Generator().manual_seed(2626)
            for height, width in ((192,208),(193,211)):
                image = torch.rand((1,3,height,width),generator=generator)
                target = image*.9+torch.rand(image.shape,generator=generator)*.1
                reference = ms_ssim(image,target,data_range=1).item()
                for stripe in (1,37,128,1000):
                    actual = full_resolution_metrics(image,target,stripe)
                    self.assertAlmostEqual(actual['ms_ssim'],reference,delta=3e-7)
                    self.assertAlmostEqual(actual['mse'],
                        (image-target).square().double().mean().item(),delta=1e-15)
        finally:
            torch.set_num_threads(previous)

    def test_identical_and_small_images(self):
        image = torch.rand(1,3,17,19)
        result = full_resolution_metrics(image,image,4)
        self.assertEqual(result['psnr'],'inf')
        self.assertIsNone(result['ms_ssim'])
        with self.assertRaises(ValueError):
            full_resolution_metrics(image,image,0)

    def test_auto_math_requires_completed_long_quality_comparisons(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(validated_modes(root,'rs'),{'current'})
            (root/'products_manifest.json').write_text(json.dumps(dict(iterations=50000)))
            groups = {f'{name}/rs':dict(mean_psnr=35.,mean_ms_ssim=.99) for name in ('kodak','div2k')}
            for name in ('current','training-fast-exp'):
                folder = root/'paths'/name
                folder.mkdir(parents=True)
                (folder/'summary.json').write_text(json.dumps(dict(complete=True,groups=groups)))
            self.assertEqual(validated_modes(root,'rs'),{'current','fast-exp'})
            groups['div2k/rs']['mean_psnr'] -= .1
            (root/'paths/training-fast-exp/summary.json').write_text(json.dumps(dict(complete=True,groups=groups)))
            self.assertEqual(validated_modes(root,'rs'),{'current'})

    def test_inventory_preserves_exif_rotated_source_pixels(self):
        from PIL import Image
        with TemporaryDirectory() as directory:
            exif = Image.Exif()
            exif[274] = 8
            Image.new('RGB',(17,19)).save(Path(directory)/'camera.JPG',exif=exif)
            rows = inventory(Path(directory))
            self.assertEqual((rows[0]['width'],rows[0]['height'],rows[0]['pixels']),(19,17,323))

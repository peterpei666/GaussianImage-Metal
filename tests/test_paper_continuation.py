"""Protect the continuation queue and borrowed-weight result provenance."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from benchmarks.continuations import paper_20261129 as driver


class ContinuationTests(TestCase):
    def test_render_and_unrelated_controls_never_enter_training_queue(self):
        names = ['current', 'autograd', 'precise-render', 'stable-render',
                 'uncached-activations', 'spin-wait', 'legacy-raster', 'ellipse-only',
                 'subgroup16-only', 'ballot-only']
        stages = [dict(profile=n, options={'train_batch':16}, scenes=172,
                       command=['original-worker',n]) for n in names]
        manifest = dict(stages=stages, iterations=50000, scenes=1720,
                        training_steps=86000000, coverage={'train_batch':['16']})
        result = driver.reduced(manifest)
        self.assertEqual([s['profile'] for s in result['stages']],
                         ['current','legacy-raster','ellipse-only','subgroup16-only','ballot-only'])
        self.assertEqual(result['training_steps'],50000*172*5)
        for stage in result['stages']:
            self.assertIs(stage,stages[names.index(stage['profile'])])
        self.assertEqual(len(manifest['stages']),10)

    def test_inference_resume_rejects_mutated_checkpoint_and_driver(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image=root/'image.png'; image.write_bytes(b'image')
            checkpoint=root/'gaussian_model.pth.tar'; checkpoint.write_bytes(b'weights')
            measurement=root/'measurement.json'
            measurement.write_text(json.dumps({'identity':{'image_sha256':driver.sha256(image)}}))
            dest=root/'evaluation.json'
            job=dict(scene=str(root),image=str(image),destination=str(dest))
            result=dict(complete=True,validation_only=False,job=job,code_sha256='source',
                        driver_sha256=driver.sha256(Path(driver.__file__)),runtime={'test':1},
                        source_measurement_sha256=driver.sha256(measurement),
                        checkpoint_sha256=driver.sha256(checkpoint))
            dest.write_text(json.dumps(result))
            with patch.object(driver,'runtime',return_value={'test':1}):
                self.assertTrue(driver.valid_evaluation(job,{'code_sha256':'source'}))
                checkpoint.write_bytes(b'changed weights')
                with self.assertRaisesRegex(ValueError,'identity mismatch'):
                    driver.valid_evaluation(job,{'code_sha256':'source'})
                checkpoint.write_bytes(b'weights')
                result['driver_sha256']='changed-driver'
                dest.write_text(json.dumps(result))
                with self.assertRaisesRegex(ValueError,'identity mismatch'):
                    driver.valid_evaluation(job,{'code_sha256':'source'})

    def test_validation_data_cannot_be_reused_as_formal_measurement(self):
        with TemporaryDirectory() as directory:
            dest=Path(directory)/'evaluation.json'
            dest.write_text(json.dumps(dict(complete=True,validation_only=True,job={})))
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                driver.valid_evaluation({'destination':str(dest),'scene':directory},{})

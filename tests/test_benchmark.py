"""Final benchmark scope, statistical boundaries, and immutable resume provenance."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from benchmarks import run as suite


def args(**changes):
    values = dict(profiles=['all'], tables=['table1', 'table3'], smoke=False, limit=0, threads=2)
    return SimpleNamespace(**(values | changes))


def datasets():
    return {name: [dict(path=f'/data/{name}/{i}.png', sha256=str(i), index=i, size=[768, 512])
                   for i in range(count)] for name, count in [('kodak', 24), ('div2k', 100)]}


def record(job, seconds=10, psnr=38, fps=1000):
    steps = job['iterations']
    blocks = [dict(first=i, last=min(i+4999, steps), seconds=1) for i in range(1, steps+1, 5000)]
    return dict(complete=True, role='measure', job=job,
        phases=dict(training=dict(steps=steps, loop_seconds=seconds, fit_ready_seconds=seconds+1,
                                  export_seconds=.1, final_lr=.001*.5**(steps//20000), blocks=blocks),
                    quality=dict(psnr=psnr, ms_ssim=.996), paper_timing=dict(fps=fps, repeats=100)),
        overall_memory=dict(process_lifetime_peak_rss_bytes=1234, metal_observed_peak_bytes=5678))


class FinalBenchmark(unittest.TestCase):
    def test_full_queue_matches_final_measured_scope(self):
        manifest = suite.plan(args(), datasets())
        self.assertEqual(manifest['scenes'], 2580)
        self.assertEqual(manifest['training_steps'], 129000000)
        self.assertEqual(manifest['inference_checkpoints'], 344)
        self.assertEqual(manifest['inference_measurements'], 1032)
        self.assertEqual(manifest['inference_training_steps'], 0)
        self.assertTrue({'autograd', 'uncached-activations', 'spin-wait', 'precise-render', 'stable-render'}.isdisjoint(suite.PROFILES))
        self.assertFalse(any(j['points'] == 30000 and j['dataset'] == 'div2k' for j in manifest['jobs']))

    def test_smoke_and_subset_never_gain_paper_speed_ratios(self):
        observed = dict(completed=24, expected=24, mean_psnr=44, mean_ms_ssim=.998,
                        mean_image_fps=2000, mean_training_seconds=70)
        for full, steps in [(False, 50000), (True, 16)]:
            row = suite.compare_group(70000, 'kodak/cholesky', observed, full, steps)
            self.assertFalse(row['comparison_complete'])
            self.assertNotIn('training_speed_vs_paper', row)
        observed['completed'] = 23
        self.assertFalse(suite.compare_group(70000, 'kodak/cholesky', observed, True, 50000)['comparison_complete'])
        observed.update(completed=1, expected=1)
        self.assertFalse(suite.compare_group(70000, 'kodak/cholesky', observed, True, 50000)['comparison_complete'])
        self.assertFalse(suite.compare_group(30000, 'div2k/cholesky', observed, True, 50000)['comparison_complete'])

    def test_each_budget_uses_its_own_paper_reference(self):
        for points, group in [(70000, 'kodak/cholesky'), (30000, 'kodak/rs')]:
            ref = suite.REFERENCES[(points, group)]
            observed = dict(completed=24, expected=24, mean_psnr=ref['psnr'], mean_ms_ssim=ref['ms_ssim'],
                            mean_image_fps=ref['fps'], mean_training_seconds=ref['training_seconds'])
            row = suite.compare_group(points, group, observed, True, 50000)
            self.assertEqual(row['training_speed_vs_paper'], 1)
            self.assertEqual(row['fps_percent_of_paper'], 100)

    def test_manifest_rejects_setting_source_runtime_and_input_changes(self):
        manifest = suite.plan(args(), datasets())
        for mutate in [lambda p:p['identity'].update(code_sha256='other'),
                       lambda p:p['identity'].update(runtime={}),
                       lambda p:p['jobs'][0]['options'].update(math_mode='fast'),
                       lambda p:p['jobs'][0]['image'].update(sha256='other')]:
            changed = copy.deepcopy(manifest); mutate(changed)
            with self.assertRaisesRegex(ValueError, 'identity changed'): suite.check_manifest(manifest, changed)

    def fixture(self, root):
        image = root/'image.png'; image.write_bytes(b'image')
        data = dict(path=str(image), sha256=suite.sha256(image), index=0, size=[768,512])
        manifest = suite.plan(args(profiles=['current'], tables=['table3'], limit=1), {'kodak':[data]})
        job = manifest['jobs'][0]; folder = root/job['id']; folder.mkdir(parents=True)
        checkpoint = folder/'gaussian_model.pth.tar'; checkpoint.write_bytes(b'weights')
        value = record(job); value['identity'] = suite.expected_identity(job, manifest)
        value['checkpoint_sha256'] = suite.sha256(checkpoint)
        suite.save(folder/'measurement.json', value)
        return manifest, job, folder

    def test_resume_rejects_changed_weights_image_and_missing_steps(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); manifest, job, folder = self.fixture(root)
            self.assertIsNotNone(suite.valid_measurement(root, job, manifest))
            weights = folder/'gaussian_model.pth.tar'; weights.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'mismatch'): suite.valid_measurement(root, job, manifest)
            weights.write_bytes(b'weights')
            path = Path(job['image']['path']); path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'mismatch'): suite.valid_measurement(root, job, manifest)
            path.write_bytes(b'image')
            value = suite.load(folder/'measurement.json'); value['phases']['training']['blocks'][0]['first']=2
            suite.save(folder/'measurement.json', value)
            with self.assertRaisesRegex(ValueError, 'training block'): suite.valid_measurement(root, job, manifest)

    def test_inference_is_bound_to_source_and_never_retrains(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); manifest, job, folder = self.fixture(root)
            value = dict(complete=True, job=job, identity=suite.expected_identity(job,manifest), training_steps=0,
                source_measurement_sha256=suite.sha256(folder/'measurement.json'),
                checkpoint_sha256=suite.sha256(folder/'gaussian_model.pth.tar'),
                variants={name:dict(fps=1000,seconds_per_frame=.001,quality=dict(psnr=38,ms_ssim=.996)) for name in suite.VARIANTS})
            suite.save(folder/'inference.json', value)
            self.assertIsNotNone(suite.valid_inference(root, job, manifest))
            value['training_steps']=1; suite.save(folder/'inference.json',value)
            with self.assertRaisesRegex(ValueError,'provenance'): suite.valid_inference(root,job,manifest)
            value['training_steps']=0; value['source_measurement_sha256']='other'; suite.save(folder/'inference.json',value)
            with self.assertRaisesRegex(ValueError,'provenance'): suite.valid_inference(root,job,manifest)

    def test_pairing_preserves_per_image_loss_and_ignores_diagnostics(self):
        data = datasets(); data['kodak'] = data['kodak'][:2]
        manifest = suite.plan(args(profiles=['current','fast-combined'],tables=['table3'],limit=2), data)
        rows = [record(j,seconds=10 if j['profile']=='current' else 8,
                       psnr=38 if j['profile']=='current' else (37.5 if j['image']['index']==0 else 38.5)) for j in manifest['jobs']]
        result = suite.summarize(manifest, rows, [])
        fast = [r for r in result['options'] if r['profile']=='fast-combined']
        self.assertEqual(len(fast),2)
        self.assertEqual(fast[0]['training_speedup'],1.25)
        self.assertEqual(fast[0]['psnr_delta'],0)
        self.assertEqual(fast[0]['worst_image_psnr_delta'],-.5)
        self.assertEqual(fast[0]['images_losing_over_01db'],1)
        self.assertFalse(result['complete'])  # reused inference is still missing
        self.assertTrue(all(not r['comparison_complete'] for r in result['paper_comparisons']))
        with TemporaryDirectory() as temp:
            root=Path(temp); manifest,job,folder=self.fixture(root)
            before=suite.collect(root,manifest)
            suite.save(folder/'diagnostic.json',dict(memory=10**15,fps=1))
            self.assertEqual(before,suite.collect(root,manifest))

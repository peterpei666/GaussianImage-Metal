"""No GPU needed: enforce the measurement/diagnostic aggregation boundary."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('paper_suite_isolation', ROOT/'benchmarks/paper_full_suite.py')
suite = importlib.util.module_from_spec(spec)
spec.loader.exec_module(suite)


class PaperSuiteIsolation(unittest.TestCase):
    def test_diagnostic_memory_cannot_raise_main_peak_or_change_timing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'kodak/cholesky/kodim01'
            primary = dict(complete=True, role='measure', pid=101, started_ns=1, ended_ns=2,
                           identity=dict(code_sha256='code'), checkpoint_sha256='weights',
                           overall_memory=dict(process_lifetime_peak_rss_bytes=1234, metal_observed_peak_bytes=5678),
                           phases=dict(quality=dict(psnr=30,ms_ssim=.9),
                                       training=dict(loop_seconds=10,fit_ready_seconds=12,export_seconds=1), paper_timing=dict(fps=1000)))
            path = folder/'measurement.json'
            suite.save(path, primary)
            args = SimpleNamespace(output=root, limit=1)
            jobs = [('kodak','cholesky',0,Path('kodim01.png'))]
            before = suite.collect(args, jobs, 'code')
            digest = suite.sha256(path)
            auxiliary = dict(complete=True, role='diagnose', pid=202, started_ns=3, ended_ns=4,
                             identity=primary['identity'], checkpoint_sha256='weights',
                             measurement_sha256=digest,
                             diagnostic_memory=dict(process_lifetime_peak_rss_bytes=10**15,
                                                    metal_observed_peak_bytes=10**15),
                             phases=dict(render=dict(fps=1)))
            suite.save(folder/'diagnostic.json', auxiliary)
            after = suite.collect(args, jobs, 'code')
            self.assertEqual(before['groups'], after['groups'])
            self.assertEqual(after['records'][0]['process_peak_rss_bytes'], 1234)
            self.assertEqual(after['records'][0]['metal_peak_bytes'], 5678)
            self.assertEqual(after['records'][0]['full_fps'], 1000)
            self.assertEqual(after['records'][0]['training_ready_seconds'], 12)
            self.assertEqual(after['records'][0]['training_export_seconds'], 1)
            self.assertEqual(suite.sha256(path), digest)
            self.assertTrue(after['diagnostics_complete'])
            auxiliary['measurement_sha256'] = 'modified measurement'
            suite.save(folder/'diagnostic.json', auxiliary)
            with self.assertRaisesRegex(ValueError, 'isolation'):
                suite.collect(args, jobs, 'code')

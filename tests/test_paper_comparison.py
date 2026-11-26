"""Keep point budgets and partial samples out of misleading paper ratios."""
import unittest
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from benchmarks.paper_products import compare_group,collect,main


class PaperComparison(unittest.TestCase):
    def test_removed_qat_does_not_read_stale_codec_results(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'products_manifest.json').write_text(json.dumps(dict(codec=False,big_images=None)))
            (root/'codec').mkdir()
            (root/'codec/comparison.json').write_text('unused old codec output')
            collect(root,[],50000)
            result=json.loads((root/'comparison.json').read_text())
            self.assertTrue(result['complete'])
            self.assertFalse(result['qat_enabled'])
            self.assertNotIn('codec_report',result)

    def test_default_plan_has_no_qat_or_codec_jobs(self):
        args=SimpleNamespace(paths='current',smoke=False,skip_big_images=True,
                             big_images=Path('dataset/big_images'),output=Path('runs/test'),dry_run=True)
        output=io.StringIO()
        preflight=SimpleNamespace(stdout=json.dumps(dict(identity=dict(datasets={}))))
        with patch('benchmarks.paper_products.subprocess.run',return_value=preflight) as run,patch('sys.stdout',output):
            main(args)
        result=json.loads(output.getvalue())
        self.assertFalse(result['codec'])
        self.assertFalse(result['qat_enabled'])
        self.assertEqual(result['codec_scenes'],0)
        self.assertEqual(result['representation_scenes'],372)
        self.assertEqual(len(run.call_args_list),1)
        self.assertTrue(all('paper_codec.py' not in str(call) for call in run.call_args_list))

    def group(self):
        return dict(completed=24,expected=24,mean_psnr=44.08,mean_ms_ssim=.9985,
                    mean_image_fps=2092.17,mean_training_seconds=106.59)

    def test_main_table_uses_70k_reference(self):
        result=compare_group(70000,'kodak/cholesky',self.group(),True,50000)
        self.assertEqual(result['paper']['table'],'1')
        self.assertAlmostEqual(result['fps_percent_of_paper'],100)
        self.assertAlmostEqual(result['training_speed_vs_paper'],1)

    def test_partial_or_short_run_has_no_paper_speed_ratio(self):
        for full,steps in ((False,50000),(True,16)):
            result=compare_group(70000,'kodak/cholesky',self.group(),full,steps)
            self.assertNotIn('fps_percent_of_paper',result)
        group=self.group()
        group['completed']=23
        self.assertNotIn('fps_percent_of_paper',
                         compare_group(70000,'kodak/cholesky',group,True,50000))

    def test_div2k_30k_does_not_borrow_70k_fps(self):
        group=self.group()
        group.update(completed=100,expected=100)
        result=compare_group(30000,'div2k/cholesky',group,True,50000)
        self.assertIn('psnr_delta_db',result)
        self.assertNotIn('fps_percent_of_paper',result)

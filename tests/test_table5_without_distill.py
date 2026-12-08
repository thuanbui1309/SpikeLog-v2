"""Omitted distillation never dispatches, blocks, or loses its artifacts."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import report_results as report
from scripts import run_depth4_controls as launcher
from scripts.monitor_runs import snapshot
from src.utils.control_campaign import campaign_id, campaign_plan
from src.utils.registry import mark_failed
from tests.test_table5_60 import complete


class WithoutDistillationTests(unittest.TestCase):
    def test_failed_and_interrupted_kd_are_preserved_and_do_not_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for j in campaign_plan(campaign='table5-40'):
                complete(root,j)
            for depth in (2,4):
                for ds,_,seed,strategy,n in campaign_plan(depth=depth,campaign='normalization'):
                    if strategy!='distill':
                        continue
                    vid=campaign_id(ds,seed,strategy,depth=n)
                    folder=root/'results'/ds/vid
                    folder.mkdir(parents=True)
                    (folder/'best_model.pth').write_bytes(b'preserve original KD checkpoint')
                    (folder/'training_log.json').write_text('{"epochs": []}')
                    mark_failed(tmp,ds,vid,'previously interrupted KD')
            before={p:p.read_bytes() for p in (root/'results').rglob('*') if p.is_file()}
            with patch.object(launcher,'ROOT',root),patch.object(launcher,'run_jobs') as run, \
                    patch('sys.argv',['run','--campaign','table5-60']), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                launcher.main()
                run.assert_not_called()
                self.assertEqual(out.getvalue().count('[skip]'),40)
            for name in ('table5-40','table5-60'):
                text=snapshot(root,campaign=name)
                self.assertIn('TOTAL completed=40/40; active=0',text)
                self.assertNotIn('failed=1',text)
                with patch('sys.argv',['report','--root',tmp,'--scope',name]), \
                        contextlib.redirect_stdout(io.StringIO()) as report_out:
                    report.main()
                self.assertNotIn('BSPN + distillation',report_out.getvalue())
                self.assertNotIn('_distill_seed',report_out.getvalue())
            self.assertEqual(before,{p:p.read_bytes() for p in before})

    def test_retained_pending_job_still_requires_source(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(launcher,'ROOT',Path(tmp)),patch.object(launcher,'run_jobs') as run, \
                patch('sys.argv',['run','--campaign','table5-40','--check-sources']):
            with self.assertRaises(ValueError) as error:
                launcher.main()
            self.assertEqual(str(error.exception).count('/S1 N'),20)
            run.assert_not_called()

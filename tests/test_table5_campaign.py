"""The narrowed Table 5 queue reuses sources without dispatching controls."""
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts import report_results as report
from scripts import run_depth4_controls as launcher
from scripts.monitor_runs import snapshot
from src.utils.control_campaign import campaign_id, campaign_plan
from src.utils.registry import mark_completed
from tests.test_additional108 import n6_sources
from tests.test_additional_controls import sources
from tests.test_depth4_controls import ROOT


class Table5Tests(unittest.TestCase):
    def test_exact_subset_and_order(self):
        jobs = campaign_plan(campaign='table5')
        old = campaign_plan(depth=6, campaign='additional108')
        self.assertEqual(jobs, [j for j in old if j[3] in ('posttraining','finetune','distill')])
        self.assertEqual(Counter(j[3] for j in jobs), {'posttraining':24,'finetune':24,'distill':24})
        self.assertEqual(len({(j[0], campaign_id(j[0],j[2],j[3],depth=j[4])) for j in jobs}),72)

    def test_dispatch_replay_and_source_only_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources(root)
            for ds in ('spirit','bgl','thunderbird','hdfs'):
                n6_sources(root,ds)
            before = {p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            with patch.object(launcher,'ROOT',root), patch.object(launcher,'run_jobs') as run, \
                    patch.object(launcher,'file_lock') as lock, \
                    patch.object(sys,'argv',['run','--campaign','table5','--check-sources']), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                launcher.main()
                self.assertIn('24 sources',out.getvalue())
                run.assert_not_called()
                lock.assert_not_called()
            self.assertEqual(before,{p:p.read_bytes() for p in root.rglob('*') if p.is_file()})
            batches=[]
            def queue(jobs,workers):
                batches.append((len(jobs),workers))
                for name,command,_ in jobs:
                    self.assertNotIn('--depth',command)
                    if name.endswith('/prepare'):
                        continue
                    ds,vid=name.split('/')
                    self.assertTrue(vid.startswith('abl_n'))
                    index=int(command[command.index('--job')+1])
                    j=campaign_plan(ds,campaign='table5')[index]
                    self.assertEqual(vid,campaign_id(ds,j[2],j[3],depth=j[4]))
                    mark_completed(tmp,ds,vid,{})
            with patch.object(launcher,'ROOT',root),patch.object(launcher,'run_jobs',queue), \
                    patch.object(launcher,'archive_superseded') as archive, \
                    patch.object(sys,'argv',['run','--campaign','table5','--workers','2']), \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
                launcher.main()
                archive.assert_not_called()
            self.assertEqual(batches,[(1,1),(18,2)]*4)
            self.assertIn('TOTAL completed=72/72',snapshot(root,campaign='table5'))

    def test_missing_sources_listed_once_and_block_all_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sources(root)
            for mode in ([],['--check-sources']):
                with patch.object(launcher,'ROOT',root),patch.object(launcher,'run_jobs') as run, \
                        patch.object(sys,'argv',['run','--campaign','table5',*mode]):
                    with self.assertRaises(ValueError) as error:
                        launcher.main()
                    self.assertEqual(str(error.exception).count('/S1 N6 seed'),12)
                    self.assertIn('no jobs launched',str(error.exception))
                    run.assert_not_called()

    def test_report_does_not_require_or_count_direct_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ds,_,seed,strategy,depth in campaign_plan(campaign='table5'):
                mark_completed(tmp,ds,campaign_id(ds,seed,strategy,depth=depth),
                               {'precision':.7,'recall':.7,'specificity':.7,'f1':.7})
            with patch.object(sys,'argv',['report','--root',tmp,'--scope','table5']), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                report.main()
            text=out.getvalue()
            self.assertEqual(text.count("new jobs: {'completed': 9}"),8)
            self.assertEqual(text.count('Direct BSPN (existing S2'),8)
            self.assertEqual(text.count('| NA / NA / NA | INCOMPLETE'),8)
            self.assertNotIn('controls:',text)
            self.assertNotIn('L1 KR=',text)

    def test_cli_and_worker_depth(self):
        command=[sys.executable,str(ROOT/'scripts/run_depth4_controls.py'),'--campaign','table5']
        result=subprocess.run([*command,'--dry-run'],text=True,capture_output=True,check=True)
        self.assertEqual(len(result.stdout.splitlines()),72)
        for flags in (['--depth','6','--dry-run'],['--check-sources','--dry-run']):
            self.assertNotEqual(subprocess.run([*command,*flags],capture_output=True,check=False).returncode,0)
        from scripts import run_variant
        with patch.object(run_variant,'run_variant') as run:
            launcher.execute(campaign_plan('hdfs',campaign='table5')[-1],False)
            self.assertEqual(run.call_args.kwargs['normalization_control'],(2026,'distill',6))

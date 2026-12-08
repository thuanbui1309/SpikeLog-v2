"""The former 60-job command resumes 40 retained jobs without distillation."""
import contextlib
import io
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import report_results as report
from scripts import run_depth4_controls as launcher
from scripts.monitor_runs import snapshot
from src.utils.control_campaign import campaign_id, campaign_plan
from src.utils.registry import mark_completed
from src.utils.revision import configure_revision
from src.utils.run_lock import file_lock, is_locked
from tests.test_additional_controls import sources
from tests.test_depth4_controls import ROOT, source_config


def add_n2_sources(root):
    for ds in ('spirit','bgl','thunderbird','hdfs'):
        for seed in (1234,2026):
            cfg=configure_revision(source_config(ds,'s1_spikelog_sdsa'),2,seed)
            old=root/'results'/ds/f'ctrl_n4_s1_seed{seed}_bs64/manifest.json'
            manifest=json.loads(old.read_text())
            manifest['config']=cfg
            folder=root/'results'/ds/cfg['variant']['id']
            folder.mkdir(parents=True)
            (folder/'manifest.json').write_text(json.dumps(manifest))
            (folder/'best_model.pth').write_bytes(b'N2 fixture checkpoint')
            mark_completed(str(root),ds,cfg['variant']['id'],{})


def complete(root,job):
    ds,_,seed,strategy,depth=job
    mark_completed(str(root),ds,campaign_id(ds,seed,strategy,depth=depth),
                   {'precision':.7,'recall':.7,'specificity':.7,'f1':.7})


class Table560Tests(unittest.TestCase):
    def test_matrix_and_old_ids(self):
        plan=campaign_plan(campaign='table5-60')
        self.assertEqual(len(plan),40)
        self.assertEqual(plan,campaign_plan(campaign='table5-40'))
        self.assertNotIn('distill',{j[3] for j in plan})
        self.assertEqual([j for j in plan if j[4]==4],[j for j in campaign_plan(campaign='normalization') if j[3]!='distill'])
        n2=[j for j in plan if j[4]==2]
        self.assertEqual(n2,[j for j in campaign_plan(depth=2,campaign='normalization') if j[3]!='distill'])
        self.assertEqual(len(n2),16)
        self.assertEqual({j[2] for j in n2},{1234,2026})
        self.assertEqual([j[4] for j in plan[:10]],[4]*6+[2]*4)

    def test_dispatch_and_resume_existing_n4(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sources(root)
            add_n2_sources(root)
            for j in campaign_plan(campaign='normalization'):
                complete(root,j)
            batches=[]
            def run(jobs,workers):
                batches.append((len(jobs),workers))
                for name,command,_ in jobs:
                    self.assertNotIn('--depth',command)
                    if name.endswith('/prepare'):
                        continue
                    ds,vid=name.split('/')
                    index=int(command[command.index('--job')+1])
                    job=campaign_plan(ds,campaign='table5-60')[index]
                    self.assertEqual(job[4],2)
                    self.assertEqual(vid,campaign_id(ds,job[2],job[3],depth=2))
                    complete(root,job)
            with patch.object(launcher,'ROOT',root),patch.object(launcher,'run_jobs',run), \
                    patch.object(sys,'argv',['run','--campaign','table5-60']), \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
                launcher.main()
            self.assertEqual(batches,[(1,1),(4,1)]*4)
            self.assertIn('TOTAL completed=40/40',snapshot(root,campaign='table5-60'))

    def test_missing_n2_blocks_before_wait_or_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            sources(root)
            with patch.object(launcher,'ROOT',root),patch.object(launcher,'run_jobs') as run, \
                    patch.object(launcher,'file_lock') as lock, \
                    patch.object(sys,'argv',['run','--campaign','table5-60','--wait-for-current']):
                with self.assertRaises(ValueError) as error:
                    launcher.main()
                self.assertEqual(str(error.exception).count('/S1 N2 seed'),8)
                run.assert_not_called()
                lock.assert_not_called()

    def test_waits_for_old_queue_then_skips_all_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for j in campaign_plan(campaign='table5-60'):
                complete(root,j)
            code=("from pathlib import Path; from scripts import run_depth4_controls as m; "
                  f"m.ROOT=Path({tmp!r}); m.main()")
            command=[sys.executable,'-u','-c',code,'--campaign','table5-60','--wait-for-current']
            with file_lock(root/'results/.normalization-n4.lock'):
                p=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                self.addCleanup(lambda: p.poll() is None and p.kill())
                self.assertIn('[waiting]',p.stdout.readline())
                time.sleep(.2)
                self.assertIsNone(p.poll())
            stdout,stderr=p.communicate(timeout=20)
            self.assertEqual(p.returncode,0,stderr)
            self.assertEqual(stdout.count('[skip]'),40)

    def test_interrupt_waiter_leaves_existing_queue_lock_held(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for j in campaign_plan(campaign='table5-60'):
                complete(root,j)
            code=("from pathlib import Path; from scripts import run_depth4_controls as m; "
                  f"m.ROOT=Path({tmp!r}); "
                  "\ntry: m.main()\nexcept KeyboardInterrupt: raise SystemExit(130)")
            command=[sys.executable,'-u','-c',code,'--campaign','table5-60','--wait-for-current']
            with file_lock(root/'results/.normalization-n4.lock'):
                p=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
                self.addCleanup(lambda: p.poll() is None and p.kill())
                self.assertIn('[waiting]',p.stdout.readline())
                time.sleep(.2)
                p.send_signal(signal.SIGINT)
                p.communicate(timeout=20)
                self.assertEqual(p.returncode,130)
                self.assertTrue(is_locked(root/'results/.normalization-n4.lock'))
                self.assertFalse(is_locked(root/'results/.normalization-n2.lock'))

    def test_report_legacy_support_excluded_from_new_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for j in campaign_plan(campaign='table5-60'):
                complete(root,j)
            for ds in ('spirit','bgl','thunderbird','hdfs'):
                for strategy in ('posttraining','finetune','distill','direct'):
                    for seed in ((42,1234,2026) if strategy=='direct' else (42,)):
                        vid=report.normalization_result_id(ds,seed,strategy,False,2)
                        mark_completed(tmp,ds,vid,{'precision':.5,'recall':.5,'specificity':.5,'f1':.5})
            with patch.object(sys,'argv',['report','--root',tmp,'--scope','table5-60']), \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                report.main()
            text=out.getvalue()
            self.assertEqual(text.count("Normalization N2 new jobs: {'completed': 4}"),4)
            self.assertEqual(text.count("Normalization N4 new jobs: {'completed': 6}"),4)
            self.assertEqual(text.count('Post-training conversion | 50.0000 / 70.0000 / 70.0000'),4)
            self.assertEqual(text.count('Direct BSPN (existing S2 N2) | 50.0000 / 50.0000 / 50.0000'),4)
            self.assertNotIn('TABLE 5 N6',text)
            self.assertNotIn('BSPN + distillation',text)
            self.assertNotIn('/abl_kd_bspn',text)
            self.assertNotIn('_distill_seed',text)
            self.assertIn('historical, not newly verified',text)

    def test_cli_dry_and_depth_boundaries(self):
        command=[sys.executable,str(ROOT/'scripts/run_depth4_controls.py')]
        for flags,count in [(['--campaign','table5-60'],40),
                            (['--campaign','table5-40'],40),
                            (['--campaign','normalization','--depth','2'],24)]:
            p=subprocess.run([*command,*flags,'--dry-run'],capture_output=True,text=True,check=True)
            self.assertEqual(len(p.stdout.splitlines()),count)
            self.assertEqual(p.stdout.count('checkpoint=rev_ln_n2_seed'),16 if count==40 else 24)
        for flags in (['--campaign','controls','--depth','2'],
                      ['--campaign','table5-60','--depth','4'],
                      ['--campaign','normalization','--wait-for-current']):
            p=subprocess.run([*command,*flags,'--dry-run'],capture_output=True,check=False)
            self.assertNotEqual(p.returncode,0)

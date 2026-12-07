"""Depth separation and dependency barriers for the 108-job extension."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from scripts import report_results as report, run_depth4_controls as launcher
from scripts.monitor_runs import snapshot
from src.utils.control_campaign import campaign_id, campaign_plan, preflight_sources
from src.utils.depth4_controls import configure_depth_control, control_id
from src.utils.normalization_controls import configure_normalization, source_checkpoint
from src.utils.registry import get_status, mark_completed
from src.utils.run_lock import file_lock
from tests.test_additional_controls import sources
from tests.test_depth4_controls import ROOT, source_config


def n6_sources(root, ds):
    for seed in (42, 1234, 2026):
        original = root / 'results' / ds / control_id(ds, seed, 'layernorm')
        cfg = configure_depth_control(source_config(ds, 's1_spikelog_sdsa'), seed, 'layernorm', depth=6)
        folder = root / 'results' / ds / cfg['variant']['id']
        folder.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((original / 'manifest.json').read_text())
        manifest['config'] = cfg
        (folder / 'manifest.json').write_text(json.dumps(manifest))
        (folder / 'best_model.pth').write_bytes(b'N6 fixture checkpoint')
        mark_completed(str(root), ds, cfg['variant']['id'], {})


class Additional108Tests(unittest.TestCase):
    def test_matrix_and_depth_only_recipe_extension(self):
        jobs = campaign_plan(depth=6, campaign='additional108')
        self.assertEqual(len(jobs), 108)
        self.assertEqual(len({(ds, campaign_id(ds, seed, strategy, depth=n))
                              for ds, _, seed, strategy, n in jobs}), 108)
        self.assertTrue(set(campaign_plan(depth=6, campaign='additional72')).issubset(jobs))
        for ds in ('spirit', 'bgl', 'thunderbird', 'hdfs'):
            subset = [job for job in jobs if job[0] == ds]
            self.assertEqual([job[4] for job in subset], [6]*9 + [4]*9 + [6]*9)
            for _, source, seed, strategy, n in subset[18:]:
                base = source_config(ds, source)
                old = configure_normalization(base, seed, strategy, ROOT, resolve_source=False)
                new = configure_normalization(base, seed, strategy, ROOT, resolve_source=False, depth=n)
                expected = copy.deepcopy(old)
                expected['model']['layers'] = 6
                expected['variant'] = new['variant']
                expected['experiment']['kind'] = 'normalization_n6'
                key, field = ('distillation','teacher_variant') if strategy == 'distill' else ('conversion','source_variant')
                expected[key][field] = control_id(ds, seed, 'layernorm', depth=6)
                self.assertEqual(new, expected)
                self.assertEqual(new['variant']['id'], f'abl_n6_{strategy}_seed{seed}_bs64')

    def test_full_training_budgets_and_eval_contract(self):
        for ds, source, seed, strategy, depth in campaign_plan(depth=6, campaign='additional108'):
            base = source_config(ds, source)
            if strategy in ('none', 'random', 'layernorm'):
                cfg = configure_depth_control(base, seed, strategy, depth=depth)
            else:
                cfg = configure_normalization(base, seed, strategy, ROOT, resolve_source=False, depth=depth)
            t = cfg['training']
            self.assertEqual((t['batch_size'], t['weight_decay'], t['seed']), (64, .01, seed))
            self.assertNotIn('max_batches', t)
            self.assertNotIn('max_samples', cfg['detection'])
            self.assertEqual(cfg['data']['n_comparisons'], 30)
            self.assertEqual(cfg['detection'], base['detection'])
            self.assertEqual(cfg['experiment']['threshold_protocol'], 'legacy_test_optimized')
            if strategy == 'posttraining':
                self.assertEqual(cfg['conversion']['calibration_batches'], 100)
                continue  # No optimizer/epoch loop for this mode.
            expected = {'none': (50, 20 if ds == 'hdfs' else 15, 1e-4 if ds == 'hdfs' else 5e-4, 5),
                        'layernorm': (50, 20 if ds == 'hdfs' else 15, 5e-4, 5),
                        'random': (80, 20, 5e-4, 1), 'finetune': (30, 10, 1e-5, 1),
                        'distill': (80, 20, 1e-4, 1)}[strategy]
            self.assertEqual(tuple(t[k] for k in ('max_epoch','patience','lr','grad_clip')), expected)

    def test_queue_dependency_order_global_indexes_and_overlap_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources(root)
            batches = []
            def queue(jobs, workers):
                batches.append((jobs, workers))
                ds = jobs[0][0].split('/')[0]
                if jobs[0][0].endswith('/prepare'):
                    return
                for name, command, _ in jobs:
                    index = int(command[command.index('--job')+1])
                    job = campaign_plan(ds, 6, 'additional108')[index]
                    self.assertEqual(name, ds+'/'+campaign_id(ds, job[2], job[3], depth=job[4]))
                    if index >= 9:
                        for control in campaign_plan(ds, 6, 'controls'):
                            self.assertEqual(get_status(tmp, ds, campaign_id(ds, control[2], control[3], depth=6)), 'completed')
                        source_checkpoint(root, ds, job[2], depth=job[4])
                    mark_completed(tmp, ds, name.split('/')[1], {})
                if len(jobs) == 9:
                    n6_sources(root, ds)
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'run_jobs', queue), \
                    patch.object(sys, 'argv', ['run','--campaign','additional108','--workers','3']), \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
                launcher.main()
                with file_lock(root/'results/.normalization-n6.lock'):
                    with self.assertRaises((BlockingIOError, RuntimeError)):
                        launcher.main()
            self.assertEqual([len(j) for j, _ in batches], [1,9,18]*4)
            self.assertTrue(all(w == 3 for j, w in batches if len(j) > 1))
            self.assertIn('TOTAL completed=108/108', snapshot(root, depth=6, campaign='additional108'))

    def test_zero_exit_without_completion_cannot_release_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources(root)
            calls = []
            def queue(jobs, workers):
                calls.extend(name for name, _, _ in jobs)
                # Deliberately return zero without completed control records.
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'run_jobs', queue), \
                    patch.object(sys, 'argv', ['run','--campaign','additional108','--dataset','spirit']), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'Dataset barrier'):
                    launcher.main()
            self.assertFalse(any('/abl_' in name for name in calls))
            with self.assertRaisesRegex(ValueError, 'Source S1'):
                preflight_sources(root, campaign_plan('spirit', 6, 'normalization'))

    def test_sources_are_validated_for_both_depths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources(root)
            n6_sources(root, 'spirit')
            plan = campaign_plan('spirit', 6, 'additional108')
            checked = preflight_sources(root, plan)
            self.assertEqual(checked, {('spirit', s, d) for s in (42,1234,2026) for d in (4,6)})
            folder = root/'results/spirit'/control_id('spirit',42,'layernorm',depth=6)
            p = folder/'manifest.json'
            manifest = json.loads(p.read_text())
            manifest['config']['model']['layers'] = 4
            p.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'incompatible model'):
                preflight_sources(root, plan)

    def test_report_counts_and_depths_do_not_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for ds, _, seed, strategy, depth in campaign_plan(depth=6,campaign='additional108'):
                value = .65 if depth == 4 else .85
                metrics = dict(precision=value,recall=value,specificity=value,f1=value)
                mark_completed(tmp,ds,campaign_id(ds,seed,strategy,depth=depth),metrics)
            before = {p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            out = io.StringIO()
            with patch.object(sys,'argv',['report','--root',tmp,'--scope','additional108']),contextlib.redirect_stdout(out):
                report.main()
            text = out.getvalue()
            self.assertEqual(text.count("Normalization N4 new jobs: {'completed': 9}"),4)
            self.assertEqual(text.count("Normalization N6 new jobs: {'completed': 9}"),4)
            self.assertEqual(text.count('Post-training conversion | 65.0000 / 65.0000 / 65.0000'),4)
            self.assertEqual(text.count('Post-training conversion | 85.0000 / 85.0000 / 85.0000'),4)
            self.assertEqual(text.count('Direct BSPN (existing S2 N6) | 85.0000 / 85.0000 / 85.0000'),4)
            self.assertEqual(before,{p:p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_cli_dry_run_and_worker_depth(self):
        for flags, count in [(['--campaign','additional108'],108),(['--campaign','additional72'],72),
                             (['--campaign','normalization','--depth','6'],36)]:
            p = subprocess.run([sys.executable,str(ROOT/'scripts/run_depth4_controls.py'),*flags,'--dry-run'],
                               text=True,capture_output=True,check=True)
            self.assertEqual(len(p.stdout.splitlines()),count)
            if count == 108:
                self.assertEqual(p.stdout.count('norm=fixed_affine'),24)
                self.assertEqual(p.stdout.count('checkpoint=ctrl_n6_s1_'),36)
        from scripts import run_variant
        with patch.object(run_variant,'run_variant') as run:
            launcher.execute(campaign_plan('hdfs',6,'additional108')[26],False)
            self.assertEqual(run.call_args.kwargs['normalization_control'],(2026,'distill',6))

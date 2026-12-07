"""N6 recipe provenance, queue isolation, reporting and backward compatibility."""
import contextlib
import copy
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from scripts import run_depth4_controls as launcher, run_variant as runner, report_results
from scripts.monitor_runs import snapshot
from src.models.factory import create_model
from src.models.random_pruning import RandomTokenPruner
from src.utils.common import seed_everything
from src.utils.depth4_controls import configure_depth_control, control_id, control_plan
from src.utils.registry import mark_completed
from tests.test_depth4_controls import ROOT, source_config


class Depth6ControlTests(unittest.TestCase):
    def test_all_recipes_and_initialization(self):
        jobs = control_plan(depth=6)
        self.assertEqual(len(jobs), 36)
        self.assertEqual([j[0] for j in jobs],
                         [ds for ds in ('spirit', 'bgl', 'thunderbird', 'hdfs') for _ in range(9)])
        identities = set()
        for ds, source, seed, strategy in jobs:
            with self.subTest(dataset=ds, seed=seed, strategy=strategy):
                base = source_config(ds, source)
                before = copy.deepcopy(base)
                cfg = configure_depth_control(base, seed, strategy, depth=6)
                self.assertEqual(base, before)
                expected = dict(base['model'], layers=6)
                if strategy == 'random':
                    expected.update(prune_after_layers=list(range(1, 7)),
                                    pruning_strategy='random', pruning_seed=seed)
                    self.assertEqual(expected['keep_ratio'],
                                     {'spirit': .7, 'bgl': .7, 'thunderbird': .9, 'hdfs': .6}[ds])
                else:
                    self.assertNotIn('keep_ratio', expected)
                    self.assertEqual(source, 's1_spikelog_sdsa' if strategy == 'layernorm' else 's2_spikelog_bspn')
                self.assertEqual(cfg['model'], expected)
                self.assertEqual(cfg['training'], dict(base['training'], seed=seed,
                                                      batch_size=64, gradient_telemetry=True))
                for key in ('data', 'detection', 'dataset'):
                    self.assertEqual(cfg[key], base[key])
                self.assertEqual(cfg['experiment']['threshold_protocol'], 'legacy_test_optimized')
                self.assertEqual(cfg['experiment']['kind'], 'depth6_controls')
                identities.add((ds, cfg['variant']['id']))
                seed_everything(seed)
                model = create_model(cfg)
                rng = torch.get_rng_state().clone()
                self.assertEqual(len(model.encoder.blocks), 6)
                if strategy == 'random':
                    self.assertIsInstance(model.encoder.pruner, RandomTokenPruner)
                    self.assertEqual(model.encoder.prune_after, set(range(1, 7)))
                else:
                    self.assertIsNone(model.encoder.pruner)
                # Reference source initialization (L1 for random) consumes same RNG.
                reference = copy.deepcopy(base)
                reference['model'].update(layers=6)
                if strategy == 'random':
                    reference['model']['prune_after_layers'] = list(range(1, 7))
                seed_everything(seed)
                old = create_model(reference)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                actual = {k: v for k, v in model.state_dict().items() if isinstance(v, torch.Tensor)}
                expected_state = {k: v for k, v in old.state_dict().items() if isinstance(v, torch.Tensor)}
                self.assertEqual(actual.keys(), expected_state.keys())
                for name, value in actual.items():
                    self.assertTrue(torch.equal(value, expected_state[name]))
                if strategy == 'random':
                    self.assertTrue(torch.equal(model.encoder.pruner.get_extra_state()['train_rng'],
                                                torch.Generator().manual_seed(seed).get_state()))
                smoke = configure_depth_control(base, seed, strategy, smoke=True, depth=6)
                self.assertEqual(smoke['variant']['id'], 'smoke_' + cfg['variant']['id'])
                self.assertEqual(smoke['training']['max_batches'], 2)
        self.assertEqual(len(identities), 36)
        self.assertTrue(all('ctrl_n6_' in vid for _, vid in identities))
        with self.assertRaises(ValueError):
            configure_depth_control(source_config('thunderbird', 's3_kr070'), 42, 'random', depth=6)
        with self.assertRaises(ValueError):
            control_plan(depth=5)

    def test_queue_defaults_depth_propagation_skip_and_no_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = control_id('spirit', 42, 'none', depth=6)
            mark_completed(tmp, 'spirit', first, {})
            batches = []
            def queue(jobs, workers):
                batches.append(([j[0] for j in jobs], workers))
                for name, command, log in jobs:
                    self.assertEqual(command[command.index('--depth') + 1], '6')
                    ds, vid = name.split('/')
                    if vid != 'prepare':
                        mark_completed(tmp, ds, vid, {})
                    else:
                        self.assertEqual(log.name, 'prepare-controls-n6.log')
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'run_jobs', queue), \
                    patch.object(launcher, 'archive_superseded', side_effect=AssertionError('N4 archive')), \
                    patch.object(sys, 'argv', ['run', '--depth', '6']), \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
                launcher.main()  # Completed queue must not dispatch anything again.
            self.assertEqual(len(batches), 8)
            self.assertEqual(len(batches[1][0]), 8)
            self.assertEqual([b[0][0].split('/')[0] for b in batches[1::2]],
                             ['spirit', 'bgl', 'thunderbird', 'hdfs'])
            self.assertTrue(all(w == 1 for _, w in batches))
            self.assertFalse((root / 'results/.depth4-controls.lock').exists())
            self.assertTrue((root / 'results/.depth6-controls.lock').exists())

    def test_completed_skips_before_data_and_mixed_campaign_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'PROJECT_ROOT', Path(tmp)), \
                contextlib.redirect_stdout(io.StringIO()):
            for ds, source, seed, strategy in control_plan(depth=6):
                mark_completed(tmp, ds, control_id(ds, seed, strategy, depth=6), {})
                with patch.object(runner, 'ensure_data', side_effect=AssertionError('must skip')):
                    runner.run_variant(source, ds, ROOT / f'configs/datasets/{ds}.yaml',
                                       depth_control=(6, seed, strategy))
            for extra in ({'force': True}, {'depth4_control': (42, 'none')}, {'pilot_seed': 42}):
                with self.assertRaises(ValueError):
                    runner.run_variant('s2_spikelog_bspn', 'spirit', ROOT / 'configs/datasets/spirit.yaml',
                                       depth_control=(6, 42, 'none'), **extra)

    def test_readonly_report_and_monitor_are_depth_specific(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = dict(precision=.8, recall=.7, specificity=.9, f1=.75)
            for depth in (4, 6):
                mark_completed(tmp, 'spirit', control_id('spirit', 42, 'none', depth=depth), metrics)
            before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
            out = io.StringIO()
            with patch.object(sys, 'argv', ['report', '--scope', 'n6', '--dataset', 'spirit', '--root', tmp]), \
                    contextlib.redirect_stdout(out):
                report_results.main()
            text = out.getvalue()
            self.assertIn('N6 SUMMARY', text)
            self.assertIn('75.0000 / NA / NA | INCOMPLETE', text)
            self.assertIn('L1 KR=0.90', text)
            self.assertNotIn('ctrl_n4', text)
            self.assertIn('N6 LIVE MONITOR', snapshot(root, depth=6))
            self.assertIn('TOTAL completed=1/36', snapshot(root, depth=6))
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_cli_dry_run(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/run_depth4_controls.py'),
                                 '--depth', '6', '--dry-run'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 36)
        self.assertTrue(all('N=6' in line for line in lines))
        self.assertTrue(all(line.startswith('spirit/') for line in lines[:9]))
        self.assertTrue(all(line.startswith('hdfs/') for line in lines[-9:]))

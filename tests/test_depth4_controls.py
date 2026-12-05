"""N4 extends exact S1/S2 source recipes; existing random jobs remain compatible."""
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

from scripts import run_variant as runner
from src.models.factory import create_model
from src.models.random_pruning import RandomTokenPruner
from src.utils.common import load_config, seed_everything
from src.utils.depth4_controls import configure_depth4_control, depth4_control_plan
from src.utils.registry import mark_completed
from src.utils.revision import configure_revision, revision_plan

ROOT = Path(__file__).resolve().parents[1]


def source_config(dataset, source):
    return load_config(str(ROOT / 'configs/base.yaml'),
                       str(ROOT / f'configs/variants/{source}.yaml'),
                       str(ROOT / f'configs/datasets/{dataset}.yaml'))


class Depth4ControlTests(unittest.TestCase):
    def test_matrix_recipe_initialization_and_scope(self):
        jobs = depth4_control_plan()
        self.assertEqual(len(jobs), 36)
        order = ('spirit', 'bgl', 'thunderbird', 'hdfs')
        self.assertEqual([j[0] for j in jobs], [ds for ds in order for _ in range(9)])
        identities = set()
        for ds, source, seed, strategy in jobs:
            base = source_config(ds, source)
            snapshot = copy.deepcopy(base)
            cfg = configure_depth4_control(base, seed, strategy)
            self.assertEqual(base, snapshot)
            for key in ('data', 'detection', 'dataset'):
                self.assertEqual(cfg[key], base[key])
            expected_train = dict(base['training'], seed=seed, batch_size=64, gradient_telemetry=True)
            self.assertEqual(cfg['training'], expected_train)
            expected_model = dict(base['model'], layers=4)
            if strategy == 'random':
                expected_model.update(prune_after_layers=[1, 2, 3, 4],
                                      pruning_strategy='random', pruning_seed=seed)
            self.assertEqual(cfg['model'], expected_model)
            if strategy == 'random':
                # Complete old config identity, including metadata, for resume.
                reference = configure_revision(base, 4, seed)
                reference['model'].update(pruning_strategy='random', pruning_seed=seed)
                reference['variant'].update(id=cfg['variant']['id'], name=cfg['variant']['id'])
                reference['experiment'].update(kind='depth4_controls', control_strategy='random',
                                              training_recipe='matched_s3', source_variant=source,
                                              exploratory=True)
                self.assertEqual(cfg, reference)
            else:
                self.assertEqual(source, 's1_spikelog_sdsa' if strategy == 'layernorm' else 's2_spikelog_bspn')
                reference = copy.deepcopy(base)
                reference['model']['layers'] = 4
                self.assertEqual(cfg['training']['max_epoch'], 50)
                self.assertEqual(cfg['training']['grad_clip'], 5.0)
                self.assertEqual(cfg['training']['lr'], 1e-4 if ds == 'hdfs' and strategy == 'none' else 5e-4)
            self.assertEqual(cfg['experiment']['threshold_protocol'], 'legacy_test_optimized')
            identities.add((ds, cfg['variant']['id']))
            seed_everything(seed)
            model = create_model(cfg)
            rng = torch.get_rng_state().clone()
            self.assertEqual(len(model.encoder.blocks), 4)
            if strategy == 'random':
                self.assertIsInstance(model.encoder.pruner, RandomTokenPruner)
                self.assertEqual(model.encoder.prune_after, {1, 2, 3, 4})
                self.assertEqual(cfg['model']['keep_ratio'], .6 if ds == 'hdfs' else .7)
            else:
                self.assertIsNone(model.encoder.pruner)
                self.assertNotIn('keep_ratio', cfg['model'])
            if strategy == 'layernorm':
                self.assertTrue(cfg['model']['bias'])
                self.assertEqual(cfg['model']['norm'], 'layernorm')
            seed_everything(seed)
            old = create_model(reference)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for a, b in zip(model.parameters(), old.parameters()):
                self.assertTrue(torch.equal(a, b))
            smoke = configure_depth4_control(base, seed, strategy, smoke=True)
            self.assertEqual(smoke['variant']['id'], 'smoke_' + cfg['variant']['id'])
            self.assertEqual(smoke['training']['max_batches'], 2)
        self.assertEqual(len(identities), 36)
        old_ids = set()
        for ds, src, depth, seed, strategy in revision_plan(order):
            cfg = configure_revision(source_config(ds, src), depth, seed, strategy=strategy)
            old_ids.add((ds, cfg['variant']['id']))
        self.assertFalse(identities & old_ids)
        self.assertEqual(len(old_ids), 156)
        self.assertEqual(len(depth4_control_plan('spirit')), 9)
        with self.assertRaises(ValueError):
            depth4_control_plan('other')
        for seed, strategy in ((43, 'none'), (42, 'l1')):
            with self.assertRaises(ValueError):
                configure_depth4_control(source_config('spirit', 's3_kr070'), seed, strategy)
        with self.assertRaises(ValueError):
            configure_depth4_control(source_config('spirit', 's3_kr050'), 42, 'random')
        for strategy in ('none', 'layernorm'):
            with self.assertRaises(ValueError):
                configure_depth4_control(source_config('spirit', 's3_kr070'), 42, strategy)

    def test_all_completed_controls_skip_before_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'PROJECT_ROOT', Path(tmp)):
            for ds, source, seed, strategy in depth4_control_plan():
                cfg = configure_depth4_control(source_config(ds, source), seed, strategy)
                mark_completed(tmp, ds, cfg['variant']['id'], {})
                registry = Path(tmp) / 'results' / ds / 'registry.json'
                before = registry.read_bytes()
                with contextlib.redirect_stdout(io.StringIO()), patch.object(
                        runner, 'ensure_data', side_effect=AssertionError('must skip')):
                    runner.run_variant(source, ds, ROOT / f'configs/datasets/{ds}.yaml',
                                       depth4_control=(seed, strategy))
                self.assertEqual(before, registry.read_bytes())
            self.assertFalse((Path(tmp) / 'data').exists())

    def test_cli_rejects_unapproved_scope_and_dry_run_order(self):
        script = str(ROOT / 'scripts/run_depth4_controls.py')
        result = subprocess.run([sys.executable, script, '--dry-run'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), 36)
        self.assertTrue(all(line.startswith('spirit/') for line in lines[:9]))
        self.assertTrue(all(line.startswith('hdfs/') for line in lines[-9:]))
        for args in (['--force'], ['--dataset', 'other'], ['--revision']):
            result = subprocess.run([sys.executable, script, *args], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

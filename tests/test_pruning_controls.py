"""Matched token selection, RNG isolation and append-only campaign coverage."""
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import run_variant as runner
from src.models.factory import create_model
from src.models.random_pruning import RandomTokenPruner
from src.models.spike_transformer import TokenPruner
from src.utils.common import load_config, seed_everything
from src.utils.registry import mark_completed
from src.utils.revision import CONTROL_RATIOS, configure_revision, revision_plan

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('bgl', 'hdfs', 'spirit', 'thunderbird')


def config(job, smoke=False):
    ds, source, depth, seed, strategy = job
    base = load_config(str(ROOT / 'configs/base.yaml'),
                       str(ROOT / f'configs/variants/{source}.yaml'),
                       str(ROOT / f'configs/datasets/{ds}.yaml'))
    return configure_revision(base, depth, seed, smoke, strategy=strategy)


class ControlTests(unittest.TestCase):
    def test_append_only_matrix_and_recipes(self):
        jobs = revision_plan(DATASETS)
        self.assertEqual(len(jobs), 156)
        old = [(ds, src, n, seed, config(job)) for job in jobs[:136]
               for ds, src, n, seed, strategy in [job]]
        digest = hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, 'bcfa296c29acf9ecc1b3b489b4e600cd699211fbaf8c198d368a7bef49f41a19')
        self.assertTrue(all(job[-1] is None for job in jobs[:136]))
        identities = {(j[0], config(j)['variant']['id']) for j in jobs}
        self.assertEqual(len(identities), 156)
        self.assertEqual(sum(j[-1] == 'none' for j in jobs), 8)
        self.assertEqual(sum(j[-1] == 'random' for j in jobs), 12)
        for job in jobs[136:]:
            ds, source, depth, seed, strategy = job
            cfg = config(job)
            self.assertEqual(depth, 2)
            self.assertEqual(cfg['training']['batch_size'], 64)
            model = create_model(cfg)
            base = load_config(str(ROOT / 'configs/base.yaml'),
                               str(ROOT / f'configs/variants/{source}.yaml'),
                               str(ROOT / f'configs/datasets/{ds}.yaml'))
            reference = configure_revision(base, 2, seed) if strategy == 'random' else base
            for key, value in reference['training'].items():
                if key not in ('seed',):
                    self.assertEqual(cfg['training'][key], value)
            if strategy == 'random':
                self.assertIsInstance(model.encoder.pruner, RandomTokenPruner)
                self.assertEqual(model.encoder.pruner.keep_ratio, CONTROL_RATIOS[ds])
                self.assertEqual(model.encoder.prune_after, {1, 2})
            else:
                self.assertIn(seed, (1234, 2026))
                self.assertIsNone(model.encoder.pruner)
            smoke = config(job, smoke=True)
            self.assertNotEqual(smoke['variant']['id'], cfg['variant']['id'])
            self.assertEqual(smoke['training']['max_batches'], 2)

    def test_controls_skip_without_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'PROJECT_ROOT', Path(tmp)):
            for job in revision_plan(DATASETS)[136:]:
                ds, source, depth, seed, strategy = job
                cfg = config(job)
                mark_completed(tmp, ds, cfg['variant']['id'], {})
                with patch.object(runner, 'ensure_data', side_effect=AssertionError('must skip')):
                    runner.run_variant(source, ds, ROOT / f'configs/datasets/{ds}.yaml',
                                       revision=(depth, seed), control_strategy=strategy)
            self.assertFalse((Path(tmp) / 'data').exists())

    def test_matching_initial_parameters_and_global_rng(self):
        base_job = ('bgl', 's3_kr060', 2, 42, None)
        seed_everything(42)
        l1 = create_model(config(base_job))
        expected_rng = torch.get_rng_state().clone()
        seed_everything(42)
        random = create_model(config((*base_job[:4], 'random')))
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        for a, b in zip(l1.parameters(), random.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertFalse(any('_extra_state' in k for k in l1.state_dict()))
        x = torch.ones(8, 20, 4)
        numpy_rng = np.random.get_state()
        random.encoder.pruner(x)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])

    def test_budget_padding_gradients_and_no_magnitude_preference(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            for ratio in (0.5, 0.6, 0.7, 0.9, 1.0):
                x = torch.arange(1, 11, dtype=torch.float32, device=device).view(1, 10, 1).repeat(3, 1, 2)
                x[1, 2:] = 0
                x[2] = 0
                x.requires_grad_()
                pruner = RandomTokenPruner(ratio, 42).to(device)
                y = pruner(x)
                l1 = TokenPruner(ratio)(x)
                self.assertTrue(torch.equal(y.ne(0).any(-1).sum(-1), l1.ne(0).any(-1).sum(-1)))
                y.sum().backward()
                # Gradients at nonzero positions are exactly the selected mask.
                self.assertTrue(torch.equal(x.grad[0], y[0].ne(0).float()))
                # Magnitudes do not affect random choice, when support is unchanged.
                other = RandomTokenPruner(ratio, 42).to(device)
                self.assertTrue(torch.equal(y.ne(0), other(x.flip(-1) * 100).ne(0)))
                self.assertTrue(torch.equal(pruner(y).ne(0).any(-1).sum(-1),
                                            TokenPruner(ratio)(y).ne(0).any(-1).sum(-1)))
        for ratio in (0, 1.1):
            with self.assertRaises(ValueError):
                RandomTokenPruner(ratio)

    def test_mask_stream_resume_and_eval_independence(self):
        x = torch.ones(8, 20, 3)
        p = RandomTokenPruner(0.5, 1234)
        first = p(x)
        state = copy.deepcopy(p.state_dict())
        expected = p(x)
        self.assertFalse(torch.equal(first, expected))
        stream = io.BytesIO()
        torch.save(state, stream)
        stream.seek(0)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        restored = RandomTokenPruner(0.5, 1234).to(device)
        restored.load_state_dict(torch.load(stream, map_location=device, weights_only=True))
        restored.eval()
        restored(x.to(device))
        restored.train()
        self.assertTrue(torch.equal(expected, restored(x.to(device)).cpu()))
        a, b = RandomTokenPruner(0.5, 42), RandomTokenPruner(0.5, 42)
        a(x)
        a.eval()
        b.eval()
        self.assertTrue(torch.equal(a(x), b(x)))

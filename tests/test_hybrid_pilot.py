"""Hybrid allocation, eligibility, RNG isolation and pilot scope regression."""
import copy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import run_variant as runner
from src.models.factory import create_model
from src.models.hybrid_pruning import HybridContextRandomPruner
from src.utils.common import seed_everything
from src.utils.context_pilot import configure_context_pilot
from src.utils.hybrid_pilot import configure_hybrid_pilot
from src.utils.registry import mark_completed
from tests.test_context_pilot import ROOT, base


class HybridPilotTests(unittest.TestCase):
    def test_exact_budget_context_quota_and_gradient(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            for k in (1, 3, 4, 10):
                x = torch.randn(5, 10, 3, device=device)
                x[1, 2:] = 0
                x[2] = 0
                x[3] = 0
                x[3, 5] = 2
                x[4] = 0
                x[4, [1, 3, 5]] = 2
                x.requires_grad_()
                p = HybridContextRandomPruner(k / 10, 42).to(device)
                y = p(x)
                active = x.ne(0).any(-1)
                expected_count = active.sum(-1).clamp(max=k)
                self.assertTrue(torch.equal(y.ne(0).any(-1).sum(-1), expected_count))
                self.assertTrue(torch.equal(y[~active], x[~active]))
                count = active.sum(1, keepdim=True).unsqueeze(-1)
                scores = (count * x - x.sum(1, keepdim=True)).abs().sum(-1)
                required = scores[0].topk(k//2).indices
                self.assertTrue(y[0, required].ne(0).any(-1).all())
                y.sum().backward()
                self.assertTrue(torch.equal(x.grad[0], y[0].ne(0).float()))
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertTrue(torch.equal(p(y).ne(0).any(-1), y.ne(0).any(-1)))
                self.assertEqual(len(list(p.parameters())), 0)

    def test_stream_replay_eval_independence_and_global_rng(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            x = torch.randn(16, 20, 4, device=device)
            p = HybridContextRandomPruner(.5, 1234).to(device)
            torch_rng = torch.get_rng_state().clone()
            numpy_rng = np.random.get_state()
            cuda_rng = torch.cuda.get_rng_state().clone() if device == 'cuda' else None
            first = p(x)
            state = copy.deepcopy(p.state_dict())
            second = p(x)
            self.assertFalse(torch.equal(first, second))
            self.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
            np.testing.assert_array_equal(numpy_rng[1], np.random.get_state()[1])
            if cuda_rng is not None:
                self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
            stream = io.BytesIO()
            torch.save(state, stream)
            stream.seek(0)
            restored = HybridContextRandomPruner(.5, 1234).to(device)
            restored.load_state_dict(torch.load(stream, map_location=device, weights_only=True))
            restored.eval()(x)
            restored.train()
            self.assertTrue(torch.equal(second, restored(x)))
            a, b = HybridContextRandomPruner(.5, 42), HybridContextRandomPruner(.5, 42)
            a(x)
            self.assertTrue(torch.equal(a.eval()(x), b.eval()(x)))

    def test_only_selection_metadata_and_id_change(self):
        for seed in (42, 1234, 2026):
            cfg = configure_hybrid_pilot(base(), seed)
            old = configure_context_pilot(base(), seed)
            for key in cfg:
                if key not in ('model', 'variant', 'experiment'):
                    self.assertEqual(cfg[key], old[key])
            self.assertEqual(cfg['model'], dict(old['model'],
                             pruning_strategy='hybrid_context_random', pruning_seed=seed))
            self.assertEqual(cfg['experiment']['context_fraction'], .5)
            self.assertEqual(cfg['experiment']['threshold_protocol'], old['experiment']['threshold_protocol'])
            self.assertEqual(cfg['variant']['id'], f'pilot_hybrid_context_random_n2_seed{seed}_kr050_bs64')
            seed_everything(seed)
            reference = create_model(old)
            expected_rng = torch.get_rng_state().clone()
            seed_everything(seed)
            model = create_model(cfg)
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
            for a, b in zip(model.parameters(), reference.parameters()):
                self.assertTrue(torch.equal(a, b))
            self.assertIsInstance(model.encoder.pruner, HybridContextRandomPruner)
            self.assertEqual(model.encoder.prune_after, {1, 2})
            smoke = configure_hybrid_pilot(base(), seed, smoke=True)
            self.assertEqual(smoke['variant']['id'], 'smoke_' + cfg['variant']['id'])
            self.assertEqual(smoke['training']['max_batches'], 2)

    def test_completed_hybrid_skips_without_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'PROJECT_ROOT', Path(tmp)):
            for seed in (42, 1234, 2026):
                cfg = configure_hybrid_pilot(base(), seed)
                mark_completed(tmp, 'spirit', cfg['variant']['id'], {})
                with contextlib.redirect_stdout(io.StringIO()), patch.object(
                        runner, 'ensure_data', side_effect=AssertionError('must skip')):
                    runner.run_variant('s3_kr050', 'spirit', ROOT / 'configs/datasets/spirit.yaml',
                                       pilot_seed=seed, pilot_strategy='hybrid_context_random')
            self.assertFalse((Path(tmp) / 'data').exists())

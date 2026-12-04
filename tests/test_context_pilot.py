"""Context scoring semantics and isolation from historical experiments."""
import copy
import io
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts import run_variant as runner
from src.models.context_pruning import ContextL1TokenPruner
from src.models.factory import create_model
from src.models.spike_transformer import TokenPruner
from src.utils.common import load_config, seed_everything
from src.utils.context_pilot import PILOT_SEEDS, configure_context_pilot
from src.utils.registry import mark_completed
from src.utils.revision import configure_revision

ROOT = Path(__file__).resolve().parents[1]


def base():
    return load_config(str(ROOT / 'configs/base.yaml'),
                       str(ROOT / 'configs/variants/s3_kr050.yaml'),
                       str(ROOT / 'configs/datasets/spirit.yaml'))


class ContextPilotTests(unittest.TestCase):
    def test_only_selection_and_metadata_change(self):
        for seed in PILOT_SEEDS:
            source = base()
            original = copy.deepcopy(source)
            reference = configure_revision(source, 2, seed)
            cfg = configure_context_pilot(source, seed)
            self.assertEqual(source, original)
            for key in reference:
                if key not in ('variant', 'experiment', 'model'):
                    self.assertEqual(reference[key], cfg[key])
            expected_model = dict(reference['model'], pruning_strategy='context_l1')
            self.assertEqual(expected_model, cfg['model'])
            self.assertEqual(cfg['experiment']['threshold_protocol'], 'legacy_test_optimized')
            self.assertEqual(cfg['variant']['id'], f'pilot_context_l1_n2_seed{seed}_kr050_bs64')
            smoke = configure_context_pilot(source, seed, smoke=True)
            self.assertEqual(smoke['variant']['id'], 'smoke_' + cfg['variant']['id'])
            self.assertEqual(smoke['training']['max_epoch'], 2)
            seed_everything(seed)
            old = create_model(reference)
            rng = torch.get_rng_state().clone()
            seed_everything(seed)
            new = create_model(cfg)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertEqual(old.state_dict().keys(), new.state_dict().keys())
            for key, value in old.state_dict().items():
                self.assertTrue(torch.equal(value, new.state_dict()[key]))
        for ds, seed in [('bgl', 42), ('spirit', 43)]:
            cfg = base()
            cfg['dataset']['name'] = ds
            with self.assertRaises(ValueError):
                configure_context_pilot(cfg, seed)

    def test_centered_ranking_budget_zeros_and_gradient(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            for ratio in (0.5, 1.0):
                x = torch.randn(3, 10, 5, device=device, dtype=torch.float64)
                x[1, 2:] = 0
                x[2] = 0
                x.requires_grad_()
                p = ContextL1TokenPruner(ratio).to(device)
                y = p(x)
                active = x.ne(0).any(-1)
                counts = active.sum(1)
                mean = x.sum(1, keepdim=True) / counts.clamp(min=1).view(-1, 1, 1)
                centered = (x - mean).abs().sum(-1).masked_fill(~active, -torch.inf)
                expected = torch.zeros_like(active).scatter_(1, centered.topk(int(10*ratio), 1).indices, True)
                self.assertTrue(torch.equal(y, x * expected.unsqueeze(-1)))
                self.assertTrue(torch.equal(y.ne(0).any(-1).sum(-1),
                                            counts.clamp(max=int(10*ratio))))
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(torch.equal(p(y).ne(0).any(-1), y.ne(0).any(-1)))
                y.sum().backward()
                self.assertTrue(torch.equal(x.grad[0], expected[0, :, None].expand(10, 5).double()))
                self.assertEqual(len(list(p.parameters())), 0)
                rng = torch.get_rng_state().clone()
                self.assertTrue(torch.equal(p(x), p.eval()(x)))
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))

    def test_zero_score_active_tokens_outrank_padding(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            x = torch.zeros(2, 8, 3, device=device)
            x[0, 5] = 2  # M=1: contextual score is zero
            x[1, [1, 3, 5]] = 2  # identical tokens, interleaved padding
            p = ContextL1TokenPruner(.5)
            self.assertTrue(torch.equal(p(x), x))
            self.assertTrue(torch.equal(p(p(x)), x))

    def test_low_magnitude_context_outlier_survives(self):
        x = torch.tensor([[[10., 0.], [9., 0.], [8., 0.], [0., 4.]]])
        self.assertTrue(torch.equal(TokenPruner(.25)(x)[0, 0], x[0, 0]))
        result = ContextL1TokenPruner(.25)(x)
        self.assertTrue(torch.equal(result[0, 3], x[0, 3]))
        self.assertEqual(result.ne(0).any(-1).sum(), 1)

    def test_real_backbone_zero_preservation_and_backward(self):
        for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
            seed_everything(42)
            model = create_model(configure_context_pilot(base(), 42)).to(device)
            observed = []
            previous = [None]
            def check(module, inputs, output):
                x = inputs[0]
                active = x.ne(0).any(-1)
                kept = output.ne(0).any(-1)
                self.assertTrue(torch.equal(kept.sum(-1), active.sum(-1).clamp(max=x.shape[1]//2)))
                if previous[0] is not None:
                    self.assertFalse((active & ~previous[0]).any())
                previous[0] = kept
                observed.append(kept)
            handle = model.encoder.pruner.register_forward_hook(check)
            x = torch.randn(2, 8, 300, device=device)
            x[:, 6:] = 0
            result = model.encoder(x)
            result.square().sum().backward()
            self.assertEqual(len(observed), 2)
            self.assertFalse(observed[0][:, 6:].any())
            self.assertTrue(torch.isfinite(result).all())
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.ne(0).any() for g in grads))
            handle.remove()

    def test_completed_pilot_skips_without_touching_data(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runner, 'PROJECT_ROOT', Path(tmp)):
            for seed in PILOT_SEEDS:
                cfg = configure_context_pilot(base(), seed)
                mark_completed(tmp, 'spirit', cfg['variant']['id'], {})
                with contextlib.redirect_stdout(io.StringIO()), patch.object(
                        runner, 'ensure_data', side_effect=AssertionError('must skip')):
                    runner.run_variant('s3_kr050', 'spirit', ROOT / 'configs/datasets/spirit.yaml',
                                       pilot_seed=seed)
            self.assertFalse((Path(tmp) / 'data').exists())

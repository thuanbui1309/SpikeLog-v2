"""Failure-path checks; fixtures are never used for training or smoke evidence."""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipInfo

import torch

from src.data.logadempirical import ensure_logadempirical, extraction_plan
from src.training.telemetry import GradientTelemetry
from src.training.train import _train_epoch


class FailurePathTests(unittest.TestCase):
    def test_corrupt_cached_archive_is_rejected_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'parsed'
            source.mkdir()
            (source / 'preprocessed.zip').write_bytes(b'incomplete archive')
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                ensure_logadempirical({'name': 'bgl', 'logadempirical_dir': 'parsed'}, tmp)
            self.assertFalse((source / 'BGL').exists())

    def test_extraction_space_excludes_completed_and_partial_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            complete = ZipInfo('complete.csv')
            complete.file_size = 12
            missing = ZipInfo('missing.csv')
            missing.file_size = 20
            (target / 'complete.csv').write_bytes(b'x' * 12)
            (target / 'missing.csv.part').write_bytes(b'x' * 7)
            infos, needed = extraction_plan(target, [complete, missing])
            self.assertEqual([info.filename for info in infos], ['missing.csv'])
            self.assertEqual(needed, 13)

    def test_gradient_norm_is_recorded_before_clipping(self):
        model = torch.nn.Linear(2, 1, bias=False)
        model.weight.grad = torch.tensor([[3., 4.]])
        telemetry = GradientTelemetry(model)
        self.assertTrue(telemetry.record())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        self.assertEqual(telemetry.summary()['global']['max'], 5.)
        self.assertLessEqual(model.weight.grad.norm().item(), 1.)
        model.weight.grad.fill_(float('nan'))
        self.assertFalse(telemetry.record())

    def test_nonfinite_loss_cannot_update_parameters(self):
        class PairModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(1))

            def forward(self, x1, x2):
                return (x1 + x2) * self.weight

        model = PairModel()
        before = model.weight.detach().clone()
        optimizer = torch.optim.Adam(model.parameters())
        batch = (torch.ones(2, 1), torch.ones(2, 1), torch.full((2,), float('nan')))
        stats = {}
        loss = _train_epoch(model, [batch], optimizer, torch.nn.MSELoss(),
                            1., torch.device('cpu'), stats=stats, telemetry=True)
        self.assertTrue(torch.isnan(torch.tensor(loss)))
        self.assertEqual(stats['nonfinite_loss_batches'], 1)
        self.assertEqual(stats['optimizer_steps'], 0)
        self.assertTrue(torch.equal(before, model.weight))


if __name__ == '__main__':
    unittest.main()

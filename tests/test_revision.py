"""Regression checks for the approved experiment matrix and isolation contract."""
import hashlib
import subprocess
import sys
import unittest
from pathlib import Path

from src.data.logadempirical import required_members
from src.models.factory import create_model
from src.utils.common import load_config, seed_everything
from src.utils.revision import DEPTHS, SEEDS, KEEP_RATIOS, configure_revision, revision_runs

ROOT = Path(__file__).resolve().parents[1]


def configuration(dataset, depth=2, seed=42, smoke=False):
    source = revision_runs(dataset)[0][0]
    base = load_config(str(ROOT / 'configs/base.yaml'),
                       str(ROOT / f'configs/variants/{source}.yaml'),
                       str(ROOT / f'configs/datasets/{dataset}.yaml'))
    return configure_revision(base, depth, seed, smoke)


class RevisionTests(unittest.TestCase):
    def test_matrix_and_model_depth(self):
        self.assertEqual(DEPTHS, (2, 4, 6))
        self.assertEqual(SEEDS, (42, 1234, 2026))
        identities = set()
        for dataset, ratio in KEEP_RATIOS.items():
            for _, depth, seed in revision_runs(dataset):
                cfg = configuration(dataset, depth, seed)
                identities.add((dataset, cfg['variant']['id']))
                self.assertEqual(cfg['seed'], cfg['training']['seed'])
                self.assertEqual(cfg['model']['keep_ratio'], ratio)
                model = create_model(cfg)
                self.assertEqual(len(model.encoder.blocks), depth)
                self.assertEqual(model.encoder.prune_after, set(range(1, depth + 1)))
                self.assertNotIn('max_batches', cfg['training'])
                self.assertNotIn('max_samples', cfg['detection'])
        self.assertEqual(len(identities), 36)

    def test_smoke_isolation_and_limits(self):
        for dataset in KEEP_RATIOS:
            full = configuration(dataset)
            smoke = configuration(dataset, smoke=True)
            self.assertNotEqual(full['variant']['id'], smoke['variant']['id'])
            self.assertNotEqual(full['data']['output_dir'], smoke['data']['output_dir'])
            self.assertEqual(smoke['training']['max_epoch'], 2)
            self.assertEqual(smoke['training']['max_batches'], 2)
            self.assertEqual(smoke['detection']['max_samples'], 16)
            self.assertEqual(full['training']['max_epoch'], 80)
            self.assertEqual(full['data']['n_comparisons'], 30)

    def test_training_seed_initialization(self):
        def identity(seed):
            cfg = configuration('bgl', seed=seed)
            seed_everything(cfg['seed'])
            h = hashlib.sha256()
            for p in create_model(cfg).parameters():
                h.update(p.detach().numpy().tobytes())
            return h.hexdigest()
        hashes = [identity(seed) for seed in SEEDS]
        self.assertEqual(hashes, [identity(seed) for seed in SEEDS])
        self.assertEqual(len(set(hashes)), 3)

    def test_selective_archive_members(self):
        for dataset in KEEP_RATIOS:
            names = required_members(dataset)
            self.assertEqual(len(names), 3 if dataset == 'hdfs' else 2)
            self.assertTrue(all('..' not in name and not name.startswith('/') for name in names))
            self.assertTrue(all('embeddings' not in name for name in names))
        self.assertIn('HDFS/anomaly_label.csv', required_members('hdfs'))

    def test_cli_dry_run_has_exactly_thirty_six_runs(self):
        result = subprocess.run([sys.executable, 'scripts/run_variant.py', '--revision', '--dry-run'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.strip().splitlines()), 36)

    def test_invalid_cli_fails(self):
        for args in [('unknown_variant',), ('--revision', '--dataset', 'unknown'),
                     ('--revision', '--pending'), ('--smoke',)]:
            result = subprocess.run([sys.executable, 'scripts/run_variant.py', *args],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, args)


if __name__ == '__main__':
    unittest.main()

"""Regression checks for the approved experiment matrix and isolation contract."""
import hashlib
import subprocess
import sys
import tempfile
import contextlib
import io
import unittest
from pathlib import Path

from src.data.logadempirical import required_members
from src.models.factory import create_model
from src.utils.common import load_config, seed_everything
from src.utils.revision import DEPTHS, SEEDS, KEEP_RATIOS, SWEEP_RATIOS, configure_revision, revision_runs
from src.utils.registry import mark_completed
from scripts import run_variant as runner

ROOT = Path(__file__).resolve().parents[1]


def configuration(dataset, depth=2, seed=42, smoke=False, source=None):
    source = source or revision_runs(dataset)[0][0]
    base = load_config(str(ROOT / 'configs/base.yaml'),
                       str(ROOT / f'configs/variants/{source}.yaml'),
                       str(ROOT / f'configs/datasets/{dataset}.yaml'))
    return configure_revision(base, depth, seed, smoke)


class RevisionTests(unittest.TestCase):
    def test_matrix_and_model_depth(self):
        self.assertEqual(DEPTHS, (2, 4, 6))
        self.assertEqual(SEEDS, (42, 1234, 2026))
        self.assertEqual(SWEEP_RATIOS, (0.5, 0.6, 0.7, 0.9))
        identities = set()
        for dataset in KEEP_RATIOS:
            runs = revision_runs(dataset)
            self.assertEqual(len(runs), 45)
            for source, depth, seed in runs:
                cfg = configuration(dataset, depth, seed, source=source)
                identities.add((dataset, cfg['variant']['id']))
                self.assertEqual(cfg['seed'], seed)
                self.assertEqual(cfg['training']['seed'], seed)
                self.assertEqual(cfg['training']['batch_size'], 128)
                self.assertTrue(cfg['variant']['id'].endswith('_bs128'))
                model = create_model(cfg)
                self.assertEqual(len(model.encoder.blocks), depth)
                if source == 's1_spikelog_sdsa':
                    self.assertEqual(cfg['model']['norm'], 'layernorm')
                    self.assertTrue(cfg['model']['bias'])
                    self.assertIsNone(model.encoder.pruner)
                    self.assertEqual(model.encoder.prune_after, set())
                    self.assertNotIn('keep_ratio', cfg['model'])
                    self.assertEqual(cfg['training']['max_epoch'], 50)
                    self.assertEqual(cfg['variant']['id'], f'rev_ln_n{depth}_seed{seed}_bs128')
                else:
                    ratio = int(source.removeprefix('s3_kr')) / 100
                    self.assertEqual(cfg['model']['norm'], 'bspn')
                    self.assertFalse(cfg['model']['bias'])
                    self.assertEqual(model.encoder.pruner.keep_ratio, ratio)
                    self.assertEqual(model.encoder.prune_after, set(range(1, depth + 1)))
                    self.assertEqual(cfg['training']['max_epoch'], 80)
                self.assertNotIn('max_batches', cfg['training'])
                self.assertNotIn('max_samples', cfg['detection'])
        self.assertEqual(len(identities), 180)

    def test_new_batch_ids_are_separate_from_existing_runs(self):
        for dataset, ratio in KEEP_RATIOS.items():
            for source, depth, seed in revision_runs(dataset)[:9]:
                cfg = configuration(dataset, depth, seed, source=source)
                self.assertEqual(source, f's3_kr{round(ratio * 100):03d}')
                self.assertEqual(cfg['variant']['id'],
                                 f'rev_n{depth}_seed{seed}_kr{round(ratio * 100):03d}_bs128')
                self.assertEqual(cfg['model']['keep_ratio'], ratio)

    def test_completed_skip_is_generic_and_does_not_require_training_data(self):
        original_root = runner.PROJECT_ROOT
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
                runner.PROJECT_ROOT = Path(tmp)
                # Arbitrary completed entries from BOTH families, not a hardcoded BGL count.
                for dataset, source, depth, seed in [
                    ('bgl', 's3_kr060', 6, 1234), ('spirit', 's3_kr070', 4, 2026),
                    ('hdfs', 's1_spikelog_sdsa', 2, 42),
                ]:
                    cfg = configuration(dataset, depth, seed, source=source)
                    mark_completed(tmp, dataset, cfg['variant']['id'], {})
                    registry = Path(tmp) / 'results' / dataset / 'registry.json'
                    before = registry.read_bytes()
                    runner.run_variant(source, dataset, ROOT / f'configs/datasets/{dataset}.yaml',
                                       revision=(depth, seed))
                    self.assertEqual(before, registry.read_bytes())
                    self.assertFalse((Path(tmp) / 'data').exists())
                self.assertEqual(output.getvalue().count('[skip]'), 3)
        finally:
            runner.PROJECT_ROOT = original_root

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
            self.assertEqual(full['training']['batch_size'], 128)
            self.assertEqual(smoke['training']['batch_size'], 8)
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

    def test_cli_dry_run_has_exactly_one_hundred_eighty_runs(self):
        result = subprocess.run([sys.executable, 'scripts/run_variant.py', '--revision', '--dry-run'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.strip().splitlines()), 180)

    def test_invalid_cli_fails(self):
        for args in [('unknown_variant',), ('--revision', '--dataset', 'unknown'),
                     ('--revision', '--pending'), ('--smoke',)]:
            result = subprocess.run([sys.executable, 'scripts/run_variant.py', *args],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, args)


if __name__ == '__main__':
    unittest.main()

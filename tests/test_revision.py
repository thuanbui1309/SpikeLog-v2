"""Regression checks for the approved experiment matrix and isolation contract."""
import hashlib
import json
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
            self.assertEqual(len(runs), 34)
            for source, depth, seed in runs:
                cfg = configuration(dataset, depth, seed, source=source)
                identities.add((dataset, cfg['variant']['id']))
                self.assertEqual(cfg['seed'], seed)
                self.assertEqual(cfg['training']['seed'], seed)
                self.assertEqual(cfg['training']['batch_size'], 64)
                self.assertTrue(cfg['variant']['id'].endswith('_bs64'))
                model = create_model(cfg)
                self.assertEqual(len(model.encoder.blocks), depth)
                if source == 's1_spikelog_sdsa':
                    self.assertEqual(cfg['model']['norm'], 'layernorm')
                    self.assertTrue(cfg['model']['bias'])
                    self.assertIsNone(model.encoder.pruner)
                    self.assertEqual(model.encoder.prune_after, set())
                    self.assertNotIn('keep_ratio', cfg['model'])
                    self.assertEqual(cfg['training']['max_epoch'], 50)
                    self.assertEqual(cfg['variant']['id'], f'rev_ln_n{depth}_seed{seed}_bs64')
                else:
                    ratio = int(source.removeprefix('s3_kr')) / 100
                    self.assertEqual(cfg['model']['norm'], 'bspn')
                    self.assertFalse(cfg['model']['bias'])
                    self.assertEqual(model.encoder.pruner.keep_ratio, ratio)
                    self.assertEqual(model.encoder.prune_after, set(range(1, depth + 1)))
                    self.assertEqual(cfg['training']['max_epoch'], 80)
                self.assertNotIn('max_batches', cfg['training'])
                self.assertNotIn('max_samples', cfg['detection'])
        self.assertEqual(len(identities), 136)

    def test_approved_coverage_and_old_id_isolation(self):
        expected_sources = {'s3_kr050', 's3_kr060', 's3_kr070', 's3_kr090', 's1_spikelog_sdsa'}
        for dataset, ratio in KEEP_RATIOS.items():
            runs = set(revision_runs(dataset))
            n2 = {(source, seed) for source, depth, seed in runs if depth == 2}
            self.assertEqual(n2, {(source, seed) for source in expected_sources for seed in (1234, 2026)})
            deep = {(source, depth, seed) for source, depth, seed in runs if depth != 2}
            preferred = f's3_kr{round(ratio * 100):03d}'
            pruning_sources = expected_sources - {'s1_spikelog_sdsa'}
            self.assertEqual(deep, {(source, depth, seed) for source in pruning_sources
                                    for depth in (4, 6) for seed in (42, 1234, 2026)})
            # All 64 previously approved jobs retain their IDs and configuration.
            previous = {(source, 2, seed) for source in expected_sources for seed in (1234, 2026)}
            previous |= {(preferred, depth, seed) for depth in (4, 6) for seed in (42, 1234, 2026)}
            self.assertTrue(previous <= runs)
            for source, depth, seed in runs:
                cfg = configuration(dataset, depth, seed, source=source)
                self.assertTrue(cfg['variant']['id'].endswith('_bs64'))
                self.assertNotEqual(cfg['variant']['id'], source)
                self.assertNotEqual(cfg['variant']['id'], cfg['variant']['id'].removesuffix('_bs64'))

    def test_completed_skip_is_generic_and_does_not_require_training_data(self):
        original_root = runner.PROJECT_ROOT
        try:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as output:
                runner.PROJECT_ROOT = Path(tmp)
                # Arbitrary completed entries from BOTH families, not a hardcoded BGL count.
                for dataset, source, depth, seed in [
                    ('bgl', 's3_kr060', 6, 1234), ('spirit', 's3_kr070', 2, 2026),
                    ('hdfs', 's1_spikelog_sdsa', 2, 2026),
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
            self.assertEqual(full['training']['batch_size'], 64)
            self.assertEqual(smoke['training']['batch_size'], 8)
            lines = 1_000_000 if dataset == 'thunderbird' else 200_000
            self.assertEqual(smoke['dataset']['sample_lines'], lines)
            self.assertEqual(smoke['data']['output_dir'], f'data/smoke/{lines}')
            self.assertEqual(full['data']['n_comparisons'], 30)

    def test_historical_snapshot_survives_fresh_results(self):
        snapshot = json.loads((ROOT / 'reproduction/historical-seed42.json').read_text())
        rows = snapshot['runs']
        self.assertEqual(len(rows), 24)
        identities = {(r['dataset'], r['variant'], r['depth'], r['training_seed']) for r in rows}
        sources = {'s2_spikelog_bspn', 's1_spikelog_sdsa', 's3_kr050', 's3_kr060', 's3_kr070', 's3_kr090'}
        self.assertEqual(identities, {(ds, source, 2, 42) for ds in KEEP_RATIOS for source in sources})
        for row in rows:
            self.assertEqual(row['batch_size'], 64)
            self.assertNotIn((row['variant'], 2, 42), revision_runs(row['dataset']))
            metrics = row['metrics']
            tp, fp, fn = metrics['TP'], metrics['FP'], metrics['FN']
            self.assertAlmostEqual(metrics['f1'], 2 * tp / (2 * tp + fp + fn))
            self.assertEqual(len(row['artifact_sha256']['best_model.pth']), 64)
        # The historical table is tracked outside results; a fresh output tree is sufficient.
        self.assertFalse((ROOT / 'reproduction/historical-seed42.json').is_relative_to(ROOT / 'results'))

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

    def test_cli_dry_run_has_exactly_156_runs(self):
        result = subprocess.run([sys.executable, 'scripts/run_variant.py', '--revision', '--dry-run'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(result.stdout.strip().splitlines()), 156)

    def test_invalid_cli_fails(self):
        for args in [('unknown_variant',), ('--revision', '--dataset', 'unknown'),
                     ('--revision', '--pending'), ('--smoke',)]:
            result = subprocess.run([sys.executable, 'scripts/run_variant.py', *args],
                                    cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, args)


if __name__ == '__main__':
    unittest.main()

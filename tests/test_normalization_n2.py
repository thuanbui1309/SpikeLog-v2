"""N2 Table 5 preserves original recipes and uses only matching revision S1."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from src.data.logadempirical import digest
from src.training.dependency import load_source_config
from src.utils.normalization_controls import (
    NORMALIZATION_SOURCES,
    configure_normalization,
    normalization_id,
    normalization_source_id,
    source_checkpoint,
)
from src.utils.registry import mark_completed
from src.utils.revision import configure_revision
from src.utils.run_lock import file_lock
from tests.test_depth4_controls import ROOT, source_config


def n2_source(root, dataset='spirit', seed=1234, smoke=False):
    if not (root / 'configs').exists():
        (root / 'configs').symlink_to(ROOT / 'configs', target_is_directory=True)
    cfg = configure_revision(source_config(dataset, 's1_spikelog_sdsa'), 2, seed, smoke=smoke)
    folder = root / 'results' / dataset / cfg['variant']['id']
    folder.mkdir(parents=True)
    data = root / cfg['data']['output_dir'] / dataset
    data.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ('train_normal.pkl', 'train_anomaly.pkl', 'test.pkl', 'event_vectors.npy'):
        path = data / name
        path.write_bytes(b'N2 fixture data')
        hashes[name] = {'sha256': digest(path)}
    (folder / 'manifest.json').write_text(json.dumps({'config': cfg, 'data_files': hashes}))
    (folder / 'best_model.pth').write_bytes(b'N2 fixture checkpoint')
    mark_completed(str(root), dataset, cfg['variant']['id'], {})
    return cfg, folder


class NormalizationN2Tests(unittest.TestCase):
    def test_original_recipes_and_source_mapping(self):
        for ds in ('spirit', 'bgl', 'thunderbird', 'hdfs'):
            for seed in (1234, 2026):
                for strategy, source in NORMALIZATION_SOURCES.items():
                    base = source_config(ds, source)
                    before = copy.deepcopy(base)
                    n4 = configure_normalization(base, seed, strategy, ROOT, resolve_source=False)
                    n2 = configure_normalization(base, seed, strategy, ROOT, resolve_source=False, depth=2)
                    expected = copy.deepcopy(n4)
                    expected['model']['layers'] = 2
                    expected['variant'] = n2['variant']
                    expected['experiment']['kind'] = 'normalization_n2'
                    key, field = ('distillation', 'teacher_variant') if strategy == 'distill' else ('conversion', 'source_variant')
                    expected[key][field] = f'rev_ln_n2_seed{seed}_bs64'
                    self.assertEqual(n2, expected)
                    self.assertEqual(base, before)
                    self.assertEqual(n2['variant']['id'], f'abl_n2_{strategy}_seed{seed}_bs64')
                    self.assertEqual(normalization_source_id(ds, seed, True, 2), f'smoke_rev_ln_n2_seed{seed}_bs64')
        for depth in (0, 3, 8):
            with self.assertRaises(ValueError):
                normalization_id(1234, 'distill', depth=depth)

    def test_revision_source_manifest_and_trainer_validation(self):
        for smoke in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg, folder = n2_source(root, smoke=smoke)
                record = source_checkpoint(root, 'spirit', 1234, smoke=smoke, depth=2)
                self.assertEqual(record['config'], cfg)
                for strategy, source in NORMALIZATION_SOURCES.items():
                    target = configure_normalization(source_config('spirit', source), 1234, strategy,
                                                     root, smoke=smoke, depth=2)
                    self.assertEqual(load_source_config(target, root, cfg['variant']['id']), cfg)
                    invalid = copy.deepcopy(target)
                    invalid['model']['layers'] = 4
                    with self.assertRaisesRegex(ValueError, 'config mismatch'):
                        load_source_config(invalid, root, cfg['variant']['id'])
                (folder / 'best_model.pth').write_bytes(b'changed after dependency resolved')
                with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                    load_source_config(target, root, cfg['variant']['id'])

    def test_no_fallback_and_reject_wrong_recipe_hash_or_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, folder = n2_source(root)
            with self.assertRaisesRegex(ValueError, 'completed and unlocked'):
                source_checkpoint(root, 'spirit', 2026, depth=2)
            manifest_path = folder / 'manifest.json'
            original = manifest_path.read_text()
            for section, field, value in [('training', 'max_epoch', 80), ('model', 'layers', 4),
                                           ('model', 'norm', 'bspn'), ('training', 'seed', 2026)]:
                manifest = json.loads(original)
                manifest['config'][section][field] = value
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'incompatible'):
                    source_checkpoint(root, 'spirit', 1234, depth=2)
            manifest_path.write_text(original)
            with file_lock(folder / '.run.lock'), self.assertRaisesRegex(ValueError, 'completed and unlocked'):
                source_checkpoint(root, 'spirit', 1234, depth=2)
            (root / cfg['data']['output_dir'] / 'spirit/test.pkl').write_bytes(b'changed data')
            with self.assertRaisesRegex(ValueError, 'data hash mismatch'):
                source_checkpoint(root, 'spirit', 1234, depth=2)


# Exercise actual two-block training/conversion, beyond manifest-only checks.
from tests import test_normalization_resume as resume_checks


class NormalizationN2ExecutionTests(resume_checks.NormalizationFixture, unittest.TestCase):
    depth = 2
    test_finetune_interrupted_matches_continuous = (
        resume_checks.NormalizationResumeTests.test_finetune_interrupted_matches_continuous)
    test_kd_interrupted_matches_continuous = (
        resume_checks.NormalizationResumeTests.test_kd_interrupted_matches_continuous)
    test_finetune_prediction_and_completed_retry_skip_calibration = (
        resume_checks.NormalizationResumeTests.test_finetune_prediction_and_completed_retry_skip_calibration)
    test_posttraining_interrupted_commit_recalibrates_deterministically = (
        resume_checks.NormalizationResumeTests.test_posttraining_interrupted_commit_recalibrates_deterministically)
    test_cross_depth_source_rejected = (
        resume_checks.NormalizationResumeTests.test_cross_depth_source_rejected)

    def test_posttraining_loads_two_blocks(self):
        self.config['conversion']['mode'] = 'posttraining'
        path = resume_checks.convert.train_convert(self.config, self.root)
        model = resume_checks._load_converted_model(
            self.config, path, resume_checks.torch.device('cpu'), self.root)
        self.assertEqual(len(model.encoder.blocks), 2)

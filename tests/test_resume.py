"""Resume integration with tiny fixture data; these are not research experiments."""
import copy
import importlib
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.training.checkpoint import CHECKPOINT_NAME, load_training_state
from src.utils.atomic import atomic_path

training = importlib.import_module('src.training.train')


class TinyPairModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(6, 1))

    def forward(self, left, right):
        return self.head(torch.cat((left.mean(1), right.mean(1)), dim=1)).squeeze(-1)


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        data = self.root / 'data' / 'fixture'
        data.mkdir(parents=True)
        for name, value in [('train_normal.pkl', [[1], [1, 2]] * 8),
                            ('train_anomaly.pkl', [[3], [3, 4]] * 8),
                            ('test.pkl', [([1], 0), ([3], 1)])]:
            (data / name).write_bytes(pickle.dumps(value))
        self.vectors = np.arange(15, dtype=np.float32).reshape(5, 3) / 15
        np.save(data / 'event_vectors.npy', self.vectors)
        self.config = {
            'seed': 42, 'device': 'cpu', 'dataset': {'name': 'fixture'},
            'variant': {'id': 'fixture'}, 'experiment': {'kind': 'test'},
            'data': {'output_dir': 'data', 'window_size': 2},
            'training': {'batch_size': 4, 'num_workers': 0, 'max_epoch': 3,
                         'patience': 8, 'lr': 0.01, 'max_batches': 3},
        }
        for target, replacement in [
            ('generate_event_vectors', lambda *a: None),
            ('load_event_vectors', lambda *a: self.vectors),
            ('create_model', lambda *a: TinyPairModel()),
        ]:
            self.enterContext(patch.object(training, target, replacement))
        self.enterContext(patch.object(training.TrainingLogger, 'save_charts'))

    @property
    def model_dir(self):
        return self.root / 'results' / 'fixture' / 'fixture'

    def state(self):
        return load_training_state(self.model_dir, self.config, self.root)

    def assert_nested_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, np.ndarray):
            np.testing.assert_array_equal(left, right)
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_interrupted_epoch_matches_continuous_with_zero_and_two_workers(self):
        original = training._train_epoch
        for workers in (0, 2):
            with self.subTest(workers=workers):
                self.config['training']['num_workers'] = workers
                training.train(self.config, str(self.root), resume=False)
                continuous = self.state()

                def interrupt(*args, **kwargs):
                    loss = original(*args, **kwargs)
                    if args[6] == 2:
                        # Simulate an uncommitted epoch: weights/log may be ahead.
                        training.save_weights(args[0].state_dict(), self.model_dir / 'best_model.pth')
                        (self.model_dir / 'training_log.json').write_text('{}')
                        raise KeyboardInterrupt('fixture interrupt')
                    return loss

                with patch.object(training, '_train_epoch', interrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        training.train(self.config, str(self.root), resume=False)
                self.assertEqual(self.state()['epoch'], 1)
                training.train(self.config, str(self.root))
                resumed = self.state()
                for key in ('model', 'best_model', 'optimizer', 'scheduler', 'rng',
                            'epoch', 'best_loss', 'epochs_no_improve', 'complete'):
                    self.assert_nested_equal(continuous[key], resumed[key])
                for state in (continuous, resumed):
                    for entry in state['history']:
                        entry.pop('epoch_seconds')
                self.assert_nested_equal(continuous['history'], resumed['history'])
                history = json.loads((self.model_dir / 'training_log.json').read_text())['epochs']
                self.assertEqual([entry['epoch'] for entry in history], [1, 2, 3])

    def test_n4_original_unpruned_backbones_resume_matches_continuous(self):
        from src.models.factory import create_model
        from src.utils.depth4_controls import configure_depth4_control
        from tests.test_depth4_controls import source_config

        for strategy, source in [('none', 's2_spikelog_bspn'),
                                 ('layernorm', 's1_spikelog_sdsa')]:
            with self.subTest(strategy=strategy):
                cfg = configure_depth4_control(source_config('spirit', source), 42, strategy)
                # Small fixture dimensions/budget; actual unpruned N4 modules.
                self.config['model'] = dict(cfg['model'], embedding_dim=3, hidden=8, attn_heads=2)
                self.config['training'] = dict(cfg['training'], max_epoch=3, max_batches=3,
                                               batch_size=4)
                with patch.object(training, 'create_model', create_model):
                    self.test_interrupted_epoch_matches_continuous_with_zero_and_two_workers()

    def test_n6_all_backbones_resume_matches_continuous(self):
        from src.models.factory import create_model
        from src.utils.depth4_controls import configure_depth_control, control_source
        from tests.test_depth4_controls import source_config

        for strategy in ('none', 'random', 'layernorm'):
            with self.subTest(strategy=strategy):
                source = control_source('spirit', strategy, depth=6)
                cfg = configure_depth_control(source_config('spirit', source), 42, strategy, depth=6)
                self.config['model'] = dict(cfg['model'], embedding_dim=3, hidden=8, attn_heads=2)
                self.config['training'] = dict(cfg['training'], max_epoch=3, max_batches=3,
                                               batch_size=4)
                with patch.object(training, 'create_model', create_model):
                    self.test_interrupted_epoch_matches_continuous_with_zero_and_two_workers()

    def test_random_backbone_resume_matches_continuous(self):
        from src.models.factory import create_model

        self.config['model'] = {
            'architecture': 'spikelog_sdsa_pruned', 'embedding_dim': 3,
            'hidden': 8, 'layers': 2, 'attn_heads': 2, 'norm': 'bspn',
            'prune_after_layers': [1, 2], 'keep_ratio': 0.5,
            'pruning_strategy': 'random', 'pruning_seed': 42,
        }
        with patch.object(training, 'create_model', create_model):
            self.test_interrupted_epoch_matches_continuous_with_zero_and_two_workers()

    def test_context_backbone_resume_matches_continuous(self):
        from src.models.factory import create_model

        self.config['model'] = {
            'architecture': 'spikelog_sdsa_pruned', 'embedding_dim': 3,
            'hidden': 8, 'layers': 2, 'attn_heads': 2, 'norm': 'bspn',
            'prune_after_layers': [1, 2], 'keep_ratio': 0.5,
            'pruning_strategy': 'context_l1',
        }
        with patch.object(training, 'create_model', create_model):
            self.test_interrupted_epoch_matches_continuous_with_zero_and_two_workers()

    def test_hybrid_backbone_resume_matches_continuous(self):
        from src.models.factory import create_model

        self.config['model'] = {
            'architecture': 'spikelog_sdsa_pruned', 'embedding_dim': 3,
            'hidden': 8, 'layers': 2, 'attn_heads': 2, 'norm': 'bspn',
            'prune_after_layers': [1, 2], 'keep_ratio': 0.5,
            'pruning_strategy': 'hybrid_context_random', 'pruning_seed': 42,
        }
        with patch.object(training, 'create_model', create_model):
            self.test_interrupted_epoch_matches_continuous_with_zero_and_two_workers()

    def test_complete_skips_training_and_force_restarts(self):
        training.train(self.config, str(self.root))
        with patch.object(training, '_train_epoch', side_effect=AssertionError('must skip')):
            training.train(self.config, str(self.root))
        with patch.object(training, '_train_epoch', wraps=training._train_epoch) as epoch:
            training.train(self.config, str(self.root), resume=False)
            self.assertEqual(epoch.call_count, 3)

    def test_early_stop_is_complete(self):
        self.config['training'].update(patience=1, max_epoch=5, lr=0.0)
        original = training._train_epoch

        def constant_loss(*args, **kwargs):
            original(*args, **kwargs)
            return 1.0

        with patch.object(training, '_train_epoch', constant_loss):
            training.train(self.config, str(self.root))
        self.assertEqual(self.state()['epoch'], 2)
        self.assertTrue(self.state()['complete'])
        with patch.object(training, '_train_epoch', side_effect=AssertionError('must skip')):
            training.train(self.config, str(self.root))

    def test_config_data_mismatch_and_corruption_rejected(self):
        training.train(self.config, str(self.root))
        changed = copy.deepcopy(self.config)
        changed['training']['batch_size'] = 8
        with self.assertRaisesRegex(ValueError, 'config/data mismatch'):
            load_training_state(self.model_dir, changed, self.root)
        data = self.root / 'data/fixture/test.pkl'
        before = data.read_bytes()
        data.write_bytes(before + b'changed')
        with self.assertRaisesRegex(ValueError, 'config/data mismatch'):
            self.state()
        data.write_bytes(before)
        (self.model_dir / CHECKPOINT_NAME).write_bytes(b'broken checkpoint')
        with self.assertRaises(Exception):
            self.state()

    def test_atomic_failure_preserves_committed_file(self):
        path = self.root / 'state'
        path.write_bytes(b'committed')
        with self.assertRaises(KeyboardInterrupt):
            with atomic_path(path) as tmp:
                Path(tmp).write_bytes(b'partial')
                raise KeyboardInterrupt()
        self.assertEqual(path.read_bytes(), b'committed')
        self.assertEqual(list(self.root.glob('*.tmp')), [])

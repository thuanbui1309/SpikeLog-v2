"""CPU fixture checks for manifest-backed real N4/N6 KD/conversion resume."""
import copy
import hashlib
import importlib
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src.models.factory import create_model
from src.training.checkpoint import CHECKPOINT_NAME, load_training_state
from src.training.dependency import load_source_config, load_conversion_state
from src.training.predict import _load_converted_model
from src.utils.common import seed_everything

convert = importlib.import_module("src.training.train_convert")
distill = importlib.import_module("src.training.train_distill")


class NormalizationFixture:
    depth = 4

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        data = self.root / "data/fixture"
        data.mkdir(parents=True)
        for name, value in [("train_normal.pkl", [[1], [1, 2]] * 4),
                            ("train_anomaly.pkl", [[3], [3, 4]] * 4),
                            ("test.pkl", [([1], 0), ([3], 1)])]:
            (data / name).write_bytes(pickle.dumps(value))
        np.save(data / "event_vectors.npy", np.arange(15, dtype=np.float32).reshape(5, 3) / 15)
        self.source = {
            "seed": 42, "device": "cpu", "dataset": {"name": "fixture"},
            "variant": {"id": f"ctrl_n{self.depth}_s1_seed42_bs64"},
            "data": {"output_dir": "data", "window_size": 2},
            "model": {"architecture": "spikelog_sdsa", "embedding_dim": 3,
                      "hidden": 8, "layers": self.depth, "attn_heads": 2,
                      "norm": "layernorm", "bias": True},
            "training": {"batch_size": 4, "num_workers": 0, "max_epoch": 3,
                         "patience": 8, "lr": 1e-5, "max_batches": 2,
                         "bn_freeze_epoch": 1},
        }
        seed_everything(731)
        self.source_path = self.root / "results/fixture" / self.source["variant"]["id"] / "best_model.pth"
        self.source_path.parent.mkdir(parents=True)
        torch.save(create_model(self.source).state_dict(), self.source_path)
        self.config = copy.deepcopy(self.source)
        self.config["variant"] = {"id": "normalization_fixture"}
        self.config["model"]["norm"] = "tdbn"
        self.config["source_checkpoint"] = {
            "variant_id": self.source["variant"]["id"],
            "sha256": hashlib.sha256(self.source_path.read_bytes()).hexdigest(),
            "config": copy.deepcopy(self.source),
        }
        self.config["conversion"] = {"enabled": True, "mode": "finetune",
                                     "source_variant": self.source["variant"]["id"],
                                     "calibration_batches": 2}
        self.config["distillation"] = {"enabled": True,
                                       "teacher_variant": self.source["variant"]["id"], "alpha": .5}
        self.enterContext(patch.object(convert.TrainingLogger, "save_charts"))
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)

    @property
    def model_dir(self):
        return self.root / "results/fixture/normalization_fixture"

    def state(self):
        return load_training_state(self.model_dir, self.config, self.root)

    def assert_nested_equal(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, (tuple, list)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_nested_equal(left, right)
        else:
            self.assertEqual(a, b)

    def check_resume(self, module, function_name, epoch_name, epoch_arg):
        train = getattr(module, function_name)
        epoch = getattr(module, epoch_name)
        train(self.config, self.root, resume=False)
        continuous = self.state()

        def interrupt(*args, **kwargs):
            result = epoch(*args, **kwargs)
            if args[epoch_arg] == 2:
                raise KeyboardInterrupt("uncommitted epoch")
            return result

        with patch.object(module, epoch_name, interrupt), self.assertRaises(KeyboardInterrupt):
            train(self.config, self.root, resume=False)
        self.assertEqual(self.state()["epoch"], 1)
        with patch.object(convert, "calibrate_layernorms", side_effect=AssertionError("must reuse stats")):
            train(self.config, self.root)
        resumed = self.state()
        for key in ("model", "best_model", "optimizer", "scheduler", "rng", "epoch",
                    "best_loss", "epochs_no_improve", "complete"):
            self.assert_nested_equal(continuous[key], resumed[key])
        for state in (continuous, resumed):
            for row in state["history"]:
                row.pop("epoch_seconds")
        self.assert_nested_equal(continuous["history"], resumed["history"])
        with patch.object(module, epoch_name, side_effect=AssertionError("already complete")):
            train(self.config, self.root)
        self.source_path.write_bytes(self.source_path.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            train(self.config, self.root)


class NormalizationResumeTests(NormalizationFixture, unittest.TestCase):
    def test_finetune_interrupted_matches_continuous(self):
        self.check_resume(convert, "train_convert", "_finetune_epoch", 6)

    def test_kd_interrupted_matches_continuous(self):
        self.config["model"]["norm"] = "bspn"
        self.check_resume(distill, "train_distill", "_train_epoch_distill", 9)

    def test_finetune_two_workers_interrupted_matches_continuous(self):
        self.config["training"]["num_workers"] = 2
        self.check_resume(convert, "train_convert", "_finetune_epoch", 6)

    def test_kd_two_workers_interrupted_matches_continuous(self):
        self.config["training"]["num_workers"] = 2
        self.config["model"]["norm"] = "bspn"
        self.check_resume(distill, "train_distill", "_train_epoch_distill", 9)

    def test_kd_tdbn_interrupted_matches_continuous(self):
        self.check_resume(distill, "train_distill", "_train_epoch_distill", 9)

    def test_posttraining_retry_recovers_artifacts_and_loads_matching_depth(self):
        self.config["conversion"]["mode"] = "posttraining"
        path = convert.train_convert(self.config, self.root)
        expected = torch.load(path, weights_only=True)
        Path(path).unlink()
        with patch.object(convert, "calibrate_layernorms", side_effect=AssertionError("already complete")):
            convert.train_convert(self.config, self.root)
        loaded = _load_converted_model(self.config, path, torch.device("cpu"), self.root)
        self.assert_nested_equal(expected, loaded.state_dict())
        self.assertEqual(len(loaded.encoder.blocks), self.depth)
        self.config["source_checkpoint"]["config"]["model"]["layers"] = 2
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            _load_converted_model(self.config, path, torch.device("cpu"), self.root)

    def test_source_metadata_and_hash_validation(self):
        for group, key, value in [("dataset", "name", "wrong"), ("model", "layers", 2),
                                  ("variant", "id", "wrong")]:
            changed = copy.deepcopy(self.config)
            changed["source_checkpoint"]["config"][group][key] = value
            with self.assertRaisesRegex(ValueError, "config mismatch"):
                load_source_config(changed, self.root, self.source["variant"]["id"])
        changed = copy.deepcopy(self.config)
        changed["seed"] = 1234
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            load_source_config(changed, self.root, self.source["variant"]["id"])

    def test_finetune_prediction_and_completed_retry_skip_calibration(self):
        path = convert.train_convert(self.config, self.root)
        expected = torch.load(path, weights_only=True)
        with patch.object(convert, "calibrate_layernorms", side_effect=AssertionError("must reuse")), \
                patch.object(convert, "_finetune_epoch", side_effect=AssertionError("complete")):
            convert.train_convert(self.config, self.root)
        loaded = _load_converted_model(self.config, path, torch.device("cpu"), self.root)
        self.assert_nested_equal(expected, loaded.state_dict())
        self.assertEqual(len(loaded.encoder.blocks), self.depth)

    def test_legacy_source_still_uses_yaml_loader(self):
        config = copy.deepcopy(self.config)
        config.pop("source_checkpoint")
        with patch("src.training.dependency.load_config", return_value=self.source) as loader:
            result = load_source_config(config, self.root, "s1_spikelog_sdsa")
        self.assertEqual(result, self.source)
        self.assertEqual(loader.call_args.args[1], self.root / "configs/variants/s1_spikelog_sdsa.yaml")

    def test_conversion_identity_checked_before_retry(self):
        self.config["conversion"]["mode"] = "posttraining"
        convert.train_convert(self.config, self.root)
        changed = copy.deepcopy(self.config)
        changed["conversion"]["calibration_batches"] = 1
        with self.assertRaisesRegex(ValueError, "Conversion config/data mismatch"):
            load_conversion_state(self.model_dir, changed, self.root)
        data = self.root / "data/fixture/test.pkl"
        data.write_bytes(data.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Conversion config/data mismatch"):
            convert.train_convert(self.config, self.root)

    def test_posttraining_interrupted_commit_recalibrates_deterministically(self):
        self.config["conversion"]["mode"] = "posttraining"
        save = convert.save_weights

        def interrupt(weights, path):
            if str(path).endswith("conversion_state.pt"):
                raise KeyboardInterrupt("before conversion commit")
            save(weights, path)

        with patch.object(convert, "save_weights", interrupt), self.assertRaises(KeyboardInterrupt):
            convert.train_convert(self.config, self.root)
        before = torch.load(self.model_dir / "best_model.pth", weights_only=True)
        seed_everything(999)
        path = convert.train_convert(self.config, self.root)
        self.assert_nested_equal(before, torch.load(path, weights_only=True))

    def test_cross_depth_source_rejected(self):
        # Keep the real source checkpoint and its matching manifest/hash intact.
        changed = copy.deepcopy(self.config)
        changed["model"]["layers"] = 6 if self.depth == 4 else 4
        for action in (
            lambda: load_source_config(changed, self.root, self.source["variant"]["id"]),
            lambda: convert.train_convert(changed, self.root),
            lambda: distill.train_distill(changed, self.root),
            lambda: _load_converted_model(changed, self.model_dir / "best_model.pth",
                                          torch.device("cpu"), self.root),
        ):
            with self.assertRaisesRegex(ValueError, "config mismatch"):
                action()


class NormalizationN6ResumeTests(NormalizationFixture, unittest.TestCase):
    """Reuse focused checks with a real six-block S1 dependency and student."""
    depth = 6

    test_finetune_interrupted_matches_continuous = (
        NormalizationResumeTests.test_finetune_interrupted_matches_continuous)
    test_kd_interrupted_matches_continuous = (
        NormalizationResumeTests.test_kd_interrupted_matches_continuous)
    test_finetune_prediction_and_completed_retry_skip_calibration = (
        NormalizationResumeTests.test_finetune_prediction_and_completed_retry_skip_calibration)
    test_posttraining_retry_recovers_artifacts_and_loads_matching_depth = (
        NormalizationResumeTests.test_posttraining_retry_recovers_artifacts_and_loads_matching_depth)
    test_posttraining_interrupted_commit_recalibrates_deterministically = (
        NormalizationResumeTests.test_posttraining_interrupted_commit_recalibrates_deterministically)
    test_cross_depth_source_rejected = NormalizationResumeTests.test_cross_depth_source_rejected

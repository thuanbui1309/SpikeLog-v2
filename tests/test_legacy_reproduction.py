"""Source integrity and isolation guards for the historical reproduction adapter."""
import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('legacy_launcher', ROOT / 'scripts/reproduce_legacy.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LegacyReproductionTests(unittest.TestCase):
    def test_frozen_recipe_and_seed_path(self):
        import yaml
        manifest = launcher.verify_bundle()
        self.assertTrue(manifest['source_commit'].startswith('2e7328c'))
        with zipfile.ZipFile(launcher.BUNDLE) as archive:
            base = yaml.safe_load(archive.read('configs/base.yaml'))
            variant = yaml.safe_load(archive.read('configs/variants/s3_kr060.yaml'))
            self.assertEqual(base['seed'], 1234)
            self.assertNotIn('seed', base['training'])
            self.assertNotIn('seed', variant['training'])
            self.assertEqual(base['training']['batch_size'], 64)
            self.assertEqual(variant['model']['layers'], 2)
            self.assertEqual(variant['model']['keep_ratio'], .6)
            self.assertEqual(variant['training']['max_epoch'], 80)
            train = archive.read('src/training/train.py').decode()
            self.assertIn('seed_everything(train_cfg.get("seed", 42))', train)
            self.assertNotIn('seed_everything(', archive.read('src/training/predict.py').decode())
            self.assertIn('src/models/prepbn.py', archive.namelist())

    def test_corrupt_archive_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'corrupt.zip'
            path.write_bytes(launcher.BUNDLE.read_bytes() + b'changed')
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                launcher.verify_bundle(path)

    def test_complete_requires_matching_identity_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temp:
            attempt = Path(temp)
            identity = {'source': 'known'}
            self.assertFalse(launcher.completed(attempt, identity))
            (attempt / 'result').write_bytes(b'ok')
            status = {'status': 'completed', 'identity': identity,
                      'artifacts': {'result': hashlib.sha256(b'ok').hexdigest()}}
            launcher.write_json(attempt / 'status.json', status)
            self.assertTrue(launcher.completed(attempt, identity))
            self.assertFalse(launcher.completed(attempt, {'source': 'different'}))
            (attempt / 'result').write_bytes(b'corrupt')
            self.assertFalse(launcher.completed(attempt, identity))
            status['status'] = 'running'
            launcher.write_json(attempt / 'status.json', status)
            self.assertFalse(launcher.completed(attempt, identity))

    def test_dry_run_does_not_create_attempt(self):
        probe = ROOT / 'results/reproduction/bgl/legacy_2e7328c_full/attempt_987654'
        self.assertFalse(probe.exists())
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/reproduce_legacy.py'),
                                 '--dry-run', '--attempt', '987654'], check=False, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Source integrity: PASS', result.stdout)
        self.assertFalse(probe.exists())


if __name__ == '__main__':
    unittest.main()

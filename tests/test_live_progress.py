"""Live progress parsing and isolation from training processes/artifacts."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.monitor_runs import snapshot
from src.utils.depth4_controls import control_id
from src.utils.job_queue import run_jobs
from src.utils.live_progress import read_progress
from src.utils.registry import mark_running
from src.utils.run_lock import file_lock, is_locked
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


class LiveProgressTests(unittest.TestCase):
    def test_epoch_batch_and_scoring_carriage_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'run.log'
            path.write_text('Epoch 12/80 | loss=0.1234 | best=0.0800 | lr=2.5e-04 ✓ saved\n'
                            '\rEpoch 13/80:  30%|████    | 187/625 [00:10<00:24, 18.25it/s, loss=0.1111]\r')
            info = read_progress(path)
            self.assertEqual(info['phase'], 'training')
            self.assertIn('13/80', info['progress'])
            self.assertIn('187/625', info['progress'])
            self.assertIn('18.25it/s', info['progress'])
            self.assertNotIn('████', info['progress'])
            self.assertIn('best=0.0800 lr=2.5e-04', info['summary'])
            with path.open('a') as f:
                f.write('\n[Predict] job on spirit\n\rScoring: 25%|██ | 40/157 [00:10<00:30, 3.90it/s]\r')
            info = read_progress(path)
            self.assertEqual(info['phase'], 'prediction')
            self.assertIn('40/157', info['progress'])

    def test_offset_ignores_previous_invocation_and_history_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, history = Path(tmp) / 'launcher.log', Path(tmp) / 'training_log.json'
            path.write_text('Epoch 80/80 | loss=1 | best=1 | lr=0.1\n')
            offset = path.stat().st_size
            with path.open('a') as f:
                f.write('[worker invocation] new\n')
            info = read_progress(path, offset=offset)
            self.assertEqual(info['summary'], '')
            self.assertEqual(info['phase'], 'preparing/resuming')
            history.write_text(json.dumps({'epochs': [{'epoch': 23, 'train_loss': .1, 'best_loss': .08, 'lr': .0001}]}))
            info = read_progress(path, offset=offset, history_path=history)
            self.assertIn('last logged epoch=23', info['summary'])
            history.write_text('{incomplete')
            self.assertEqual(read_progress(path, offset=offset, history_path=history)['summary'], '')
            self.assertIsNone(read_progress(Path(tmp) / 'missing')['log_age'])

    def test_three_locked_runs_visible_readonly(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            ids = []
            for seed in (42, 1234, 2026):
                vid = control_id('spirit', seed, 'random')
                ids.append(vid)
                folder = root / 'results/spirit' / vid
                folder.mkdir(parents=True)
                mark_running(tmp, 'spirit', vid, 'config')
                stack.enter_context(file_lock(folder / '.run.lock'))
                (folder / 'run.log').write_text(f'Epoch 5/80: 20%|██ | 125/625 [00:04<00:16, 30it/s, loss=.2]\r')
            before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            text = snapshot(root, 'spirit')
            self.assertIn('active=3', text)
            for vid in ids:
                self.assertIn(vid, text)
            self.assertEqual(text.count('125/625'), 3)
            self.assertEqual(before, {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_monitor_inspection_never_acquires_a_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / '.run.lock'
            lock.touch()
            with patch('src.utils.run_lock.fcntl.flock', side_effect=AssertionError('probe must not lock')):
                self.assertFalse(is_locked(lock))
            with file_lock(lock):
                with patch('src.utils.run_lock.fcntl.flock', side_effect=AssertionError('probe must not lock')):
                    self.assertTrue(is_locked(lock))
            with file_lock(lock, blocking=False):
                self.assertTrue(is_locked(lock))

    def test_parent_queue_live_output_for_three_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code = "import time; print('Epoch 1/80: 50%|xx | 10/20 [00:01<00:01, 10it/s, loss=.2]',flush=True); time.sleep(5.7)"
            jobs = [(f'worker{i}', [sys.executable, '-u', '-c', code], root / f'{i}.log') for i in range(3)]
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                run_jobs(jobs, 3)
            text = output.getvalue()
            self.assertIn('[live] active=3 queued=0', text)
            self.assertEqual(text.count('10/20'), 3)
            for i in range(3):
                self.assertIn(f'worker{i} pid=', text)

    def test_cli_once_and_invalid_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = ROOT / 'scripts/monitor_runs.py'
            result = subprocess.run([sys.executable, str(script), '--once', '--root', tmp], capture_output=True,text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('TOTAL completed=0/36', result.stdout)
            self.assertFalse(list(Path(tmp).iterdir()))
            for value in ('0', '-1', 'nan', 'inf'):
                result = subprocess.run([sys.executable, str(script), '--interval', value], capture_output=True)
                self.assertNotEqual(result.returncode, 0)

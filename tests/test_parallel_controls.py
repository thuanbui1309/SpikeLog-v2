"""Real process concurrency, locks, dataset barriers and read-only reporting."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts import run_depth4_controls as launcher
from scripts import report_results as report
from src.utils.job_queue import run_jobs, stop_children
from src.utils.registry import get_status, mark_completed
from src.utils.run_lock import file_lock, is_locked
from src.utils.depth4_controls import control_id, depth4_control_plan

ROOT = Path(__file__).resolve().parents[1]


class ParallelControlsTests(unittest.TestCase):
    def test_registry_concurrent_updates_and_run_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = ('from src.utils.registry import mark_running,mark_completed; import sys; '
                    'root,vid=sys.argv[1:]; mark_running(root,"spirit",vid,"config"); '
                    'mark_completed(root,"spirit",vid,{"f1":.8})')
            children = [subprocess.Popen([sys.executable, '-c', code, tmp, str(i)], cwd=ROOT)
                        for i in range(24)]
            self.assertTrue(all(p.wait() == 0 for p in children))
            data = json.loads((Path(tmp) / 'results/spirit/registry.json').read_text())
            self.assertEqual(len(data['experiments']), 24)
            self.assertTrue(all(r['status'] == 'completed' for r in data['experiments'].values()))
            lock = Path(tmp) / 'run.lock'
            self.assertFalse(is_locked(lock))
            self.assertFalse(lock.exists())
            with file_lock(lock):
                self.assertTrue(is_locked(lock))
                result = subprocess.run([sys.executable, '-c',
                    'from src.utils.run_lock import file_lock; import sys; '
                    'with_lock=file_lock(sys.argv[1],blocking=False); with_lock.__enter__()', str(lock)],
                    cwd=ROOT, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
            self.assertFalse(is_locked(lock))

    def test_real_queue_limit_and_dataset_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / 'job.py'
            events = root / 'events'
            script.write_text('''import os,sys,time
fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
os.write(fd,('start '+sys.argv[2]+'\\n').encode()); time.sleep(.3)
os.write(fd,('end '+sys.argv[2]+'\\n').encode()); os.close(fd)
''')
            with contextlib.redirect_stdout(io.StringIO()):
                for dataset in ('spirit', 'bgl'):
                    jobs = [(f'{dataset}{i}', [sys.executable, str(script), str(events), f'{dataset}{i}'],
                             root / f'{dataset}{i}.log') for i in range(6)]
                    run_jobs(jobs, 3)
            active, maximum, finished_spirit = set(), 0, 0
            for line in events.read_text().splitlines():
                event, name = line.split()
                if event == 'start':
                    if name.startswith('bgl'):
                        self.assertEqual(finished_spirit, 6)
                    active.add(name)
                    maximum = max(maximum, len(active))
                else:
                    active.remove(name)
                    finished_spirit += name.startswith('spirit')
            self.assertEqual(maximum, 3)
            self.assertFalse(active)

    def test_failure_stops_pending_jobs(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            marker = root / 'must-not-run'
            jobs = [('bad', [sys.executable, '-c', 'raise SystemExit(2)'], root / 'bad.log'),
                    ('next', [sys.executable, '-c', f'open({str(marker)!r},"w").close()'], root / 'next.log')]
            with self.assertRaises(RuntimeError):
                run_jobs(jobs, 1)
            self.assertFalse(marker.exists())

    def test_dataset_scheduler_skip_and_barrier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = control_id('spirit', 42, 'none')
            mark_completed(tmp, 'spirit', first, {})
            batches = []
            def fake_queue(jobs, workers):
                batches.append(([j[0] for j in jobs], workers))
                for name, _, _ in jobs:
                    ds, vid = name.split('/')
                    if vid != 'prepare':
                        mark_completed(tmp, ds, vid, {})
            with patch.object(launcher, 'ROOT', root), patch.object(launcher, 'run_jobs', fake_queue), \
                    patch.object(sys, 'argv', ['run', '--workers', '3']), \
                    contextlib.redirect_stdout(io.StringIO()):
                launcher.main()
            self.assertEqual([b[0][0].split('/')[0] for b in batches],
                             ['spirit', 'spirit', 'bgl', 'bgl', 'thunderbird', 'thunderbird', 'hdfs', 'hdfs'])
            self.assertEqual(len(batches[1][0]), 8)
            self.assertTrue(all(w == 3 for _, w in batches[1::2]))
            for ds, _, seed, strategy in depth4_control_plan():
                self.assertEqual(get_status(tmp, ds, control_id(ds, seed, strategy)), 'completed')
            # A child returning success without committing completion must block next dataset.
            with patch.object(launcher, 'ROOT', root / 'other'), \
                    patch.object(launcher, 'run_jobs', lambda *_: None), \
                    patch.object(sys, 'argv', ['run']), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, 'Dataset barrier'):
                    launcher.main()

    def test_cleanup_tolerates_exit_race_and_ignores_repeated_interrupt(self):
        from unittest.mock import Mock
        import signal
        first, second = Mock(pid=10001), Mock(pid=10002)
        first.poll.return_value = second.poll.return_value = 0
        calls = []
        def killpg(pid, sig):
            self.assertEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
            self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
            calls.append((pid, sig))
            if pid == first.pid:
                raise ProcessLookupError
        before = signal.getsignal(signal.SIGINT)
        with patch('src.utils.job_queue.os.killpg', killpg):
            stop_children([(first, 'first', None), (second, 'second', None)], grace_seconds=0)
        self.assertIn((second.pid, signal.SIGKILL), calls)
        second.wait.assert_called_once()
        self.assertEqual(signal.getsignal(signal.SIGINT), before)

    def test_report_missing_metrics_partial_groups_and_readonly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = root / 'results/spirit'
            vid = control_id('spirit', 42, 'none')
            mark_completed(tmp, 'spirit', vid, {})
            folder = ds / vid
            folder.mkdir()
            (folder / 'detection_results.json').write_text('{broken')
            mark_completed(tmp, 'spirit', 'smoke_secret', {'f1': .99})
            before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            output = io.StringIO()
            with patch.object(sys, 'argv', ['report', '--root', tmp, '--dataset', 'spirit']), \
                    contextlib.redirect_stdout(output):
                report.main()
            text = output.getvalue()
            self.assertIn('COMPLETED_METRICS_INVALID', text)
            self.assertIn('PENDING', text)
            self.assertIn('INCOMPLETE', text)
            self.assertIn('WARNING:', text)
            self.assertNotIn('smoke_secret', text)
            after = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)

    def test_interrupt_kills_worker_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / 'queue.py'
            script.write_text(f'''import sys
from pathlib import Path
sys.path.insert(0,{str(ROOT)!r})
from src.utils.job_queue import run_jobs, stop_children
run_jobs([('wait',[sys.executable,'-c','import time; time.sleep(120)'],Path({str(root / 'out')!r}))],1)
''')
            log = root / 'parent.log'
            with log.open('w') as out:
                parent = subprocess.Popen([sys.executable, str(script)], stdout=out, stderr=out)
                try:
                    deadline = time.monotonic() + 10
                    while 'pid=' not in log.read_text() and time.monotonic() < deadline:
                        time.sleep(.05)
                    self.assertIn('pid=', log.read_text())
                    import signal
                    parent.send_signal(signal.SIGINT)
                    parent.wait(timeout=20)
                    self.assertNotEqual(parent.returncode, 0)
                    import os
                    pid = int(log.read_text().split('pid=')[1].split(';')[0])
                    with self.assertRaises(ProcessLookupError):
                        os.kill(pid, 0)
                finally:
                    if parent.poll() is None:
                        parent.kill()
                        parent.wait()

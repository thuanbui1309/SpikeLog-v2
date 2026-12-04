"""Bounded independent subprocesses, drained at each dataset boundary."""
import os
import signal
import subprocess
import time
from collections import deque


def stop_children(active, grace_seconds=15):
    # Repeated terminal interrupts must not abandon surviving worker groups.
    previous = {sig: signal.signal(sig, signal.SIG_IGN)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for process, _, _ in active:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + grace_seconds
        while any(p.poll() is None for p, _, _ in active) and time.monotonic() < deadline:
            time.sleep(.1)
        for process, _, _ in active:
            # Clean descendants even if the process-group leader already exited.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def run_jobs(jobs, workers):
    """jobs: (name, argv, output_path). On failure, drain active jobs then stop."""
    if workers < 1:
        raise ValueError('workers must be positive')
    pending, active, failures = deque(jobs), [], []
    try:
        while pending or active:
            while pending and len(active) < workers and not failures:
                name, command, output = pending.popleft()
                output.parent.mkdir(parents=True, exist_ok=True)
                handle = output.open('a', buffering=1)
                try:
                    process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                except BaseException:
                    handle.close()
                    raise
                active.append((process, name, handle))
                print(f'[start] {name} pid={process.pid}; output={output}', flush=True)
            for item in list(active):
                process, name, handle = item
                code = process.poll()
                if code is not None:
                    handle.close()
                    active.remove(item)
                    print(f'[exit {code}] {name}', flush=True)
                    if code:
                        failures.append(name)
            if failures and not active:
                raise RuntimeError('Queue stopped; inspect launcher.log for: ' + ', '.join(failures))
            if active:
                time.sleep(.2)
    except BaseException:
        stop_children(active)
        raise
    finally:
        for _, _, handle in active:
            handle.close()

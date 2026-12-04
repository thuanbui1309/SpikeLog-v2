"""Live N4 worker progress from logs, including already running parallel workers."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.depth4_controls import N4_RATIOS, control_id, depth4_control_plan
from src.utils.live_progress import progress_lines
from src.utils.live_screen import live_screen
from src.utils.result_report import read_json
from src.utils.run_lock import is_locked


def positive_seconds(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('interval must be finite and > 0')
    return value


def snapshot(root, dataset=None, smoke=False):
    lines = [f'N4 LIVE MONITOR  {datetime.now().astimezone().isoformat(timespec="seconds")}',
             'Read-only. Ctrl+C stops this monitor only. Batch ETA is for the current epoch/scoring.',
             'ACTIVE = run lock held; log age indicates freshness, not a guaranteed stall diagnosis.']
    warnings, active, uncertain = [], [], []
    total_done = 0
    datasets = [dataset] if dataset else N4_RATIOS
    for ds in datasets:
        registry = read_json(root / 'results' / ds / 'registry.json', warnings).get('experiments', {})
        done = running = failed = pending = 0
        for _, _, seed, strategy in depth4_control_plan(ds):
            vid = control_id(ds, seed, strategy, smoke)
            folder = root / 'results' / ds / vid
            entry = registry.get(vid, {})
            if is_locked(folder / '.run.lock'):
                running += 1
                active.append((ds, vid, folder))
            elif entry.get('status') == 'completed':
                done += 1
            elif entry.get('status') == 'failed':
                failed += 1
            else:
                pending += 1
                if entry.get('status') == 'running':
                    uncertain.append(f'{ds}/{vid}: interrupted or legacy process without lock')
        total_done += done
        lines.append(f'{ds:12} done={done}/9 active={running} failed={failed} pending/interrupted={pending}')
    lines.append(f'TOTAL completed={total_done}/{9 * len(datasets)}; active={len(active)}')
    for ds, vid, folder in active:
        lines.append('')
        # New launchers write an invocation marker to launcher.log. Older ones
        # still have current run.log and work without restarting training.
        path = folder / 'run.log'
        launcher = folder / 'launcher.log'
        if launcher.exists() and (not path.exists() or launcher.stat().st_mtime > path.stat().st_mtime):
            path = launcher
        lines.extend(progress_lines(f'{ds}/{vid}', path, history_path=folder / 'training_log.json'))
    if not active:
        lines.append('No locked N4 run detected: queue may be preparing, finished or stopped.')
    lines.extend(uncertain)
    lines.extend('WARNING: ' + message for message in warnings)
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(N4_RATIOS))
    parser.add_argument('--interval', type=positive_seconds, default=2)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--no-clear', action='store_true', help='Append snapshots instead of refreshing terminal')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        with live_screen(sys.stdout, enabled=not args.no_clear and not args.once) as render:
            while True:
                render(snapshot(args.root.resolve(), args.dataset, args.smoke))
                if args.once:
                    return
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\nMonitor stopped. Training processes were not signaled.')


if __name__ == '__main__':
    main()

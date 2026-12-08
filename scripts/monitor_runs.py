"""Live N4/N6 worker progress from logs, including already running parallel workers."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.depth4_controls import N4_RATIOS
from src.utils.control_campaign import campaign_id, campaign_plan
from src.utils.live_progress import progress_lines
from src.utils.live_screen import live_screen
from src.utils.result_report import read_json
from src.utils.run_lock import is_locked


def positive_seconds(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError('interval must be finite and > 0')
    return value


def snapshot(root, dataset=None, smoke=False, depth=4, campaign="controls"):
    if campaign == 'table5-60':
        campaign = 'table5-40'
    label = f'N{depth}' if campaign == 'controls' else campaign.upper()
    lines = [f'{label} LIVE MONITOR  {datetime.now().astimezone().isoformat(timespec="seconds")}',
             'Read-only. Ctrl+C stops this monitor only. Batch ETA is for the current epoch/scoring.',
             'ACTIVE = run lock held; log age indicates freshness, not a guaranteed stall diagnosis.']
    warnings, active, uncertain = [], [], []
    total_done = total_jobs = 0
    datasets = [dataset] if dataset else N4_RATIOS
    for ds in datasets:
        registry = read_json(root / 'results' / ds / 'registry.json', warnings).get('experiments', {})
        done = running = failed = pending = 0
        plan = campaign_plan(ds, depth, campaign)
        total_jobs += len(plan)
        for _, _, seed, strategy, job_depth in plan:
            vid = campaign_id(ds, seed, strategy, smoke, job_depth)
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
        lines.append(f'{ds:12} done={done}/{len(plan)} active={running} failed={failed} pending/interrupted={pending}')
    lines.append(f'TOTAL completed={total_done}/{total_jobs}; active={len(active)}')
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
        lines.append(f'No locked {label} run detected: queue may be preparing, finished or stopped.')
    lines.extend(uncertain)
    lines.extend('WARNING: ' + message for message in warnings)
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(N4_RATIOS))
    parser.add_argument('--depth', type=int, choices=(2, 4, 6))
    parser.add_argument('--campaign', choices=('controls', 'normalization', 'additional72', 'additional108', 'table5', 'table5-60', 'table5-40'), default='controls')
    parser.add_argument('--interval', type=positive_seconds, default=2)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--no-clear', action='store_true', help='Append snapshots instead of refreshing terminal')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    # Old command now resumes the reduced plan; artifacts and run IDs stay intact.
    if args.campaign == 'table5-60':
        args.campaign = 'table5-40'
    if args.campaign in ('table5', 'table5-60', 'table5-40') and args.depth is not None:
        parser.error('Combined Table 5 campaigns have fixed depths; omit --depth')
    if args.depth == 2 and args.campaign != 'normalization':
        parser.error('Depth 2 is only available for normalization')
    if args.depth is None:
        args.depth = 6 if args.campaign in ('additional72', 'additional108') else 4
    if args.campaign in ('additional72', 'additional108') and args.depth != 6:
        parser.error('Combined campaigns use N6 controls')
    try:
        with live_screen(sys.stdout, enabled=not args.no_clear and not args.once) as render:
            while True:
                render(snapshot(args.root.resolve(), args.dataset, args.smoke, args.depth, args.campaign))
                if args.once:
                    return
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print('\nMonitor stopped. Training processes were not signaled.')


if __name__ == '__main__':
    main()

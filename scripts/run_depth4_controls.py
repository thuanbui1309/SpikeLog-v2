"""Run 36 N4 controls, at most --workers jobs within one dataset at a time."""
import argparse
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.depth4_controls import N4_RATIOS, depth4_control_plan, control_id
from src.utils.job_queue import run_jobs
from src.utils.n4_archive import archive_superseded
from src.utils.registry import get_status
from src.utils.run_lock import file_lock


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('workers must be >= 1')
    return value


def execute(job, smoke, dry_run=False, prepare=False):
    from scripts.run_variant import run_variant, DATASETS_DIR, ensure_embeddings
    ds, source, seed, strategy = job
    if prepare:
        from src.utils.common import load_config
        from src.utils.depth4_controls import configure_depth4_control
        from src.data.prepare import ensure_data
        config = load_config(str(ROOT / 'configs/base.yaml'),
                             str(ROOT / f'configs/variants/{source}.yaml'),
                             str(DATASETS_DIR / f'{ds}.yaml'))
        config = configure_depth4_control(config, seed, strategy, smoke=smoke)
        with file_lock(ROOT / 'results' / ds / '.prepare.lock'):
            ensure_data(config, str(ROOT), ds)
            ensure_embeddings(config, str(ROOT), ds)
        return
    run_variant(source, ds, DATASETS_DIR / f'{ds}.yaml',
                depth4_control=(seed, strategy), smoke=smoke, dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(N4_RATIOS))
    parser.add_argument('--workers', type=positive, default=2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--job', type=int, choices=range(9), help=argparse.SUPPRESS)
    parser.add_argument('--prepare', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = depth4_control_plan(args.dataset)
    if args.job is not None or args.prepare:
        if args.dataset is None:
            parser.error('internal worker requires --dataset')
        execute(plan[args.job or 0], args.smoke, prepare=args.prepare)
        return
    if args.dry_run:
        for job in plan:
            execute(job, args.smoke, dry_run=True)
        return

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    with file_lock(ROOT / 'results/.depth4-controls.lock', blocking=False):
        archive_superseded(ROOT, smoke=args.smoke)
        print(f'[N4] workers={args.workers}; dataset barrier enabled', flush=True)
        for ds in ([args.dataset] if args.dataset else N4_RATIOS):
            jobs = []
            for index, (_, _, seed, strategy) in enumerate(depth4_control_plan(ds)):
                vid = control_id(ds, seed, strategy, args.smoke)
                if get_status(str(ROOT), ds, vid) == 'completed':
                    print(f'[skip] {ds}/{vid} already completed', flush=True)
                    continue
                command = [sys.executable, '-u', str(Path(__file__).resolve()),
                           '--dataset', ds, '--job', str(index)]
                if args.smoke:
                    command.append('--smoke')
                jobs.append((f'{ds}/{vid}', command, ROOT / 'results' / ds / vid / 'launcher.log'))
            if not jobs:
                continue
            prep = [sys.executable, '-u', str(Path(__file__).resolve()), '--dataset', ds, '--prepare']
            if args.smoke:
                prep.append('--smoke')
            run_jobs([(f'{ds}/prepare', prep, ROOT / 'results' / ds / 'prepare-controls.log')], 1)
            run_jobs(jobs, args.workers)
            # Exit zero alone is not sufficient evidence of completion.
            for _, _, seed, strategy in depth4_control_plan(ds):
                vid = control_id(ds, seed, strategy, args.smoke)
                if get_status(str(ROOT), ds, vid) != 'completed':
                    raise RuntimeError(f'Dataset barrier: {ds}/{vid} is incomplete')
            print(f'[dataset complete] {ds}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[stopped] Resume with the same command; committed epochs are preserved.')
        sys.exit(130)

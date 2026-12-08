"""Run depth controls, N4/N6 normalization, or combined campaigns."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.depth4_controls import N4_RATIOS
from src.utils.control_campaign import campaign_plan, campaign_id, preflight_sources
from src.utils.normalization_controls import NORMALIZATION_SOURCES, configure_normalization
from src.utils.job_queue import run_jobs
from src.utils.n4_archive import archive_superseded
from src.utils.registry import get_status
from src.utils.run_lock import file_lock


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError('workers must be >= 1')
    return value


def execute(job, smoke, dry_run=False, prepare=False, depth=4):
    from scripts.run_variant import run_variant, DATASETS_DIR, ensure_embeddings
    ds, source, seed, strategy, *job_depth = job
    depth = job_depth[0] if job_depth else depth
    if prepare:
        from src.utils.common import load_config
        from src.utils.depth4_controls import configure_depth_control
        from src.data.prepare import ensure_data
        config = load_config(str(ROOT / 'configs/base.yaml'),
                             str(ROOT / f'configs/variants/{source}.yaml'),
                             str(DATASETS_DIR / f'{ds}.yaml'))
        if strategy in NORMALIZATION_SOURCES:
            config = configure_normalization(config, seed, strategy, ROOT, smoke=smoke,
                                             resolve_source=False, depth=depth)
        else:
            config = configure_depth_control(config, seed, strategy, smoke=smoke, depth=depth)
        with file_lock(ROOT / 'results' / ds / '.prepare.lock'):
            ensure_data(config, str(ROOT), ds)
            ensure_embeddings(config, str(ROOT), ds)
        return
    campaign_arg = ({'normalization_control': (seed, strategy, depth)} if strategy in NORMALIZATION_SOURCES
                    else {'depth_control': (depth, seed, strategy)})
    run_variant(source, ds, DATASETS_DIR / f'{ds}.yaml',
                **campaign_arg, smoke=smoke, dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(N4_RATIOS))
    parser.add_argument('--depth', type=int, choices=(2, 4, 6))
    parser.add_argument('--campaign', choices=('controls', 'normalization', 'additional72', 'additional108', 'table5', 'table5-60', 'table5-40'), default='controls')
    parser.add_argument('--workers', type=positive, help='Default: N4 controls=2, other campaigns=1')
    parser.add_argument('--wait-for-current', action='store_true',
                        help='Table5-40 only: wait for existing normalization queues to release their locks')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-sources', action='store_true', help='Validate pending source checkpoints without running jobs')
    parser.add_argument('--job', type=int, choices=range(27), help=argparse.SUPPRESS)
    parser.add_argument('--prepare', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Old command now resumes the reduced plan; artifacts and run IDs stay intact.
    if args.campaign == 'table5-60':
        args.campaign = 'table5-40'
    if args.campaign in ('table5', 'table5-60', 'table5-40') and args.depth is not None:
        parser.error('Combined Table 5 campaigns have fixed depths; omit --depth')
    if args.depth == 2 and args.campaign != 'normalization':
        parser.error('Depth 2 is only available for normalization seeds 1234/2026')
    if args.wait_for_current and (args.campaign != 'table5-40' or args.dry_run or
                                 args.check_sources or args.job is not None or args.prepare):
        parser.error('--wait-for-current requires the table5-40 launcher')
    if args.check_sources and (args.dry_run or args.job is not None or args.prepare):
        parser.error('--check-sources cannot be combined with dry-run/internal worker options')
    if args.depth is None:
        args.depth = 6 if args.campaign in ('additional72', 'additional108') else 4
    if args.campaign in ('additional72', 'additional108') and args.depth != 6:
        parser.error('Combined campaigns use N6 controls')
    if args.workers is None:
        args.workers = 2 if args.campaign == 'controls' and args.depth == 4 else 1
    plan = campaign_plan(args.dataset, args.depth, args.campaign)
    if args.job is not None or args.prepare:
        if args.dataset is None:
            parser.error('internal worker requires --dataset')
        if args.job is not None and args.job >= len(plan):
            parser.error('job outside campaign')
        execute(plan[args.job or 0], args.smoke, prepare=args.prepare, depth=args.depth)
        return
    if args.dry_run:
        for job in plan:
            execute(job, args.smoke, dry_run=True, depth=args.depth)
        return

    if args.check_sources:
        checked = preflight_sources(ROOT, plan, args.smoke, collect_errors=True)
        print(f'[sources OK] {len(checked)} sources for pending jobs; no jobs launched')
        return

    def interrupted(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    if args.wait_for_current:
        preflight_sources(ROOT, plan, args.smoke, collect_errors=True)
        print('[waiting] Existing normalization queues finish first; no workers launched while waiting.', flush=True)
    with ExitStack() as locks:
        campaigns = ([f'depth{args.depth}-controls'] if args.campaign == 'controls' else
                     [f'normalization-n{args.depth}'] if args.campaign == 'normalization' else
                     ['normalization-n4', 'normalization-n6'] if args.campaign == 'table5' else
                     ['normalization-n2', 'normalization-n4'] if args.campaign == 'table5-40' else
                     ['depth6-controls', 'normalization-n4'] +
                     (['normalization-n6'] if args.campaign == 'additional108' else []))
        for name in sorted(campaigns):
            locks.enter_context(file_lock(ROOT / f'results/.{name}.lock', blocking=args.wait_for_current))
        # N6 sources in additional108 are produced by the first phase.
        external = [job for job in plan if job[4] == 4] if args.campaign == 'additional108' else plan
        preflight_sources(ROOT, external, args.smoke, collect_errors=args.campaign in ('table5', 'table5-60', 'table5-40'))
        if args.campaign == 'controls' and args.depth == 4:
            archive_superseded(ROOT, smoke=args.smoke)
        label = f'N{args.depth}' if args.campaign == 'controls' else args.campaign
        print(f'[{label}] workers={args.workers}; dataset barrier enabled', flush=True)
        for ds in ([args.dataset] if args.dataset else N4_RATIOS):
            dataset_plan = campaign_plan(ds, args.depth, args.campaign)
            indexed = list(enumerate(dataset_plan))
            phases = [indexed[:9], indexed[9:]] if args.campaign == 'additional108' else [indexed]
            prepared = False
            for phase in phases:
                # This executes only after the preceding phase's completion barrier.
                preflight_sources(ROOT, [job for _, job in phase], args.smoke)
                jobs = []
                for index, (_, _, seed, strategy, job_depth) in phase:
                    vid = campaign_id(ds, seed, strategy, args.smoke, job_depth)
                    if get_status(str(ROOT), ds, vid) == 'completed':
                        print(f'[skip] {ds}/{vid} already completed', flush=True)
                        continue
                    command = [sys.executable, '-u', str(Path(__file__).resolve()),
                               '--campaign', args.campaign, '--dataset', ds, '--job', str(index)]
                    if args.campaign not in ('table5', 'table5-60', 'table5-40'):
                        command.extend(['--depth', str(args.depth)])
                    if args.smoke:
                        command.append('--smoke')
                    jobs.append((f'{ds}/{vid}', command, ROOT / 'results' / ds / vid / 'launcher.log'))
                if jobs and not prepared:
                    prep = [sys.executable, '-u', str(Path(__file__).resolve()), '--campaign', args.campaign,
                            '--dataset', ds, '--prepare']
                    if args.campaign not in ('table5', 'table5-60', 'table5-40'):
                        prep.extend(['--depth', str(args.depth)])
                    if args.smoke:
                        prep.append('--smoke')
                    prep_log = ('prepare-controls.log' if args.depth == 4 else 'prepare-controls-n6.log')
                    if args.campaign != 'controls':
                        prep_log = f'prepare-{args.campaign}.log'
                    run_jobs([(f'{ds}/prepare', prep, ROOT / 'results' / ds / prep_log)], 1)
                    prepared = True
                if jobs:
                    run_jobs(jobs, args.workers)
                # Exit zero alone is insufficient; dependencies need completed status.
                for _, (_, _, seed, strategy, job_depth) in phase:
                    vid = campaign_id(ds, seed, strategy, args.smoke, job_depth)
                    if get_status(str(ROOT), ds, vid) != 'completed':
                        raise RuntimeError(f'Dataset barrier (phase completion): {ds}/{vid} is incomplete')
            print(f'[dataset complete] {ds}', flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[stopped] Resume with the same command; committed epochs are preserved.')
        sys.exit(130)

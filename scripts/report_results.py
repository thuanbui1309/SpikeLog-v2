"""Print all saved results plus N4 pending jobs, without training or writing artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.depth4_controls import N4_RATIOS, control_id, depth4_control_plan
from src.utils.n4_archive import is_obsolete
from src.utils.result_report import METRICS, number, print_record, read_json, record


def n4_summary(rows, dataset, smoke):
    indexed = {r['id']: r for r in rows}
    prefix = 'smoke_' if smoke else ''
    groups = [(name, [control_id(dataset, seed, strategy, smoke) for seed in (42, 1234, 2026)])
              for name, strategy in [('S2 original recipe (BSPN)', 'none'), ('Random (S3 recipe)', 'random'), ('S1 original recipe (LayerNorm)', 'layernorm')]]
    groups += [(f'L1 KR={ratio:.2f}',
                [f'{prefix}rev_n4_seed{s}_kr{round(ratio * 100):03d}_bs64' for s in (42, 1234, 2026)])
               for ratio in (.5, .6, .7, .9)]
    print(f'\nN4 SUMMARY {dataset}: percentages, sample SD; only full 3-seed groups receive means')
    print('Strategy | seeds 42/1234/2026 F1 | mean P | mean R | mean Spec | mean F1 | F1 SD')
    for label, ids in groups:
        samples = [indexed.get(vid) for vid in ids]
        valid = [r and r['valid'] and r['state'] in ('completed', 'RESULT_ONLY') for r in samples]
        f1s = [number(r['metrics']['f1'], 100) if ok else 'NA' for r, ok in zip(samples, valid)]
        stats = 'INCOMPLETE'
        if all(valid):
            means = [statistics.mean(r['metrics'][k] for r in samples) for k in METRICS]
            stats = ' | '.join(number(v, 100) for v in means)
            stats += ' | ' + number(statistics.stdev(r['metrics']['f1'] for r in samples), 100)
        print(f'{label} | {" / ".join(f1s)} | {stats}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(N4_RATIOS))
    parser.add_argument('--scope', choices=('all', 'n4'), default='all')
    parser.add_argument('--smoke', action='store_true', help='Report smoke only, never mixed with full runs')
    parser.add_argument('--root', type=Path, default=ROOT, help='Read another checkout/results root')
    args = parser.parse_args()
    root, warnings = args.root.resolve(), []
    print(f'SpikeLog results snapshot {datetime.now(timezone.utc).isoformat()} root={root}')
    print('SMOKE ONLY - technical metrics' if args.smoke else 'FULL RUNS ONLY - smoke excluded')
    print('Legacy test-label threshold selection retained; exploratory results. Missing metrics = NA.')
    print('ACTIVE uses process lock. Old runners have no lock: interrupted/legacy active is ambiguous.')
    print('Epoch log may lead committed checkpoint by one epoch; timing under concurrency is contended.')
    print('Profiling covers last invocation only; epoch-time sum excludes replayed work and prediction.')
    for ds in ([args.dataset] if args.dataset else N4_RATIOS):
        folder = root / 'results' / ds
        registry = read_json(folder / 'registry.json', warnings).get('experiments', {})
        planned = {control_id(ds, seed, strategy, args.smoke)
                   for _, _, seed, strategy in depth4_control_plan(ds)}
        found = set(registry) | ({p.name for p in folder.iterdir() if p.is_dir()} if folder.exists() else set())
        hidden = sorted(vid for vid in found if is_obsolete(vid))
        if hidden:
            print(f'{ds}: excluded {len(hidden)} superseded N4 S3-recipe controls; launcher archives them.')
        ids = {vid for vid in found if vid.startswith('smoke_') == args.smoke and not is_obsolete(vid)}
        if args.scope == 'n4':
            ids = {vid for vid in ids if vid.removeprefix('smoke_').startswith(('ctrl_n4_', 'rev_n4_'))}
        rows = [record(root, ds, vid, registry, warnings) for vid in sorted(ids | planned)]
        print(f'\n=== {ds.upper()} ===')
        print('N4 controls:', dict(Counter(r['state'] for r in rows if r['id'] in planned)))
        for row in rows:
            print_record(row)
        n4_summary(rows, ds, args.smoke)
    if args.scope == 'all' and not args.smoke:
        path = root / 'reproduction/historical-seed42.json'
        snapshot = read_json(path, warnings)
        print(f'\nHISTORICAL SNAPSHOT (separate provenance, not additional new runs): {path}')
        for note in snapshot.get('limitations', []):
            print(note)
        for run in snapshot.get('runs', []):
            if args.dataset and run['dataset'] != args.dataset:
                continue
            print(f"{run['dataset']}/{run['variant']} N={run['depth']} seed={run['training_seed']} "
                  f"KR={run.get('keep_ratio')} " + ' '.join(
                      f'{k}={number(run["metrics"].get(k), 100)}%' for k in METRICS))
            print('  ' + ' '.join(f'{k}={run["metrics"].get(k, "NA")}'
                                  for k in ('TP', 'FP', 'TN', 'FN', 'threshold')))
    for warning in warnings:
        print('WARNING:', warning)
    if warnings:
        print('Snapshot contains read errors/conflicts; rerun after writers settle before analysis.')


if __name__ == '__main__':
    main()

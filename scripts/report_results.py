"""Print all saved results plus N4/N6 pending jobs, without training or writing artifacts."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.depth4_controls import N4_RATIOS, control_id, control_plan
from src.utils.n4_archive import is_obsolete
from src.utils.normalization_controls import NORMALIZATION_SOURCES, normalization_id, normalization_plan
from src.utils.result_report import METRICS, number, print_record, read_json, record


def control_summary(rows, dataset, smoke, depth=4):
    prefix = 'smoke_' if smoke else ''
    groups = [(name, [control_id(dataset, seed, strategy, smoke, depth) for seed in (42, 1234, 2026)])
              for name, strategy in [('S2 original recipe (BSPN)', 'none'), ('Random (S3 recipe)', 'random'), ('S1 original recipe (LayerNorm)', 'layernorm')]]
    groups += [(f'L1 KR={ratio:.2f}',
                [f'{prefix}rev_n{depth}_seed{s}_kr{round(ratio * 100):03d}_bs64' for s in (42, 1234, 2026)])
               for ratio in (.5, .6, .7, .9)]
    print_summary(rows, f'N{depth} SUMMARY {dataset}', groups)


def normalization_result_id(dataset, seed, strategy, smoke, depth):
    if depth == 2:
        prefix = 'smoke_' if smoke else ''
        if seed == 42:
            return prefix + ('s2_spikelog_bspn' if strategy == 'direct' else NORMALIZATION_SOURCES[strategy])
        if strategy == 'direct':
            return prefix + f'rev_bspn_n2_seed{seed}_noprune_bs64'
    if strategy == 'direct':
        return control_id(dataset, seed, 'none', smoke, depth=depth)
    return normalization_id(seed, strategy, smoke, depth)


def normalization_summary(rows, dataset, smoke, depth=4, include_distill=True):
    groups = [(name, [normalization_result_id(dataset, seed, strategy, smoke, depth) for seed in (42, 1234, 2026)])
              for name, strategy in [('Post-training conversion', 'posttraining'),
                                     ('Fine-tuned conversion', 'finetune'),
                                     ('BSPN + distillation', 'distill')]
              if include_distill or strategy != 'distill']
    groups.append((f'Direct BSPN (existing S2 N{depth})',
                   [normalization_result_id(dataset, seed, 'direct', smoke, depth) for seed in (42, 1234, 2026)]))
    print_summary(rows, f'TABLE 5 N{depth} {dataset}', groups)


def print_summary(rows, title, groups):
    indexed = {r['id']: r for r in rows}
    print(f'\n{title}: percentages, sample SD; only full 3-seed groups receive means')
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
    parser.add_argument('--scope', choices=('all', 'n4', 'n6', 'normalization', 'normalization6', 'additional72', 'additional108', 'table5', 'table5-60', 'table5-40', 'normalization2'), default='all')
    parser.add_argument('--smoke', action='store_true', help='Report smoke only, never mixed with full runs')
    parser.add_argument('--root', type=Path, default=ROOT, help='Read another checkout/results root')
    args = parser.parse_args()
    if args.scope == 'table5-60':
        args.scope = 'table5-40'
    include_distill = args.scope != 'table5-40'
    root, warnings = args.root.resolve(), []
    depths = ((4, 6) if args.scope == 'all' else (6,) if args.scope in ('additional72', 'additional108')
              else () if args.scope in ('normalization', 'normalization6', 'normalization2', 'table5', 'table5-40') else (int(args.scope[1:]),))
    norm_depths = ((4, 2) if args.scope == 'table5-40' else (2,) if args.scope == 'normalization2' else
                   (2, 4, 6) if args.scope == 'all' else
                   (4, 6) if args.scope in ('additional108', 'table5') else
                   (4,) if args.scope in ('normalization', 'additional72') else
                   (6,) if args.scope == 'normalization6' else ())
    print(f'SpikeLog results snapshot {datetime.now(timezone.utc).isoformat()} root={root}')
    print('SMOKE ONLY - technical metrics' if args.smoke else 'FULL RUNS ONLY - smoke excluded')
    print('Legacy test-label threshold selection retained; exploratory results. Missing metrics = NA.')
    print('ACTIVE uses process lock. Old runners have no lock: interrupted/legacy active is ambiguous.')
    if not include_distill:
        print('Active scope: 40 conversion/fine-tune jobs; distillation artifacts retained outside this report.')
    print('Epoch log may lead committed checkpoint by one epoch; timing under concurrency is contended.')
    print('Profiling covers last invocation only; epoch-time sum excludes replayed work and prediction.')
    for ds in ([args.dataset] if args.dataset else N4_RATIOS):
        folder = root / 'results' / ds
        registry = read_json(folder / 'registry.json', warnings).get('experiments', {})
        plans = {depth: {control_id(ds, seed, strategy, args.smoke, depth)
                         for _, _, seed, strategy in control_plan(ds, depth)} for depth in depths}
        for norm_depth in norm_depths:
            plans[f'normalization{norm_depth}'] = {normalization_id(seed, strategy, args.smoke, norm_depth)
                                                  for _, _, seed, strategy in normalization_plan(ds)
                                                  if (norm_depth != 2 or seed != 42) and
                                                  (include_distill or strategy != 'distill')}
        planned = set().union(*plans.values())
        supporting = {normalization_result_id(ds, seed, 'direct', args.smoke, n)
                      for n in norm_depths for seed in (42, 1234, 2026)}
        if 2 in norm_depths:
            supporting.update(normalization_result_id(ds, 42, strategy, args.smoke, 2)
                              for strategy in NORMALIZATION_SOURCES if include_distill or strategy != 'distill')
            print(f'{ds}: N2 seed42 uses historical variant IDs; seed provenance is historical, not newly verified. Missing artifacts remain NA.')
        found = set(registry) | ({p.name for p in folder.iterdir() if p.is_dir()} if folder.exists() else set())
        hidden = sorted(vid for vid in found if is_obsolete(vid))
        if hidden:
            print(f'{ds}: excluded {len(hidden)} superseded N4 S3-recipe controls; launcher archives them.')
        ids = {vid for vid in found if vid.startswith('smoke_') == args.smoke and not is_obsolete(vid)}
        if args.scope in ('n4', 'n6'):
            ids = {vid for vid in ids if vid.removeprefix('smoke_').startswith(
                (f'ctrl_{args.scope}_', f'rev_{args.scope}_'))}
        elif args.scope in ('normalization', 'normalization6', 'additional72', 'additional108', 'table5', 'table5-60', 'table5-40', 'normalization2'):
            ids = {vid for vid in ids if vid in planned | supporting or (
                args.scope in ('additional72', 'additional108') and vid.removeprefix('smoke_').startswith('rev_n6_'))}
        rows = [record(root, ds, vid, registry, warnings) for vid in sorted(ids | planned | supporting)]
        print(f'\n=== {ds.upper()} ===')
        for depth, plan in plans.items():
            label = (f'Normalization N{depth[-1]} new jobs' if isinstance(depth, str) else f'N{depth} controls')
            print(label + ':', dict(Counter(r['state'] for r in rows if r['id'] in plan)))
        for row in rows:
            print_record(row)
        for depth in depths:
            control_summary(rows, ds, args.smoke, depth)
        for norm_depth in norm_depths:
            normalization_summary(rows, ds, args.smoke, norm_depth, include_distill)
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

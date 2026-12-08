"""Depth-explicit job plans for controls and combined normalization campaigns."""
from src.utils.depth4_controls import N4_RATIOS, control_id, control_plan
from src.utils.normalization_controls import (
    NORMALIZATION_SOURCES, normalization_id, normalization_plan, source_checkpoint,
)
from src.utils.registry import get_status


def campaign_plan(dataset=None, depth=4, campaign='controls'):
    """Return (dataset, source, seed, strategy, model_depth) for every job."""
    if depth not in (2, 4, 6):
        raise ValueError('Campaign depth must be 2, 4 or 6')
    if campaign == 'controls':
        return [(*job, depth) for job in control_plan(dataset, depth)]
    if campaign == 'normalization':
        return [(*job, depth) for job in normalization_plan(dataset) if depth != 2 or job[2] != 42]
    if campaign in ('table5-40', 'table5-60'):
        datasets = (dataset,) if dataset else N4_RATIOS
        return [job for ds in datasets for n in (4, 2)
                for job in campaign_plan(ds, n, 'normalization') if job[3] != 'distill']
    if campaign == 'table5':
        datasets = (dataset,) if dataset else N4_RATIOS
        return [(*job, n) for ds in datasets for n in (4, 6) for job in normalization_plan(ds)]
    if campaign not in ('additional72', 'additional108') or depth != 6:
        raise ValueError('Combined campaigns require depth 6 controls')
    datasets = (dataset,) if dataset else N4_RATIOS
    return [job for ds in datasets for job in (
        [(*j, 6) for j in control_plan(ds, 6)] +
        [(*j, n) for n in ((4, 6) if campaign == 'additional108' else (4,))
         for j in normalization_plan(ds)])]


def campaign_id(dataset, seed, strategy, smoke=False, depth=4):
    if strategy in NORMALIZATION_SOURCES:
        return normalization_id(seed, strategy, smoke, depth)
    return control_id(dataset, seed, strategy, smoke, depth)


def preflight_sources(root, plan, smoke=False, collect_errors=False):
    checked, errors = set(), []
    for ds, _, seed, strategy, depth in plan:
        key = (ds, seed, depth)
        if strategy not in NORMALIZATION_SOURCES or key in checked:
            continue
        if get_status(str(root), ds, normalization_id(seed, strategy, smoke, depth)) == 'completed':
            continue
        try:
            source_checkpoint(root, ds, seed, smoke, depth)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if not collect_errors:
                raise
            errors.append(f'{ds}/S1 N{depth} seed{seed}: {exc}')
        checked.add(key)
    if errors:
        raise ValueError('Source checkpoint preflight failed; no jobs launched:\n' + '\n'.join(errors))
    return checked

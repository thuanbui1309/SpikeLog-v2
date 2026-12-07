"""N4/N6 S1/S2 extensions retain their original recipes; random retains S3."""
from copy import deepcopy

from src.utils.revision import SEEDS, configure_revision, configure_smoke_data

N4_RATIOS = {'spirit': 0.70, 'bgl': 0.70, 'thunderbird': 0.70, 'hdfs': 0.60}
N6_RATIOS = dict(N4_RATIOS, thunderbird=0.90)
N4_STRATEGIES = ('none', 'random', 'layernorm')


def control_ratios(depth=4):
    if depth not in (4, 6):
        raise ValueError('Controls support only depth 4 or 6')
    return N4_RATIOS if depth == 4 else N6_RATIOS


def control_source(dataset, strategy, depth=4):
    return {'none': 's2_spikelog_bspn', 'layernorm': 's1_spikelog_sdsa',
            'random': f's3_kr{round(control_ratios(depth)[dataset] * 100):03d}'}[strategy]


def control_plan(dataset=None, depth=4):
    ratios = control_ratios(depth)
    if dataset is not None and dataset not in ratios:
        raise ValueError(f'Unknown N{depth} control dataset: {dataset}')
    datasets = (dataset,) if dataset else tuple(ratios)
    return [(ds, control_source(ds, strategy, depth), seed, strategy)
            for ds in datasets for strategy in N4_STRATEGIES for seed in SEEDS]


def depth4_control_plan(dataset=None):
    return control_plan(dataset, depth=4)


def control_id(dataset, seed, strategy, smoke=False, depth=4):
    family = {'none': 's2', 'layernorm': 's1',
              'random': f'random_kr{round(control_ratios(depth)[dataset] * 100):03d}'}[strategy]
    return ('smoke_' if smoke else '') + f'ctrl_n{depth}_{family}_seed{seed}_bs64'


def configure_depth4_control(config, seed, strategy, smoke=False):
    return configure_depth_control(config, seed, strategy, smoke=smoke, depth=4)


def configure_depth_control(config, seed, strategy, smoke=False, depth=4):
    ratios = control_ratios(depth)
    dataset = config['dataset']['name']
    if dataset not in ratios or seed not in SEEDS or strategy not in N4_STRATEGIES:
        raise ValueError(f'N{depth} controls require an approved dataset, seed and strategy')
    ratio = ratios[dataset]
    source = control_source(dataset, strategy, depth)
    random = strategy == 'random'
    if (config['variant']['id'] != source
            or config['model']['architecture'] != ('spikelog_sdsa_pruned' if random else 'spikelog_sdsa')
            or config['model']['norm'] != ('layernorm' if strategy == 'layernorm' else 'bspn')
            or (random and config['model'].get('keep_ratio') != ratio)):
        raise ValueError(f'N{depth} {strategy} requires its original source: {source}')
    if random:
        # Keep config/ID/metadata identical so existing random jobs skip/resume.
        config = configure_revision(config, depth, seed, smoke=smoke)
        config['model'].update(pruning_strategy='random', pruning_seed=seed)
    else:
        config = deepcopy(config)
        config['model']['layers'] = depth
        config['seed'] = seed
        config['training'].update(seed=seed, batch_size=64, gradient_telemetry=True)
        config['experiment'] = {'kind': 'revision', 'threshold_protocol': 'legacy_test_optimized'}
        if smoke:
            configure_smoke_data(config)
            config['training'].update(max_epoch=2, max_batches=2, batch_size=8, num_workers=0)
            config.setdefault('detection', {})['max_samples'] = 16
            config['data']['n_comparisons'] = 2
    run_id = control_id(dataset, seed, strategy, smoke, depth)
    config['variant'].update(id=run_id, name=run_id)
    config['experiment'].update(
        kind='smoke' if smoke else f'depth{depth}_controls', control_strategy=strategy,
        training_recipe='matched_s3' if random else f'original_{"s1" if strategy == "layernorm" else "s2"}',
        source_variant=source, exploratory=True,
    )
    return config

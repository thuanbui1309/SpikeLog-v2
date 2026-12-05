"""N4 S1/S2 extensions retain their original recipes; random retains S3."""
from copy import deepcopy

from src.utils.revision import SEEDS, configure_revision, configure_smoke_data

N4_RATIOS = {'spirit': 0.70, 'bgl': 0.70, 'thunderbird': 0.70, 'hdfs': 0.60}
N4_STRATEGIES = ('none', 'random', 'layernorm')


def control_source(dataset, strategy):
    return {'none': 's2_spikelog_bspn', 'layernorm': 's1_spikelog_sdsa',
            'random': f's3_kr{round(N4_RATIOS[dataset] * 100):03d}'}[strategy]


def depth4_control_plan(dataset=None):
    if dataset is not None and dataset not in N4_RATIOS:
        raise ValueError(f'Unknown N4 control dataset: {dataset}')
    datasets = (dataset,) if dataset else tuple(N4_RATIOS)
    return [(ds, control_source(ds, strategy), seed, strategy)
            for ds in datasets for strategy in N4_STRATEGIES for seed in SEEDS]


def control_id(dataset, seed, strategy, smoke=False):
    family = {'none': 's2', 'layernorm': 's1',
              'random': f'random_kr{round(N4_RATIOS[dataset] * 100):03d}'}[strategy]
    return ('smoke_' if smoke else '') + f'ctrl_n4_{family}_seed{seed}_bs64'


def configure_depth4_control(config, seed, strategy, smoke=False):
    dataset = config['dataset']['name']
    if dataset not in N4_RATIOS or seed not in SEEDS or strategy not in N4_STRATEGIES:
        raise ValueError('N4 controls require an approved dataset, seed and strategy')
    ratio = N4_RATIOS[dataset]
    source = control_source(dataset, strategy)
    random = strategy == 'random'
    if (config['variant']['id'] != source
            or config['model']['architecture'] != ('spikelog_sdsa_pruned' if random else 'spikelog_sdsa')
            or config['model']['norm'] != ('layernorm' if strategy == 'layernorm' else 'bspn')
            or (random and config['model'].get('keep_ratio') != ratio)):
        raise ValueError(f'N4 {strategy} requires its original source: {source}')
    if random:
        # Keep config/ID/metadata identical so existing random jobs skip/resume.
        config = configure_revision(config, 4, seed, smoke=smoke)
        config['model'].update(pruning_strategy='random', pruning_seed=seed)
    else:
        config = deepcopy(config)
        config['model']['layers'] = 4
        config['seed'] = seed
        config['training'].update(seed=seed, batch_size=64, gradient_telemetry=True)
        config['experiment'] = {'kind': 'revision', 'threshold_protocol': 'legacy_test_optimized'}
        if smoke:
            configure_smoke_data(config)
            config['training'].update(max_epoch=2, max_batches=2, batch_size=8, num_workers=0)
            config.setdefault('detection', {})['max_samples'] = 16
            config['data']['n_comparisons'] = 2
    run_id = control_id(dataset, seed, strategy, smoke)
    config['variant'].update(id=run_id, name=run_id)
    config['experiment'].update(
        kind='smoke' if smoke else 'depth4_controls', control_strategy=strategy,
        training_recipe='matched_s3' if random else f'original_{"s1" if strategy == "layernorm" else "s2"}',
        source_variant=source, exploratory=True,
    )
    return config

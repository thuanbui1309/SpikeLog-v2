"""Approved N4 controls, with a common training recipe and Spirit first."""
from src.utils.revision import SEEDS, configure_revision

N4_RATIOS = {'spirit': 0.70, 'bgl': 0.70, 'thunderbird': 0.70, 'hdfs': 0.60}
N4_STRATEGIES = ('none', 'random', 'layernorm')


def depth4_control_plan(dataset=None):
    if dataset is not None and dataset not in N4_RATIOS:
        raise ValueError(f'Unknown N4 control dataset: {dataset}')
    datasets = (dataset,) if dataset else tuple(N4_RATIOS)
    return [(ds, f's3_kr{round(N4_RATIOS[ds] * 100):03d}', seed, strategy)
            for ds in datasets for strategy in N4_STRATEGIES for seed in SEEDS]


def control_id(dataset, seed, strategy, smoke=False):
    family = {'none': 'bspn_noprune', 'layernorm': 'ln_noprune',
              'random': f'random_kr{round(N4_RATIOS[dataset] * 100):03d}'}[strategy]
    return ('smoke_' if smoke else '') + f'ctrl_n4_{family}_seed{seed}_bs64'


def configure_depth4_control(config, seed, strategy, smoke=False):
    dataset = config['dataset']['name']
    if dataset not in N4_RATIOS or seed not in SEEDS or strategy not in N4_STRATEGIES:
        raise ValueError('N4 controls require an approved dataset, seed and strategy')
    ratio = N4_RATIOS[dataset]
    source = f's3_kr{round(ratio * 100):03d}'
    if (config['variant']['id'] != source
            or config['model']['architecture'] != 'spikelog_sdsa_pruned'
            or config['model']['norm'] != 'bspn'
            or config['model']['keep_ratio'] != ratio):
        raise ValueError('N4 controls must inherit the matched L1 source recipe')
    config = configure_revision(config, 4, seed, smoke=smoke)
    model = config['model']
    if strategy == 'random':
        model.update(pruning_strategy='random', pruning_seed=seed)
    else:
        model.update(architecture='spikelog_sdsa', prune_after_layers=[])
        model.pop('keep_ratio', None)
        if strategy == 'layernorm':
            model.update(norm='layernorm', bias=True)
    run_id = control_id(dataset, seed, strategy, smoke)
    config['variant'].update(id=run_id, name=run_id)
    config['experiment'].update(
        kind='smoke' if smoke else 'depth4_controls', control_strategy=strategy,
        training_recipe='matched_s3', source_variant=source, exploratory=True,
    )
    return config

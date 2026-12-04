"""Fixed three-run Spirit pilot, separate from the revision campaign."""
from src.utils.revision import configure_revision

PILOT_SEEDS = (42, 1234, 2026)


def configure_context_pilot(config, seed, smoke=False):
    model = config['model']
    if (config['dataset']['name'] != 'spirit' or seed not in PILOT_SEEDS
            or config['variant']['id'] != 's3_kr050'
            or model['architecture'] != 'spikelog_sdsa_pruned'
            or model['norm'] != 'bspn' or model['keep_ratio'] != 0.5):
        raise ValueError('Context pilot requires Spirit s3_kr050 and seed 42/1234/2026')
    config = configure_revision(config, 2, seed, smoke=smoke)
    config['model']['pruning_strategy'] = 'context_l1'
    run_id = f'pilot_context_l1_n2_seed{seed}_kr050_bs64'
    if smoke:
        run_id = 'smoke_' + run_id
    config['variant'].update(id=run_id, name=run_id)
    config['experiment'].update(
        kind='smoke' if smoke else 'context_l1_pilot',
        pruning_strategy='context_l1', exploratory=True,
    )
    return config

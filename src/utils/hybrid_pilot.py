"""Three-run hybrid pilot with the unchanged contextual pilot training recipe."""
from src.utils.context_pilot import configure_context_pilot


def configure_hybrid_pilot(config, seed, smoke=False):
    config = configure_context_pilot(config, seed, smoke=smoke)
    config['model'].update(pruning_strategy='hybrid_context_random', pruning_seed=seed)
    run_id = f'pilot_hybrid_context_random_n2_seed{seed}_kr050_bs64'
    if smoke:
        run_id = 'smoke_' + run_id
    config['variant'].update(id=run_id, name=run_id)
    config['experiment'].update(
        kind='smoke' if smoke else 'hybrid_context_random_pilot',
        pruning_strategy='hybrid_context_random', context_fraction=0.5,
    )
    return config

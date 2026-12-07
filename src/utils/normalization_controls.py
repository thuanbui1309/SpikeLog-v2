"""N2/N4/N6 Table 5 extension, using exact completed S1 sources as dependencies."""
import json
from copy import deepcopy
from pathlib import Path

from src.data.logadempirical import digest
from src.utils.common import load_config
from src.utils.depth4_controls import N4_RATIOS, configure_depth_control, control_id
from src.utils.registry import get_status
from src.utils.revision import SEEDS, configure_revision, configure_smoke_data
from src.utils.run_lock import is_locked

NORMALIZATION_SOURCES = {
    'posttraining': 'abl_posttraining',
    'finetune': 'abl_finetune_tdbn',
    'distill': 'abl_kd_bspn',
}


def normalization_id(seed, strategy, smoke=False, depth=4):
    if strategy not in NORMALIZATION_SOURCES or seed not in SEEDS or depth not in (2, 4, 6):
        raise ValueError('Normalization controls require an approved strategy, seed and depth (2, 4 or 6)')
    return ('smoke_' if smoke else '') + f'abl_n{depth}_{strategy}_seed{seed}_bs64'


def normalization_source_id(dataset, seed, smoke=False, depth=4):
    """Use historical N2 revision S1 or the original-recipe N4/N6 S1 controls."""
    if dataset not in N4_RATIOS or seed not in SEEDS or depth not in (2, 4, 6):
        raise ValueError('Normalization sources require an approved dataset, seed and depth')
    if depth == 2:
        return ('smoke_' if smoke else '') + f'rev_ln_n2_seed{seed}_bs64'
    return control_id(dataset, seed, 'layernorm', smoke, depth=depth)


def normalization_plan(dataset=None):
    if dataset is not None and dataset not in N4_RATIOS:
        raise ValueError(f'Unknown normalization dataset: {dataset}')
    return [(ds, source, seed, strategy)
            for ds in ((dataset,) if dataset else N4_RATIOS)
            for strategy, source in NORMALIZATION_SOURCES.items() for seed in SEEDS]


def source_checkpoint(root, dataset, seed, smoke=False, depth=4):
    """Fail before dispatch for missing/wrong teachers; never create teachers here."""
    root = Path(root)
    vid = normalization_source_id(dataset, seed, smoke, depth)
    folder = root / 'results' / dataset / vid
    if is_locked(folder / '.run.lock') or get_status(str(root), dataset, vid) != 'completed':
        raise ValueError(f'Source S1 must be completed and unlocked: {dataset}/{vid}')
    manifest = json.loads((folder / 'manifest.json').read_text())
    cfg = manifest['config']
    base = load_config(str(root / 'configs/base.yaml'),
                       str(root / 'configs/variants/s1_spikelog_sdsa.yaml'),
                       str(root / f'configs/datasets/{dataset}.yaml'))
    expected = (configure_revision(base, 2, seed, smoke=smoke) if depth == 2 else
                configure_depth_control(base, seed, 'layernorm', smoke=smoke, depth=depth))
    for key in ('model', 'training', 'data', 'dataset', 'seed', 'variant'):
        if cfg.get(key) != expected[key]:
            raise ValueError(f'Source S1 {vid}: incompatible {key}')
    # A matching model alone is insufficient if data or embeddings were replaced.
    data = root / cfg['data']['output_dir'] / dataset
    for name in ('train_normal.pkl', 'train_anomaly.pkl', 'test.pkl', 'event_vectors.npy'):
        recorded = manifest.get('data_files', {}).get(name, {}).get('sha256')
        current = digest(data / name)
        if recorded != current:
            raise ValueError(f'Source S1 {vid}: data hash mismatch for {name}')
    checkpoint_hash = digest(folder / 'best_model.pth')
    return {'variant_id': vid, 'sha256': checkpoint_hash, 'config': cfg}


def configure_normalization(config, seed, strategy, root, smoke=False, resolve_source=True, depth=4):
    dataset = config['dataset']['name']
    if (dataset not in N4_RATIOS or seed not in SEEDS or
            strategy not in NORMALIZATION_SOURCES or depth not in (2, 4, 6)):
        raise ValueError('Normalization controls require an approved dataset, seed and strategy')
    source = NORMALIZATION_SOURCES[strategy]
    if config['variant']['id'] != source or config['model']['architecture'] != 'spikelog_sdsa':
        raise ValueError(f'{strategy} requires its original source: {source}')
    config = deepcopy(config)
    config['model']['layers'] = depth
    config['seed'] = seed
    config['training'].update(seed=seed, batch_size=64)
    vid = normalization_id(seed, strategy, smoke, depth)
    config['variant'].update(id=vid, name=vid)
    config['experiment'] = {'kind': 'smoke' if smoke else f'normalization_n{depth}',
                            'threshold_protocol': 'legacy_test_optimized',
                            'source_variant': source, 'exploratory': True,
                            'normalization_strategy': strategy}
    dependency = normalization_source_id(dataset, seed, smoke, depth)
    if strategy == 'distill':
        config['distillation']['teacher_variant'] = dependency
    else:
        config['conversion']['source_variant'] = dependency
    if smoke:
        configure_smoke_data(config)
        config['training'].update(max_epoch=2, max_batches=2, batch_size=8, num_workers=0)
        config.setdefault('detection', {})['max_samples'] = 16
        config['data']['n_comparisons'] = 2
        if 'conversion' in config:
            config['conversion']['calibration_batches'] = 2
    if resolve_source:
        config['source_checkpoint'] = source_checkpoint(root, dataset, seed, smoke, depth)
    return config

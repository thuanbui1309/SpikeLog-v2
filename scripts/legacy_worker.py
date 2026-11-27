"""Fresh-process adapter. Training and prediction are imported only from frozen source."""
import importlib.metadata
import json
import logging
import pickle
import platform
import sys
from pathlib import Path


def main():
    attempt = Path(sys.argv[1]).resolve()
    smoke = '--smoke' in sys.argv[2:]
    frozen = attempt / 'frozen'
    sys.path.insert(0, str(frozen))
    from src.utils import common
    from src.utils.common import load_config, seed_everything
    if not Path(common.__file__).resolve().is_relative_to(frozen):
        raise RuntimeError('Common module was not loaded from frozen source')
    import numpy as np
    import torch

    config = load_config(str(frozen / 'configs/base.yaml'),
                         str(frozen / 'configs/variants/s3_kr060.yaml'),
                         str(frozen / 'configs/datasets/bgl.yaml'))
    data = attempt / 'data/processed/bgl'
    if smoke:
        # Use original real training pools; bound only epochs and test sample count.
        config['training']['max_epoch'] = 2
        with (data / 'test.pkl').open('rb') as stream:
            tests = pickle.load(stream)
        chosen = [row for label in (0, 1) for row in [r for r in tests if r[1] == label][:8]]
        if not chosen:
            raise ValueError('Empty smoke test set')
        with (data / 'test.pkl').open('wb') as stream:
            pickle.dump(chosen, stream)
    versions = {}
    for package in ('torch', 'numpy', 'gensim', 'pandas', 'scikit-learn', 'spikingjelly', 'matplotlib'):
        versions[package] = importlib.metadata.version(package)
    metadata = {'effective_config': config, 'effective_training_seed': 42,
                'root_seed': config['seed'], 'prediction_reseed': False,
                'python': sys.version, 'platform': platform.platform(), 'packages': versions,
                'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'smoke': smoke, 'historical_data_identity': 'unverified',
                'historical_runtime_identity': 'unverified'}
    # Fingerprinting does not consume random state. No current src imports are allowed.
    import hashlib
    metadata['used_input_sha256'] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir() if p.is_file()
    }
    (attempt / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    logging.basicConfig(level=logging.INFO)
    seed_everything(config.get('seed', 42))
    from src.training.train import train
    if not Path(sys.modules[train.__module__].__file__).resolve().is_relative_to(frozen):
        raise RuntimeError('Training module was not loaded from frozen source')
    train(config, str(attempt))  # old train resets training.seed fallback 42; also saves charts
    from src.training.predict import predict
    metrics = predict(config, str(attempt))  # deliberately inherit post-training RNG
    origins = {}
    for name, module in list(sys.modules.items()):
        if name == 'src' or name.startswith('src.'):
            origin = Path(module.__file__).resolve()
            if not origin.is_relative_to(frozen):
                raise RuntimeError(f'Non-frozen module loaded: {name} from {origin}')
            origins[name] = str(origin.relative_to(frozen))
    (attempt / 'module-origins.json').write_text(json.dumps(origins, indent=2) + '\n')
    scores = np.load(attempt / 'results/bgl/s3_kr060/scores.npz')
    if not all(np.isfinite(scores[key]).all() for key in scores.files):
        raise RuntimeError('Nonfinite prediction output')
    for key in ('precision', 'recall', 'f1'):
        if not np.isfinite(metrics[key]):
            raise RuntimeError(f'Nonfinite {key}')
    print('Frozen train + predict completed; finite metrics and scores verified.')


if __name__ == '__main__':
    main()

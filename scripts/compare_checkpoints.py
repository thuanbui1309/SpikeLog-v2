"""Evaluate BGL N2/kr060 checkpoints on a shared, saved reference bank (no training)."""
import argparse
import json
import os
import re
import sys
import zipfile
from pathlib import Path

from reproduce_legacy import BUNDLE, INPUTS, ROOT, digest, verify_bundle, write_json


class FixedReferences:
    """Use explicit per-test reference indices, independent of RNG and worker assignment."""
    def __init__(self, base, anomaly, normal):
        self.base, self.anomaly, self.normal = base, anomaly, normal

    def __len__(self):
        return len(self.anomaly)

    def __getitem__(self, idx):
        import torch
        base = self.base
        return (base._seq_to_tensor(base.test_seqs[idx]),
                [base._seq_to_tensor(base.anomaly_pool[i]) for i in self.anomaly[idx]],
                [base._seq_to_tensor(base.normal_pool[i]) for i in self.normal[idx]],
                torch.tensor(base.test_labels[idx], dtype=torch.long))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', action='append', required=True, metavar='LABEL=PATH')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/bgl')
    parser.add_argument('--output', type=Path, required=True, help='New directory; existing output is refused')
    parser.add_argument('--reference-seed', type=int, default=1234)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--limit', type=int, help='Bounded smoke only; omitted for the full test set')
    args = parser.parse_args()
    checkpoints = {}
    for item in args.checkpoint:
        label, sep, name = item.partition('=')
        if not sep or not re.fullmatch(r'[a-zA-Z0-9_-]+', label) or label in checkpoints:
            parser.error('Use distinct LABEL=PATH with simple alphanumeric labels')
        path = Path(name).resolve()
        if not path.is_file():
            parser.error(f'Missing checkpoint: {path}')
        checkpoints[label] = path
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Batch size and limit must be positive')
    data = args.data.resolve()
    if not all((data / name).is_file() for name in INPUTS):
        parser.error(f'Incomplete processed inputs: {data}')
    source = verify_bundle()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / 'frozen'
    with zipfile.ZipFile(BUNDLE) as archive:
        archive.extractall(frozen)
    sys.path.insert(0, str(frozen))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from src.data.dataset import PairwiseTestDataset, collate_test
    from src.models.factory import create_model
    from src.training.predict import _batch_compare, _threshold_search
    from src.utils.common import get_device, load_config, seed_everything

    config = load_config(str(frozen / 'configs/base.yaml'),
                         str(frozen / 'configs/variants/s3_kr060.yaml'),
                         str(frozen / 'configs/datasets/bgl.yaml'))
    vectors = np.load(data / 'event_vectors.npy')
    base = PairwiseTestDataset(str(data / 'test.pkl'), str(data / 'train_normal.pkl'),
                              str(data / 'train_anomaly.pkl'), vectors, 30, 100)
    count = min(args.limit, len(base)) if args.limit else len(base)
    rng = np.random.RandomState(args.reference_seed)
    anomaly = rng.randint(len(base.anomaly_pool), size=(count, 30))
    normal = rng.randint(len(base.normal_pool), size=(count, 30))
    np.savez(output / 'reference-bank.npz', anomaly=anomaly, normal=normal)
    dataset = FixedReferences(base, anomaly, normal)
    device = get_device()
    manifest = {'source_commit': source['source_commit'], 'archive_sha256': source['archive_sha256'],
                'adapter_sha256': digest(Path(__file__)), 'config': config,
                'input_sha256': {name: digest(data / name) for name in INPUTS},
                'reference_seed': args.reference_seed, 'reference_bank_sha256': digest(output / 'reference-bank.npz'),
                'batch_size': args.batch_size, 'n_test': count, 'smoke': args.limit is not None,
                'protocol': 'paired_diagnostic_fixed_references_legacy_test_optimized_threshold',
                'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version,
                'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
                'gpu': torch.cuda.get_device_name() if device.type == 'cuda' else None,
                'checkpoints': {label: {'path': str(path), 'sha256': digest(path)}
                                for label, path in checkpoints.items()}}
    write_json(output / 'manifest.json', manifest)
    results = {}
    for label, path in checkpoints.items():
        seed_everything(42)
        model = create_model(config).to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        model.eval()
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate_test, num_workers=2, pin_memory=True)
        values, labels = [], []
        with torch.no_grad():
            for step, (test, anom, norm, y) in enumerate(loader, 1):
                test = test.to(device)
                scores = (_batch_compare(model, test, anom.to(device), device)
                          + _batch_compare(model, test, norm.to(device), device)) / 2
                values.extend(scores.cpu().numpy().tolist())
                labels.extend(y.numpy().tolist())
                if step % 25 == 0 or step == len(loader):
                    print(f'{label}: {step}/{len(loader)} batches', flush=True)
        scores, labels = np.asarray(values), np.asarray(labels)
        if not np.isfinite(scores).all():
            raise FloatingPointError(f'Nonfinite scores: {label}')
        f1, precision, recall, threshold = _threshold_search(scores, labels)
        preds = scores >= threshold
        results[label] = {'f1': float(f1), 'precision': float(precision), 'recall': float(recall),
                          'threshold': float(threshold), 'n_test': count, 'n_anomaly': int(labels.sum()),
                          'TP': int(((preds == 1) & (labels == 1)).sum()),
                          'FP': int(((preds == 1) & (labels == 0)).sum()),
                          'TN': int(((preds == 0) & (labels == 0)).sum()),
                          'FN': int(((preds == 0) & (labels == 1)).sum())}
        np.savez(output / f'{label}-scores.npz', scores=scores, labels=labels)
        write_json(output / 'metrics.json', results)
        print(label, json.dumps(results[label]), flush=True)
        del model
    origins = {name: str(Path(mod.__file__).resolve().relative_to(frozen))
               for name, mod in sys.modules.items() if name == 'src' or name.startswith('src.')}
    write_json(output / 'module-origins.json', origins)
    if any(digest(data / name) != sha for name, sha in manifest['input_sha256'].items()):
        raise RuntimeError('Inputs changed during evaluation')
    if any(digest(checkpoints[label]) != info['sha256'] for label, info in manifest['checkpoints'].items()):
        raise RuntimeError('Checkpoint changed during evaluation')
    write_json(output / 'status.json', {'status': 'completed'})


if __name__ == '__main__':
    os.environ.setdefault('MPLBACKEND', 'Agg')
    main()

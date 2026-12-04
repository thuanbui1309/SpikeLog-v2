"""Paired inference-only diagnostic: dynamic vs sequence-fixed random priorities."""
import argparse
import contextlib
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
prediction = importlib.import_module('src.training.predict')


class SequenceRandom:
    def __init__(self, pruner, seed, blocks, fixed):
        self.pruner, self.seed, self.blocks, self.fixed = pruner, seed, blocks, fixed
        self.cache = {}
        self.trace = hashlib.sha256()

    def begin(self, module, inputs):
        arrays = inputs[0].detach().cpu().contiguous().numpy()
        self.keys = []
        for row in arrays:
            active = np.flatnonzero(np.any(row != 0, axis=-1))
            trimmed = row[:int(active[-1]) + 1] if len(active) else row[:0]
            content = str((row.dtype.str, row.shape[-1])).encode() + trimmed.tobytes()
            self.keys.append(hashlib.sha256(content).digest())
        self.trace.update(str(arrays.shape).encode())
        self.trace.update(b''.join(self.keys))
        self.index = 0

    def forward(self, x):
        if self.pruner.training:
            raise RuntimeError('Sequence-fixed diagnostic is inference-only')
        batch, length, _ = x.shape
        if batch != len(self.keys) or self.index >= len(self.blocks):
            raise RuntimeError('Encoder/pruner call mismatch')
        block = self.blocks[self.index]
        self.index += 1
        priorities = []
        for key in self.keys:
            cache_key = (key, block, length)
            if cache_key not in self.cache:
                payload = key + f':{self.seed}:{block}'.encode()
                seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little') % (2**63)
                generator = torch.Generator(device='cpu').manual_seed(seed)
                self.cache[cache_key] = torch.rand(length, generator=generator)
            priorities.append(self.cache[cache_key])
        priorities = torch.stack(priorities).to(x.device)
        priorities = priorities.masked_fill(~x.detach().ne(0).any(dim=-1), -1.0)
        k = max(1, int(length * self.pruner.keep_ratio))
        mask = torch.zeros(batch, length, dtype=torch.bool, device=x.device)
        mask.scatter_(1, priorities.topk(k, dim=1).indices, True)
        return x * mask.unsqueeze(-1).float()


def load_scores(path):
    with np.load(path, allow_pickle=False) as data:
        return data['scores'].copy(), data['labels'].copy()


def equal(a, b):
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory only')
    parser.add_argument('--smoke', action='store_true', help='Use existing smoke checkpoints/data')
    parser.add_argument('--repeat-fixed', action='store_true', help='Verify a second fixed pass')
    args = parser.parse_args()
    sources = []
    for seed in (42, 1234, 2026):
        variant = ('smoke_' if args.smoke else '') + f'rev_random_n2_seed{seed}_kr050_bs64'
        source = ROOT / 'results/spirit' / variant
        for name in ('manifest.json', 'best_model.pth', 'scores.npz'):
            if not (source / name).is_file():
                parser.error(f'Missing input: {source / name}')
        cfg = json.loads((source / 'manifest.json').read_text())['config']
        model = cfg['model']
        assert cfg['dataset']['name'] == 'spirit' and cfg['seed'] == seed
        assert model['layers'] == 2 and model['keep_ratio'] == 0.5
        assert model['norm'] == 'bspn' and model['pruning_strategy'] == 'random'
        assert model['prune_after_layers'] == [1, 2]
        assert cfg['training']['batch_size'] == (8 if args.smoke else 64)
        cfg['data']['output_dir'] = str((ROOT / cfg['data']['output_dir']).resolve())
        sources.append((seed, variant, source, cfg))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(Path(__file__), output / 'diagnostic-script.py')
    report = {'script_sha256': digest(Path(__file__)),
              'runtime': {'python': sys.version, 'torch': torch.__version__,
                          'cuda': torch.version.cuda, 'numpy': np.__version__},
              'source_files_sha256': {str(p.relative_to(ROOT)): digest(p)
                  for p in sorted([*ROOT.glob('src/**/*.py'), *ROOT.glob('configs/**/*.yaml')])},
              'scope': 'SMOKE ONLY' if args.smoke else 'Exploratory inference-only diagnostic',
              'notes': ['No retraining; checkpoints were trained with dynamic random masks.',
                        'Fixed priorities keyed by input sequence content, eval seed and block.',
                        'K still depends on padded tensor length; fixed priorities do not imply padding-invariant masks.',
                        'Eligibility, reference sampling, masking, pooling and test-label threshold search unchanged.',
                        'CPU hashing/cache overhead is diagnostic overhead, not a deployment benchmark.',
                        'All outcomes reported; original results are preserved.'], 'runs': []}
    original_factory = prediction.create_model
    for seed, variant, source, cfg in sources:
        protected = {p.name: digest(p) for p in source.iterdir() if p.is_file()}
        scores, traces, metrics = {}, {}, {}
        checkpoint_hash = digest(source / 'best_model.pth')
        modes = ['dynamic', 'fixed'] + (['fixed_repeat'] if args.repeat_fixed else [])
        for mode in modes:
            sandbox = output / f'seed{seed}' / mode
            target = sandbox / 'results/spirit' / variant
            target.mkdir(parents=True)
            shutil.copy2(source / 'best_model.pth', target / 'best_model.pth')
            shutil.copy2(source / 'manifest.json', target / 'source_manifest.json')
            (target / 'effective_config.json').write_text(json.dumps(cfg, indent=2))
            holders = []
            def factory(config):
                model = original_factory(config)
                encoder = model.encoder
                selector = SequenceRandom(encoder.pruner, config['model']['pruning_seed'] + 1,
                                          sorted(encoder.prune_after), mode != 'dynamic')
                encoder.register_forward_pre_hook(selector.begin)
                if selector.fixed:
                    encoder.pruner.forward = selector.forward
                holders.append(selector)
                return model
            print(f'Seed {seed}: {mode} prediction...', flush=True)
            with (sandbox / 'predict.log').open('w') as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    with patch.object(prediction, 'create_model', factory):
                        metrics[mode] = prediction.predict(cfg, str(sandbox))
            scores[mode] = load_scores(target / 'scores.npz')
            traces[mode] = holders[0].trace.hexdigest()
            if mode == 'dynamic' and not equal(scores[mode], load_scores(source / 'scores.npz')):
                raise RuntimeError('Dynamic baseline differs from saved scores; stop and inspect outputs')
            if mode != 'dynamic' and traces[mode] != traces['dynamic']:
                raise RuntimeError('Actual encoder input/reference traces differ; comparison rejected')
        if args.repeat_fixed and not equal(scores['fixed'], scores['fixed_repeat']):
            raise RuntimeError('Sequence-fixed prediction did not reproduce exactly')
        if protected != {p.name: digest(p) for p in source.iterdir() if p.is_file()}:
            raise RuntimeError('Original artifacts changed during diagnostic')
        row = {'seed': seed, 'checkpoint_sha256': checkpoint_hash,
               'dynamic_matches_saved_scores': True, 'input_reference_trace_matched': True,
               'fixed_repeat_exact': True if args.repeat_fixed else None,
               'metrics': metrics, 'trace_sha256': traces,
               'delta_f1_fixed_minus_dynamic_pp': 100 * (metrics['fixed']['f1'] - metrics['dynamic']['f1'])}
        report['runs'].append(row)
        (output / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(row, indent=2), flush=True)
    print('REPORT:', output / 'report.json', flush=True)


if __name__ == '__main__':
    main()

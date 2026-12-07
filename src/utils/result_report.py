"""Read-only result collection. Never load model checkpoints or run inference."""
import json
import math
from pathlib import Path

from src.utils.run_lock import is_locked

METRICS = ('precision', 'recall', 'specificity', 'f1')


def read_json(path, warnings):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        warnings.append(f'{path}: {exc}')
        return {}


def number(value, scale=1):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return f'{value * scale:.4f}'
    return 'NA'


def record(root, dataset, vid, registry, warnings):
    folder = root / 'results' / dataset / vid
    entry = registry.get(vid, {})
    metrics_path = folder / 'detection_results.json'
    metrics = read_json(metrics_path, warnings)
    source = 'detection_results.json'
    if not metrics and not metrics_path.exists():
        metrics = entry.get('metrics', {})
        source = 'registry-only' if metrics else 'none'
    config = read_json(folder / 'manifest.json', warnings).get('config', {})
    epochs = read_json(folder / 'training_log.json', warnings).get('epochs', [])
    state = entry.get('status', 'untracked')
    if is_locked(folder / '.run.lock'):
        state = 'ACTIVE'
    elif state == 'running':
        state = 'INTERRUPTED_OR_LEGACY_ACTIVE'
    elif state == 'untracked':
        state = 'RESULT_ONLY' if metrics else ('PARTIAL' if folder.exists() else 'PENDING')
    valid = all(isinstance(metrics.get(k), (int, float)) and
                math.isfinite(metrics[k]) and 0 <= metrics[k] <= 1 for k in METRICS)
    if state == 'completed' and not valid:
        state = 'COMPLETED_METRICS_INVALID'
    old = entry.get('metrics', {})
    if source == 'detection_results.json' and any(k in old and metrics.get(k) != old[k] for k in METRICS):
        warnings.append(f'{dataset}/{vid}: detection metrics differ from registry; file displayed')
    return dict(id=vid, dataset=dataset, state=state, metrics=metrics, source=source,
                config=config, epochs=epochs, folder=folder, valid=valid,
                profiling=entry.get('metrics', {}).get('profiling', {}))


def print_record(row):
    m, c, epochs = row['metrics'], row['config'], row['epochs']
    print(f"\n{row['dataset']}/{row['id']}  [{row['state']}] source={row['source']}")
    if c:
        model = c.get('model', {})
        pruned = bool(model.get('prune_after_layers'))
        strategy = model.get('pruning_strategy', 'l1' if pruned else 'none')
        mode = c.get('conversion', {}).get('mode')
        norm = 'fixed_affine' if mode == 'posttraining' else 'tdbn' if mode == 'finetune' else model.get('norm')
        print(f"  N={model.get('layers')} norm={norm} pruning={strategy} "
              f"KR={model.get('keep_ratio') if pruned else 1.0} seed={c.get('seed')} "
              f"batch={c.get('training', {}).get('batch_size')}")
    if c.get('source_checkpoint'):
        dep = c['source_checkpoint']
        print(f"  source_checkpoint={dep['variant_id']} sha256={dep['sha256']}")
    print('  ' + ' '.join(f'{k}={number(m.get(k), 100)}%' for k in METRICS))
    print('  ' + ' '.join(f'{k}={m.get(k, "NA")}' for k in ('TP', 'FP', 'TN', 'FN', 'n_test', 'n_anomaly'))
          + f" threshold={number(m.get('threshold'))} protocol={m.get('threshold_protocol', 'not recorded')}")
    if epochs:
        finite = [e for e in epochs if isinstance(e.get('train_loss'), (int, float))
                  and math.isfinite(e['train_loss'])]
        best = min(finite, key=lambda e: e['train_loss']) if finite else {}
        duration = [e['epoch_seconds'] for e in epochs if isinstance(e.get('epoch_seconds'), (int, float))]
        peaks = [e['peak_cuda_mb'] for e in epochs if isinstance(e.get('peak_cuda_mb'), (int, float))]
        print(f"  last_logged_epoch={epochs[-1].get('epoch')} best_logged_epoch={best.get('epoch')} "
              f"best_loss={number(best.get('train_loss'))} "
              f"epoch_time_sum_s={number(sum(duration)) if duration else 'NA'} "
              f"peak_cuda_mb={number(max(peaks)) if peaks else 'NA'}")
    if row['profiling']:
        print('  profiling_last_invocation_s: ' + ' '.join(
            f'{k}={number(v.get("total"))}' for k, v in row['profiling'].items()))
    if row['state'] not in ('completed', 'RESULT_ONLY'):
        path = row['folder'] / 'run.log'
        if path.exists():
            with path.open('rb') as handle:
                handle.seek(max(0, path.stat().st_size - 4096))
                lines = handle.read().decode(errors='replace').replace('\r', '\n').splitlines()
            tail = [line.strip() for line in lines if line.strip()]
            if tail:
                print('  last_log: ' + tail[-1][:300])

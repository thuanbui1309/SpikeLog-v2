"""Isolated reproduction of the March BGL recipe; never overwrites an attempt."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'reproduction' / 'legacy-2e7328c.zip'
MANIFEST = BUNDLE.with_suffix('.json')
INPUTS = ('train_normal.pkl', 'train_anomaly.pkl', 'test.pkl',
          'event_vectors.npy', 'templates_text.json', 'log_templates.json')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def verify_bundle(bundle=BUNDLE, manifest_path=MANIFEST):
    manifest = json.loads(manifest_path.read_text())
    if digest(bundle) != manifest['archive_sha256']:
        raise ValueError('Historical archive SHA256 mismatch')
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != set(manifest['files']):
            raise ValueError('Historical archive member list mismatch')
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name:
                raise ValueError(f'Unsafe archive path: {name}')
            if hashlib.sha256(archive.read(name)).hexdigest() != manifest['files'][name]:
                raise ValueError(f'Historical source hash mismatch: {name}')
    return manifest


def completed(attempt, identity):
    """Only reuse a completed attempt with identical source/input identity and artifacts."""
    status_file = attempt / 'status.json'
    if not status_file.exists():
        return False
    status = json.loads(status_file.read_text())
    if status.get('status') != 'completed' or status.get('identity') != identity:
        return False
    artifacts = status.get('artifacts', {})
    return bool(artifacts) and all(
        (attempt / name).is_file() and digest(attempt / name) == sha
        for name, sha in artifacts.items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Two epochs on cached real BGL smoke data; 16 test windows')
    parser.add_argument('--dry-run', action='store_true', help='Verify source and report inputs; create no output')
    parser.add_argument('--attempt', type=int, default=1, help='New attempt number after interruption (no epoch resume)')
    args = parser.parse_args()
    if args.attempt < 1:
        parser.error('--attempt must be positive')
    source = verify_bundle()
    data = ROOT / ('data/smoke/200000/bgl' if args.smoke else 'data/processed/bgl')
    mode = 'smoke' if args.smoke else 'full'
    attempt = ROOT / 'results/reproduction/bgl' / f'legacy_2e7328c_{mode}' / f'attempt_{args.attempt:03d}'
    missing = [name for name in INPUTS if not (data / name).is_file()]
    print(f'Historical BGL s3_kr060: N=2, rho=0.60, batch=64, training seed=42; mode={mode}', flush=True)
    print(f'Input: {data}\nOutput: {attempt}', flush=True)
    print('Original train -> charts -> predict RNG order. No prediction reseed. No epoch resume.', flush=True)
    if missing:
        print('Missing input files: ' + ', '.join(missing), flush=True)
    if args.dry_run:
        print('Source integrity: PASS. Data readiness: ' + ('MISSING' if missing else 'PRESENT'))
        return 0
    if missing:
        parser.error('Prepare BGL first with bash setup.sh bgl (smoke: bash setup.sh bgl --smoke).')
    identity = {'source_commit': source['source_commit'], 'archive_sha256': source['archive_sha256'],
                'mode': mode, 'adapter_sha256': {name: digest(ROOT / 'scripts' / name)
                    for name in ('reproduce_legacy.py', 'legacy_worker.py')},
                'input_sha256': {name: digest(data / name) for name in INPUTS}}
    if attempt.exists():
        if completed(attempt, identity):
            print('SKIP: completed matching attempt and verified artifacts.')
            return 0
        parser.error('Attempt exists but is incomplete or differs. Preserve it; use a new --attempt number to restart from epoch 1.')
    attempt.mkdir(parents=True, exist_ok=False)
    status = {'status': 'preparing', 'identity': identity}
    write_json(attempt / 'status.json', status)
    try:
        snapshot = attempt / 'frozen'
        with zipfile.ZipFile(BUNDLE) as archive:
            archive.extractall(snapshot)  # verified member paths and bytes above
        prepared = attempt / 'data/processed/bgl'
        prepared.mkdir(parents=True)
        # Copy just processed files (< raw corpus); each attempt owns immutable input bytes.
        for name in INPUTS:
            shutil.copyfile(data / name, prepared / name)
        if {name: digest(prepared / name) for name in INPUTS} != identity['input_sha256']:
            raise RuntimeError('Input data changed while copying; use a new attempt after stabilizing input')
        write_json(attempt / 'source-manifest.json', source)
        status['status'] = 'running'
        write_json(attempt / 'status.json', status)
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
        command = [sys.executable, str(ROOT / 'scripts/legacy_worker.py'), str(attempt)]
        if args.smoke:
            command.append('--smoke')
        # Inherit process group so Ctrl-C reaches child and its DataLoader workers.
        with (attempt / 'run.log').open('w') as log, subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, env=env, cwd=attempt,
        ) as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            code = child.wait()
        if code:
            raise RuntimeError(f'Historical worker exited {code}; see {attempt / "run.log"}')
        outputs = attempt / 'results/bgl/s3_kr060'
        if not (outputs / 'detection_results.json').is_file() or not (outputs / 'best_model.pth').is_file():
            raise RuntimeError('Worker did not produce required model and metrics')
        if not args.smoke:
            reference = json.loads((ROOT / 'reproduction/historical-target.json').read_text())
            observed = json.loads((outputs / 'detection_results.json').read_text())
            history = json.loads((outputs / 'training_log.json').read_text())['epochs']
            comparison = {'reference': reference, 'observed': observed,
                          'delta_percentage_points': {
                              key: 100 * (observed[key] - reference['metrics'][key])
                              for key in ('precision', 'recall', 'f1')},
                          'observed_epochs': len(history),
                          'observed_first_five_losses': [row['train_loss'] for row in history[:5]],
                          'interpretation': 'Diagnostic only. No automatic claim of reproduction or seed selection.'}
            write_json(outputs / 'historical-comparison.json', comparison)
        status['artifacts'] = {str(p.relative_to(attempt)): digest(p)
                               for p in outputs.rglob('*') if p.is_file()}
        status['status'] = 'completed'
        write_json(attempt / 'status.json', status)
        print(f'Completed {mode} attempt. Metrics: {outputs / "detection_results.json"}')
        return 0
    except BaseException as exc:
        status['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        status['error'] = str(exc)
        write_json(attempt / 'status.json', status)
        raise


if __name__ == '__main__':
    raise SystemExit(main())

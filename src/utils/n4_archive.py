"""Quarantine only the superseded S3-recipe N4 unpruned controls, without deletion."""
from contextlib import ExitStack
import json
from pathlib import Path

from src.utils.atomic import atomic_json
from src.utils.depth4_controls import N4_RATIOS
from src.utils.revision import SEEDS
from src.utils.run_lock import file_lock

ARCHIVE = 'n4-s3-recipe-v1'


def obsolete_ids(smoke=False):
    prefix = 'smoke_' if smoke else ''
    return {f'{prefix}ctrl_n4_{family}_seed{seed}_bs64'
            for family in ('bspn_noprune', 'ln_noprune') for seed in SEEDS}


def is_obsolete(vid):
    return vid in obsolete_ids() or vid in obsolete_ids(True)


def _read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def archive_superseded(root, smoke=False):
    """Caller holds campaign lock. Preflight every affected path before any move.

    Save registry metadata before rename; remove active registry entry afterward.
    A retry after interruption finishes either step without overwriting artifacts.
    """
    results = Path(root) / 'results'
    destination = results / '_archive' / ARCHIVE
    moved = []
    with ExitStack() as locks:
        plans = []
        for ds in N4_RATIOS:
            folder = results / ds
            if not folder.exists():
                continue
            locks.enter_context(file_lock(folder / 'registry.json.lock'))
            registry = _read(folder / 'registry.json', {'dataset': ds, 'experiments': {}})
            saved_path = destination / ds / 'registry.json'
            for path in (results / '_archive', destination, destination / ds, saved_path):
                if path.is_symlink():
                    raise RuntimeError(f'Refusing symlink archive path: {path}')
            saved = _read(saved_path, {'dataset': ds, 'reason': 'Superseded N4 S3-recipe controls; not original S1/S2',
                                      'experiments': {}})
            jobs = []
            for vid in sorted(obsolete_ids(smoke)):
                src, dst = folder / vid, destination / ds / vid
                if src.is_symlink() or dst.is_symlink():
                    raise RuntimeError(f'Refusing symlink run: {src} / {dst}')
                if src.exists() and dst.exists():
                    raise RuntimeError(f'Archive conflict; preserve both and inspect: {src} / {dst}')
                entry = registry['experiments'].get(vid)
                if entry is not None and vid in saved['experiments'] and saved['experiments'][vid] != entry:
                    raise RuntimeError(f'Archive registry conflict: {ds}/{vid}')
                if src.exists():
                    locks.enter_context(file_lock(src / '.run.lock', blocking=False))
                if src.exists() or entry is not None:
                    jobs.append((vid, src, dst, entry))
            plans.append((folder, registry, saved_path, saved, jobs))
        for folder, registry, saved_path, saved, jobs in plans:
            if not jobs:
                continue
            for vid, src, dst, entry in jobs:
                if entry is not None:
                    saved['experiments'][vid] = entry
            atomic_json(saved, saved_path)
            for vid, src, dst, _ in jobs:
                if src.exists():
                    src.rename(dst)
                registry['experiments'].pop(vid, None)
                moved.append(f'{folder.name}/{vid}')
                print(f'[archive] {folder.name}/{vid} -> {dst}', flush=True)
            atomic_json(registry, folder / 'registry.json')
    return moved

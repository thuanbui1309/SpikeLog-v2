"""SpikeLog-v2 experiment runner: per (dataset, variant), preprocess -> embed -> train -> predict, with optional Lava energy profiling."""

import argparse
import logging
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
from src.utils.common import load_config, seed_everything, get_device, Profiler
from src.data.prepare import ensure_data
from src.utils.revision import revision_plan, configure_revision
from src.utils.manifest import save_manifest
from src.utils.run_lock import file_lock
from src.training.checkpoint import load_training_state
from src.utils.registry import (
    get_status, get_pending_variants,
    mark_running, mark_completed, mark_failed,
    print_summary,
)


class _Tee:
    """Write to both a stream and a file simultaneously."""
    def __init__(self, stream, filepath: str):
        self._stream = stream
        self._file = open(filepath, "a", buffering=1, encoding="utf-8")

    def write(self, data):
        self._stream.write(data)
        self._file.write(data)

    def flush(self):
        self._stream.flush()
        self._file.flush()

    def close(self):
        self._file.close()

    # Required for sys.stdout/stderr compatibility
    def fileno(self):
        return self._stream.fileno()

    @property
    def encoding(self):
        return self._stream.encoding


def _setup_run_logger(log_path: str):
    """Redirect stdout+stderr to both console and log_path."""
    sys.stdout = _Tee(sys.__stdout__, log_path)
    sys.stderr = _Tee(sys.__stderr__, log_path)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not any(isinstance(h, logging.FileHandler) and h.baseFilename == os.path.abspath(log_path)
               for h in root.handlers):
        fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        fh._run_handler = True
        root.addHandler(fh)


def _restore_streams():
    """Restore original stdout/stderr (close tee files)."""
    for handler in list(logging.getLogger().handlers):
        if getattr(handler, "_run_handler", False):
            logging.getLogger().removeHandler(handler)
            handler.close()
    if isinstance(sys.stdout, _Tee):
        sys.stdout.close()
        sys.stdout = sys.__stdout__
    if isinstance(sys.stderr, _Tee):
        sys.stderr.close()
        sys.stderr = sys.__stderr__

PROJECT_ROOT = Path(__file__).parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
VARIANTS_DIR = CONFIGS_DIR / "variants"
DATASETS_DIR = CONFIGS_DIR / "datasets"


def discover_variants() -> dict[str, Path]:
    """Find variant configs, topologically sorted so a variant's teacher/source (distillation.teacher_variant or conversion.source_variant) runs first."""
    import yaml

    raw: dict[str, tuple[Path, str | None]] = {}  # vid -> (path, dep_vid)
    for f in sorted(VARIANTS_DIR.glob("*.yaml")):
        with open(f, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        vid = cfg.get("variant", {}).get("id", f.stem)
        dep = (cfg.get("distillation", {}).get("teacher_variant")
               or cfg.get("conversion", {}).get("source_variant"))
        raw[vid] = (f, dep)

    # Topological sort: no-dep first, then dependents
    ordered: dict[str, Path] = {}
    remaining = dict(raw)
    resolved = set()
    while remaining:
        progress = False
        for vid, (path, dep) in list(remaining.items()):
            if dep is None or dep in resolved:
                ordered[vid] = path
                resolved.add(vid)
                del remaining[vid]
                progress = True
        if not progress:
            # Circular or missing dep — append remaining as-is
            for vid, (path, _dep) in remaining.items():
                ordered[vid] = path
            break
    return ordered


def discover_datasets() -> dict[str, Path]:
    """Find all dataset config files."""
    import yaml
    datasets = {}
    for f in sorted(DATASETS_DIR.glob("*.yaml")):
        with open(f, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        name = cfg.get("dataset", {}).get("name", f.stem)
        datasets[name] = f
    return datasets


def ensure_embeddings(config: dict, project_root: str, dataset: str) -> str:
    """Check if event vectors exist; generate if not."""
    output_dir = os.path.join(project_root, config["data"]["output_dir"], dataset)
    vectors_file = os.path.join(output_dir, "event_vectors.npy")

    if os.path.exists(vectors_file):
        print(f"[✓] Event vectors found: {vectors_file}")
        return vectors_file

    print(f"[→] Event vectors not found for {dataset}. Generating embeddings...")
    from src.data.embedding import generate_event_vectors
    generate_event_vectors(config, project_root)
    return vectors_file


def run_variant(
    variant_id: str,
    dataset_name: str,
    dataset_path: Path,
    force: bool = False,
    run_lava: bool = False,
    revision: tuple | None = None,
    smoke: bool = False,
    dry_run: bool = False,
    control_strategy: str | None = None,
    pilot_seed: int | None = None,
    depth4_control: tuple | None = None,
    pilot_strategy: str = "context_l1",
    depth_control: tuple | None = None,
    normalization_control: tuple | None = None,
):
    """Run a single (variant, dataset) experiment."""
    project_root = str(PROJECT_ROOT)
    variants = discover_variants()

    if variant_id not in variants:
        raise ValueError(f"Unknown variant: {variant_id}")
    source_variant = variant_id

    config = load_config(
        str(CONFIGS_DIR / "base.yaml"),
        str(variants[variant_id]),
        str(dataset_path),
    )

    if pilot_strategy not in ("context_l1", "hybrid_context_random"):
        raise ValueError("Unknown Spirit pilot strategy")
    if pilot_strategy != "context_l1" and pilot_seed is None:
        raise ValueError("Hybrid strategy requires the Spirit pilot")
    if normalization_control is not None:
        if any(x is not None for x in (revision, control_strategy, pilot_seed,
                                      depth4_control, depth_control)) or force or run_lava:
            raise ValueError("Normalization controls cannot be combined with another campaign, force or Lava")
        from src.utils.normalization_controls import configure_normalization
        seed, strategy, *normalization_depth = normalization_control
        norm_depth = normalization_depth[0] if normalization_depth else 4
        config = configure_normalization(config, seed, strategy, project_root,
                                         smoke=smoke, resolve_source=False, depth=norm_depth)
        variant_id = config["variant"]["id"]
    if depth4_control is not None:
        if depth_control is not None:
            raise ValueError("Specify only one depth control campaign")
        depth_control = (4, *depth4_control)
    if depth_control is not None:
        if (revision is not None or control_strategy is not None
                or pilot_seed is not None or force or run_lava):
            raise ValueError("Depth controls cannot be combined with another campaign, force or Lava")
        from src.utils.depth4_controls import configure_depth_control
        depth, seed, strategy = depth_control
        config = configure_depth_control(config, seed, strategy, smoke=smoke, depth=depth)
        variant_id = config["variant"]["id"]
    if pilot_seed is not None:
        if revision is not None or control_strategy is not None or force or run_lava:
            raise ValueError("Pilot cannot be combined with revision, controls, force or Lava")
        from src.utils.context_pilot import configure_context_pilot
        if pilot_strategy == "hybrid_context_random":
            from src.utils.hybrid_pilot import configure_hybrid_pilot
            config = configure_hybrid_pilot(config, pilot_seed, smoke=smoke)
        else:
            config = configure_context_pilot(config, pilot_seed, smoke=smoke)
        variant_id = config["variant"]["id"]
    if revision is not None:
        config = configure_revision(config, *revision, smoke=smoke, strategy=control_strategy)
        variant_id = config["variant"]["id"]
    if dry_run:
        max_epoch = (0 if config.get('conversion', {}).get('mode') == 'posttraining'
                     else config['training'].get('max_epoch'))
        mode = config.get('conversion', {}).get('mode')
        norm = ('fixed_affine' if mode == 'posttraining' else
                'tdbn' if mode == 'finetune' else config['model'].get('norm'))
        dependency = (config.get('conversion', {}).get('source_variant') or
                      config.get('distillation', {}).get('teacher_variant'))
        source_note = f" checkpoint={dependency}" if dependency else ""
        print(f"{dataset_name}/{variant_id}: N={config['model']['layers']} "
              f"seed={config['seed']} rho={config['model'].get('keep_ratio')} "
              f"batch={config['training']['batch_size']} source={source_variant} "
              f"norm={norm}{source_note} "
              f"epochs={max_epoch} patience={config['training'].get('patience')} "
              f"clip={config['training'].get('grad_clip')} lr={config['training'].get('lr')}")
        return
    # Hold ownership through status check, train, predict and registry update.
    lock_path = PROJECT_ROOT / 'results' / dataset_name / variant_id / '.run.lock'
    with file_lock(lock_path, blocking=False):
        if not force and get_status(project_root, dataset_name, variant_id) == "completed":
            print(f"[skip] {dataset_name}/{variant_id} already completed")
            return

        if normalization_control is not None:
            from src.utils.normalization_controls import source_checkpoint
            config['source_checkpoint'] = source_checkpoint(
                PROJECT_ROOT, dataset_name, normalization_control[0], smoke, norm_depth)
        seed_everything(config.get("seed", 42))
        device = get_device(config.get("device", "auto"))

        print(f"\n{'='*60}")
        print(f"Running: {dataset_name} / {variant_id} ({config['variant']['name']})")
        print(f"Device:  {device}")
        print(f"{'='*60}\n")

        model_dir = os.path.join(project_root, "results", dataset_name, variant_id)
        os.makedirs(model_dir, exist_ok=True)
        log_path = os.path.join(model_dir, "run.log")

        mark_running(project_root, dataset_name, variant_id, str(variants[source_variant]))
        _setup_run_logger(log_path)
        print(f"Log file: {log_path}")

        profiler = Profiler()
        metrics = {}

        try:
            with profiler.track("preprocessing"):
                ensure_data(config, project_root, dataset_name)

            # Embeddings are shared across all variants for this dataset
            with profiler.track("embeddings"):
                ensure_embeddings(config, project_root, dataset_name)

            # Reject incompatible resume inputs before overwriting their manifest.
            if not force and (config.get("source_checkpoint") or (
                    not config.get("conversion", {}).get("enabled", False)
                    and not config.get("distillation", {}).get("enabled", False))):
                load_training_state(model_dir, config, project_root)
            if config.get('source_checkpoint') and config.get('conversion', {}).get('enabled'):
                from src.training.dependency import load_conversion_state
                load_conversion_state(model_dir, config, project_root)
            save_manifest(config, project_root, model_dir)

            with profiler.track("training"):
                if config.get("conversion", {}).get("enabled", False):
                    from src.training.train_convert import train_convert
                    train_convert(config, project_root, resume=not force)
                elif config.get("distillation", {}).get("enabled", False):
                    from src.training.train_distill import train_distill
                    train_distill(config, project_root, resume=not force)
                else:
                    from src.training.train import train
                    train(config, project_root, resume=not force)

            with profiler.track("prediction"):
                from src.training.predict import predict
                metrics = predict(config, project_root)

            # Lava energy profiling (optional, s2/s3 only)
            if run_lava and config.get("lava", {}).get("enabled", False):
                with profiler.track("lava"):
                    try:
                        from src.lava.profiler import profile_energy
                        energy_metrics = profile_energy(config, project_root, variant_id)
                        metrics["energy"] = energy_metrics
                        print(f"  Energy ratio: {energy_metrics.get('energy_ratio', 'N/A')}x")
                    except ImportError:
                        print("  [warn] lava-nc not installed, skipping Lava simulation")
                    except Exception as e:
                        print(f"  [warn] Lava simulation failed: {e}")

            profiler.print_summary()
            metrics["profiling"] = profiler.summary()

            mark_completed(project_root, dataset_name, variant_id, metrics)
            print(f"\n[✓] {dataset_name}/{variant_id} completed!")
            print(f"    F1={metrics.get('f1', 'N/A')}  "
                  f"P={metrics.get('precision', 'N/A')}  "
                  f"R={metrics.get('recall', 'N/A')}")

        except Exception as e:
            mark_failed(project_root, dataset_name, variant_id, str(e))
            print(f"\n[✗] {dataset_name}/{variant_id} failed: {e}")
            traceback.print_exc()
            raise

        finally:
            _restore_streams()


def main():
    parser = argparse.ArgumentParser(description="Run SpikeLog-v2 experiments")
    parser.add_argument("variant", nargs="?", help="Variant ID (e.g., s2_spikelog_bspn)")
    parser.add_argument("--dataset", help="Dataset name (e.g., bgl, hdfs)")
    parser.add_argument("--force", action="store_true", help="Re-run even if completed")
    parser.add_argument("--list", action="store_true", help="Show all variant/dataset status")
    parser.add_argument("--pending", action="store_true", help="Run all pending variants")
    parser.add_argument("--lava", action="store_true", help="Run Lava energy profiling")
    parser.add_argument("--revision", action="store_true", help="136 original batch64 jobs, then 20 N2 pruning controls")
    parser.add_argument("--smoke", action="store_true", help="Revision smoke: 200k lines (Thunderbird1M), 2 epochs x 2 batches, 16 predictions")
    parser.add_argument("--dry-run", action="store_true", help="Print revision matrix without preparing data or training")
    args = parser.parse_args()
    if args.revision and (args.variant or args.pending or args.list or args.lava):
        parser.error("--revision cannot be combined with a variant, --pending, --list or --lava")
    if (args.smoke or args.dry_run) and not args.revision:
        parser.error("--smoke and --dry-run require --revision")

    project_root = str(PROJECT_ROOT)
    all_datasets = discover_datasets()
    all_variants = discover_variants()

    if args.dataset:
        if args.dataset not in all_datasets:
            parser.error(f"Unknown dataset: {args.dataset}")
        datasets = {args.dataset: all_datasets[args.dataset]}
    else:
        datasets = all_datasets

    if args.revision:
        jobs = revision_plan(datasets)
        if not args.dry_run and not args.smoke:
            historical = PROJECT_ROOT / "reproduction/historical-seed42.json"
            if not historical.is_file():
                raise FileNotFoundError(f"Missing retained historical metrics: {historical}")
            print(f"[revision] {len(jobs)} batch64 jobs: original sweep, then N2 controls; "
                  f"{6 * len(datasets)} historical seed42 results retained in {historical}")
        for ds_name, source, depth, seed, strategy in jobs:
            run_variant(source, ds_name, datasets[ds_name], force=args.force,
                        revision=(depth, seed), smoke=args.smoke, dry_run=args.dry_run,
                        control_strategy=strategy)
        return

    if args.list:
        print(f"\nDatasets: {', '.join(all_datasets.keys())}")
        print(f"Variants: {', '.join(all_variants.keys())}\n")
        for ds_name in datasets:
            print(f"--- {ds_name} ---")
            for vid in all_variants:
                status = get_status(project_root, ds_name, vid) or "not started"
                mark = "✓" if status == "completed" else ("→" if status == "running" else "·")
                print(f"  [{mark}] {vid:<35} [{status}]")
            print_summary(project_root, ds_name)
        return

    if args.pending:
        import yaml
        dep_map: dict[str, str | None] = {}
        for vid, vpath in all_variants.items():
            with open(vpath, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            dep_map[vid] = (cfg.get("distillation", {}).get("teacher_variant")
                            or cfg.get("conversion", {}).get("source_variant"))

        for ds_name, ds_path in datasets.items():
            pending = get_pending_variants(project_root, ds_name, list(all_variants.keys()))
            if not pending:
                print(f"[{ds_name}] All variants completed!")
                print_summary(project_root, ds_name)
                continue

            print(f"\n[{ds_name}] Pending: {', '.join(pending)}")
            for vid in pending:
                dep = dep_map.get(vid)
                if dep and get_status(project_root, ds_name, dep) != "completed":
                    print(f"[skip] {ds_name}/{vid} — dependency '{dep}' not completed yet")
                    continue
                run_variant(vid, ds_name, ds_path, force=args.force, run_lava=args.lava)
            print_summary(project_root, ds_name)
        return

    if not args.variant:
        parser.error("Choose a variant, --revision, --pending, or --list")
    if args.variant not in all_variants:
        parser.error(f"Unknown variant: {args.variant}")

    for ds_name, ds_path in datasets.items():
        run_variant(args.variant, ds_name, ds_path, force=args.force, run_lava=args.lava)


if __name__ == "__main__":
    main()

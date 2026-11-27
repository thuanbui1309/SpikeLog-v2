"""Shared preparation entry point for setup and experiment runs."""

from pathlib import Path

PROCESSED_FILES = ("train_normal.pkl", "train_anomaly.pkl", "test.pkl",
                   "log_templates.json", "templates_text.json")


def ensure_data(config, project_root, dataset):
    output = Path(project_root) / config["data"]["output_dir"] / dataset
    if all((output / name).is_file() for name in PROCESSED_FILES):
        print(f"[Data] Processed data found: {output}")
        return str(output)
    ds_cfg = config["dataset"]
    if ds_cfg.get("logadempirical_dir"):
        from src.data.logadempirical import ensure_logadempirical
        ensure_logadempirical(ds_cfg, project_root)
    else:
        from src.data.download import download_dataset
        download_dataset(ds_cfg, str(Path(project_root) / config["data"]["raw_dir"]), project_root)
    from src.data.preprocess import prepare_dataset
    prepare_dataset(config, str(project_root))
    if not all((output / name).is_file() for name in PROCESSED_FILES):
        raise RuntimeError(f"Incomplete preprocessing: {output}")
    return str(output)

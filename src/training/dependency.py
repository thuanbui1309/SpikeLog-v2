"""Validate manifest-backed N2/N4/N6 dependencies without generated variant YAML files."""

import hashlib
from copy import deepcopy
from pathlib import Path

from src.utils.common import load_config


def source_checkpoint_path(config, project_root, legacy_variant):
    record = config.get("source_checkpoint")
    variant = record["variant_id"] if record is not None else legacy_variant
    if record is not None and (variant != legacy_variant or Path(variant).name != variant):
        raise ValueError("Source checkpoint variant does not match the requested dependency")
    return Path(project_root) / "results" / config["dataset"]["name"] / variant / "best_model.pth"


def load_source_config(config, project_root, legacy_variant):
    """Use and verify campaign metadata, or retain the legacy YAML loading path."""
    record = config.get("source_checkpoint")
    if record is None:
        root = Path(project_root) / "configs"
        return load_config(root / "base.yaml", root / "variants" / f"{legacy_variant}.yaml",
                           root / "datasets" / f"{config['dataset']['name']}.yaml")
    source = record["config"]
    source_seed = source.get("seed", source.get("training", {}).get("seed", 42))
    target_seed = config.get("seed", config.get("training", {}).get("seed", 42))
    if (source["variant"]["id"] != record["variant_id"] or
            source["dataset"]["name"] != config["dataset"]["name"] or
            source_seed != target_seed or source["model"].get("layers") != config["model"].get("layers") or
            config["model"].get("layers") not in (2, 4, 6) or source["model"].get("norm") != "layernorm"):
        raise ValueError("Source checkpoint config mismatch: variant/dataset/seed/depth LayerNorm")
    path = source_checkpoint_path(config, project_root, legacy_variant)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Source checkpoint SHA256 mismatch: {path}")
    return deepcopy(source)


def load_conversion_state(model_dir, config, project_root):
    """Read and validate the atomic calibration/conversion checkpoint, if present."""
    import torch

    from src.training.checkpoint import training_identity

    path = Path(model_dir) / "conversion_state.pt"
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("version") != 1 or state["identity"] != training_identity(config, project_root):
        raise ValueError("Conversion config/data mismatch")
    return state

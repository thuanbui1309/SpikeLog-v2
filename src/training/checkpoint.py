"""Epoch-boundary resume for direct training; load only trusted local checkpoints."""

import hashlib
import random
from pathlib import Path

import numpy as np
import torch

from src.utils.atomic import atomic_path

CHECKPOINT_NAME = "last_training_state.pt"


def training_identity(config, project_root):
    data = Path(project_root) / config["data"]["output_dir"] / config["dataset"]["name"]
    files = {}
    for name in ("train_normal.pkl", "train_anomaly.pkl", "test.pkl", "event_vectors.npy"):
        digest = hashlib.sha256()
        with (data / name).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        files[name] = digest.hexdigest()
    return {"config": config, "data_sha256": files}


def load_training_state(model_dir, config, project_root):
    path = Path(model_dir) / CHECKPOINT_NAME
    if not path.exists():
        return None
    # The checkpoint includes Python/NumPy RNG state as well as tensors.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("version") != 1:
        raise ValueError(f"Unsupported training checkpoint: {path}")
    if state["identity"] != training_identity(config, project_root):
        raise ValueError("Resume config/data mismatch; restore the original inputs or use --force to restart")
    return state


def save_weights(weights, path):
    with atomic_path(path) as temporary:
        torch.save(weights, temporary)


def save_training_state(model_dir, identity, model, optimizer, scheduler, epoch,
                        best_loss, epochs_no_improve, history, complete):
    best_path = Path(model_dir) / "best_model.pth"
    state = {
        "version": 1, "identity": identity, "epoch": epoch,
        "model": model.state_dict(),
        "best_model": torch.load(best_path, map_location="cpu", weights_only=True),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "best_loss": best_loss, "epochs_no_improve": epochs_no_improve,
        "history": history, "complete": complete,
        "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
    }
    save_weights(state, Path(model_dir) / CHECKPOINT_NAME)


def restore_training_state(state, model, optimizer, scheduler, train_logger, best_path):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    # A crash may have left these two files ahead of the last committed epoch.
    save_weights(state["best_model"], best_path)
    train_logger.history = state["history"]
    train_logger._save_json()
    rng = state["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])

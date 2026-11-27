"""Pairwise ordered regression training for SpikeLog-v2.

MSE regression on pair scores with targets y in {0, 4, 8} for normal-normal,
normal-anomaly, and anomaly-anomaly pairs (inference: predict.py). On NaN loss,
reload best checkpoint and halve LR (SorLog distill.py pattern; matters for BSPN s2/s3).
"""

import os
import logging
import hashlib
import time
from itertools import islice

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.embedding import generate_event_vectors, load_event_vectors
from src.data.dataset import PairwiseTrainDataset, collate_train
from src.models.factory import create_model
from src.training.telemetry import GradientTelemetry
from src.training.checkpoint import (
    CHECKPOINT_NAME, load_training_state, restore_training_state,
    save_training_state, save_weights, training_identity,
)
from src.utils.logger import TrainingLogger
from src.utils.common import seed_everything, get_device

log = logging.getLogger(__name__)


def train(config: dict, project_root: str, resume: bool = True):
    """Full training pipeline for one (variant, dataset) combination."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    variant_cfg = config["variant"]

    dataset = ds_cfg["name"]
    variant_id = variant_cfg["id"]

    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    model_dir = os.path.join(project_root, "results", dataset, variant_id)
    os.makedirs(model_dir, exist_ok=True)
    checkpoint_path = os.path.join(model_dir, CHECKPOINT_NAME)
    if not resume and os.path.exists(checkpoint_path):
        os.unlink(checkpoint_path)

    seed = config.get("seed", train_cfg.get("seed", 42))
    seed_everything(seed)
    generate_event_vectors(config, project_root)
    event_vectors = load_event_vectors(config, project_root)

    train_normal_file = os.path.join(output_dir, "train_normal.pkl")
    train_anomaly_file = os.path.join(output_dir, "train_anomaly.pkl")

    for f in (train_normal_file, train_anomaly_file):
        if not os.path.exists(f):
            raise FileNotFoundError(f"{f} not found. Run preprocessing first.")

    max_seq_len = data_cfg.get("window_size", 100)
    min_seq_len = data_cfg.get("min_seq_len", 1)

    train_ds = PairwiseTrainDataset(
        train_normal_file, train_anomaly_file, event_vectors, max_seq_len, min_seq_len
    )

    if not train_ds.normal_seqs or not train_ds.anomaly_seqs:
        raise ValueError("Training requires nonempty normal and anomalous pools")
    batch_size = train_cfg.get("batch_size", 64)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_train,
        num_workers=train_cfg.get("num_workers", 2),
        pin_memory=True,
        drop_last=True,
    )

    if len(loader) == 0:
        raise ValueError("No training batches: reduce batch_size or provide more data")
    device = get_device(config.get("device", "auto"))

    model = create_model(config).to(device)
    initial_hash = hashlib.sha256()
    for param in model.parameters():
        initial_hash.update(param.detach().cpu().numpy().tobytes())
    log.info("Effective training seed: %s; initial parameters SHA256: %s", seed, initial_hash.hexdigest())
    lr = train_cfg.get("lr", 5e-4)
    weight_decay = train_cfg.get("weight_decay", 0.01)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()
    grad_clip = train_cfg.get("grad_clip", 5.0)

    max_epoch = train_cfg.get("max_epoch", 50)
    patience = train_cfg.get("patience", 10)

    scheduler_type = train_cfg.get("scheduler", "plateau")
    min_lr = train_cfg.get("min_lr", 1e-6)

    if scheduler_type == "cosine":
        # Cosine decay + linear warmup; robust for tdBN variants where plateau detection is unreliable
        warmup_epochs = train_cfg.get("warmup_epochs", 3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max_epoch - warmup_epochs, eta_min=min_lr
        )
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, scheduler], milestones=[warmup_epochs]
        )
    else:
        sched_patience = train_cfg.get("scheduler_patience", 3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=sched_patience, min_lr=min_lr
        )

    state = load_training_state(model_dir, config, project_root) if resume else None
    identity = training_identity(config, project_root)
    train_logger = TrainingLogger(model_dir, variant_id)
    best_path = os.path.join(model_dir, "best_model.pth")

    best_loss = float("inf")
    epochs_no_improve = 0
    nan_count = 0
    start_epoch = 1
    if state is not None:
        restore_training_state(state, model, optimizer, scheduler, train_logger, best_path)
        best_loss = state["best_loss"]
        epochs_no_improve = state["epochs_no_improve"]
        start_epoch = state["epoch"] + 1
        if state["complete"]:
            print(f"[resume] Training already complete at epoch {state['epoch']}; continuing to prediction")
            train_logger.save_charts()
            return best_path
        print(f"[resume] Restored epoch {state['epoch']}; continuing at epoch {start_epoch}")
    elif resume and os.path.exists(best_path):
        print("[restart] Legacy best-model file has no full training state; starting at epoch 1")

    print(f"\n[Train] {variant_id} on {dataset}")
    print(f"  model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  train pairs per epoch: {len(train_ds)}")

    n_batches_total = len(loader)

    bn_freeze_epoch = train_cfg.get("bn_freeze_epoch", 0)  # 0 = never freeze

    for epoch in range(start_epoch, max_epoch + 1):
        if bn_freeze_epoch > 0 and epoch == bn_freeze_epoch + 1:
            _freeze_bn(model)
            print(f"  [BN] Froze BatchNorm layers at epoch {epoch} (using running stats)")

        started = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        epoch_stats = {}
        loss_val = _train_epoch(model, loader, optimizer, criterion, grad_clip, device,
                                epoch, max_epoch, n_batches_total,
                                max_batches=train_cfg.get("max_batches"), stats=epoch_stats,
                                telemetry=train_cfg.get("gradient_telemetry", False))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_stats.update(epoch_seconds=time.perf_counter() - started,
                           peak_cuda_mb=torch.cuda.max_memory_allocated(device) / 1024**2
                           if device.type == "cuda" else None,
                           seed=seed, initial_parameters_sha256=initial_hash.hexdigest())
        if config.get("experiment") and (epoch_stats["nonfinite_loss_batches"] or
                                         epoch_stats["nonfinite_gradient_batches"]):
            train_logger.log_epoch(epoch, epoch_stats)
            raise FloatingPointError("Nonfinite training batch; see training_log.json")

        if torch.isnan(torch.tensor(loss_val)) or torch.isinf(torch.tensor(loss_val)):
            nan_count += 1
            print(f"  [!] NaN loss at epoch {epoch} (count={nan_count})")
            if os.path.exists(best_path):
                model.load_state_dict(torch.load(best_path, map_location=device))
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.5
                print(f"  [!] Reloaded best checkpoint, LR → {optimizer.param_groups[0]['lr']:.2e}")
            if nan_count >= 3:
                print("  [!] 3 NaN events — stopping early")
                break
            continue

        nan_count = 0

        marker = ""
        if loss_val < best_loss:
            best_loss = loss_val
            save_weights(model.state_dict(), best_path)
            epochs_no_improve = 0
            marker = " ✓ saved"
        else:
            epochs_no_improve += 1

        cur_lr = optimizer.param_groups[0]["lr"]
        train_logger.log_epoch(epoch, {"train_loss": loss_val, "best_loss": best_loss, "lr": cur_lr, **epoch_stats})
        print(f"  Epoch {epoch:3d}/{max_epoch} | loss={loss_val:.4f} | best={best_loss:.4f} | lr={cur_lr:.1e}{marker}")

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(loss_val)

        complete = epoch == max_epoch or epochs_no_improve >= patience
        save_training_state(model_dir, identity, model, optimizer, scheduler, epoch,
                            best_loss, epochs_no_improve, train_logger.history, complete)

        if epochs_no_improve >= patience:
            print(f"  [Early stop] no improvement for {patience} epochs")
            break

    if not os.path.exists(best_path) or best_loss == float("inf"):
        raise RuntimeError("Training produced no valid checkpoint")

    print(f"\n[✓] Training complete. Best loss={best_loss:.4f}")
    print(f"    Model saved to: {best_path}")

    train_logger.save_charts()

    return best_path


def _train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    grad_clip: float,
    device: torch.device,
    epoch: int = 0,
    max_epoch: int = 0,
    n_batches_total: int = 0,
    max_batches: int | None = None,
    stats: dict | None = None,
    telemetry: bool = False,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    stats = stats if stats is not None else {}
    stats.update(nonfinite_loss_batches=0, nonfinite_gradient_batches=0, optimizer_steps=0)
    gradients = GradientTelemetry(model) if telemetry else None
    batches = islice(loader, max_batches) if max_batches is not None else loader
    pbar = tqdm(batches, desc=f"  Epoch {epoch:3d}/{max_epoch}", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for x1, x2, y in pbar:
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        score = model(x1, x2).squeeze(-1)  # (B,)
        loss = criterion(score, y)

        if not torch.isfinite(loss):
            stats["nonfinite_loss_batches"] += 1
            continue

        loss.backward()
        gradients_finite = gradients.record() if gradients else True
        total_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if not gradients_finite or not torch.isfinite(total_norm):
            stats["nonfinite_gradient_batches"] += 1
            continue
        optimizer.step()
        stats["optimizer_steps"] += 1

        total_loss += loss.item()
        n_batches += 1
        avg_loss = total_loss / n_batches
        pbar.set_postfix(loss=f"{avg_loss:.4f}")

    pbar.close()

    if gradients:
        stats["gradient_norm_preclip"] = gradients.summary()
    if n_batches == 0:
        return float("nan")
    return total_loss / n_batches


def _freeze_bn(model: nn.Module):
    """Switch BatchNorm layers to eval mode; frozen running stats prevent BN stat drift that diverges SNN training."""
    from src.models.tdbn import ThresholdBatchNorm
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                          ThresholdBatchNorm)):
            m.eval()

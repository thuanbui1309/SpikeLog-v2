"""Conversion training for SpikeLog-v2: load s1 (LayerNorm), calibrate, convert norms, optionally fine-tune.

Modes (config["conversion"]["mode"]): finetune (LN->tdBN then fine-tune) or posttraining (LN->fixed affine, no training).
Invoked by run_variant.py when conversion is enabled.
"""

import os
import logging
import time
from itertools import islice

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from spikingjelly.activation_based import functional as sj_functional

from src.data.embedding import generate_event_vectors, load_event_vectors
from src.data.dataset import PairwiseTrainDataset, collate_train
from src.models.factory import create_model
from src.models.tdbn import ThresholdBatchNorm
from src.models.conversion import (
    calibrate_layernorms,
    replace_layernorms_with_tdbn,
    replace_layernorms_with_fixed_affine,
)
from src.utils.logger import TrainingLogger
from src.utils.common import seed_everything, get_device
from src.training.dependency import load_source_config, load_conversion_state
from src.training.checkpoint import (
    CHECKPOINT_NAME, load_training_state, restore_training_state, save_training_state,
    save_weights, training_identity,
)

log = logging.getLogger(__name__)


def train_convert(config: dict, project_root: str, resume: bool = True) -> str:
    """Conversion pipeline: load s1, calibrate LayerNorms, replace norms, then fine-tune or save directly."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    variant_cfg = config["variant"]
    convert_cfg = config["conversion"]

    dataset = ds_cfg["name"]
    variant_id = variant_cfg["id"]
    mode = convert_cfg["mode"]

    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    model_dir = os.path.join(project_root, "results", dataset, variant_id)
    os.makedirs(model_dir, exist_ok=True)

    source_variant = convert_cfg["source_variant"]
    source_path = os.path.join(
        project_root, "results", dataset, source_variant, "best_model.pth"
    )
    if not os.path.exists(source_path):
        raise FileNotFoundError(
            f"Source model not found: {source_path}\n"
            f"Train {source_variant} on {dataset} first."
        )

    # Load the source variant's config so the model matches its checkpoint architecture.
    source_config = load_source_config(config, project_root, source_variant)

    campaign = "source_checkpoint" in config
    device = get_device(config.get("device", "auto"))
    if campaign and not resume:
        checkpoint_path = os.path.join(model_dir, CHECKPOINT_NAME)
        if os.path.exists(checkpoint_path):
            os.unlink(checkpoint_path)
        conversion_path = os.path.join(model_dir, "conversion_state.pt")
        if os.path.exists(conversion_path):
            os.unlink(conversion_path)
    identity = training_identity(config, project_root) if campaign else None
    state = load_training_state(model_dir, config, project_root) if campaign and resume else None
    best_path = os.path.join(model_dir, "best_model.pth")
    conversion_path = os.path.join(model_dir, "conversion_state.pt")
    conversion_state = None
    if campaign and resume and os.path.exists(conversion_path):
        conversion_state = load_conversion_state(model_dir, config, project_root)
        if conversion_state["complete"]:
            save_weights(conversion_state["model"], best_path)
            save_weights(conversion_state["calibration"], os.path.join(model_dir, "calibration_stats.pth"))
            print("[resume] Post-training conversion already complete")
            return best_path
    if campaign:
        seed_everything(config.get("seed", train_cfg.get("seed", 42)))
    model = create_model(source_config).to(device)
    model.load_state_dict(torch.load(source_path, map_location=device))
    model.eval()

    print(f"[Convert] Source: {source_variant} loaded from {source_path}")
    print(f"[Convert] Mode: {mode}")

    vectors_file = generate_event_vectors(config, project_root)
    event_vectors = load_event_vectors(config, project_root)

    train_normal_file = os.path.join(output_dir, "train_normal.pkl")
    train_anomaly_file = os.path.join(output_dir, "train_anomaly.pkl")

    max_seq_len = data_cfg.get("window_size", 100)
    min_seq_len = data_cfg.get("min_seq_len", 1)

    train_ds = PairwiseTrainDataset(
        train_normal_file, train_anomaly_file, event_vectors, max_seq_len, min_seq_len
    )

    if campaign and (not train_ds.normal_seqs or not train_ds.anomaly_seqs):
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
    if campaign and (not len(loader) or train_cfg.get("max_epoch", 1) < 1 or
                     train_cfg.get("max_batches", 1) == 0):
        raise ValueError("Training requires positive epoch and batch budgets")

    n_cal = convert_cfg.get("calibration_batches", 100)
    print(f"\n[Step 1] Calibrating LayerNorm statistics ({n_cal} batches)...")
    pop_stats = (conversion_state["calibration"] if conversion_state is not None else
                 calibrate_layernorms(model, loader, device, n_batches=n_cal))
    if campaign and not all(torch.isfinite(value).all() for pair in pop_stats.values() for value in pair):
        raise FloatingPointError("Nonfinite calibration statistics")

    best_path = os.path.join(model_dir, "best_model.pth")

    if mode == "posttraining":
        print(f"\n[Step 2] Replacing LayerNorm -> FixedAffineNorm (no training)...")
        model = replace_layernorms_with_fixed_affine(model, pop_stats)
        model = model.to(device)
        save_weights(model.state_dict(), best_path)
        save_weights(pop_stats, os.path.join(model_dir, "calibration_stats.pth"))
        if campaign:
            save_weights({"version": 1, "identity": identity, "model": model.state_dict(),
                          "calibration": pop_stats, "complete": True}, conversion_path)
        print(f"\n[Done] Post-training conversion saved to: {best_path}")
        return best_path

    elif mode == "finetune":
        print(f"\n[Step 2] Replacing LayerNorm -> tdBN (warm-started)...")
        model = replace_layernorms_with_tdbn(model, pop_stats)
        model = model.to(device)

        if campaign:
            if conversion_state is not None:
                model.load_state_dict(conversion_state["model"])
            else:
                save_weights({"version": 1, "identity": identity, "model": model.state_dict(),
                              "calibration": pop_stats, "complete": False}, conversion_path)
            save_weights(pop_stats, os.path.join(model_dir, "calibration_stats.pth"))

        seed_everything(config.get("seed", train_cfg.get("seed", 42)) if campaign
                        else train_cfg.get("seed", 42))
        lr = train_cfg.get("lr", 1e-5)
        weight_decay = train_cfg.get("weight_decay", 0.01)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()
        grad_clip = train_cfg.get("grad_clip", 1.0)

        max_epoch = train_cfg.get("max_epoch", 20)
        patience = train_cfg.get("patience", 10)
        bn_freeze_epoch = train_cfg.get("bn_freeze_epoch", 0)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-7
        )

        train_logger = TrainingLogger(model_dir, variant_id)

        best_loss = float("inf")
        epochs_no_improve = 0
        nan_count = 0

        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n[Step 3] Fine-tuning ({max_epoch} epochs, lr={lr})")
        print(f"  params: {n_params:,}")
        print(f"  train pairs per epoch: {len(train_ds)}")

        start_epoch = 1
        if state is not None:
            restore_training_state(state, model, optimizer, scheduler, train_logger, best_path)
            best_loss, epochs_no_improve = state["best_loss"], state["epochs_no_improve"]
            start_epoch = state["epoch"] + 1
            if state["complete"]:
                print(f"[resume] Fine-tuning already complete at epoch {state['epoch']}")
                train_logger.save_charts()
                return best_path

        for epoch in range(start_epoch, max_epoch + 1):
            if bn_freeze_epoch > 0 and epoch == bn_freeze_epoch + 1:
                _freeze_bn(model)
                print(f"  [BN] Froze BatchNorm at epoch {epoch}")

            started = time.perf_counter()
            epoch_stats = {}
            loss_val = _finetune_epoch(
                model, loader, optimizer, criterion, grad_clip, device, epoch, max_epoch,
                max_batches=train_cfg.get("max_batches"), stats=epoch_stats, strict=campaign,
            )

            epoch_stats["epoch_seconds"] = time.perf_counter() - started
            if campaign and not torch.isfinite(torch.tensor(loss_val)):
                raise FloatingPointError("No finite fine-tuning batches")

            if torch.isnan(torch.tensor(loss_val)) or torch.isinf(torch.tensor(loss_val)):
                nan_count += 1
                print(f"  [!] NaN loss at epoch {epoch} (count={nan_count})")
                if os.path.exists(best_path):
                    model.load_state_dict(torch.load(best_path, map_location=device))
                    for pg in optimizer.param_groups:
                        pg["lr"] *= 0.5
                    print(f"  [!] Reloaded best, LR -> {optimizer.param_groups[0]['lr']:.2e}")
                if nan_count >= 3:
                    print("  [!] 3 NaN events -- stopping early")
                    break
                continue

            nan_count = 0

            marker = ""
            if loss_val < best_loss:
                best_loss = loss_val
                save_weights(model.state_dict(), best_path)
                epochs_no_improve = 0
                marker = " * saved"
            else:
                epochs_no_improve += 1

            cur_lr = optimizer.param_groups[0]["lr"]
            train_logger.log_epoch(epoch, {
                **epoch_stats,
                "train_loss": loss_val,
                "best_loss": best_loss,
                "lr": cur_lr,
            })
            print(f"  Epoch {epoch:3d}/{max_epoch} | loss={loss_val:.4f} | "
                  f"best={best_loss:.4f} | lr={cur_lr:.1e}{marker}")

            scheduler.step(loss_val)
            if campaign:
                save_training_state(model_dir, identity, model, optimizer, scheduler, epoch,
                                    best_loss, epochs_no_improve, train_logger.history,
                                    epoch == max_epoch or epochs_no_improve >= patience)

            if epochs_no_improve >= patience:
                print(f"  [Early stop] no improvement for {patience} epochs")
                break

        # Switch tdBN to running-stats mode for inference
        for m in model.modules():
            if isinstance(m, ThresholdBatchNorm):
                m.use_batch_stats = False

        save_weights(pop_stats, os.path.join(model_dir, "calibration_stats.pth"))
        train_logger.save_charts()

        print(f"\n[Done] Fine-tune conversion complete. Best loss={best_loss:.4f}")
        print(f"    Model saved to: {best_path}")
        return best_path

    else:
        raise ValueError(f"Unknown conversion mode: {mode!r} (expected 'finetune' or 'posttraining')")


def _finetune_epoch(model, loader, optimizer, criterion, grad_clip, device, epoch, max_epoch,
                    max_batches=None, stats=None, strict=False):
    """One epoch of fine-tuning the converted model."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    stats = stats if stats is not None else {}
    stats.update(optimizer_steps=0, nonfinite_loss_batches=0, nonfinite_gradient_batches=0)
    batches = islice(loader, max_batches) if max_batches is not None else loader
    pbar = tqdm(batches, desc=f"  Epoch {epoch:3d}/{max_epoch}", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for x1, x2, y in pbar:
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)

        optimizer.zero_grad()
        score = model(x1, x2).squeeze(-1)
        loss = criterion(score, y)

        if torch.isnan(loss) or torch.isinf(loss):
            stats["nonfinite_loss_batches"] += 1
            if strict:
                raise FloatingPointError("Nonfinite training loss")
            continue

        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if strict and not torch.isfinite(norm):
            stats["nonfinite_gradient_batches"] += 1
            raise FloatingPointError("Nonfinite training gradients")
        optimizer.step()
        if strict and not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all():
            raise FloatingPointError("Nonfinite training parameters")
        stats["optimizer_steps"] += 1

        total_loss += loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{total_loss/n_batches:.4f}")

    pbar.close()

    if n_batches == 0:
        return float("nan")
    return total_loss / n_batches


def _freeze_bn(model: nn.Module):
    """Switch all BN-like layers to eval mode (frozen running stats)."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, ThresholdBatchNorm)):
            m.eval()

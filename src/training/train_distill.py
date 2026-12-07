"""Knowledge distillation training for SpikeLog-v2 BSPN variants.

Frozen teacher s1 (SDSA + LayerNorm) guides student s2.1/s3.1 (SDSA + BSPN) via
L = (1-alpha)*L_task + alpha*L_distill, where L_distill matches encoder
representations to compensate for BSPN's coarser normalization. At inference the
student runs alone, keeping the architecture fully neuromorphic deployable.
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
from src.utils.logger import TrainingLogger
from src.utils.common import seed_everything, get_device
from src.training.dependency import load_source_config
from src.training.checkpoint import (
    CHECKPOINT_NAME, load_training_state, restore_training_state, save_training_state,
    save_weights, training_identity,
)

log = logging.getLogger(__name__)


def train_distill(config: dict, project_root: str, resume: bool = True):
    """Distillation training pipeline: load frozen teacher, train student, save best checkpoint."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    train_cfg = config["training"]
    variant_cfg = config["variant"]
    distill_cfg = config["distillation"]

    dataset = ds_cfg["name"]
    variant_id = variant_cfg["id"]

    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    model_dir = os.path.join(project_root, "results", dataset, variant_id)
    os.makedirs(model_dir, exist_ok=True)

    teacher_variant = distill_cfg["teacher_variant"]
    teacher_path = os.path.join(
        project_root, "results", dataset, teacher_variant, "best_model.pth"
    )
    if not os.path.exists(teacher_path):
        raise FileNotFoundError(
            f"Teacher model not found: {teacher_path}\n"
            f"Train {teacher_variant} on {dataset} first."
        )

    teacher_config = load_source_config(config, project_root, teacher_variant)

    campaign = "source_checkpoint" in config
    device = get_device(config.get("device", "auto"))
    if campaign and not resume:
        checkpoint_path = os.path.join(model_dir, CHECKPOINT_NAME)
        if os.path.exists(checkpoint_path):
            os.unlink(checkpoint_path)
    state = load_training_state(model_dir, config, project_root) if campaign and resume else None
    identity = training_identity(config, project_root) if campaign else None
    teacher = create_model(teacher_config).to(device)
    teacher.load_state_dict(torch.load(teacher_path, map_location=device))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    print(f"[Distill] Teacher: {teacher_variant} loaded from {teacher_path}")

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

    seed_everything(config.get("seed", train_cfg.get("seed", 42)) if campaign
                        else train_cfg.get("seed", 42))

    student = create_model(config).to(device)
    lr = train_cfg.get("lr", 5e-4)
    weight_decay = train_cfg.get("weight_decay", 0.01)
    optimizer = torch.optim.Adam(student.parameters(), lr=lr, weight_decay=weight_decay)
    task_criterion = nn.MSELoss()
    distill_loss_type = distill_cfg.get("loss_type", "mse")
    if distill_loss_type == "cosine":
        distill_criterion = _CosineLoss()
    else:
        distill_criterion = nn.MSELoss()
    grad_clip = train_cfg.get("grad_clip", 5.0)

    alpha = distill_cfg.get("alpha", 0.5)
    max_epoch = train_cfg.get("max_epoch", 50)
    patience = train_cfg.get("patience", 15)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )

    train_logger = TrainingLogger(model_dir, variant_id)
    best_path = os.path.join(model_dir, "best_model.pth")

    best_loss = float("inf")
    epochs_no_improve = 0
    nan_count = 0

    student_params = sum(p.numel() for p in student.parameters())
    teacher_params = sum(p.numel() for p in teacher.parameters())
    print(f"\n[Train] {variant_id} on {dataset} (distill from {teacher_variant})")
    print(f"  student params: {student_params:,} | teacher params: {teacher_params:,}")
    print(f"  alpha={alpha} (distill weight)")
    print(f"  train pairs per epoch: {len(train_ds)}")

    n_batches_total = len(loader)

    # Freezing BN to running stats after warmup prevents BN stat drift/divergence.
    bn_freeze_epoch = train_cfg.get("bn_freeze_epoch", 0)  # 0 = never freeze

    start_epoch = 1
    if state is not None:
        restore_training_state(state, student, optimizer, scheduler, train_logger, best_path)
        best_loss, epochs_no_improve = state["best_loss"], state["epochs_no_improve"]
        start_epoch = state["epoch"] + 1
        if state["complete"]:
            print(f"[resume] Distillation already complete at epoch {state['epoch']}")
            train_logger.save_charts()
            return best_path

    for epoch in range(start_epoch, max_epoch + 1):
        if bn_freeze_epoch > 0 and epoch == bn_freeze_epoch + 1:
            _freeze_bn(student)
            print(f"  [BN] Froze BatchNorm at epoch {epoch} (using running stats)")

        started = time.perf_counter()
        epoch_stats = {}
        loss_val, task_loss_val, distill_loss_val = _train_epoch_distill(
            student, teacher, loader, optimizer,
            task_criterion, distill_criterion, alpha,
            grad_clip, device, epoch, max_epoch,
            max_batches=train_cfg.get("max_batches"), stats=epoch_stats, strict=campaign,
        )

        epoch_stats["epoch_seconds"] = time.perf_counter() - started
        if campaign and not torch.isfinite(torch.tensor(loss_val)):
            raise FloatingPointError("No finite distillation training batches")

        if torch.isnan(torch.tensor(loss_val)) or torch.isinf(torch.tensor(loss_val)):
            nan_count += 1
            print(f"  [!] NaN loss at epoch {epoch} (count={nan_count})")
            if os.path.exists(best_path):
                student.load_state_dict(torch.load(best_path, map_location=device))
                for pg in optimizer.param_groups:
                    pg["lr"] *= 0.5
                print(f"  [!] Reloaded best, LR → {optimizer.param_groups[0]['lr']:.2e}")
            if nan_count >= 3:
                print("  [!] 3 NaN events — stopping early")
                break
            continue

        nan_count = 0

        marker = ""
        if loss_val < best_loss:
            best_loss = loss_val
            save_weights(student.state_dict(), best_path)
            epochs_no_improve = 0
            marker = " ✓ saved"
        else:
            epochs_no_improve += 1

        cur_lr = optimizer.param_groups[0]["lr"]
        train_logger.log_epoch(epoch, {
            **epoch_stats,
            "train_loss": loss_val,
            "task_loss": task_loss_val,
            "distill_loss": distill_loss_val,
            "best_loss": best_loss,
            "lr": cur_lr,
        })
        print(f"  Epoch {epoch:3d}/{max_epoch} | loss={loss_val:.4f} "
              f"(task={task_loss_val:.4f} distill={distill_loss_val:.4f}) | "
              f"best={best_loss:.4f} | lr={cur_lr:.1e}{marker}")

        scheduler.step(loss_val)
        if campaign:
            save_training_state(model_dir, identity, student, optimizer, scheduler, epoch,
                                best_loss, epochs_no_improve, train_logger.history,
                                epoch == max_epoch or epochs_no_improve >= patience)

        if epochs_no_improve >= patience:
            print(f"  [Early stop] no improvement for {patience} epochs")
            break

    print(f"\n[✓] Distillation training complete. Best loss={best_loss:.4f}")
    print(f"    Model saved to: {best_path}")

    train_logger.save_charts()
    return best_path


def _train_epoch_distill(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    task_criterion: nn.Module,
    distill_criterion: nn.Module,
    alpha: float,
    grad_clip: float,
    device: torch.device,
    epoch: int = 0,
    max_epoch: int = 0,
    max_batches: int | None = None,
    stats: dict | None = None,
    strict: bool = False,
) -> tuple[float, float, float]:
    """One epoch of distillation; returns (total_loss, task_loss, distill_loss) averages."""
    student.train()
    total_loss = 0.0
    total_task = 0.0
    total_distill = 0.0
    n_batches = 0

    stats = stats if stats is not None else {}
    stats.update(optimizer_steps=0, nonfinite_loss_batches=0, nonfinite_gradient_batches=0)
    batches = islice(loader, max_batches) if max_batches is not None else loader
    pbar = tqdm(batches, desc=f"  Epoch {epoch:3d}/{max_epoch}", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for x1, x2, y in pbar:
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        sj_functional.reset_net(student.encoder)
        s_r1 = student.encoder(x1)
        sj_functional.reset_net(student.encoder)
        s_r2 = student.encoder(x2)
        s_score = student.output_layer(torch.cat([s_r1, s_r2], dim=1)).squeeze(-1)

        with torch.no_grad():
            sj_functional.reset_net(teacher.encoder)
            t_r1 = teacher.encoder(x1)
            sj_functional.reset_net(teacher.encoder)
            t_r2 = teacher.encoder(x2)

        task_loss = task_criterion(s_score, y)
        distill_loss = (distill_criterion(s_r1, t_r1) + distill_criterion(s_r2, t_r2)) / 2
        loss = (1 - alpha) * task_loss + alpha * distill_loss

        if torch.isnan(loss) or torch.isinf(loss):
            stats["nonfinite_loss_batches"] += 1
            if strict:
                raise FloatingPointError("Nonfinite training loss")
            continue

        loss.backward()
        norm = nn.utils.clip_grad_norm_(student.parameters(), grad_clip)
        if strict and not torch.isfinite(norm):
            stats["nonfinite_gradient_batches"] += 1
            raise FloatingPointError("Nonfinite training gradients")
        optimizer.step()
        if strict and not torch.stack([torch.isfinite(p).all() for p in student.parameters()]).all():
            raise FloatingPointError("Nonfinite training parameters")
        stats["optimizer_steps"] += 1

        total_loss += loss.item()
        total_task += task_loss.item()
        total_distill += distill_loss.item()
        n_batches += 1
        pbar.set_postfix(loss=f"{total_loss/n_batches:.4f}")

    pbar.close()

    if n_batches == 0:
        return float("nan"), float("nan"), float("nan")
    return total_loss / n_batches, total_task / n_batches, total_distill / n_batches


def _freeze_bn(model: nn.Module):
    """Switch BN-like layers (incl. ThresholdBatchNorm) to eval mode using running stats."""
    from src.models.tdbn import ThresholdBatchNorm
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
                          ThresholdBatchNorm)):
            m.eval()


class _CosineLoss(nn.Module):
    """Cosine distillation loss: 1 - cosine_similarity (matches direction, not magnitude)."""
    def forward(self, student: torch.Tensor, teacher: torch.Tensor) -> torch.Tensor:
        return (1 - nn.functional.cosine_similarity(student, teacher, dim=-1)).mean()

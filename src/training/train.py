"""Pairwise ordered regression training for SpikeLog-v2.

MSE regression on pair scores with targets y in {0, 4, 8} for normal-normal,
normal-anomaly, and anomaly-anomaly pairs (inference: predict.py). On NaN loss,
reload best checkpoint and halve LR (SorLog distill.py pattern; matters for BSPN s2/s3).
"""

import os
import logging

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.embedding import generate_event_vectors, load_event_vectors
from src.data.dataset import PairwiseTrainDataset, collate_train
from src.models.factory import create_model
from src.utils.logger import TrainingLogger
from src.utils.common import seed_everything, get_device

log = logging.getLogger(__name__)


def train(config: dict, project_root: str):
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

    vectors_file = generate_event_vectors(config, project_root)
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

    batch_size = train_cfg.get("batch_size", 64)
    loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_train,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    seed_everything(train_cfg.get("seed", 42))
    device = get_device()

    model = create_model(config).to(device)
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

    train_logger = TrainingLogger(model_dir, variant_id)
    best_path = os.path.join(model_dir, "best_model.pth")

    best_loss = float("inf")
    epochs_no_improve = 0
    nan_count = 0

    print(f"\n[Train] {variant_id} on {dataset}")
    print(f"  model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  train pairs per epoch: {len(train_ds)}")

    n_batches_total = len(loader)

    bn_freeze_epoch = train_cfg.get("bn_freeze_epoch", 0)  # 0 = never freeze

    for epoch in range(1, max_epoch + 1):
        if bn_freeze_epoch > 0 and epoch == bn_freeze_epoch + 1:
            _freeze_bn(model)
            print(f"  [BN] Froze BatchNorm layers at epoch {epoch} (using running stats)")

        loss_val = _train_epoch(model, loader, optimizer, criterion, grad_clip, device,
                                epoch, max_epoch, n_batches_total)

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
            torch.save(model.state_dict(), best_path)
            epochs_no_improve = 0
            marker = " ✓ saved"
        else:
            epochs_no_improve += 1

        cur_lr = optimizer.param_groups[0]["lr"]
        train_logger.log_epoch(epoch, {"train_loss": loss_val, "best_loss": best_loss, "lr": cur_lr})
        print(f"  Epoch {epoch:3d}/{max_epoch} | loss={loss_val:.4f} | best={best_loss:.4f} | lr={cur_lr:.1e}{marker}")

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(loss_val)

        if epochs_no_improve >= patience:
            print(f"  [Early stop] no improvement for {patience} epochs")
            break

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
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc=f"  Epoch {epoch:3d}/{max_epoch}", leave=False,
                bar_format="{l_bar}{bar:30}{r_bar}")

    for x1, x2, y in pbar:
        x1 = x1.to(device)
        x2 = x2.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        score = model(x1, x2).squeeze(-1)  # (B,)
        loss = criterion(score, y)

        if torch.isnan(loss) or torch.isinf(loss):
            continue

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        avg_loss = total_loss / n_batches
        pbar.set_postfix(loss=f"{avg_loss:.4f}")

    pbar.close()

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

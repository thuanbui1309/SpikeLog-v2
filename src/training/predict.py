"""Pairwise anomaly prediction for SpikeLog-v2.

Scores each test sample against normal/anomalous references, then grid-searches
the threshold that maximizes F1. Reference: SpikeLog (Qi et al., IEEE TKDE 2024),
predict_pairwised().
"""

import os
import json
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score
from tqdm import tqdm

from src.data.embedding import load_event_vectors
from src.data.dataset import PairwiseTestDataset, collate_test
from src.models.factory import create_model
from src.utils.common import get_device, seed_everything

log = logging.getLogger(__name__)


def _load_converted_model(config, best_path, device, project_root):
    """Load a converted model: rebuild the source LayerNorm architecture, reapply
    the FixedAffineNorm/tdBN replacements, then load the saved weights."""
    from src.utils.common import load_config
    from src.models.conversion import (
        replace_layernorms_with_tdbn,
        replace_layernorms_with_fixed_affine,
    )

    convert_cfg = config["conversion"]
    mode = convert_cfg["mode"]
    source_variant = convert_cfg["source_variant"]

    source_variant_yaml = os.path.join(
        project_root, "configs", "variants", f"{source_variant}.yaml"
    )
    ds_name = config["dataset"]["name"]
    source_config = load_config(
        os.path.join(project_root, "configs", "base.yaml"),
        source_variant_yaml,
        os.path.join(project_root, "configs", "datasets", f"{ds_name}.yaml"),
    )
    model = create_model(source_config).to(device)

    # LayerNorm positions must be captured before replacement
    ln_names = [name for name, m in model.named_modules() if isinstance(m, nn.LayerNorm)]
    D = next(m.normalized_shape[0] for m in model.modules() if isinstance(m, nn.LayerNorm))

    # Dummy stats only shape the architecture; real weights are loaded afterward
    dummy_stats = {name: (torch.zeros(D), torch.ones(D)) for name in ln_names}

    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        if mode == "posttraining":
            model = replace_layernorms_with_fixed_affine(model, dummy_stats)
        elif mode == "finetune":
            model = replace_layernorms_with_tdbn(model, dummy_stats)

    model = model.to(device)
    model.load_state_dict(torch.load(best_path, map_location=device))
    return model


def predict(config: dict, project_root: str):
    """Run anomaly detection on the test set, search the best threshold, and save
    results/scores/charts. Returns a metrics dict (precision, recall, f1, threshold)."""
    ds_cfg = config["dataset"]
    data_cfg = config["data"]
    variant_cfg = config["variant"]

    dataset = ds_cfg["name"]
    variant_id = variant_cfg["id"]

    output_dir = os.path.join(project_root, data_cfg["output_dir"], dataset)
    model_dir = os.path.join(project_root, "results", dataset, variant_id)
    best_path = os.path.join(model_dir, "best_model.pth")

    if not os.path.exists(best_path):
        raise FileNotFoundError(f"No trained model at {best_path}. Run training first.")

    seed_everything(config.get("seed", 42))
    device = get_device(config.get("device", "auto"))
    event_vectors = load_event_vectors(config, project_root)

    max_seq_len = data_cfg.get("window_size", 100)
    n_cmp = data_cfg.get("n_comparisons", 30)

    test_file = os.path.join(output_dir, "test.pkl")
    train_normal_file = os.path.join(output_dir, "train_normal.pkl")
    train_anomaly_file = os.path.join(output_dir, "train_anomaly.pkl")

    test_ds = PairwiseTestDataset(
        test_file, train_normal_file, train_anomaly_file,
        event_vectors, n_cmp, max_seq_len
    )

    limit = config.get("detection", {}).get("max_samples")
    if limit is not None:
        test_ds = Subset(test_ds, range(min(limit, len(test_ds))))
    if not len(test_ds):
        raise ValueError("Empty test dataset")
    batch_size = config["training"].get("batch_size", 64)
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_test,
        num_workers=config["training"].get("num_workers", 2),
        pin_memory=True,
    )

    # Conversion variants need the rebuild-and-replace load path
    if config.get("conversion", {}).get("enabled", False):
        model = _load_converted_model(config, best_path, device, project_root)
    else:
        model = create_model(config).to(device)
        model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()

    print(f"\n[Predict] {variant_id} on {dataset} | {len(test_ds)} test samples")

    all_scores = []
    all_labels = []

    with torch.no_grad():
        for x_test, x_anom, x_norm, labels in tqdm(loader, desc="Scoring"):
            x_test = x_test.to(device)          # (B, T, D)
            x_anom = x_anom.to(device)          # (B, n_cmp, ref_T, D)
            x_norm = x_norm.to(device)          # (B, n_cmp, ref_T, D)

            B = x_test.size(0)
            scores_anom = _batch_compare(model, x_test, x_anom, device)
            scores_norm = _batch_compare(model, x_test, x_norm, device)

            # Average of both pairwise scores, matching original SpikeLog
            anomaly_score = (scores_anom + scores_norm) / 2
            all_scores.extend(anomaly_score.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    if not np.isfinite(all_scores).all():
        raise FloatingPointError("Nonfinite prediction scores")

    threshold_beta = config.get("detection", {}).get("threshold_beta", 1.0)
    best_f1, best_prec, best_rec, best_thresh = _threshold_search(
        all_scores, all_labels, beta=threshold_beta
    )

    best_preds = (all_scores >= best_thresh).astype(int)
    tp = int(((best_preds == 1) & (all_labels == 1)).sum())
    tn = int(((best_preds == 0) & (all_labels == 0)).sum())
    fp = int(((best_preds == 1) & (all_labels == 0)).sum())
    fn = int(((best_preds == 0) & (all_labels == 1)).sum())

    specificity = tn / max(tn + fp, 1)

    print(f"\n  Results:")
    print(f"    Threshold:   {best_thresh:.4f}")
    print(f"    Precision:   {best_prec:.4f}")
    print(f"    Recall:      {best_rec:.4f}")
    print(f"    F1:          {best_f1:.4f}")
    print(f"    Specificity: {specificity:.4f}")
    print(f"    TP={tp}  TN={tn}  FP={fp}  FN={fn}")

    results = {
        "threshold_protocol": "legacy_test_optimized",
        "smoke": config.get("experiment", {}).get("kind") == "smoke",
        "precision": float(best_prec),
        "recall": float(best_rec),
        "f1": float(best_f1),
        "specificity": float(specificity),
        "threshold": float(best_thresh),
        "n_test": len(all_labels),
        "n_anomaly": int(all_labels.sum()),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }
    with open(os.path.join(model_dir, "detection_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    np.savez(os.path.join(model_dir, "scores.npz"),
             scores=all_scores, labels=all_labels)

    from src.utils.logger import save_detection_chart
    save_detection_chart(model_dir, variant_id, results, all_scores, all_labels)

    return results


def _batch_compare(
    model: nn.Module,
    x_test: torch.Tensor,
    x_refs: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Mean pairwise score between each test sample and its reference set.

    Args:
        x_test : (B, T, D)
        x_refs : (B, n_cmp, ref_T, D)
    Returns:
        (B,) mean score over the n_cmp comparisons.
    """
    B, n_cmp, ref_T, D = x_refs.shape
    T = x_test.size(1)

    # Flatten the n_cmp comparisons into the batch dim: (B*n_cmp, T, D)
    x_test_expanded = x_test.unsqueeze(1).expand(B, n_cmp, T, D)
    x_test_flat = x_test_expanded.reshape(B * n_cmp, T, D)
    x_refs_flat = x_refs.reshape(B * n_cmp, ref_T, D)

    scores = model(x_test_flat, x_refs_flat).squeeze(-1)  # (B*n_cmp,)
    scores = scores.reshape(B, n_cmp)
    return scores.mean(dim=1)


def _threshold_search(
    scores: np.ndarray,
    labels: np.ndarray,
    n_thresholds: int = 200,
    beta: float = 1.0,
) -> tuple[float, float, float, float]:
    """Grid-search thresholds to maximize F-beta (beta=1 balanced, beta=2 recall-weighted).

    Returns (best_f1, best_precision, best_recall, best_threshold).
    """
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)
    best_score = 0.0
    best_f1 = 0.0
    best_prec = 0.0
    best_rec = 0.0
    best_thresh = thresholds[0]

    for thresh in thresholds:
        preds = (scores >= thresh).astype(int)
        if preds.sum() == 0:
            continue
        score = fbeta_score(labels, preds, beta=beta, zero_division=0)
        if score > best_score:
            best_score = score
            best_f1 = f1_score(labels, preds, zero_division=0)
            best_prec = precision_score(labels, preds, zero_division=0)
            best_rec = recall_score(labels, preds, zero_division=0)
            best_thresh = thresh

    return best_f1, best_prec, best_rec, best_thresh

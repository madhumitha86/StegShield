"""Training and threshold calibration script for StegShield EfficientNet-B2.

Strictly trains on ``split == "train"`` and validates/calibrates on ``split == "val"``
from ``data/splits.csv``, verifying zero leakage with ``test`` / ``ood_test`` / ``alaska2``
rows and zero train/val ``group_id`` overlap.

Saves:
    - Best checkpoint (by validation ALASKA2 Weighted ROC-AUC) to
      ``config.MODEL_CHECKPOINT_PATH``.
    - Calibrated risk thresholds (``medium_risk`` and ``high_risk``) to
      ``config.CALIBRATED_THRESHOLDS_PATH`` with ``checkpoint_path`` stored
      relative to ``config.REPO_ROOT``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

# Ensure repository root is importable when executed as ``python models/train.py``.
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT_FALLBACK = _THIS_FILE.parent.parent
if str(_REPO_ROOT_FALLBACK) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT_FALLBACK))

from config import (
    CALIBRATED_THRESHOLDS_PATH,
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_CHECKPOINT_PATH,
    NUM_CLASSES,
    REPO_ROOT,
    SPLITS_CSV_PATH,
)
from models.dataset import (
    NUM_QF_BUCKETS,
    QF_BUCKET_NAMES,
    StegShieldDataset,
    create_dataloader,
)
from models.efficientnet_stego import (
    EfficientNetB2Stego,
    StegShieldLoss,
    alaska_weighted_auc,
    compute_roc_auc_safe,
    load_checkpoint,
    predict_batch,
)

ALLOWED_SPLITS: Set[str] = {"train", "val"}
FORBIDDEN_SPLITS: Set[str] = {"test", "ood_test", "alaska2"}

_PATH_COLUMNS: Tuple[str, ...] = ("image_path", "filepath", "file_path", "path")
_SPLIT_COLUMNS: Tuple[str, ...] = ("split", "subset", "fold")
_GROUP_COLUMNS: Tuple[str, ...] = ("group_id",)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_column(fieldnames: Sequence[str], candidates: Sequence[str], label: str) -> str:
    """Find the first matching CSV column name (case-insensitive)."""
    lookup = {name.strip().lower(): name for name in fieldnames if name}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    raise ValueError(
        f"Required {label} column not found in splits CSV header. "
        f"Expected one of {list(candidates)}, got {list(fieldnames)}."
    )


def _normalize_path(raw_path: str, repo_root: Path) -> str:
    """Resolve an image path relative to ``repo_root`` and return a normalized string."""
    p = Path(raw_path.strip())
    if not p.is_absolute():
        p = repo_root / p
    return os.path.normpath(str(p.resolve(strict=False)))


def _relative_to_repo_root(path: Union[str, Path], repo_root: Union[str, Path]) -> str:
    """Return a POSIX-style path relative to ``repo_root``."""
    target = Path(path).resolve(strict=False)
    root = Path(repo_root).resolve(strict=False)
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return Path(os.path.relpath(str(target), str(root))).as_posix()


def validate_splits_no_leakage(
    splits_csv: Union[str, Path],
    repo_root: Union[str, Path],
) -> Dict[str, Any]:
    """Validate ``splits.csv`` for strict train/val isolation and zero ``group_id`` overlap.

    Permits held-out rows (``test``, ``ood_test``, ``alaska2``) to exist in the CSV file
    itself while verifying they are strictly excluded from train/val paths and groups.
    """
    csv_path = Path(splits_csv)
    root = Path(repo_root)
    if not csv_path.exists():
        raise FileNotFoundError(f"Splits CSV not found: {csv_path}")

    train_groups: Set[str] = set()
    val_groups: Set[str] = set()
    train_paths: Set[str] = set()
    val_paths: Set[str] = set()
    heldout_paths: Set[str] = set()
    split_counts: Counter = Counter()

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Splits CSV has no header row: {csv_path}")

        split_col = _resolve_column(reader.fieldnames, _SPLIT_COLUMNS, label="split")
        path_col = _resolve_column(reader.fieldnames, _PATH_COLUMNS, label="image path")
        group_col = _resolve_column(reader.fieldnames, _GROUP_COLUMNS, label="group_id")

        for row_idx, row in enumerate(reader, start=2):
            row_split = str(row.get(split_col, "")).strip().lower()
            raw_path = str(row.get(path_col, "")).strip()
            if not raw_path:
                raise ValueError(f"Empty image path at CSV line {row_idx} in {csv_path}.")
            norm_path = _normalize_path(raw_path, root)
            split_counts[row_split] += 1

            if row_split in ALLOWED_SPLITS:
                raw_group = str(row.get(group_col, "")).strip()
                if not raw_group or raw_group.lower() in {"nan", "none", "null"}:
                    raise ValueError(
                        f"Missing group_id for split={row_split!r} at CSV line {row_idx}."
                    )
                if row_split == "train":
                    train_groups.add(raw_group)
                    train_paths.add(norm_path)
                else:
                    val_groups.add(raw_group)
                    val_paths.add(norm_path)
            else:
                heldout_paths.add(norm_path)

    assert split_counts["train"] > 0, f"No split=='train' rows found in {csv_path}."
    assert split_counts["val"] > 0, f"No split=='val' rows found in {csv_path}."

    # Verify zero train/val group_id overlap.
    group_overlap = train_groups & val_groups
    assert len(group_overlap) == 0, (
        f"Data leakage detected: {len(group_overlap)} overlapping group_id(s) between "
        f"train and val (examples: {sorted(group_overlap)[:5]})."
    )

    # Verify zero image path overlap between train, val, and any held-out rows.
    tv_path_overlap = train_paths & val_paths
    assert len(tv_path_overlap) == 0, (
        f"Data leakage detected: {len(tv_path_overlap)} overlapping image path(s) between "
        f"train and val."
    )
    train_heldout_overlap = train_paths & heldout_paths
    assert len(train_heldout_overlap) == 0, (
        f"Data leakage detected: {len(train_heldout_overlap)} train path(s) also appear in "
        f"held-out splits."
    )
    val_heldout_overlap = val_paths & heldout_paths
    assert len(val_heldout_overlap) == 0, (
        f"Data leakage detected: {len(val_heldout_overlap)} val path(s) also appear in "
        f"held-out splits."
    )

    return {
        "train_count": split_counts["train"],
        "val_count": split_counts["val"],
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "ignored_splits": {
            name: count for name, count in split_counts.items() if name not in ALLOWED_SPLITS
        },
        "heldout_paths": heldout_paths,
        "train_paths": train_paths,
        "val_paths": val_paths,
    }


def verify_dataloader_isolation(
    train_loader: DataLoader,
    val_loader: DataLoader,
    split_audit: Dict[str, Any],
    repo_root: Union[str, Path],
) -> None:
    """Assert constructed train/val DataLoaders contain zero forbidden/held-out rows."""
    root = Path(repo_root)
    train_ds = train_loader.dataset
    val_ds = val_loader.dataset

    assert isinstance(train_ds, StegShieldDataset) and isinstance(val_ds, StegShieldDataset)
    assert train_ds.split == "train", f"Expected train split, got {train_ds.split!r}."
    assert val_ds.split == "val", f"Expected val split, got {val_ds.split!r}."
    assert train_ds.split not in FORBIDDEN_SPLITS
    assert val_ds.split not in FORBIDDEN_SPLITS

    loaded_train_paths = {_normalize_path(str(p), root) for p in train_ds.paths}
    loaded_val_paths = {_normalize_path(str(p), root) for p in val_ds.paths}
    heldout_paths: Set[str] = split_audit["heldout_paths"]

    assert len(loaded_train_paths) == split_audit["train_count"], (
        f"Train dataset size mismatch: loaded {len(loaded_train_paths)} unique paths, "
        f"expected {split_audit['train_count']}."
    )
    assert len(loaded_val_paths) == split_audit["val_count"], (
        f"Val dataset size mismatch: loaded {len(loaded_val_paths)} unique paths, "
        f"expected {split_audit['val_count']}."
    )
    assert not (loaded_train_paths & loaded_val_paths), "Train/val path overlap after loading."
    assert not (loaded_train_paths & heldout_paths), "Held-out row leaked into train loader."
    assert not (loaded_val_paths & heldout_paths), "Held-out row leaked into val loader."
    assert loaded_train_paths == split_audit["train_paths"], "Unexpected row in train loader."
    assert loaded_val_paths == split_audit["val_paths"], "Unexpected row in val loader."


def _compute_roc_with_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve (fpr, tpr, thresholds) at distinct score cutoffs.

    Matches ``score >= thresholds[i]`` decision rule with sentinel ``inf`` removed
    so every returned threshold is a finite score value.
    """
    labels = np.asarray(y_true, dtype=np.int64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()

    if labels.size != scores.size or labels.size == 0:
        raise ValueError("y_true and y_score must be non-empty and equal length.")
    if np.unique(labels).size < 2:
        raise ValueError("Cannot calibrate thresholds with fewer than two classes in val set.")

    order = np.argsort(scores, kind="mergesort")[::-1]
    y_sorted = labels[order]
    s_sorted = scores[order]

    distinct_indices = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.concatenate([distinct_indices, np.array([y_sorted.size - 1])])

    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idxs]
    fps = (1 + threshold_idxs).astype(np.float64) - tps

    tpr = tps / tps[-1]
    fpr = fps / fps[-1]
    thresholds = s_sorted[threshold_idxs]
    return fpr, tpr, thresholds


def calibrate_thresholds(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_tpr: float = 0.85,
    max_fpr: float = 0.05,
    medium_strategy: str = "tpr_target",
) -> Dict[str, Any]:
    """Calibrate ``medium_risk`` and ``high_risk`` probability thresholds strictly on val predictions.

    - ``medium_risk``:
        * If ``medium_strategy == "tpr_target"`` (default): highest threshold achieving
          ``TPR >= target_tpr`` (minimizing FPR); falls back to Youden's J if no point
          achieves ``target_tpr`` with ``FPR < 1.0``.
        * If ``medium_strategy == "youden"``: threshold maximizing Youden's J (``TPR - FPR``).
    - ``high_risk``:
        * Lowest threshold achieving ``FPR <= max_fpr`` (maximizing TPR); falls back to
          the point with minimum available FPR if no point meets ``max_fpr``.
    """
    if not (0.0 < target_tpr <= 1.0):
        raise ValueError(f"target_tpr must be in (0, 1], got {target_tpr}.")
    if not (0.0 <= max_fpr < 1.0):
        raise ValueError(f"max_fpr must be in [0, 1), got {max_fpr}.")
    if medium_strategy not in {"tpr_target", "youden"}:
        raise ValueError(
            f"medium_strategy must be 'tpr_target' or 'youden', got {medium_strategy!r}."
        )

    fpr, tpr, thresholds = _compute_roc_with_thresholds(y_true, y_score)
    youden_j = tpr - fpr

    # Youden's J optimal point (tie-break: higher TPR, then lower FPR).
    best_youden_idx = int(
        np.lexsort((fpr, -tpr, -youden_j))[0]
    )
    youden_info = {
        "threshold": float(np.clip(thresholds[best_youden_idx], 0.0, 1.0)),
        "tpr": float(tpr[best_youden_idx]),
        "fpr": float(fpr[best_youden_idx]),
        "youden_j": float(youden_j[best_youden_idx]),
    }

    # Medium-risk threshold selection.
    medium_method = medium_strategy
    if medium_strategy == "tpr_target":
        candidates = np.where((tpr >= target_tpr) & (fpr < 1.0))[0]
        if candidates.size > 0:
            # Lowest FPR, then highest TPR, then highest threshold.
            ranked = sorted(
                candidates.tolist(),
                key=lambda i: (fpr[i], -tpr[i], -thresholds[i]),
            )
            med_idx = ranked[0]
            medium_method = f"tpr_ge_{target_tpr:.2f}"
        else:
            med_idx = best_youden_idx
            medium_method = "youden_j_fallback"
    else:
        med_idx = best_youden_idx
        medium_method = "youden_j"

    medium_threshold = float(np.clip(thresholds[med_idx], 0.0, 1.0))
    medium_info = {
        "method": medium_method,
        "target_tpr": float(target_tpr),
        "threshold": medium_threshold,
        "tpr": float(tpr[med_idx]),
        "fpr": float(fpr[med_idx]),
        "youden_j": float(youden_j[med_idx]),
    }

    # High-risk threshold selection (FPR <= max_fpr, maximize TPR).
    high_candidates = np.where(fpr <= max_fpr)[0]
    if high_candidates.size > 0:
        ranked_high = sorted(
            high_candidates.tolist(),
            key=lambda i: (-tpr[i], fpr[i], -thresholds[i]),
        )
        high_idx = ranked_high[0]
        high_method = f"fpr_le_{max_fpr:.2f}"
    else:
        # No score cutoff achieves max_fpr; pick minimum FPR (then highest threshold).
        ranked_high = sorted(
            range(len(thresholds)),
            key=lambda i: (fpr[i], -tpr[i], -thresholds[i]),
        )
        high_idx = ranked_high[0]
        high_method = "min_fpr_fallback"

    high_threshold = float(np.clip(thresholds[high_idx], 0.0, 1.0))
    high_info = {
        "method": high_method,
        "max_fpr": float(max_fpr),
        "threshold": high_threshold,
        "tpr": float(tpr[high_idx]),
        "fpr": float(fpr[high_idx]),
    }

    # Enforce monotonic ordering so risk bands [0, medium), [medium, high), [high, 1] are valid.
    reordered = False
    if high_threshold < medium_threshold:
        reordered = True
        high_threshold = medium_threshold
        high_info["threshold"] = high_threshold
        preds = (np.asarray(y_score, dtype=np.float64) >= high_threshold).astype(np.int64)
        labels = np.asarray(y_true, dtype=np.int64)
        pos_total = max(int(np.sum(labels == 1)), 1)
        neg_total = max(int(np.sum(labels == 0)), 1)
        high_info["tpr"] = float(np.sum((preds == 1) & (labels == 1)) / pos_total)
        high_info["fpr"] = float(np.sum((preds == 1) & (labels == 0)) / neg_total)
        high_info["method"] = f"{high_info['method']}_clamped_to_medium"

    return {
        "medium_risk": medium_threshold,
        "high_risk": high_threshold,
        "medium_risk_percent": medium_threshold * 100.0,
        "high_risk_percent": high_threshold * 100.0,
        "details": {
            "medium_risk": medium_info,
            "high_risk": high_info,
            "youden_optimal": youden_info,
            "thresholds_reordered": reordered,
        },
    }


def _create_grad_scaler(use_amp: bool) -> Any:
    """Create a CUDA AMP GradScaler compatible with PyTorch 2.0–2.6+."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)


def _autocast_ctx(device: torch.device, use_amp: bool) -> Any:
    """Return an autocast context manager compatible with PyTorch 2.0–2.6+."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: StegShieldLoss,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> Dict[str, float]:
    """Run one training epoch and return average losses and accuracies."""
    model.train()
    total_loss = 0.0
    total_bin_loss = 0.0
    total_cls_loss = 0.0
    bin_correct = 0
    cls_correct = 0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device=device, non_blocking=True)
        binary_targets = batch["binary_label"].to(device=device, non_blocking=True)
        class_targets = batch["class_label"].to(device=device, non_blocking=True)
        bsz = images.size(0)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_ctx(device, use_amp):
            outputs = model(images)
            loss_dict = criterion(outputs, binary_targets, class_targets)
            loss = loss_dict["loss"]

        scaler.scale(loss).backward()
        if grad_clip > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        total_loss += float(loss.detach().item()) * bsz
        total_bin_loss += float(loss_dict["binary_loss"].detach().item()) * bsz
        total_cls_loss += float(loss_dict["class_loss"].detach().item()) * bsz

        with torch.no_grad():
            bin_preds = (outputs["stego_prob"] >= 0.5).to(dtype=binary_targets.dtype)
            bin_correct += int((bin_preds == binary_targets).sum().item())
            cls_correct += int((outputs["predicted_class"] == class_targets).sum().item())
        num_samples += bsz

    denom = max(num_samples, 1)
    return {
        "loss": total_loss / denom,
        "binary_loss": total_bin_loss / denom,
        "class_loss": total_cls_loss / denom,
        "binary_accuracy": bin_correct / denom,
        "class_accuracy": cls_correct / denom,
        "num_samples": float(num_samples),
    }


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: StegShieldLoss,
    device: torch.device,
    use_amp: bool,
    use_tta: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate ``model`` on validation loader and return metrics + raw predictions."""
    model.eval()
    total_loss = 0.0
    total_bin_loss = 0.0
    total_cls_loss = 0.0
    num_samples = 0

    all_bin_true: List[np.ndarray] = []
    all_bin_score: List[np.ndarray] = []
    all_cls_true: List[np.ndarray] = []
    all_cls_pred: List[np.ndarray] = []
    all_qf_buckets: List[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device=device, non_blocking=True)
            binary_targets = batch["binary_label"].to(device=device, non_blocking=True)
            class_targets = batch["class_label"].to(device=device, non_blocking=True)
            qf_buckets = batch["qf_bucket"]
            bsz = images.size(0)

            with _autocast_ctx(device, use_amp):
                outputs = predict_batch(model, images, device=device, use_tta=use_tta)
                loss_dict = criterion(outputs, binary_targets, class_targets)

            total_loss += float(loss_dict["loss"].item()) * bsz
            total_bin_loss += float(loss_dict["binary_loss"].item()) * bsz
            total_cls_loss += float(loss_dict["class_loss"].item()) * bsz
            num_samples += bsz

            all_bin_true.append(binary_targets.detach().cpu().numpy().astype(np.int64))
            all_bin_score.append(outputs["stego_prob"].detach().cpu().numpy().astype(np.float64))
            all_cls_true.append(class_targets.detach().cpu().numpy().astype(np.int64))
            all_cls_pred.append(outputs["predicted_class"].detach().cpu().numpy().astype(np.int64))
            all_qf_buckets.append(qf_buckets.detach().cpu().numpy().astype(np.int64))

    y_true = np.concatenate(all_bin_true, axis=0) if all_bin_true else np.empty(0, dtype=np.int64)
    y_score = np.concatenate(all_bin_score, axis=0) if all_bin_score else np.empty(0, dtype=np.float64)
    c_true = np.concatenate(all_cls_true, axis=0) if all_cls_true else np.empty(0, dtype=np.int64)
    c_pred = np.concatenate(all_cls_pred, axis=0) if all_cls_pred else np.empty(0, dtype=np.int64)
    qf_arr = np.concatenate(all_qf_buckets, axis=0) if all_qf_buckets else np.empty(0, dtype=np.int64)

    denom = max(num_samples, 1)
    weighted_auc = alaska_weighted_auc(y_true, y_score)
    roc_auc = compute_roc_auc_safe(y_true, y_score)
    bin_acc = float(np.mean((y_score >= 0.5).astype(np.int64) == y_true)) if num_samples else 0.0
    cls_acc = float(np.mean(c_pred == c_true)) if num_samples else 0.0

    per_qf_metrics: Dict[str, Dict[str, Any]] = {}
    for bucket_id in range(NUM_QF_BUCKETS):
        mask = qf_arr == bucket_id
        count = int(np.sum(mask))
        if count == 0:
            continue
        b_wauc = alaska_weighted_auc(y_true[mask], y_score[mask])
        b_auc = compute_roc_auc_safe(y_true[mask], y_score[mask])
        b_bin_acc = float(np.mean((y_score[mask] >= 0.5).astype(np.int64) == y_true[mask]))
        b_cls_acc = float(np.mean(c_pred[mask] == c_true[mask]))
        per_qf_metrics[QF_BUCKET_NAMES[bucket_id]] = {
            "bucket_id": bucket_id,
            "num_samples": count,
            "weighted_auc": None if not math.isfinite(b_wauc) else b_wauc,
            "roc_auc": None if not math.isfinite(b_auc) else b_auc,
            "binary_accuracy": b_bin_acc,
            "class_accuracy": b_cls_acc,
        }

    metrics: Dict[str, Any] = {
        "loss": total_loss / denom,
        "binary_loss": total_bin_loss / denom,
        "class_loss": total_cls_loss / denom,
        "weighted_auc": weighted_auc,
        "roc_auc": roc_auc,
        "binary_accuracy": bin_acc,
        "class_accuracy": cls_acc,
        "num_samples": int(num_samples),
        "per_qf_metrics": per_qf_metrics,
    }
    predictions = {
        "y_true": y_true,
        "y_score": y_score,
        "class_true": c_true,
        "class_pred": c_pred,
        "qf_buckets": qf_arr,
    }
    return metrics, predictions


def _save_checkpoint_atomic(payload: Dict[str, Any], checkpoint_path: Path) -> None:
    """Write checkpoint atomically to avoid partial/corrupted files."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(checkpoint_path))


def _save_json_atomic(payload: Dict[str, Any], output_path: Path) -> None:
    """Write JSON artifact atomically with clean formatting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(str(tmp_path), str(output_path))


def _sanitize_metrics_for_json(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Convert non-finite float values (NaN/Inf) to ``None`` for strict JSON output."""
    cleaned: Dict[str, Any] = {}
    for key, value in metrics.items():
        if isinstance(value, float) and not math.isfinite(value):
            cleaned[key] = None
        elif isinstance(value, dict):
            cleaned[key] = _sanitize_metrics_for_json(value)
        else:
            cleaned[key] = value
    return cleaned


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train EfficientNetB2Stego on train/val splits and calibrate thresholds."
    )
    parser.add_argument("--splits-csv", type=Path, default=Path(SPLITS_CSV_PATH))
    parser.add_argument("--checkpoint-path", type=Path, default=Path(MODEL_CHECKPOINT_PATH))
    parser.add_argument(
        "--thresholds-path", type=Path, default=Path(CALIBRATED_THRESHOLDS_PATH)
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--drop-rate", type=float, default=0.3)
    parser.add_argument("--drop-path-rate", type=float, default=0.2)
    parser.add_argument("--binary-weight", type=float, default=1.0)
    parser.add_argument("--class-weight", type=float, default=1.0)
    parser.add_argument("--binary-label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-label-smoothing", type=float, default=0.05)
    parser.add_argument("--target-tpr", type=float, default=0.85)
    parser.add_argument("--max-fpr", type=float, default=0.05)
    parser.add_argument(
        "--medium-strategy",
        choices=("tpr_target", "youden"),
        default="tpr_target",
        help="Strategy for calibrating medium_risk threshold (default: tpr_target >= 0.85).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-qf-sampler", action="store_true")
    parser.add_argument(
        "--eval-tta",
        action="store_true",
        help="Use 4-way dihedral TTA when recalibrating thresholds on the best checkpoint.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    set_seed(args.seed)

    repo_root = Path(REPO_ROOT)
    splits_csv = Path(args.splits_csv)
    checkpoint_path = Path(args.checkpoint_path)
    thresholds_path = Path(args.thresholds_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda") and (not args.no_amp)

    print(f"[StegShield] Device: {device} | CUDA AMP: {use_amp}")
    print(f"[StegShield] Auditing splits CSV: {splits_csv}")

    split_audit = validate_splits_no_leakage(splits_csv=splits_csv, repo_root=repo_root)
    print(
        f"[StegShield] Split audit PASSED | train={split_audit['train_count']} "
        f"({split_audit['train_groups']} groups) | val={split_audit['val_count']} "
        f"({split_audit['val_groups']} groups) | ignored={split_audit['ignored_splits']}"
    )

    pin_memory = device.type == "cuda"
    train_loader = create_dataloader(
        splits_csv=splits_csv,
        split="train",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        is_train=True,
        use_qf_sampler=not args.no_qf_sampler,
        shuffle=True,
        drop_last=False,
        pin_memory=pin_memory,
        seed=args.seed,
        repo_root=repo_root,
    )
    val_loader = create_dataloader(
        splits_csv=splits_csv,
        split="val",
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        is_train=False,
        use_qf_sampler=False,
        shuffle=False,
        drop_last=False,
        pin_memory=pin_memory,
        seed=args.seed,
        repo_root=repo_root,
    )

    verify_dataloader_isolation(train_loader, val_loader, split_audit, repo_root)
    print("[StegShield] DataLoader isolation PASSED (zero test/ood_test/alaska2 rows).")

    model = EfficientNetB2Stego(
        num_classes=NUM_CLASSES,
        pretrained=not args.no_pretrained,
        drop_rate=args.drop_rate,
        drop_path_rate=args.drop_path_rate,
    ).to(device)

    criterion = StegShieldLoss(
        binary_weight=args.binary_weight,
        class_weight=args.class_weight,
        binary_label_smoothing=args.binary_label_smoothing,
        class_label_smoothing=args.class_label_smoothing,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.min_lr)
    scaler = _create_grad_scaler(use_amp=use_amp)

    best_wauc = -1.0
    best_epoch = -1
    best_val_metrics: Optional[Dict[str, Any]] = None
    best_val_preds: Optional[Dict[str, np.ndarray]] = None

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip=args.grad_clip,
        )
        val_metrics, val_preds = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            use_tta=False,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - start_time

        val_wauc = float(val_metrics["weighted_auc"])
        val_auc = float(val_metrics["roc_auc"])
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | lr={current_lr:.2e} | "
            f"train_loss={train_metrics['loss']:.4f} bin_acc={train_metrics['binary_accuracy']:.4f} "
            f"cls_acc={train_metrics['class_accuracy']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_wAUC={val_wauc:.5f} "
            f"val_AUC={val_auc:.5f} val_bin_acc={val_metrics['binary_accuracy']:.4f} "
            f"val_cls_acc={val_metrics['class_accuracy']:.4f}"
        )

        if math.isfinite(val_wauc) and val_wauc > best_wauc:
            best_wauc = val_wauc
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_val_preds = val_preds

            cpu_state_dict = {
                k: v.detach().cpu() for k, v in model.state_dict().items()
            }
            checkpoint_payload: Dict[str, Any] = {
                "model_state_dict": cpu_state_dict,
                "epoch": best_epoch,
                "best_weighted_auc": best_wauc,
                "val_metrics": _sanitize_metrics_for_json(val_metrics),
                "num_classes": int(NUM_CLASSES),
                "class_names": list(CLASS_NAMES),
                "image_size": [int(IMAGE_SIZE[0]), int(IMAGE_SIZE[1])],
                "config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "min_lr": args.min_lr,
                    "weight_decay": args.weight_decay,
                    "grad_clip": args.grad_clip,
                    "drop_rate": args.drop_rate,
                    "drop_path_rate": args.drop_path_rate,
                    "binary_weight": args.binary_weight,
                    "class_weight": args.class_weight,
                    "binary_label_smoothing": args.binary_label_smoothing,
                    "class_label_smoothing": args.class_label_smoothing,
                    "seed": args.seed,
                    "use_qf_sampler": not args.no_qf_sampler,
                    "use_amp": use_amp,
                },
            }
            _save_checkpoint_atomic(checkpoint_payload, checkpoint_path)
            print(
                f"  -> Saved new best checkpoint to {checkpoint_path} "
                f"(epoch={best_epoch}, val_wAUC={best_wauc:.5f})"
            )

    if best_epoch < 0 or best_val_metrics is None or best_val_preds is None:
        raise RuntimeError(
            "No valid checkpoint was saved because validation Weighted ROC-AUC was never finite."
        )

    # Reload best checkpoint only when recalibrating with TTA; otherwise reuse exact best val preds.
    if args.eval_tta:
        print("[StegShield] Reloading best checkpoint to calibrate thresholds with 4-way TTA...")
        best_model = load_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device,
            num_classes=NUM_CLASSES,
            pretrained=False,
        )
        calib_metrics, calib_preds = evaluate(
            model=best_model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            use_tta=True,
        )
    else:
        calib_metrics = best_val_metrics
        calib_preds = best_val_preds

    calibration = calibrate_thresholds(
        y_true=calib_preds["y_true"],
        y_score=calib_preds["y_score"],
        target_tpr=args.target_tpr,
        max_fpr=args.max_fpr,
        medium_strategy=args.medium_strategy,
    )

    rel_checkpoint_path = _relative_to_repo_root(checkpoint_path, repo_root)
    per_qf_metrics = calib_metrics.pop("per_qf_metrics", {})

    thresholds_payload: Dict[str, Any] = {
        "checkpoint_path": rel_checkpoint_path,
        "calibration_split": "val",
        "score_name": "stego_prob",
        "use_tta": bool(args.eval_tta),
        "medium_risk": calibration["medium_risk"],
        "high_risk": calibration["high_risk"],
        "medium_risk_percent": calibration["medium_risk_percent"],
        "high_risk_percent": calibration["high_risk_percent"],
        "thresholds": {
            "medium_risk": calibration["medium_risk"],
            "high_risk": calibration["high_risk"],
        },
        "calibration_details": calibration["details"],
        "val_metrics": _sanitize_metrics_for_json(calib_metrics),
        "per_qf_metrics": _sanitize_metrics_for_json(per_qf_metrics),
        "best_epoch": int(best_epoch),
        "num_classes": int(NUM_CLASSES),
        "class_names": list(CLASS_NAMES),
        "image_size": [int(IMAGE_SIZE[0]), int(IMAGE_SIZE[1])],
    }
    _save_json_atomic(thresholds_payload, thresholds_path)

    print(
        f"[StegShield] Calibration complete | best_epoch={best_epoch} "
        f"val_wAUC={calib_metrics['weighted_auc']:.5f} | "
        f"medium_risk={calibration['medium_risk']:.4f} "
        f"({calibration['details']['medium_risk']['method']}) | "
        f"high_risk={calibration['high_risk']:.4f} "
        f"({calibration['details']['high_risk']['method']})"
    )
    print(f"[StegShield] Wrote calibrated thresholds to {thresholds_path}")
    print(f"[StegShield] Recorded relative checkpoint_path: {rel_checkpoint_path}")


if __name__ == "__main__":
    main()

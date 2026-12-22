"""Train the StegShield KV-residual tabular ML binary and family classifiers.

Extracts 30-dimensional KV residual + classical forensic features from exact top-left
256x256 RGB crops (no resizing, identical rule for Clean and Stego) strictly on the
``train`` and ``val`` splits of ``data/splits.csv``, fits balanced LightGBM (or
HistGradientBoostingClassifier fallback) models, and saves a joblib bundle containing
``"binary_model"`` and ``"family_model"`` to ``config.RESIDUAL_ML_MODEL_PATH``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.utils.class_weight import compute_sample_weight

# Allow running directly via `python3 models/train_residual_ml.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config  # noqa: E402
from forensics.stats import KV_FEATURE_NAMES, extract_kv_residual_features  # noqa: E402

try:
    import lightgbm as lgb
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover
    lgb = None
    LGBMClassifier = None


def _get_crop_hw() -> tuple[int, int]:
    """Resolve (height, width) crop dimensions from config.IMAGE_SIZE (default 256x256)."""
    size = getattr(config, "IMAGE_SIZE", 256)
    if isinstance(size, (tuple, list)) and len(size) >= 2:
        return int(size[0]), int(size[1])
    side = int(size)
    return side, side


def load_top_left_rgb_crop(image_path: str | Path) -> np.ndarray:
    """Load an image as RGB uint8 and return the exact top-left 256x256 crop without resizing.

    Uses the identical top-left crop rule for both Clean and Stego images so raw LSB
    bit-planes and KV high-pass residuals are never distorted by interpolation and
    top-row sequential LSB payloads are preserved.

    Args:
        image_path: Path to the source image file.

    Returns:
        Contiguous uint8 RGB numpy array of shape ``(min(H, 256), min(W, 256), 3)``.
    """
    crop_h, crop_w = _get_crop_hw()
    with Image.open(image_path) as img:
        rgb_img = img.convert("RGB")
        arr = np.asarray(rgb_img, dtype=np.uint8)

    if arr.ndim != 3 or arr.shape[2] != 3 or arr.size == 0:
        raise ValueError(f"Invalid RGB image loaded from {image_path}: shape={arr.shape}")

    crop = arr[:crop_h, :crop_w, :]
    return np.ascontiguousarray(crop, dtype=np.uint8)


def _resolve_row_image_path(row: dict[str, str], search_roots: list[Path]) -> Path:
    """Resolve image path from a splits.csv row, preferring raw image_path over processed_path."""
    candidates: list[str] = []
    for col in ("image_path", "processed_path"):
        val = (row.get(col) or "").strip()
        if val:
            candidates.append(val)

    for raw in candidates:
        p = Path(raw)
        if p.is_file():
            return p
        if not p.is_absolute():
            for root in search_roots:
                joined = root / p
                if joined.is_file():
                    return joined

    raise FileNotFoundError(
        f"Could not locate image for row (image_path={row.get('image_path')!r}, "
        f"processed_path={row.get('processed_path')!r})"
    )


def _parse_binary_is_stego(row: dict[str, str], label: int) -> int:
    """Parse ``is_stego`` column consistently into 0 (Clean) or 1 (Stego)."""
    raw = (row.get("is_stego") or "").strip().lower()
    if raw in ("1", "true", "yes", "1.0"):
        return 1
    if raw in ("0", "false", "no", "0.0"):
        return 0
    return 0 if label == 0 else 1


def _load_splits_rows(splits_csv_path: Path) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load strictly ``split == 'train'`` and ``split == 'val'`` rows from splits.csv."""
    if not splits_csv_path.is_file():
        raise FileNotFoundError(f"Splits CSV not found: {splits_csv_path}")

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []

    with splits_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            split_name = (row.get("split") or "").strip().lower()
            if split_name == "train":
                train_rows.append(row)
            elif split_name == "val":
                val_rows.append(row)

    if not train_rows:
        raise ValueError(f"No rows with split=='train' found in {splits_csv_path}")

    return train_rows, val_rows


def extract_split_features(
    rows: list[dict[str, str]],
    search_roots: list[Path],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (X, y_binary, y_family) arrays from splits.csv rows via top-left 256x256 crops."""
    features_list: list[np.ndarray] = []
    y_bin_list: list[int] = []
    y_fam_list: list[int] = []

    for row in rows:
        img_path = _resolve_row_image_path(row, search_roots=search_roots)
        crop_rgb = load_top_left_rgb_crop(img_path)
        feat = extract_kv_residual_features(crop_rgb)
        if feat.shape != (len(KV_FEATURE_NAMES),):
            raise ValueError(
                f"Expected {len(KV_FEATURE_NAMES)}-dim feature vector, got {feat.shape} for {img_path}"
            )

        label = int(float(row["label"]))
        is_stego = _parse_binary_is_stego(row, label=label)

        features_list.append(feat)
        y_bin_list.append(is_stego)
        y_fam_list.append(label)

    if not features_list:
        empty_x = np.empty((0, len(KV_FEATURE_NAMES)), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.int64)
        return empty_x, empty_y, empty_y

    x_arr = np.vstack(features_list).astype(np.float32, copy=False)
    y_bin = np.asarray(y_bin_list, dtype=np.int64)
    y_fam = np.asarray(y_fam_list, dtype=np.int64)
    return x_arr, y_bin, y_fam


def _fit_balanced_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    is_multiclass: bool,
    random_seed: int,
) -> tuple[Any, str]:
    """Fit balanced LGBMClassifier (or HistGradientBoostingClassifier fallback).

    Uses ``class_weight="balanced"`` to prevent 3:1 stego score inflation, falling back
    to ``sample_weight=compute_sample_weight("balanced", y_train)`` if the installed
    estimator rejects ``class_weight``.
    """
    unique_train = np.unique(y_train)
    if unique_train.size < 2:
        raise ValueError(f"Training labels must contain at least 2 classes, got {unique_train}")

    use_val_eval = (
        x_val.shape[0] > 0
        and np.unique(y_val).size == unique_train.size
        and set(np.unique(y_val).tolist()) == set(unique_train.tolist())
    )

    if LGBMClassifier is not None:
        base_params: dict[str, Any] = {
            "n_estimators": 400,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "random_state": int(random_seed),
            "n_jobs": -1,
            "verbosity": -1,
        }
        if is_multiclass:
            base_params["objective"] = "multiclass"
            base_params["num_class"] = int(unique_train.size)
        else:
            base_params["objective"] = "binary"

        def _fit_lgbm(clf: Any, sample_weight: np.ndarray | None = None) -> Any:
            fit_kwargs: dict[str, Any] = {}
            if sample_weight is not None:
                fit_kwargs["sample_weight"] = sample_weight
            if use_val_eval and lgb is not None:
                fit_kwargs["eval_set"] = [(x_val, y_val)]
                fit_kwargs["eval_sample_weight"] = [
                    compute_sample_weight("balanced", y_val)
                ]
                try:
                    clf.fit(
                        x_train,
                        y_train,
                        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
                        **fit_kwargs,
                    )
                    return clf
                except TypeError:
                    # Compatibility fallback for older LightGBM without callbacks API.
                    clf.fit(x_train, y_train, **fit_kwargs)
                    return clf
            clf.fit(x_train, y_train, **fit_kwargs)
            return clf

        try:
            clf = LGBMClassifier(class_weight="balanced", **base_params)
            return _fit_lgbm(clf), "lightgbm"
        except (TypeError, ValueError):
            clf = LGBMClassifier(**base_params)
            sw = compute_sample_weight("balanced", y_train)
            return _fit_lgbm(clf, sample_weight=sw), "lightgbm"

    # Fallback: sklearn.ensemble.HistGradientBoostingClassifier
    hgb_params: dict[str, Any] = {
        "max_iter": 400,
        "learning_rate": 0.05,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "early_stopping": True,
        "random_state": int(random_seed),
    }

    try:
        clf = HistGradientBoostingClassifier(class_weight="balanced", **hgb_params)
        clf.fit(x_train, y_train)
        return clf, "hist_gradient_boosting"
    except (TypeError, ValueError):
        clf = HistGradientBoostingClassifier(**hgb_params)
        sw = compute_sample_weight("balanced", y_train)
        clf.fit(x_train, y_train, sample_weight=sw)
        return clf, "hist_gradient_boosting"


def _evaluate_on_val(
    binary_model: Any,
    family_model: Any,
    x_val: np.ndarray,
    y_bin_val: np.ndarray,
    y_fam_val: np.ndarray,
) -> dict[str, Any]:
    """Compute validation metrics for binary and 4-class family classifiers."""
    if x_val.shape[0] == 0:
        return {"val_samples": 0}

    bin_preds = binary_model.predict(x_val)
    bin_proba = binary_model.predict_proba(x_val)
    pos_idx = int(np.where(binary_model.classes_ == 1)[0][0]) if 1 in binary_model.classes_ else -1
    stego_probs = bin_proba[:, pos_idx]

    bin_metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_bin_val, bin_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_bin_val, bin_preds)),
        "precision": float(precision_score(y_bin_val, bin_preds, zero_division=0)),
        "recall": float(recall_score(y_bin_val, bin_preds, zero_division=0)),
        "f1": float(f1_score(y_bin_val, bin_preds, zero_division=0)),
        "mean_p_stego_on_clean": (
            float(np.mean(stego_probs[y_bin_val == 0])) if np.any(y_bin_val == 0) else None
        ),
        "mean_p_stego_on_stego": (
            float(np.mean(stego_probs[y_bin_val == 1])) if np.any(y_bin_val == 1) else None
        ),
    }
    if np.unique(y_bin_val).size == 2:
        bin_metrics["roc_auc"] = float(roc_auc_score(y_bin_val, stego_probs))

    fam_preds = family_model.predict(x_val)
    present_labels = sorted(set(y_fam_val.tolist()) | set(fam_preds.tolist()))
    target_names = [config.CLASS_NAMES.get(lbl, str(lbl)) for lbl in present_labels]

    fam_metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_fam_val, fam_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_fam_val, fam_preds)),
        "macro_f1": float(f1_score(y_fam_val, fam_preds, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_fam_val,
            fam_preds,
            labels=present_labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
    }

    return {
        "val_samples": int(x_val.shape[0]),
        "binary": bin_metrics,
        "family": fam_metrics,
    }


def train_residual_ml_models(
    splits_csv_path: str | Path | None = None,
    output_path: str | Path | None = None,
    random_seed: int | None = None,
) -> dict[str, Any]:
    """Train binary and family KV-residual classifiers and persist the joblib bundle.

    Strictly uses ``split == "train"`` and ``split == "val"`` (test split is never read).

    Args:
        splits_csv_path: Path to splits CSV (defaults to ``config.SPLITS_CSV_PATH``).
        output_path: Output joblib path (defaults to ``config.RESIDUAL_ML_MODEL_PATH``).
        random_seed: Random seed (defaults to ``config.RANDOM_SEED``).

    Returns:
        The saved model bundle dictionary containing ``"binary_model"`` and ``"family_model"``.
    """
    csv_path = Path(splits_csv_path if splits_csv_path is not None else config.SPLITS_CSV_PATH)
    out_path = Path(output_path if output_path is not None else config.RESIDUAL_ML_MODEL_PATH)
    seed = int(random_seed if random_seed is not None else config.RANDOM_SEED)

    train_rows, val_rows = _load_splits_rows(csv_path)
    search_roots = [
        Path.cwd(),
        csv_path.resolve().parent,
        csv_path.resolve().parent.parent,
        _REPO_ROOT,
    ]

    x_train, y_bin_train, y_fam_train = extract_split_features(train_rows, search_roots)
    x_val, y_bin_val, y_fam_val = extract_split_features(val_rows, search_roots)

    binary_model, backend_bin = _fit_balanced_classifier(
        x_train=x_train,
        y_train=y_bin_train,
        x_val=x_val,
        y_val=y_bin_val,
        is_multiclass=False,
        random_seed=seed,
    )
    family_model, backend_fam = _fit_balanced_classifier(
        x_train=x_train,
        y_train=y_fam_train,
        x_val=x_val,
        y_val=y_fam_val,
        is_multiclass=True,
        random_seed=seed,
    )

    val_metrics = _evaluate_on_val(
        binary_model=binary_model,
        family_model=family_model,
        x_val=x_val,
        y_bin_val=y_bin_val,
        y_fam_val=y_fam_val,
    )

    bundle: dict[str, Any] = {
        "binary_model": binary_model,
        "family_model": family_model,
        "backend": backend_bin if backend_bin == backend_fam else f"{backend_bin}/{backend_fam}",
        "feature_names": list(KV_FEATURE_NAMES),
        "num_features": len(KV_FEATURE_NAMES),
        "class_names": dict(config.CLASS_NAMES),
        "image_size": config.IMAGE_SIZE,
        "crop_rule": "top_left_no_resize",
        "random_seed": seed,
        "train_samples": int(x_train.shape[0]),
        "val_metrics": val_metrics,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return bundle


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to train and save StegShield KV-residual ML models."""
    parser = argparse.ArgumentParser(
        description="Train StegShield KV-residual binary and family tabular ML classifiers."
    )
    parser.add_argument(
        "--splits-csv",
        default=str(config.SPLITS_CSV_PATH),
        help="Path to data/splits.csv (only train and val splits are used).",
    )
    parser.add_argument(
        "--output",
        default=str(config.RESIDUAL_ML_MODEL_PATH),
        help="Output path for the saved joblib model bundle.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(config.RANDOM_SEED),
        help="Random seed for reproducible training.",
    )
    args = parser.parse_args(argv)

    bundle = train_residual_ml_models(
        splits_csv_path=args.splits_csv,
        output_path=args.output,
        random_seed=args.seed,
    )

    summary = {
        "output_path": str(args.output),
        "backend": bundle["backend"],
        "crop_rule": bundle["crop_rule"],
        "num_features": bundle["num_features"],
        "train_samples": bundle["train_samples"],
        "val_metrics": bundle["val_metrics"],
    }
    print(json.dumps(summary, indent=2))


__all__ = [
    "load_top_left_rgb_crop",
    "extract_split_features",
    "train_residual_ml_models",
    "main",
]

if __name__ == "__main__":
    main()

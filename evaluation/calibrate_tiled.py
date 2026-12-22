"""Validation-only threshold calibration for StegShield Tiled Hybrid Ensemble (Member 4).

Scores **ONLY** ``split == "val"`` using ``explainability.heatmap.score_image_tiles()``
(zero test or OOD leakage) and writes the ``"tiled_ensemble_thresholds"`` block
(~12% FPR medium-risk threshold, <=5% FPR high-risk threshold) into
``artifacts/calibrated_thresholds.json`` while preserving all existing top-level
keys untouched.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from evaluation import (
    alaska_weighted_auc,
    compute_family_accuracy,
    ensure_artifacts_dir,
    invoke_score_image_tiles,
    load_image_rgb,
    load_manifest,
    safe_roc_auc,
)

LOGGER = logging.getLogger("stegshield.evaluation.calibrate_tiled")

DEFAULT_TARGET_MEDIUM_FPR: float = 0.12
DEFAULT_MAX_HIGH_FPR: float = 0.05


def _load_score_image_tiles_fn() -> Callable[..., Any]:
    """Import ``explainability.heatmap.score_image_tiles``."""
    try:
        from explainability.heatmap import score_image_tiles

        return score_image_tiles
    except ImportError as exc:
        raise ImportError(
            "Could not import explainability.heatmap.score_image_tiles. "
            "Ensure explainability/heatmap.py is present on PYTHONPATH."
        ) from exc


def _build_optional_tile_kwargs(
    score_tiles_fn: Callable[..., Any],
    checkpoint_path: Optional[str | Path] = None,
    device: str = "auto",
) -> Dict[str, Any]:
    """Optionally preload EfficientNet-B2 only when requested or accepted by ``score_image_tiles``."""
    sig = inspect.signature(score_tiles_fn)
    params = sig.parameters
    accepts_model = any(
        k in params for k in ("model", "effnet_model", "cnn_model")
    )
    wants_preload = accepts_model

    # Also preload if one of the model parameters is required (no default value)
    if not wants_preload:
        for k in ("model", "effnet_model", "cnn_model"):
            if k in params and params[k].default is inspect.Parameter.empty:
                wants_preload = True
                break

    if not wants_preload:
        return {}

    try:
        from evaluation.evaluate import load_efficientnet_b2
        import config as _cfg

        bundle = load_efficientnet_b2(checkpoint_path=checkpoint_path, device=device)
        out_kw = {
            "model": bundle.model,
            "effnet_model": bundle.model,
            "cnn_model": bundle.model,
            "device": bundle.device,
        }
        res_path = getattr(_cfg, "RESIDUAL_ML_MODEL_PATH", Path("artifacts/residual_ml_model.joblib"))
        if Path(res_path).exists():
            out_kw["residual_bundle"] = str(res_path)
        return out_kw
    except Exception as exc:
        if checkpoint_path is not None:
            raise
        LOGGER.warning("Skipping optional model preload for score_image_tiles: %s", exc)
        return {}


def compute_fpr_calibrated_thresholds(
    y_true: Sequence[int],
    y_score: Sequence[float],
    *,
    target_medium_fpr: float = DEFAULT_TARGET_MEDIUM_FPR,
    max_high_fpr: float = DEFAULT_MAX_HIGH_FPR,
) -> Dict[str, Any]:
    """Calibrate medium (~12% FPR) and high (<=5% FPR) thresholds from validation scores.

    Threshold convention: an image is flagged at tier ``t`` when ``score >= t``.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(ys) & np.isfinite(yt)
    yt = yt[valid]
    ys = ys[valid]

    cover_scores = np.sort(ys[yt == 0])
    stego_scores = ys[yt == 1]

    if cover_scores.size == 0:
        raise ValueError("Cannot calibrate FPR thresholds: split=='val' has zero cover samples (label==0).")

    # Build comprehensive candidate threshold grid (sorted unique scores + midpoints + bounds)
    unique_covers = np.unique(cover_scores)
    midpoints = (
        0.5 * (unique_covers[:-1] + unique_covers[1:])
        if unique_covers.size > 1
        else np.empty(0, dtype=np.float64)
    )
    upper_safe = min(1.0, float(cover_scores[-1]) + 1e-6)
    candidates = np.unique(
        np.concatenate(
            [
                np.array([0.0, upper_safe, 1.0], dtype=np.float64),
                unique_covers,
                midpoints,
                np.unique(ys),
            ]
        )
    )
    candidates = np.clip(candidates, 0.0, 1.0)
    candidates = np.unique(candidates)

    fprs = np.array([float(np.mean(cover_scores >= t)) for t in candidates], dtype=np.float64)
    if stego_scores.size > 0:
        tprs = np.array([float(np.mean(stego_scores >= t)) for t in candidates], dtype=np.float64)
    else:
        tprs = np.full(candidates.shape, float("nan"), dtype=np.float64)

    # 1. Medium threshold: closest empirical FPR to target_medium_fpr (~12%),
    #    breaking ties by higher TPR and then lower FPR.
    med_dists = np.abs(fprs - target_medium_fpr)
    min_dist = float(np.min(med_dists))
    med_mask = med_dists <= (min_dist + 1e-12)
    med_indices = np.where(med_mask)[0]

    def _med_sort_key(idx: int) -> Tuple[float, float, float]:
        tpr_val = float(tprs[idx]) if np.isfinite(tprs[idx]) else 0.0
        # Prefer higher TPR, slight preference for FPR <= target, then middle threshold
        over_penalty = 0.0 if fprs[idx] <= target_medium_fpr + 1e-12 else 1.0
        return (-tpr_val, over_penalty, float(candidates[idx]))

    med_idx = min(med_indices.tolist(), key=_med_sort_key)
    medium_threshold = float(candidates[med_idx])
    medium_fpr = float(fprs[med_idx])
    medium_tpr = float(tprs[med_idx]) if np.isfinite(tprs[med_idx]) else float("nan")

    # 2. High threshold: MUST satisfy empirical FPR <= max_high_fpr (<= 5%) AND >= medium_threshold.
    #    Choose the lowest threshold meeting the FPR cap (maximizing stego TPR).
    high_feasible = np.where(
        (fprs <= max_high_fpr + 1e-12) & (candidates >= medium_threshold - 1e-12)
    )[0]

    if high_feasible.size == 0:
        # Strict fallback: above every validation cover score -> guaranteed 0% FPR <= 5%
        high_threshold = float(min(1.0, max(medium_threshold, upper_safe)))
        high_fpr = float(np.mean(cover_scores >= high_threshold))
        high_tpr = float(np.mean(stego_scores >= high_threshold)) if stego_scores.size > 0 else float("nan")
    else:
        # Maximize TPR (equivalently lowest threshold / largest FPR within the <= 5% budget)
        def _high_sort_key(idx: int) -> Tuple[float, float, float]:
            tpr_val = float(tprs[idx]) if np.isfinite(tprs[idx]) else 0.0
            return (-tpr_val, -float(fprs[idx]), float(candidates[idx]))

        best_high_idx = min(high_feasible.tolist(), key=_high_sort_key)
        high_threshold = float(candidates[best_high_idx])
        high_fpr = float(fprs[best_high_idx])
        high_tpr = float(tprs[best_high_idx]) if np.isfinite(tprs[best_high_idx]) else float("nan")

    # Safety assertion: high threshold must never exceed the <= 5% FPR constraint
    if high_fpr > max_high_fpr + 1e-12:
        high_threshold = float(min(1.0, float(cover_scores[-1]) + 1e-6))
        high_fpr = float(np.mean(cover_scores >= high_threshold))
        high_tpr = float(np.mean(stego_scores >= high_threshold)) if stego_scores.size > 0 else float("nan")

    return {
        "medium": round(medium_threshold, 6),
        "high": round(high_threshold, 6),
        "medium_fpr": round(medium_fpr, 6),
        "high_fpr": round(high_fpr, 6),
        "medium_tpr": round(medium_tpr, 6) if np.isfinite(medium_tpr) else None,
        "high_tpr": round(high_tpr, 6) if np.isfinite(high_tpr) else None,
        "target_medium_fpr": float(target_medium_fpr),
        "max_high_fpr": float(max_high_fpr),
    }


def update_calibrated_thresholds_json(
    json_path: str | Path,
    tiled_thresholds: Dict[str, Any],
) -> Dict[str, Any]:
    """Write ``"tiled_ensemble_thresholds"`` into ``json_path`` without changing existing top-level keys."""
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        with open(target, "r", encoding="utf-8") as fh:
            existing = json.load(fh)
        if not isinstance(existing, dict):
            raise ValueError(
                f"Expected JSON object at {target}, found {type(existing).__name__}."
            )
    else:
        existing = {}

    original_snapshot = copy.deepcopy(existing)
    updated = copy.deepcopy(existing)
    updated["tiled_ensemble_thresholds"] = tiled_thresholds

    # Guardrail: ensure every pre-existing top-level key other than tiled_ensemble_thresholds is intact
    for key, orig_val in original_snapshot.items():
        if key == "tiled_ensemble_thresholds":
            continue
        if key not in updated or updated[key] != orig_val:
            raise AssertionError(
                f"Top-level key {key!r} in {target} was unexpectedly altered."
            )

    # Atomic write so existing thresholds file cannot be partially overwritten
    fd, tmp_name = tempfile.mkstemp(
        prefix=".calibrated_thresholds_", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_fh:
            json.dump(updated, tmp_fh, indent=2)
            tmp_fh.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise

    LOGGER.info("Updated 'tiled_ensemble_thresholds' in %s", target)
    return updated


def calibrate_tiled_thresholds(
    manifest_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    artifacts_dir: Optional[str | Path] = None,
    thresholds_json: Optional[str | Path] = None,
    device: str = "auto",
    target_medium_fpr: float = DEFAULT_TARGET_MEDIUM_FPR,
    max_high_fpr: float = DEFAULT_MAX_HIGH_FPR,
    max_val_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """Score ONLY ``split == "val"`` with ``score_image_tiles()`` and update ``calibrated_thresholds.json``."""
    art_dir = ensure_artifacts_dir(artifacts_dir)
    out_json = Path(thresholds_json) if thresholds_json is not None else (art_dir / "calibrated_thresholds.json")

    manifest = load_manifest(manifest_path)
    # STRICTLY filter to split == "val" ONLY (never score train, test, or ood_test)
    val_df = manifest[manifest["split"] == "val"].copy().reset_index(drop=True)
    if val_df.empty:
        raise ValueError("Manifest contains no split == 'val' rows for calibration.")
    if set(val_df["split"].unique()) != {"val"}:
        raise AssertionError("Leakage guard triggered: non-val split detected during calibration.")

    if max_val_samples is not None and len(val_df) > max_val_samples:
        val_df = val_df.sample(n=max_val_samples, random_state=42).reset_index(drop=True)

    score_tiles_fn = _load_score_image_tiles_fn()
    tile_kwargs = _build_optional_tile_kwargs(
        score_tiles_fn, checkpoint_path=checkpoint_path, device=device
    )

    LOGGER.info(
        "Calibrating Tiled Hybrid Ensemble on %d split=='val' images ONLY...",
        len(val_df),
    )

    scores = np.empty(len(val_df), dtype=np.float64)
    pred_families: List[Optional[str]] = []
    for idx, fp in enumerate(val_df["filepath"].tolist()):
        img_rgb = load_image_rgb(fp)
        sc, fam, _ = invoke_score_image_tiles(
            score_tiles_fn,
            image_rgb=img_rgb,
            image_path=fp,
            extra_kwargs=tile_kwargs,
        )
        scores[idx] = sc
        pred_families.append(fam)

    y_true = val_df["label"].to_numpy(dtype=np.int64)
    cal = compute_fpr_calibrated_thresholds(
        y_true,
        scores,
        target_medium_fpr=target_medium_fpr,
        max_high_fpr=max_high_fpr,
    )

    val_roc = safe_roc_auc(y_true, scores)
    val_wauc = alaska_weighted_auc(y_true, scores)
    val_fam_acc = (
        compute_family_accuracy(val_df["family"], pred_families)
        if "family" in val_df.columns
        else float("nan")
    )

    tiled_block: Dict[str, Any] = {
        **cal,
        "val_roc_auc": round(val_roc, 6) if np.isfinite(val_roc) else None,
        "val_weighted_auc": round(val_wauc, 6) if np.isfinite(val_wauc) else None,
        "val_family_accuracy": round(val_fam_acc, 6) if np.isfinite(val_fam_acc) else None,
        "n_val_total": int(len(val_df)),
        "n_val_cover": int(np.sum(y_true == 0)),
        "n_val_stego": int(np.sum(y_true == 1)),
        "split": "val",
        "source": "explainability.heatmap.score_image_tiles",
    }

    update_calibrated_thresholds_json(out_json, tiled_block)
    return tiled_block


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Calibrate Tiled Hybrid Ensemble thresholds strictly on split=='val' "
            "and write 'tiled_ensemble_thresholds' into artifacts/calibrated_thresholds.json."
        )
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to dataset manifest CSV.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional EfficientNet-B2 checkpoint.")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Output directory (default: artifacts/).")
    parser.add_argument(
        "--thresholds-json",
        type=str,
        default=None,
        help="Path to calibrated_thresholds.json (default: artifacts/calibrated_thresholds.json).",
    )
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda, cpu).")
    parser.add_argument(
        "--target-medium-fpr",
        type=float,
        default=DEFAULT_TARGET_MEDIUM_FPR,
        help="Target validation FPR for medium-risk threshold (default: 0.12).",
    )
    parser.add_argument(
        "--max-high-fpr",
        type=float,
        default=DEFAULT_MAX_HIGH_FPR,
        help="Maximum validation FPR for high-risk threshold (default: 0.05).",
    )
    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=None,
        help="Optional cap on validation samples for fast smoke testing.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    tiled_block = calibrate_tiled_thresholds(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        thresholds_json=args.thresholds_json,
        device=args.device,
        target_medium_fpr=args.target_medium_fpr,
        max_high_fpr=args.max_high_fpr,
        max_val_samples=args.max_val_samples,
    )
    print(json.dumps({"tiled_ensemble_thresholds": tiled_block}, indent=2))


if __name__ == "__main__":
    main()

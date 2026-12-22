"""Spatial texture stratification and tier-wise AUC reporting for StegShield (Member 4).

Exposes:
- ``compute_texture_metrics(img_rgb)``: 7x7 local variance, Sobel edge magnitude,
  and Laplacian energy.
- ``assign_texture_clusters(df)``: KMeans clustering into deterministic
  ``Low`` / ``Medium`` / ``High`` spatial texture tiers.
- ``build_texture_auc_report(...)`` & CLI entrypoint writing
  ``artifacts/texture_auc_report.csv``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from evaluation import (
    TEXTURE_TIERS,
    alaska_weighted_auc,
    compute_family_accuracy,
    ensure_artifacts_dir,
    load_image_rgb,
    load_manifest,
    safe_roc_auc,
)

LOGGER = logging.getLogger("stegshield.evaluation.texture_clustering")

TEXTURE_FEATURE_COLS: Tuple[str, str, str] = (
    "local_variance",
    "sobel_edge_magnitude",
    "laplacian_energy",
)


def _to_grayscale_f64(img_rgb: Any) -> np.ndarray:
    """Convert an RGB/grayscale array or PIL Image to 2D float64 luminance in [0, 255]."""
    arr = np.asarray(img_rgb)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3].astype(np.float64)
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(rgb)) <= 1.0 + 1e-6:
            rgb = rgb * 255.0
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    elif arr.ndim == 2:
        gray = arr.astype(np.float64)
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(gray)) <= 1.0 + 1e-6:
            gray = gray * 255.0
    else:
        raise ValueError(f"Expected 2D grayscale or 3D RGB image, got shape {arr.shape}.")
    return np.ascontiguousarray(gray, dtype=np.float64)


def _box_mean_7x7_numpy(arr: np.ndarray) -> np.ndarray:
    """Exact 7x7 reflect-padded box filter implemented via 2D integral image."""
    pad = 3
    padded = np.pad(arr, ((pad, pad), (pad, pad)), mode="reflect")
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = np.cumsum(np.cumsum(cs, axis=0), axis=1)
    h, w = arr.shape
    sums = cs[7 : 7 + h, 7 : 7 + w] - cs[:h, 7 : 7 + w] - cs[7 : 7 + h, :w] + cs[:h, :w]
    return sums / 49.0


def _convolve_3x3_numpy(arr: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Reflect-padded 3x3 2D convolution using pure NumPy."""
    p = np.pad(arr, ((1, 1), (1, 1)), mode="reflect")
    out = np.zeros_like(arr, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            w_k = float(kernel[dy, dx])
            if w_k != 0.0:
                out += w_k * p[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
    return out


def compute_texture_metrics(img_rgb: Any) -> Dict[str, float]:
    """Compute spatial texture complexity metrics for an RGB image.

    Metrics computed on Rec. 601 luminance (scale [0, 255]):
    - ``local_variance``: Mean of the 7x7 local pixel variance map.
    - ``sobel_edge_magnitude``: Mean gradient magnitude ``sqrt(Gx^2 + Gy^2)``
      using 3x3 Sobel operators.
    - ``laplacian_energy``: Mean squared 3x3 discrete Laplacian response.
    """
    gray = _to_grayscale_f64(img_rgb)

    # Prefer OpenCV -> SciPy -> pure NumPy for maximum speed and portability
    try:
        import cv2

        mean_7 = cv2.blur(gray, (7, 7), borderType=cv2.BORDER_REFLECT_101)
        mean_sq_7 = cv2.blur(gray * gray, (7, 7), borderType=cv2.BORDER_REFLECT_101)
        local_var_map = np.maximum(0.0, mean_sq_7 - mean_7 * mean_7)

        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
        sobel_mag_map = np.hypot(gx, gy)

        lap_map = cv2.Laplacian(gray, cv2.CV_64F, ksize=1, borderType=cv2.BORDER_REFLECT_101)
    except ImportError:
        try:
            from scipy.ndimage import laplace, sobel, uniform_filter

            mean_7 = uniform_filter(gray, size=7, mode="reflect")
            mean_sq_7 = uniform_filter(gray * gray, size=7, mode="reflect")
            local_var_map = np.maximum(0.0, mean_sq_7 - mean_7 * mean_7)

            gx = sobel(gray, axis=1, mode="reflect")
            gy = sobel(gray, axis=0, mode="reflect")
            sobel_mag_map = np.hypot(gx, gy)

            lap_map = laplace(gray, mode="reflect")
        except ImportError:
            mean_7 = _box_mean_7x7_numpy(gray)
            mean_sq_7 = _box_mean_7x7_numpy(gray * gray)
            local_var_map = np.maximum(0.0, mean_sq_7 - mean_7 * mean_7)

            kx = np.array([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
            ky = np.array([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
            klap = np.array([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])

            gx = _convolve_3x3_numpy(gray, kx)
            gy = _convolve_3x3_numpy(gray, ky)
            sobel_mag_map = np.hypot(gx, gy)
            lap_map = _convolve_3x3_numpy(gray, klap)

    return {
        "local_variance": float(np.mean(local_var_map)),
        "sobel_edge_magnitude": float(np.mean(sobel_mag_map)),
        "laplacian_energy": float(np.mean(lap_map * lap_map)),
    }


def _resolve_texture_columns(df: pd.DataFrame) -> Optional[List[str]]:
    """Return the 3 texture feature column names if already present in ``df``."""
    lower_map = {c.lower().strip(): c for c in df.columns}
    aliases = (
        ("local_variance", "local_var_7x7", "local_var", "var_7x7"),
        ("sobel_edge_magnitude", "sobel_magnitude", "sobel_mag", "sobel_edge"),
        ("laplacian_energy", "lap_energy", "laplacian_var", "laplacian"),
    )
    resolved: List[str] = []
    for group in aliases:
        match = next((lower_map[a] for a in group if a in lower_map), None)
        if match is None:
            return None
        resolved.append(match)
    return resolved


def _resolve_path_column(df: pd.DataFrame, path_col: Optional[str] = None) -> str:
    if path_col is not None and path_col in df.columns:
        return path_col
    lower_map = {c.lower().strip(): c for c in df.columns}
    for alias in ("filepath", "image_path", "path", "file_path", "img_path", "filename"):
        if alias in lower_map:
            return lower_map[alias]
    raise ValueError(
        "DataFrame lacks texture metric columns and no image path column was found. "
        f"Available columns: {list(df.columns)}"
    )


def assign_texture_clusters(
    df: pd.DataFrame,
    *,
    n_clusters: int = 3,
    random_state: int = 42,
    path_col: Optional[str] = None,
    return_model: bool = False,
) -> Any:
    """Cluster images into deterministic ``Low`` / ``Medium`` / ``High`` texture tiers via KMeans.

    If the 3 texture feature columns (``local_variance``, ``sobel_edge_magnitude``,
    ``laplacian_energy``) are missing from ``df``, they are computed automatically
    from each row's image path via :func:`compute_texture_metrics`.

    Returns a copy of ``df`` with columns ``texture_cluster_id`` (0/1/2),
    ``texture_tier`` (``Low`` / ``Medium`` / ``High``), and alias
    ``texture_cluster``.
    """
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    if n_clusters != 3:
        raise ValueError("assign_texture_clusters expects n_clusters=3 for Low/Medium/High tiers.")

    out = df.copy()
    if out.empty:
        for col in TEXTURE_FEATURE_COLS:
            if col not in out.columns:
                out[col] = np.empty(0, dtype=np.float64)
        out["texture_cluster_id"] = np.empty(0, dtype=np.int64)
        out["texture_tier"] = pd.Series(dtype=str)
        out["texture_cluster"] = pd.Series(dtype=str)
        return (out, None, None) if return_model else out

    feat_cols = _resolve_texture_columns(out)
    if feat_cols is None:
        pcol = _resolve_path_column(out, path_col=path_col)
        metrics_rows: List[Dict[str, float]] = []
        for fp in out[pcol]:
            try:
                img = load_image_rgb(fp)
                metrics_rows.append(compute_texture_metrics(img))
            except Exception as exc:
                LOGGER.warning("Failed computing texture metrics for %s: %s", fp, exc)
                metrics_rows.append(
                    {
                        "local_variance": float("nan"),
                        "sobel_edge_magnitude": float("nan"),
                        "laplacian_energy": float("nan"),
                    }
                )
        metrics_df = pd.DataFrame(metrics_rows, index=out.index)
        for col in TEXTURE_FEATURE_COLS:
            out[col] = metrics_df[col]
        feat_cols = list(TEXTURE_FEATURE_COLS)
    else:
        # Ensure canonical column names also exist for downstream reporting
        for canon, actual in zip(TEXTURE_FEATURE_COLS, feat_cols):
            if canon not in out.columns:
                out[canon] = out[actual]

    X_raw = out[feat_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    X_raw = np.array(X_raw, dtype=np.float64, copy=True)
    # Replace any isolated NaNs with column medians so KMeans never fails
    for j in range(X_raw.shape[1]):
        col_vals = X_raw[:, j]
        finite_mask = np.isfinite(col_vals)
        fill_val = float(np.median(col_vals[finite_mask])) if np.any(finite_mask) else 0.0
        col_vals = col_vals.copy()
        col_vals[~finite_mask] = fill_val
        X_raw[:, j] = col_vals

    # Log1p stabilizes right-skewed variance & Laplacian energy distributions
    X_log = np.log1p(np.clip(X_raw, 0.0, None))
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_log)

    unique_rows = np.unique(np.round(X_scaled, decimals=8), axis=0)
    kmeans: Optional[KMeans] = None

    if len(out) >= n_clusters and len(unique_rows) >= n_clusters:
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        raw_labels = kmeans.fit_predict(X_scaled)
        # Order centroids monotonically from lowest to highest composite texture intensity
        centroid_intensity = np.mean(kmeans.cluster_centers_, axis=1)
        order = np.argsort(centroid_intensity)
        remap = {int(old_id): int(new_id) for new_id, old_id in enumerate(order)}
        ordered_ids = np.array([remap[int(c)] for c in raw_labels], dtype=np.int64)
    else:
        # Fallback for tiny (<3) or constant datasets
        composite = np.mean(X_scaled, axis=1)
        if len(out) == 1 or float(np.ptp(composite)) <= 1e-12:
            ordered_ids = np.ones(len(out), dtype=np.int64)  # Medium
        else:
            ranks = np.argsort(np.argsort(composite))
            ordered_ids = np.minimum(2, (ranks * 3) // max(1, len(out))).astype(np.int64)

    tiers = [TEXTURE_TIERS[int(cid)] for cid in ordered_ids]
    out["texture_cluster_id"] = ordered_ids
    out["texture_tier"] = tiers
    out["texture_cluster"] = tiers

    if return_model:
        return out, kmeans, scaler
    return out


def build_texture_auc_report(
    df: pd.DataFrame,
    *,
    detector_score_cols: Optional[Dict[str, str]] = None,
    tiled_pred_family_col: Optional[str] = "tiled_ensemble_pred_family",
    output_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Build and optionally save ``artifacts/texture_auc_report.csv`` across Low/Medium/High tiers.

    Parameters
    ----------
    df:
        DataFrame with ``label``, texture metrics, ``texture_tier`` (assigned via
        :func:`assign_texture_clusters` if absent), and detector score columns.
    detector_score_cols:
        Mapping of detector prefix (e.g. ``"classical_pov"``, ``"kv_residual_ml"``,
        ``"effnet_b2"``, ``"tiled_ensemble"``) to score column name in ``df``.
    tiled_pred_family_col:
        Optional column of predicted families from ``score_image_tiles()`` used
        to compute ``tiled_ensemble_family_accuracy``.
    output_path:
        If provided, writes the report CSV to this path.
    """
    work_df = df if "texture_tier" in df.columns else assign_texture_clusters(df)

    if detector_score_cols is None:
        detector_score_cols = {}
        auto_candidates = (
            ("classical_pov", ("classical_pov_score", "classical_score", "pov_score")),
            ("kv_residual_ml", ("kv_residual_ml_score", "kv_ml_score", "kv_score")),
            ("effnet_b2", ("effnet_b2_score", "effnet_score", "cnn_score")),
            ("tiled_ensemble", ("tiled_ensemble_score", "tiled_score", "ensemble_score")),
        )
        for prefix, col_candidates in auto_candidates:
            for c in col_candidates:
                if c in work_df.columns:
                    detector_score_cols[prefix] = c
                    break

    groups: List[Tuple[str, pd.DataFrame]] = [
        (tier, work_df[work_df["texture_tier"] == tier]) for tier in TEXTURE_TIERS
    ]
    groups.append(("Overall", work_df))

    rows: List[Dict[str, Any]] = []
    for tier_name, sub in groups:
        y_true = sub["label"].to_numpy(dtype=np.int64) if not sub.empty else np.empty(0, dtype=np.int64)
        row: Dict[str, Any] = {
            "texture_tier": tier_name,
            "n_total": int(len(sub)),
            "n_cover": int(np.sum(y_true == 0)),
            "n_stego": int(np.sum(y_true == 1)),
            "mean_local_variance": (
                float(pd.to_numeric(sub["local_variance"], errors="coerce").mean())
                if not sub.empty and "local_variance" in sub.columns
                else float("nan")
            ),
            "mean_sobel_edge_magnitude": (
                float(pd.to_numeric(sub["sobel_edge_magnitude"], errors="coerce").mean())
                if not sub.empty and "sobel_edge_magnitude" in sub.columns
                else float("nan")
            ),
            "mean_laplacian_energy": (
                float(pd.to_numeric(sub["laplacian_energy"], errors="coerce").mean())
                if not sub.empty and "laplacian_energy" in sub.columns
                else float("nan")
            ),
        }

        for prefix, scol in detector_score_cols.items():
            if not sub.empty and scol in sub.columns:
                scores = pd.to_numeric(sub[scol], errors="coerce").to_numpy(dtype=np.float64)
                row[f"{prefix}_roc_auc"] = safe_roc_auc(y_true, scores)
                row[f"{prefix}_weighted_auc"] = alaska_weighted_auc(y_true, scores)
            else:
                row[f"{prefix}_roc_auc"] = float("nan")
                row[f"{prefix}_weighted_auc"] = float("nan")

        if "tiled_ensemble" in detector_score_cols or (
            tiled_pred_family_col and tiled_pred_family_col in work_df.columns
        ):
            row.setdefault("tiled_ensemble_roc_auc", float("nan"))
            row.setdefault("tiled_ensemble_weighted_auc", float("nan"))
            if (
                not sub.empty
                and tiled_pred_family_col
                and tiled_pred_family_col in sub.columns
                and "family" in sub.columns
            ):
                row["tiled_ensemble_family_accuracy"] = compute_family_accuracy(
                    sub["family"], sub[tiled_pred_family_col]
                )
            else:
                row["tiled_ensemble_family_accuracy"] = float("nan")

        rows.append(row)

    report_df = pd.DataFrame(rows)
    if output_path is not None:
        out_csv = Path(output_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        report_df.to_csv(out_csv, index=False)
        LOGGER.info("Saved texture tier AUC report to %s", out_csv)

    return report_df


def run_texture_clustering(
    manifest_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    artifacts_dir: Optional[str | Path] = None,
    split: str = "test",
    device: str = "auto",
    batch_size: int = 32,
    max_samples: Optional[int] = None,
    predictions_csv: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute texture tiers on ``split`` and write ``artifacts/texture_auc_report.csv``."""
    art_dir = ensure_artifacts_dir(artifacts_dir)

    if predictions_csv is not None:
        df = pd.read_csv(predictions_csv)
    else:
        manifest = load_manifest(manifest_path)
        df = manifest[manifest["split"] == split].copy().reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No rows found for split == {split!r} in manifest.")

    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    df = assign_texture_clusters(df)

    # Score with EfficientNet-B2 if no detector score column is present yet
    has_scores = any(
        c in df.columns
        for c in ("effnet_b2_score", "effnet_score", "tiled_ensemble_score", "classical_pov_score")
    )
    if not has_scores:
        from evaluation.evaluate import load_efficientnet_b2, score_efficientnet_b2

        bundle = load_efficientnet_b2(checkpoint_path=checkpoint_path, device=device)
        scores, pred_fams = score_efficientnet_b2(
            df["filepath"].tolist(), bundle=bundle, batch_size=batch_size
        )
        df["effnet_b2_score"] = scores
        df["effnet_b2_pred_family"] = pred_fams

    report_df = build_texture_auc_report(
        df,
        output_path=art_dir / "texture_auc_report.csv",
    )
    return report_df, df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute spatial texture clusters (Low/Medium/High) and per-tier AUCs."
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to dataset manifest CSV.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to EfficientNet-B2 checkpoint.")
    parser.add_argument("--predictions-csv", type=str, default=None, help="Optional pre-scored CSV.")
    parser.add_argument("--split", type=str, default="test", help="Manifest split to evaluate (default: test).")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Output directory (default: artifacts/).")
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda, cpu).")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for EfficientNet-B2 scoring.")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap for smoke testing.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    report_df, _ = run_texture_clustering(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        split=args.split,
        device=args.device,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
        predictions_csv=args.predictions_csv,
    )
    print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Four-detector steganalysis gap benchmark for StegShield (Member 4).

Benchmarks four detectors on ``split == "test"`` (plus ``split == "ood_test"``
if present and JPEG QF 75 / 90 / 95 stress tests):
1. Classical PoV / RS (Chi-Square Pairs-of-Values + Fridrich RS analysis)
2. 5x5 KV-Residual ML (SRM 5x5 KV high-pass residual features + ML classifier)
3. EfficientNet-B2 (deep CNN detector)
4. Tiled Hybrid Ensemble via ``explainability.heatmap.score_image_tiles()``

Outputs:
- ``artifacts/gap_benchmark_report.csv`` (with ``tiled_ensemble_weighted_auc``,
  ``tiled_ensemble_roc_auc``, ``tiled_ensemble_family_accuracy``)
- ``artifacts/texture_auc_report.csv`` (with ``tiled_ensemble_weighted_auc``,
  ``tiled_ensemble_roc_auc``, ``tiled_ensemble_family_accuracy``)
- ``artifacts/csm_qf_report.csv`` (with ``tiled_ensemble_weighted_auc``,
  ``tiled_ensemble_roc_auc``, ``tiled_ensemble_family_accuracy``)
- ``artifacts/psnr_vs_auc.png`` (4-series scatter with purple ``#9334e6`` Tiled
  Hybrid Ensemble, non-overlapping regime offsets, subtle leader arrows, and
  right-hand ``xlim`` headroom)
- ``artifacts/gap_comparison.png`` (3-panel grouped bar comparison across
  Regimes, Texture Tiers, and JPEG QF 75/90/95 including purple ``#9334e6``
  Tiled Ensemble bars)
"""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluation import (
    CANONICAL_REGIMES,
    JPEG_QFS,
    TEXTURE_TIERS,
    alaska_weighted_auc,
    compute_family_accuracy,
    ensure_artifacts_dir,
    estimate_jpeg_qf,
    invoke_score_image_tiles,
    load_image_rgb,
    load_manifest,
    recompress_jpeg_rgb,
    resolve_project_root,
    safe_roc_auc,
)
from evaluation.evaluate import (
    EfficientNetB2Bundle,
    attach_psnr_ssim_metrics,
    load_efficientnet_b2,
    score_efficientnet_arrays,
)
from evaluation.texture_clustering import (
    assign_texture_clusters,
    build_texture_auc_report,
)

LOGGER = logging.getLogger("stegshield.evaluation.gap_benchmark")

# Exact SRM 5x5 KV high-pass residual kernel (Fridrich & Kodovsky)
KV_KERNEL_5X5 = (
    np.array(
        [
            [-1.0, 2.0, -2.0, 2.0, -1.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-2.0, 8.0, -12.0, 8.0, -2.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-1.0, 2.0, -2.0, 2.0, -1.0],
        ],
        dtype=np.float64,
    )
    / 12.0
)

# Consistent visual styling across all benchmark plots
DETECTOR_STYLE: List[Dict[str, Any]] = [
    {
        "key": "classical_pov",
        "label": "Classical PoV / RS",
        "color": "#dc2626",
        "marker": "o",
        "size": 88,
        "zorder": 3,
    },
    {
        "key": "kv_residual_ml",
        "label": "5x5 KV-Residual ML",
        "color": "#d97706",
        "marker": "s",
        "size": 88,
        "zorder": 4,
    },
    {
        "key": "effnet_b2",
        "label": "EfficientNet-B2",
        "color": "#2563eb",
        "marker": "^",
        "size": 96,
        "zorder": 5,
    },
    {
        "key": "tiled_ensemble",
        "label": "Tiled Hybrid Ensemble",
        "color": "#9334e6",
        "marker": "D",
        "size": 116,
        "zorder": 6,
    },
]

DETECTOR_SCORE_COLS: Dict[str, str] = {
    "classical_pov": "classical_pov_score",
    "kv_residual_ml": "kv_residual_ml_score",
    "effnet_b2": "effnet_b2_score",
    "tiled_ensemble": "tiled_ensemble_score",
}


# ---------------------------------------------------------------------------
# Detector 1: Classical Chi-Square PoV + Fridrich RS Spatial Steganalysis
# ---------------------------------------------------------------------------


def _chi2_sf(chi2_stat: float, df: int) -> float:
    """Survival function P(Chi2_df >= chi2_stat) with Wilson-Hilferty fallback."""
    if df <= 0 or not math.isfinite(chi2_stat):
        return 0.0
    try:
        from scipy.stats import chi2

        return float(chi2.sf(chi2_stat, df))
    except ImportError:
        # Wilson-Hilferty normal approximation to chi-square distribution
        k = float(df)
        z = ((chi2_stat / k) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * k))) / math.sqrt(
            2.0 / (9.0 * k)
        )
        return float(0.5 * math.erfc(z / math.sqrt(2.0)))


def _chi_square_pov_channel(channel_u8: np.ndarray) -> float:
    """Compute Westfeld & Pfitzmann Chi-Square PoV stego probability on a uint8 channel."""
    flat = channel_u8.ravel()
    n = flat.size
    if n < 64:
        return 0.0

    best_p = 0.0
    # Evaluate sequential prefix slices (25%, 50%, 100%) to catch sequential LSB
    for frac in (0.25, 0.5, 1.0):
        seg = flat[: max(64, int(n * frac))]
        hist = np.bincount(seg, minlength=256).astype(np.float64)
        even = hist[0::2]
        odd = hist[1::2]
        expected = 0.5 * (even + odd)
        valid = expected >= 5.0
        dof = int(np.sum(valid)) - 1
        if dof <= 0:
            continue
        chi2_stat = float(np.sum(((even[valid] - expected[valid]) ** 2) / expected[valid]))
        pval = _chi2_sf(chi2_stat, dof)
        if pval > best_p:
            best_p = pval
    return float(np.clip(best_p, 0.0, 1.0))


def _rs_group_stats(channel_i16: np.ndarray) -> Tuple[float, float, float, float]:
    """Vectorized Fridrich RS Regular/Singular fractions for mask M=[0,1,1,0] and -M."""
    h, w = channel_i16.shape
    w4 = (w // 4) * 4
    if w4 < 4:
        return 0.0, 0.0, 0.0, 0.0
    groups = channel_i16[:, :w4].reshape(-1, 4)

    # Smoothness discrimination function f(x1,x2,x3,x4) = sum |x_{i+1} - x_i|
    f_orig = (
        np.abs(groups[:, 1] - groups[:, 0])
        + np.abs(groups[:, 2] - groups[:, 1])
        + np.abs(groups[:, 3] - groups[:, 2])
    )

    # Positive mask M = [0, 1, 1, 0]: F_1 flips LSB (x ^ 1) on middle two pixels
    g_pos = groups.copy()
    g_pos[:, 1] = g_pos[:, 1] ^ 1
    g_pos[:, 2] = g_pos[:, 2] ^ 1
    f_pos = (
        np.abs(g_pos[:, 1] - g_pos[:, 0])
        + np.abs(g_pos[:, 2] - g_pos[:, 1])
        + np.abs(g_pos[:, 3] - g_pos[:, 2])
    )

    # Negative mask -M = [0, -1, -1, 0]: F_{-1} shifted flip ((x + 1) ^ 1) - 1
    g_neg = groups.copy()
    g_neg[:, 1] = ((g_neg[:, 1] + 1) ^ 1) - 1
    g_neg[:, 2] = ((g_neg[:, 2] + 1) ^ 1) - 1
    f_neg = (
        np.abs(g_neg[:, 1] - g_neg[:, 0])
        + np.abs(g_neg[:, 2] - g_neg[:, 1])
        + np.abs(g_neg[:, 3] - g_neg[:, 2])
    )

    n_groups = float(groups.shape[0])
    rm = float(np.sum(f_pos > f_orig)) / n_groups
    sm = float(np.sum(f_pos < f_orig)) / n_groups
    r_neg = float(np.sum(f_neg > f_orig)) / n_groups
    s_neg = float(np.sum(f_neg < f_orig)) / n_groups
    return rm, sm, r_neg, s_neg


def _rs_payload_channel(channel_u8: np.ndarray) -> float:
    """Estimate embedded LSB payload fraction in [0, 1] using Fridrich RS analysis."""
    ch = channel_u8.astype(np.int16)
    ch_flipped = ch ^ 1

    rm, sm, r_neg, s_neg = _rs_group_stats(ch)
    rm_p, sm_p, r_neg_p, s_neg_p = _rs_group_stats(ch_flipped)

    d0 = rm - sm
    d1 = rm_p - sm_p
    dm0 = r_neg - s_neg
    dm1 = r_neg_p - s_neg_p

    # Quadratic: 2*(d1 + d0)*x^2 + (dm0 - dm1 - d1 - 3*d0)*x + (d0 - dm0) = 0
    a = 2.0 * (d1 + d0)
    b = dm0 - dm1 - d1 - 3.0 * d0
    c = d0 - dm0

    est_payload = 0.0
    if abs(a) > 1e-12:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sqrt_d = math.sqrt(disc)
            r1 = (-b + sqrt_d) / (2.0 * a)
            r2 = (-b - sqrt_d) / (2.0 * a)
            x = r1 if abs(r1) <= abs(r2) else r2
            denom = x - 0.5
            if abs(denom) > 1e-9:
                est_payload = abs(x / denom)
    elif abs(b) > 1e-12:
        x = -c / b
        denom = x - 0.5
        if abs(denom) > 1e-9:
            est_payload = abs(x / denom)

    # Also incorporate direct R/S asymmetry for robustness against heavy LSB/SSB-4
    asymmetry = abs(rm - r_neg) + abs(sm - s_neg)
    return float(np.clip(max(est_payload, asymmetry), 0.0, 1.0))


def score_classical_pov_rs(img_rgb: np.ndarray) -> float:
    """Score a single RGB uint8 image with Classical Chi-Square PoV + RS Analysis."""
    arr = np.asarray(img_rgb, dtype=np.uint8)
    if arr.ndim == 2:
        channels = [arr]
    else:
        channels = [arr[..., c] for c in range(min(3, arr.shape[2]))]

    pov_scores = [_chi_square_pov_channel(ch) for ch in channels]
    rs_scores = [_rs_payload_channel(ch) for ch in channels]

    pov = float(max(pov_scores)) if pov_scores else 0.0
    rs = float(np.mean(rs_scores)) if rs_scores else 0.0
    # Combine complementary signals: PoV excels at sequential LSB, RS at random LSB
    return float(np.clip(0.5 * pov + 0.5 * rs, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Detector 2: 5x5 KV-Residual ML
# ---------------------------------------------------------------------------


def _convolve_5x5(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Reflect-padded 5x5 convolution (OpenCV -> SciPy -> pure NumPy)."""
    try:
        import cv2

        return cv2.filter2D(gray, cv2.CV_64F, kernel, borderType=cv2.BORDER_REFLECT_101)
    except ImportError:
        try:
            from scipy.ndimage import convolve

            return convolve(gray, kernel, mode="reflect")
        except ImportError:
            p = np.pad(gray, ((2, 2), (2, 2)), mode="reflect")
            h, w = gray.shape
            out = np.zeros((h, w), dtype=np.float64)
            for dy in range(5):
                for dx in range(5):
                    wk = float(kernel[dy, dx])
                    if wk != 0.0:
                        out += wk * p[dy : dy + h, dx : dx + w]
            return out


def _residual_channel_features(channel_f64: np.ndarray) -> List[float]:
    """Extract SRM-style 5x5 KV high-pass residual moments, histograms, and co-occurrences."""
    res = _convolve_5x5(channel_f64, KV_KERNEL_5X5)
    flat = res.ravel()
    mean = float(np.mean(flat))
    std = float(np.std(flat))
    abs_mean = float(np.mean(np.abs(flat)))
    energy = float(np.mean(flat * flat))

    if std > 1e-9:
        normed = (flat - mean) / std
        skew = float(np.mean(normed**3))
        kurt = float(np.mean(normed**4)) - 3.0
    else:
        skew = 0.0
        kurt = 0.0

    quantiles = np.percentile(flat, [5, 25, 50, 75, 95]).astype(np.float64).tolist()

    # Truncated quantized residual histogram (T=3 -> 7 bins in [-3, +3]) at q=1 and q=2
    feats: List[float] = [mean, std, abs_mean, energy, skew, kurt] + quantiles
    for q_step in (1.0, 2.0):
        q = np.clip(np.rint(res / q_step), -3, 3).astype(np.int64) + 3
        hist = np.bincount(q.ravel(), minlength=7).astype(np.float64)
        hist /= max(1.0, float(q.size))
        feats.extend(hist.tolist())

        # 1st-order horizontal & vertical co-occurrence summary (diagonal + abs diff)
        if q.shape[1] > 1:
            h_same = float(np.mean(q[:, :-1] == q[:, 1:]))
            h_diff = float(np.mean(np.abs(q[:, :-1] - q[:, 1:])))
        else:
            h_same, h_diff = 0.0, 0.0
        if q.shape[0] > 1:
            v_same = float(np.mean(q[:-1, :] == q[1:, :]))
            v_diff = float(np.mean(np.abs(q[:-1, :] - q[1:, :])))
        else:
            v_same, v_diff = 0.0, 0.0
        feats.extend([h_same, h_diff, v_same, v_diff])

    return feats


def extract_kv_residual_features(img_rgb: np.ndarray) -> np.ndarray:
    """Compute 5x5 KV-Residual feature vector across RGB channels and luminance."""
    arr = np.asarray(img_rgb, dtype=np.float64)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    feats: List[float] = []
    for ch in (arr[..., 0], arr[..., 1], arr[..., 2], gray):
        feats.extend(_residual_channel_features(ch))
    return np.asarray(feats, dtype=np.float64)


class KVResidualMLDetector:
    """5x5 KV-Residual ML detector with checkpoint reuse or clean ``split=='train'`` fit."""

    def __init__(
        self,
        model: Any,
        feature_fn: Callable[[np.ndarray], np.ndarray] = extract_kv_residual_features,
    ) -> None:
        self.model = model
        self.feature_fn = feature_fn

    @classmethod
    def load_or_train(
        cls,
        manifest_df: pd.DataFrame,
        model_path: Optional[str | Path] = None,
        artifacts_dir: Optional[str | Path] = None,
        max_train_samples: int = 4000,
    ) -> "KVResidualMLDetector":
        """Load a pre-trained KV-Residual ML artifact if compatible, else fit on ``split=='train'``."""
        root = resolve_project_root()
        art_dir = ensure_artifacts_dir(artifacts_dir)

        # Check for project-native feature extractor if present
        native_feat_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
        for mod_name in (
            "baselines.kv_residual",
            "models.kv_residual",
            "features.kv_residual",
            "detectors.kv_residual",
        ):
            try:
                mod = importlib.import_module(mod_name)
                for fn_name in (
                    "extract_kv_residual_features",
                    "extract_kv_features",
                    "extract_features",
                ):
                    fn = getattr(mod, fn_name, None)
                    if callable(fn):
                        native_feat_fn = fn
                        break
            except Exception:
                continue
            if native_feat_fn is not None:
                break

        candidates: List[Path] = []
        if model_path is not None:
            candidates.append(Path(model_path))
        candidates.extend(
            [
                art_dir / "kv_residual_model.joblib",
                art_dir / "kv_residual_ml.joblib",
                art_dir / "kv_ml_model.joblib",
                art_dir / "kv_residual_model.pkl",
                art_dir / "kv_ml_model.pkl",
                root / "models" / "kv_residual_model.joblib",
                root / "checkpoints" / "kv_residual_model.joblib",
            ]
        )

        # Try loading saved model and verifying feature dimensionality
        probe_feat = extract_kv_residual_features(np.zeros((32, 32, 3), dtype=np.uint8))
        for cand in candidates:
            if not cand.is_file():
                continue
            loaded = cls._load_serialized_model(cand)
            if loaded is None:
                continue
            expected_n = getattr(loaded, "n_features_in_", None)
            if native_feat_fn is not None:
                try:
                    nat_probe = np.asarray(
                        native_feat_fn(np.zeros((32, 32, 3), dtype=np.uint8)),
                        dtype=np.float64,
                    ).ravel()
                    if expected_n is None or int(expected_n) == int(nat_probe.size):
                        LOGGER.info("Loaded KV-Residual ML model from %s (project extractor)", cand)
                        return cls(loaded, feature_fn=native_feat_fn)
                except Exception:
                    pass
            if expected_n is None or int(expected_n) == int(probe_feat.size):
                LOGGER.info("Loaded KV-Residual ML model from %s", cand)
                return cls(loaded, feature_fn=extract_kv_residual_features)
            LOGGER.warning(
                "Skipping %s due to feature dimension mismatch (expected %s, built-in=%d)",
                cand,
                expected_n,
                probe_feat.size,
            )

        # Train cleanly on split == "train" ONLY (zero leakage from val/test/ood_test)
        train_df = manifest_df[manifest_df["split"] == "train"].copy()
        if train_df.empty or train_df["label"].nunique() < 2:
            raise RuntimeError(
                "No compatible saved KV-Residual ML model found and manifest lacks a "
                "two-class split=='train' partition to fit one."
            )

        if len(train_df) > max_train_samples:
            # Stratified subsample for deterministic, bounded training time
            half = max_train_samples // 2
            c_df = train_df[train_df["label"] == 0]
            s_df = train_df[train_df["label"] == 1]
            c_df = c_df.sample(n=min(len(c_df), half), random_state=42)
            s_df = s_df.sample(n=min(len(s_df), max_train_samples - len(c_df)), random_state=42)
            train_df = pd.concat([c_df, s_df], ignore_index=True)

        LOGGER.info(
            "Fitting 5x5 KV-Residual ML detector on %d split=='train' images...", len(train_df)
        )
        X_train = np.vstack(
            [extract_kv_residual_features(load_image_rgb(fp)) for fp in train_df["filepath"]]
        )
        y_train = train_df["label"].to_numpy(dtype=np.int64)

        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=6,
                        learning_rate=0.06,
                        random_state=42,
                    ),
                ),
            ]
        )
        clf.fit(X_train, y_train)

        save_path = art_dir / "kv_residual_model.joblib"
        try:
            import joblib

            joblib.dump(clf, save_path)
            LOGGER.info("Saved fitted 5x5 KV-Residual ML model to %s", save_path)
        except Exception as exc:
            LOGGER.warning("Could not persist KV-Residual ML model to %s: %s", save_path, exc)

        return cls(clf, feature_fn=extract_kv_residual_features)

    @staticmethod
    def _load_serialized_model(path: Path) -> Any:
        try:
            import joblib

            return joblib.load(path)
        except Exception:
            try:
                import pickle

                with open(path, "rb") as fh:
                    return pickle.load(fh)
            except Exception as exc:
                LOGGER.warning("Failed loading %s: %s", path, exc)
                return None

    def score_images(self, images_rgb: Sequence[np.ndarray]) -> np.ndarray:
        if not images_rgb:
            return np.empty(0, dtype=np.float64)
        feats = np.vstack(
            [np.asarray(self.feature_fn(img), dtype=np.float64).ravel() for img in images_rgb]
        )
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(feats)
            if probs.ndim == 2 and probs.shape[1] >= 2:
                return np.clip(probs[:, 1].astype(np.float64), 0.0, 1.0)
            return np.clip(probs.ravel().astype(np.float64), 0.0, 1.0)
        if hasattr(self.model, "decision_function"):
            raw = np.asarray(self.model.decision_function(feats), dtype=np.float64).ravel()
            return 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
        preds = np.asarray(self.model.predict(feats), dtype=np.float64).ravel()
        return np.clip(preds, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Detector 4: Tiled Hybrid Ensemble (explainability.heatmap.score_image_tiles)
# ---------------------------------------------------------------------------


def _load_score_image_tiles_fn() -> Callable[..., Any]:
    """Import ``explainability.heatmap.score_image_tiles`` from the StegShield repo."""
    try:
        from explainability.heatmap import score_image_tiles

        return score_image_tiles
    except ImportError as exc:
        raise ImportError(
            "Could not import explainability.heatmap.score_image_tiles. "
            "Ensure explainability/heatmap.py is present on PYTHONPATH."
        ) from exc


def score_all_four_detectors(
    df: pd.DataFrame,
    *,
    effnet_bundle: EfficientNetB2Bundle,
    kv_detector: KVResidualMLDetector,
    score_tiles_fn: Callable[..., Any],
    batch_size: int = 32,
    jpeg_quality: Optional[int] = None,
) -> pd.DataFrame:
    """Score every row in ``df`` using all 4 detectors (optionally after JPEG recompression)."""
    out = df.copy().reset_index(drop=True)
    if out.empty:
        for col in DETECTOR_SCORE_COLS.values():
            out[col] = np.empty(0, dtype=np.float64)
        out["effnet_b2_pred_family"] = pd.Series(dtype=object)
        out["tiled_ensemble_pred_family"] = pd.Series(dtype=object)
        return out

    images_rgb: List[np.ndarray] = []
    filepaths = out["filepath"].tolist()
    for fp in filepaths:
        img = load_image_rgb(fp)
        if jpeg_quality is not None:
            img = recompress_jpeg_rgb(img, quality=jpeg_quality)
        images_rgb.append(img)

    # 1. Classical PoV / RS
    classical_scores = np.array(
        [score_classical_pov_rs(img) for img in images_rgb], dtype=np.float64
    )

    # 2. 5x5 KV-Residual ML
    kv_scores = kv_detector.score_images(images_rgb)

    # 3. EfficientNet-B2
    effnet_scores, effnet_fams = score_efficientnet_arrays(
        images_rgb, bundle=effnet_bundle, batch_size=batch_size
    )

    # 4. Tiled Hybrid Ensemble via explainability.heatmap.score_image_tiles()
    tile_kwargs: Dict[str, Any] = {
        "model": effnet_bundle.model,
        "effnet_model": effnet_bundle.model,
        "cnn_model": effnet_bundle.model,
        "kv_model": kv_detector.model,
        "ml_model": kv_detector.model,
        "residual_bundle": (
            "artifacts/residual_ml_model.joblib"
            if Path("artifacts/residual_ml_model.joblib").exists()
            else kv_detector.model
        ),
        "device": effnet_bundle.device,
    }
    tiled_scores = np.empty(len(images_rgb), dtype=np.float64)
    tiled_fams: List[Optional[str]] = []
    for idx, (img, fp) in enumerate(zip(images_rgb, filepaths)):
        sc, fam, _ = invoke_score_image_tiles(
            score_tiles_fn,
            image_rgb=img,
            image_path=fp,
            jpeg_quality=jpeg_quality,
            extra_kwargs=tile_kwargs,
        )
        tiled_scores[idx] = sc
        tiled_fams.append(fam)

    out["classical_pov_score"] = classical_scores
    out["kv_residual_ml_score"] = kv_scores
    out["effnet_b2_score"] = effnet_scores
    out["effnet_b2_pred_family"] = effnet_fams
    out["tiled_ensemble_score"] = tiled_scores
    out["tiled_ensemble_pred_family"] = tiled_fams
    return out


# ---------------------------------------------------------------------------
# Metric Aggregation Across All 4 Detectors
# ---------------------------------------------------------------------------


def _summarize_four_detectors(sub_df: pd.DataFrame) -> Dict[str, Any]:
    """Compute ROC-AUC, Weighted AUC, and Family Accuracy for all 4 detectors."""
    y_true = sub_df["label"].to_numpy(dtype=np.int64) if not sub_df.empty else np.empty(0, dtype=np.int64)
    metrics: Dict[str, Any] = {
        "n_total": int(len(sub_df)),
        "n_cover": int(np.sum(y_true == 0)),
        "n_stego": int(np.sum(y_true == 1)),
    }

    for prefix, scol in DETECTOR_SCORE_COLS.items():
        if not sub_df.empty and scol in sub_df.columns:
            ys = pd.to_numeric(sub_df[scol], errors="coerce").to_numpy(dtype=np.float64)
            metrics[f"{prefix}_roc_auc"] = safe_roc_auc(y_true, ys)
            metrics[f"{prefix}_weighted_auc"] = alaska_weighted_auc(y_true, ys)
        else:
            metrics[f"{prefix}_roc_auc"] = float("nan")
            metrics[f"{prefix}_weighted_auc"] = float("nan")

    # Family classification accuracy
    if not sub_df.empty and "family" in sub_df.columns and "effnet_b2_pred_family" in sub_df.columns:
        metrics["effnet_b2_family_accuracy"] = compute_family_accuracy(
            sub_df["family"], sub_df["effnet_b2_pred_family"]
        )
    else:
        metrics["effnet_b2_family_accuracy"] = float("nan")

    if not sub_df.empty and "family" in sub_df.columns and "tiled_ensemble_pred_family" in sub_df.columns:
        metrics["tiled_ensemble_family_accuracy"] = compute_family_accuracy(
            sub_df["family"], sub_df["tiled_ensemble_pred_family"]
        )
    else:
        metrics["tiled_ensemble_family_accuracy"] = float("nan")

    # Helpful gap deltas
    c_auc = metrics["classical_pov_roc_auc"]
    e_auc = metrics["effnet_b2_roc_auc"]
    t_auc = metrics["tiled_ensemble_roc_auc"]
    metrics["gap_effnet_vs_classical"] = (
        float(e_auc - c_auc) if (math.isfinite(e_auc) and math.isfinite(c_auc)) else float("nan")
    )
    metrics["gap_tiled_vs_effnet"] = (
        float(t_auc - e_auc) if (math.isfinite(t_auc) and math.isfinite(e_auc)) else float("nan")
    )
    return metrics


def _select_regime_subset(df_split: pd.DataFrame, regime: str) -> pd.DataFrame:
    stego = df_split[(df_split["label"] == 1) & (df_split["regime"] == regime)]
    if stego.empty:
        return stego
    stego_datasets = set(stego["dataset"].unique())
    covers = df_split[(df_split["label"] == 0) & (df_split["dataset"].isin(stego_datasets))]
    if covers.empty:
        covers = df_split[df_split["label"] == 0]
    return pd.concat([covers, stego], ignore_index=True)


# ---------------------------------------------------------------------------
# Plot 1: artifacts/psnr_vs_auc.png (4 Scatter Series + Non-Overlapping Labels)
# ---------------------------------------------------------------------------


def _compute_non_overlapping_regime_offsets(
    regime_points: List[Tuple[str, float, float]],
) -> Dict[str, Tuple[float, float, str, str]]:
    """Compute explicit non-overlapping ``(dx_pts, dy_pts, ha, va)`` label offsets.

    Specifically separates ``0.4 bpp`` (shifted up-left) and ``0.2 bpp``
    (shifted right-down into right-hand ``xlim`` headroom) so their labels
    never collide even when their mean PSNRs are within 1–2 dB.
    """
    # Explicit curated baseline offsets keyed by regime name
    explicit_defaults: Dict[str, Tuple[float, float, str, str]] = {
        "SSB-4": (16.0, -24.0, "left", "top"),
        "LSB": (-18.0, -24.0, "right", "top"),
        "0.4 bpp": (-28.0, 22.0, "right", "bottom"),
        "0.2 bpp": (26.0, -20.0, "left", "top"),
    }

    offsets: Dict[str, Tuple[float, float, str, str]] = {}
    for rg, _, _ in regime_points:
        if rg in explicit_defaults:
            offsets[rg] = explicit_defaults[rg]
        else:
            offsets[rg] = (14.0, 16.0, "left", "bottom")

    # Extra guard: if 0.2 bpp and 0.4 bpp both exist, guarantee opposite sides
    # and clean vertical separation regardless of dataset-specific PSNR/AUC ordering.
    pts_map = {rg: (x, y) for rg, x, y in regime_points}
    if "0.2 bpp" in pts_map and "0.4 bpp" in pts_map:
        x02, y02 = pts_map["0.2 bpp"]
        x04, y04 = pts_map["0.4 bpp"]
        if x02 >= x04:
            # Standard physical ordering: 0.2 bpp has higher PSNR (further right)
            offsets["0.4 bpp"] = (-28.0, 22.0 if y04 <= 0.94 else -24.0, "right", "center")
            offsets["0.2 bpp"] = (28.0, -18.0 if y02 >= 0.56 else 18.0, "left", "center")
            # Ensure vertical separation when AUCs are close
            if abs(y02 - y04) < 0.08:
                offsets["0.4 bpp"] = (-30.0, 24.0 if y04 < 0.96 else 14.0, "right", "bottom")
                offsets["0.2 bpp"] = (28.0, -22.0, "left", "top")
        else:
            # Inverted ordering edge case
            offsets["0.2 bpp"] = (-28.0, 22.0, "right", "bottom")
            offsets["0.4 bpp"] = (28.0, -22.0, "left", "top")

    return offsets


def plot_psnr_vs_auc_4series(
    regime_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot 4-detector PSNR vs. ROC-AUC scatter plot and save ``artifacts/psnr_vs_auc.png``.

    Features:
    - 4 scatter series: Classical PoV, 5x5 KV-Residual ML, EfficientNet-B2,
      and purple ``#9334e6`` Tiled Hybrid Ensemble.
    - Explicit non-overlapping regime offsets + subtle leader arrows.
    - Generous right-hand ``xlim`` headroom so ``0.2 bpp`` and ``0.4 bpp`` labels
      never collide or clip against the right axis spine.
    """
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    plot_df = regime_df.dropna(subset=["mean_psnr"]).copy()
    if not plot_df.empty:
        plot_df = plot_df.sort_values(by="mean_psnr", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.4, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fafafa")

    ax.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=1, label="Chance (0.50)")
    ax.grid(True, linestyle=":", color="#cbd5e1", alpha=0.85, zorder=0)

    if plot_df.empty:
        ax.text(
            0.5,
            0.5,
            "No regimes with finite PSNR available for plotting.",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#64748b",
            fontsize=11,
        )
    else:
        psnrs = plot_df["mean_psnr"].to_numpy(dtype=np.float64)
        for x_val in psnrs:
            ax.axvline(x_val, color="#e2e8f0", linestyle=":", linewidth=1.0, zorder=1)

        for spec in DETECTOR_STYLE:
            col = f"{spec['key']}_roc_auc"
            if col not in plot_df.columns:
                continue
            sub = plot_df.dropna(subset=[col])
            if sub.empty:
                continue
            xs = sub["mean_psnr"].to_numpy(dtype=np.float64)
            ys = sub[col].to_numpy(dtype=np.float64)

            ax.plot(
                xs,
                ys,
                color=spec["color"],
                alpha=0.38 if spec["key"] != "tiled_ensemble" else 0.65,
                linewidth=1.5 if spec["key"] != "tiled_ensemble" else 2.2,
                zorder=spec["zorder"] - 1,
            )
            ax.scatter(
                xs,
                ys,
                s=spec["size"],
                color=spec["color"],
                marker=spec["marker"],
                edgecolors="white",
                linewidths=1.4,
                label=spec["label"],
                zorder=spec["zorder"],
            )

        # Anchor each regime callout to its top-performing detector (preferring Tiled Ensemble)
        regime_points: List[Tuple[str, float, float]] = []
        for _, row in plot_df.iterrows():
            rg = str(row["regime"])
            x_val = float(row["mean_psnr"])
            y_candidates = [
                float(row[f"{s['key']}_roc_auc"])
                for s in DETECTOR_STYLE
                if f"{s['key']}_roc_auc" in row and pd.notna(row[f"{s['key']}_roc_auc"])
            ]
            if not y_candidates:
                continue
            y_anchor = (
                float(row["tiled_ensemble_roc_auc"])
                if pd.notna(row.get("tiled_ensemble_roc_auc"))
                else max(y_candidates)
            )
            regime_points.append((rg, x_val, y_anchor))

        offsets = _compute_non_overlapping_regime_offsets(regime_points)
        for rg, x_val, y_anchor in regime_points:
            dx, dy, ha, va = offsets[rg]
            ax.annotate(
                f"{rg}\n({x_val:.1f} dB)",
                xy=(x_val, y_anchor),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                fontsize=9.2,
                fontweight="semibold",
                color="#0f172a",
                bbox=dict(
                    boxstyle="round,pad=0.30",
                    facecolor="white",
                    edgecolor="#94a3b8",
                    linewidth=0.9,
                    alpha=0.94,
                ),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color="#64748b",
                    lw=0.95,
                    alpha=0.80,
                    shrinkA=2,
                    shrinkB=6,
                    connectionstyle="arc3,rad=0.14",
                ),
                zorder=8,
            )

        # Explicit right-hand xlim headroom (+30% of span) so 0.2 bpp & 0.4 bpp never collide/clip
        x_min, x_max = float(np.min(psnrs)), float(np.max(psnrs))
        x_span = max(x_max - x_min, 6.0)
        ax.set_xlim(x_min - 0.14 * x_span, x_max + 0.30 * x_span)

    ax.set_ylim(0.42, 1.08)
    ax.set_xlabel("Mean Stego PSNR (dB)  ->  Higher Stealth", fontsize=11.5, fontweight="semibold", color="#1e293b")
    ax.set_ylabel("Detection ROC-AUC", fontsize=11.5, fontweight="semibold", color="#1e293b")
    ax.set_title(
        "StegShield Detection Gap: PSNR vs. ROC-AUC Across Embedding Regimes",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        fontsize=9.5,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved 4-series PSNR vs. AUC plot to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Plot 2: 3-Panel artifacts/gap_comparison.png
# ---------------------------------------------------------------------------


def _draw_grouped_bars(
    ax: Any,
    categories: Sequence[str],
    series_values: Dict[str, List[float]],
    title: str,
    xlabel: str,
) -> None:
    ax.set_facecolor("#fafafa")
    ax.axhline(0.50, color="#94a3b8", linestyle="--", linewidth=1.0, zorder=1)
    ax.grid(True, axis="y", linestyle=":", color="#cbd5e1", alpha=0.85, zorder=0)

    n_cats = len(categories)
    if n_cats == 0:
        ax.text(
            0.5,
            0.5,
            "No data available",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="#64748b",
        )
        ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a", pad=10)
        return

    n_det = len(DETECTOR_STYLE)
    x = np.arange(n_cats, dtype=np.float64)
    total_width = 0.78
    bar_width = total_width / n_det

    for idx, spec in enumerate(DETECTOR_STYLE):
        key = spec["key"]
        vals = series_values.get(key, [float("nan")] * n_cats)
        plot_vals = [v if (v is not None and math.isfinite(v)) else 0.0 for v in vals]
        offsets = x - 0.5 * total_width + (idx + 0.5) * bar_width

        bars = ax.bar(
            offsets,
            plot_vals,
            width=bar_width * 0.92,
            color=spec["color"],
            edgecolor="white",
            linewidth=0.7,
            label=spec["label"],
            zorder=3 if key != "tiled_ensemble" else 4,
        )

        for bar, raw_v in zip(bars, vals):
            if raw_v is None or not math.isfinite(raw_v):
                continue
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(1.045, raw_v + 0.012),
                f"{raw_v:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold" if key == "tiled_ensemble" else "normal",
                color="#581c87" if key == "tiled_ensemble" else "#334155",
                rotation=0 if n_cats <= 4 else 45,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        categories,
        fontsize=9.8,
        fontweight="semibold",
        color="#1e293b",
        rotation=12 if n_cats > 4 else 0,
    )
    ax.set_xlabel(xlabel, fontsize=10.5, fontweight="semibold", color="#1e293b", labelpad=8)
    ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a", pad=10)
    ax.set_ylim(0.0, 1.12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_gap_comparison_3panel(
    regime_df: pd.DataFrame,
    texture_df: pd.DataFrame,
    qf_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot 3-panel grouped bar comparison across Regimes, Texture Tiers, and JPEG QF 75/90/95."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.4), sharey=True)
    fig.patch.set_facecolor("white")

    # Panel 1: Regimes (0.2 bpp, 0.4 bpp, LSB, SSB-4, plus OOD if present)
    reg_cats = regime_df["regime"].astype(str).tolist() if not regime_df.empty else []
    reg_vals = {
        spec["key"]: (
            pd.to_numeric(regime_df.get(f"{spec['key']}_roc_auc"), errors="coerce").tolist()
            if not regime_df.empty and f"{spec['key']}_roc_auc" in regime_df.columns
            else []
        )
        for spec in DETECTOR_STYLE
    }
    _draw_grouped_bars(
        axes[0],
        reg_cats,
        reg_vals,
        title="A. Payload & Algorithm Regimes",
        xlabel="Embedding Regime",
    )
    axes[0].set_ylabel("Detection ROC-AUC", fontsize=11.5, fontweight="semibold", color="#1e293b")

    # Panel 2: Texture Tiers (Low, Medium, High)
    tex_sub = (
        texture_df[texture_df["texture_tier"].isin(TEXTURE_TIERS)].copy()
        if not texture_df.empty and "texture_tier" in texture_df.columns
        else pd.DataFrame()
    )
    if not tex_sub.empty:
        tier_order = {t: i for i, t in enumerate(TEXTURE_TIERS)}
        tex_sub["_order"] = tex_sub["texture_tier"].map(tier_order)
        tex_sub = tex_sub.sort_values("_order")
    tex_cats = tex_sub["texture_tier"].astype(str).tolist() if not tex_sub.empty else []
    tex_vals = {
        spec["key"]: (
            pd.to_numeric(tex_sub.get(f"{spec['key']}_roc_auc"), errors="coerce").tolist()
            if not tex_sub.empty and f"{spec['key']}_roc_auc" in tex_sub.columns
            else []
        )
        for spec in DETECTOR_STYLE
    }
    _draw_grouped_bars(
        axes[1],
        tex_cats,
        tex_vals,
        title="B. Spatial Texture Tiers (KMeans)",
        xlabel="Texture Complexity Tier",
    )

    # Panel 3: JPEG QF 75 / 90 / 95 Stress Test
    qf_sub = (
        qf_df[qf_df["qf"].isin(JPEG_QFS)].copy()
        if not qf_df.empty and "qf" in qf_df.columns
        else pd.DataFrame()
    )
    if not qf_sub.empty:
        # Prefer stress test rows when both stress and natural QF rows exist
        stress_only = qf_sub[qf_sub["condition"].astype(str).str.contains("Stress", case=False, na=False)]
        if len(stress_only) >= len(JPEG_QFS):
            qf_sub = stress_only
        qf_sub = qf_sub.drop_duplicates(subset=["qf"], keep="first").sort_values("qf")
    qf_cats = [f"QF {int(q)}" for q in qf_sub["qf"].tolist()] if not qf_sub.empty else []
    qf_vals = {
        spec["key"]: (
            pd.to_numeric(qf_sub.get(f"{spec['key']}_roc_auc"), errors="coerce").tolist()
            if not qf_sub.empty and f"{spec['key']}_roc_auc" in qf_sub.columns
            else []
        )
        for spec in DETECTOR_STYLE
    }
    _draw_grouped_bars(
        axes[2],
        qf_cats,
        qf_vals,
        title="C. JPEG Compression Stress Test",
        xlabel="JPEG Quality Factor",
    )

    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=len(DETECTOR_STYLE),
            frameon=True,
            facecolor="white",
            edgecolor="#cbd5e1",
            fontsize=10.5,
        )

    fig.suptitle(
        "StegShield 4-Detector Gap Comparison: Regimes, Texture Tiers & JPEG QF 75 / 90 / 95",
        fontsize=14,
        fontweight="bold",
        color="#0f172a",
        y=1.05,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved 3-panel gap comparison plot to %s", out_path)
    return out_path


# ---------------------------------------------------------------------------
# End-to-End Gap Benchmark Pipeline
# ---------------------------------------------------------------------------


def run_gap_benchmark(
    manifest_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    kv_model_path: Optional[str | Path] = None,
    artifacts_dir: Optional[str | Path] = None,
    device: str = "auto",
    batch_size: int = 32,
    img_size: Optional[int] = None,
    max_samples_per_split: Optional[int] = None,
    max_qf_stress_samples: Optional[int] = None,
) -> Dict[str, pd.DataFrame]:
    """Execute the full 4-detector StegShield gap benchmark and write all CSVs & plots."""
    art_dir = ensure_artifacts_dir(artifacts_dir)
    manifest = load_manifest(manifest_path)
    manifest_dir = Path(manifest.attrs.get("manifest_dir", "."))

    test_df = manifest[manifest["split"] == "test"].copy().reset_index(drop=True)
    if test_df.empty:
        raise ValueError("Manifest contains no split == 'test' rows.")
    if max_samples_per_split is not None and len(test_df) > max_samples_per_split:
        test_df = test_df.sample(n=max_samples_per_split, random_state=42).reset_index(drop=True)

    ood_df = manifest[manifest["split"] == "ood_test"].copy().reset_index(drop=True)
    if not ood_df.empty and max_samples_per_split is not None and len(ood_df) > max_samples_per_split:
        ood_df = ood_df.sample(n=max_samples_per_split, random_state=42).reset_index(drop=True)

    # Attach PSNR & SSIM (direct cover pair or sibling imageData*.csv)
    test_df = attach_psnr_ssim_metrics(test_df, manifest_dir=manifest_dir, full_manifest=manifest)
    if not ood_df.empty:
        ood_df = attach_psnr_ssim_metrics(ood_df, manifest_dir=manifest_dir, full_manifest=manifest)
        inferred_ood_qf = [
            float(q) if pd.notna(q) else (float(est) if (est := estimate_jpeg_qf(fp)) is not None else float("nan"))
            for q, fp in zip(ood_df["qf"], ood_df["filepath"])
        ]
        ood_df["qf"] = inferred_ood_qf

    # Load all detectors
    effnet_bundle = load_efficientnet_b2(
        checkpoint_path=checkpoint_path, device=device, img_size=img_size
    )
    kv_detector = KVResidualMLDetector.load_or_train(
        manifest_df=manifest,
        model_path=kv_model_path,
        artifacts_dir=art_dir,
    )
    score_tiles_fn = _load_score_image_tiles_fn()

    # 1. Score split == "test" with all 4 detectors
    LOGGER.info("Scoring split=='test' (%d images) with all 4 detectors...", len(test_df))
    scored_test = score_all_four_detectors(
        test_df,
        effnet_bundle=effnet_bundle,
        kv_detector=kv_detector,
        score_tiles_fn=score_tiles_fn,
        batch_size=batch_size,
    )

    # 2. Score split == "ood_test" (ALASKA2) if present
    scored_ood = pd.DataFrame()
    if not ood_df.empty:
        LOGGER.info("Scoring split=='ood_test' (%d images) with all 4 detectors...", len(ood_df))
        scored_ood = score_all_four_detectors(
            ood_df,
            effnet_bundle=effnet_bundle,
            kv_detector=kv_detector,
            score_tiles_fn=score_tiles_fn,
            batch_size=batch_size,
        )

    # 3. Build artifacts/gap_benchmark_report.csv
    gap_rows: List[Dict[str, Any]] = []
    overall_test = _summarize_four_detectors(scored_test)
    stego_test = scored_test[scored_test["label"] == 1]
    gap_rows.append(
        {
            "scope": "overall",
            "split": "test",
            "regime": "Overall (test)",
            "mean_psnr": float(pd.to_numeric(stego_test["psnr"], errors="coerce").mean()),
            "mean_ssim": float(pd.to_numeric(stego_test["ssim"], errors="coerce").mean()),
            **overall_test,
        }
    )

    if not scored_ood.empty:
        overall_ood = _summarize_four_detectors(scored_ood)
        stego_ood = scored_ood[scored_ood["label"] == 1]
        gap_rows.append(
            {
                "scope": "overall",
                "split": "ood_test",
                "regime": "ALASKA2 (ood_test)",
                "mean_psnr": float(pd.to_numeric(stego_ood["psnr"], errors="coerce").mean()),
                "mean_ssim": float(pd.to_numeric(stego_ood["ssim"], errors="coerce").mean()),
                **overall_ood,
            }
        )

    # Per-regime rows (0.2 bpp, 0.4 bpp, LSB, SSB-4 + any additional regimes)
    observed_regimes = [
        r for r in scored_test.loc[scored_test["label"] == 1, "regime"].unique().tolist()
        if r and r not in ("Cover", "Unknown")
    ]
    ordered_regimes = list(CANONICAL_REGIMES) + [
        r for r in sorted(observed_regimes) if r not in CANONICAL_REGIMES
    ]
    regime_plot_rows: List[Dict[str, Any]] = []
    for rg in ordered_regimes:
        sub_rg = _select_regime_subset(scored_test, rg)
        if sub_rg.empty:
            continue
        stego_rg = sub_rg[sub_rg["label"] == 1]
        entry = {
            "scope": "per_regime",
            "split": "test",
            "regime": rg,
            "mean_psnr": float(pd.to_numeric(stego_rg["psnr"], errors="coerce").mean()),
            "mean_ssim": float(pd.to_numeric(stego_rg["ssim"], errors="coerce").mean()),
            **_summarize_four_detectors(sub_rg),
        }
        gap_rows.append(entry)
        regime_plot_rows.append(entry)

    # Per-dataset rows
    for sp_name, sp_df in (("test", scored_test), ("ood_test", scored_ood)):
        if sp_df.empty:
            continue
        for ds_name, ds_df in sp_df.groupby("dataset", sort=True):
            stego_ds = ds_df[ds_df["label"] == 1]
            gap_rows.append(
                {
                    "scope": "per_dataset",
                    "split": sp_name,
                    "regime": str(ds_name),
                    "mean_psnr": float(pd.to_numeric(stego_ds["psnr"], errors="coerce").mean()),
                    "mean_ssim": float(pd.to_numeric(stego_ds["ssim"], errors="coerce").mean()),
                    **_summarize_four_detectors(ds_df),
                }
            )

    gap_report_df = pd.DataFrame(gap_rows)
    gap_csv = art_dir / "gap_benchmark_report.csv"
    gap_report_df.to_csv(gap_csv, index=False)
    LOGGER.info("Saved 4-detector gap benchmark report to %s", gap_csv)

    # 4. Texture clustering & artifacts/texture_auc_report.csv (with all 4 detectors)
    clustered_test = assign_texture_clusters(scored_test)
    texture_report_df = build_texture_auc_report(
        clustered_test,
        detector_score_cols=DETECTOR_SCORE_COLS,
        tiled_pred_family_col="tiled_ensemble_pred_family",
        output_path=art_dir / "texture_auc_report.csv",
    )

    # 5. Cover-Source Mismatch (CSM) & JPEG QF 75 / 90 / 95 Stress Test -> artifacts/csm_qf_report.csv
    csm_qf_rows: List[Dict[str, Any]] = [
        {
            "condition": "In-Domain (test)",
            "split": "test",
            "qf": float("nan"),
            **overall_test,
        }
    ]
    if not scored_ood.empty:
        csm_qf_rows.append(
            {
                "condition": "CSM / ALASKA2 (ood_test)",
                "split": "ood_test",
                "qf": float("nan"),
                **_summarize_four_detectors(scored_ood),
            }
        )
        for qf in JPEG_QFS:
            ood_qf = scored_ood[scored_ood["qf"].round() == qf]
            if not ood_qf.empty and ood_qf["label"].nunique() >= 2:
                csm_qf_rows.append(
                    {
                        "condition": f"ALASKA2 OOD QF {qf}",
                        "split": "ood_test",
                        "qf": int(qf),
                        **_summarize_four_detectors(ood_qf),
                    }
                )

    # JPEG QF 75 / 90 / 95 Stress Test on split == "test"
    stress_base = test_df
    if max_qf_stress_samples is not None and len(stress_base) > max_qf_stress_samples:
        stress_base = stress_base.sample(
            n=max_qf_stress_samples, random_state=42
        ).reset_index(drop=True)

    for qf in JPEG_QFS:
        LOGGER.info(
            "Running JPEG QF %d stress test on %d images across all 4 detectors...",
            qf,
            len(stress_base),
        )
        qf_scored = score_all_four_detectors(
            stress_base,
            effnet_bundle=effnet_bundle,
            kv_detector=kv_detector,
            score_tiles_fn=score_tiles_fn,
            batch_size=batch_size,
            jpeg_quality=qf,
        )
        csm_qf_rows.append(
            {
                "condition": f"JPEG Stress QF {qf}",
                "split": "test",
                "qf": int(qf),
                **_summarize_four_detectors(qf_scored),
            }
        )

    csm_qf_report_df = pd.DataFrame(csm_qf_rows)
    csm_qf_csv = art_dir / "csm_qf_report.csv"
    csm_qf_report_df.to_csv(csm_qf_csv, index=False)
    LOGGER.info("Saved CSM & JPEG QF stress test report to %s", csm_qf_csv)

    # 6. Plot artifacts/psnr_vs_auc.png (4 scatter series + non-overlapping regime offsets)
    regime_plot_df = pd.DataFrame(regime_plot_rows)
    canonical_psnr_df = (
        regime_plot_df[regime_plot_df["regime"].isin(CANONICAL_REGIMES)]
        if not regime_plot_df.empty
        else regime_plot_df
    )
    if canonical_psnr_df.empty:
        canonical_psnr_df = regime_plot_df
    plot_psnr_vs_auc_4series(canonical_psnr_df, art_dir / "psnr_vs_auc.png")

    # 7. Plot 3-panel artifacts/gap_comparison.png (Regimes, Texture Tiers, JPEG QF 75/90/95)
    panel1_df = canonical_psnr_df.copy()
    if not scored_ood.empty:
        ood_bar_row = pd.DataFrame(
            [
                {
                    "regime": "ALASKA2\n(OOD)",
                    **_summarize_four_detectors(scored_ood),
                }
            ]
        )
        panel1_df = pd.concat([panel1_df, ood_bar_row], ignore_index=True)

    plot_gap_comparison_3panel(
        regime_df=panel1_df,
        texture_df=texture_report_df,
        qf_df=csm_qf_report_df,
        output_path=art_dir / "gap_comparison.png",
    )

    return {
        "gap_benchmark_report": gap_report_df,
        "texture_auc_report": texture_report_df,
        "csm_qf_report": csm_qf_report_df,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run StegShield 4-detector gap benchmark (Classical PoV/RS, KV-Residual ML, EfficientNet-B2, Tiled Hybrid Ensemble)."
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to dataset manifest CSV.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to EfficientNet-B2 checkpoint.")
    parser.add_argument("--kv-model", type=str, default=None, help="Optional saved 5x5 KV-Residual ML model.")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Output directory (default: artifacts/).")
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda, cpu).")
    parser.add_argument("--batch-size", type=int, default=32, help="EfficientNet-B2 inference batch size.")
    parser.add_argument("--img-size", type=int, default=None, help="Override EfficientNet-B2 input size.")
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=None,
        help="Optional sample cap per split for fast smoke runs.",
    )
    parser.add_argument(
        "--max-qf-stress-samples",
        type=int,
        default=None,
        help="Optional sample cap for JPEG QF 75/90/95 stress test.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    results = run_gap_benchmark(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        kv_model_path=args.kv_model,
        artifacts_dir=args.artifacts_dir,
        device=args.device,
        batch_size=args.batch_size,
        img_size=args.img_size,
        max_samples_per_split=args.max_samples_per_split,
        max_qf_stress_samples=args.max_qf_stress_samples,
    )
    for name, df in results.items():
        print(f"\n=== {name} ===")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()

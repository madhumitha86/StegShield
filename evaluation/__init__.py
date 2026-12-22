"""StegShield evaluation package (Member 4).

Provides evaluation, texture stratification, multi-detector gap benchmarking,
and validation-only tiled ensemble calibration utilities.

Shared lightweight helpers live here so the ``evaluation/`` package stays
strictly scoped to its 5 canonical modules without extra helper files.
"""

from __future__ import annotations

import inspect
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ALASKA_TPR_THRESHOLDS",
    "ALASKA_WEIGHTS",
    "CANONICAL_REGIMES",
    "JPEG_QFS",
    "TEXTURE_TIERS",
    "alaska_weighted_auc",
    "safe_roc_auc",
    "canonicalize_family",
    "canonicalize_coarse_family",
    "canonicalize_regime",
    "compute_family_accuracy",
    "resolve_project_root",
    "ensure_artifacts_dir",
    "find_manifest_path",
    "load_manifest",
    "resolve_image_path",
    "load_image_rgb",
    "recompress_jpeg_rgb",
    "estimate_jpeg_qf",
    "invoke_score_image_tiles",
    # Lazy submodule re-exports
    "compute_texture_metrics",
    "assign_texture_clusters",
    "evaluate_efficientnet",
    "run_gap_benchmark",
    "calibrate_tiled_thresholds",
]

ALASKA_TPR_THRESHOLDS: Tuple[float, float, float] = (0.0, 0.4, 1.0)
ALASKA_WEIGHTS: Tuple[float, float] = (2.0, 1.0)
CANONICAL_REGIMES: Tuple[str, ...] = ("0.2 bpp", "0.4 bpp", "LSB", "SSB-4")
JPEG_QFS: Tuple[int, ...] = (75, 90, 95)
TEXTURE_TIERS: Tuple[str, ...] = ("Low", "Medium", "High")

# Standard IJG luminance quantization table (base at quality 50)
_IJG_BASE_LUMA_QTABLE: Tuple[int, ...] = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)


def _trapezoid(y: Any, x: Any) -> float:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    import numpy as np

    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))  # pragma: no cover


def safe_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute ROC-AUC, returning ``nan`` when fewer than two classes exist."""
    import numpy as np
    from sklearn.metrics import roc_auc_score

    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(ys) & np.isfinite(yt)
    yt, ys = yt[valid], ys[valid]
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")
    return float(roc_auc_score(yt, ys))


def alaska_weighted_auc(
    y_true: Sequence[int],
    y_score: Sequence[float],
    tpr_thresholds: Sequence[float] = ALASKA_TPR_THRESHOLDS,
    weights: Sequence[float] = ALASKA_WEIGHTS,
) -> float:
    """Compute exact ALASKA2 weighted ROC-AUC.

    Weights TPR in [0.0, 0.4] by 2 and TPR in [0.4, 1.0] by 1, normalized by
    ``2 * 0.4 + 1 * 0.6 = 1.4``. Uses exact piecewise-linear threshold
    intersection on the ROC curve so perfect, step, and degenerate curves are
    handled without empty-mask indexing errors.
    """
    import numpy as np
    from sklearn.metrics import roc_curve

    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    valid = np.isfinite(ys) & np.isfinite(yt)
    yt, ys = yt[valid], ys[valid]
    if yt.size == 0 or np.unique(yt).size < 2:
        return float("nan")

    fpr, tpr, _ = roc_curve(yt, ys, pos_label=1)
    # Ensure explicit endpoints (0, 0) and (1, 1)
    if fpr[0] != 0.0 or tpr[0] != 0.0:
        fpr = np.concatenate(([0.0], fpr))
        tpr = np.concatenate(([0.0], tpr))
    if fpr[-1] != 1.0 or tpr[-1] != 1.0:
        fpr = np.concatenate((fpr, [1.0]))
        tpr = np.concatenate((tpr, [1.0]))

    thresholds_arr = np.asarray(tpr_thresholds, dtype=np.float64)
    weights_arr = np.asarray(weights, dtype=np.float64)
    areas = thresholds_arr[1:] - thresholds_arr[:-1]
    normalization = float(np.dot(areas, weights_arr))
    if normalization <= 0.0:
        return float("nan")

    # Insert exact crossing points where ROC segments pass each TPR threshold
    interp_x: List[float] = [float(fpr[0])]
    interp_y: List[float] = [float(tpr[0])]
    interior_thresholds = [float(t) for t in thresholds_arr[1:-1]]

    for i in range(len(fpr) - 1):
        x0, y0 = float(fpr[i]), float(tpr[i])
        x1, y1 = float(fpr[i + 1]), float(tpr[i + 1])
        dy = y1 - y0
        if dy > 0.0:
            for th in interior_thresholds:
                if y0 < th < y1:
                    frac = (th - y0) / dy
                    interp_x.append(x0 + frac * (x1 - x0))
                    interp_y.append(th)
        interp_x.append(x1)
        interp_y.append(y1)

    fx = np.asarray(interp_x, dtype=np.float64)
    fy = np.asarray(interp_y, dtype=np.float64)

    weighted_sum = 0.0
    for idx, weight in enumerate(weights_arr):
        y_min = float(thresholds_arr[idx])
        y_max = float(thresholds_arr[idx + 1])
        y_slice = np.clip(fy, y_min, y_max) - y_min
        slice_area = _trapezoid(y_slice, fx)
        weighted_sum += float(weight) * slice_area

    return float(weighted_sum / normalization)


def canonicalize_family(name: Any) -> str:
    """Normalize a stego family/algorithm label to a canonical lowercase token."""
    if name is None:
        return ""
    text = str(name).strip().lower()
    if text in ("", "nan", "none", "null", "unknown", "n/a"):
        return ""
    compact = re.sub(r"[\s_\-]+", "", text)

    alias_map = {
        "cover": "cover",
        "clean": "cover",
        "benign": "cover",
        "original": "cover",
        "0": "cover",
        "lsb": "lsb",
        "lsbr": "lsb",
        "lsbm": "lsb",
        "spatiallsb": "spatial_lsb",
        "ssb4": "ssb-4",
        "ssb": "ssb-4",
        "suniward": "s-uniward",
        "uniward": "s-uniward",
        "wow": "wow",
        "hill": "hill",
        "hugo": "hugo",
        "mipod": "mipod",
        "jmipod": "jmipod",
        "juniward": "juniward",
        "uerd": "uerd",
        "spatial": "spatial",
        "adaptivespatial": "adaptive_spatial",
        "adaptive": "adaptive_spatial",
        "jpeg": "jpeg",
        "dct": "jpeg",
        "dctjpeg": "jpeg",
        "adaptivejpeg": "jpeg",
        "spatialstego": "spatial",
        "frequency": "jpeg",
    }
    return alias_map.get(compact, text)


def canonicalize_coarse_family(name: Any) -> str:
    """Map fine-grained algorithm names to coarse StegShield stego families."""
    canon = canonicalize_family(name)
    if not canon:
        return ""
    if canon == "cover":
        return "cover"
    if canon in ("lsb", "ssb-4"):
        return "spatial_lsb"
    if canon in ("s-uniward", "wow", "hill", "hugo", "mipod", "adaptive_spatial", "0.2 bpp", "0.4 bpp"):
        return "adaptive_spatial"
    if canon in ("jmipod", "juniward", "uerd", "jpeg", "j-uniward"):
        return "jpeg"
    if "bpp" in canon:
        return "adaptive_spatial"
    if "lsb" in canon or "ssb" in canon:
        return "spatial_lsb"
    if "jpeg" in canon or "dct" in canon or "jmi" in canon or "uerd" in canon:
        return "jpeg"
    return canon


def compute_family_accuracy(
    y_true_family: Sequence[Any],
    y_pred_family: Sequence[Any],
) -> float:
    """Compute stego family classification accuracy.

    Matches canonicalized exact names first; if predictor outputs coarse
    StegShield family labels (e.g. ``spatial_lsb``, ``adaptive_spatial``,
    ``jpeg``), matches on the coarse family level automatically.
    """
    coarse_tokens = {"cover", "spatial_lsb", "adaptive_spatial", "jpeg", "spatial"}
    valid_pairs: List[Tuple[str, str]] = []
    pred_set = set()

    for yt, yp in zip(y_true_family, y_pred_family):
        ct = canonicalize_family(yt)
        cp = canonicalize_family(yp)
        if not ct or not cp:
            continue
        valid_pairs.append((ct, cp))
        pred_set.add(cp)

    if not valid_pairs:
        return float("nan")

    use_coarse = bool(pred_set) and pred_set.issubset(coarse_tokens) and any(
        t not in coarse_tokens for t, _ in valid_pairs
    )
    correct = 0
    for ct, cp in valid_pairs:
        if ct == cp:
            correct += 1
        elif use_coarse and canonicalize_coarse_family(ct) == canonicalize_coarse_family(cp):
            correct += 1

    return float(correct / len(valid_pairs))


def canonicalize_regime(
    row: Optional[Dict[str, Any]] = None,
    *,
    regime: Any = None,
    bpp: Any = None,
    family: Any = None,
    filepath: Any = None,
    label: Any = None,
) -> str:
    """Infer canonical payload/embedding regime (``0.2 bpp``, ``0.4 bpp``, ``LSB``, ``SSB-4``, etc.)."""
    if row is not None:
        regime = row.get("regime", regime)
        bpp = row.get("bpp", row.get("payload", bpp))
        family = row.get("family", row.get("algorithm", row.get("method", family)))
        filepath = row.get("filepath", row.get("image_path", row.get("path", filepath)))
        label = row.get("label", label)

    if label is not None:
        try:
            if int(label) == 0:
                return "Cover"
        except (TypeError, ValueError):
            if str(label).strip().lower() in ("cover", "clean", "0"):
                return "Cover"

    candidates = " ".join(
        str(v)
        for v in (regime, family, bpp, filepath)
        if v is not None and str(v).strip().lower() not in ("", "nan", "none")
    )
    lower = candidates.lower()

    # Check explicit SSB-4 before generic LSB
    if re.search(r"ssb[-_\s]?4", lower):
        return "SSB-4"

    # Check explicit bpp values (0.2 bpp / 0.4 bpp)
    if bpp is not None and str(bpp).strip().lower() not in ("", "nan", "none"):
        bpp_str = str(bpp).strip().lower()
        m_bpp = re.search(r"(0?\.\d+|\d+(?:\.\d+)?)", bpp_str)
        if m_bpp:
            try:
                val = float(m_bpp.group(1))
                if abs(val - 0.2) < 0.03:
                    return "0.2 bpp"
                if abs(val - 0.4) < 0.03:
                    return "0.4 bpp"
            except ValueError:
                pass

    if re.search(r"(?:^|[^0-9])0?\.2(?:0)?[\s_\-]*bpp|[_/\-]0?\.2(?:bpp)?(?:[_/\-.]|$)|bpp[_-]?0?2", lower):
        return "0.2 bpp"
    if re.search(r"(?:^|[^0-9])0?\.4(?:0)?[\s_\-]*bpp|[_/\-]0?\.4(?:bpp)?(?:[_/\-.]|$)|bpp[_-]?0?4", lower):
        return "0.4 bpp"
    if re.search(r"(?:^|[^a-z])lsb(?:r|m)?(?:[^a-z]|$)", lower):
        return "LSB"

    # ALASKA2 / JPEG or other named algorithms
    for algo, display in (
        ("jmipod", "JMiPOD"),
        ("juniward", "JUNIWARD"),
        ("j-uniward", "JUNIWARD"),
        ("uerd", "UERD"),
        ("s-uniward", "S-UNIWARD"),
        ("suniward", "S-UNIWARD"),
        ("wow", "WOW"),
        ("hill", "HILL"),
    ):
        if algo in lower:
            return display

    if family is not None and str(family).strip().lower() not in ("", "nan", "none"):
        return str(family).strip()
    if regime is not None and str(regime).strip().lower() not in ("", "nan", "none"):
        return str(regime).strip()
    return "Unknown"


def resolve_project_root(start: Optional[Path] = None) -> Path:
    """Locate the StegShield project root without invoking git."""
    if start is not None:
        return Path(start).resolve()
    here = Path(__file__).resolve().parent
    # Standard layout: <repo_root>/evaluation/__init__.py
    if here.name == "evaluation":
        return here.parent
    return Path.cwd().resolve()


def ensure_artifacts_dir(artifacts_dir: Optional[str | Path] = None) -> Path:
    """Ensure ``artifacts/`` directory exists and return its resolved Path."""
    if artifacts_dir is None:
        path = resolve_project_root() / "artifacts"
    else:
        path = Path(artifacts_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_manifest_path(
    manifest_path: Optional[str | Path] = None,
    project_root: Optional[Path] = None,
) -> Path:
    """Resolve the dataset manifest CSV path from explicit arg or standard locations."""
    if manifest_path is not None:
        p = Path(manifest_path)
        if p.exists():
            return p.resolve()
        raise FileNotFoundError(f"Manifest file not found: {p}")

    root = resolve_project_root(project_root)
    candidates = [
        root / "artifacts" / "manifest.csv",
        root / "data" / "manifest.csv",
        root / "data" / "processed" / "manifest.csv",
        root / "data" / "splits" / "manifest.csv",
        root / "manifests" / "manifest.csv",
        root / "manifest.csv",
        root / "dataset_manifest.csv",
    ]
    for cand in candidates:
        if cand.exists():
            return cand.resolve()

    raise FileNotFoundError(
        "Could not locate dataset manifest CSV. Checked: "
        + ", ".join(str(c) for c in candidates)
        + ". Pass --manifest explicitly."
    )


def _pick_column(columns: Iterable[str], aliases: Sequence[str]) -> Optional[str]:
    lower_map = {c.lower().strip(): c for c in columns}
    for alias in aliases:
        if alias.lower() in lower_map:
            return lower_map[alias.lower()]
    return None


def resolve_image_path(
    raw_path: Any,
    manifest_dir: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Path:
    """Resolve an image path from a manifest cell against common base directories."""
    p = Path(str(raw_path).strip())
    if p.exists():
        return p
    if manifest_dir is not None:
        cand = manifest_dir / p
        if cand.exists():
            return cand
    root = resolve_project_root(project_root)
    cand = root / p
    if cand.exists():
        return cand
    # Also try under root/data
    cand_data = root / "data" / p
    if cand_data.exists():
        return cand_data
    return cand


def _parse_binary_label(val: Any) -> int:
    if isinstance(val, (bool,)):
        return int(val)
    try:
        iv = int(float(val))
        return 0 if iv == 0 else 1
    except (TypeError, ValueError):
        s = str(val).strip().lower()
        if s in ("0", "cover", "clean", "false", "negative", "benign"):
            return 0
        return 1


def _normalize_split_name(val: Any) -> str:
    s = str(val).strip().lower()
    if s in ("validation", "valid", "dev"):
        return "val"
    if s in ("ood", "ood-test", "alaska2", "alaska2_test", "alaska_test"):
        return "ood_test"
    return s


def load_manifest(
    manifest_path: Optional[str | Path] = None,
    project_root: Optional[Path] = None,
) -> "Any":
    """Load and standardize the StegShield dataset manifest DataFrame.

    Adds normalized columns ``filepath``, ``label``, ``split``, ``dataset``,
    ``family``, ``regime``, ``qf``, ``bpp``, and ``cover_path`` while preserving
    all original manifest columns.
    """
    import numpy as np
    import pandas as pd

    root = resolve_project_root(project_root)
    mpath = find_manifest_path(manifest_path, project_root=root)
    df = pd.read_csv(mpath)
    manifest_dir = mpath.parent

    path_col = _pick_column(
        df.columns,
        ("filepath", "image_path", "path", "file_path", "img_path", "stego_path", "filename"),
    )
    if path_col is None:
        raise ValueError(
            f"Manifest {mpath} missing image path column. Found columns: {list(df.columns)}"
        )

    label_col = _pick_column(
        df.columns,
        ("label", "is_stego", "target", "binary_label", "y", "stego"),
    )
    split_col = _pick_column(df.columns, ("split", "subset", "partition", "fold"))
    dataset_col = _pick_column(df.columns, ("dataset", "source", "dataset_name", "corpus"))
    family_col = _pick_column(
        df.columns,
        ("family", "stego_family", "algorithm", "method", "stego_method", "class_name", "class"),
    )
    bpp_col = _pick_column(df.columns, ("bpp", "payload", "payload_bpp", "rate", "embedding_rate"))
    qf_col = _pick_column(df.columns, ("qf", "quality_factor", "jpeg_qf", "quality", "jpeg_quality"))
    cover_col = _pick_column(
        df.columns,
        ("cover_path", "original_path", "clean_path", "cover_filepath", "source_cover"),
    )
    regime_col = _pick_column(df.columns, ("regime", "payload_regime", "setting"))

    df = df.copy()
    df["filepath"] = [
        str(resolve_image_path(p, manifest_dir=manifest_dir, project_root=root))
        for p in df[path_col]
    ]

    if label_col is not None:
        df["label"] = [_parse_binary_label(v) for v in df[label_col]]
    elif family_col is not None:
        df["label"] = [0 if canonicalize_family(v) == "cover" else 1 for v in df[family_col]]
    else:
        raise ValueError(f"Manifest {mpath} missing label column.")

    if split_col is not None:
        df["split"] = [_normalize_split_name(v) for v in df[split_col]]
    else:
        df["split"] = "test"

    if dataset_col is not None:
        df["dataset"] = df[dataset_col].fillna("unknown").astype(str).str.strip()
    else:
        inferred_ds = []
        for sp, fp in zip(df["split"], df["filepath"]):
            fp_low = str(fp).lower()
            if sp == "ood_test" or "alaska" in fp_low:
                inferred_ds.append("ALASKA2")
            elif "boss" in fp_low:
                inferred_ds.append("BOSSbase")
            elif "stegoapp" in fp_low:
                inferred_ds.append("StegoAppDB")
            else:
                inferred_ds.append("StegShield")
        df["dataset"] = inferred_ds

    if family_col is not None:
        fam_vals = df[family_col].fillna("").astype(str).str.strip()
        df["family"] = [
            "Cover" if (lbl == 0 and not f) else (f if f else ("Cover" if lbl == 0 else "Stego"))
            for lbl, f in zip(df["label"], fam_vals)
        ]
    else:
        df["family"] = ["Cover" if lbl == 0 else "Stego" for lbl in df["label"]]

    if bpp_col is not None:
        df["bpp"] = df[bpp_col]
    else:
        df["bpp"] = np.nan

    if qf_col is not None:
        df["qf"] = pd.to_numeric(df[qf_col], errors="coerce")
    else:
        df["qf"] = np.nan

    if cover_col is not None:
        df["cover_path"] = [
            ""
            if pd.isna(v) or str(v).strip() == ""
            else str(resolve_image_path(v, manifest_dir=manifest_dir, project_root=root))
            for v in df[cover_col]
        ]
    else:
        df["cover_path"] = ""

    raw_regimes = df[regime_col] if regime_col is not None else [None] * len(df)
    df["regime"] = [
        canonicalize_regime(
            regime=rg,
            bpp=bp,
            family=fm,
            filepath=fp,
            label=lbl,
        )
        for rg, bp, fm, fp, lbl in zip(
            raw_regimes, df["bpp"], df["family"], df["filepath"], df["label"]
        )
    ]

    df.attrs["manifest_path"] = str(mpath)
    df.attrs["manifest_dir"] = str(manifest_dir)
    return df


def load_image_rgb(path: str | Path) -> "Any":
    """Load an image file as an ``H x W x 3`` ``uint8`` RGB NumPy array."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def recompress_jpeg_rgb(img_rgb: "Any", quality: int) -> "Any":
    """Recompress an RGB uint8 image in-memory as JPEG at ``quality`` and decode back to RGB."""
    import numpy as np
    from PIL import Image

    pil_img = Image.fromarray(np.asarray(img_rgb, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return np.asarray(decoded.convert("RGB"), dtype=np.uint8)


def _ijg_luma_qtable(quality: int) -> List[int]:
    q = max(1, min(100, int(quality)))
    scale = (5000 // q) if q < 50 else (200 - 2 * q)
    return [max(1, min(255, (v * scale + 50) // 100)) for v in _IJG_BASE_LUMA_QTABLE]


def estimate_jpeg_qf(
    image_path: str | Path,
    candidate_qfs: Sequence[int] = JPEG_QFS,
) -> Optional[int]:
    """Infer JPEG quality factor (75/90/95) from filename hints or JPEG quantization table."""
    path_str = str(image_path)
    m = re.search(r"(?:^|[^0-9a-z])(?:qf|quality|q)[-_]?(75|90|95)(?:[^0-9]|$)", path_str.lower())
    if m:
        return int(m.group(1))

    p = Path(path_str)
    if not p.exists():
        return None
    if p.suffix.lower() not in (".jpg", ".jpeg", ".jfif"):
        return None

    try:
        from PIL import Image

        with Image.open(p) as img:
            qtables = getattr(img, "quantization", None)
            if not qtables or 0 not in qtables:
                return None
            observed = [float(v) for v in qtables[0]]
            if len(observed) != 64:
                return None
            best_qf = None
            best_err = float("inf")
            for qf in candidate_qfs:
                ref = _ijg_luma_qtable(qf)
                err = sum(abs(o - r) for o, r in zip(observed, ref)) / 64.0
                if err < best_err:
                    best_err = err
                    best_qf = int(qf)
            # Only snap when quantization table closely matches a candidate QF
            if best_err <= 2.5:
                return best_qf
    except Exception:
        return None
    return None


def _extract_tiled_score_and_family(result: Any) -> Tuple[float, Optional[str]]:
    """Extract ``(stego_score, predicted_family)`` from any ``score_image_tiles`` output."""
    import numpy as np

    score: Optional[float] = None
    family: Optional[str] = None

    def _from_mapping(d: Dict[str, Any]) -> Tuple[Optional[float], Optional[str]]:
        sc: Optional[float] = None
        fm: Optional[str] = None
        score_keys = (
            "ensemble_score",
            "tiled_ensemble_score",
            "hybrid_score",
            "fused_score",
            "stego_prob",
            "stego_probability",
            "probability",
            "prob",
            "p_stego",
            "final_score",
            "image_score",
            "score",
            "risk_score",
            "max_score",
            "top_k_score",
        )
        for k in score_keys:
            if k in d and d[k] is not None:
                try:
                    val = float(d[k])
                    if np.isfinite(val):
                        sc = val
                        break
                except (TypeError, ValueError):
                    pass

        if sc is None:
            # Fallback to aggregating tile scores or heatmap array
            for k in ("tile_scores", "scores", "heatmap", "score_map", "tiles"):
                if k in d and d[k] is not None:
                    raw = d[k]
                    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
                        vals = [
                            float(t.get("score", t.get("prob", t.get("stego_prob", np.nan))))
                            for t in raw
                        ]
                        arr = np.asarray(vals, dtype=np.float64)
                    else:
                        arr = np.asarray(raw, dtype=np.float64).ravel()
                    arr = arr[np.isfinite(arr)]
                    if arr.size > 0:
                        k_top = max(1, min(3, arr.size))
                        sc = float(np.mean(np.sort(arr)[-k_top:]))
                        break

        fam_keys = (
            "predicted_family",
            "pred_family",
            "family",
            "stego_family",
            "dominant_family",
            "predicted_class",
            "class_name",
            "algorithm",
            "method",
        )
        for k in fam_keys:
            if k in d and d[k] is not None and str(d[k]).strip():
                fm = str(d[k]).strip()
                break

        if fm is None:
            for k in ("family_probs", "class_probs", "family_probabilities", "probabilities"):
                if k in d and isinstance(d[k], dict) and d[k]:
                    fm = str(max(d[k].items(), key=lambda kv: float(kv[1]))[0])
                    break

        return sc, fm

    if isinstance(result, (int, float)):
        score = float(result)
    elif isinstance(result, dict):
        score, family = _from_mapping(result)
    elif isinstance(result, (tuple, list)):
        for item in result:
            if isinstance(item, dict):
                s_i, f_i = _from_mapping(item)
                if score is None and s_i is not None:
                    score = s_i
                if family is None and f_i is not None:
                    family = f_i
            elif isinstance(item, (int, float, np.floating, np.integer)) and score is None:
                score = float(item)
            elif isinstance(item, str) and family is None:
                family = item.strip()
        if score is None:
            for item in result:
                if isinstance(item, np.ndarray) and item.size > 0:
                    arr = np.asarray(item, dtype=np.float64).ravel()
                    arr = arr[np.isfinite(arr)]
                    if arr.size > 0:
                        k_top = max(1, min(3, arr.size))
                        score = float(np.mean(np.sort(arr)[-k_top:]))
                        break
    else:
        # Dataclass or custom object
        obj_dict = {
            k: getattr(result, k)
            for k in dir(result)
            if not k.startswith("_") and not callable(getattr(result, k, None))
        }
        score, family = _from_mapping(obj_dict)

    if score is None:
        raise ValueError(
            f"Could not parse stego probability from score_image_tiles() output of type {type(result).__name__}."
        )
    return float(max(0.0, min(1.0, score))), family


def invoke_score_image_tiles(
    score_fn: Callable[..., Any],
    image_rgb: Optional["Any"] = None,
    image_path: Optional[str | Path] = None,
    *,
    jpeg_quality: Optional[int] = None,
    extra_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Optional[str], Any]:
    """Invoke ``explainability.heatmap.score_image_tiles()`` with signature introspection.

    Automatically matches whether ``score_image_tiles`` expects a file path,
    RGB ``np.ndarray``, or ``PIL.Image``, and forwards only supported optional
    keyword arguments (e.g. preloaded models or device).
    """
    from PIL import Image

    sig = inspect.signature(score_fn)
    params = list(sig.parameters.values())
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)

    filtered_kwargs: Dict[str, Any] = {}
    if extra_kwargs:
        for k, v in extra_kwargs.items():
            if v is not None and (has_var_kw or k in sig.parameters):
                filtered_kwargs[k] = v

    first_param = params[0] if params else None
    first_name = first_param.name.lower() if first_param is not None else "image"
    ann_str = str(first_param.annotation).lower() if first_param is not None else ""

    wants_path = (
        "path" in first_name
        or "file" in first_name
        or "path" in ann_str
        or ann_str in ("str", "<class 'str'>")
    )
    wants_pil = "pil" in first_name or "pil" in ann_str

    temp_file: Optional[str] = None
    try:
        if wants_path:
            if image_path is not None and jpeg_quality is None and Path(image_path).exists():
                primary_arg: Any = str(image_path)
            else:
                if image_rgb is None:
                    image_rgb = load_image_rgb(image_path)  # type: ignore[arg-type]
                pil_img = Image.fromarray(image_rgb, mode="RGB")
                suffix = ".jpg" if jpeg_quality is not None else ".png"
                fd, temp_file = tempfile.mkstemp(prefix="stegshield_tile_", suffix=suffix)
                os.close(fd)
                if jpeg_quality is not None:
                    pil_img.save(temp_file, format="JPEG", quality=int(jpeg_quality))
                else:
                    pil_img.save(temp_file, format="PNG")
                primary_arg = temp_file
        elif wants_pil:
            if image_rgb is None and image_path is not None:
                image_rgb = load_image_rgb(image_path)
            primary_arg = Image.fromarray(image_rgb, mode="RGB")
        else:
            if image_rgb is None and image_path is not None:
                image_rgb = load_image_rgb(image_path)
            primary_arg = image_rgb

        # Attempt primary call, falling back cleanly across PIL / ndarray / path
        attempts: List[Any] = [primary_arg]
        if image_rgb is not None:
            if primary_arg is not image_rgb:
                attempts.append(image_rgb)
            pil_fallback = Image.fromarray(image_rgb, mode="RGB")
            if not wants_pil:
                attempts.append(pil_fallback)
        if image_path is not None and jpeg_quality is None and not wants_path:
            attempts.append(str(image_path))

        last_err: Optional[Exception] = None
        for candidate in attempts:
            try:
                raw = score_fn(image=candidate, **filtered_kwargs) if "image" in inspect.signature(score_fn).parameters else score_fn(candidate, **filtered_kwargs)
                sc, fam = _extract_tiled_score_and_family(raw)
                return sc, fam, raw
            except (TypeError, AttributeError, ValueError) as exc:
                last_err = exc
                continue
        if last_err is not None:
            raise last_err
        raise RuntimeError("Unable to invoke score_image_tiles with provided image inputs.")
    finally:
        if temp_file and os.path.exists(temp_file):
            try:
                os.remove(temp_file)
            except OSError:
                pass


def __getattr__(name: str) -> Any:
    """Lazy re-exports of submodule entrypoints to avoid heavy import side effects."""
    if name in ("compute_texture_metrics", "assign_texture_clusters"):
        from evaluation import texture_clustering

        return getattr(texture_clustering, name)
    if name == "evaluate_efficientnet":
        from evaluation import evaluate

        return evaluate.evaluate_efficientnet
    if name == "run_gap_benchmark":
        from evaluation import gap_benchmark

        return gap_benchmark.run_gap_benchmark
    if name == "calibrate_tiled_thresholds":
        from evaluation import calibrate_tiled

        return calibrate_tiled.calibrate_tiled_thresholds
    raise AttributeError(f"module 'evaluation' has no attribute {name!r}")

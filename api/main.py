"""StegShield FastAPI service (Member 5).

Exposes steganography detection, explainability heatmaps, classical forensics,
payload preview extraction, scan persistence, metrics, artifacts, demo gallery,
dashboard, and Chrome extension download endpoints.
"""

from __future__ import annotations

import base64
import csv
import hashlib
import inspect
import io
import json
import logging
import mimetypes
import pickle
import zipfile
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from PIL import Image, UnidentifiedImageError

import config
from api.dashboard_html import DASHBOARD_HTML
from api.scan_store import ScanStore
from explainability.heatmap import generate_suspicion_heatmap
from forensics.payload_extractor import extract_payload_preview
from forensics.stats import compute_classical_forensics
from models.efficientnet_stego import EfficientNetStego

logger = logging.getLogger("stegshield.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

PROJECT_ROOT = Path(getattr(config, "PROJECT_ROOT", Path(__file__).resolve().parent.parent))
DEFAULT_CLASS_NAMES = list(
    getattr(
        config,
        "CLASS_NAMES",
        ["Clean", "LSB", "DCT", "S-UNIWARD"],
    )
)
MIN_IMAGE_DIM = int(getattr(config, "MIN_IMAGE_SIZE", 256))
DEFAULT_BACKBONE = str(getattr(config, "BACKBONE", getattr(config, "MODEL_BACKBONE", "efficientnet_b0")))
DEFAULT_THRESHOLDS: dict[str, float] = {"med": 0.40, "high": 0.75}
ALLOWED_PLOT_FILES = frozenset({"psnr_vs_auc.png", "gap_comparison.png"})
ALLOWED_IMAGE_KINDS = frozenset({"original", "heatmap", "residual", "bitplane"})

CORS_ORIGIN_REGEX = r"^(chrome-extension://.*|https?://(localhost|127\.0\.0\.1)(:\d+)?)$"


@dataclass
class AppState:
    """In-memory runtime state populated during FastAPI lifespan startup."""

    model: Any = None
    model_loaded: bool = False
    residual_bundle: Any = None
    residual_ml_loaded: bool = False
    tiling_enabled: bool = bool(getattr(config, "ENABLE_TILING", True))
    backbone: str = DEFAULT_BACKBONE
    device: str = "cpu"
    class_names: list[str] = field(default_factory=lambda: list(DEFAULT_CLASS_NAMES))
    thresholds: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    thresholds_source: str = "default"
    scan_store: Optional[ScanStore] = None
    demo_samples: list[dict[str, Any]] = field(default_factory=list)


state = AppState()


# ---------------------------------------------------------------------------
# Helpers: thresholds, risk calibration, model loading, image utilities
# ---------------------------------------------------------------------------

def _normalize_thresholds(raw: Optional[dict[str, Any]]) -> dict[str, float]:
    """Normalize threshold dict to {'med': float, 'high': float} with safe bounds."""
    if not isinstance(raw, dict):
        return dict(DEFAULT_THRESHOLDS)

    med_val = raw.get("med", raw.get("medium", raw.get("low_to_med", DEFAULT_THRESHOLDS["med"])))
    high_val = raw.get("high", raw.get("med_to_high", DEFAULT_THRESHOLDS["high"]))

    try:
        med = float(med_val)
        high = float(high_val)
    except (TypeError, ValueError):
        return dict(DEFAULT_THRESHOLDS)

    med = min(max(med, 0.01), 0.98)
    high = min(max(high, med + 0.01), 0.999)
    return {"med": round(med, 6), "high": round(high, 6)}


def _map_calibrated_risk_score(raw_prob: float, thresholds: dict[str, float]) -> tuple[float, str]:
    """Map raw stego probability to a calibrated 0..100 score aligned with risk tier.

    Tier mapping:
      - ``raw_prob < med``       -> ``0.00..39.99``  (Low)
      - ``med <= raw_prob < high`` -> ``40.00..74.99`` (Medium)
      - ``raw_prob >= high``     -> ``75.00..100.00`` (High)

    Clamping guarantees rounding can never cross a tier boundary, so
    ``risk_score`` and ``risk_level`` ALWAYS agree.
    """
    norm = _normalize_thresholds(thresholds)
    med = norm["med"]
    high = norm["high"]

    try:
        prob = float(raw_prob)
    except (TypeError, ValueError):
        prob = 0.0

    if not np.isfinite(prob):
        prob = 0.0
    prob = min(max(prob, 0.0), 1.0)

    if prob < med:
        ratio = prob / med
        score = round(min(max(ratio * 39.99, 0.0), 39.99), 2)
        if score >= 40.0:
            score = 39.99
        return score, "Low"

    if prob < high:
        ratio = (prob - med) / (high - med)
        score = round(min(max(40.0 + ratio * 34.99, 40.0), 74.99), 2)
        if score >= 75.0:
            score = 74.99
        return score, "Medium"

    denom = max(1.0 - high, 1e-6)
    ratio = (prob - high) / denom
    score = round(min(max(75.0 + ratio * 25.0, 75.0), 100.0), 2)
    return score, "High"


def _select_device() -> str:
    configured = getattr(config, "DEVICE", None)
    if configured:
        return str(configured)
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_residual_bundle(path_value: Any) -> Any:
    """Load optional residual ML ensemble bundle if configured and present."""
    if not path_value:
        return None
    bundle_path = Path(path_value)
    if not bundle_path.exists():
        logger.info("Optional residual ML bundle not found at %s", bundle_path)
        return None

    try:
        import joblib  # type: ignore[import-untyped]

        bundle = joblib.load(bundle_path)
        logger.info("Loaded residual ML bundle from %s (joblib)", bundle_path)
        return bundle
    except Exception as joblib_exc:
        logger.warning("joblib load failed for %s (%s); trying pickle", bundle_path, joblib_exc)

    try:
        with bundle_path.open("rb") as fh:
            bundle = pickle.load(fh)
        logger.info("Loaded residual ML bundle from %s (pickle)", bundle_path)
        return bundle
    except Exception as exc:
        logger.warning("Failed to load residual ML bundle from %s: %s", bundle_path, exc)
        return None


def _load_calibrated_thresholds(path_value: Any, residual_loaded: bool) -> tuple[dict[str, float], str]:
    """Load calibrated risk thresholds, preferring tiled_ensemble_thresholds when residual ML is loaded."""
    if not path_value:
        return dict(DEFAULT_THRESHOLDS), "default"

    thresh_path = Path(path_value)
    if not thresh_path.exists():
        logger.info("Calibrated thresholds file not found at %s; using defaults", thresh_path)
        return dict(DEFAULT_THRESHOLDS), "default"

    try:
        data = json.loads(thresh_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to parse calibrated thresholds %s: %s", thresh_path, exc)
        return dict(DEFAULT_THRESHOLDS), "default"

    if not isinstance(data, dict):
        return dict(DEFAULT_THRESHOLDS), "default"

    if residual_loaded and isinstance(data.get("tiled_ensemble_thresholds"), dict):
        return _normalize_thresholds(data["tiled_ensemble_thresholds"]), "tiled_ensemble_thresholds"

    for key in ("tiled_thresholds", "ensemble_thresholds", "thresholds", "cnn_thresholds"):
        if isinstance(data.get(key), dict):
            return _normalize_thresholds(data[key]), key

    if "med" in data or "medium" in data or "high" in data:
        return _normalize_thresholds(data), "top_level"

    return dict(DEFAULT_THRESHOLDS), "default"


def _load_model_checkpoint(path_value: Any, device: str) -> tuple[Any, str, list[str], bool]:
    """Load EfficientNetStego model checkpoint cleanly across common checkpoint layouts."""
    if not path_value:
        logger.warning("config.MODEL_CHECKPOINT_PATH is empty; starting without neural model.")
        return None, DEFAULT_BACKBONE, list(DEFAULT_CLASS_NAMES), False

    ckpt_path = Path(path_value)
    if not ckpt_path.exists():
        logger.warning("Model checkpoint not found at %s; starting without neural model.", ckpt_path)
        return None, DEFAULT_BACKBONE, list(DEFAULT_CLASS_NAMES), False

    try:
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(ckpt_path, map_location=device)
    except Exception as exc:
        logger.error("Failed to load checkpoint %s: %s", ckpt_path, exc)
        return None, DEFAULT_BACKBONE, list(DEFAULT_CLASS_NAMES), False

    backbone = DEFAULT_BACKBONE
    class_names = list(DEFAULT_CLASS_NAMES)
    state_dict: dict[str, Any]

    if isinstance(checkpoint, dict):
        backbone = str(checkpoint.get("backbone", checkpoint.get("model_name", backbone)))
        if isinstance(checkpoint.get("class_names"), (list, tuple)) and checkpoint["class_names"]:
            class_names = [str(name) for name in checkpoint["class_names"]]
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    num_classes = len(class_names)
    try:
        model = _instantiate_stego_model(backbone=backbone, num_classes=num_classes)
        cleaned = {
            (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        model.load_state_dict(cleaned, strict=False)
        model.to(device)
        model.eval()
        logger.info("Loaded model checkpoint %s (backbone=%s, device=%s, classes=%s)", ckpt_path, backbone, device, class_names)
        return model, backbone, class_names, True
    except Exception as exc:
        logger.error("Failed to initialize EfficientNetStego from %s: %s", ckpt_path, exc)
        return None, backbone, class_names, False


def _instantiate_stego_model(backbone: str, num_classes: int) -> Any:
    """Instantiate EfficientNetStego matching its declared constructor parameters."""
    sig = inspect.signature(EfficientNetStego.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "num_classes" in params:
        kwargs["num_classes"] = num_classes
    if "backbone" in params:
        kwargs["backbone"] = backbone
    elif "model_name" in params:
        kwargs["model_name"] = backbone
    if "pretrained" in params:
        kwargs["pretrained"] = False
    return EfficientNetStego(**kwargs)


def _strip_data_url(b64_value: Optional[str]) -> Optional[str]:
    if not b64_value or not isinstance(b64_value, str):
        return None
    if "," in b64_value and b64_value.strip().lower().startswith("data:"):
        return b64_value.split(",", 1)[1]
    return b64_value


def _decode_b64_bytes(b64_value: Optional[str]) -> Optional[bytes]:
    clean = _strip_data_url(b64_value)
    if not clean:
        return None
    try:
        return base64.b64decode(clean)
    except Exception:
        return None


def _encode_pil_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _detect_mime_and_ext(raw_bytes: bytes, fallback_mime: str = "image/png") -> tuple[str, str]:
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", "png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", "jpg"
    if raw_bytes.startswith(b"GIF87a") or raw_bytes.startswith(b"GIF89a"):
        return "image/gif", "gif"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        return "image/webp", "webp"
    if raw_bytes.startswith(b"BM"):
        return "image/bmp", "bmp"
    if raw_bytes.startswith((b"P2", b"P5")):
        return "image/x-portable-graymap", "pgm"
    ext = mimetypes.guess_extension(fallback_mime) or ".png"
    return fallback_mime, ext.lstrip(".")


def _to_json_safe(value: Any) -> Any:
    """Recursively convert numpy/torch/Path objects into JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.floating, np.integer)):
        py_val = value.item()
        if isinstance(py_val, float) and not np.isfinite(py_val):
            return None
        return py_val
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _to_json_safe(value.tolist())
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_json_safe(v) for v in value]
    return str(value)


def _call_with_supported_kwargs(func: Any, candidate_kwargs: dict[str, Any], positional_fallback: tuple[Any, ...] = ()) -> Any:
    """Invoke a project helper passing only kwargs accepted by its signature."""
    try:
        sig = inspect.signature(func)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_kw:
            return func(*positional_fallback, **candidate_kwargs)
        filtered = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
        return func(*positional_fallback, **filtered)
    except (TypeError, ValueError):
        return func(*positional_fallback, **candidate_kwargs)


def _build_extractor_recommendation(
    risk_level: str,
    predicted_family: str,
    payload_preview: dict[str, Any],
    forensic_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Finalize extractor recommendation AFTER payload extraction preview runs.

    Suppresses extraction CLI commands whenever risk_level == "Low" and
    payload_preview["status"] != "extracted".
    """
    payload_status = str(payload_preview.get("status", "none")) if isinstance(payload_preview, dict) else "none"
    has_extracted = payload_status == "extracted"

    if risk_level == "Low" and not has_extracted:
        return {
            "action": "none",
            "tool": None,
            "commands": [],
            "command": "",
            "suppressed": True,
            "confidence_basis": "low_risk_no_payload",
            "reason": (
                "Risk level is Low and no embedded payload was extracted; "
                "extraction commands are suppressed to prevent unnecessary false-positive triage."
            ),
        }

    fam = (predicted_family or "Unknown").strip().lower()
    commands: list[str] = []
    tool = "binwalk"
    reason = ""

    if has_extracted:
        preview_method = payload_preview.get("method") or predicted_family or "detected signature"
        reason = f"Payload preview extracted data via {preview_method}. Review extracted bytes before running deeper carving."
        if "lsb" in fam:
            tool = "zsteg"
            commands = ["zsteg -a <image>", "python3 -m stegolsb wavsteg --help", "binwalk -e <image>"]
        elif any(tag in fam for tag in ("dct", "jsteg", "f5", "steghide", "outguess", "jpeg")):
            tool = "steghide"
            commands = ["steghide info <image>", "steghide extract -sf <image> -p \"\"", "stegseek <image> rockyou.txt"]
        else:
            tool = "binwalk"
            commands = ["binwalk -e <image>", "exiftool <image>", "strings -n 6 <image>"]
        return {
            "action": "review_extracted_payload",
            "tool": tool,
            "commands": commands,
            "command": commands[0],
            "suppressed": False,
            "confidence_basis": "payload_extracted",
            "reason": reason,
        }

    if "lsb" in fam:
        tool = "zsteg"
        commands = [
            "zsteg -a <image>",
            "zsteg -E b1,rgb,lsb,xy <image> > extracted.bin",
            "exiftool <image>",
        ]
        reason = f"{risk_level} risk with {predicted_family} signature suggests spatial LSB inspection."
    elif any(tag in fam for tag in ("dct", "jsteg", "f5", "steghide", "outguess", "jpeg")):
        tool = "steghide"
        commands = [
            "steghide info <image>",
            "steghide extract -sf <image> -p \"\"",
            "stegseek <image> rockyou.txt",
        ]
        reason = f"{risk_level} risk with {predicted_family} signature suggests JPEG/DCT steganography triage."
    elif any(tag in fam for tag in ("uniward", "wow", "hill", "hugo", "adaptive")):
        tool = "exiftool"
        commands = [
            "exiftool <image>",
            "binwalk -e <image>",
            "identify -verbose <image>",
        ]
        reason = (
            f"{risk_level} risk with {predicted_family} adaptive content-aware steganography. "
            "Adaptive embeddings usually require the sender key for exact recovery; inspect provenance and metadata."
        )
    else:
        tool = "binwalk"
        commands = [
            "binwalk -e <image>",
            "exiftool <image>",
            "zsteg -a <image>",
        ]
        reason = f"{risk_level} risk detected ({predicted_family}). Run general forensic triage tools to check for hidden streams."

    if isinstance(forensic_metrics, dict) and forensic_metrics.get("eof_appended_bytes"):
        if "binwalk -e <image>" not in commands:
            commands.append("binwalk -e <image>")

    return {
        "action": "inspect",
        "tool": tool,
        "commands": commands,
        "command": commands[0],
        "suppressed": False,
        "confidence_basis": f"{risk_level.lower()}_risk",
        "reason": reason,
    }


def _find_first_existing(candidates: list[Optional[Path]]) -> Optional[Path]:
    for cand in candidates:
        if cand is not None and cand.exists():
            return cand
    return None


def _resolve_metrics_path() -> Optional[Path]:
    configured = [
        Path(p)
        for p in (
            getattr(config, "METRICS_PATH", None),
            getattr(config, "EVAL_METRICS_PATH", None),
            getattr(config, "BENCHMARK_METRICS_PATH", None),
        )
        if p
    ]
    artifacts_dir = Path(getattr(config, "ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
    configured.extend(
        [
            artifacts_dir / "metrics.json",
            artifacts_dir / "eval_metrics.json",
            artifacts_dir / "benchmark_metrics.json",
            artifacts_dir / "evaluation_metrics.json",
            PROJECT_ROOT / "metrics.json",
        ]
    )
    return _find_first_existing(configured)


def _resolve_plot_path(name: str) -> Optional[Path]:
    artifacts_dir = Path(getattr(config, "ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
    plots_dir = Path(getattr(config, "PLOTS_DIR", artifacts_dir / "plots"))
    return _find_first_existing(
        [
            plots_dir / name,
            artifacts_dir / name,
            PROJECT_ROOT / "plots" / name,
            PROJECT_ROOT / "artifacts" / name,
        ]
    )


def _resolve_extension_paths() -> tuple[Optional[Path], Optional[Path]]:
    zip_cfg = getattr(config, "EXTENSION_ZIP_PATH", None)
    dir_cfg = getattr(config, "EXTENSION_DIR", None)
    zip_path = _find_first_existing(
        [
            Path(zip_cfg) if zip_cfg else None,
            PROJECT_ROOT / "extension.zip",
            PROJECT_ROOT / "artifacts" / "extension.zip",
            PROJECT_ROOT / "dist" / "extension.zip",
        ]
    )
    ext_dir = _find_first_existing(
        [
            Path(dir_cfg) if dir_cfg else None,
            PROJECT_ROOT / "extension",
            PROJECT_ROOT / "chrome_extension",
        ]
    )
    return zip_path, ext_dir


def _build_extension_zip_bytes(ext_dir: Path) -> bytes:
    buf = io.BytesIO()
    skip_names = {".DS_Store", "__pycache__", ".git", ".gitignore"}
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(ext_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if any(part in skip_names for part in file_path.parts):
                continue
            if file_path.suffix == ".pyc":
                continue
            arcname = file_path.relative_to(ext_dir).as_posix()
            zf.write(file_path, arcname=arcname)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Demo gallery loader
# ---------------------------------------------------------------------------

def _inspect_image_meta(img_path: Path) -> tuple[str, str, int, int]:
    """Read image format, mode, width, and height quickly without decoding full pixels."""
    suffix = img_path.suffix.lower()
    with Image.open(img_path) as im:
        fmt = (im.format or suffix.lstrip(".") or "UNKNOWN").upper()
        if suffix == ".pgm":
            fmt = "PGM"
        return fmt, im.mode, im.width, im.height


def _is_color_mode(mode: str) -> bool:
    return mode in {"RGB", "RGBA", "CMYK", "YCbCr"}


def _is_grayscale_mode(mode: str) -> bool:
    return mode in {"L", "1", "LA", "I", "I;16", "F"}


def _normalize_demo_record(row: dict[str, Any], base_dir: Path) -> Optional[dict[str, Any]]:
    raw_path = (
        row.get("path")
        or row.get("filepath")
        or row.get("file_path")
        or row.get("image_path")
        or row.get("filename")
    )
    if not raw_path:
        return None

    candidate = Path(str(raw_path))
    if not candidate.is_absolute():
        resolved = _find_first_existing([PROJECT_ROOT / candidate, base_dir / candidate])
        if resolved is None:
            return None
        candidate = resolved
    elif not candidate.exists():
        return None

    class_id_raw = row.get("class_id", row.get("label", row.get("target")))
    class_name_raw = row.get("class_name", row.get("family", row.get("label_name")))

    class_id: Optional[int] = None
    if class_id_raw is not None:
        try:
            class_id = int(class_id_raw)
        except (TypeError, ValueError):
            # Support string labels matching class_names
            label_lower = str(class_id_raw).strip().lower()
            for idx, name in enumerate(state.class_names):
                if name.lower() == label_lower:
                    class_id = idx
                    break
            if class_name_raw is None:
                class_name_raw = str(class_id_raw)

    if class_id is None and class_name_raw is not None:
        label_lower = str(class_name_raw).strip().lower()
        for idx, name in enumerate(state.class_names):
            if name.lower() == label_lower:
                class_id = idx
                break
        if class_id is None:
            class_id = 0 if "clean" in label_lower or "cover" in label_lower else -1

    if class_id is None or class_id < 0:
        return None

    class_name = str(class_name_raw) if class_name_raw else (
        state.class_names[class_id] if 0 <= class_id < len(state.class_names) else f"Class {class_id}"
    )

    source_dataset = str(
        row.get("source_dataset")
        or row.get("dataset")
        or row.get("source")
        or candidate.parent.name
        or "unknown"
    ).strip()

    try:
        fmt, mode, width, height = _inspect_image_meta(candidate)
    except Exception:
        return None

    is_pgm = candidate.suffix.lower() == ".pgm" or fmt in {"PGM", "PPM"}
    if candidate.suffix.lower() in {".jpg", ".jpeg"} or fmt == "JPEG":
        served_mime = "image/jpeg"
    elif candidate.suffix.lower() == ".png" or fmt == "PNG" or is_pgm:
        served_mime = "image/png"
    else:
        served_mime = "image/png"

    return {
        "path": candidate,
        "filename": candidate.name,
        "class_id": class_id,
        "class_name": class_name,
        "source_dataset": source_dataset,
        "format": fmt,
        "mode": mode,
        "width": width,
        "height": height,
        "served_mime": served_mime,
        "converted_from_pgm": is_pgm,
    }


def _read_demo_candidates() -> list[dict[str, Any]]:
    """Collect labeled candidate records from manifest files or data directories."""
    data_dir = Path(getattr(config, "DATA_DIR", PROJECT_ROOT / "data"))
    manifest_candidates = [
        Path(p)
        for p in (
            getattr(config, "SPLITS_CSV_PATH", None),
            getattr(config, "DEMO_MANIFEST_PATH", None),
            getattr(config, "TEST_CSV_PATH", None),
            getattr(config, "VAL_CSV_PATH", None),
            getattr(config, "METADATA_PATH", None),
            getattr(config, "MANIFEST_PATH", None),
        )
        if p
    ]
    manifest_candidates.extend(
        [
            PROJECT_ROOT / "artifacts" / "demo_manifest.json",
            data_dir / "test.csv",
            data_dir / "val.csv",
            data_dir / "metadata.csv",
            data_dir / "manifest.csv",
            data_dir / "splits" / "test.csv",
        ]
    )

    records: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for manifest in manifest_candidates:
        if not manifest.exists():
            continue
        try:
            if manifest.suffix.lower() == ".json":
                payload = json.loads(manifest.read_text(encoding="utf-8"))
                rows = payload.get("samples", payload) if isinstance(payload, dict) else payload
                if not isinstance(rows, list):
                    continue
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    rec = _normalize_demo_record(row, manifest.parent)
                    if rec and str(rec["path"]) not in seen_paths:
                        seen_paths.add(str(rec["path"]))
                        records.append(rec)
            elif manifest.suffix.lower() == ".csv":
                with manifest.open("r", encoding="utf-8", newline="") as fh:
                    reader = csv.DictReader(fh)
                    for row in reader:
                        rec = _normalize_demo_record(row, manifest.parent)
                        if rec and str(rec["path"]) not in seen_paths:
                            seen_paths.add(str(rec["path"]))
                            records.append(rec)
        except Exception as exc:
            logger.warning("Failed reading demo manifest %s: %s", manifest, exc)
            continue

        if records:
            logger.info("Loaded %d demo candidate records from %s", len(records), manifest)
            return records

    # Fallback: scan data/<class_name> or data/<dataset>/<class_name> directories
    if data_dir.exists():
        img_exts = {".png", ".jpg", ".jpeg", ".pgm"}
        for img_path in sorted(data_dir.rglob("*")):
            if not img_path.is_file() or img_path.suffix.lower() not in img_exts:
                continue
            parts_lower = [p.lower() for p in img_path.parts]
            class_id = None
            class_name = None
            for idx, cname in enumerate(state.class_names):
                cname_norm = cname.lower().replace("-", "_").replace(" ", "_")
                if any(
                    part.replace("-", "_").replace(" ", "_") == cname_norm
                    for part in parts_lower
                ):
                    class_id = idx
                    class_name = cname
                    break
            if class_id is None:
                continue
            source_dataset = img_path.parent.parent.name if img_path.parent.parent != data_dir.parent else img_path.parent.name
            rec = _normalize_demo_record(
                {
                    "path": str(img_path),
                    "class_id": class_id,
                    "class_name": class_name,
                    "source_dataset": source_dataset,
                },
                data_dir,
            )
            if rec and str(rec["path"]) not in seen_paths:
                seen_paths.add(str(rec["path"]))
                records.append(rec)

    return records


def _load_demo_samples(per_class: int = 5) -> list[dict[str, Any]]:
    """Select balanced demo samples by round-robinning across distinct source_dataset values per class.

    For Class 0 (Clean), specifically prefers:
      1. One color PNG from ``stego_images_dataset``
      2. One grayscale image from ``bossbase_s_uniward``
    before filling any remaining slots via round-robin across distinct datasets.
    """
    if per_class <= 0:
        return []

    candidates = _read_demo_candidates()
    if not candidates:
        return []

    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in candidates:
        by_class[int(rec["class_id"])].append(rec)

    selected: list[dict[str, Any]] = []

    for class_id in sorted(by_class.keys()):
        pool = by_class[class_id]
        chosen: list[dict[str, Any]] = []
        chosen_paths: set[str] = set()

        def _pick(rec: dict[str, Any]) -> None:
            chosen.append(rec)
            chosen_paths.add(str(rec["path"]))

        # Special preference for Class 0 (Clean)
        if class_id == 0:
            # 1) Color PNG from stego_images_dataset
            for rec in pool:
                if (
                    len(chosen) < per_class
                    and rec["source_dataset"].lower() == "stego_images_dataset"
                    and rec["format"] == "PNG"
                    and _is_color_mode(rec["mode"])
                ):
                    _pick(rec)
                    break

            # Fallback within stego_images_dataset if no color PNG tag matched strictly
            if not chosen:
                for rec in pool:
                    if (
                        len(chosen) < per_class
                        and "stego_images_dataset" in rec["source_dataset"].lower()
                        and rec["format"] == "PNG"
                    ):
                        _pick(rec)
                        break

            # 2) Grayscale image from bossbase_s_uniward
            for rec in pool:
                if (
                    len(chosen) < per_class
                    and str(rec["path"]) not in chosen_paths
                    and rec["source_dataset"].lower() == "bossbase_s_uniward"
                    and (_is_grayscale_mode(rec["mode"]) or rec["format"] == "PGM")
                ):
                    _pick(rec)
                    break

            # Fallback within bossbase_s_uniward
            if len(chosen) < per_class and not any(
                "bossbase_s_uniward" in r["source_dataset"].lower() for r in chosen
            ):
                for rec in pool:
                    if (
                        len(chosen) < per_class
                        and str(rec["path"]) not in chosen_paths
                        and "bossbase_s_uniward" in rec["source_dataset"].lower()
                    ):
                        _pick(rec)
                        break

        # Round-robin across distinct source_dataset values for remaining slots
        if len(chosen) < per_class:
            dataset_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for rec in pool:
                if str(rec["path"]) not in chosen_paths:
                    dataset_buckets[rec["source_dataset"]].append(rec)

            dataset_keys = sorted(dataset_buckets.keys())
            # Track datasets already picked to maximize dataset diversity first
            already_used = {r["source_dataset"] for r in chosen}
            ordered_keys = [k for k in dataset_keys if k not in already_used] + [
                k for k in dataset_keys if k in already_used
            ]

            round_idx = 0
            while len(chosen) < per_class:
                added_any = False
                for ds_key in ordered_keys:
                    bucket = dataset_buckets[ds_key]
                    if round_idx < len(bucket):
                        rec = bucket[round_idx]
                        if str(rec["path"]) not in chosen_paths:
                            _pick(rec)
                            added_any = True
                            if len(chosen) >= per_class:
                                break
                if not added_any:
                    break
                round_idx += 1

        selected.extend(chosen)

    for idx, sample in enumerate(selected):
        sample["idx"] = idx

    return selected


# ---------------------------------------------------------------------------
# FastAPI Lifespan & App Initialization
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize model, optional residual ML bundle, calibrated thresholds, scan store, and demo samples."""
    state.device = _select_device()
    state.tiling_enabled = bool(getattr(config, "ENABLE_TILING", True))

    model_ckpt = getattr(config, "MODEL_CHECKPOINT_PATH", None)
    residual_ckpt = getattr(config, "RESIDUAL_ML_MODEL_PATH", None)
    thresholds_path = getattr(config, "CALIBRATED_THRESHOLDS_PATH", None)

    model, backbone, class_names, model_loaded = _load_model_checkpoint(model_ckpt, state.device)
    state.model = model
    state.backbone = backbone
    state.class_names = class_names
    state.model_loaded = model_loaded

    residual_bundle = _load_residual_bundle(residual_ckpt)
    state.residual_bundle = residual_bundle
    state.residual_ml_loaded = residual_bundle is not None

    thresholds, thresh_source = _load_calibrated_thresholds(
        thresholds_path,
        residual_loaded=state.residual_ml_loaded,
    )
    state.thresholds = thresholds
    state.thresholds_source = thresh_source
    logger.info("Active calibrated thresholds (%s): %s", state.thresholds_source, state.thresholds)

    state.scan_store = _init_scan_store()
    state.demo_samples = _load_demo_samples(per_class=5)
    logger.info("Demo gallery loaded with %d sample(s).", len(state.demo_samples))

    try:
        yield
    finally:
        state.model = None
        state.residual_bundle = None


def _init_scan_store() -> ScanStore:
    sig = inspect.signature(ScanStore.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    db_path = getattr(config, "SCAN_DB_PATH", None)
    images_dir = getattr(config, "SCANS_DIR", getattr(config, "SCAN_IMAGES_DIR", None))
    if db_path and "db_path" in params:
        kwargs["db_path"] = db_path
    if images_dir and "images_dir" in params:
        kwargs["images_dir"] = images_dir
    elif images_dir and "storage_dir" in params:
        kwargs["storage_dir"] = images_dir
    return ScanStore(**kwargs)


app = FastAPI(
    title="StegShield API",
    description="Steganography detection, explainability heatmaps, classical forensics, and payload preview API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Health & Core Analysis Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Return API readiness, loaded model/residual flags, backbone, device, and active thresholds."""
    return {
        "status": "ok" if state.model_loaded else "degraded",
        "model_loaded": state.model_loaded,
        "residual_ml_loaded": state.residual_ml_loaded,
        "tiling_enabled": state.tiling_enabled,
        "backbone": state.backbone,
        "device": state.device,
        "thresholds": state.thresholds,
    }


def _extract_raw_stego_prob(
    heatmap_result: dict[str, Any],
    class_probs: dict[str, float],
    clean_label: str,
) -> float:
    """Resolve raw steganography probability from heatmap/ensemble output."""
    tile_analysis = heatmap_result.get("tile_analysis")
    if isinstance(tile_analysis, dict):
        for key in ("raw_stego_prob", "ensemble_stego_prob", "stego_prob", "max_stego_prob"):
            if key in tile_analysis and tile_analysis[key] is not None:
                return float(tile_analysis[key])

    for key in ("raw_stego_prob", "ensemble_stego_prob", "stego_prob", "risk_prob"):
        if key in heatmap_result and heatmap_result[key] is not None:
            return float(heatmap_result[key])

    if clean_label in class_probs:
        return max(0.0, min(1.0, 1.0 - float(class_probs[clean_label])))

    if class_probs:
        first_key = next(iter(class_probs.keys()))
        if first_key.lower() in {"clean", "cover", "benign"}:
            return max(0.0, min(1.0, 1.0 - float(class_probs[first_key])))
        return max(0.0, min(1.0, max(float(v) for v in class_probs.values())))

    return 0.0


def _normalize_class_probs(raw_probs: Any, class_names: list[str]) -> dict[str, float]:
    if isinstance(raw_probs, dict):
        return {str(k): round(float(v), 6) for k, v in raw_probs.items()}
    if isinstance(raw_probs, (list, tuple, np.ndarray)):
        vals = [float(v) for v in raw_probs]
        return {
            (class_names[i] if i < len(class_names) else f"class_{i}"): round(val, 6)
            for i, val in enumerate(vals)
        }
    return {}


@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    source_type: str = Form("upload"),
    source_url: Optional[str] = Form(None),
    page_url: Optional[str] = Form(None),
) -> JSONResponse:
    """Analyze an uploaded image for steganography and persist the scan result."""
    if not state.model_loaded or state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Detection model is not loaded. Verify config.MODEL_CHECKPOINT_PATH and restart.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            opened.load()
            width, height = opened.size
            image_mode = opened.mode
            image_format = opened.format or "UNKNOWN"
            pil_image = opened.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported image file: {exc}") from exc

    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Image dimensions ({width}x{height}) are below the minimum required "
                f"{MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} resolution."
            ),
        )

    sha256_hash = hashlib.sha256(raw_bytes).hexdigest()
    filename = file.filename or f"upload_{sha256_hash[:8]}.png"
    rgb_image = pil_image.convert("RGB")

    # 1. Suspicion heatmap + ensemble inference (CNN + optional residual ML bundle)
    try:
        heatmap_output = _call_with_supported_kwargs(
            generate_suspicion_heatmap,
            {
                "model": state.model,
                "image": rgb_image,
                "pil_image": rgb_image,
                "image_bytes": raw_bytes,
                "device": state.device,
                "class_names": state.class_names,
                "residual_bundle": state.residual_bundle,
                "tiling_enabled": state.tiling_enabled,
                "enable_tiling": state.tiling_enabled,
            },
        )
    except Exception as exc:
        logger.exception("Heatmap / inference failed for %s", filename)
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    if not isinstance(heatmap_output, dict):
        raise HTTPException(status_code=500, detail="generate_suspicion_heatmap() must return a dictionary.")

    class_probs = _normalize_class_probs(
        heatmap_output.get("class_probs") or heatmap_output.get("probabilities"),
        state.class_names,
    )
    clean_label = state.class_names[0] if state.class_names else "Clean"
    raw_stego_prob = _extract_raw_stego_prob(heatmap_output, class_probs, clean_label)
    risk_score, risk_level = _map_calibrated_risk_score(raw_stego_prob, state.thresholds)

    predicted_family = heatmap_output.get("predicted_family") or heatmap_output.get("class_name") or heatmap_output.get("predicted_class")
    if not predicted_family and class_probs:
        predicted_family = max(class_probs.items(), key=lambda item: item[1])[0]
    predicted_family = str(predicted_family or "Unknown")

    heatmap_base64 = _strip_data_url(
        heatmap_output.get("heatmap_base64") or heatmap_output.get("heatmap_data_url") or heatmap_output.get("heatmap_b64")
    )
    residual_map_base64 = _strip_data_url(
        heatmap_output.get("residual_map_base64") or heatmap_output.get("residual_map_data_url") or heatmap_output.get("residual_map_b64")
    )

    tile_analysis_raw = heatmap_output.get("tile_analysis")
    tile_analysis: dict[str, Any] = (
        dict(tile_analysis_raw) if isinstance(tile_analysis_raw, dict) else {}
    )
    tile_analysis["raw_stego_prob"] = round(float(raw_stego_prob), 6)
    tile_analysis.setdefault("tiling_enabled", state.tiling_enabled)
    tile_analysis.setdefault("residual_ml_used", state.residual_ml_loaded)

    # 2. Classical forensics statistics
    try:
        forensic_metrics = _call_with_supported_kwargs(
            compute_classical_forensics,
            {
                "img_rgb": np.asarray(pil_image.convert("RGB")),
                "image": pil_image,
                "pil_image": pil_image,
                "image_bytes": raw_bytes,
                "raw_bytes": raw_bytes,
                "filename": filename,
            },
        )
        if not isinstance(forensic_metrics, dict):
            forensic_metrics = {"value": forensic_metrics}
    except Exception as exc:
        logger.warning("Classical forensics failed for %s: %s", filename, exc)
        forensic_metrics = {"error": str(exc)}

    # 3. Payload preview extraction (MUST run BEFORE finalizing extractor_recommendation)
    try:
        payload_preview = _call_with_supported_kwargs(
            extract_payload_preview,
            {
                "image_bytes": raw_bytes,
                "raw_bytes": raw_bytes,
                "pil_img": pil_image,
                "image": pil_image,
                "pil_image": pil_image,
                "predicted_family": predicted_family,
                "filename": filename,
                "risk_level": risk_level,
            },
        )
        if not isinstance(payload_preview, dict):
            payload_preview = {"status": "none", "preview": str(payload_preview)}
    except Exception as exc:
        logger.warning("Payload extraction preview failed for %s: %s", filename, exc)
        payload_preview = {"status": "error", "error": str(exc)}

    payload_preview.setdefault("status", "none")

    # 4. Finalize extractor recommendation after payload preview completes
    extractor_recommendation = _build_extractor_recommendation(
        risk_level=risk_level,
        predicted_family=predicted_family,
        payload_preview=payload_preview,
        forensic_metrics=forensic_metrics,
    )

    response_payload: dict[str, Any] = _to_json_safe(
        {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "predicted_family": predicted_family,
            "extractor_recommendation": extractor_recommendation,
            "heatmap_base64": heatmap_base64,
            "scan_id": None,
            "class_probs": class_probs,
        "class_probabilities": class_probs,
            "forensic_metrics": forensic_metrics,
            "payload_preview": payload_preview,
            "residual_map_base64": residual_map_base64,
            "sha256": sha256_hash,
            "source_type": source_type or "upload",
            "tile_analysis": tile_analysis,
        }
    )

    # 5. Persist scan and visual artifacts in ScanStore
    scan_id = _persist_scan(
        record={
            **response_payload,
            "filename": filename,
            "image_width": width,
            "image_height": height,
            "image_mode": image_mode,
            "image_format": image_format,
            "source_url": source_url,
            "page_url": page_url,
            "thresholds": state.thresholds,
            "thresholds_source": state.thresholds_source,
        },
        original_bytes=raw_bytes,
        heatmap_bytes=_decode_b64_bytes(heatmap_base64),
        residual_bytes=_decode_b64_bytes(residual_map_base64),
    )
    response_payload["scan_id"] = scan_id

    return JSONResponse(content=response_payload)


def _persist_scan(
    record: dict[str, Any],
    original_bytes: bytes,
    heatmap_bytes: Optional[bytes],
    residual_bytes: Optional[bytes],
) -> str:
    if state.scan_store is None:
        state.scan_store = _init_scan_store()

    ta = record.get("tile_analysis") if isinstance(record.get("tile_analysis"), dict) else {}
    fm = dict(record.get("forensic_metrics") or {})
    if ta:
        fm.setdefault("tiles_scanned", ta.get("tiles_scanned"))
        if ta.get("hot_tile_bbox") is not None:
            fm.setdefault("hot_region", str(ta.get("hot_tile_bbox")))
        fm.setdefault("cnn_max_risk_score", ta.get("cnn_max_risk_score"))
        fm.setdefault("residual_ml_max_risk_score", ta.get("residual_ml_max_risk_score"))
        fm.setdefault("detector_mode", ta.get("detector_mode"))
    pp = record.get("payload_preview")
    bitplane_bytes = _decode_b64_bytes(pp.get("bitplane_preview_base64")) if isinstance(pp, dict) else None
    result = _call_with_supported_kwargs(
        state.scan_store.save_scan,
        {
            "original_bytes": original_bytes,
            "heatmap_bytes": heatmap_bytes,
            "residual_bytes": residual_bytes,
            "bitplane_bytes": bitplane_bytes,
            "filename": record.get("filename") or "",
            "source_url": record.get("source_url") or "",
            "source_type": record.get("source_type") or "upload",
            "risk_score": record.get("risk_score", 0.0),
            "risk_level": record.get("risk_level"),
            "family": str(record.get("predicted_family") or "Clean"),
            "predicted_class": str(record.get("predicted_family") or "Clean"),
            "class_probs": record.get("class_probs") or {},
            "forensic_metrics": fm,
            "payload_preview": pp,
            "sha256": record.get("sha256"),
            "width": record.get("image_width"),
            "height": record.get("image_height"),
            "recommended_command": record.get("extractor_recommendation") or "",
        },
    )
    if isinstance(result, dict):
        return str(result.get("scan_id") or result.get("id"))
    return str(result)


# ---------------------------------------------------------------------------
# Scan Store CRUD & Artifact Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/scans")
async def list_scans(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    risk_level: Optional[str] = Query(default=None),
    source_type: Optional[str] = Query(default=None),
) -> Any:
    """List persisted scan records."""
    if state.scan_store is None:
        return {"scans": [], "total": 0}

    scans = _call_with_supported_kwargs(
        state.scan_store.list_scans,
        {
            "limit": limit,
            "offset": offset,
            "risk_level": risk_level,
            "source_type": source_type,
        },
    )
    if isinstance(scans, dict):
        return _to_json_safe(scans)
    return {"scans": _to_json_safe(scans), "total": len(scans)}


@app.get("/api/scans/{scan_id}")
async def get_scan(scan_id: str) -> Any:
    """Retrieve a single scan record by ID."""
    if state.scan_store is None:
        raise HTTPException(status_code=404, detail="Scan not found.")

    record = state.scan_store.get_scan(scan_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Scan '{scan_id}' not found.")
    return _to_json_safe(record)


@app.get("/api/scans/{scan_id}/image/{kind}")
async def get_scan_image(
    scan_id: str,
    kind: str,
    download: bool = Query(default=False),
) -> Response:
    """Serve persisted original, heatmap, residual, or bitplane image for a scan."""
    kind_norm = kind.strip().lower()
    if kind_norm not in ALLOWED_IMAGE_KINDS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid image kind '{kind}'. Must be one of: {', '.join(sorted(ALLOWED_IMAGE_KINDS))}.",
        )
    if state.scan_store is None:
        raise HTTPException(status_code=404, detail="Scan store is unavailable.")

    img_bytes: Optional[bytes] = None
    if hasattr(state.scan_store, "get_image_bytes"):
        img_bytes = state.scan_store.get_image_bytes(scan_id, kind_norm)
    elif hasattr(state.scan_store, "get_image_path"):
        img_path = state.scan_store.get_image_path(scan_id, kind_norm)
        if img_path and Path(img_path).exists():
            img_bytes = Path(img_path).read_bytes()

    if not img_bytes:
        raise HTTPException(status_code=404, detail=f"Image '{kind_norm}' for scan '{scan_id}' not found.")

    media_type, ext = _detect_mime_and_ext(img_bytes)
    disposition = "attachment" if download else "inline"
    headers = {
        "Content-Disposition": f'{disposition}; filename="stegshield_{scan_id}_{kind_norm}.{ext}"'
    }
    return Response(content=img_bytes, media_type=media_type, headers=headers)


@app.delete("/api/scans")
async def delete_all_scans() -> dict[str, Any]:
    """Delete all persisted scan records and stored artifacts."""
    if state.scan_store is None:
        return {"deleted": 0, "status": "ok"}

    if hasattr(state.scan_store, "clear_scans"):
        deleted = state.scan_store.clear_scans()
    elif hasattr(state.scan_store, "delete_all"):
        deleted = state.scan_store.delete_all()
    else:
        deleted = state.scan_store.clear()

    return {"deleted": deleted if isinstance(deleted, int) else None, "status": "ok"}



@app.get("/artifacts/metrics.json")
@app.get("/api/benchmarks")
async def get_dashboard_metrics_json() -> Any:
    """Adapt /api/metrics CSVs into the schema expected by dashboard_html.py."""
    raw = await get_metrics()
    gap_rows = raw.get("gap_benchmark") or []
    tex_rows = raw.get("texture_auc") or []
    csm_rows = raw.get("csm_qf") or []

    def _num(r, *keys):
        for k in keys:
            v = r.get(k)
            if v not in (None, ""):
                return v
        return None

    psnr_map = {
        "0.4 bpp": ("High Payload", "0.40 bpp", "50-55 dB", "Baseline adaptive stego"),
        "0.2 bpp": ("Medium Payload", "0.20 bpp", "54-59 dB", "Transitional regime"),
        "0.1 bpp": ("PSNR Trap (Low)", "0.10 bpp", "59-64 dB", "Imperceptible pixel delta"),
        "0.05 bpp": ("PSNR Trap (Ultra-Low)", "0.05 bpp", "64-70 dB", "Requires Tiled Hybrid Ensemble"),
        "LSB": ("Sequential LSB", "LSB", "45-55 dB", "Classical spatial embedding"),
        "SSB-4": ("Multi-Bit SSB-4", "SSB-4", "40-52 dB", "Bit-plane 3 embedding"),
    }
    gap4 = []
    for r in gap_rows:
        reg = str(r.get("regime") or r.get("scope") or "")
        if r.get("scope") == "per_regime" or reg in psnr_map:
            name, setting, prange, note = psnr_map.get(reg, (reg, reg, "—", str(r.get("split") or "")))
            if _num(r, "mean_psnr") is not None:
                prange = f"{float(r['mean_psnr']):.1f} dB"
            gap4.append({
                "regime": name,
                "setting": setting,
                "psnr": prange,
                "cnn": _num(r, "effnet_b2_weighted_auc", "effnet_b2_roc_auc"),
                "kvml": _num(r, "kv_residual_ml_weighted_auc", "kv_residual_ml_roc_auc"),
                "tiled": _num(r, "tiled_ensemble_weighted_auc", "tiled_ensemble_roc_auc"),
                "notes": note,
            })

    gap2 = []
    for r in tex_rows:
        gap2.append({
            "tier": str(r.get("texture_tier") or r.get("tier") or "—"),
            "share": str(r.get("n_total") or r.get("sample_share") or "—"),
            "cnn": _num(r, "effnet_b2_weighted_auc", "effnet_b2_roc_auc"),
            "kvml": _num(r, "kv_residual_ml_weighted_auc", "kv_residual_ml_roc_auc"),
            "tiled": _num(r, "tiled_ensemble_weighted_auc", "tiled_ensemble_roc_auc"),
            "acc": _num(r, "tiled_ensemble_family_accuracy", "effnet_b2_family_accuracy"),
            "notes": str(r.get("regime") or ""),
        })

    gap5_jpeg, gap5_alaska2 = [], []
    for r in csm_rows:
        cond = str(r.get("regime") or r.get("condition") or r.get("jpeg_qf") or "")
        row_obj = {
            "qf": cond,
            "split": cond,
            "condition": str(r.get("split") or "JPEG stress test"),
            "domain": "OOD" if "alaska" in cond.lower() or r.get("split") == "ood_test" else "JPEG",
            "cnn": _num(r, "effnet_b2_weighted_auc", "effnet_b2_roc_auc"),
            "kvml": _num(r, "kv_residual_ml_weighted_auc", "kv_residual_ml_roc_auc"),
            "tiled": _num(r, "tiled_ensemble_weighted_auc", "tiled_ensemble_roc_auc"),
            "delta": str(r.get("gap_tiled_vs_effnet") or "—"),
            "acc": _num(r, "tiled_ensemble_family_accuracy"),
            "fpr": _num(r, "fpr_at_95_tpr"),
            "notes": f"n={r.get('n_total', '—')}",
        }
        if "alaska" in cond.lower() or r.get("split") == "ood_test":
            gap5_alaska2.append(row_obj)
        else:
            gap5_jpeg.append(row_obj)

    return _to_json_safe({
        "gap4": gap4,
        "gap2": gap2,
        "gap5_jpeg": gap5_jpeg,
        "gap5_alaska2": gap5_alaska2,
        "raw": raw,
    })


@app.get("/api/metrics")
async def get_metrics() -> Any:
    """Return evaluation / benchmark CSVs and calibrated thresholds as JSON."""
    def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8", newline="") as f:
            rows = []
            for row in csv.DictReader(f):
                parsed = {}
                for k, v in row.items():
                    try:
                        parsed[k] = float(v) if v not in ("", None) else None
                    except (ValueError, TypeError):
                        parsed[k] = v
                rows.append(parsed)
            return rows

    art = config.ARTIFACTS_DIR
    thresholds = {}
    if config.CALIBRATED_THRESHOLDS_PATH.exists():
        thresholds = json.loads(config.CALIBRATED_THRESHOLDS_PATH.read_text(encoding="utf-8"))
    return _to_json_safe({
        "eval_report": _read_csv_rows(art / "eval_report.csv"),
        "gap_benchmark": _read_csv_rows(art / "gap_benchmark_report.csv"),
        "texture_auc": _read_csv_rows(art / "texture_auc_report.csv"),
        "csm_qf": _read_csv_rows(art / "csm_qf_report.csv"),
        "calibrated_thresholds": thresholds,
    })


@app.get("/artifacts/plot/{name}")
async def get_artifact_plot(name: str) -> FileResponse:
    """Serve allowlisted evaluation plots only."""
    if name not in ALLOWED_PLOT_FILES:
        raise HTTPException(status_code=404, detail=f"Plot '{name}' is not available.")

    plot_path = _resolve_plot_path(name)
    if plot_path is None:
        raise HTTPException(status_code=404, detail=f"Plot file '{name}' not found on disk.")

    return FileResponse(path=str(plot_path), media_type="image/png", filename=name)


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page() -> HTMLResponse:
    """Serve the interactive StegShield dashboard."""
    return HTMLResponse(content=DASHBOARD_HTML)


@app.get("/extension.zip")
async def download_extension_zip() -> Response:
    """Download the packaged Chrome extension zip (or build it on demand from the extension folder)."""
    zip_path, ext_dir = _resolve_extension_paths()
    if zip_path is not None:
        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename="stegshield-extension.zip",
        )
    if ext_dir is not None:
        zip_bytes = _build_extension_zip_bytes(ext_dir)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="stegshield-extension.zip"'},
        )
    raise HTTPException(status_code=404, detail="Chrome extension package not found.")


# ---------------------------------------------------------------------------
# Demo Gallery Endpoints
# ---------------------------------------------------------------------------

@app.get("/demo/image/{idx}")
async def get_demo_image(idx: int) -> Response:
    """Serve demo sample bytes (raw PNG/JPEG, lossless PNG conversion for PGM)."""
    if not state.demo_samples:
        state.demo_samples = _load_demo_samples(per_class=5)

    if idx < 0 or idx >= len(state.demo_samples):
        raise HTTPException(status_code=404, detail=f"Demo image index {idx} out of range.")

    sample = state.demo_samples[idx]
    sample_path = Path(sample["path"])
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Demo sample file is missing on disk.")

    suffix = sample_path.suffix.lower()
    if suffix == ".png":
        return Response(content=sample_path.read_bytes(), media_type="image/png")
    if suffix in {".jpg", ".jpeg"}:
        return Response(content=sample_path.read_bytes(), media_type="image/jpeg")

    # PGM (or other non-browser-native format): lossless PNG conversion
    with Image.open(sample_path) as im:
        png_bytes = _encode_pil_png(im)
    return Response(content=png_bytes, media_type="image/png")


@app.get("/demo", response_class=HTMLResponse)
async def demo_gallery_page() -> HTMLResponse:
    """Interactive Demo Gallery featuring balanced dataset samples and local image picker."""
    if not state.demo_samples:
        state.demo_samples = _load_demo_samples(per_class=5)

    public_samples = [
        {
            "idx": s["idx"],
            "filename": s["filename"],
            "class_id": s["class_id"],
            "class_name": s["class_name"],
            "source_dataset": s["source_dataset"],
            "format": s["format"],
            "mode": s["mode"],
            "width": s["width"],
            "height": s["height"],
            "converted_from_pgm": s["converted_from_pgm"],
            "url": f"/demo/image/{s['idx']}",
        }
        for s in state.demo_samples
    ]
    samples_json = json.dumps(public_samples).replace("</", "<\\/")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>StegShield — Demo Gallery</title>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #131b31;
      --panel-2: #18233f;
      --border: #27345a;
      --text: #e8eefc;
      --muted: #93a4c7;
      --accent: #4f8cff;
      --low: #22c55e;
      --med: #f59e0b;
      --high: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #131f3f 0%, var(--bg) 55%);
      color: var(--text); min-height: 100vh;
    }}
    header {{
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 12px; padding: 18px 28px; border-bottom: 1px solid var(--border);
      background: rgba(11,16,32,0.85); backdrop-filter: blur(8px); position: sticky; top: 0; z-index: 10;
    }}
    .brand {{ display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.15rem; }}
    .brand span {{ color: var(--accent); }}
    .nav {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    .btn {{
      display: inline-flex; align-items: center; gap: 6px; padding: 9px 14px;
      border-radius: 9px; border: 1px solid var(--border); background: var(--panel-2);
      color: var(--text); text-decoration: none; font-size: 0.9rem; font-weight: 600;
      cursor: pointer; transition: border-color 0.15s, transform 0.1s;
    }}
    .btn:hover {{ border-color: var(--accent); transform: translateY(-1px); }}
    .btn.primary {{ background: var(--accent); border-color: var(--accent); color: #fff; }}
    main {{ max-width: 1240px; margin: 0 auto; padding: 28px; }}
    .toolbar {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 20px; padding: 14px 18px;
      background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 18px;
    }}
    .card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 14px;
      overflow: hidden; display: flex; flex-direction: column;
    }}
    .thumb-wrap {{
      background: #070b16; height: 210px; display: flex; align-items: center; justify-content: center;
      overflow: hidden; border-bottom: 1px solid var(--border);
    }}
    .thumb-wrap img {{ width: 100%; height: 100%; object-fit: cover; }}
    .card-body {{ padding: 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }}
    .meta {{ display: flex; flex-wrap: wrap; gap: 6px; font-size: 0.76rem; color: var(--muted); }}
    .pill {{
      padding: 2px 8px; border-radius: 999px; background: var(--panel-2);
      border: 1px solid var(--border); color: var(--text); font-weight: 600;
    }}
    .pill.clean {{ border-color: rgba(34,197,94,0.45); color: #86efac; }}
    .pill.stego {{ border-color: rgba(245,158,11,0.45); color: #fcd34d; }}
    .pill.local {{ border-color: rgba(79,140,255,0.55); color: #93c5fd; }}
    .filename {{ font-size: 0.88rem; font-weight: 600; word-break: break-word; }}
    .scan-out {{
      margin-top: 26px; background: var(--panel); border: 1px solid var(--border);
      border-radius: 14px; padding: 20px; display: none;
    }}
    .scan-out.visible {{ display: block; }}
    .maps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-top: 14px; }}
    .maps img {{ width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #070b16; }}
    .badge {{
      display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 700; font-size: 0.82rem;
    }}
    .badge.Low {{ background: rgba(34,197,94,0.18); color: #86efac; }}
    .badge.Medium {{ background: rgba(245,158,11,0.18); color: #fcd34d; }}
    .badge.High {{ background: rgba(239,68,68,0.18); color: #fca5a5; }}
    pre {{
      background: #070b16; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; overflow-x: auto; font-size: 0.8rem; color: #cbd5f5;
    }}
    .empty {{
      padding: 36px; text-align: center; color: var(--muted);
      border: 1px dashed var(--border); border-radius: 14px; background: var(--panel);
    }}
  </style>
</head>
<body>
  <header>
    <div class="brand">Steg<span>Shield</span> Demo Gallery</div>
    <div class="nav">
      <a class="btn" href="/">Web Scanner</a>
      <a class="btn" href="/dashboard">Open Dashboard</a>
      <a class="btn" href="/extension.zip">Download Chrome Extension</a>
    </div>
  </header>
  <main>
    <div class="toolbar">
      <div>
        <strong>Curated Dataset Samples</strong>
        <div style="font-size:0.84rem;color:var(--muted);">
          Balanced per class across distinct source datasets (PGM served as lossless PNG).
        </div>
      </div>
      <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
        <label class="btn primary" for="localPicker">
          Add local images
          <input id="localPicker" type="file" accept="image/*" multiple hidden />
        </label>
      </div>
    </div>

    <div id="gallery" class="grid"></div>
    <div id="emptyMsg" class="empty" style="display:none;">
      No dataset demo samples were found on disk. Use <strong>Add local images</strong> above to add and scan images.
    </div>

    <section id="resultPanel" class="scan-out">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
        <div>
          <h2 id="resTitle" style="margin:0 0 4px;">Scan Result</h2>
          <div id="resMeta" style="color:var(--muted);font-size:0.86rem;"></div>
        </div>
        <div id="resBadge"></div>
      </div>
      <div id="resMaps" class="maps"></div>
      <div style="margin-top:14px;">
        <div style="font-size:0.86rem;font-weight:700;margin-bottom:6px;">Extractor Recommendation</div>
        <pre id="resRec"></pre>
      </div>
      <div style="margin-top:12px;">
        <div style="font-size:0.86rem;font-weight:700;margin-bottom:6px;">Full Telemetry</div>
        <pre id="resJson"></pre>
      </div>
    </section>
  </main>

  <script>
    const serverSamples = {samples_json};
    const galleryEl = document.getElementById("gallery");
    const emptyEl = document.getElementById("emptyMsg");
    const localPicker = document.getElementById("localPicker");
    const resultPanel = document.getElementById("resultPanel");

    function updateEmptyState() {{
      emptyEl.style.display = galleryEl.children.length === 0 ? "block" : "none";
    }}

    function createCard({{ title, imgUrl, badges, onScan }}) {{
      const card = document.createElement("div");
      card.className = "card";

      const wrap = document.createElement("div");
      wrap.className = "thumb-wrap";
      const img = document.createElement("img");
      img.src = imgUrl;
      img.alt = title;
      wrap.appendChild(img);

      const body = document.createElement("div");
      body.className = "card-body";

      const fn = document.createElement("div");
      fn.className = "filename";
      fn.textContent = title;

      const meta = document.createElement("div");
      meta.className = "meta";
      for (const b of badges) {{
        const pill = document.createElement("span");
        pill.className = "pill " + (b.cls || "");
        pill.textContent = b.text;
        meta.appendChild(pill);
      }}

      const btn = document.createElement("button");
      btn.className = "btn primary";
      btn.style.marginTop = "auto";
      btn.style.justifyContent = "center";
      btn.textContent = "Scan Sample";
      btn.onclick = () => onScan(btn);

      body.appendChild(fn);
      body.appendChild(meta);
      body.appendChild(btn);
      card.appendChild(wrap);
      card.appendChild(body);
      return card;
    }}

    async function runScan(blob, filename, sourceType, triggerBtn) {{
      const orig = triggerBtn.textContent;
      triggerBtn.disabled = true;
      triggerBtn.textContent = "Scanning...";
      try {{
        const form = new FormData();
        form.append("file", blob, filename);
        form.append("source_type", sourceType);
        const resp = await fetch("/analyze", {{ method: "POST", body: form }});
        const data = await resp.json();
        if (!resp.ok) {{
          throw new Error(data.detail || ("HTTP " + resp.status));
        }}
        renderResult(filename, data);
      }} catch (err) {{
        alert("Scan failed: " + err.message);
      }} finally {{
        triggerBtn.disabled = false;
        triggerBtn.textContent = orig;
      }}
    }}

    function renderResult(filename, data) {{
      resultPanel.classList.add("visible");
      document.getElementById("resTitle").textContent = filename + " — " + data.predicted_family;
      document.getElementById("resMeta").textContent =
        "Risk Score: " + data.risk_score + " / 100 · Raw Stego Prob: " +
        ((data.tile_analysis && data.tile_analysis.raw_stego_prob) ?? "n/a") +
        " · Scan ID: " + data.scan_id;
      document.getElementById("resBadge").innerHTML =
        `<span class="badge ${{data.risk_level}}">${{data.risk_level}}</span>`;

      const maps = document.getElementById("resMaps");
      maps.innerHTML = "";
      if (data.heatmap_base64) {{
        maps.innerHTML += `<div><div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Suspicion Heatmap</div><img src="data:image/png;base64,${{data.heatmap_base64}}" /></div>`;
      }}
      if (data.residual_map_base64) {{
        maps.innerHTML += `<div><div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Residual Map</div><img src="data:image/png;base64,${{data.residual_map_base64}}" /></div>`;
      }}

      document.getElementById("resRec").textContent = JSON.stringify(data.extractor_recommendation, null, 2);
      const copy = {{ ...data }};
      if (copy.heatmap_base64) copy.heatmap_base64 = "<omitted base64>";
      if (copy.residual_map_base64) copy.residual_map_base64 = "<omitted base64>";
      document.getElementById("resJson").textContent = JSON.stringify(copy, null, 2);
      resultPanel.scrollIntoView({{ behavior: "smooth", block: "start" }});
    }}

    for (const s of serverSamples) {{
      const isClean = s.class_id === 0;
      const card = createCard({{
        title: s.filename,
        imgUrl: s.url,
        badges: [
          {{ text: s.class_name, cls: isClean ? "clean" : "stego" }},
          {{ text: s.source_dataset }},
          {{ text: s.converted_from_pgm ? "PGM → PNG" : `${{s.format}} (${{s.mode}})` }},
          {{ text: `${{s.width}}×${{s.height}}` }},
        ],
        onScan: async (btn) => {{
          const r = await fetch(s.url);
          const blob = await r.blob();
          const outName = s.converted_from_pgm ? s.filename.replace(/\\.pgm$/i, ".png") : s.filename;
          await runScan(blob, outName, "demo", btn);
        }},
      }});
      galleryEl.appendChild(card);
    }}
    updateEmptyState();

    localPicker.addEventListener("change", (ev) => {{
      const files = Array.from(ev.target.files || []);
      for (const f of files) {{
        const url = URL.createObjectURL(f);
        const card = createCard({{
          title: f.name,
          imgUrl: url,
          badges: [
            {{ text: "Local Image", cls: "local" }},
            {{ text: f.type || "image" }},
            {{ text: `${{Math.max(1, Math.round(f.size / 1024))}} KB` }},
          ],
          onScan: (btn) => runScan(f, f.name, "demo_local", btn),
        }});
        galleryEl.prepend(card);
      }}
      updateEmptyState();
      localPicker.value = "";
    }});
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)


# ---------------------------------------------------------------------------
# Lightweight Web Scanner Landing Page
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index_page() -> HTMLResponse:
    """Lightweight StegShield web scanner with links to Dashboard, Demo Gallery, and Extension."""
    html = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>StegShield — Steganography Scanner</title>
  <style>
    :root {
      --bg: #0b1020;
      --panel: #131b31;
      --panel-2: #192441;
      --border: #28365d;
      --text: #e8eefc;
      --muted: #93a4c7;
      --accent: #4f8cff;
      --low: #22c55e;
      --med: #f59e0b;
      --high: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: radial-gradient(circle at top, #152349 0%, var(--bg) 55%);
      color: var(--text); min-height: 100vh;
    }
    header {
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; padding: 18px 28px; border-bottom: 1px solid var(--border);
      background: rgba(11,16,32,0.85); backdrop-filter: blur(8px);
    }
    .brand { font-weight: 800; font-size: 1.2rem; letter-spacing: -0.02em; }
    .brand span { color: var(--accent); }
    .nav { display: flex; flex-wrap: wrap; gap: 10px; }
    .btn {
      display: inline-flex; align-items: center; gap: 6px; padding: 9px 15px;
      border-radius: 10px; border: 1px solid var(--border); background: var(--panel-2);
      color: var(--text); text-decoration: none; font-size: 0.9rem; font-weight: 600;
      cursor: pointer; transition: border-color 0.15s, transform 0.1s;
    }
    .btn:hover { border-color: var(--accent); transform: translateY(-1px); }
    .btn.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
    main { max-width: 1040px; margin: 0 auto; padding: 34px 24px 60px; }
    .hero { text-align: center; margin-bottom: 26px; }
    .hero h1 { margin: 0 0 10px; font-size: 2rem; }
    .hero p { margin: 0 auto; max-width: 620px; color: var(--muted); line-height: 1.5; }
    .status-pill {
      display: inline-flex; align-items: center; gap: 6px; margin-top: 12px;
      padding: 4px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
      border: 1px solid var(--border); background: var(--panel); color: var(--muted);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--med); }
    .dot.ok { background: var(--low); }
    .dropzone {
      border: 2px dashed var(--border); border-radius: 16px; background: var(--panel);
      padding: 36px 24px; text-align: center; transition: border-color 0.15s, background 0.15s;
    }
    .dropzone.drag { border-color: var(--accent); background: #162244; }
    .actions { display: flex; flex-wrap: wrap; justify-content: center; gap: 10px; margin-top: 18px; }
    .results {
      margin-top: 26px; background: var(--panel); border: 1px solid var(--border);
      border-radius: 16px; padding: 22px; display: none;
    }
    .results.visible { display: block; }
    .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px; margin: 16px 0;
    }
    .kpi {
      background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px;
    }
    .kpi .label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi .val { font-size: 1.35rem; font-weight: 700; margin-top: 4px; }
    .val.Low { color: #86efac; }
    .val.Medium { color: #fcd34d; }
    .val.High { color: #fca5a5; }
    .maps { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-top: 16px; }
    .maps img { width: 100%; border-radius: 10px; border: 1px solid var(--border); background: #070b16; }
    pre {
      background: #070b16; border: 1px solid var(--border); border-radius: 10px;
      padding: 12px; overflow-x: auto; font-size: 0.8rem; color: #cbd5f5;
    }
    .error {
      margin-top: 14px; padding: 12px 14px; border-radius: 10px;
      background: rgba(239,68,68,0.16); border: 1px solid rgba(239,68,68,0.45);
      color: #fecaca; display: none;
    }
    .error.visible { display: block; }
  </style>
</head>
<body>
  <header>
    <div class="brand">Steg<span>Shield</span></div>
    <nav class="nav">
      <a class="btn" href="/dashboard">Open Dashboard</a>
      <a class="btn" href="/demo">Open Demo Gallery</a>
      <a class="btn" href="/extension.zip">Download Chrome Extension</a>
    </nav>
  </header>

  <main>
    <section class="hero">
      <h1>Image Steganography Scanner</h1>
      <p>
        Upload any image (&ge; 256&times;256) for ensemble neural + residual forensics,
        suspicion heatmaps, payload preview inspection, and calibrated risk triage.
      </p>
      <div class="status-pill"><span id="healthDot" class="dot"></span><span id="healthText">Checking API health...</span></div>
      <div class="actions">
        <a class="btn" href="/dashboard">Open Dashboard</a>
        <a class="btn" href="/demo">Open Demo Gallery</a>
        <a class="btn" href="/extension.zip">Download Chrome Extension</a>
      </div>
    </section>

    <section id="dropzone" class="dropzone">
      <div style="font-size:1.05rem;font-weight:600;margin-bottom:6px;">Drop an image here or select a file</div>
      <div style="font-size:0.86rem;color:var(--muted);margin-bottom:16px;">PNG, JPEG, or PGM &middot; Minimum 256&times;256 pixels</div>
      <input id="fileInput" type="file" accept="image/*" hidden />
      <button id="chooseBtn" class="btn primary" type="button">Choose Image &amp; Scan</button>
      <div id="errorBox" class="error"></div>
    </section>

    <section id="results" class="results">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <h2 style="margin:0;">Scan Report</h2>
        <span id="scanIdLabel" style="font-size:0.82rem;color:var(--muted);"></span>
      </div>
      <div class="kpi-grid">
        <div class="kpi"><div class="label">Risk Score</div><div id="kScore" class="val">—</div></div>
        <div class="kpi"><div class="label">Risk Level</div><div id="kLevel" class="val">—</div></div>
        <div class="kpi"><div class="label">Predicted Family</div><div id="kFamily" class="val" style="font-size:1.1rem;">—</div></div>
        <div class="kpi"><div class="label">Raw Stego Prob</div><div id="kRaw" class="val" style="font-size:1.1rem;">—</div></div>
      </div>

      <div id="maps" class="maps"></div>

      <h3 style="margin:18px 0 6px;font-size:0.95rem;">Extractor Recommendation</h3>
      <pre id="recOut"></pre>

      <h3 style="margin:14px 0 6px;font-size:0.95rem;">Payload Preview</h3>
      <pre id="payloadOut"></pre>

      <h3 style="margin:14px 0 6px;font-size:0.95rem;">Forensic Metrics &amp; Class Probabilities</h3>
      <pre id="metaOut"></pre>
    </section>
  </main>

  <script>
    const healthDot = document.getElementById("healthDot");
    const healthText = document.getElementById("healthText");
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const chooseBtn = document.getElementById("chooseBtn");
    const errorBox = document.getElementById("errorBox");
    const results = document.getElementById("results");

    async function loadHealth() {
      try {
        const res = await fetch("/health");
        const h = await res.json();
        if (h.model_loaded) {
          healthDot.classList.add("ok");
          healthText.textContent = `Ready · ${h.backbone} (${h.device})` +
            (h.residual_ml_loaded ? " + Residual ML" : "");
        } else {
          healthText.textContent = "Degraded · Model checkpoint not loaded";
        }
      } catch {
        healthText.textContent = "Unable to reach /health";
      }
    }

    function showError(msg) {
      errorBox.textContent = msg;
      errorBox.classList.add("visible");
    }

    function clearError() {
      errorBox.textContent = "";
      errorBox.classList.remove("visible");
    }

    async function scanFile(file) {
      clearError();
      chooseBtn.disabled = true;
      chooseBtn.textContent = "Scanning...";
      try {
        const form = new FormData();
        form.append("file", file);
        form.append("source_type", "upload");
        const resp = await fetch("/analyze", { method: "POST", body: form });
        const data = await resp.json();
        if (!resp.ok) {
          throw new Error(data.detail || `HTTP ${resp.status}`);
        }
        renderReport(data);
      } catch (err) {
        showError(err.message || String(err));
      } finally {
        chooseBtn.disabled = false;
        chooseBtn.textContent = "Choose Image & Scan";
      }
    }

    function renderReport(data) {
      results.classList.add("visible");
      document.getElementById("scanIdLabel").textContent = `Scan ID: ${data.scan_id} · SHA-256: ${(data.sha256 || "").slice(0, 16)}…`;

      const scoreEl = document.getElementById("kScore");
      scoreEl.textContent = `${data.risk_score} / 100`;
      scoreEl.className = `val ${data.risk_level}`;

      const levelEl = document.getElementById("kLevel");
      levelEl.textContent = data.risk_level;
      levelEl.className = `val ${data.risk_level}`;

      document.getElementById("kFamily").textContent = data.predicted_family;
      const rawProb = data.tile_analysis && data.tile_analysis.raw_stego_prob;
      document.getElementById("kRaw").textContent = typeof rawProb === "number" ? rawProb.toFixed(4) : "n/a";

      const mapsEl = document.getElementById("maps");
      mapsEl.innerHTML = "";
      if (data.heatmap_base64) {
        mapsEl.innerHTML += `<div><div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Suspicion Heatmap</div><img src="data:image/png;base64,${data.heatmap_base64}" /></div>`;
      }
      if (data.residual_map_base64) {
        mapsEl.innerHTML += `<div><div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Residual Map</div><img src="data:image/png;base64,${data.residual_map_base64}" /></div>`;
      }

      document.getElementById("recOut").textContent = JSON.stringify(data.extractor_recommendation, null, 2);
      document.getElementById("payloadOut").textContent = JSON.stringify(data.payload_preview, null, 2);
      document.getElementById("metaOut").textContent = JSON.stringify({
        class_probs: data.class_probs,
        tile_analysis: data.tile_analysis,
        forensic_metrics: data.forensic_metrics,
      }, null, 2);
      results.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    chooseBtn.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        scanFile(fileInput.files[0]);
      }
      fileInput.value = "";
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("drag");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("drag");
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
        scanFile(e.dataTransfer.files[0]);
      }
    });

    loadHealth();
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html)

@app.get("/demo/gallery")
async def get_demo_gallery() -> dict[str, Any]:
    samples = _load_demo_samples()
    items = [
        {
            "index": i,
            "url": f"/demo/image/{i}",
            "class_name": s.get("class_name", ""),
            "label": s.get("class_id", s.get("label", 0)),
            "source_dataset": s.get("source_dataset", ""),
            "filename": s.get("filename") or Path(str(s.get("path", s.get("image_path", "")))).name,
        }
        for i, s in enumerate(samples)
    ]
    return {"count": len(items), "images": items, "samples": items}

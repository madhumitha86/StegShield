"""Tile-based scoring, batched Grad-CAM, and KV-residual suspicion heatmaps for StegShield.

Key design guarantees:
1. Full-resolution fidelity: input images are validated for H >= 256 and W >= 256 and
   are NEVER resized or cropped prior to tile extraction or scoring.
2. Adaptive tiling: edge-aligned 100% coverage up to ``max_tiles`` (e.g., 512x512 -> 4
   tiles), falling back to an evenly spaced, corner-preserving grid above ``max_tiles``.
3. Hybrid detection: batched EfficientNet-B2 (batch size 8) fused with per-tile 30-dim
   KV residual ML features via ``0.35 * cnn + 0.65 * ml`` when ``residual_bundle`` is
   supplied (otherwise CNN-only).
4. Calibrated visual explainability: batched Grad-CAM on ``model.get_gradcam_target_layer()``
   scaled per tile by ``fused_probs[t]``, max-stitched into the full ``(H, W)`` canvas,
   normalized with a 0.50 floor (so clean images stay cool blue/green), fused via
   ``0.60 * stitched_cam + 0.40 * full_image_kv_energy_map``, and JET-blended onto
   ``full_rgb``. Only final display PNGs are downscaled when ``max(H, W) > max_display_side``.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import inspect
import io
import math
import os
import pickle
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import config as _project_config
except ImportError:  # pragma: no cover - allows standalone import/testing
    _project_config = None

try:
    from models import dataset as _dataset_module
except ImportError:  # pragma: no cover - allows standalone import/testing
    _dataset_module = None

try:
    from forensics.stats import extract_kv_residual_features as _extract_kv_residual_features
except ImportError:  # pragma: no cover - allows standalone import/testing
    _extract_kv_residual_features = None

try:
    from forensics.stats import KV_KERNEL as _FORENSICS_KV_KERNEL
except ImportError:  # pragma: no cover - fallback to canonical 5x5 SRM KV kernel
    _FORENSICS_KV_KERNEL = None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TILE_SIZE: int = int(getattr(_project_config, "TILE_SIZE", 256))
DEFAULT_MAX_TILES: int = 16
DEFAULT_MAX_DISPLAY_SIDE: int = 1024
DEFAULT_BATCH_SIZE: int = 8

CNN_FUSION_WEIGHT: float = 0.35
RESIDUAL_ML_FUSION_WEIGHT: float = 0.65

CAM_FUSION_WEIGHT: float = 0.60
KV_ENERGY_FUSION_WEIGHT: float = 0.40
CAM_NORMALIZATION_FLOOR: float = 0.50

DEFAULT_STEGO_THRESHOLD: float = float(getattr(_project_config, "STEGO_THRESHOLD", 0.50))
DEFAULT_OVERLAY_ALPHA: float = 0.45
DEFAULT_KV_SMOOTH_KERNEL: int = 15

DEFAULT_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

# Canonical 5x5 SRM KV high-pass steganalysis residual kernel (Qian et al. / Fridrich)
DEFAULT_KV_KERNEL: np.ndarray = (
    np.array(
        [
            [-1.0, 2.0, -2.0, 2.0, -1.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-2.0, 8.0, -12.0, 8.0, -2.0],
            [2.0, -6.0, 8.0, -6.0, 2.0],
            [-1.0, 2.0, -2.0, 2.0, -1.0],
        ],
        dtype=np.float32,
    )
    / 12.0
)

_CLEAN_LABEL_TOKENS = frozenset({"clean", "cover", "benign", "normal", "none", "no_stego"})

ImageInput = Union[
    str,
    os.PathLike,
    bytes,
    bytearray,
    memoryview,
    io.IOBase,
    Image.Image,
    np.ndarray,
]
TileBox = tuple[int, int, int, int]  # (x1, y1, x2, y2)


# ---------------------------------------------------------------------------
# Image Loading & Display Encoding Helpers
# ---------------------------------------------------------------------------


def _load_full_rgb(image: ImageInput, min_size: int = 256) -> np.ndarray:
    """Load an image as a native-resolution RGB ``uint8`` NumPy array ``(H, W, 3)``.

    Validates ``H >= min_size`` and ``W >= min_size`` (256 by default) and NEVER
    resizes or crops the image before scoring.

    Args:
        image: File path, data URL, raw image bytes, file-like object, PIL Image,
            or NumPy array.
        min_size: Minimum required height and width in pixels (default 256).

    Returns:
        Contiguous ``np.ndarray`` of shape ``(H, W, 3)`` and dtype ``np.uint8``.

    Raises:
        TypeError: If ``image`` is not a supported image type.
        ValueError: If image channels are invalid or ``H < min_size`` or ``W < min_size``.
    """
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    elif isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.shape[2] != 3:
                raise ValueError(
                    f"Unsupported channel count {arr.shape[2]} for array of shape {arr.shape}; "
                    "expected HxW, HxWx1, HxWx3, or HxWx4."
                )
        else:
            raise ValueError(f"Unsupported image array ndim={arr.ndim}; expected 2D or 3D HWC array.")

        if arr.dtype == np.uint8:
            rgb = np.ascontiguousarray(arr.copy())
        elif np.issubdtype(arr.dtype, np.floating):
            arr_clean = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            if arr_clean.size > 0 and float(arr_clean.min()) >= 0.0 and float(arr_clean.max()) <= 1.0:
                rgb = np.clip(np.round(arr_clean * 255.0), 0.0, 255.0).astype(np.uint8)
            else:
                rgb = np.clip(np.round(arr_clean), 0.0, 255.0).astype(np.uint8)
            rgb = np.ascontiguousarray(rgb)
        else:
            rgb = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    elif isinstance(image, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(image))) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    elif isinstance(image, str):
        if image.startswith("data:image") and "," in image:
            _, b64_payload = image.split(",", 1)
            raw_bytes = base64.b64decode(b64_payload)
            with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
        else:
            with Image.open(image) as pil_img:
                rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    elif isinstance(image, os.PathLike):
        with Image.open(image) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    elif hasattr(image, "read"):
        raw_bytes = image.read()
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"), dtype=np.uint8).copy()
    else:
        raise TypeError(
            f"Unsupported image type {type(image).__name__}; expected path, bytes, "
            "file-like object, PIL.Image.Image, or numpy.ndarray."
        )

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image of shape (H, W, 3), got {rgb.shape}.")

    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    if height < min_size or width < min_size:
        raise ValueError(
            f"Image dimensions ({width}x{height}) are smaller than the minimum required "
            f"{min_size}x{min_size}. StegShield never resizes or crops images before scoring."
        )

    return np.ascontiguousarray(rgb)


def _downscale_for_display(rgb: np.ndarray, max_display_side: Optional[int]) -> np.ndarray:
    """Downscale an RGB visualization image ONLY when ``max(H, W) > max_display_side``."""
    if max_display_side is None or max_display_side <= 0:
        return rgb
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    longest = max(height, width)
    if longest <= max_display_side:
        return rgb

    scale = max_display_side / float(longest)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resample = getattr(Image, "Resampling", Image).LANCZOS
    resized = Image.fromarray(rgb, mode="RGB").resize((new_w, new_h), resample=resample)
    return np.asarray(resized, dtype=np.uint8)


def _encode_png_data_url(
    rgb: np.ndarray,
    max_display_side: Optional[int] = DEFAULT_MAX_DISPLAY_SIDE,
) -> str:
    """Encode an RGB uint8 image as a base64 PNG data URL, downscaling only if oversized."""
    display_rgb = _downscale_for_display(rgb, max_display_side)
    buffer = io.BytesIO()
    Image.fromarray(display_rgb, mode="RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# ---------------------------------------------------------------------------
# Adaptive Tile Grid Computation
# ---------------------------------------------------------------------------


def _evenly_spaced_positions(length: int, tile_size: int, count: int) -> list[int]:
    """Compute ``count`` edge-aligned start coordinates along one image axis.

    Guarantees ``positions[0] == 0`` and ``positions[-1] == length - tile_size`` for all
    ``count >= 2``. When ``count == ceil(length / tile_size)``, consecutive positions
    differ by at most ``tile_size``, giving exact 100% axis coverage.
    """
    if count <= 1:
        return [max(0, (length - tile_size) // 2)]

    span = length - tile_size
    positions: list[int] = []
    for idx in range(count):
        if idx == 0:
            pos = 0
        elif idx == count - 1:
            pos = span
        else:
            pos = int(math.floor(idx * span / float(count - 1) + 0.5))
        positions.append(pos)
    return positions


def compute_tile_grid(
    height: int,
    width: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    max_tiles: int = DEFAULT_MAX_TILES,
) -> tuple[list[TileBox], bool]:
    """Compute tile bounding boxes ``(x1, y1, x2, y2)`` and a ``full_coverage`` flag.

    - Up to ``max_tiles``: builds an edge-aligned grid with 100% pixel coverage
      (e.g., ``512x512`` with ``tile_size=256`` -> 4 non-overlapping tiles).
    - Above ``max_tiles``: selects an aspect-aware ``(rows, cols)`` grid with
      ``rows * cols <= max_tiles`` that is evenly spaced and preserves all four
      image corners (when ``max_tiles >= 4`` and both axes exceed ``tile_size``).

    Args:
        height: Native image height in pixels (must be ``>= tile_size``).
        width: Native image width in pixels (must be ``>= tile_size``).
        tile_size: Square tile side length in pixels (default 256).
        max_tiles: Maximum number of tiles to scan (default 16).

    Returns:
        ``(boxes, full_coverage)`` where ``boxes`` is a row-major list of
        ``(x1, y1, x2, y2)`` tuples and ``full_coverage`` indicates whether every
        pixel of the ``(height, width)`` image is covered by at least one tile.
    """
    height = int(height)
    width = int(width)
    tile_size = int(tile_size)
    max_tiles = int(max_tiles)

    if tile_size <= 0:
        raise ValueError(f"tile_size must be positive, got {tile_size}.")
    if max_tiles <= 0:
        raise ValueError(f"max_tiles must be positive, got {max_tiles}.")
    if height < tile_size or width < tile_size:
        raise ValueError(
            f"Image dimensions ({width}x{height}) must be at least {tile_size}x{tile_size}."
        )

    min_rows = math.ceil(height / float(tile_size))
    min_cols = math.ceil(width / float(tile_size))

    if min_rows * min_cols <= max_tiles:
        grid_rows = min_rows
        grid_cols = min_cols
        full_coverage = True
    else:
        full_coverage = False
        preserve_rows = min_rows >= 2 and (min_cols == 1 or max_tiles >= 4)
        preserve_cols = min_cols >= 2 and (min_rows == 1 or max_tiles >= 4)

        r_min = 2 if preserve_rows else 1
        c_min = 2 if preserve_cols else 1
        r_max = min(min_rows, max_tiles)

        best_grid: Optional[tuple[int, int]] = None
        best_key: Optional[tuple[float, int, float]] = None

        for rows in range(r_min, r_max + 1):
            c_max = min(min_cols, max_tiles // rows)
            if c_max < c_min:
                continue
            y_step = (
                (height - tile_size) / float(rows - 1)
                if rows > 1
                else float(height - tile_size)
            )
            for cols in range(c_min, c_max + 1):
                x_step = (
                    (width - tile_size) / float(cols - 1)
                    if cols > 1
                    else float(width - tile_size)
                )
                # Minimize worst-case stride across both axes, then maximize tile usage,
                # then keep horizontal/vertical sampling strides balanced.
                score_key = (max(x_step, y_step), -(rows * cols), abs(x_step - y_step))
                if best_key is None or score_key < best_key:
                    best_key = score_key
                    best_grid = (rows, cols)

        if best_grid is None:
            # Degenerate fallback (e.g. max_tiles < 4 on a large 2D image)
            grid_rows = min(min_rows, max_tiles) if height >= width else 1
            grid_cols = min(min_cols, max(1, max_tiles // grid_rows))
        else:
            grid_rows, grid_cols = best_grid

    y_starts = _evenly_spaced_positions(height, tile_size, grid_rows)
    x_starts = _evenly_spaced_positions(width, tile_size, grid_cols)

    boxes: list[TileBox] = [
        (x1, y1, x1 + tile_size, y1 + tile_size)
        for y1 in y_starts
        for x1 in x_starts
    ]

    return boxes, full_coverage


# ---------------------------------------------------------------------------
# Model, Transform, Class Taxonomy & Recommendation Helpers
# ---------------------------------------------------------------------------


def _normalize_model_and_image(
    model: Any,
    image: Any,
) -> tuple[nn.Module, ImageInput]:
    """Ensure ``(model, image)`` ordering even if a caller passes ``(image, model)``."""
    if isinstance(image, nn.Module) and not isinstance(model, nn.Module):
        return image, model
    if not isinstance(model, nn.Module):
        raise TypeError(
            f"Expected a torch.nn.Module for model, got {type(model).__name__}."
        )
    return model, image


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DataParallel / DistributedDataParallel wrappers when present."""
    return model.module if hasattr(model, "module") and isinstance(model.module, nn.Module) else model


def _resolve_device(
    model: nn.Module,
    device: Optional[Union[str, torch.device]],
) -> torch.device:
    """Resolve target torch.device from explicit argument, model parameters, or config."""
    if device is not None:
        return torch.device(device)
    param = next(model.parameters(), None)
    if param is not None:
        return param.device
    buf = next(model.buffers(), None)
    if buf is not None:
        return buf.device
    cfg_device = getattr(_project_config, "DEVICE", None)
    if cfg_device is not None:
        return torch.device(cfg_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_logits(model_output: Any) -> torch.Tensor:
    """Extract the logits tensor from common PyTorch model return structures."""
    if isinstance(model_output, torch.Tensor):
        return model_output
    if isinstance(model_output, dict):
        for key in ("class_logits", "logits", "output", "out", "pred", "binary_logit"):
            if key in model_output and isinstance(model_output[key], torch.Tensor):
                return model_output[key]
    if isinstance(model_output, (tuple, list)) and len(model_output) > 0:
        if isinstance(model_output[0], torch.Tensor):
            return model_output[0]
    raise TypeError(
        f"Expected model forward output to be a torch.Tensor (or dict/tuple containing logits), "
        f"got {type(model_output).__name__}."
    )


def _logits_to_class_probs(logits: torch.Tensor) -> np.ndarray:
    """Convert raw model logits into ``(B, C)`` float64 class probabilities."""
    with torch.no_grad():
        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            stego_p = torch.sigmoid(logits.reshape(-1)).double()
            probs = torch.stack([1.0 - stego_p, stego_p], dim=1)
        elif logits.ndim == 2:
            probs = torch.softmax(logits.double(), dim=1)
        else:
            raise ValueError(f"Expected 1D or 2D logits tensor, got shape {tuple(logits.shape)}.")
    return probs.detach().cpu().numpy()


def _resolve_class_names(num_classes: int) -> list[str]:
    """Resolve human-readable class names from ``config.py`` or ``models/dataset.py``."""
    candidates = [
        getattr(_project_config, "CLASS_NAMES", None),
        getattr(_project_config, "ID_TO_CLASS", None),
        getattr(_project_config, "IDX_TO_CLASS", None),
        getattr(_project_config, "LABELS", None),
        getattr(_dataset_module, "CLASS_NAMES", None),
        getattr(_dataset_module, "ID_TO_CLASS", None),
    ]
    for raw in candidates:
        if isinstance(raw, dict) and len(raw) >= num_classes:
            return [str(raw.get(i, raw.get(str(i), f"Class_{i}"))) for i in range(num_classes)]
        if isinstance(raw, (list, tuple)) and len(raw) >= num_classes:
            return [str(raw[i]) for i in range(num_classes)]

    if num_classes == 2:
        return ["Clean", "Stego"]
    defaults = ["Clean", "LSB", "PVD", "DCT", "Metadata"]
    if num_classes <= len(defaults):
        return defaults[:num_classes]
    return defaults + [f"Stego_{i}" for i in range(len(defaults), num_classes)]


def _resolve_clean_class_index(class_names: Sequence[str]) -> int:
    """Identify the index of the clean/cover class (defaults to 0)."""
    explicit = getattr(_project_config, "CLEAN_CLASS_IDX", None)
    if isinstance(explicit, int) and 0 <= explicit < len(class_names):
        return explicit
    for idx, name in enumerate(class_names):
        if name.strip().lower() in _CLEAN_LABEL_TOKENS:
            return idx
    return 0


def _get_extractor_recommendation(
    predicted_class: int,
    class_name: str,
    stego_prob: float,
    clean_idx: int,
) -> str:
    """Return an actionable forensic extractor recommendation for the predicted class."""
    cfg_fn = getattr(_project_config, "get_extractor_recommendation", None)
    if callable(cfg_fn):
        try:
            return str(cfg_fn(predicted_class))
        except TypeError:
            try:
                return str(cfg_fn(class_name))
            except Exception:
                pass

    cfg_map = getattr(_project_config, "EXTRACTOR_RECOMMENDATIONS", None) or getattr(
        _project_config, "RECOMMENDED_EXTRACTORS", None
    )
    if isinstance(cfg_map, dict):
        if predicted_class in cfg_map:
            return str(cfg_map[predicted_class])
        if class_name in cfg_map:
            return str(cfg_map[class_name])
        lower_map = {str(k).strip().lower(): v for k, v in cfg_map.items()}
        if class_name.strip().lower() in lower_map:
            return str(lower_map[class_name.strip().lower()])

    lower_name = class_name.strip().lower()
    if predicted_class == clean_idx or lower_name in _CLEAN_LABEL_TOKENS:
        if stego_prob >= 0.30:
            return (
                "Borderline suspicion — optionally run LSB bit-plane and EOF/metadata "
                "inspection to confirm."
            )
        return "No extraction recommended — image appears clean."

    if "lsb" in lower_name or "spatial" in lower_name or "bit" in lower_name:
        return (
            "Run LSB spatial bit-plane extractor (1-2 LSB RGB/row-major & PRNG sweeps, "
            "zsteg / stegsolve)."
        )
    if "pvd" in lower_name:
        return "Run PVD (Pixel Value Differencing) spatial pair extractor."
    if any(tok in lower_name for tok in ("dct", "jpeg", "jpg", "jsteg", "f5", "j-uniward", "juniward", "outguess", "steghide")):
        return "Run JPEG DCT coefficient extractor (steghide / outguess / jsteg / F5 analysis)."
    if any(tok in lower_name for tok in ("eof", "append", "meta", "exif", "chunk", "overlay", "trailer")):
        return "Run EOF trailing-byte, EXIF/XMP metadata, and file-carving (binwalk / pngcheck / strings) extractor."
    return (
        "Run multi-stage forensic extractor pipeline (LSB bit-plane, DCT/steghide, "
        "and EOF/metadata carving)."
    )


def _resolve_norm_stats() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Resolve channel normalization mean/std from dataset/config or ImageNet defaults."""
    mean = None
    std = None
    for mod in (_dataset_module, _project_config):
        if mod is None:
            continue
        if mean is None:
            for attr in ("IMAGENET_MEAN", "NORM_MEAN", "MEAN"):
                val = getattr(mod, attr, None)
                if isinstance(val, (list, tuple)) and len(val) == 3:
                    mean = tuple(float(v) for v in val)
                    break
        if std is None:
            for attr in ("IMAGENET_STD", "NORM_STD", "STD"):
                val = getattr(mod, attr, None)
                if isinstance(val, (list, tuple)) and len(val) == 3:
                    std = tuple(float(v) for v in val)
                    break
    return mean or DEFAULT_IMAGENET_MEAN, std or DEFAULT_IMAGENET_STD


def _resolve_tile_transform(
    tile_size: int,
    transform: Optional[Callable[..., Any]] = None,
) -> Optional[Callable[..., Any]]:
    """Resolve the evaluation tile transform from ``models/dataset.py`` if available."""
    if transform is not None:
        return transform
    if _dataset_module is None:
        return None

    for attr in ("EVAL_TRANSFORM", "VAL_TRANSFORM", "INFERENCE_TRANSFORM"):
        candidate = getattr(_dataset_module, attr, None)
        if callable(candidate):
            return candidate

    factory_names = (
        "get_inference_transform",
        "get_inference_transforms",
        "get_eval_transform",
        "get_eval_transforms",
        "get_val_transform",
        "get_val_transforms",
        "get_transforms",
    )
    for name in factory_names:
        factory = getattr(_dataset_module, name, None)
        if not callable(factory):
            continue
        try:
            sig = inspect.signature(factory)
            kwargs: dict[str, Any] = {}
            for pname, param in sig.parameters.items():
                if pname in ("is_train", "train", "augment"):
                    kwargs[pname] = False
                elif pname in ("split", "mode"):
                    kwargs[pname] = "val"
                elif pname in ("image_size", "img_size", "tile_size"):
                    kwargs[pname] = tile_size
                elif param.default is inspect.Parameter.empty and param.kind in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    # Unknown required positional argument; skip this factory safely.
                    raise TypeError(f"Unsupported required param {pname}")
            resolved = factory(**kwargs)
            if callable(resolved):
                return resolved
        except Exception:
            continue
    return None


def _tile_to_tensor(
    tile_rgb: np.ndarray,
    tile_transform: Optional[Callable[..., Any]],
    norm_mean: tuple[float, float, float],
    norm_std: tuple[float, float, float],
) -> torch.Tensor:
    """Convert a ``(tile_size, tile_size, 3)`` RGB uint8 tile into a ``(3, H, W)`` float tensor."""
    if tile_transform is not None:
        out: Any = None
        try:
            out = tile_transform(Image.fromarray(tile_rgb, mode="RGB"))
        except (TypeError, AttributeError):
            try:
                out = tile_transform(image=tile_rgb)
            except (TypeError, AttributeError):
                out = tile_transform(tile_rgb)

        if isinstance(out, dict) and "image" in out:
            out = out["image"]

        if isinstance(out, np.ndarray):
            if out.ndim == 3 and out.shape[2] == 3:
                tensor = torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1).float()
            else:
                tensor = torch.from_numpy(np.ascontiguousarray(out)).float()
        elif isinstance(out, torch.Tensor):
            tensor = out.float()
        else:
            raise TypeError(
                f"Tile transform returned unsupported type {type(out).__name__}; expected Tensor."
            )
        return tensor

    tensor = torch.from_numpy(np.ascontiguousarray(tile_rgb)).permute(2, 0, 1).float().div_(255.0)
    mean_t = torch.tensor(norm_mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(norm_std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


# ---------------------------------------------------------------------------
# Residual ML Feature Extraction & Scoring
# ---------------------------------------------------------------------------


def _load_residual_bundle(residual_bundle: Any) -> Any:
    """Load a serialized residual ML bundle if a filesystem path was passed."""
    if isinstance(residual_bundle, (str, os.PathLike)):
        try:
            import joblib

            return joblib.load(residual_bundle)
        except Exception:
            with open(residual_bundle, "rb") as fh:
                return pickle.load(fh)
    return residual_bundle


def _extract_tile_kv_vector(
    tile_rgb: np.ndarray,
    feature_names: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Extract the 30-dim KV residual feature vector for one RGB tile."""
    if _extract_kv_residual_features is None:
        raise ImportError(
            "forensics.stats.extract_kv_residual_features could not be imported, "
            "but residual_bundle was provided."
        )

    try:
        raw = _extract_kv_residual_features(tile_rgb)
    except (TypeError, AttributeError):
        raw = _extract_kv_residual_features(Image.fromarray(tile_rgb, mode="RGB"))

    if isinstance(raw, dict):
        if "features" in raw:
            vec = np.asarray(raw["features"], dtype=np.float64).reshape(-1)
        elif "vector" in raw:
            vec = np.asarray(raw["vector"], dtype=np.float64).reshape(-1)
        elif feature_names is not None:
            vec = np.asarray([raw[name] for name in feature_names], dtype=np.float64).reshape(-1)
        else:
            vec = np.asarray(list(raw.values()), dtype=np.float64).reshape(-1)
    else:
        vec = np.asarray(raw, dtype=np.float64).reshape(-1)

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _find_ml_clean_index(classes: Optional[Sequence[Any]]) -> int:
    """Identify the clean/cover class column index for a residual ML classifier."""
    if classes is None:
        return 0
    for idx, cls in enumerate(classes):
        if isinstance(cls, (bool, np.bool_)):
            if not bool(cls):
                return idx
        elif isinstance(cls, (int, np.integer)):
            if int(cls) == 0:
                return idx
        elif isinstance(cls, str) and cls.strip().lower() in _CLEAN_LABEL_TOKENS:
            return idx
    return 0


def _score_residual_bundle(
    tiles_rgb: Sequence[np.ndarray],
    residual_bundle: Any,
) -> np.ndarray:
    """Compute per-tile residual ML stego probabilities in ``[0, 1]``."""
    bundle = _load_residual_bundle(residual_bundle)

    clf = None
    imputer = None
    scaler = None
    selector = None
    feature_names: Optional[Sequence[str]] = None
    feature_indices = None
    explicit_classes = None

    if isinstance(bundle, dict):
        for key in ("model", "classifier", "estimator", "pipeline", "clf"):
            if bundle.get(key) is not None:
                clf = bundle[key]
                break
        imputer = bundle.get("imputer")
        scaler = bundle.get("scaler") or bundle.get("preprocessor")
        selector = bundle.get("selector")
        feature_names = bundle.get("feature_names")
        feature_indices = bundle.get("feature_indices")
        explicit_classes = bundle.get("classes") or bundle.get("class_names")
    elif isinstance(bundle, (tuple, list)) and len(bundle) == 2:
        first, second = bundle
        if hasattr(first, "predict_proba") or hasattr(first, "predict"):
            clf, scaler = first, second
        else:
            scaler, clf = first, second
    else:
        clf = bundle

    if clf is None:
        raise ValueError(
            "residual_bundle must be a fitted estimator/Pipeline or a dict containing "
            "a 'model'/'classifier'/'pipeline'/'clf' entry."
        )

    rows = [_extract_tile_kv_vector(tile, feature_names=feature_names) for tile in tiles_rgb]
    X = np.vstack(rows).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    if feature_indices is not None:
        X = X[:, feature_indices]

    # Avoid double-applying preprocessors if clf is an sklearn Pipeline containing them.
    pipeline_steps = (
        tuple(clf.named_steps.values()) if hasattr(clf, "named_steps") else ()
    )
    if imputer is not None and imputer not in pipeline_steps and hasattr(imputer, "transform"):
        X = imputer.transform(X)
    if scaler is not None and scaler not in pipeline_steps and hasattr(scaler, "transform"):
        X = scaler.transform(X)
    if selector is not None and selector not in pipeline_steps and hasattr(selector, "transform"):
        X = selector.transform(X)

    classes = getattr(clf, "classes_", explicit_classes)

    if hasattr(clf, "predict_proba"):
        proba = np.asarray(clf.predict_proba(X), dtype=np.float64)
        if proba.ndim == 1:
            ml_probs = proba
        elif proba.shape[1] == 1:
            clean_idx = _find_ml_clean_index(classes)
            only_is_clean = classes is not None and clean_idx == 0 and (
                (isinstance(classes[0], (int, np.integer, bool, np.bool_)) and int(classes[0]) == 0)
                or (isinstance(classes[0], str) and classes[0].strip().lower() in _CLEAN_LABEL_TOKENS)
            )
            ml_probs = np.zeros(proba.shape[0], dtype=np.float64) if only_is_clean else proba[:, 0]
        else:
            clean_idx = _find_ml_clean_index(classes)
            ml_probs = 1.0 - proba[:, clean_idx]
    elif hasattr(clf, "decision_function"):
        scores = np.asarray(clf.decision_function(X), dtype=np.float64)
        if scores.ndim == 1:
            ml_probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -50.0, 50.0)))
        else:
            shifted = scores - np.max(scores, axis=1, keepdims=True)
            exp_scores = np.exp(shifted)
            softmax_probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            clean_idx = _find_ml_clean_index(classes)
            ml_probs = 1.0 - softmax_probs[:, clean_idx]
    elif hasattr(clf, "predict"):
        preds = np.asarray(clf.predict(X))
        ml_probs = np.array(
            [
                0.0
                if (
                    (isinstance(p, (int, np.integer, bool, np.bool_)) and int(p) == 0)
                    or (isinstance(p, str) and p.strip().lower() in _CLEAN_LABEL_TOKENS)
                )
                else 1.0
                for p in preds
            ],
            dtype=np.float64,
        )
    else:
        raise TypeError(
            f"Unsupported residual classifier {type(clf).__name__}: expected predict_proba, "
            "decision_function, or predict."
        )

    return np.clip(np.asarray(ml_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Full-Image KV Residual Map & Colormap Rendering
# ---------------------------------------------------------------------------


def _get_kv_kernel() -> np.ndarray:
    """Return the 5x5 KV high-pass residual kernel as float32."""
    if _FORENSICS_KV_KERNEL is not None:
        kernel = np.asarray(_FORENSICS_KV_KERNEL, dtype=np.float32)
        if kernel.ndim == 2 and kernel.shape[0] % 2 == 1 and kernel.shape[1] % 2 == 1:
            max_abs = float(np.max(np.abs(kernel)))
            if max_abs > 1.0:
                kernel = kernel / max_abs
            return kernel
    return DEFAULT_KV_KERNEL


@lru_cache(maxsize=1)
def _build_jet_lut() -> np.ndarray:
    """Build a 256x3 uint8 RGB JET colormap lookup table matching OpenCV/MATLAB JET."""
    v = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    r = np.clip(np.minimum(4.0 * v - 1.5, -4.0 * v + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(4.0 * v - 0.5, -4.0 * v + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(4.0 * v + 0.5, -4.0 * v + 2.5), 0.0, 1.0)
    lut = np.stack([r, g, b], axis=-1)
    return np.clip(np.round(lut * 255.0), 0.0, 255.0).astype(np.uint8)


@lru_cache(maxsize=1)
def _build_inferno_lut() -> np.ndarray:
    """Build a 256x3 uint8 RGB Inferno lookup table for forensic residual visualization."""
    stops = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    colors = np.array(
        [
            [0, 0, 4],
            [27, 12, 65],
            [74, 12, 107],
            [120, 28, 109],
            [165, 44, 96],
            [207, 68, 70],
            [237, 105, 37],
            [251, 155, 6],
            [252, 255, 164],
        ],
        dtype=np.float32,
    )
    grid = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.stack(
        [np.interp(grid, stops, colors[:, ch]) for ch in range(3)],
        axis=-1,
    )
    return np.clip(np.round(lut), 0.0, 255.0).astype(np.uint8)


def _apply_colormap(values_01: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Map a ``(H, W)`` float array in ``[0, 1]`` to an ``(H, W, 3)`` uint8 RGB image."""
    indices = np.clip(np.round(np.clip(values_01, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    return lut[indices]


def _robust_normalize_01(arr: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    """Normalize a non-negative 2D map to ``[0, 1]`` using a high percentile with max fallback."""
    arr_f = np.asarray(arr, dtype=np.float32)
    scale = float(np.percentile(arr_f, percentile))
    if scale <= 1e-6:
        scale = float(arr_f.max())
    if scale <= 1e-6:
        return np.zeros_like(arr_f, dtype=np.float32)
    return np.clip(arr_f / scale, 0.0, 1.0).astype(np.float32)


def _compute_full_image_kv_maps(
    full_rgb: np.ndarray,
    smooth_kernel: int = DEFAULT_KV_SMOOTH_KERNEL,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the full-resolution KV residual energy map and forensic visualization.

    Uses reflect-padded depthwise 2D convolution on CPU float32 to avoid border
    artifacts and prevent GPU OOM on high-resolution images.

    Returns:
        ``(kv_energy_map_01, residual_vis_rgb)`` where ``kv_energy_map_01`` has shape
        ``(H, W)`` in ``[0, 1]`` and ``residual_vis_rgb`` has shape ``(H, W, 3)`` uint8.
    """
    kernel_np = _get_kv_kernel()
    kh, kw = kernel_np.shape
    pad_h = kh // 2
    pad_w = kw // 2

    with torch.no_grad():
        img_t = (
            torch.from_numpy(np.ascontiguousarray(full_rgb))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
        )
        weight_t = (
            torch.from_numpy(np.ascontiguousarray(kernel_np))
            .view(1, 1, kh, kw)
            .repeat(3, 1, 1, 1)
        )
        padded = F.pad(img_t, (pad_w, pad_w, pad_h, pad_h), mode="reflect")
        residual = F.conv2d(padded, weight_t, groups=3)  # (1, 3, H, W)
        raw_mag_t = residual.abs().mean(dim=1, keepdim=True)  # (1, 1, H, W)

        # Smooth local KV residual energy for regional fusion with Grad-CAM
        k = max(1, int(smooth_kernel))
        if k % 2 == 0:
            k += 1
        if k > 1:
            sp = k // 2
            smooth_t = F.avg_pool2d(
                F.pad(raw_mag_t, (sp, sp, sp, sp), mode="reflect"),
                kernel_size=k,
                stride=1,
            )
        else:
            smooth_t = raw_mag_t

        raw_mag = raw_mag_t[0, 0].cpu().numpy()
        smooth_energy = smooth_t[0, 0].cpu().numpy()

    kv_energy_map_01 = _robust_normalize_01(smooth_energy, percentile=99.0)
    raw_residual_01 = _robust_normalize_01(raw_mag, percentile=99.0)
    residual_vis_rgb = _apply_colormap(raw_residual_01, _build_inferno_lut())
    return kv_energy_map_01, residual_vis_rgb


def _blend_jet_overlay(
    full_rgb: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = DEFAULT_OVERLAY_ALPHA,
) -> np.ndarray:
    """Blend a JET-colormapped ``[0, 1]`` heatmap onto ``full_rgb``."""
    alpha_clamped = float(np.clip(alpha, 0.0, 1.0))
    jet_rgb = _apply_colormap(heatmap_01, _build_jet_lut())
    blended = (
        (1.0 - alpha_clamped) * full_rgb.astype(np.float32)
        + alpha_clamped * jet_rgb.astype(np.float32)
    )
    return np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Batched EfficientNet-B2 Scoring & Batched Grad-CAM Engine
# ---------------------------------------------------------------------------


def _run_batched_cnn(
    model: nn.Module,
    tile_tensors: Sequence[torch.Tensor],
    device: torch.device,
    batch_size: int = DEFAULT_BATCH_SIZE,
    compute_gradcam: bool = False,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> tuple[np.ndarray, Optional[list[np.ndarray]]]:
    """Run batched EfficientNet-B2 inference and optional batched Grad-CAM.

    When ``compute_gradcam=True``, targets ``model.get_gradcam_target_layer()`` using
    a forward hook + tensor-level gradient hook (safe with inplace SiLU/ReLU layers
    in EfficientNet-B2) and returns per-tile ``[0, 1]`` CAM arrays of shape
    ``(tile_size, tile_size)``.
    """
    if len(tile_tensors) == 0:
        raise ValueError("tile_tensors must contain at least one tile.")
    batch_size = max(1, int(batch_size))

    base_model = _unwrap_model(model)
    first_param = next(base_model.parameters(), None)
    input_dtype = (
        first_param.dtype
        if (first_param is not None and first_param.is_floating_point())
        else torch.float32
    )
    was_training = model.training
    model.eval()

    all_probs: list[np.ndarray] = []
    all_cams: Optional[list[np.ndarray]] = [] if compute_gradcam else None

    if not compute_gradcam:
        try:
            with torch.no_grad():
                for start in range(0, len(tile_tensors), batch_size):
                    batch = torch.stack(tile_tensors[start : start + batch_size], dim=0).to(
                        device=device, dtype=input_dtype
                    )
                    logits = _extract_logits(model(batch))
                    all_probs.append(_logits_to_class_probs(logits))
        finally:
            if was_training:
                model.train()
        return np.vstack(all_probs), None

    # Grad-CAM mode
    if not hasattr(base_model, "get_gradcam_target_layer") or not callable(
        base_model.get_gradcam_target_layer
    ):
        if was_training:
            model.train()
        raise AttributeError(
            f"{type(base_model).__name__} must implement get_gradcam_target_layer() "
            "for Grad-CAM heatmap generation."
        )

    target_layer = base_model.get_gradcam_target_layer()
    captured: dict[str, Optional[torch.Tensor]] = {"activations": None, "gradients": None}

    def _forward_hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
        act = output[0] if isinstance(output, (tuple, list)) else output
        if not isinstance(act, torch.Tensor):
            raise TypeError(
                f"Grad-CAM target layer returned {type(act).__name__}, expected torch.Tensor."
            )
        captured["activations"] = act.detach().clone()
        if act.requires_grad:
            def _grad_hook(grad: torch.Tensor) -> None:
                captured["gradients"] = grad.detach()

            act.register_hook(_grad_hook)

    # If the caller froze all model weights AND the model uses a no_grad front-end
    # (e.g., fixed SRM layer), temporarily enable grad on parameters so activations
    # at target_layer remain connected to autograd; restore exact flags in finally.
    saved_param_grads: list[tuple[nn.Parameter, bool]] = []
    if not any(p.requires_grad for p in base_model.parameters()):
        for param in base_model.parameters():
            saved_param_grads.append((param, param.requires_grad))
            param.requires_grad_(True)

    hook_handle = target_layer.register_forward_hook(_forward_hook)
    try:
        with torch.enable_grad():
            for start in range(0, len(tile_tensors), batch_size):
                captured["activations"] = None
                captured["gradients"] = None

                batch = (
                    torch.stack(tile_tensors[start : start + batch_size], dim=0)
                    .to(device=device, dtype=input_dtype)
                    .detach()
                    .requires_grad_(True)
                )
                model.zero_grad(set_to_none=True)

                logits = _extract_logits(model(batch))
                batch_probs = _logits_to_class_probs(logits)
                all_probs.append(batch_probs)

                # Differentiate each tile's strongest stego logit in one batched backward pass.
                if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
                    target_scores = logits.reshape(-1)
                else:
                    num_classes = int(logits.shape[1])
                    class_names = _resolve_class_names(num_classes)
                    clean_idx = _resolve_clean_class_index(class_names)
                    stego_indices = [i for i in range(num_classes) if i != clean_idx]
                    if not stego_indices:
                        stego_indices = [num_classes - 1]
                    stego_logits = logits[:, stego_indices]
                    best_stego = stego_logits.argmax(dim=1)
                    row_idx = torch.arange(logits.shape[0], device=logits.device)
                    target_scores = stego_logits[row_idx, best_stego]

                target_scores.sum().backward()

                acts = captured["activations"]
                grads = captured["gradients"]
                if acts is None or grads is None:
                    raise RuntimeError(
                        "Failed to capture Grad-CAM activations or gradients from "
                        "model.get_gradcam_target_layer()."
                    )
                if acts.ndim != 4 or grads.ndim != 4:
                    raise RuntimeError(
                        f"Expected 4D (B, C, H, W) feature maps from get_gradcam_target_layer(), "
                        f"got activations={tuple(acts.shape)}, gradients={tuple(grads.shape)}."
                    )

                acts_f = acts.float()
                grads_f = grads.float()
                weights = grads_f.mean(dim=(2, 3), keepdim=True)  # (B, C, 1, 1)
                cam = F.relu((weights * acts_f).sum(dim=1, keepdim=True))  # (B, 1, h, w)
                cam_up = F.interpolate(
                    cam,
                    size=(tile_size, tile_size),
                    mode="bilinear",
                    align_corners=False,
                )
                cam_np = cam_up[:, 0].detach().cpu().numpy().astype(np.float32)

                for tile_cam in cam_np:
                    c_min = float(tile_cam.min())
                    c_max = float(tile_cam.max())
                    if c_max - c_min > 1e-8:
                        norm_cam = (tile_cam - c_min) / (c_max - c_min)
                    else:
                        norm_cam = np.zeros_like(tile_cam, dtype=np.float32)
                    assert all_cams is not None
                    all_cams.append(norm_cam)

                model.zero_grad(set_to_none=True)
    finally:
        hook_handle.remove()
        model.zero_grad(set_to_none=True)
        for param, orig_req_grad in saved_param_grads:
            param.requires_grad_(orig_req_grad)
        if was_training:
            model.train()

    return np.vstack(all_probs), all_cams


# ---------------------------------------------------------------------------
# Shared Tile-Scoring Assembly Logic
# ---------------------------------------------------------------------------


def _fuse_tile_class_probs(
    cnn_tile_probs: np.ndarray,
    fused_stego_prob: float,
    clean_idx: int,
) -> np.ndarray:
    """Reconcile a tile's class probability distribution with its fused stego probability.

    - In CNN-only mode, ``fused_stego_prob == 1 - cnn_tile_probs[clean_idx]``, so the
      returned vector equals ``cnn_tile_probs`` identically.
    - In hybrid mode, sets clean probability to ``1 - fused_stego_prob`` and scales the
      non-clean class probabilities proportionally so total probability sums to 1.0 and
      the CNN's stego-type ranking is preserved.
    """
    num_classes = len(cnn_tile_probs)
    fused_stego = float(np.clip(fused_stego_prob, 0.0, 1.0))
    out = np.zeros(num_classes, dtype=np.float64)
    out[clean_idx] = 1.0 - fused_stego

    stego_indices = [i for i in range(num_classes) if i != clean_idx]
    if not stego_indices:
        out[clean_idx] = 1.0
        return out

    cnn_stego_vec = np.clip(cnn_tile_probs[stego_indices], 0.0, 1.0)
    stego_mass = float(cnn_stego_vec.sum())
    if stego_mass > 1e-12:
        out[stego_indices] = fused_stego * (cnn_stego_vec / stego_mass)
    else:
        out[stego_indices] = fused_stego / float(len(stego_indices))
    return out


def _select_predicted_class(
    fused_class_probs: np.ndarray,
    fused_stego_prob: float,
    clean_idx: int,
    threshold: float = DEFAULT_STEGO_THRESHOLD,
) -> int:
    """Pick the predicted class index consistent with the fused stego probability."""
    if fused_stego_prob < threshold:
        return int(clean_idx)
    stego_indices = [i for i in range(len(fused_class_probs)) if i != clean_idx]
    if not stego_indices:
        return int(clean_idx)
    best_rel = int(np.argmax(fused_class_probs[stego_indices]))
    return int(stego_indices[best_rel])


def _score_loaded_rgb(
    model: nn.Module,
    full_rgb: np.ndarray,
    device: torch.device,
    residual_bundle: Optional[Any] = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    max_tiles: int = DEFAULT_MAX_TILES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    transform: Optional[Callable[..., Any]] = None,
    compute_gradcam: bool = False,
) -> tuple[dict[str, Any], list[TileBox], np.ndarray, Optional[list[np.ndarray]]]:
    """Core tile extraction, batched EfficientNet-B2 + KV residual scoring, and Grad-CAM."""
    height, width = int(full_rgb.shape[0]), int(full_rgb.shape[1])
    boxes, full_coverage = compute_tile_grid(
        height=height,
        width=width,
        tile_size=tile_size,
        max_tiles=max_tiles,
    )

    unique_y = sorted({b[1] for b in boxes})
    unique_x = sorted({b[0] for b in boxes})
    grid_rows = len(unique_y)
    grid_cols = len(unique_x)
    y_to_row = {y: r for r, y in enumerate(unique_y)}
    x_to_col = {x: c for c, x in enumerate(unique_x)}

    tiles_rgb = [full_rgb[y1:y2, x1:x2] for (x1, y1, x2, y2) in boxes]

    tile_transform = _resolve_tile_transform(tile_size=tile_size, transform=transform)
    norm_mean, norm_std = _resolve_norm_stats()
    tile_tensors = [
        _tile_to_tensor(tile, tile_transform, norm_mean, norm_std)
        for tile in tiles_rgb
    ]

    cnn_class_probs, tile_cams = _run_batched_cnn(
        model=model,
        tile_tensors=tile_tensors,
        device=device,
        batch_size=batch_size,
        compute_gradcam=compute_gradcam,
        tile_size=tile_size,
    )

    num_classes = int(cnn_class_probs.shape[1])
    class_names = _resolve_class_names(num_classes)
    clean_idx = _resolve_clean_class_index(class_names)

    cnn_stego_probs = np.clip(1.0 - cnn_class_probs[:, clean_idx], 0.0, 1.0)

    if residual_bundle is not None:
        ml_stego_probs: Optional[np.ndarray] = _score_residual_bundle(
            tiles_rgb=tiles_rgb,
            residual_bundle=residual_bundle,
        )
        fused_probs = np.clip(
            CNN_FUSION_WEIGHT * cnn_stego_probs + RESIDUAL_ML_FUSION_WEIGHT * ml_stego_probs,
            0.0,
            1.0,
        )
        detector_mode = "hybrid_cnn_residual_ml"
    else:
        ml_stego_probs = None
        fused_probs = cnn_stego_probs.copy()
        detector_mode = "cnn_only"

    hot_idx = int(np.argmax(fused_probs))
    hot_box = boxes[hot_idx]
    overall_stego_prob = float(fused_probs[hot_idx])
    overall_risk_score = round(overall_stego_prob * 100.0, 2)

    hot_fused_class_probs = _fuse_tile_class_probs(
        cnn_tile_probs=cnn_class_probs[hot_idx],
        fused_stego_prob=overall_stego_prob,
        clean_idx=clean_idx,
    )
    predicted_class = _select_predicted_class(
        fused_class_probs=hot_fused_class_probs,
        fused_stego_prob=overall_stego_prob,
        clean_idx=clean_idx,
    )
    class_name = class_names[predicted_class]
    class_probs_dict = {
        name: round(float(prob), 6)
        for name, prob in zip(class_names, hot_fused_class_probs)
    }
    extractor_recommendation = _get_extractor_recommendation(
        predicted_class=predicted_class,
        class_name=class_name,
        stego_prob=overall_stego_prob,
        clean_idx=clean_idx,
    )

    tiles_report: list[dict[str, Any]] = []
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        tile_fused_p = float(fused_probs[idx])
        tile_fused_cls_probs = _fuse_tile_class_probs(
            cnn_tile_probs=cnn_class_probs[idx],
            fused_stego_prob=tile_fused_p,
            clean_idx=clean_idx,
        )
        tile_pred_cls = _select_predicted_class(
            fused_class_probs=tile_fused_cls_probs,
            fused_stego_prob=tile_fused_p,
            clean_idx=clean_idx,
        )
        tiles_report.append(
            {
                "tile_index": idx,
                "row": y_to_row[y1],
                "col": x_to_col[x1],
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "cnn_stego_prob": round(float(cnn_stego_probs[idx]), 6),
                "cnn_risk_score": round(float(cnn_stego_probs[idx]) * 100.0, 2),
                "residual_ml_stego_prob": (
                    round(float(ml_stego_probs[idx]), 6)
                    if ml_stego_probs is not None
                    else None
                ),
                "residual_ml_risk_score": (
                    round(float(ml_stego_probs[idx]) * 100.0, 2)
                    if ml_stego_probs is not None
                    else None
                ),
                "fused_stego_prob": round(tile_fused_p, 6),
                "fused_risk_score": round(tile_fused_p * 100.0, 2),
                "predicted_class": int(tile_pred_cls),
                "class_name": str(class_names[tile_pred_cls]),
                "is_hot_tile": bool(idx == hot_idx),
            }
        )

    tile_analysis: dict[str, Any] = {
        "tile_size": int(tile_size),
        "tiles_scanned": len(boxes),
        "grid_rows": grid_rows,
        "grid_cols": grid_cols,
        "full_coverage": bool(full_coverage),
        "hot_tile_index": hot_idx,
        "hot_tile_bbox": [int(hot_box[0]), int(hot_box[1]), int(hot_box[2]), int(hot_box[3])],
        "cnn_max_risk_score": round(float(np.max(cnn_stego_probs)) * 100.0, 2),
        "residual_ml_max_risk_score": (
            round(float(np.max(ml_stego_probs)) * 100.0, 2)
            if ml_stego_probs is not None
            else None
        ),
        "detector_mode": detector_mode,
        "tiles": tiles_report,
    }

    scoring_result: dict[str, Any] = {
        "stego_prob": round(overall_stego_prob, 6),
        "stego_risk_score": overall_risk_score,
        "predicted_class": int(predicted_class),
        "class_name": str(class_name),
        "class_probs": class_probs_dict,
        "extractor_recommendation": extractor_recommendation,
        "tile_analysis": tile_analysis,
    }

    return scoring_result, boxes, fused_probs, tile_cams


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def score_image_tiles(
    model: nn.Module,
    image: ImageInput,
    device: Optional[Union[str, torch.device]] = None,
    residual_bundle: Optional[Any] = None,
    tile_size: int = DEFAULT_TILE_SIZE,
    max_tiles: int = DEFAULT_MAX_TILES,
    batch_size: int = DEFAULT_BATCH_SIZE,
    transform: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """Score an image across native-resolution tiles without Grad-CAM/PNG overhead.

    Validates ``H >= 256`` and ``W >= 256`` (never resizing or cropping before scoring),
    runs batched EfficientNet-B2 (batch size 8), optionally fuses per-tile 30-dim KV
    residual ML predictions via ``0.35 * cnn + 0.65 * ml``, and selects
    ``hot_idx = argmax(fused_probs)`` for the overall prediction.

    Returns:
        Dictionary with ``stego_prob``, ``stego_risk_score``, ``predicted_class``,
        ``class_name``, ``class_probs``, ``extractor_recommendation``, and
        ``tile_analysis``.
    """
    model, image = _normalize_model_and_image(model, image)
    resolved_device = _resolve_device(model, device)
    full_rgb = _load_full_rgb(image, min_size=max(256, int(tile_size)))

    scoring_result, _, _, _ = _score_loaded_rgb(
        model=model,
        full_rgb=full_rgb,
        device=resolved_device,
        residual_bundle=residual_bundle,
        tile_size=tile_size,
        max_tiles=max_tiles,
        batch_size=batch_size,
        transform=transform,
        compute_gradcam=False,
    )
    return scoring_result


def generate_suspicion_heatmap(
    model: nn.Module,
    image: ImageInput,
    device: Optional[Union[str, torch.device]] = None,
    residual_bundle: Optional[Any] = None,
    max_tiles: int = DEFAULT_MAX_TILES,
    max_display_side: int = DEFAULT_MAX_DISPLAY_SIDE,
    tile_size: int = DEFAULT_TILE_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    alpha: float = DEFAULT_OVERLAY_ALPHA,
    transform: Optional[Callable[..., Any]] = None,
) -> dict[str, Any]:
    """Generate calibrated Grad-CAM + KV-residual suspicion heatmaps and tile scores.

    Pipeline:
      1. Load full-resolution RGB (validating ``H >= 256, W >= 256``; never resized/cropped).
      2. Compute adaptive tile grid (100% coverage up to ``max_tiles``, corner-preserving
         evenly spaced grid above ``max_tiles``).
      3. Run batched EfficientNet-B2 (batch size 8) + batched Grad-CAM targeting
         ``model.get_gradcam_target_layer()`` and optional per-tile 30-dim KV residual
         ML fusion (``0.35 * cnn + 0.65 * ml``).
      4. Scale each tile's ``[0, 1]`` Grad-CAM by ``fused_probs[t]`` before max-stitching
         into the full ``(H, W)`` canvas, normalize with a ``0.50`` floor so clean images
         stay cool blue/green, fuse ``0.60 * stitched_cam + 0.40 * full_image_kv_energy_map``,
         and blend JET onto ``full_rgb``.
      5. Downscale ONLY the final display PNGs when ``max(H, W) > max_display_side``.

    Returns:
        Dictionary containing:
          - ``heatmap_data_url``
          - ``residual_map_data_url``
          - ``stego_prob``
          - ``stego_risk_score``
          - ``predicted_class``
          - ``class_name``
          - ``class_probs``
          - ``extractor_recommendation``
          - ``tile_analysis`` (``tile_size``, ``tiles_scanned``, ``grid_rows``,
            ``grid_cols``, ``full_coverage``, ``hot_tile_index``, ``hot_tile_bbox``,
            ``cnn_max_risk_score``, ``residual_ml_max_risk_score``, ``detector_mode``,
            ``tiles``)
    """
    model, image = _normalize_model_and_image(model, image)
    resolved_device = _resolve_device(model, device)
    full_rgb = _load_full_rgb(image, min_size=max(256, int(tile_size)))
    height, width = int(full_rgb.shape[0]), int(full_rgb.shape[1])

    scoring_result, boxes, fused_probs, tile_cams = _score_loaded_rgb(
        model=model,
        full_rgb=full_rgb,
        device=resolved_device,
        residual_bundle=residual_bundle,
        tile_size=tile_size,
        max_tiles=max_tiles,
        batch_size=batch_size,
        transform=transform,
        compute_gradcam=True,
    )
    assert tile_cams is not None and len(tile_cams) == len(boxes)

    # Scale each tile's [0, 1] CAM by fused_probs[t] and max-stitch into full (H, W) canvas.
    stitched_cam = np.zeros((height, width), dtype=np.float32)
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        scaled_tile_cam = tile_cams[idx] * float(fused_probs[idx])
        stitched_cam[y1:y2, x1:x2] = np.maximum(
            stitched_cam[y1:y2, x1:x2],
            scaled_tile_cam,
        )

    # Normalize with a 0.50 floor so clean low-probability images remain cool blue/green.
    cam_denom = max(float(stitched_cam.max()), CAM_NORMALIZATION_FLOOR)
    stitched_cam_norm = np.clip(stitched_cam / cam_denom, 0.0, 1.0).astype(np.float32)

    # Compute full-image KV residual energy map and forensic residual map.
    full_image_kv_energy_map, residual_vis_rgb = _compute_full_image_kv_maps(full_rgb)

    # Fuse stitched Grad-CAM (60%) with full-image KV energy map (40%) without re-normalizing
    # away the 0.50 clean-image floor, then blend JET onto full_rgb.
    fused_heatmap = np.clip(
        CAM_FUSION_WEIGHT * stitched_cam_norm
        + KV_ENERGY_FUSION_WEIGHT * full_image_kv_energy_map,
        0.0,
        1.0,
    ).astype(np.float32)
    blended_heatmap_rgb = _blend_jet_overlay(full_rgb, fused_heatmap, alpha=alpha)

    # Downscale ONLY the final display PNGs if max(H, W) > max_display_side (default 1024).
    heatmap_data_url = _encode_png_data_url(
        blended_heatmap_rgb,
        max_display_side=max_display_side,
    )
    residual_map_data_url = _encode_png_data_url(
        residual_vis_rgb,
        max_display_side=max_display_side,
    )

    return {
        "heatmap_data_url": heatmap_data_url,
        "residual_map_data_url": residual_map_data_url,
        **scoring_result,
    }

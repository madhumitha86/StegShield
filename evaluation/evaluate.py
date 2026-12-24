"""EfficientNet-B2 evaluation suite for StegShield (Member 4).

Evaluates EfficientNet-B2 on ``split == "test"`` and ``split == "ood_test"``
(ALASKA2), computing:
- Overall ROC-AUC and ALASKA2 Weighted AUC
- Per-dataset AUCs
- Per-QF (75 / 90 / 95) AUCs
- PSNR / SSIM vs. AUC across ``0.2 bpp``, ``0.4 bpp``, ``LSB``, and ``SSB-4``
  (automatically falling back to sibling ``imageData*.csv`` when no cover file
  exists on disk)

Outputs:
- ``artifacts/eval_report.csv``
- ``artifacts/psnr_vs_auc.png``
"""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Ensure project root is importable when invoked as `python evaluation/evaluate.py`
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
    alaska_weighted_auc,
    compute_family_accuracy,
    ensure_artifacts_dir,
    estimate_jpeg_qf,
    load_image_rgb,
    load_manifest,
    recompress_jpeg_rgb,
    resolve_project_root,
    safe_roc_auc,
)

LOGGER = logging.getLogger("stegshield.evaluation.evaluate")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_IMAGE_EXTENSIONS = (".png", ".bmp", ".pgm", ".tif", ".tiff", ".jpg", ".jpeg", ".webp")
_COVER_DIR_CANDIDATES = (
    "Cover", "cover", "covers", "Covers",
    "clean", "Clean", "original", "Original",
    "BOSSbase_256", "bossbase_256",
)


@dataclass
class EfficientNetB2Bundle:
    """Loaded EfficientNet-B2 inference bundle with checkpoint metadata."""

    model: Any
    device: Any
    img_size: int = 256
    family_names: List[str] = field(default_factory=list)
    checkpoint_path: Optional[Path] = None
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD


def find_efficientnet_checkpoint(
    checkpoint_path: Optional[str | Path] = None,
    project_root: Optional[Path] = None,
) -> Path:
    """Locate the trained EfficientNet-B2 checkpoint in standard StegShield paths."""
    if checkpoint_path is not None:
        p = Path(checkpoint_path)
        if p.exists():
            return p.resolve()
        raise FileNotFoundError(f"EfficientNet-B2 checkpoint not found: {p}")

    root = resolve_project_root(project_root)
    explicit_candidates = [
        root / "artifacts" / "efficientnet_b2_best.pt",
        root / "artifacts" / "efficientnet_b2.pt",
        root / "artifacts" / "effnet_b2_best.pt",
        root / "artifacts" / "effnet_b2.pt",
        root / "artifacts" / "best_effnet_b2.pt",
        root / "artifacts" / "best_model.pt",
        root / "checkpoints" / "efficientnet_b2_best.pt",
        root / "checkpoints" / "effnet_b2_best.pt",
        root / "checkpoints" / "best_model.pt",
        root / "models" / "efficientnet_b2_best.pt",
        root / "models" / "efficientnet_b2.pt",
        root / "weights" / "efficientnet_b2_best.pt",
    ]
    for cand in explicit_candidates:
        if cand.exists():
            return cand.resolve()

    # Fallback glob for *.pt / *.pth inside artifacts/ or checkpoints/
    for folder in (root / "artifacts", root / "checkpoints", root / "models", root / "weights"):
        if not folder.is_dir():
            continue
        for pattern in ("*eff*b2*.pt*", "*effnet*.pt*", "*best*.pt*", "*.pt", "*.pth"):
            matches = sorted(folder.glob(pattern))
            if matches:
                return matches[0].resolve()

    raise FileNotFoundError(
        "Could not locate an EfficientNet-B2 checkpoint under artifacts/, checkpoints/, "
        "models/, or weights/. Pass --checkpoint explicitly."
    )


def _extract_state_dict_and_meta(raw_ckpt: Any) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Separate model state_dict and metadata from a PyTorch checkpoint object."""
    if not isinstance(raw_ckpt, dict):
        return {}, {}
    meta: Dict[str, Any] = {}
    for key in (
        "img_size",
        "image_size",
        "input_size",
        "num_classes",
        "class_names",
        "family_names",
        "families",
        "idx_to_family",
        "idx_to_class",
        "config",
        "mean",
        "std",
    ):
        if key in raw_ckpt:
            meta[key] = raw_ckpt[key]
    if isinstance(raw_ckpt.get("config"), dict):
        for k, v in raw_ckpt["config"].items():
            meta.setdefault(k, v)

    for sd_key in ("model_state_dict", "state_dict", "model", "net", "weights"):
        if sd_key in raw_ckpt and isinstance(raw_ckpt[sd_key], dict):
            return raw_ckpt[sd_key], meta

    # Raw state_dict directly saved at top level
    if any(hasattr(v, "shape") for v in raw_ckpt.values()):
        return raw_ckpt, meta

    return {}, meta


def _strip_prefix(state_dict: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    if all(k.startswith(prefix) for k in state_dict):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def _try_load_project_model(
    checkpoint_path: Path,
    device: Any,
) -> Optional[EfficientNetB2Bundle]:
    """Try loading EfficientNet-B2 via an existing StegShield model module if present."""
    candidate_modules = (
        "models.efficientnet_stego",
        "models.efficientnet_b2",
        "models.efficientnet",
        "models.effnet",
        "models.detector",
        "models.steg_net",
        "models.cnn",
        "training.model",
    )
    loader_names = (
        "load_checkpoint",
        "load_efficientnet_b2",
        "load_effnet_b2",
        "load_model",
        "build_model",
        "create_model",
    )
    for mod_name in candidate_modules:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for fn_name in loader_names:
            fn = getattr(mod, fn_name, None)
            if not callable(fn):
                continue
            try:
                res = fn(str(checkpoint_path), device=device)
            except TypeError:
                try:
                    res = fn(checkpoint_path)
                except Exception:
                    continue
            except Exception:
                continue

            if isinstance(res, tuple) and len(res) >= 1:
                model = res[0]
            else:
                model = res
            if hasattr(model, "eval") and hasattr(model, "to"):
                model = model.to(device).eval()
                fams = ["Clean", "Sequential LSB", "Multi-Bit SSB", "Adaptive S-UNIWARD"]
                try:
                    import config as _cfg
                    if hasattr(_cfg, "CLASS_NAMES") and isinstance(_cfg.CLASS_NAMES, dict):
                        fams = [str(_cfg.CLASS_NAMES[k]) for k in sorted(_cfg.CLASS_NAMES)]
                except Exception:
                    pass
                return EfficientNetB2Bundle(
                    model=model,
                    device=device,
                    family_names=fams,
                    checkpoint_path=checkpoint_path,
                )
    return None


def _build_dual_head_wrapper(backbone: Any, in_features: int, n_binary: int, n_family: int) -> Any:
    """Construct a dual-head EfficientNet-B2 wrapper when a checkpoint has binary + family heads."""
    import torch.nn as nn

    class _DualHeadEffNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone
            self.binary_head = nn.Linear(in_features, n_binary)
            self.family_head = nn.Linear(in_features, n_family)

        def forward(self, x: Any) -> Dict[str, Any]:
            feats = self.backbone(x)
            return {
                "binary_logits": self.binary_head(feats),
                "family_logits": self.family_head(feats),
            }

    return _DualHeadEffNet()


def load_efficientnet_b2(
    checkpoint_path: Optional[str | Path] = None,
    device: Optional[str] = None,
    img_size: Optional[int] = None,
    project_root: Optional[Path] = None,
) -> EfficientNetB2Bundle:
    """Load EfficientNet-B2 from a StegShield checkpoint (``timm`` or ``torchvision``).

    Automatically inspects checkpoint keys to support single-logit binary,
    2-logit binary, multi-class (e.g. ALASKA2 4-class), and dual-head
    (binary + family) checkpoints with or without DataParallel ``module.`` prefixes.
    """
    import torch

    if device is None or device == "auto":
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    ckpt_path = find_efficientnet_checkpoint(checkpoint_path, project_root=project_root)

    # First check if a project-native model loader handles custom architectures
    native_bundle = _try_load_project_model(ckpt_path, torch_device)
    if native_bundle is not None:
        if img_size is not None:
            native_bundle.img_size = int(img_size)
        return native_bundle

    raw_ckpt = torch.load(ckpt_path, map_location=torch_device, weights_only=False)
    # If an entire nn.Module was pickled directly
    if hasattr(raw_ckpt, "eval") and hasattr(raw_ckpt, "to"):
        model = raw_ckpt.to(torch_device).eval()
        return EfficientNetB2Bundle(
            model=model,
            device=torch_device,
            img_size=int(img_size or 256),
            checkpoint_path=ckpt_path,
        )

    state_dict, meta = _extract_state_dict_and_meta(raw_ckpt)
    state_dict = _strip_prefix(state_dict, "module.")

    _raw_sz = (
        img_size
        or meta.get("img_size")
        or meta.get("image_size")
        or meta.get("input_size")
        or 256
    )
    resolved_img_size = int(_raw_sz[0] if isinstance(_raw_sz, (list, tuple)) else _raw_sz)

    family_names: List[str] = []
    for k in ("family_names", "class_names", "families"):
        if isinstance(meta.get(k), (list, tuple)):
            family_names = [str(x) for x in meta[k]]
            break
    if not family_names:
        for k in ("idx_to_family", "idx_to_class"):
            if isinstance(meta.get(k), dict):
                items = sorted(meta[k].items(), key=lambda kv: int(kv[0]))
                family_names = [str(v) for _, v in items]
                break

    # Detect dual-head architecture (backbone.* + binary_head.* + family_head.*)
    has_dual_heads = (
        "binary_head.weight" in state_dict and "family_head.weight" in state_dict
    )
    in_chans = 3
    for first_w_key in (
        "conv_stem.weight",
        "backbone.conv_stem.weight",
        "features.0.0.weight",
        "backbone.features.0.0.weight",
    ):
        if first_w_key in state_dict and hasattr(state_dict[first_w_key], "shape"):
            in_chans = int(state_dict[first_w_key].shape[1])
            break

    model: Any = None
    load_errors: List[str] = []

    if has_dual_heads:
        n_binary = int(state_dict["binary_head.weight"].shape[0])
        in_features = int(state_dict["binary_head.weight"].shape[1])
        n_family = int(state_dict["family_head.weight"].shape[0])
        try:
            import timm

            backbone = timm.create_model(
                "efficientnet_b2", pretrained=False, num_classes=0, in_chans=in_chans
            )
            candidate = _build_dual_head_wrapper(backbone, in_features, n_binary, n_family)
            candidate.load_state_dict(state_dict, strict=False)
            model = candidate
        except Exception as exc:
            load_errors.append(f"dual-head timm load failed: {exc}")

    if model is None:
        clean_sd = _strip_prefix(_strip_prefix(state_dict, "backbone."), "model.")
        # Infer num_classes from classifier weight
        num_classes = int(meta.get("num_classes") or 1)
        for cls_key in (
            "classifier.weight",
            "classifier.1.weight",
            "head.fc.weight",
            "fc.weight",
        ):
            if cls_key in clean_sd and hasattr(clean_sd[cls_key], "shape"):
                num_classes = int(clean_sd[cls_key].shape[0])
                break

        uses_torchvision = any(k.startswith("features.") for k in clean_sd)
        if not uses_torchvision:
            try:
                import timm

                candidate = timm.create_model(
                    "efficientnet_b2",
                    pretrained=False,
                    num_classes=num_classes,
                    in_chans=in_chans,
                )
                missing, unexpected = candidate.load_state_dict(clean_sd, strict=False)
                if len(missing) < len(clean_sd) * 0.5:
                    model = candidate
                else:
                    load_errors.append(
                        f"timm key mismatch (missing={len(missing)}, unexpected={len(unexpected)})"
                    )
            except Exception as exc:
                load_errors.append(f"timm load failed: {exc}")

        if model is None:
            try:
                import torch.nn as nn
                import torchvision.models as tvm

                candidate = tvm.efficientnet_b2(weights=None)
                in_feats = candidate.classifier[1].in_features
                candidate.classifier[1] = nn.Linear(in_feats, num_classes)
                candidate.load_state_dict(clean_sd, strict=False)
                model = candidate
            except Exception as exc:
                load_errors.append(f"torchvision load failed: {exc}")

    if model is None:
        raise RuntimeError(
            f"Failed to load EfficientNet-B2 from {ckpt_path}: {'; '.join(load_errors)}"
        )

    model = model.to(torch_device).eval()
    mean = tuple(float(x) for x in meta.get("mean", IMAGENET_MEAN))
    std = tuple(float(x) for x in meta.get("std", IMAGENET_STD))

    return EfficientNetB2Bundle(
        model=model,
        device=torch_device,
        img_size=resolved_img_size,
        family_names=family_names,
        checkpoint_path=ckpt_path,
        mean=(mean[0], mean[1], mean[2]),
        std=(std[0], std[1], std[2]),
    )


def _preprocess_rgb_to_tensor(
    img_rgb: np.ndarray,
    img_size: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
) -> Any:
    """Convert an ``H x W x 3`` uint8 RGB array to a normalized CHW float32 torch tensor."""
    import torch
    from PIL import Image

    h, w = img_rgb.shape[:2]
    if h != img_size or w != img_size:
        pil_img = Image.fromarray(img_rgb, mode="RGB").resize(
            (img_size, img_size), resample=Image.BILINEAR
        )
        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    else:
        arr = img_rgb.astype(np.float32) / 255.0

    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw))


def _decode_model_outputs(
    outputs: Any,
    family_names: Sequence[str],
) -> Tuple[np.ndarray, List[Optional[str]]]:
    """Decode binary stego probabilities and optional family labels from model outputs."""
    import torch

    binary_logits = None
    family_logits = None

    if isinstance(outputs, dict):
        for k in ("binary_logit", "binary_logits", "stego_logits", "logits"):
            if k in outputs and outputs[k] is not None:
                binary_logits = outputs[k]
                break
        if binary_logits is None:
            for k in ("stego_prob", "prob", "probs"):
                if k in outputs and outputs[k] is not None:
                    probs = outputs[k].detach().float().cpu().numpy().ravel()
                    fams: List[Optional[str]] = [None] * len(probs)
                    return np.clip(probs, 0.0, 1.0), fams
        for k in ("family_logits", "class_logits", "multiclass_logits"):
            if k in outputs and outputs[k] is not None:
                family_logits = outputs[k]
                break
    elif isinstance(outputs, (tuple, list)):
        binary_logits = outputs[0]
        if len(outputs) > 1 and hasattr(outputs[1], "shape"):
            family_logits = outputs[1]
    else:
        binary_logits = outputs

    if binary_logits is None:
        raise ValueError("Model returned empty or unrecognized output structure.")

    logits = binary_logits.detach().float()
    if logits.ndim == 1 or logits.shape[-1] == 1:
        probs = torch.sigmoid(logits.view(-1)).cpu().numpy()
        pred_fams: List[Optional[str]] = [None] * len(probs)
    elif logits.shape[-1] == 2:
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        pred_fams = [None] * len(probs)
    else:
        # Multi-class output where index 0 is Cover
        softmax_p = torch.softmax(logits, dim=-1)
        probs = (1.0 - softmax_p[:, 0]).cpu().numpy()
        pred_indices = torch.argmax(softmax_p, dim=-1).cpu().numpy()
        pred_fams = [
            family_names[idx] if 0 <= int(idx) < len(family_names) else str(int(idx))
            for idx in pred_indices
        ]

    if family_logits is not None:
        fam_idx = torch.argmax(family_logits.detach().float(), dim=-1).cpu().numpy()
        pred_fams = [
            family_names[idx] if 0 <= int(idx) < len(family_names) else str(int(idx))
            for idx in fam_idx
        ]

    return np.clip(probs.astype(np.float64), 0.0, 1.0), pred_fams


def score_efficientnet_arrays(
    images_rgb: Sequence[np.ndarray],
    bundle: EfficientNetB2Bundle,
    batch_size: int = 32,
) -> Tuple[np.ndarray, List[Optional[str]]]:
    """Run batched EfficientNet-B2 inference on in-memory RGB ``uint8`` images."""
    import torch

    n = len(images_rgb)
    if n == 0:
        return np.empty(0, dtype=np.float64), []

    all_scores: List[np.ndarray] = []
    all_families: List[Optional[str]] = []

    bundle.model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_imgs = images_rgb[start : start + batch_size]
            tensors = [
                _preprocess_rgb_to_tensor(img, bundle.img_size, bundle.mean, bundle.std)
                for img in batch_imgs
            ]
            batch_tensor = torch.stack(tensors, dim=0).to(bundle.device)
            outputs = bundle.model(batch_tensor)
            scores, fams = _decode_model_outputs(outputs, bundle.family_names)
            all_scores.append(scores)
            all_families.extend(fams)

    return np.concatenate(all_scores, axis=0), all_families


def score_efficientnet_b2(
    filepaths: Sequence[str | Path],
    bundle: EfficientNetB2Bundle,
    batch_size: int = 32,
    jpeg_quality: Optional[int] = None,
) -> Tuple[np.ndarray, List[Optional[str]]]:
    """Run batched EfficientNet-B2 inference over image file paths (optionally JPEG-recompressed)."""
    import torch

    n = len(filepaths)
    if n == 0:
        return np.empty(0, dtype=np.float64), []

    all_scores: List[np.ndarray] = []
    all_families: List[Optional[str]] = []

    bundle.model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_paths = filepaths[start : start + batch_size]
            tensors = []
            for fp in batch_paths:
                img = load_image_rgb(fp)
                if jpeg_quality is not None:
                    img = recompress_jpeg_rgb(img, quality=jpeg_quality)
                tensors.append(
                    _preprocess_rgb_to_tensor(img, bundle.img_size, bundle.mean, bundle.std)
                )
            batch_tensor = torch.stack(tensors, dim=0).to(bundle.device)
            outputs = bundle.model(batch_tensor)
            scores, fams = _decode_model_outputs(outputs, bundle.family_names)
            all_scores.append(scores)
            all_families.extend(fams)

    return np.concatenate(all_scores, axis=0), all_families


# ---------------------------------------------------------------------------
# PSNR / SSIM Computation + Sibling imageData*.csv Lookup
# ---------------------------------------------------------------------------


def _gaussian_ssim_fallback(cover: np.ndarray, stego: np.ndarray) -> float:
    """Compute Wang et al. (2004) luminance SSIM when scikit-image is unavailable."""
    c_y = (
        0.299 * cover[..., 0].astype(np.float64)
        + 0.587 * cover[..., 1].astype(np.float64)
        + 0.114 * cover[..., 2].astype(np.float64)
    )
    s_y = (
        0.299 * stego[..., 0].astype(np.float64)
        + 0.587 * stego[..., 1].astype(np.float64)
        + 0.114 * stego[..., 2].astype(np.float64)
    )
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    try:
        from scipy.ndimage import gaussian_filter

        mu_c = gaussian_filter(c_y, sigma=1.5)
        mu_s = gaussian_filter(s_y, sigma=1.5)
        sigma_c2 = np.maximum(0.0, gaussian_filter(c_y * c_y, sigma=1.5) - mu_c * mu_c)
        sigma_s2 = np.maximum(0.0, gaussian_filter(s_y * s_y, sigma=1.5) - mu_s * mu_s)
        sigma_cs = gaussian_filter(c_y * s_y, sigma=1.5) - mu_c * mu_s
        ssim_map = ((2.0 * mu_c * mu_s + c1) * (2.0 * sigma_cs + c2)) / (
            (mu_c * mu_c + mu_s * mu_s + c1) * (sigma_c2 + sigma_s2 + c2)
        )
        return float(np.mean(ssim_map))
    except ImportError:
        mu_c = float(np.mean(c_y))
        mu_s = float(np.mean(s_y))
        var_c = float(np.var(c_y))
        var_s = float(np.var(s_y))
        cov_cs = float(np.mean((c_y - mu_c) * (s_y - mu_s)))
        return float(
            ((2.0 * mu_c * mu_s + c1) * (2.0 * cov_cs + c2))
            / ((mu_c**2 + mu_s**2 + c1) * (var_c + var_s + c2))
        )


def compute_psnr_ssim_pair(cover_rgb: np.ndarray, stego_rgb: np.ndarray) -> Tuple[float, float]:
    """Compute exact PSNR (dB) and SSIM between paired RGB cover and stego images."""
    h = min(cover_rgb.shape[0], stego_rgb.shape[0])
    w = min(cover_rgb.shape[1], stego_rgb.shape[1])
    c = cover_rgb[:h, :w, :3].astype(np.float64)
    s = stego_rgb[:h, :w, :3].astype(np.float64)

    mse = float(np.mean((c - s) ** 2))
    if mse <= 1e-12:
        psnr = 100.0
    else:
        psnr = float(10.0 * math.log10((255.0**2) / mse))

    try:
        from skimage.metrics import structural_similarity

        try:
            ssim = float(
                structural_similarity(
                    cover_rgb[:h, :w, :3],
                    stego_rgb[:h, :w, :3],
                    channel_axis=-1,
                    data_range=255,
                )
            )
        except TypeError:
            ssim = float(
                structural_similarity(
                    cover_rgb[:h, :w, :3],
                    stego_rgb[:h, :w, :3],
                    multichannel=True,
                    data_range=255,
                )
            )
    except Exception:
        ssim = _gaussian_ssim_fallback(cover_rgb[:h, :w, :3], stego_rgb[:h, :w, :3])

    return psnr, float(np.clip(ssim, -1.0, 1.0))


def _find_matching_cover_file(stego_path: Path, explicit_cover: str = "") -> Optional[Path]:
    """Locate a cover image matching ``stego_path`` if one exists on disk."""
    if explicit_cover:
        cand = Path(explicit_cover)
        if cand.exists() and cand.is_file():
            return cand

    if not stego_path.exists():
        return None

    parent = stego_path.parent
    grandparent = parent.parent
    stem = stego_path.stem
    # Strip common stego suffixes such as `_stego`, `_lsb`, `_ssb4`, `_0.2`, `_0.4`, `_SUNI_2`, `_SUNI_4`
    cleaned_stem = re.sub(
        r"(?:[_-]?(?:stego|lsb|ssb[-_]?4|0?\.[24](?:bpp)?|jmipod|juniward|uerd|wow|suniward|suni[-_]?\d+))+$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    candidate_stems = [stem]
    if cleaned_stem and cleaned_stem != stem:
        candidate_stems.append(cleaned_stem)
    m_img = re.match(r"^(image_(\d+))_", stem, flags=re.IGNORECASE)
    if m_img:
        for s in (m_img.group(1), m_img.group(2)):
            if s not in candidate_stems:
                candidate_stems.append(s)

    search_dirs: List[Path] = []
    for base in (grandparent, grandparent.parent):
        if base.is_dir():
            for cname in _COVER_DIR_CANDIDATES:
                cdir = base / cname
                if cdir.is_dir() and cdir != parent and cdir not in search_dirs:
                    search_dirs.append(cdir)
            for split_dir in ("train", "val", "test"):
                for cname in ("clean", "Clean", "cover", "Cover"):
                    cdir = base / split_dir / cname
                    if cdir.is_dir() and cdir != parent and cdir not in search_dirs:
                        search_dirs.append(cdir)

    for cdir in search_dirs:
        exact = cdir / stego_path.name
        if exact.is_file():
            return exact
        for st in candidate_stems:
            for ext in _IMAGE_EXTENSIONS:
                cand = cdir / f"{st}{ext}"
                if cand.is_file():
                    return cand

    return None


def _parse_float_metric(val: Any) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


class _SiblingImageDataIndex:
    """Lazy, cached index of sibling ``imageData*.csv`` files for PSNR/SSIM lookup."""

    def __init__(self, extra_roots: Iterable[Path] = ()) -> None:
        self._extra_roots = [Path(r) for r in extra_roots if r is not None]
        self._scanned_dirs: set[Path] = set()
        self._loaded_csvs: set[Path] = set()
        # dir -> {lowercase_name_or_stem: (psnr, ssim)}
        self._by_dir_file: Dict[Path, Dict[str, Tuple[float, float]]] = {}
        # global fallback: lowercase_name_or_stem -> (psnr, ssim)
        self._global_file: Dict[str, Tuple[float, float]] = {}
        # (dir, regime_lower) -> list of (psnr, ssim)
        self._by_dir_regime: Dict[Tuple[Path, str], List[Tuple[float, float]]] = {}
        # dir -> list of all (psnr, ssim)
        self._by_dir_all: Dict[Path, List[Tuple[float, float]]] = {}

    def _scan_directory(self, directory: Path) -> None:
        if directory in self._scanned_dirs or not directory.is_dir():
            return
        self._scanned_dirs.add(directory)
        try:
            entries = sorted(directory.iterdir())
        except OSError:
            return
        for entry in entries:
            if not entry.is_file():
                continue
            low = entry.name.lower()
            if low.endswith(".csv") and "imagedata" in low:
                self._load_csv(entry)

    def _load_csv(self, csv_path: Path) -> None:
        if csv_path in self._loaded_csvs:
            return
        self._loaded_csvs.add(csv_path)
        try:
            df = pd.read_csv(csv_path)
        except Exception as exc:
            LOGGER.warning("Failed reading sibling %s: %s", csv_path, exc)
            return

        if df.empty:
            return

        cols_lower = {c.lower().strip(): c for c in df.columns}
        psnr_col = next(
            (orig for low, orig in cols_lower.items() if "psnr" in low),
            None,
        )
        ssim_col = next(
            (orig for low, orig in cols_lower.items() if "ssim" in low),
            None,
        )
        if psnr_col is None and ssim_col is None:
            return

        name_col = None
        for alias in (
            "stego_image",
            "stego_filename",
            "filename",
            "file_name",
            "file",
            "image",
            "image_name",
            "img_name",
            "filepath",
            "path",
            "name",
            "id",
        ):
            if alias in cols_lower:
                name_col = cols_lower[alias]
                break
        if name_col is None:
            # Fallback to first object/string column
            for c in df.columns:
                if c not in (psnr_col, ssim_col) and df[c].dtype == object:
                    name_col = c
                    break

        regime_col = None
        for alias in ("regime", "bpp", "payload", "algorithm", "method", "type", "stego_type"):
            if alias in cols_lower:
                regime_col = cols_lower[alias]
                break

        csv_dir = csv_path.parent
        dir_bucket = self._by_dir_file.setdefault(csv_dir, {})
        dir_all = self._by_dir_all.setdefault(csv_dir, [])

        for _, row in df.iterrows():
            psnr_val = _parse_float_metric(row[psnr_col]) if psnr_col else float("nan")
            ssim_val = _parse_float_metric(row[ssim_col]) if ssim_col else float("nan")
            if not (math.isfinite(psnr_val) or math.isfinite(ssim_val)):
                continue

            pair = (psnr_val, ssim_val)
            dir_all.append(pair)

            if regime_col is not None and pd.notna(row[regime_col]):
                rg_key = str(row[regime_col]).strip().lower()
                self._by_dir_regime.setdefault((csv_dir, rg_key), []).append(pair)

            if name_col is not None and pd.notna(row[name_col]):
                raw_name = str(row[name_col]).strip()
                base = Path(raw_name).name.lower()
                stem = Path(raw_name).stem.lower()
                dir_bucket[base] = pair
                dir_bucket[stem] = pair
                self._global_file.setdefault(base, pair)
                self._global_file.setdefault(stem, pair)

    def lookup(
        self,
        stego_path: Path,
        regime: str = "",
    ) -> Tuple[float, float, str]:
        """Look up ``(psnr, ssim, source_tag)`` in sibling ``imageData*.csv`` files."""
        candidate_dirs: List[Path] = []
        for d in (
            stego_path.parent,
            stego_path.parent.parent,
            stego_path.parent.parent.parent,
            *self._extra_roots,
        ):
            if d not in candidate_dirs and d.is_dir():
                candidate_dirs.append(d)
                self._scan_directory(d)

        base = stego_path.name.lower()
        stem = stego_path.stem.lower()

        # 1. Exact filename / stem match in closest sibling imageData*.csv
        for d in candidate_dirs:
            bucket = self._by_dir_file.get(d)
            if not bucket:
                continue
            if base in bucket:
                p, s = bucket[base]
                return p, s, "imageData_csv"
            if stem in bucket:
                p, s = bucket[stem]
                return p, s, "imageData_csv"

        # 2. Global exact match across discovered imageData*.csv files
        for key in (base, stem):
            if key in self._global_file:
                p, s = self._global_file[key]
                return p, s, "imageData_csv"

        # 3. Directory + regime aggregate match from sibling imageData*.csv
        rg_low = regime.strip().lower()
        for d in candidate_dirs:
            if rg_low:
                for (cd, rk), vals in self._by_dir_regime.items():
                    if cd == d and (rg_low in rk or rk in rg_low):
                        ps = [v[0] for v in vals if math.isfinite(v[0])]
                        ss = [v[1] for v in vals if math.isfinite(v[1])]
                        return (
                            float(np.mean(ps)) if ps else float("nan"),
                            float(np.mean(ss)) if ss else float("nan"),
                            "imageData_csv_regime",
                        )
            vals = self._by_dir_all.get(d)
            if vals and d == stego_path.parent:
                ps = [v[0] for v in vals if math.isfinite(v[0])]
                ss = [v[1] for v in vals if math.isfinite(v[1])]
                return (
                    float(np.mean(ps)) if ps else float("nan"),
                    float(np.mean(ss)) if ss else float("nan"),
                    "imageData_csv_dir",
                )

        return float("nan"), float("nan"), "unavailable"


def _clean_meta_str(val: Any) -> str:
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except Exception:
        pass
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "null") else s


def attach_psnr_ssim_metrics(
    df: pd.DataFrame,
    manifest_dir: Optional[Path] = None,
    full_manifest: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Attach ``psnr``, ``ssim``, and ``psnr_source`` columns to ``df``.

    For each stego sample (``label == 1``):
    1. Uses existing finite manifest ``psnr`` / ``ssim`` columns when already populated.
    2. Computes direct pixel PSNR & SSIM when a matching cover file exists via
       ``full_manifest`` ``(group_id / source_dataset+base_cover_id)`` or disk heuristics.
    3. Falls back to reading sibling ``imageData*.csv`` when no cover file exists.
    """
    out = df.copy()
    has_psnr_col = "psnr" in out.columns
    has_ssim_col = "ssim" in out.columns

    extra_roots: List[Path] = []
    if manifest_dir is not None:
        extra_roots.append(manifest_dir)
    data_dir_env = os.getenv("STEGSHIELD_DATA_DIR", "data/published").strip()
    if data_dir_env:
        data_root = Path(data_dir_env)
        extra_roots.append(data_root)
        if data_root.is_dir():
            try:
                for sub in sorted(data_root.iterdir()):
                    if sub.is_dir():
                        extra_roots.append(sub)
                        for split_sub in ("train", "val", "test"):
                            if (sub / split_sub).is_dir():
                                extra_roots.append(sub / split_sub)
            except OSError:
                pass
    csv_index = _SiblingImageDataIndex(extra_roots=extra_roots)

    ref_df = full_manifest if full_manifest is not None else out
    cover_by_group: Dict[str, Path] = {}
    cover_by_ds_id: Dict[Tuple[str, str], Path] = {}
    if not ref_df.empty and "label" in ref_df.columns:
        clean_ref = ref_df[ref_df["label"] == 0]
        for _, crow in clean_ref.iterrows():
            fp_str = _clean_meta_str(crow.get("filepath")) or _clean_meta_str(crow.get("image_path"))
            if not fp_str:
                continue
            cpath = Path(fp_str)
            if not cpath.is_file() and manifest_dir is not None:
                cpath = manifest_dir / fp_str
            if not cpath.is_file():
                continue
            gid = _clean_meta_str(crow.get("group_id"))
            if gid:
                cover_by_group.setdefault(gid, cpath)
            bcid = _clean_meta_str(crow.get("base_cover_id"))
            if bcid:
                for ds_col in ("dataset", "source_dataset"):
                    ds_val = _clean_meta_str(crow.get(ds_col))
                    if ds_val:
                        cover_by_ds_id.setdefault((ds_val, bcid), cpath)

    psnr_list: List[float] = []
    ssim_list: List[float] = []
    src_list: List[str] = []

    for _, row in out.iterrows():
        if int(row["label"]) == 0:
            psnr_list.append(float("nan"))
            ssim_list.append(float("nan"))
            src_list.append("cover")
            continue

        existing_psnr = _parse_float_metric(row["psnr"]) if has_psnr_col else float("nan")
        existing_ssim = _parse_float_metric(row["ssim"]) if has_ssim_col else float("nan")
        if math.isfinite(existing_psnr) and math.isfinite(existing_ssim):
            psnr_list.append(existing_psnr)
            ssim_list.append(existing_ssim)
            src_list.append("manifest")
            continue

        stego_path = Path(str(row["filepath"]))
        explicit_cover = _clean_meta_str(row.get("cover_path"))
        if not explicit_cover:
            gid = _clean_meta_str(row.get("group_id"))
            bcid = _clean_meta_str(row.get("base_cover_id"))
            matched_cov = cover_by_group.get(gid) if gid else None
            if matched_cov is None and bcid:
                for ds_col in ("dataset", "source_dataset"):
                    ds_val = _clean_meta_str(row.get(ds_col))
                    if ds_val and (ds_val, bcid) in cover_by_ds_id:
                        matched_cov = cover_by_ds_id[(ds_val, bcid)]
                        break
            if matched_cov is not None:
                explicit_cover = str(matched_cov)
        cover_file = _find_matching_cover_file(stego_path, explicit_cover=explicit_cover)

        if cover_file is not None and stego_path.exists():
            try:
                cover_rgb = load_image_rgb(cover_file)
                stego_rgb = load_image_rgb(stego_path)
                psnr_val, ssim_val = compute_psnr_ssim_pair(cover_rgb, stego_rgb)
                psnr_list.append(psnr_val)
                ssim_list.append(ssim_val)
                src_list.append("cover_pair")
                continue
            except Exception as exc:
                LOGGER.warning("Cover-stego PSNR/SSIM failed for %s: %s", stego_path, exc)

        # Fallback: read sibling imageData*.csv when no cover file exists
        csv_psnr, csv_ssim, csv_src = csv_index.lookup(
            stego_path, regime=str(row.get("regime", ""))
        )
        final_psnr = existing_psnr if math.isfinite(existing_psnr) else csv_psnr
        final_ssim = existing_ssim if math.isfinite(existing_ssim) else csv_ssim
        psnr_list.append(final_psnr)
        ssim_list.append(final_ssim)
        src_list.append(csv_src if (math.isfinite(final_psnr) or math.isfinite(final_ssim)) else "unavailable")

    out["psnr"] = psnr_list
    out["ssim"] = ssim_list
    out["psnr_source"] = src_list
    return out


# ---------------------------------------------------------------------------
# Summary Metrics & Plotting
# ---------------------------------------------------------------------------


def _compute_group_metrics(
    sub_df: pd.DataFrame,
    scope: str,
    split_name: str,
    group_name: str,
    score_col: str = "effnet_score",
    threshold: float = 0.5,
) -> Dict[str, Any]:
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score

    y_true = sub_df["label"].to_numpy(dtype=np.int64)
    y_score = sub_df[score_col].to_numpy(dtype=np.float64)
    n_total = int(len(sub_df))
    n_cover = int(np.sum(y_true == 0))
    n_stego = int(np.sum(y_true == 1))

    roc_auc = safe_roc_auc(y_true, y_score)
    w_auc = alaska_weighted_auc(y_true, y_score)

    valid = np.isfinite(y_score)
    if np.sum(valid) > 0 and np.unique(y_true[valid]).size >= 2:
        ap = float(average_precision_score(y_true[valid], y_score[valid]))
    else:
        ap = float("nan")

    if np.sum(valid) > 0:
        y_pred = (y_score[valid] >= threshold).astype(np.int64)
        acc = float(accuracy_score(y_true[valid], y_pred))
        f1 = float(f1_score(y_true[valid], y_pred, zero_division=0))
    else:
        acc = float("nan")
        f1 = float("nan")

    stego_rows = sub_df[sub_df["label"] == 1]
    psnrs = (
        pd.to_numeric(stego_rows["psnr"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if "psnr" in stego_rows.columns
        else np.empty(0)
    )
    ssims = (
        pd.to_numeric(stego_rows["ssim"], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if "ssim" in stego_rows.columns
        else np.empty(0)
    )

    psnr_sources = (
        sorted(set(str(s) for s in stego_rows["psnr_source"].dropna() if s != "cover"))
        if "psnr_source" in stego_rows.columns
        else []
    )

    fam_acc = float("nan")
    if "effnet_pred_family" in sub_df.columns and "family" in sub_df.columns:
        fam_acc = compute_family_accuracy(sub_df["family"], sub_df["effnet_pred_family"])

    return {
        "scope": scope,
        "split": split_name,
        "group": group_name,
        "n_total": n_total,
        "n_cover": n_cover,
        "n_stego": n_stego,
        "roc_auc": roc_auc,
        "weighted_auc": w_auc,
        "ap_score": ap,
        "accuracy": acc,
        "f1_score": f1,
        "family_accuracy": fam_acc,
        "mean_psnr": float(np.mean(psnrs)) if psnrs.size > 0 else float("nan"),
        "std_psnr": float(np.std(psnrs)) if psnrs.size > 0 else float("nan"),
        "mean_ssim": float(np.mean(ssims)) if ssims.size > 0 else float("nan"),
        "std_ssim": float(np.std(ssims)) if ssims.size > 0 else float("nan"),
        "psnr_source": "+".join(psnr_sources) if psnr_sources else "",
    }


def _select_regime_subset(df_split: pd.DataFrame, regime: str) -> pd.DataFrame:
    """Pair stego rows for ``regime`` with covers from the same dataset(s) in ``df_split``."""
    stego = df_split[(df_split["label"] == 1) & (df_split["regime"] == regime)]
    if stego.empty:
        return stego
    stego_datasets = set(stego["dataset"].unique())
    covers = df_split[(df_split["label"] == 0) & (df_split["dataset"].isin(stego_datasets))]
    if covers.empty:
        covers = df_split[df_split["label"] == 0]
    return pd.concat([covers, stego], ignore_index=True)


def plot_effnet_psnr_ssim_vs_auc(
    regime_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot PSNR and SSIM vs. EfficientNet-B2 ROC-AUC across regimes and save PNG."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    valid_psnr = regime_df.dropna(subset=["mean_psnr", "roc_auc"]).copy()
    valid_ssim = regime_df.dropna(subset=["mean_ssim", "roc_auc"]).copy()

    # Non-overlapping annotation offsets (dx, dy, ha) keyed by regime
    regime_offsets: Dict[str, Tuple[float, float, str]] = {
        "SSB-4": (14.0, -22.0, "left"),
        "LSB": (-14.0, 18.0, "right"),
        "0.4 bpp": (-20.0, 22.0, "right"),
        "0.2 bpp": (20.0, -18.0, "left"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), sharey=True)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], valid_psnr, "mean_psnr", "Mean PSNR (dB)", "PSNR vs. EfficientNet-B2 AUC"),
        (axes[1], valid_ssim, "mean_ssim", "Mean SSIM", "SSIM vs. EfficientNet-B2 AUC"),
    ]

    for ax, sub, xcol, xlabel, title in panels:
        ax.set_facecolor("#fafafa")
        ax.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        ax.grid(True, linestyle=":", color="#cbd5e1", alpha=0.8)

        if not sub.empty:
            sub = sub.sort_values(by=xcol)
            xs = sub[xcol].to_numpy(dtype=np.float64)
            ys = sub["roc_auc"].to_numpy(dtype=np.float64)
            ax.plot(xs, ys, color="#2563eb", alpha=0.35, linewidth=1.5, zorder=2)
            ax.scatter(
                xs,
                ys,
                s=105,
                color="#2563eb",
                edgecolors="white",
                linewidths=1.4,
                zorder=4,
                label="EfficientNet-B2",
            )

            x_min, x_max = float(np.min(xs)), float(np.max(xs))
            x_span = max(x_max - x_min, 1e-3 if xcol == "mean_ssim" else 5.0)
            ax.set_xlim(x_min - 0.14 * x_span, x_max + 0.30 * x_span)

            for _, row in sub.iterrows():
                rg = str(row["group"])
                dx, dy, ha = regime_offsets.get(rg, (12.0, 14.0, "left"))
                ax.annotate(
                    f"{rg}\n(AUC={row['roc_auc']:.3f})",
                    xy=(float(row[xcol]), float(row["roc_auc"])),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va="center",
                    fontsize=8.8,
                    fontweight="semibold",
                    color="#1e293b",
                    bbox=dict(
                        boxstyle="round,pad=0.28",
                        facecolor="white",
                        edgecolor="#cbd5e1",
                        alpha=0.92,
                    ),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color="#64748b",
                        lw=0.9,
                        alpha=0.8,
                        shrinkA=2,
                        shrinkB=5,
                        connectionstyle="arc3,rad=0.12",
                    ),
                    zorder=5,
                )
        else:
            ax.text(
                0.5,
                0.5,
                f"No finite {xcol} data available",
                transform=ax.transAxes,
                ha="center",
                va="center",
                color="#64748b",
            )

        ax.set_xlabel(xlabel, fontsize=11, fontweight="semibold", color="#1e293b")
        ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a", pad=10)
        ax.set_ylim(0.42, 1.06)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#e2e8f0")

    axes[0].set_ylabel("ROC-AUC", fontsize=11, fontweight="semibold", color="#1e293b")
    fig.suptitle(
        "StegShield EfficientNet-B2: Image Distortion (PSNR / SSIM) vs. Detectability",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def evaluate_efficientnet(
    manifest_path: Optional[str | Path] = None,
    checkpoint_path: Optional[str | Path] = None,
    artifacts_dir: Optional[str | Path] = None,
    device: str = "auto",
    batch_size: int = 32,
    img_size: Optional[int] = None,
    max_samples_per_split: Optional[int] = None,
    include_recompressed_qf_if_missing: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run full EfficientNet-B2 evaluation on ``test`` and ``ood_test`` (ALASKA2).

    Returns ``(report_df, predictions_df)`` and saves ``artifacts/eval_report.csv``
    and ``artifacts/psnr_vs_auc.png``.
    """
    art_dir = ensure_artifacts_dir(artifacts_dir)
    manifest = load_manifest(manifest_path)
    manifest_dir = Path(manifest.attrs.get("manifest_dir", "."))

    eval_splits = ["test", "ood_test"]
    split_frames: List[pd.DataFrame] = []
    for sp in eval_splits:
        sub = manifest[manifest["split"] == sp].copy()
        if sub.empty:
            continue
        if max_samples_per_split is not None and len(sub) > max_samples_per_split:
            sub = sub.sample(n=max_samples_per_split, random_state=42).reset_index(drop=True)
        split_frames.append(sub)

    if not split_frames:
        raise ValueError(
            "Manifest contains neither split=='test' nor split=='ood_test' rows."
        )

    eval_df = pd.concat(split_frames, ignore_index=True)

    # Infer JPEG QF from filename / quantization table when manifest QF is missing
    inferred_qfs = []
    for qf_val, fp in zip(eval_df["qf"], eval_df["filepath"]):
        if pd.notna(qf_val):
            inferred_qfs.append(float(qf_val))
        else:
            est = estimate_jpeg_qf(fp)
            inferred_qfs.append(float(est) if est is not None else float("nan"))
    eval_df["qf"] = inferred_qfs

    # Attach PSNR & SSIM (direct cover comparison or sibling imageData*.csv fallback)
    eval_df = attach_psnr_ssim_metrics(eval_df, manifest_dir=manifest_dir, full_manifest=manifest)

    # Load EfficientNet-B2 and run inference
    bundle = load_efficientnet_b2(
        checkpoint_path=checkpoint_path,
        device=device,
        img_size=img_size,
    )
    scores, pred_families = score_efficientnet_b2(
        eval_df["filepath"].tolist(),
        bundle=bundle,
        batch_size=batch_size,
    )
    eval_df["effnet_score"] = scores
    eval_df["effnet_pred_family"] = pred_families

    report_rows: List[Dict[str, Any]] = []

    # 1. Overall AUCs per split (test, ood_test)
    for sp in eval_splits:
        sp_df = eval_df[eval_df["split"] == sp]
        if sp_df.empty:
            continue
        label_name = "ALASKA2 (ood_test)" if sp == "ood_test" else "In-Domain (test)"
        report_rows.append(_compute_group_metrics(sp_df, "overall", sp, label_name))

    if len(split_frames) > 1:
        report_rows.append(
            _compute_group_metrics(eval_df, "overall", "test+ood_test", "All Evaluated Splits")
        )

    # 2. Per-dataset AUCs
    for sp in eval_splits:
        sp_df = eval_df[eval_df["split"] == sp]
        if sp_df.empty:
            continue
        for ds_name, ds_df in sp_df.groupby("dataset", sort=True):
            report_rows.append(
                _compute_group_metrics(ds_df, "per_dataset", sp, str(ds_name))
            )

    # 3. Per-QF (75 / 90 / 95) AUCs
    test_df = eval_df[eval_df["split"] == "test"]
    for qf in JPEG_QFS:
        found_natural = False
        for sp in eval_splits:
            sp_df = eval_df[eval_df["split"] == sp]
            if sp_df.empty:
                continue
            qf_df = sp_df[sp_df["qf"].round() == qf]
            if not qf_df.empty and qf_df["label"].nunique() >= 2:
                found_natural = True
                report_rows.append(
                    _compute_group_metrics(qf_df, "per_qf", sp, f"QF {qf}")
                )

        if not found_natural and include_recompressed_qf_if_missing and not test_df.empty:
            q_scores, q_fams = score_efficientnet_b2(
                test_df["filepath"].tolist(),
                bundle=bundle,
                batch_size=batch_size,
                jpeg_quality=qf,
            )
            q_df = test_df.copy()
            q_df["effnet_score"] = q_scores
            q_df["effnet_pred_family"] = q_fams
            report_rows.append(
                _compute_group_metrics(q_df, "per_qf_recompressed", "test", f"QF {qf}")
            )

    # 4. Per-regime PSNR / SSIM vs. AUC across 0.2 bpp, 0.4 bpp, LSB, SSB-4 (+ extras)
    primary_df = test_df if not test_df.empty else eval_df
    observed_regimes = [
        r for r in primary_df.loc[primary_df["label"] == 1, "regime"].unique().tolist()
        if r and r not in ("Cover", "Unknown")
    ]
    ordered_regimes = list(CANONICAL_REGIMES) + [
        r for r in sorted(observed_regimes) if r not in CANONICAL_REGIMES
    ]

    regime_rows: List[Dict[str, Any]] = []
    for rg in ordered_regimes:
        sub_rg = _select_regime_subset(primary_df, rg)
        split_used = "test" if not test_df.empty else "ood_test"
        if sub_rg.empty and not eval_df.empty:
            sub_rg = _select_regime_subset(eval_df, rg)
            split_used = "test+ood_test"
        if sub_rg.empty:
            continue
        row_metrics = _compute_group_metrics(sub_rg, "per_regime", split_used, rg)
        report_rows.append(row_metrics)
        if rg in CANONICAL_REGIMES:
            regime_rows.append(row_metrics)

    # If canonical regimes were absent in test, plot any observed regimes instead
    if not regime_rows:
        regime_rows = [r for r in report_rows if r["scope"] == "per_regime"]

    report_df = pd.DataFrame(report_rows)
    report_csv = art_dir / "eval_report.csv"
    report_df.to_csv(report_csv, index=False)
    LOGGER.info("Saved EfficientNet-B2 evaluation report to %s", report_csv)

    regime_plot_df = pd.DataFrame(regime_rows)
    plot_path = art_dir / "psnr_vs_auc.png"
    plot_effnet_psnr_ssim_vs_auc(regime_plot_df, plot_path)
    LOGGER.info("Saved PSNR/SSIM vs. AUC plot to %s", plot_path)

    return report_df, eval_df


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate StegShield EfficientNet-B2 on test and ALASKA2 ood_test splits."
    )
    parser.add_argument("--manifest", type=str, default=None, help="Path to dataset manifest CSV.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to EfficientNet-B2 checkpoint.")
    parser.add_argument("--artifacts-dir", type=str, default=None, help="Output directory (default: artifacts/).")
    parser.add_argument("--device", type=str, default="auto", help="Torch device (auto, cuda, cpu).")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size.")
    parser.add_argument("--img-size", type=int, default=None, help="Override model input resolution.")
    parser.add_argument(
        "--max-samples-per-split",
        type=int,
        default=None,
        help="Optional cap per split for fast smoke runs.",
    )
    parser.add_argument(
        "--no-recompressed-qf",
        action="store_true",
        help="Skip JPEG 75/90/95 recompression fallback when manifest lacks natural QF tags.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    report_df, _ = evaluate_efficientnet(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint,
        artifacts_dir=args.artifacts_dir,
        device=args.device,
        batch_size=args.batch_size,
        img_size=args.img_size,
        max_samples_per_split=args.max_samples_per_split,
        include_recompressed_qf_if_missing=not args.no_recompressed_qf,
    )
    print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()

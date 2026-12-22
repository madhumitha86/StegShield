"""EfficientNet-B2 dual-head steganalysis model, loss, ALASKA2 metric, and inference helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MODEL_CHECKPOINT_PATH, NUM_CLASSES


def _to_1d_numpy(values: Any, dtype: np.dtype = np.float64) -> np.ndarray:
    """Convert a tensor, array, or sequence into a contiguous 1-D NumPy array."""
    if isinstance(values, torch.Tensor):
        arr = values.detach().cpu().numpy()
    else:
        arr = np.asarray(values)
    return np.ascontiguousarray(arr.ravel(), dtype=dtype)


def _compute_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute full ROC curve (fpr, tpr) matching sklearn drop_intermediate=False semantics."""
    # Stable descending sort so ties preserve deterministic ordering.
    order = np.argsort(y_score, kind="mergesort")[::-1]
    y_sorted = y_true[order]
    s_sorted = y_score[order]

    # Evaluate only at the last index of each tied score group (matches sklearn.metrics.roc_curve).
    distinct_indices = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.concatenate([distinct_indices, np.array([y_sorted.size - 1])])

    tps = np.cumsum(y_sorted, dtype=np.float64)[threshold_idxs]
    fps = (1 + threshold_idxs).astype(np.float64) - tps

    total_pos = tps[-1]
    total_neg = fps[-1]

    tpr = np.concatenate([np.array([0.0]), tps / total_pos])
    fpr = np.concatenate([np.array([0.0]), fps / total_neg])
    return fpr, tpr


def _validate_binary_roc_inputs(
    y_true: Any,
    y_score: Any,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Validate binary labels and scores; return ``None`` if fewer than 2 classes are present."""
    labels_raw = _to_1d_numpy(y_true, dtype=np.float64)
    scores = _to_1d_numpy(y_score, dtype=np.float64)

    if labels_raw.size != scores.size:
        raise ValueError(
            f"y_true and y_score must have the same length, got {labels_raw.size} and {scores.size}."
        )
    if labels_raw.size == 0:
        return None
    if not np.all(np.isfinite(labels_raw)):
        raise ValueError("y_true contains non-finite values.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score contains non-finite values.")

    unique_labels = np.unique(labels_raw)
    if not np.all(np.isin(unique_labels, [0.0, 1.0])):
        raise ValueError(
            f"y_true must contain binary labels in {{0, 1}}, got {unique_labels.tolist()}."
        )
    if unique_labels.size < 2:
        return None

    return labels_raw.astype(np.int64), scores


def alaska_weighted_auc(
    y_true: Any,
    y_score: Any,
    tpr_thresholds: Sequence[float] = (0.0, 0.4, 1.0),
    weights: Sequence[float] = (2.0, 1.0),
) -> float:
    """Compute the exact ALASKA2 weighted ROC AUC with piecewise linear band interpolation.

    Integrates ``(1 - FPR(TPR))`` across each TPR band ``[y_min, y_max]`` by clipping
    every non-horizontal ROC segment to the band and linearly interpolating FPR at the
    clipped endpoints. This avoids the empty-mask failure on small or perfect ROC curves
    where no discrete ROC vertex falls strictly inside a band.

    Returns ``float('nan')`` when fewer than two classes are present.
    """
    validated = _validate_binary_roc_inputs(y_true, y_score)
    if validated is None:
        return float("nan")
    labels, scores = validated

    thresholds = np.asarray(tpr_thresholds, dtype=np.float64)
    band_weights = np.asarray(weights, dtype=np.float64)

    if thresholds.ndim != 1 or thresholds.size < 2:
        raise ValueError("tpr_thresholds must be a 1-D sequence with at least 2 entries.")
    if band_weights.ndim != 1 or band_weights.size != thresholds.size - 1:
        raise ValueError("weights must have length len(tpr_thresholds) - 1.")
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError("tpr_thresholds must be strictly increasing.")
    if thresholds[0] < 0.0 or thresholds[-1] > 1.0:
        raise ValueError("tpr_thresholds values must lie within [0.0, 1.0].")
    if np.any(band_weights < 0):
        raise ValueError("weights must be non-negative.")

    band_heights = np.diff(thresholds)
    normalization = float(np.dot(band_heights, band_weights))
    if normalization <= 0.0:
        raise ValueError("Sum of weighted TPR band heights must be strictly positive.")

    fpr, tpr = _compute_roc_curve(labels, scores)

    # Filter to segments with positive vertical span (horizontal segments contribute 0 dTPR).
    dy = tpr[1:] - tpr[:-1]
    dx = fpr[1:] - fpr[:-1]
    valid = dy > 0.0
    y0 = tpr[:-1][valid]
    y1 = tpr[1:][valid]
    x0 = fpr[:-1][valid]
    x1 = fpr[1:][valid]
    dy = dy[valid]
    dx = dx[valid]

    weighted_area = 0.0
    for idx, weight in enumerate(band_weights):
        y_min = thresholds[idx]
        y_max = thresholds[idx + 1]

        a = np.maximum(y0, y_min)
        b = np.minimum(y1, y_max)
        overlap = b - a
        active = overlap > 0.0
        if not np.any(active):
            continue

        # Linearly interpolate FPR at the clipped TPR endpoints [a, b].
        x_a = x0[active] + ((a[active] - y0[active]) / dy[active]) * dx[active]
        x_b = x0[active] + ((b[active] - y0[active]) / dy[active]) * dx[active]

        # Exact integral of (1 - x(y)) dy over [a, b] via trapezoid rule (exact for linear x).
        band_area = float(np.sum(overlap[active] * (1.0 - 0.5 * (x_a + x_b))))
        weighted_area += float(weight) * band_area

    return float(np.clip(weighted_area / normalization, 0.0, 1.0))


def compute_roc_auc_safe(
    y_true: Any,
    y_score: Any,
    default: float = float("nan"),
) -> float:
    """Compute standard ROC AUC safely, returning ``default`` if undefined (single-class/empty)."""
    validated = _validate_binary_roc_inputs(y_true, y_score)
    if validated is None:
        return float(default)
    labels, scores = validated

    fpr, tpr = _compute_roc_curve(labels, scores)
    auc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))
    return float(np.clip(auc, 0.0, 1.0))


class EfficientNetB2Stego(nn.Module):
    """Dual-head EfficientNet-B2 classifier for binary and multi-class steganalysis.

    Outputs a dictionary with:
        - ``binary_logit``: raw cover-vs-stego logit, shape ``[B]``
        - ``stego_prob``: sigmoid probability of stego, shape ``[B]`` in ``[0, 1]``
        - ``stego_risk_score``: percentage risk score, shape ``[B]`` in ``[0, 100]``
        - ``class_logits``: multi-class logits, shape ``[B, num_classes]``
        - ``class_probs``: softmax class probabilities, shape ``[B, num_classes]``
        - ``predicted_class``: argmax class index, shape ``[B]`` (int64)
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        drop_rate: float = 0.3,
        drop_path_rate: float = 0.2,
        in_chans: int = 3,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone = timm.create_model(
            "efficientnet_b2",
            pretrained=pretrained,
            num_classes=0,
            in_chans=in_chans,
            drop_path_rate=drop_path_rate,
        )
        if not hasattr(self.backbone, "conv_head"):
            raise AttributeError("EfficientNet-B2 backbone is missing expected 'conv_head' layer.")

        self.feat_dim = int(self.backbone.num_features)
        self.head_dropout = nn.Dropout(p=float(drop_rate))
        self.binary_head = nn.Linear(self.feat_dim, 1)
        self.multiclass_head = nn.Linear(self.feat_dim, self.num_classes)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return ``backbone.conv_head`` as the Grad-CAM target convolutional layer."""
        return self.backbone.conv_head

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        features = self.head_dropout(features)

        binary_logit = self.binary_head(features).squeeze(-1)
        stego_prob = torch.sigmoid(binary_logit)
        stego_risk_score = stego_prob * 100.0

        class_logits = self.multiclass_head(features)
        class_probs = F.softmax(class_logits, dim=-1)
        predicted_class = torch.argmax(class_probs, dim=-1)

        return {
            "binary_logit": binary_logit,
            "stego_prob": stego_prob,
            "stego_risk_score": stego_risk_score,
            "class_logits": class_logits,
            "class_probs": class_probs,
            "predicted_class": predicted_class,
        }


class StegShieldLoss(nn.Module):
    """Combined label-smoothed BCEWithLogitsLoss + CrossEntropyLoss for dual-head training."""

    def __init__(
        self,
        binary_weight: float = 1.0,
        class_weight: float = 1.0,
        binary_label_smoothing: float = 0.05,
        class_label_smoothing: float = 0.05,
        pos_weight: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if not (0.0 <= binary_label_smoothing < 1.0):
            raise ValueError(
                f"binary_label_smoothing must be in [0, 1), got {binary_label_smoothing}."
            )
        if not (0.0 <= class_label_smoothing < 1.0):
            raise ValueError(
                f"class_label_smoothing must be in [0, 1), got {class_label_smoothing}."
            )

        self.binary_weight = float(binary_weight)
        self.class_weight = float(class_weight)
        self.binary_label_smoothing = float(binary_label_smoothing)
        self.class_label_smoothing = float(class_label_smoothing)

        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        self.ce = nn.CrossEntropyLoss(
            weight=class_weights,
            label_smoothing=self.class_label_smoothing,
        )

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        binary_targets: torch.Tensor,
        class_targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        binary_logit = outputs["binary_logit"].reshape(-1)
        class_logits = outputs["class_logits"]

        bin_t = binary_targets.to(device=binary_logit.device, dtype=binary_logit.dtype).reshape(-1)
        if self.binary_label_smoothing > 0.0:
            eps = self.binary_label_smoothing
            bin_t = bin_t * (1.0 - eps) + 0.5 * eps

        cls_t = class_targets.to(device=class_logits.device, dtype=torch.long).reshape(-1)

        binary_loss = self.bce(binary_logit, bin_t)
        class_loss = self.ce(class_logits, cls_t)
        total_loss = self.binary_weight * binary_loss + self.class_weight * class_loss

        return {
            "loss": total_loss,
            "binary_loss": binary_loss,
            "class_loss": class_loss,
        }


def predict_batch(
    model: nn.Module,
    images: torch.Tensor,
    device: Optional[Union[str, torch.device]] = None,
    use_tta: bool = False,
) -> Dict[str, torch.Tensor]:
    """Run inference on a batch tensor with optional lossless 4-way dihedral TTA.

    When ``use_tta=True``, averages predictions across 4 exact pixel-preserving
    D4 symmetries: identity, horizontal flip, vertical flip, and 180-deg rotation.
    """
    if device is None:
        try:
            target_device = next(model.parameters()).device
        except StopIteration:
            target_device = torch.device("cpu")
    else:
        target_device = torch.device(device)

    batch = images.to(device=target_device, non_blocking=True)
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            if not use_tta:
                return model(batch)

            views = (
                batch,
                torch.flip(batch, dims=(3,)),
                torch.flip(batch, dims=(2,)),
                torch.flip(batch, dims=(2, 3)),
            )

            binary_logits_sum: Optional[torch.Tensor] = None
            stego_probs_sum: Optional[torch.Tensor] = None
            class_logits_sum: Optional[torch.Tensor] = None
            class_probs_sum: Optional[torch.Tensor] = None

            for view in views:
                out = model(view)
                if binary_logits_sum is None:
                    binary_logits_sum = out["binary_logit"]
                    stego_probs_sum = out["stego_prob"]
                    class_logits_sum = out["class_logits"]
                    class_probs_sum = out["class_probs"]
                else:
                    binary_logits_sum = binary_logits_sum + out["binary_logit"]
                    stego_probs_sum = stego_probs_sum + out["stego_prob"]
                    class_logits_sum = class_logits_sum + out["class_logits"]
                    class_probs_sum = class_probs_sum + out["class_probs"]

            n_views = float(len(views))
            assert binary_logits_sum is not None
            assert stego_probs_sum is not None
            assert class_logits_sum is not None
            assert class_probs_sum is not None

            avg_binary_logit = binary_logits_sum / n_views
            avg_stego_prob = stego_probs_sum / n_views
            avg_class_logits = class_logits_sum / n_views
            avg_class_probs = class_probs_sum / n_views

            return {
                "binary_logit": avg_binary_logit,
                "stego_prob": avg_stego_prob,
                "stego_risk_score": avg_stego_prob * 100.0,
                "class_logits": avg_class_logits,
                "class_probs": avg_class_probs,
                "predicted_class": torch.argmax(avg_class_probs, dim=-1),
            }
    finally:
        if was_training:
            model.train()


def _strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip ``module.`` prefix added by DataParallel / DistributedDataParallel."""
    if not state_dict:
        return state_dict
    if all(key.startswith("module.") for key in state_dict):
        return {key[len("module.") :]: value for key, value in state_dict.items()}
    return state_dict


def load_checkpoint(
    checkpoint_path: Union[str, Path] = MODEL_CHECKPOINT_PATH,
    device: Optional[Union[str, torch.device]] = None,
    num_classes: Optional[int] = NUM_CLASSES,
    pretrained: bool = False,
    strict: bool = True,
    return_metadata: bool = False,
) -> Union[EfficientNetB2Stego, Tuple[EfficientNetB2Stego, Dict[str, Any]]]:
    """Load an ``EfficientNetB2Stego`` checkpoint from disk and set the model to eval mode.

    Supports both raw ``state_dict`` files and training checkpoint dictionaries containing
    ``"model_state_dict"``, ``"state_dict"``, or ``"model"``.
    """
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")

    if device is None:
        map_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        map_device = torch.device(device)

    # Trusted local training checkpoint; weights_only=False supports metadata dicts across PyTorch >=2.6.
    checkpoint = torch.load(str(path), map_location=map_device, weights_only=False)

    metadata: Dict[str, Any] = {}
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
            metadata = {k: v for k, v in checkpoint.items() if k != "state_dict"}
        elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
            state_dict = checkpoint["model"]
            metadata = {k: v for k, v in checkpoint.items() if k != "model"}
        else:
            state_dict = checkpoint
    else:
        raise ValueError(
            f"Unsupported checkpoint object type {type(checkpoint).__name__} in {path}."
        )

    state_dict = _strip_module_prefix(state_dict)

    resolved_num_classes = num_classes
    if resolved_num_classes is None:
        head_weight = state_dict.get("multiclass_head.weight")
        if head_weight is not None and head_weight.ndim == 2:
            resolved_num_classes = int(head_weight.shape[0])
        elif "num_classes" in metadata:
            resolved_num_classes = int(metadata["num_classes"])
        else:
            resolved_num_classes = NUM_CLASSES

    model = EfficientNetB2Stego(
        num_classes=resolved_num_classes,
        pretrained=pretrained,
    )
    model.load_state_dict(state_dict, strict=strict)
    model.to(map_device)
    model.eval()

    if return_metadata:
        return model, metadata
    return model


__all__ = [
    "EfficientNetB2Stego",
    "StegShieldLoss",
    "alaska_weighted_auc",
    "compute_roc_auc_safe",
    "predict_batch",
    "load_checkpoint",
]

EfficientNetStego = EfficientNetB2Stego

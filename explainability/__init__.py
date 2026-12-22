"""Explainability package for StegShield steganography detection."""

from __future__ import annotations

from .heatmap import (
    CAM_FUSION_WEIGHT,
    CAM_NORMALIZATION_FLOOR,
    CNN_FUSION_WEIGHT,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_DISPLAY_SIDE,
    DEFAULT_MAX_TILES,
    DEFAULT_TILE_SIZE,
    KV_ENERGY_FUSION_WEIGHT,
    RESIDUAL_ML_FUSION_WEIGHT,
    compute_tile_grid,
    generate_suspicion_heatmap,
    score_image_tiles,
)

__all__ = [
    "DEFAULT_TILE_SIZE",
    "DEFAULT_MAX_TILES",
    "DEFAULT_MAX_DISPLAY_SIDE",
    "DEFAULT_BATCH_SIZE",
    "CNN_FUSION_WEIGHT",
    "RESIDUAL_ML_FUSION_WEIGHT",
    "CAM_FUSION_WEIGHT",
    "KV_ENERGY_FUSION_WEIGHT",
    "CAM_NORMALIZATION_FLOOR",
    "compute_tile_grid",
    "score_image_tiles",
    "generate_suspicion_heatmap",
]

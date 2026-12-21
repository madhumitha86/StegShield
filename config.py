"""Central configuration for the StegShield capstone project.

Defines canonical repository paths, dataset roles, preprocessing constants,
class taxonomy, risk thresholds, and forensic extractor recommendations.
All filesystem paths are anchored dynamically to ``REPO_ROOT`` or the
``STEGSHIELD_DATA_DIR`` environment variable with no hardcoded host paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Repository & Data Paths
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent

_RAW_DATA_DIR: Path = Path(os.getenv("STEGSHIELD_DATA_DIR", "data/published"))
DATA_DIR: Path = (
    _RAW_DATA_DIR if _RAW_DATA_DIR.is_absolute() else (REPO_ROOT / _RAW_DATA_DIR)
)

PREPROCESSED_DIR: Path = REPO_ROOT / "data" / "preprocessed"
SPLITS_CSV_PATH: Path = REPO_ROOT / "data" / "splits.csv"

# ---------------------------------------------------------------------------
# Artifact Paths
# ---------------------------------------------------------------------------
ARTIFACTS_DIR: Path = REPO_ROOT / "artifacts"

MODEL_CHECKPOINT_PATH: Path = ARTIFACTS_DIR / "efficientnet_b2_stegshield.pth"
CALIBRATED_THRESHOLDS_PATH: Path = ARTIFACTS_DIR / "calibrated_thresholds.json"
EVAL_REPORT_PATH: Path = ARTIFACTS_DIR / "eval_report.csv"
PSNR_VS_AUC_PLOT_PATH: Path = ARTIFACTS_DIR / "psnr_vs_auc.png"
TEXTURE_AUC_REPORT_PATH: Path = ARTIFACTS_DIR / "texture_auc_report.csv"
RESIDUAL_ML_MODEL_PATH: Path = ARTIFACTS_DIR / "residual_ml_model.joblib"
GAP_BENCHMARK_REPORT_PATH: Path = ARTIFACTS_DIR / "gap_benchmark_report.csv"
CSM_QF_REPORT_PATH: Path = ARTIFACTS_DIR / "csm_qf_report.csv"
GAP_COMPARISON_PLOT_PATH: Path = ARTIFACTS_DIR / "gap_comparison.png"
SCAN_HISTORY_DB_PATH: Path = ARTIFACTS_DIR / "scan_history.db"
SCAN_CAPTURES_DIR: Path = ARTIFACTS_DIR / "scan_captures"

# ---------------------------------------------------------------------------
# Image Preprocessing & Reproducibility Constants
# ---------------------------------------------------------------------------
IMAGE_SIZE: tuple[int, int] = (256, 256)
NUM_CHANNELS: int = 3
RANDOM_SEED: int = 42

SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".png",
    ".jpg",
    ".jpeg",
    ".pgm",
    ".ppm",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
)

# ---------------------------------------------------------------------------
# Class Taxonomy & Risk Thresholds
# ---------------------------------------------------------------------------
CLASS_NAMES: dict[int, str] = {
    0: "Clean",
    1: "Sequential LSB",
    2: "Multi-Bit SSB",
    3: "Adaptive S-UNIWARD",
}
NUM_CLASSES: int = len(CLASS_NAMES)

DEFAULT_THRESHOLDS: dict[str, float] = {
    "medium_risk": 0.40,
    "high_risk": 0.75,
}

# ---------------------------------------------------------------------------
# Canonical Splits CSV Schema
# ---------------------------------------------------------------------------
SPLITS_CSV_COLUMNS: tuple[str, ...] = (
    "image_path",
    "processed_path",
    "source_dataset",
    "base_cover_id",
    "group_id",
    "label",
    "class_name",
    "is_stego",
    "split",
    "stego_algorithm",
    "payload_bpp",
    "jpeg_qf",
    "camera_model",
    "orig_width",
    "orig_height",
    "orig_mode",
)

# ---------------------------------------------------------------------------
# Published Dataset Roles & Metadata Specifications
# ---------------------------------------------------------------------------
DATASET_ROLES: dict[str, dict[str, Any]] = {
    "stego_images_dataset": {
        "role": "train_eval",
        "classes": [0, 1],
        "algorithms": ["clean", "sequential_lsb"],
        "folder_aliases": [
            "stego_images_dataset",
            "stego-images-dataset",
            "Stego_Images_Dataset",
            "stego_images",
        ],
        "description": (
            "Published cover and sequential LSB stego dataset spanning "
            "Classes 0 (Clean) and 1 (Sequential LSB)."
        ),
    },
    "bossbase_s_uniward": {
        "role": "train_eval",
        "classes": [0, 3],
        "payload_bpps": [0.2, 0.4],
        "algorithms": ["clean", "s-uniward"],
        "subdirs": {
            "cover": "BOSSbase_256",
            "suni_02": "SUNI_02",
            "suni_04": "SUNI_04",
        },
        "folder_aliases": [
            "bossbase_s_uniward",
            "bossbase-s-uniward",
            "BOSSbase_S_UNIWARD",
            "bossbase_suniward",
            "bossbase",
        ],
        "description": (
            "Published BOSSbase 256x256 covers and Adaptive S-UNIWARD stego "
            "images at 0.2 and 0.4 bpp spanning Classes 0 and 3."
        ),
    },
    "digital_steganography": {
        "role": "train_eval",
        "classes": [0, 2],
        "algorithms": ["clean", "ssb4", "ssbn"],
        "folder_aliases": [
            "digital_steganography",
            "digital-steganography",
            "Digital_Steganography",
        ],
        "description": (
            "Published Digital Steganography dataset with cover images and "
            "Multi-Bit SSB (ssb4 / ssbn) stego images spanning Classes 0 and 2."
        ),
    },
    "reveal": {
        "role": "train_eval",
        "classes": [0, 1, 2, 3],
        "metadata_files": {
            "camera_info": "CameraInfo.csv",
            "tools_run_info": "ToolsRunInfo.xlsx",
        },
        "excluded_dirs": ["creation"],
        "folder_aliases": [
            "reveal",
            "REVEAL",
            "reveal_dataset",
        ],
        "description": (
            "Published REVEAL steganography dataset spanning Classes 0..3 with "
            "CameraInfo.csv and ToolsRunInfo.xlsx metadata; creation/ scripts "
            "are strictly excluded."
        ),
    },
    "alaska2": {
        "role": "ood_test",
        "split_override": "ood_test",
        "classes": [0, 3],
        "algorithms": ["Cover", "JMiPOD", "JUNIWARD", "UERD"],
        "jpeg_qfs": [75, 90, 95],
        "folder_aliases": [
            "alaska2",
            "ALASKA2",
            "alaska2-image-steganalysis",
            "alaska2_image_steganalysis",
        ],
        "description": (
            "Published ALASKA2 JPEG steganalysis dataset reserved STRICTLY for "
            "ood_test (Cover-Source Mismatch / JPEG QF evaluation) across "
            "Cover, JMiPOD, JUNIWARD, and UERD at QF 75, 90, and 95."
        ),
    },
}

# ---------------------------------------------------------------------------
# Forensic Extractor & Containment Recommendations (Classes 0..3)
# ---------------------------------------------------------------------------
EXTRACTOR_RECOMMENDATIONS: dict[int, dict[str, Any]] = {
    0: {
        "class_name": CLASS_NAMES[0],
        "action": "No Extraction Required",
        "quarantine_required": False,
        "warning": None,
        "summary": (
            "No steganographic embedding detected above risk threshold. "
            "No payload extraction or quarantine action is required."
        ),
        "commands": [],
    },
    1: {
        "class_name": CLASS_NAMES[1],
        "action": "Sequential LSB Payload Extraction",
        "quarantine_required": False,
        "warning": None,
        "summary": (
            "Detected sequential LSB spatial embedding. Run automated LSB "
            "bit-plane scanners and visual bit-plane inspection on a copy."
        ),
        "commands": [
            "zsteg -a {image_path}",
            "zsteg -E 'b1,rgb,lsb,xy' {image_path} > extracted_lsb.bin",
            "stegsolve {image_path}",
        ],
    },
    2: {
        "class_name": CLASS_NAMES[2],
        "action": "Multi-Bit SSB Extraction & Bit-Plane Forensics",
        "quarantine_required": False,
        "warning": None,
        "summary": (
            "Detected multi-bit spatial steganography (SSB-4 / SSB-n). "
            "Perform exhaustive multi-bit-plane sweeps and export bit planes."
        ),
        "commands": [
            "zsteg -a --all {image_path}",
            "python3 -m forensics.payload_extractor --input {image_path} --save-bitplanes bitplanes/",
        ],
    },
    3: {
        "class_name": CLASS_NAMES[3],
        "action": "Quarantine & Forensic Preservation",
        "quarantine_required": True,
        "warning": (
            "QUARANTINE WARNING: Adaptive content-aware steganography "
            "(e.g., S-UNIWARD / syndrome-trellis coded embedding) cannot be "
            "reliably extracted without the embedding key and distortion "
            "cost function. Preserve forensic integrity, restrict file "
            "permissions, and isolate the artifact for incident response."
        ),
        "summary": (
            "Do not re-encode or modify the file. Record a cryptographic "
            "SHA-256 manifest and lock the artifact to read-only permissions."
        ),
        "commands": [
            "sha256sum {image_path} > quarantine_manifest.sha256",
            "chmod 400 {image_path}",
        ],
    },
}


def format_extractor_commands(class_id: int, image_path: str | Path) -> list[str]:
    """Return formatted forensic command templates for a predicted class ID."""
    recommendation = EXTRACTOR_RECOMMENDATIONS.get(class_id)
    if recommendation is None:
        raise KeyError(f"Unknown StegShield class_id: {class_id!r}")
    path_str = str(image_path)
    return [cmd.format(image_path=path_str) for cmd in recommendation["commands"]]

"""Published dataset scanner, lossless preprocessor, and group-aware splitter.

Scans whichever published StegShield datasets are present under ``config.DATA_DIR``:
  - ``stego_images_dataset`` (Classes 0, 1: Clean, Sequential LSB)
  - ``bossbase_s_uniward``   (Classes 0, 3: BOSSbase_256, SUNI_02, SUNI_04)
  - ``digital_steganography`` (Classes 0, 2: Clean, Multi-Bit SSB ssb4/ssbn)
  - ``reveal``               (Classes 0..3 with CameraInfo.csv & ToolsRunInfo.xlsx;
                              ``creation/`` is strictly excluded and never executed)
  - ``alaska2``              (STRICTLY ``ood_test``: Cover, JMiPOD, JUNIWARD, UERD
                              across JPEG QF 75 / 90 / 95)

Preprocessing strictly forbids spatial resizing or interpolation because resampling
destroys steganographic pixel/LSB/residual statistics. Images smaller than 256x256
are rejected; larger images are exact center-cropped to 256x256 RGB uint8.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import logging
import os
import posixpath
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional progress bar fallback

    def tqdm(iterable: Any, **_kwargs: Any) -> Any:
        return iterable


# Ensure repository root is importable whether invoked as `python -m data.prepare_splits`
# or `python data/prepare_splits.py`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------
_IMAGE_EXT_SET: frozenset[str] = frozenset(
    ext.lower() for ext in config.SUPPORTED_IMAGE_EXTENSIONS
)
_IGNORED_DIR_NAMES: frozenset[str] = frozenset(
    {"__macosx", ".git", ".ipynb_checkpoints", "__pycache__"}
)

# Standard JPEG Annex K (IJG / libjpeg) luminance quantization base table
# in natural 8x8 row-major order (matches Pillow's `Image.quantization[0]`).
_IJG_LUMINANCE_BASE: tuple[int, ...] = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)


def _build_ijg_luminance_tables() -> dict[int, tuple[int, ...]]:
    tables: dict[int, tuple[int, ...]] = {}
    for q in range(1, 101):
        scale = (5000 // q) if q < 50 else (200 - 2 * q)
        tables[q] = tuple(
            max(1, min(255, (val * scale + 50) // 100)) for val in _IJG_LUMINANCE_BASE
        )
    return tables


_IJG_LUMINANCE_TABLES: dict[int, tuple[int, ...]] = _build_ijg_luminance_tables()

_ALASKA2_ALGORITHMS: dict[str, tuple[int, str]] = {
    "cover": (0, "Cover"),
    "jmipod": (3, "JMiPOD"),
    "juniward": (3, "JUNIWARD"),
    "j_uniward": (3, "JUNIWARD"),
    "j-uniward": (3, "JUNIWARD"),
    "uerd": (3, "UERD"),
}

_REVEAL_CLASS0_TOKENS: frozenset[str] = frozenset(
    {"clean", "cover", "covers", "orig", "original", "originals", "raw", "none", "unmodified", "benign"}
)
_REVEAL_CLASS1_TOKENS: tuple[str, ...] = (
    "sequential_lsb",
    "seq_lsb",
    "lsbr",
    "lsbm",
    "lsb_replace",
    "lsb_replacement",
    "lsb_matching",
    "lsb_match",
    "1bit_lsb",
    "spatial_lsb",
    "simple_lsb",
    "plain_lsb",
    "openstego",
    "cloakedpixel",
    "cloackedpixel",
    "pixelknot",
    "stegano",
    "steganos",
    "steganopeg",
    "stegpy",
    "stepic",
    "hide_and_seek",
    "passlok",
    "zsteg",
    "jsteg",
    "lsb",
)
_REVEAL_CLASS2_TOKENS: tuple[str, ...] = (
    "ssb4",
    "ssb_4",
    "ssb-4",
    "ssbn",
    "ssb_n",
    "ssb-n",
    "ssb2",
    "ssb3",
    "ssb",
    "multi_bit",
    "multibit",
    "multi-bit",
    "mblsb",
    "mb_lsb",
    "lsb2",
    "lsb3",
    "lsb4",
    "2bit",
    "3bit",
    "4bit",
    "bpcs",
    "pvd",
    "bitplane",
    "bit_plane",
    "openpuff",
    "silenteye",
    "hideme",
)
_REVEAL_CLASS3_TOKENS: tuple[str, ...] = (
    "s-uniward",
    "s_uniward",
    "suniward",
    "suni",
    "uniward",
    "j-uniward",
    "j_uniward",
    "juniward",
    "hugo",
    "wow",
    "hill",
    "jmipod",
    "mipod",
    "uerd",
    "nsf5",
    "f5",
    "outguess",
    "steghide",
    "adaptive",
    "stc",
    "ued",
    "ebs",
    "synch",
)


# ---------------------------------------------------------------------------
# Core Lossless Preprocessing API
# ---------------------------------------------------------------------------
def to_rgb_uint8(image: np.ndarray | Image.Image) -> np.ndarray:
    """Convert a PIL Image or NumPy array to contiguous ``(H, W, 3)`` ``uint8`` RGB.

    Preserves exact 8-bit pixel values without spatial interpolation or alpha
    premultiplication:
      - Grayscale ``(H, W)`` / ``(H, W, 1)`` / ``(H, W, 2)`` luminance is
        replicated identically across all 3 RGB channels.
      - RGBA ``(H, W, 4)`` drops the alpha channel directly without blending.
      - Palette / CMYK / 1-bit / YCbCr PIL images are expanded via ``convert("RGB")``.
    """
    if isinstance(image, Image.Image):
        if image.mode in {"P", "PA", "1", "CMYK", "YCbCr", "HSV", "LAB", "RGBX", "RGBa"}:
            arr = np.asarray(image.convert("RGB"))
        else:
            arr = np.asarray(image)
    else:
        arr = np.asarray(image)

    if arr.size == 0:
        raise ValueError("Cannot convert empty image array to RGB uint8.")

    if arr.dtype == np.uint8:
        u8 = arr
    elif arr.dtype == np.bool_:
        u8 = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.integer):
        arr_min = int(arr.min())
        arr_max = int(arr.max())
        if arr.dtype == np.uint16 or (arr_min >= 0 and 255 < arr_max <= 65535):
            u8 = (arr >> 8).astype(np.uint8)
        else:
            u8 = np.clip(arr, 0, 255).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        arr_min = float(arr.min())
        arr_max = float(arr.max())
        if arr_min >= 0.0 and arr_max <= 1.0:
            u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    else:
        raise TypeError(f"Unsupported image array dtype: {arr.dtype}")

    if u8.ndim == 2:
        rgb = np.stack((u8, u8, u8), axis=-1)
    elif u8.ndim == 3:
        channels = u8.shape[2]
        if channels == 1:
            rgb = np.repeat(u8, 3, axis=-1)
        elif channels == 2:
            # Grayscale + Alpha (LA): replicate luminance, drop alpha channel.
            rgb = np.repeat(u8[:, :, :1], 3, axis=-1)
        elif channels == 3:
            rgb = u8
        elif channels == 4:
            # Drop alpha channel directly to avoid modifying RGB LSBs.
            rgb = u8[:, :, :3]
        else:
            raise ValueError(
                f"Unsupported channel count {channels}; expected 1, 2, 3, or 4."
            )
    else:
        raise ValueError(
            f"Expected a 2D (H, W) or 3D (H, W, C) image array, got shape {u8.shape}."
        )

    return np.ascontiguousarray(rgb, dtype=np.uint8)


def center_crop_array(
    arr: np.ndarray,
    target_size: tuple[int, int] = config.IMAGE_SIZE,
) -> np.ndarray:
    """Exact integer center crop to ``target_size`` ``(height, width)``.

    NEVER resizes, upscales, or interpolates pixels. Raises ``ValueError`` if
    either spatial dimension is smaller than ``target_size`` (default 256x256).
    """
    arr = np.asarray(arr)
    if arr.ndim not in (2, 3):
        raise ValueError(
            f"Expected a 2D or 3D array for center cropping, got shape {arr.shape}."
        )

    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}.")

    height, width = arr.shape[0], arr.shape[1]
    if height < target_h or width < target_w:
        raise ValueError(
            f"Image dimensions ({width}x{height}) are smaller than minimum "
            f"required size ({target_w}x{target_h}); resizing/interpolation is "
            "prohibited for steganalysis."
        )

    top = (height - target_h) // 2
    left = (width - target_w) // 2
    cropped = arr[top : top + target_h, left : left + target_w]
    return np.ascontiguousarray(cropped)


def load_and_preprocess_image(
    image_path: str | Path,
    target_size: tuple[int, int] = config.IMAGE_SIZE,
    return_metadata: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Load an image from disk, convert to RGB uint8, and exact center-crop.

    Never resizes or interpolates; raises ``ValueError`` if smaller than
    ``target_size`` (default ``(256, 256)``).

    Args:
        image_path: Path to an existing image file.
        target_size: Required ``(height, width)`` crop dimensions.
        return_metadata: If ``True``, return ``(array, metadata_dict)`` where
            ``metadata_dict`` contains ``orig_width``, ``orig_height``, and
            ``orig_mode``.

    Returns:
        Contiguous ``np.ndarray`` of shape ``(H, W, 3)`` and dtype ``np.uint8``,
        or ``(array, metadata)`` when ``return_metadata=True``.
    """
    path = Path(image_path)
    target_h, target_w = int(target_size[0]), int(target_size[1])

    with Image.open(path) as img:
        orig_width, orig_height = img.size
        orig_mode = str(img.mode)
        if orig_height < target_h or orig_width < target_w:
            raise ValueError(
                f"Image '{path.name}' ({orig_width}x{orig_height}) is smaller than "
                f"minimum required size ({target_w}x{target_h}); resizing is prohibited."
            )
        img.load()
        rgb = to_rgb_uint8(img)

    cropped = center_crop_array(rgb, target_size=(target_h, target_w))
    if cropped.shape != (target_h, target_w, config.NUM_CHANNELS):
        raise ValueError(
            f"Unexpected preprocessed shape {cropped.shape} for '{path}'."
        )

    if return_metadata:
        metadata = {
            "orig_width": int(orig_width),
            "orig_height": int(orig_height),
            "orig_mode": orig_mode,
        }
        return cropped, metadata
    return cropped


# ---------------------------------------------------------------------------
# JPEG Quality Factor & Stdlib XLSX Helpers
# ---------------------------------------------------------------------------
def estimate_jpeg_qf(
    quantization: dict[int, list[int] | tuple[int, ...]] | None,
) -> int | None:
    """Estimate standard IJG JPEG quality factor (1..100) from Pillow DQT tables."""
    if not quantization:
        return None
    luma = quantization.get(0)
    if luma is None:
        luma = next(iter(quantization.values()), None)
    if not luma or len(luma) != 64:
        return None

    luma_tuple = tuple(int(v) for v in luma)
    best_q: int | None = None
    best_dist = sys.maxsize
    for q, ref_table in _IJG_LUMINANCE_TABLES.items():
        if luma_tuple == ref_table:
            return q
        dist = sum(abs(a - b) for a, b in zip(luma_tuple, ref_table))
        if dist < best_dist:
            best_dist = dist
            best_q = q
    return best_q


def _extract_qf_from_text(text: str) -> int | None:
    """Extract an explicit JPEG quality factor (e.g., QF75, qf_90, quality-95)."""
    match = re.search(r"(?:^|[^a-z0-9])(?:qf|quality)[_-]?(\d{2,3})(?:[^0-9]|$)", text, re.IGNORECASE)
    if match:
        qf = int(match.group(1))
        if 1 <= qf <= 100:
            return qf
    return None


def _local_xml_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _col_ref_to_index(cell_ref: str) -> int:
    match = re.match(r"([A-Za-z]+)", cell_ref)
    if not match:
        return -1
    idx = 0
    for ch in match.group(1).upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def read_xlsx_stdlib(xlsx_path: str | Path) -> dict[str, list[dict[str, str]]]:
    """Read all worksheets from an ``.xlsx`` workbook using only Python stdlib.

    Provides a zero-dependency fallback when ``openpyxl`` is not installed.
    Supports shared strings (including rich-text runs), inline strings,
    sparse column references, and workbook sheet-relationship mapping.
    """
    path = Path(xlsx_path)
    sheets_out: dict[str, list[dict[str, str]]] = {}

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())

        # 1. Load shared strings table if present.
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for elem in ss_root:
                if _local_xml_name(elem.tag) == "si":
                    parts = [
                        node.text or ""
                        for node in elem.iter()
                        if _local_xml_name(node.tag) == "t"
                    ]
                    shared_strings.append("".join(parts))

        # 2. Resolve sheet names -> worksheet XML archive member paths.
        sheet_targets: list[tuple[str, str]] = []
        rels_map: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            for rel in rels_root:
                if _local_xml_name(rel.tag) == "Relationship":
                    rel_id = rel.attrib.get("Id", "")
                    target = rel.attrib.get("Target", "")
                    if rel_id and target:
                        target_clean = target.lstrip("/")
                        if not target_clean.startswith("xl/"):
                            target_clean = posixpath.normpath(
                                posixpath.join("xl", target_clean)
                            )
                        rels_map[rel_id] = target_clean

        if "xl/workbook.xml" in names:
            wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
            for elem in wb_root.iter():
                if _local_xml_name(elem.tag) == "sheet":
                    sheet_name = elem.attrib.get("name", f"Sheet{len(sheet_targets) + 1}")
                    rel_id = ""
                    for attr_k, attr_v in elem.attrib.items():
                        if _local_xml_name(attr_k) == "id":
                            rel_id = attr_v
                            break
                    target = rels_map.get(rel_id, "")
                    if target and target in names:
                        sheet_targets.append((sheet_name, target))

        if not sheet_targets:
            ws_files = sorted(
                n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            sheet_targets = [(Path(ws).stem, ws) for ws in ws_files]

        # 3. Parse rows in each worksheet.
        for sheet_name, member_path in sheet_targets:
            ws_root = ET.fromstring(zf.read(member_path))
            raw_rows: list[list[str]] = []

            for elem in ws_root.iter():
                if _local_xml_name(elem.tag) != "row":
                    continue
                row_cells: dict[int, str] = {}
                running_col = 0
                for cell in elem:
                    if _local_xml_name(cell.tag) != "c":
                        continue
                    ref = cell.attrib.get("r", "")
                    col_idx = _col_ref_to_index(ref) if ref else running_col
                    if col_idx < 0:
                        col_idx = running_col
                    running_col = col_idx + 1

                    cell_type = cell.attrib.get("t", "")
                    value_str = ""
                    if cell_type == "inlineStr":
                        value_str = "".join(
                            node.text or ""
                            for node in cell.iter()
                            if _local_xml_name(node.tag) == "t"
                        )
                    else:
                        v_text = ""
                        for child in cell:
                            if _local_xml_name(child.tag) == "v" and child.text is not None:
                                v_text = child.text
                                break
                        if cell_type == "s":
                            try:
                                ss_idx = int(v_text)
                                value_str = (
                                    shared_strings[ss_idx]
                                    if 0 <= ss_idx < len(shared_strings)
                                    else ""
                                )
                            except ValueError:
                                value_str = ""
                        elif cell_type == "b":
                            value_str = "TRUE" if v_text == "1" else "FALSE"
                        else:
                            value_str = v_text

                    row_cells[col_idx] = value_str.strip()

                if not row_cells:
                    continue
                max_col = max(row_cells)
                row_list = [row_cells.get(i, "") for i in range(max_col + 1)]
                if any(cell != "" for cell in row_list):
                    raw_rows.append(row_list)

            if not raw_rows:
                sheets_out[sheet_name] = []
                continue

            headers = [
                h.strip() if h.strip() else f"col_{idx}"
                for idx, h in enumerate(raw_rows[0])
            ]
            records: list[dict[str, str]] = []
            for row_vals in raw_rows[1:]:
                record: dict[str, str] = {}
                for idx, header in enumerate(headers):
                    record[header] = row_vals[idx] if idx < len(row_vals) else ""
                records.append(record)
            sheets_out[sheet_name] = records

    return sheets_out


def _read_xlsx_with_fallback(xlsx_path: Path) -> dict[str, list[dict[str, str]]]:
    """Read an ``.xlsx`` file via pandas/openpyxl if available, else stdlib fallback."""
    try:
        excel_dfs = pd.read_excel(xlsx_path, sheet_name=None, dtype=str)
        sheets: dict[str, list[dict[str, str]]] = {}
        for sheet_name, df_sheet in excel_dfs.items():
            df_clean = df_sheet.fillna("")
            sheets[str(sheet_name)] = [
                {str(k).strip(): str(v).strip() for k, v in row.items()}
                for row in df_clean.to_dict(orient="records")
            ]
        return sheets
    except (ImportError, ValueError, OSError):
        logger.info("Using stdlib .xlsx reader for '%s'.", xlsx_path.name)
        return read_xlsx_stdlib(xlsx_path)


# ---------------------------------------------------------------------------
# Base Cover ID & Metadata Parsing
# ---------------------------------------------------------------------------
def extract_base_cover_id(stem: str, source_dataset: str) -> str:
    """Derive a canonical ``base_cover_id`` linking a cover and all stego variants.

    Examples:
      - ``image_00001_clean`` / ``image_00001_eth_0`` -> ``00001``
      - ``1000_SUNI_2`` / ``1000_SUNI_04`` / ``1000`` -> ``1000``
      - ``0042_ssb4`` / ``ssbn_0042`` / ``0042`` -> ``0042``
      - ``00001`` / ``00001_JMiPOD_QF75`` -> ``00001``
    """
    cleaned = stem.strip()
    if not cleaned:
        return "unknown"

    # 1. Explicit `image_00001_*` pattern (e.g., stego_images_dataset).
    match_image_num = re.match(
        r"^image[_-]?(\d+)(?:[_-].*)?$", cleaned, flags=re.IGNORECASE
    )
    if match_image_num:
        return match_image_num.group(1)

    if source_dataset == "bossbase_s_uniward":
        # e.g., 1000_SUNI_2 -> 1000, 1000_SUNI_04 -> 1000, 1000_cover -> 1000
        m = re.match(
            r"^(.+?)[_-]+(?:suni(?:ward)?|s[_-]?uniward|uniward|stego|cover|clean)(?:[_-].*)?$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m:
            cleaned = m.group(1)
        cleaned = re.sub(r"^(?:cover|clean|stego|bossbase)[_-]+", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip("_-") or stem.strip()

    if source_dataset == "stego_images_dataset":
        m = re.match(
            r"^(?:img|cover|clean|stego|lsb)[_-]?(\d+)(?:[_-].*)?$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1)
        cleaned = re.sub(
            r"[_-]+(?:clean|cover|original|stego|lsb|eth|html|js|ps|url)(?:[_-].*)?$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip("_-") or stem.strip()

    if source_dataset == "digital_steganography":
        cleaned = re.sub(
            r"^(?:ssb4|ssb[-_]?4|ssbn|ssb[-_]?n|ssb|stego|cover|clean|original)[_-]+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"[_-]+(?:ssb4|ssb[-_]?4|ssbn|ssb[-_]?n|ssb|stego|cover|clean|original|multibit|multi[-_]?bit)(?:[_-].*)?$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip("_-") or stem.strip()

    if source_dataset == "alaska2":
        cleaned = re.sub(
            r"^(?:cover|jmipod|juniward|j[-_]?uniward|uerd|qf\d+)[_-]+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"[_-]+(?:cover|jmipod|juniward|j[-_]?uniward|uerd|qf\d+)(?:[_-].*)?$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip("_-") or stem.strip()

    if source_dataset == "reveal":
        cleaned = re.sub(
            r"[_-]+(?:clean|cover|original|stego|lsb\d*|lsbr|lsbm|ssb4|ssbn|ssb|"
            r"suni(?:ward)?|s[_-]?uniward|juniward|hugo|wow|hill|openstego|"
            r"steghide|outguess|nsf5|f5|openpuff|silenteye|bpcs|pvd)(?:[_-].*)?$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        return cleaned.strip("_-") or stem.strip()

    return cleaned


def _format_repo_path(path: Path) -> str:
    """Return a portable POSIX path relative to ``REPO_ROOT`` when inside the repo."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(config.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _parse_bpp_from_text(text: str) -> float | None:
    """Extract embedding rate (bpp) such as 0.2 or 0.4 from folder/file tokens."""
    # Explicit decimal bpp, e.g., 0.2bpp, 0.4, rate_0.2
    m_dec = re.search(r"(?:^|[^0-9])(0\.\d+)(?:\s*bpp)?(?:[^0-9]|$)", text, re.IGNORECASE)
    if m_dec:
        return float(m_dec.group(1))

    # Shorthand SUNI_02 / SUNI_2 / SUNI_04 / SUNI_4 / stego_02 / stego_04
    m_suni = re.search(
        r"(?:suni(?:ward)?|s[_-]?uniward|stego)[_-]*(0?[1-9])(?:[^0-9]|$)",
        text,
        re.IGNORECASE,
    )
    if m_suni:
        digits = m_suni.group(1)
        return float(int(digits)) / 10.0

    return None


def _inspect_image_header(
    image_path: Path,
    min_size: tuple[int, int] = config.IMAGE_SIZE,
) -> tuple[dict[str, Any] | None, str | None]:
    """Inspect image dimensions, mode, and optional JPEG QF without resizing.

    Returns:
        ``(header_dict, None)`` on success, or ``(None, reason_code)`` where
        ``reason_code`` is ``"too_small"`` or ``"unreadable"``.
    """
    min_h, min_w = int(min_size[0]), int(min_size[1])
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            mode = str(img.mode)
            fmt = (img.format or "").upper()
            jpeg_qf: int | None = None
            if fmt == "JPEG" or image_path.suffix.lower() in {".jpg", ".jpeg"}:
                jpeg_qf = estimate_jpeg_qf(getattr(img, "quantization", None))
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "unreadable"

    if width < min_w or height < min_h:
        return None, "too_small"

    return (
        {
            "orig_width": int(width),
            "orig_height": int(height),
            "orig_mode": mode,
            "detected_jpeg_qf": jpeg_qf,
        },
        None,
    )


def _iter_image_files(
    root_dir: Path,
    excluded_dir_names: frozenset[str] = frozenset(),
) -> list[Path]:
    """Deterministically enumerate image files under ``root_dir``, skipping excluded dirs."""
    excluded_lower = _IGNORED_DIR_NAMES | frozenset(d.lower() for d in excluded_dir_names)
    found: list[Path] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if not d.startswith(".") and d.lower() not in excluded_lower
        )
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.startswith("._"):
                continue
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in _IMAGE_EXT_SET:
                found.append(fpath)

    return found


# ---------------------------------------------------------------------------
# Dataset Discovery
# ---------------------------------------------------------------------------
def _discover_dataset_dirs(data_dir: Path) -> dict[str, list[Path]]:
    """Locate whichever published dataset directories exist under ``data_dir``."""
    discovered: dict[str, list[Path]] = {}
    if not data_dir.exists():
        return discovered

    child_dirs = {
        entry.name.lower(): entry
        for entry in sorted(data_dir.iterdir(), key=lambda p: p.name.lower())
        if entry.is_dir() and not entry.name.startswith(".")
    }

    for dataset_key, spec in config.DATASET_ROLES.items():
        aliases = [a.lower() for a in spec.get("folder_aliases", [dataset_key])]
        matched = [child_dirs[a] for a in aliases if a in child_dirs]
        if matched:
            # Preserve first canonical match (deduplicated).
            unique_dirs = list(dict.fromkeys(matched))
            discovered[dataset_key] = unique_dirs

    # Fallback: BOSSbase_256 / SUNI_02 / SUNI_04 unpacked directly under DATA_DIR.
    if "bossbase_s_uniward" not in discovered:
        direct_boss_names = ("bossbase_256", "suni_02", "suni_04")
        direct_boss_dirs = [
            child_dirs[name] for name in direct_boss_names if name in child_dirs
        ]
        if direct_boss_dirs:
            discovered["bossbase_s_uniward"] = direct_boss_dirs

    return discovered


# ---------------------------------------------------------------------------
# Per-Dataset Scanners
# ---------------------------------------------------------------------------
def _make_record(
    image_path: Path,
    source_dataset: str,
    base_cover_id: str,
    label: int,
    stego_algorithm: str,
    header: dict[str, Any],
    payload_bpp: float | None = None,
    jpeg_qf: int | None = None,
    camera_model: str = "",
) -> dict[str, Any]:
    resolved_qf = jpeg_qf if jpeg_qf is not None else header.get("detected_jpeg_qf")
    if label == 0 and payload_bpp is None:
        payload_bpp = 0.0
    return {
        "image_path": _format_repo_path(image_path),
        "processed_path": "",
        "source_dataset": source_dataset,
        "base_cover_id": str(base_cover_id),
        "group_id": f"{source_dataset}::{base_cover_id}",
        "label": int(label),
        "class_name": config.CLASS_NAMES[int(label)],
        "is_stego": int(label != 0),
        "split": "",
        "stego_algorithm": str(stego_algorithm),
        "payload_bpp": payload_bpp,
        "jpeg_qf": int(resolved_qf) if resolved_qf is not None else None,
        "camera_model": str(camera_model or "").strip(),
        "orig_width": int(header["orig_width"]),
        "orig_height": int(header["orig_height"]),
        "orig_mode": str(header["orig_mode"]),
        "_abs_path": image_path.resolve(),
    }


def _scan_stego_images_dataset(
    roots: list[Path],
    stats: dict[str, int],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    source_dataset = "stego_images_dataset"
    clean_dirs = {"clean", "cover", "covers", "original", "originals", "0"}
    stego_dirs = {"stego", "stego_images", "lsb", "encoded", "embedded", "1"}

    for root in roots:
        for fpath in _iter_image_files(root):
            rel = fpath.relative_to(root)
            dir_parts = [p.lower() for p in rel.parts[:-1]]
            stem_lower = fpath.stem.lower()

            # Check innermost directory first so wrapper folders cannot shadow leaf labels.
            dir_label: int | None = None
            for part in reversed(dir_parts):
                if part in clean_dirs:
                    dir_label = 0
                    break
                if part in stego_dirs:
                    dir_label = 1
                    break

            is_clean_name = bool(
                re.search(r"(?:^|[_-])(?:clean|cover|original)(?:$|[_-])", stem_lower)
            )
            is_stego_name = bool(
                re.search(
                    r"(?:^|[_-])(?:stego|lsb|eth|html|js|ps|url)(?:$|[_-])",
                    stem_lower,
                )
            )

            if dir_label == 0 or (dir_label is None and is_clean_name):
                label = 0
                algo = "clean"
            elif dir_label == 1 or (dir_label is None and is_stego_name):
                label = 1
                algo = "sequential_lsb"
            else:
                stats["skipped_unclassified"] += 1
                continue

            header, reject_reason = _inspect_image_header(fpath)
            if reject_reason is not None or header is None:
                stats[f"rejected_{reject_reason}"] += 1
                continue

            base_cover_id = extract_base_cover_id(fpath.stem, source_dataset)
            records.append(
                _make_record(
                    image_path=fpath,
                    source_dataset=source_dataset,
                    base_cover_id=base_cover_id,
                    label=label,
                    stego_algorithm=algo,
                    header=header,
                    payload_bpp=0.0 if label == 0 else None,
                    jpeg_qf=_extract_qf_from_text(rel.as_posix()),
                )
            )

    return records


def _scan_bossbase_s_uniward(
    roots: list[Path],
    stats: dict[str, int],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    source_dataset = "bossbase_s_uniward"
    container_aliases = frozenset(
        a.lower()
        for a in config.DATASET_ROLES[source_dataset].get("folder_aliases", [])
    )
    cover_dir_names = {"bossbase_256", "bossbase", "cover", "covers", "clean", "original"}

    for root in roots:
        root_name_lower = root.name.lower()
        include_root_as_subdir = root_name_lower not in container_aliases

        for fpath in _iter_image_files(root):
            rel = fpath.relative_to(root)
            effective_dirs = (
                [root_name_lower] if include_root_as_subdir else []
            ) + [p.lower() for p in rel.parts[:-1]]
            dir_str = "/".join(effective_dirs)
            stem_lower = fpath.stem.lower()
            combined_text = f"{dir_str}/{stem_lower}" if dir_str else stem_lower

            is_suni_dir = any(
                re.search(r"(?:^|[^a-z0-9])(?:suni|s[_-]?uniward|uniward|stego)(?:[^a-z0-9]|$|\d)", p)
                for p in effective_dirs
            )
            is_suni_name = bool(
                re.search(r"(?:^|[_-])(?:suni|s[_-]?uniward|uniward|stego)(?:$|[_-]|\d)", stem_lower)
            )
            is_cover_dir = any(p in cover_dir_names for p in effective_dirs)
            is_cover_name = bool(
                re.search(r"(?:^|[_-])(?:cover|clean)(?:$|[_-])", stem_lower)
            )

            if is_suni_dir or is_suni_name:
                label = 3
                algo = "s-uniward"
                bpp = _parse_bpp_from_text(stem_lower) or _parse_bpp_from_text(dir_str)
            elif is_cover_dir or is_cover_name:
                label = 0
                algo = "clean"
                bpp = 0.0
            else:
                stats["skipped_unclassified"] += 1
                continue

            header, reject_reason = _inspect_image_header(fpath)
            if reject_reason is not None or header is None:
                stats[f"rejected_{reject_reason}"] += 1
                continue

            base_cover_id = extract_base_cover_id(fpath.stem, source_dataset)
            records.append(
                _make_record(
                    image_path=fpath,
                    source_dataset=source_dataset,
                    base_cover_id=base_cover_id,
                    label=label,
                    stego_algorithm=algo,
                    header=header,
                    payload_bpp=bpp,
                    jpeg_qf=_extract_qf_from_text(combined_text),
                )
            )

    return records


def _scan_digital_steganography(
    roots: list[Path],
    stats: dict[str, int],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    source_dataset = "digital_steganography"
    cover_dir_names = {"cover", "covers", "clean", "original", "originals", "normal", "raw", "0"}

    for root in roots:
        for fpath in _iter_image_files(root):
            rel = fpath.relative_to(root)
            rel_lower = rel.as_posix().lower()
            dir_parts = [p.lower() for p in rel.parts[:-1]]
            stem_lower = fpath.stem.lower()

            if re.search(r"(?:^|[^a-z0-9])ssb[-_]?4(?:[^a-z0-9]|$)", rel_lower):
                label = 2
                algo = "ssb4"
            elif re.search(r"(?:^|[^a-z0-9])ssb[-_]?n(?:[^a-z0-9]|$)", rel_lower):
                label = 2
                algo = "ssbn"
            elif re.search(
                r"(?:^|[^a-z0-9])(?:ssb|multibit|multi[-_]?bit)(?:[^a-z0-9]|$)",
                rel_lower,
            ):
                label = 2
                algo = "ssb"
            elif any(p in cover_dir_names for p in reversed(dir_parts)) or re.search(
                r"(?:^|[_-])(?:cover|clean|original)(?:$|[_-])", stem_lower
            ):
                label = 0
                algo = "clean"
            elif any(
                re.search(r"(?:^|[^a-z0-9])stego(?:[^a-z0-9]|$)", p) for p in dir_parts
            ) or re.search(r"(?:^|[_-])stego(?:$|[_-])", stem_lower):
                label = 2
                algo = "ssb"
            else:
                stats["skipped_unclassified"] += 1
                continue

            header, reject_reason = _inspect_image_header(fpath)
            if reject_reason is not None or header is None:
                stats[f"rejected_{reject_reason}"] += 1
                continue

            base_cover_id = extract_base_cover_id(fpath.stem, source_dataset)
            records.append(
                _make_record(
                    image_path=fpath,
                    source_dataset=source_dataset,
                    base_cover_id=base_cover_id,
                    label=label,
                    stego_algorithm=algo,
                    header=header,
                    payload_bpp=0.0 if label == 0 else _parse_bpp_from_text(rel_lower),
                    jpeg_qf=_extract_qf_from_text(rel_lower),
                )
            )

    return records


def _has_keyword_token(normalized_text: str, keyword: str) -> bool:
    """Match ``keyword`` on non-alphanumeric token boundaries to avoid false positives."""
    return bool(
        re.search(
            rf"(?:^|[^a-z0-9]){re.escape(keyword)}(?:[^a-z0-9]|$)",
            normalized_text,
        )
    )


def _classify_reveal_algorithm(text: str) -> tuple[int | None, str | None]:
    """Map a REVEAL tool/algorithm name or path hint to StegShield Class 0..3."""
    normalized = re.sub(r"[\s/\\]+", "_", text.strip().lower())
    if not normalized:
        return None, None

    tokens = [tok for tok in re.split(r"[^a-z0-9]+", normalized) if tok]
    token_set = set(tokens)

    # Check adaptive (Class 3) and multi-bit SSB (Class 2) before generic LSB (Class 1)
    # so names like `lsb4` or `s_uniward` are classified accurately.
    for kw in _REVEAL_CLASS3_TOKENS:
        if _has_keyword_token(normalized, kw):
            return 3, kw

    for kw in _REVEAL_CLASS2_TOKENS:
        if _has_keyword_token(normalized, kw):
            return 2, kw

    for kw in _REVEAL_CLASS1_TOKENS:
        if _has_keyword_token(normalized, kw):
            return 1, kw

    if token_set & _REVEAL_CLASS0_TOKENS:
        return 0, "clean"

    return None, None


def _pick_column_value(row: dict[str, str], candidates: tuple[str, ...]) -> str:
    """Return the first non-empty value whose normalized header matches ``candidates``."""
    norm_map = {
        re.sub(r"[^a-z0-9]+", "_", k.strip().lower()).strip("_"): v
        for k, v in row.items()
    }
    for cand in candidates:
        val = norm_map.get(cand, "").strip()
        if val:
            return val
    for norm_k, val in norm_map.items():
        if not val.strip():
            continue
        if any(cand in norm_k for cand in candidates):
            return val.strip()
    return ""


def _load_reveal_metadata(
    reveal_root: Path,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Load REVEAL ``CameraInfo.csv`` and ``ToolsRunInfo.xlsx`` (excluding ``creation/``)."""
    camera_lookup: dict[str, str] = {}
    tools_lookup: dict[str, dict[str, Any]] = {}

    camera_csv_paths: list[Path] = []
    tools_xlsx_paths: list[Path] = []
    excluded = _IGNORED_DIR_NAMES | {"creation"}

    for dirpath, dirnames, filenames in os.walk(reveal_root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d.lower() not in excluded
        )
        for fname in sorted(filenames):
            lower = fname.lower()
            fpath = Path(dirpath) / fname
            if lower == "camerainfo.csv":
                camera_csv_paths.append(fpath)
            elif lower in {"toolsruninfo.xlsx", "toolsruninfo.csv"}:
                tools_xlsx_paths.append(fpath)

    # 1. Index CameraInfo.csv
    for csv_path in camera_csv_paths:
        rows: list[dict[str, str]] = []
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                with csv_path.open("r", encoding=encoding, newline="") as fh:
                    reader = csv.DictReader(fh)
                    rows = [
                        {str(k or "").strip(): str(v or "").strip() for k, v in r.items()}
                        for r in reader
                    ]
                break
            except UnicodeDecodeError:
                continue

        for row in rows:
            make = _pick_column_value(row, ("make", "manufacturer", "brand"))
            model = _pick_column_value(
                row, ("camera_model", "cameramodel", "model", "camera", "device_model", "device")
            )
            if make and model and not model.lower().startswith(make.lower()):
                camera_model = f"{make} {model}".strip()
            else:
                camera_model = model or make
            if not camera_model:
                continue

            key_candidates = [
                _pick_column_value(
                    row,
                    (
                        "image_path",
                        "filepath",
                        "file_path",
                        "path",
                        "filename",
                        "file_name",
                        "image_name",
                        "imagename",
                        "image",
                        "cover",
                        "cover_image",
                        "file",
                    ),
                ),
                _pick_column_value(
                    row, ("camera_id", "cameraid", "folder", "dir", "directory", "prefix", "id")
                ),
            ]
            for raw_key in key_candidates:
                if not raw_key:
                    continue
                norm_key = raw_key.replace("\\", "/").strip().lower()
                camera_lookup[norm_key] = camera_model
                base_name = Path(norm_key).name
                stem = Path(norm_key).stem
                if base_name:
                    camera_lookup[base_name] = camera_model
                if stem:
                    camera_lookup[stem] = camera_model

    # 2. Index ToolsRunInfo.xlsx (with stdlib fallback) or CSV
    for tools_path in tools_xlsx_paths:
        if tools_path.suffix.lower() == ".xlsx":
            sheets = _read_xlsx_with_fallback(tools_path)
            all_rows = [row for sheet_rows in sheets.values() for row in sheet_rows]
        else:
            all_rows = []
            for encoding in ("utf-8-sig", "utf-8", "latin-1"):
                try:
                    with tools_path.open("r", encoding=encoding, newline="") as fh:
                        all_rows = [
                            {str(k or "").strip(): str(v or "").strip() for k, v in r.items()}
                            for r in csv.DictReader(fh)
                        ]
                    break
                except UnicodeDecodeError:
                    continue

        for row in all_rows:
            stego_ref = _pick_column_value(
                row,
                (
                    "stego_path",
                    "stego_file",
                    "stego_image",
                    "stegoimage",
                    "output_file",
                    "output_path",
                    "output",
                    "filename",
                    "file_name",
                    "image_name",
                    "imagename",
                    "image",
                    "file",
                    "run_id",
                    "run_name",
                    "folder",
                    "directory",
                ),
            )
            cover_ref = _pick_column_value(
                row,
                (
                    "cover_file",
                    "cover_image",
                    "cover_path",
                    "cover",
                    "input_file",
                    "original",
                    "source_image",
                    "source",
                    "base_image",
                ),
            )
            algorithm = _pick_column_value(
                row,
                (
                    "stego_algorithm",
                    "algorithm",
                    "tool",
                    "stego_tool",
                    "method",
                    "embedding_method",
                    "technique",
                    "app",
                ),
            )
            payload_val = _parse_float(
                _pick_column_value(
                    row,
                    (
                        "payload_bpp",
                        "bpp",
                        "embedding_rate",
                        "bitrate",
                        "rate",
                        "alpha",
                        "payload",
                    ),
                )
            )
            qf_raw = _pick_column_value(
                row, ("jpeg_qf", "qf", "quality_factor", "quality")
            )
            qf_val = int(float(qf_raw)) if qf_raw and re.match(r"^\d+(\.\d+)?$", qf_raw) else None
            camera_val = _pick_column_value(
                row, ("camera_model", "cameramodel", "camera", "device", "model")
            )

            entry = {
                "cover_ref": cover_ref,
                "algorithm": algorithm,
                "payload_bpp": payload_val,
                "jpeg_qf": qf_val,
                "camera_model": camera_val,
            }
            if stego_ref:
                norm_key = stego_ref.replace("\\", "/").strip().lower()
                tools_lookup[norm_key] = entry
                base_name = Path(norm_key).name
                stem = Path(norm_key).stem
                if base_name:
                    tools_lookup[base_name] = entry
                if stem:
                    tools_lookup[stem] = entry

    return camera_lookup, tools_lookup


def _scan_reveal(
    roots: list[Path],
    stats: dict[str, int],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    source_dataset = "reveal"
    excluded = frozenset({"creation"})

    for root in roots:
        camera_lookup, tools_lookup = _load_reveal_metadata(root)

        for fpath in _iter_image_files(root, excluded_dir_names=excluded):
            rel = fpath.relative_to(root)
            rel_posix = rel.as_posix().lower()
            # Double-check creation/ exclusion as defense in depth.
            if any(part.lower() == "creation" for part in rel.parts):
                continue

            fname_lower = fpath.name.lower()
            stem_lower = fpath.stem.lower()
            parent_names = [p.lower() for p in rel.parts[:-1]]

            tool_meta: dict[str, Any] = {}
            for lookup_key in (rel_posix, fname_lower, stem_lower, *reversed(parent_names)):
                if lookup_key in tools_lookup:
                    tool_meta = tools_lookup[lookup_key]
                    break

            raw_algo = str(tool_meta.get("algorithm") or "").strip()
            label: int | None = None
            resolved_algo: str | None = None

            if raw_algo:
                label, resolved_algo = _classify_reveal_algorithm(raw_algo)
                if label is not None:
                    resolved_algo = raw_algo

            if label is None:
                # Inspect innermost directories before filename stem.
                for hint in (*reversed(parent_names), stem_lower):
                    label, resolved_algo = _classify_reveal_algorithm(hint)
                    if label is not None:
                        break

            if label is None or resolved_algo is None:
                stats["skipped_unclassified"] += 1
                continue

            header, reject_reason = _inspect_image_header(fpath)
            if reject_reason is not None or header is None:
                stats[f"rejected_{reject_reason}"] += 1
                continue

            cover_ref = str(tool_meta.get("cover_ref") or "").strip()
            if cover_ref and Path(cover_ref).suffix.lower() in _IMAGE_EXT_SET:
                base_cover_id = extract_base_cover_id(Path(cover_ref).stem, source_dataset)
            else:
                base_cover_id = extract_base_cover_id(fpath.stem, source_dataset)

            camera_model = str(tool_meta.get("camera_model") or "").strip()
            if not camera_model:
                cam_keys = [
                    rel_posix,
                    fname_lower,
                    stem_lower,
                    base_cover_id.lower(),
                    *reversed(parent_names),
                ]
                if cover_ref:
                    cam_keys.extend(
                        [
                            cover_ref.replace("\\", "/").lower(),
                            Path(cover_ref).name.lower(),
                            Path(cover_ref).stem.lower(),
                        ]
                    )
                for key in cam_keys:
                    if key in camera_lookup:
                        camera_model = camera_lookup[key]
                        break

            payload_bpp = tool_meta.get("payload_bpp")
            if label == 0:
                payload_bpp = 0.0
            elif payload_bpp is None:
                payload_bpp = _parse_bpp_from_text(rel_posix)

            jpeg_qf = tool_meta.get("jpeg_qf")
            if jpeg_qf is None:
                jpeg_qf = _extract_qf_from_text(rel_posix)

            records.append(
                _make_record(
                    image_path=fpath,
                    source_dataset=source_dataset,
                    base_cover_id=base_cover_id,
                    label=label,
                    stego_algorithm=resolved_algo,
                    header=header,
                    payload_bpp=payload_bpp,
                    jpeg_qf=jpeg_qf,
                    camera_model=camera_model,
                )
            )

    return records


def _scan_alaska2(
    roots: list[Path],
    stats: dict[str, int],
) -> list[dict[str, Any]]:
    """Scan ALASKA2 (Cover, JMiPOD, JUNIWARD, UERD across QF 75/90/95) for ood_test ONLY."""
    records: list[dict[str, Any]] = []
    source_dataset = "alaska2"

    for root in roots:
        for fpath in _iter_image_files(root):
            rel = fpath.relative_to(root)
            dir_parts_lower = [p.lower() for p in rel.parts[:-1]]

            # Skip unlabeled competition Test/ images.
            if any(p == "test" for p in dir_parts_lower):
                continue

            matched_algo: tuple[int, str] | None = None
            for part in reversed(dir_parts_lower):
                if part in _ALASKA2_ALGORITHMS:
                    matched_algo = _ALASKA2_ALGORITHMS[part]
                    break

            if matched_algo is None:
                stem_lower = fpath.stem.lower()
                for key, pair in _ALASKA2_ALGORITHMS.items():
                    if re.search(rf"(?:^|[_-]){re.escape(key)}(?:$|[_-])", stem_lower):
                        matched_algo = pair
                        break

            if matched_algo is None:
                stats["skipped_unclassified"] += 1
                continue

            label, algo_name = matched_algo
            header, reject_reason = _inspect_image_header(fpath)
            if reject_reason is not None or header is None:
                stats[f"rejected_{reject_reason}"] += 1
                continue

            qf_from_path = _extract_qf_from_text(rel.as_posix())
            if qf_from_path is None:
                for part in reversed(dir_parts_lower):
                    if part in {"75", "90", "95"}:
                        qf_from_path = int(part)
                        break
            detected_qf = header.get("detected_jpeg_qf")
            jpeg_qf = qf_from_path if qf_from_path is not None else detected_qf

            base_cover_id = extract_base_cover_id(fpath.stem, source_dataset)
            record = _make_record(
                image_path=fpath,
                source_dataset=source_dataset,
                base_cover_id=base_cover_id,
                label=label,
                stego_algorithm=algo_name,
                header=header,
                payload_bpp=0.0 if label == 0 else None,
                jpeg_qf=jpeg_qf,
            )
            record["split"] = "ood_test"
            records.append(record)

    return records


# ---------------------------------------------------------------------------
# Scanning, Class 0 Balancing, Group Splitting & Leakage Assertions
# ---------------------------------------------------------------------------
def scan_datasets(data_dir: str | Path = config.DATA_DIR) -> tuple[pd.DataFrame, dict[str, int]]:
    """Scan all published dataset folders present under ``data_dir``."""
    data_path = Path(data_dir)
    discovered = _discover_dataset_dirs(data_path)
    stats: dict[str, int] = defaultdict(int)

    if not discovered:
        expected = ", ".join(config.DATASET_ROLES.keys())
        raise FileNotFoundError(
            f"No published StegShield dataset folders found under '{data_path}'. "
            f"Expected one or more of: {expected}. "
            "Set STEGSHIELD_DATA_DIR or pass --data-dir to point to published datasets."
        )

    scanners = {
        "stego_images_dataset": _scan_stego_images_dataset,
        "bossbase_s_uniward": _scan_bossbase_s_uniward,
        "digital_steganography": _scan_digital_steganography,
        "reveal": _scan_reveal,
        "alaska2": _scan_alaska2,
    }

    all_records: list[dict[str, Any]] = []
    for dataset_key, roots in discovered.items():
        logger.info(
            "Scanning dataset '%s' from: %s",
            dataset_key,
            ", ".join(str(p) for p in roots),
        )
        ds_records = scanners[dataset_key](roots, stats)
        logger.info("  -> found %d valid (>=256x256) images in '%s'.", len(ds_records), dataset_key)
        all_records.extend(ds_records)

    if not all_records:
        raise RuntimeError(
            f"Scanned dataset folders under '{data_path}', but zero valid images "
            f"(>= {config.IMAGE_SIZE[1]}x{config.IMAGE_SIZE[0]}) were found. "
            f"Summary stats: {dict(stats)}"
        )

    df = pd.DataFrame(all_records)
    return df, dict(stats)


def balance_class_zero(
    df: pd.DataFrame,
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Balance Class 0 (Clean) equally across all training datasets present.

    ALASKA2 rows (``role == "ood_test"``) and all stego rows (``label != 0``)
    are kept intact. Among training datasets with Class 0 samples present, each
    dataset's Class 0 pool is deterministically downsampled to the minimum
    Class 0 count across those datasets.
    """
    ood_datasets = {
        ds for ds, spec in config.DATASET_ROLES.items() if spec.get("role") == "ood_test"
    }

    is_ood = df["source_dataset"].isin(ood_datasets)
    is_train_c0 = (~is_ood) & (df["label"] == 0)

    train_c0_df = df[is_train_c0]
    other_df = df[~is_train_c0]

    present_c0_datasets = sorted(train_c0_df["source_dataset"].unique().tolist())
    if len(present_c0_datasets) <= 1:
        return df.reset_index(drop=True)

    counts = {
        ds: int((train_c0_df["source_dataset"] == ds).sum())
        for ds in present_c0_datasets
    }
    min_count = min(counts.values())
    logger.info(
        "Balancing Class 0 across training datasets %s -> %d samples each.",
        counts,
        min_count,
    )

    rng = np.random.default_rng(random_seed)
    balanced_parts: list[pd.DataFrame] = [other_df]

    for ds in present_c0_datasets:
        ds_c0 = (
            train_c0_df[train_c0_df["source_dataset"] == ds]
            .sort_values(["group_id", "image_path"], kind="mergesort")
            .reset_index(drop=True)
        )
        if len(ds_c0) > min_count:
            chosen_idx = np.sort(
                rng.choice(len(ds_c0), size=min_count, replace=False)
            )
            ds_c0 = ds_c0.iloc[chosen_idx]
        balanced_parts.append(ds_c0)

    balanced_df = pd.concat(balanced_parts, ignore_index=True)
    return balanced_df.sort_values(
        ["source_dataset", "group_id", "label", "image_path"], kind="mergesort"
    ).reset_index(drop=True)


def assign_splits(
    df: pd.DataFrame,
    split_ratios: dict[str, float] = config.SPLIT_RATIOS,
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Assign ``train`` / ``val`` / ``test`` (70/15/15) via ``GroupShuffleSplit``.

    - Groups strictly by ``group_id`` (``source_dataset::base_cover_id``).
    - Keeps ALASKA2 strictly in ``split == "ood_test"``.
    - Partitions each training dataset independently so every present dataset
      and class is represented across ``train``, ``val``, and ``test`` while
      maintaining global zero-overlap group guarantees.
    """
    train_ratio = float(split_ratios["train"])
    val_ratio = float(split_ratios["val"])
    test_ratio = float(split_ratios["test"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(f"SPLIT_RATIOS must sum to 1.0, got {split_ratios}.")

    out = df.copy()
    ood_datasets = {
        ds for ds, spec in config.DATASET_ROLES.items() if spec.get("role") == "ood_test"
    }

    out.loc[out["source_dataset"].isin(ood_datasets), "split"] = "ood_test"

    train_datasets = sorted(
        ds for ds in out["source_dataset"].unique().tolist() if ds not in ood_datasets
    )
    holdout_ratio = val_ratio + test_ratio
    test_fraction_of_holdout = test_ratio / holdout_ratio

    for ds_idx, ds in enumerate(train_datasets):
        ds_mask = out["source_dataset"] == ds
        ds_indices = out.index[ds_mask].to_numpy()
        ds_groups = out.loc[ds_mask, "group_id"].to_numpy()
        unique_groups = pd.unique(ds_groups)
        n_groups = len(unique_groups)

        if n_groups == 1:
            logger.warning(
                "Dataset '%s' has only 1 unique group_id; assigning all rows to 'train'.",
                ds,
            )
            out.loc[ds_indices, "split"] = "train"
            continue

        if n_groups == 2:
            logger.warning(
                "Dataset '%s' has only 2 unique group_ids; assigning 1 group to 'train' and 1 to 'test'.",
                ds,
            )
            g0 = unique_groups[0]
            out.loc[ds_indices[ds_groups == g0], "split"] = "train"
            out.loc[ds_indices[ds_groups != g0], "split"] = "test"
            continue

        seed = random_seed + ds_idx
        gss_train = GroupShuffleSplit(
            n_splits=1, test_size=holdout_ratio, random_state=seed
        )
        train_rel_idx, temp_rel_idx = next(
            gss_train.split(ds_indices, groups=ds_groups)
        )
        out.loc[ds_indices[train_rel_idx], "split"] = "train"

        temp_indices = ds_indices[temp_rel_idx]
        temp_groups = ds_groups[temp_rel_idx]
        n_temp_groups = len(pd.unique(temp_groups))

        if n_temp_groups < 2:
            out.loc[temp_indices, "split"] = "val"
            continue

        gss_val_test = GroupShuffleSplit(
            n_splits=1, test_size=test_fraction_of_holdout, random_state=seed
        )
        val_rel_idx, test_rel_idx = next(
            gss_val_test.split(temp_indices, groups=temp_groups)
        )
        out.loc[temp_indices[val_rel_idx], "split"] = "val"
        out.loc[temp_indices[test_rel_idx], "split"] = "test"

    assert_zero_group_overlap(out)
    return out


def assert_zero_group_overlap(df: pd.DataFrame) -> None:
    """Assert zero ``group_id`` overlap across train/val/test/ood_test and ALASKA2 isolation."""
    valid_splits = {"train", "val", "test", "ood_test"}
    observed_splits = set(df["split"].dropna().astype(str).unique().tolist())
    invalid = observed_splits - valid_splits
    assert not invalid, f"Unexpected split names found: {sorted(invalid)}"
    assert (df["split"].astype(str) != "").all(), "Some rows are missing a split assignment."

    # Enforce strict ALASKA2 OOD-only isolation.
    alaska_splits = set(df.loc[df["source_dataset"] == "alaska2", "split"].unique().tolist())
    assert alaska_splits <= {"ood_test"}, (
        f"ALASKA2 leaked outside ood_test: found splits {sorted(alaska_splits)}"
    )
    non_alaska_ood = df[(df["source_dataset"] != "alaska2") & (df["split"] == "ood_test")]
    assert non_alaska_ood.empty, (
        f"Non-ALASKA2 dataset(s) found in ood_test: "
        f"{sorted(non_alaska_ood['source_dataset'].unique().tolist())}"
    )

    # Enforce strict pairwise group_id disjointness across all splits.
    groups_by_split: dict[str, set[str]] = {
        split_name: set(df.loc[df["split"] == split_name, "group_id"].astype(str).tolist())
        for split_name in ("train", "val", "test", "ood_test")
    }
    split_names = list(groups_by_split.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = groups_by_split[s1] & groups_by_split[s2]
            assert not overlap, (
                f"Group leakage detected: {len(overlap)} shared group_id(s) between "
                f"'{s1}' and '{s2}', e.g. {sorted(overlap)[:5]}"
            )


def _materialize_preprocessed_crops(
    df: pd.DataFrame,
    preprocessed_dir: Path = config.PREPROCESSED_DIR,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Save lossless 256x256 RGB PNG crops under ``preprocessed_dir`` and set ``processed_path``."""
    out = df.copy()
    valid_mask = np.ones(len(out), dtype=bool)
    processed_paths: list[str] = []

    if "_abs_path" in out.columns:
        abs_paths = out["_abs_path"].tolist()
    else:
        abs_paths = [
            (config.REPO_ROOT / p) if not Path(p).is_absolute() else Path(p)
            for p in out["image_path"].tolist()
        ]

    rows_iter = zip(
        abs_paths,
        out["image_path"].tolist(),
        out["source_dataset"].tolist(),
        out["split"].tolist(),
        out["stego_algorithm"].tolist(),
    )
    iterator = tqdm(
        rows_iter,
        total=len(out),
        desc="Preprocessing crops",
        unit="img",
    )
    for pos, (src_raw, image_path_str, source_dataset, split_name, stego_algorithm) in enumerate(iterator):
        src_abs = Path(src_raw)
        rel_hash = hashlib.sha1(str(image_path_str).encode("utf-8")).hexdigest()[:10]
        safe_algo = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(stego_algorithm)).strip("_") or "img"
        safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", src_abs.stem).strip("_") or "image"
        dst_path = (
            preprocessed_dir
            / str(source_dataset)
            / str(split_name)
            / safe_algo
            / f"{safe_stem}_{rel_hash}.png"
        )

        try:
            if overwrite or not dst_path.exists():
                cropped_rgb = load_and_preprocess_image(src_abs, target_size=config.IMAGE_SIZE)
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(cropped_rgb, mode="RGB").save(dst_path, format="PNG")
            processed_paths.append(_format_repo_path(dst_path))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            logger.warning("Dropping unreadable/invalid image '%s': %s", src_abs, exc)
            valid_mask[pos] = False
            processed_paths.append("")

    out["processed_path"] = processed_paths
    if not valid_mask.all():
        out = out.loc[valid_mask].reset_index(drop=True)
        assert_zero_group_overlap(out)
    return out


# ---------------------------------------------------------------------------
# End-to-End Pipeline & CLI
# ---------------------------------------------------------------------------
def prepare_splits(
    data_dir: str | Path = config.DATA_DIR,
    output_csv: str | Path = config.SPLITS_CSV_PATH,
    preprocessed_dir: str | Path = config.PREPROCESSED_DIR,
    save_preprocessed: bool = True,
    overwrite_preprocessed: bool = False,
    random_seed: int = config.RANDOM_SEED,
) -> pd.DataFrame:
    """Run scanning, Class 0 balancing, group splitting, verification, and CSV export."""
    raw_df, scan_stats = scan_datasets(data_dir=data_dir)
    if scan_stats:
        logger.info("Scan filter summary: %s", scan_stats)

    balanced_df = balance_class_zero(raw_df, random_seed=random_seed)
    split_df = assign_splits(
        balanced_df,
        split_ratios=config.SPLIT_RATIOS,
        random_seed=random_seed,
    )

    if save_preprocessed:
        split_df = _materialize_preprocessed_crops(
            split_df,
            preprocessed_dir=Path(preprocessed_dir),
            overwrite=overwrite_preprocessed,
        )
    else:
        split_df["processed_path"] = ""

    assert_zero_group_overlap(split_df)

    # Final canonical schema & clean column dtypes.
    final_df = split_df.loc[:, list(config.SPLITS_CSV_COLUMNS)].copy()
    final_df["label"] = final_df["label"].astype(int)
    final_df["is_stego"] = final_df["is_stego"].astype(int)
    final_df["orig_width"] = final_df["orig_width"].astype(int)
    final_df["orig_height"] = final_df["orig_height"].astype(int)
    final_df["jpeg_qf"] = pd.array(
        [int(v) if pd.notna(v) else pd.NA for v in final_df["jpeg_qf"]],
        dtype="Int64",
    )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(out_path, index=False)
    logger.info("Wrote %d split rows to '%s'.", len(final_df), out_path)
    return final_df


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan published StegShield datasets, balance Class 0 across training "
            "datasets, create leakage-free 70/15/15 group splits + ALASKA2 ood_test, "
            "and write data/splits.csv."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.DATA_DIR,
        help="Root directory containing published dataset folders (default: config.DATA_DIR).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=config.SPLITS_CSV_PATH,
        help="Output CSV path (default: data/splits.csv).",
    )
    parser.add_argument(
        "--preprocessed-dir",
        type=Path,
        default=config.PREPROCESSED_DIR,
        help="Output directory for lossless 256x256 RGB PNG crops (default: data/preprocessed).",
    )
    parser.add_argument(
        "--no-save-preprocessed",
        action="store_true",
        help="Skip writing 256x256 PNG crops to data/preprocessed/ (leaves processed_path empty).",
    )
    parser.add_argument(
        "--overwrite-preprocessed",
        action="store_true",
        help="Overwrite existing cached PNG crops in data/preprocessed/.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Random seed for deterministic balancing and splitting (default: {config.RANDOM_SEED}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)

    df = prepare_splits(
        data_dir=args.data_dir,
        output_csv=args.output_csv,
        preprocessed_dir=args.preprocessed_dir,
        save_preprocessed=not args.no_save_preprocessed,
        overwrite_preprocessed=args.overwrite_preprocessed,
        random_seed=args.seed,
    )

    summary = (
        df.groupby(["source_dataset", "split", "label", "class_name"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    logger.info("Split summary:\n%s", summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

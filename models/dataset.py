"""Quality-factor-aware dataset, lossless D4 augmentations, and samplers for StegShield.

Reads sample metadata from ``data/splits.csv`` (path configured in ``config.py``),
loads exact 256x256 uint8 RGB images via ``data.prepare_splits.load_and_preprocess_image``
without resizing (resizing destroys steganographic noise), applies lossless D4
dihedral augmentations strictly during training, and groups batches by JPEG
quality-factor bucket.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from config import CLASS_NAMES, IMAGE_SIZE, NUM_CLASSES, REPO_ROOT, SPLITS_CSV_PATH
from data.prepare_splits import load_and_preprocess_image

# Standard ImageNet normalization statistics (RGB channel order).
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

# JPEG Quality Factor buckets:
#   0 = lossless / unknown (PNG, BMP, missing, NaN, <= 0)
#   1 = QF <= 75
#   2 = QF 76-90
#   3 = QF > 90
NUM_QF_BUCKETS: int = 4
QF_BUCKET_NAMES: Dict[int, str] = {
    0: "lossless_unknown",
    1: "qf_le_75",
    2: "qf_76_90",
    3: "qf_gt_90",
}

_PATH_COLUMNS: Tuple[str, ...] = ("image_path", "filepath", "file_path", "path")
_SPLIT_COLUMNS: Tuple[str, ...] = ("split", "subset", "fold")
_CLASS_COLUMNS: Tuple[str, ...] = ("class_label", "class_id", "label", "target")
_BINARY_COLUMNS: Tuple[str, ...] = ("binary_label", "is_stego", "stego_label")
_QF_COLUMNS: Tuple[str, ...] = ("qf", "quality_factor", "jpeg_qf", "quality")


def _resolve_column(
    fieldnames: Sequence[str],
    candidates: Sequence[str],
    required: bool = True,
) -> Optional[str]:
    """Return the first matching column name from ``candidates``."""
    field_lookup = {name.strip().lower(): name for name in fieldnames if name}
    for candidate in candidates:
        if candidate in field_lookup:
            return field_lookup[candidate]
    if required:
        raise ValueError(
            f"None of expected columns {list(candidates)} found in CSV header {list(fieldnames)}."
        )
    return None


def _parse_qf(raw_value: Any) -> float:
    """Parse a raw JPEG quality factor value; return -1.0 when lossless/unknown."""
    if raw_value is None:
        return -1.0
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if text == "" or text.lower() in {"none", "nan", "null", "lossless", "unknown"}:
            return -1.0
        try:
            qf = float(text)
        except ValueError:
            return -1.0
    else:
        try:
            qf = float(raw_value)
        except (TypeError, ValueError):
            return -1.0

    if not math.isfinite(qf) or qf <= 0:
        return -1.0
    return qf


def get_qf_bucket(qf: Any) -> int:
    """Map a JPEG quality factor to one of ``NUM_QF_BUCKETS`` discrete buckets.

    Buckets:
        0: lossless / unknown (None, NaN, non-positive, or unparseable)
        1: QF <= 75
        2: QF 76-90
        3: QF > 90
    """
    parsed = _parse_qf(qf)
    if parsed <= 0:
        return 0
    if parsed <= 75.0:
        return 1
    if parsed <= 90.0:
        return 2
    return 3


def _parse_class_label(raw_value: Any, num_classes: int = NUM_CLASSES) -> int:
    """Parse an integer class index (or class name from ``config.CLASS_NAMES``)."""
    if raw_value is None:
        raise ValueError("Encountered empty class label in splits CSV.")
    text = str(raw_value).strip()
    try:
        label = int(text)
    except ValueError:
        class_lookup = {str(name).strip().lower(): idx for idx, name in enumerate(CLASS_NAMES)}
        key = text.lower()
        if key not in class_lookup:
            raise ValueError(
                f"Unable to parse class label {raw_value!r}; expected 0..{num_classes - 1} "
                f"or one of {list(CLASS_NAMES)}."
            ) from None
        label = class_lookup[key]

    if not (0 <= label < num_classes):
        raise ValueError(
            f"Class label {label} is out of range for NUM_CLASSES={num_classes}."
        )
    return label


def _parse_binary_label(raw_value: Any, class_label: int) -> int:
    """Parse a binary cover/stego label (0=cover, 1=stego)."""
    if raw_value is None or str(raw_value).strip() == "":
        return int(class_label > 0)
    text = str(raw_value).strip().lower()
    if text in {"0", "0.0", "false", "cover", "clean"}:
        return 0
    if text in {"1", "1.0", "true", "stego"}:
        return 1
    val = int(float(text))
    if val not in (0, 1):
        raise ValueError(f"Binary label must be 0 or 1, got {raw_value!r}.")
    return val


def apply_d4_augmentation(
    image: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply a uniformly sampled lossless D4 dihedral symmetry (flip + 90-deg rot).

    All 8 transformations of the dihedral group D4 are exact pixel permutations
    with zero interpolation, preserving steganographic embedding artifacts.
    """
    if rng is None:
        do_flip = bool(np.random.randint(0, 2))
        rot_k = int(np.random.randint(0, 4))
    else:
        do_flip = bool(rng.integers(0, 2))
        rot_k = int(rng.integers(0, 4))

    out = image
    if do_flip:
        out = np.fliplr(out)
    if rot_k:
        out = np.rot90(out, k=rot_k, axes=(0, 1))
    return np.ascontiguousarray(out)


def image_to_tensor(
    image: np.ndarray,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert a uint8 RGB image (H, W, 3) into an ImageNet-normalized float32 tensor (3, H, W)."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image array with shape (H, W, 3), got {arr.shape}.")
    if arr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image array, got dtype={arr.dtype}.")

    chw = np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(chw)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


class StegShieldDataset(Dataset):
    """Quality-factor-aware PyTorch Dataset for StegShield steganalysis.

    Reads rows from ``data/splits.csv``, loads exact ``IMAGE_SIZE`` uint8 RGB
    images via ``data.prepare_splits.load_and_preprocess_image`` without resizing,
    applies lossless D4 augmentations strictly when ``is_train=True``, and
    normalizes using ImageNet statistics.
    """

    def __init__(
        self,
        splits_csv: Union[str, Path] = SPLITS_CSV_PATH,
        split: Optional[str] = "train",
        is_train: Optional[bool] = None,
        qf_bucket: Optional[int] = None,
        repo_root: Union[str, Path] = REPO_ROOT,
        expected_size: Tuple[int, int] = IMAGE_SIZE,
        num_classes: int = NUM_CLASSES,
        mean: Sequence[float] = IMAGENET_MEAN,
        std: Sequence[float] = IMAGENET_STD,
    ) -> None:
        self.splits_csv = Path(splits_csv)
        self.repo_root = Path(repo_root)
        self.split = split.strip().lower() if split is not None else None
        if is_train is None:
            self.is_train = self.split == "train"
        else:
            self.is_train = bool(is_train)

        if qf_bucket is not None and not (0 <= qf_bucket < NUM_QF_BUCKETS):
            raise ValueError(
                f"qf_bucket must be in [0, {NUM_QF_BUCKETS - 1}], got {qf_bucket}."
            )
        self.qf_bucket_filter = qf_bucket
        self.expected_size = (int(expected_size[0]), int(expected_size[1]))
        self.num_classes = int(num_classes)
        self.mean = tuple(float(m) for m in mean)
        self.std = tuple(float(s) for s in std)

        if not self.splits_csv.exists():
            raise FileNotFoundError(f"Splits CSV not found: {self.splits_csv}")

        self.paths: List[Path] = []
        self.class_labels: List[int] = []
        self.binary_labels: List[int] = []
        self.qf_values: List[float] = []
        self.qf_buckets: List[int] = []

        self._load_metadata()

    def _load_metadata(self) -> None:
        """Load filtered sample metadata using stdlib CSV reader to keep worker memory low."""
        with self.splits_csv.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                raise ValueError(f"Splits CSV has no header row: {self.splits_csv}")

            path_col = _resolve_column(reader.fieldnames, _PATH_COLUMNS, required=True)
            split_col = _resolve_column(
                reader.fieldnames, _SPLIT_COLUMNS, required=(self.split is not None)
            )
            class_col = _resolve_column(reader.fieldnames, _CLASS_COLUMNS, required=True)
            binary_col = _resolve_column(reader.fieldnames, _BINARY_COLUMNS, required=False)
            qf_col = _resolve_column(reader.fieldnames, _QF_COLUMNS, required=False)

            assert path_col is not None and class_col is not None

            for row in reader:
                if self.split is not None and split_col is not None:
                    row_split = str(row.get(split_col, "")).strip().lower()
                    if row_split != self.split:
                        continue

                raw_qf = row.get(qf_col) if qf_col is not None else None
                qf_val = _parse_qf(raw_qf)
                bucket = get_qf_bucket(qf_val)

                if self.qf_bucket_filter is not None and bucket != self.qf_bucket_filter:
                    continue

                raw_path = str(row.get(path_col, "")).strip()
                if not raw_path:
                    raise ValueError(f"Encountered empty image path in {self.splits_csv}.")
                img_path = Path(raw_path)
                if not img_path.is_absolute():
                    img_path = self.repo_root / img_path

                cls_label = _parse_class_label(row.get(class_col), num_classes=self.num_classes)
                raw_bin = row.get(binary_col) if binary_col is not None else None
                bin_label = _parse_binary_label(raw_bin, cls_label)

                self.paths.append(img_path)
                self.class_labels.append(cls_label)
                self.binary_labels.append(bin_label)
                self.qf_values.append(qf_val)
                self.qf_buckets.append(bucket)

    @property
    def bucket_counts(self) -> Dict[int, int]:
        """Return sample count per QF bucket (0..NUM_QF_BUCKETS-1)."""
        counts = {bucket_id: 0 for bucket_id in range(NUM_QF_BUCKETS)}
        for bucket_id in self.qf_buckets:
            counts[bucket_id] += 1
        return counts

    def get_indices_by_qf_bucket(self) -> Dict[int, List[int]]:
        """Group dataset indices by QF bucket ID."""
        grouped: Dict[int, List[int]] = {bucket_id: [] for bucket_id in range(NUM_QF_BUCKETS)}
        for idx, bucket_id in enumerate(self.qf_buckets):
            grouped[bucket_id].append(idx)
        return grouped

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        img_path = self.paths[index]
        image = np.asarray(load_and_preprocess_image(str(img_path)))

        expected_h, expected_w = self.expected_size
        if image.ndim != 3 or image.shape != (expected_h, expected_w, 3):
            raise ValueError(
                f"Expected exact ({expected_h}, {expected_w}, 3) uint8 RGB image with no "
                f"resizing for {img_path}, got shape={image.shape}."
            )
        if image.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 image dtype for {img_path}, got dtype={image.dtype}."
            )

        if self.is_train:
            image = apply_d4_augmentation(image)

        image_tensor = image_to_tensor(image, mean=self.mean, std=self.std)

        return {
            "image": image_tensor,
            "binary_label": torch.tensor(self.binary_labels[index], dtype=torch.float32),
            "class_label": torch.tensor(self.class_labels[index], dtype=torch.long),
            "qf": torch.tensor(self.qf_values[index], dtype=torch.float32),
            "qf_bucket": torch.tensor(self.qf_buckets[index], dtype=torch.long),
            "path": str(img_path),
        }


class QualityFactorBatchSampler(Sampler[List[int]]):
    """Batch sampler that keeps every batch homogeneous in JPEG QF bucket.

    Grouping samples by QF bucket prevents mixing heavily compressed images with
    lossless/near-lossless images in the same BatchNorm batch while shuffling
    both intra-bucket sample order and inter-bucket batch order each epoch.
    """

    def __init__(
        self,
        qf_buckets: Sequence[int],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = seed
        self._epoch = 0

        self.bucket_to_indices: Dict[int, List[int]] = {
            bucket_id: [] for bucket_id in range(NUM_QF_BUCKETS)
        }
        for idx, bucket in enumerate(qf_buckets):
            bucket_id = int(bucket)
            if not (0 <= bucket_id < NUM_QF_BUCKETS):
                raise ValueError(
                    f"QF bucket ID {bucket_id} out of range [0, {NUM_QF_BUCKETS - 1}]."
                )
            self.bucket_to_indices[bucket_id].append(idx)

        self.bucket_counts: Dict[int, int] = {
            bucket_id: len(indices) for bucket_id, indices in self.bucket_to_indices.items()
        }

    def __iter__(self) -> Iterator[List[int]]:
        rng: Optional[np.random.Generator] = None
        if self.shuffle:
            if self.seed is None:
                rng = np.random.default_rng()
            else:
                rng = np.random.default_rng(self.seed + self._epoch)
            self._epoch += 1

        batches: List[List[int]] = []
        for bucket_id in range(NUM_QF_BUCKETS):
            indices = self.bucket_to_indices[bucket_id]
            if not indices:
                continue

            ordered = list(indices)
            if rng is not None:
                perm = rng.permutation(len(ordered))
                ordered = [ordered[i] for i in perm]

            for start in range(0, len(ordered), self.batch_size):
                chunk = ordered[start : start + self.batch_size]
                if self.drop_last and len(chunk) < self.batch_size:
                    continue
                batches.append(chunk)

        if rng is not None and len(batches) > 1:
            batch_perm = rng.permutation(len(batches))
            batches = [batches[i] for i in batch_perm]

        for batch in batches:
            yield batch

    def __len__(self) -> int:
        total = 0
        for count in self.bucket_counts.values():
            if self.drop_last:
                total += count // self.batch_size
            else:
                total += (count + self.batch_size - 1) // self.batch_size
        return total


def create_dataloader(
    splits_csv: Union[str, Path] = SPLITS_CSV_PATH,
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    is_train: Optional[bool] = None,
    use_qf_sampler: Optional[bool] = None,
    shuffle: Optional[bool] = None,
    drop_last: Optional[bool] = None,
    qf_bucket: Optional[int] = None,
    pin_memory: bool = True,
    seed: Optional[int] = None,
    repo_root: Union[str, Path] = REPO_ROOT,
) -> DataLoader:
    """Create a ``StegShieldDataset`` DataLoader with optional QF-bucket batching."""
    effective_is_train = (split.strip().lower() == "train") if is_train is None else bool(is_train)
    effective_shuffle = effective_is_train if shuffle is None else bool(shuffle)
    effective_drop_last = effective_is_train if drop_last is None else bool(drop_last)
    if use_qf_sampler is None:
        effective_use_qf = effective_is_train and qf_bucket is None
    else:
        effective_use_qf = bool(use_qf_sampler)

    dataset = StegShieldDataset(
        splits_csv=splits_csv,
        split=split,
        is_train=effective_is_train,
        qf_bucket=qf_bucket,
        repo_root=repo_root,
    )

    if effective_use_qf:
        batch_sampler = QualityFactorBatchSampler(
            qf_buckets=dataset.qf_buckets,
            batch_size=batch_size,
            shuffle=effective_shuffle,
            drop_last=effective_drop_last,
            seed=seed,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=effective_shuffle,
        drop_last=effective_drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def create_qf_dataloaders(
    splits_csv: Union[str, Path] = SPLITS_CSV_PATH,
    split: str = "val",
    batch_size: int = 32,
    num_workers: int = 4,
    is_train: Optional[bool] = None,
    pin_memory: bool = True,
    repo_root: Union[str, Path] = REPO_ROOT,
    skip_empty: bool = True,
) -> Dict[int, DataLoader]:
    """Create one DataLoader per JPEG QF bucket for per-quality-factor evaluation."""
    effective_is_train = (split.strip().lower() == "train") if is_train is None else bool(is_train)
    loaders: Dict[int, DataLoader] = {}

    for bucket_id in range(NUM_QF_BUCKETS):
        dataset = StegShieldDataset(
            splits_csv=splits_csv,
            split=split,
            is_train=effective_is_train,
            qf_bucket=bucket_id,
            repo_root=repo_root,
        )
        if skip_empty and len(dataset) == 0:
            continue
        loaders[bucket_id] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=effective_is_train and len(dataset) > 0,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    return loaders


__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "NUM_QF_BUCKETS",
    "QF_BUCKET_NAMES",
    "StegShieldDataset",
    "QualityFactorBatchSampler",
    "get_qf_bucket",
    "apply_d4_augmentation",
    "image_to_tensor",
    "create_dataloader",
    "create_qf_dataloaders",
]

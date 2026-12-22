"""Classical image forensics and KV high-pass residual feature extraction for StegShield.

Implements:
- 5x5 Fridrich/Kodovsky KV high-pass residual filter and sliding-window energy map
- 30-dimensional KV residual + classical forensics tabular feature vector
- Classical steganalysis suite (Westfeld & Pfitzmann Chi-Square on top rows + full image,
  PoV parity imbalance, Fridrich RS analysis, pixel/residual neighbor correlations,
  bit-plane entropy, and inline OpenCV texture metrics)
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

try:
    from scipy.stats import chi2 as _scipy_chi2
except ImportError:  # pragma: no cover
    _scipy_chi2 = None

# Exact integer numerator of the 5x5 KV high-pass residual filter (sum = 0).
_KV_KERNEL_NUMERATOR: np.ndarray = np.array(
    [
        [-1, 2, -2, 2, -1],
        [2, -6, 8, -6, 2],
        [-2, 8, -12, 8, -2],
        [2, -6, 8, -6, 2],
        [-1, 2, -2, 2, -1],
    ],
    dtype=np.float32,
)

# Public 5x5 KV high-pass residual kernel normalized by 12.0.
KV_KERNEL: np.ndarray = (_KV_KERNEL_NUMERATOR / np.float32(12.0)).astype(np.float32)

# Ordered names for the 30-dim vector returned by extract_kv_residual_features().
KV_FEATURE_NAMES: tuple[str, ...] = (
    "res_mean",
    "res_std",
    "res_abs_mean",
    "res_energy",
    "res_skew",
    "res_kurtosis",
    "res_q01",
    "res_q05",
    "res_q25",
    "res_q75",
    "res_q95",
    "res_q99",
    "res_r_std",
    "res_g_std",
    "res_b_std",
    "res_r_energy",
    "res_g_energy",
    "res_b_energy",
    "pixel_corr_h",
    "pixel_corr_v",
    "pixel_corr_d",
    "res_corr_h",
    "res_corr_v",
    "res_corr_d",
    "log_chi_square",
    "chi_square_p",
    "pov_parity_imbalance",
    "rs_stego_estimate",
    "bit0_entropy",
    "bit3_entropy",
)

_RS_MASK: np.ndarray = np.array([False, True, True, False], dtype=bool)


def _clean_float(value: float, default: float = 0.0) -> float:
    """Convert numeric scalar to a finite native Python float for JSON safety."""
    fval = float(value)
    if not math.isfinite(fval):
        return float(default)
    return fval


def _safe_border_type(height: int, width: int, min_dim: int = 5) -> int:
    """Select an OpenCV border mode that is safe even on tiny images."""
    if height >= min_dim and width >= min_dim:
        return cv2.BORDER_REFLECT_101
    return cv2.BORDER_REPLICATE


def _ensure_rgb_uint8(img_rgb: np.ndarray) -> np.ndarray:
    """Normalize input image to a contiguous (H, W, 3) uint8 RGB array."""
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, np.newaxis], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[2] == 2:
            arr = np.repeat(arr[:, :, :1], 3, axis=2)
        elif arr.shape[2] > 3:
            arr = arr[:, :, :3]
        elif arr.shape[2] != 3:
            raise ValueError(f"Unsupported channel count in image array: {arr.shape}")
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if arr.size == 0:
        raise ValueError("Input image array is empty")

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)

    if np.issubdtype(arr.dtype, np.floating):
        arr_f = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        max_val = float(np.max(arr_f))
        min_val = float(np.min(arr_f))
        if min_val >= 0.0 and max_val <= 1.0:
            arr_f = arr_f * 255.0
        return np.ascontiguousarray(np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8))

    return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))


def _compute_kv_residual(rgb_u8: np.ndarray) -> np.ndarray:
    """Apply the 5x5 KV high-pass filter per channel and return (H, W, 3) float32 residuals.

    Applies the exact integer numerator first and divides by 12.0 so constant patches
    yield exact 0.0 without float32 1/12 rounding drift.
    """
    h, w = rgb_u8.shape[:2]
    border = _safe_border_type(h, w, min_dim=5)
    filtered = cv2.filter2D(
        rgb_u8.astype(np.float32),
        cv2.CV_32F,
        _KV_KERNEL_NUMERATOR,
        borderType=border,
    )
    return (filtered / np.float32(12.0)).astype(np.float32, copy=False)


def _chi2_sf_fallback(x: float, df: int) -> float:
    """Regularized upper incomplete gamma Q(df/2, x/2) fallback when SciPy is absent."""
    if df <= 0:
        return 0.0
    if x <= 0.0:
        return 1.0
    if not math.isfinite(x):
        return 0.0

    a = 0.5 * float(df)
    z = 0.5 * float(x)
    log_prefactor = a * math.log(z) - z - math.lgamma(a)
    eps = 1e-14
    max_iter = 1000

    if z < a + 1.0:
        # Series representation for P(a, z) = 1 - Q(a, z).
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(max_iter):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) <= abs(total) * eps:
                break
        if log_prefactor < -745.0:
            p_lower = 0.0
        else:
            p_lower = total * math.exp(log_prefactor)
        return min(max(1.0 - p_lower, 0.0), 1.0)

    # Modified Lentz continued fraction for Q(a, z).
    fpmin = 1e-300
    b = z + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h_val = d
    for i in range(1, max_iter + 1):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h_val *= delta
        if abs(delta - 1.0) <= eps:
            break
    if log_prefactor < -745.0:
        return 0.0
    return min(max(math.exp(log_prefactor) * h_val, 0.0), 1.0)


def _chi2_sf(stat: float, df: int) -> float:
    """Survival function P(Chi2_df >= stat) in [0, 1]."""
    if df <= 0 or not math.isfinite(stat):
        return 0.0
    if stat <= 0.0:
        return 1.0
    if _scipy_chi2 is not None:
        return _clean_float(min(max(float(_scipy_chi2.sf(stat, df)), 0.0), 1.0))
    return _clean_float(_chi2_sf_fallback(stat, df))


def _chi_square_slice(channels: list[np.ndarray]) -> tuple[float, float, int]:
    """Compute Westfeld & Pfitzmann PoV Chi-Square statistic and p-value on channel slices."""
    total_stat = 0.0
    total_df = 0
    for ch in channels:
        hist = np.bincount(ch.ravel(), minlength=256).astype(np.float64)
        even = hist[0::2]
        odd = hist[1::2]
        pair_sum = even + odd

        # Standard Pearson validity threshold (expected count >= 5 => pair_sum >= 10),
        # with fallback to all non-empty pairs on sparse regions.
        valid = pair_sum >= 10.0
        if int(np.sum(valid)) < 2:
            valid = pair_sum > 0.0

        k = int(np.sum(valid))
        if k == 0:
            continue

        diff = even[valid] - odd[valid]
        total_stat += float(np.sum((diff * diff) / pair_sum[valid]))
        total_df += k

    if total_df <= 0:
        return 0.0, 0.0, 0
    return total_stat, _chi2_sf(total_stat, total_df), total_df


def _compute_chi_square(rgb_u8: np.ndarray) -> tuple[float, float]:
    """Run Westfeld & Pfitzmann Chi-Square across top-row prefixes and the full image.

    Evaluating top-row prefixes catches sequential LSB embedding that fills only the
    beginning of an image, while evaluating the full image catches full/spread embedding.
    Identical grayscale-as-RGB channels are deduplicated so degrees of freedom are exact.
    """
    if np.array_equal(rgb_u8[:, :, 0], rgb_u8[:, :, 1]) and np.array_equal(
        rgb_u8[:, :, 0], rgb_u8[:, :, 2]
    ):
        channel_indices: tuple[int, ...] = (0,)
    else:
        channel_indices = (0, 1, 2)

    h, w = rgb_u8.shape[:2]
    full_channels = [rgb_u8[:, :, c] for c in channel_indices]
    full_stat, full_p, _ = _chi_square_slice(full_channels)

    best_top_stat = full_stat
    best_top_p = -1.0
    seen_rows: set[int] = {h}
    min_active_pairs = 8 * len(channel_indices)

    for frac in (0.10, 0.25, 0.50):
        n_rows = int(round(h * frac))
        if n_rows < 4 or n_rows in seen_rows:
            continue
        if n_rows * w * len(channel_indices) < 512:
            continue
        seen_rows.add(n_rows)
        slice_channels = [rgb_u8[:n_rows, :, c] for c in channel_indices]
        stat, p_val, df = _chi_square_slice(slice_channels)
        if df >= min_active_pairs and p_val > best_top_p:
            best_top_p = p_val
            best_top_stat = stat

    if best_top_p > full_p and best_top_p > 0.01:
        return _clean_float(best_top_stat), _clean_float(min(max(best_top_p, 0.0), 1.0))

    combined_p = max(full_p, best_top_p) if best_top_p >= 0.0 else full_p
    return _clean_float(full_stat), _clean_float(min(max(combined_p, 0.0), 1.0))


def _compute_pov_parity_imbalance(rgb_u8: np.ndarray) -> float:
    """Compute frequency-weighted Pairs-of-Values parity imbalance in [0, 1].

    Computed per channel and averaged so opposite-sign imbalances across R/G/B
    cannot cancel each other out. Approaches 0 under full LSB replacement.
    """
    imbalances: list[float] = []
    for c in range(3):
        hist = np.bincount(rgb_u8[:, :, c].ravel(), minlength=256).astype(np.float64)
        total = float(np.sum(hist))
        if total <= 0.0:
            imbalances.append(0.0)
            continue
        even = hist[0::2]
        odd = hist[1::2]
        imbalances.append(float(np.sum(np.abs(even - odd)) / total))
    return _clean_float(min(max(float(np.mean(imbalances)), 0.0), 1.0))


def _rs_group_fractions(groups: np.ndarray) -> tuple[float, float, float, float]:
    """Compute (R_M, S_M, R_-M, S_-M) fractions for (G, 4) int32 pixel groups."""
    f0 = (
        np.abs(groups[:, 1] - groups[:, 0])
        + np.abs(groups[:, 2] - groups[:, 1])
        + np.abs(groups[:, 3] - groups[:, 2])
    )

    pos = groups.copy()
    pos[:, _RS_MASK] = pos[:, _RS_MASK] ^ 1
    f_pos = (
        np.abs(pos[:, 1] - pos[:, 0])
        + np.abs(pos[:, 2] - pos[:, 1])
        + np.abs(pos[:, 3] - pos[:, 2])
    )

    neg = groups.copy()
    neg[:, _RS_MASK] = ((neg[:, _RS_MASK] + 1) ^ 1) - 1
    f_neg = (
        np.abs(neg[:, 1] - neg[:, 0])
        + np.abs(neg[:, 2] - neg[:, 1])
        + np.abs(neg[:, 3] - neg[:, 2])
    )

    n = float(groups.shape[0])
    r_m = float(np.sum(f_pos > f0)) / n
    s_m = float(np.sum(f_pos < f0)) / n
    r_neg_m = float(np.sum(f_neg > f0)) / n
    s_neg_m = float(np.sum(f_neg < f0)) / n
    return r_m, s_m, r_neg_m, s_neg_m


def _rs_estimate_channel(channel: np.ndarray) -> float:
    """Estimate LSB embedding rate in [0, 1] for a single 2D channel via Fridrich RS analysis."""
    h, w = channel.shape
    group_blocks: list[np.ndarray] = []

    w_trim = (w // 4) * 4
    if w_trim >= 4:
        group_blocks.append(channel[:, :w_trim].reshape(-1, 4))

    h_trim = (h // 4) * 4
    if h_trim >= 4:
        group_blocks.append(channel[:h_trim, :].T.reshape(-1, 4))

    if not group_blocks:
        return 0.0

    groups = np.concatenate(group_blocks, axis=0).astype(np.int32, copy=False)
    if groups.shape[0] == 0:
        return 0.0

    r_m, s_m, r_neg_m, s_neg_m = _rs_group_fractions(groups)
    r_m_inv, s_m_inv, r_neg_m_inv, s_neg_m_inv = _rs_group_fractions(groups ^ 1)

    d0 = r_m - s_m
    d1 = r_m_inv - s_m_inv
    d_neg0 = r_neg_m - s_neg_m
    d_neg1 = r_neg_m_inv - s_neg_m_inv

    # Fridrich, Goljan & Du (2001) RS quadratic: a*x^2 + b*x + c = 0, p = x / (x - 0.5).
    a = 2.0 * (d1 + d0)
    b = d_neg0 - d_neg1 - d1 - 3.0 * d0
    c = d0 - d_neg0

    if abs(a) <= 1e-12:
        if abs(b) > 1e-12:
            x = -c / b
            p = 1.0 if abs(x - 0.5) <= 1e-12 else x / (x - 0.5)
        elif abs(c) > 1e-6 and abs(d0) < 1e-3 and abs(d1) < 1e-3:
            # Degenerate p -> 1 limit where d0 ~= d1 ~= 0 while d_-0 != 0.
            p = 1.0
        else:
            p = 0.0
        return _clean_float(min(max(p, 0.0), 1.0))

    discriminant = b * b - 4.0 * a * c
    if discriminant >= 0.0:
        sqrt_disc = math.sqrt(discriminant)
        r1 = (-b + sqrt_disc) / (2.0 * a)
        r2 = (-b - sqrt_disc) / (2.0 * a)
        x = r1 if abs(r1) < abs(r2) else r2
        if abs(x - 0.5) <= 1e-12:
            p = 1.0 if x < 0.0 else 0.0
        else:
            p = x / (x - 0.5)
    else:
        # Complex roots due to finite-sample noise: clean side if c >= 0, else vertex fallback.
        if c >= 0.0:
            p = 0.0
        else:
            x = -b / (2.0 * a)
            if x <= 0.0:
                p = x / (x - 0.5)
            else:
                denom = abs(d_neg0) + 1e-12
                p = 1.0 - min(abs(d0) / denom, 1.0)

    return _clean_float(min(max(p, 0.0), 1.0))


def _compute_rs_stego_estimate(rgb_u8: np.ndarray) -> float:
    """Compute Fridrich RS steganography payload estimate in [0, 1] across RGB channels."""
    if np.array_equal(rgb_u8[:, :, 0], rgb_u8[:, :, 1]) and np.array_equal(
        rgb_u8[:, :, 0], rgb_u8[:, :, 2]
    ):
        return _rs_estimate_channel(rgb_u8[:, :, 0])

    estimates = [_rs_estimate_channel(rgb_u8[:, :, c]) for c in range(3)]
    return _clean_float(min(max(float(np.mean(estimates)), 0.0), 1.0))


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Numerically stable Pearson correlation in [-1, 1], returning 0.0 on constant inputs."""
    if a.size < 2:
        return 0.0
    a64 = a.astype(np.float64, copy=False)
    b64 = b.astype(np.float64, copy=False)
    a_c = a64 - np.mean(a64)
    b_c = b64 - np.mean(b64)
    denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(b_c * b_c)))
    if denom <= 1e-12 or not math.isfinite(denom):
        return 0.0
    corr = float(np.sum(a_c * b_c) / denom)
    if not math.isfinite(corr):
        return 0.0
    return float(min(max(corr, -1.0), 1.0))


def _array_hvd_correlations(arr_rgb: np.ndarray) -> tuple[float, float, float]:
    """Compute mean horizontal, vertical, and diagonal neighbor correlations across RGB channels."""
    h, w = arr_rgb.shape[:2]
    if np.array_equal(arr_rgb[:, :, 0], arr_rgb[:, :, 1]) and np.array_equal(
        arr_rgb[:, :, 0], arr_rgb[:, :, 2]
    ):
        channels = (0,)
    else:
        channels = (0, 1, 2)

    h_corrs: list[float] = []
    v_corrs: list[float] = []
    d_corrs: list[float] = []

    for c in channels:
        plane = arr_rgb[:, :, c]
        h_corrs.append(_safe_pearson(plane[:, :-1], plane[:, 1:]) if w >= 2 else 0.0)
        v_corrs.append(_safe_pearson(plane[:-1, :], plane[1:, :]) if h >= 2 else 0.0)
        d_corrs.append(
            _safe_pearson(plane[:-1, :-1], plane[1:, 1:]) if (h >= 2 and w >= 2) else 0.0
        )

    return (
        _clean_float(float(np.mean(h_corrs))),
        _clean_float(float(np.mean(v_corrs))),
        _clean_float(float(np.mean(d_corrs))),
    )


def _compute_bitplane_entropy(rgb_u8: np.ndarray, bit: int) -> float:
    """Compute normalized [0, 1] spatial bit-plane entropy for a given bit index (0..7).

    Uses non-overlapping 2x2 bit blocks (4-bit symbols, normalized by 4.0 bits) so both
    marginal 0/1 bias and 2D spatial bit-plane structure are captured. Falls back to
    1-bit Bernoulli entropy on images smaller than 2x2.
    """
    h, w = rgb_u8.shape[:2]
    bits = ((rgb_u8 >> bit) & 1).astype(np.uint8, copy=False)

    if h < 2 or w < 2:
        p1 = float(np.mean(bits))
        p0 = 1.0 - p1
        ent = 0.0
        if p0 > 0.0:
            ent -= p0 * math.log2(p0)
        if p1 > 0.0:
            ent -= p1 * math.log2(p1)
        return _clean_float(min(max(ent, 0.0), 1.0))

    h2 = (h // 2) * 2
    w2 = (w // 2) * 2
    entropies: list[float] = []
    for c in range(3):
        b = bits[:h2, :w2, c]
        symbols = (
            (b[0::2, 0::2] << 3)
            | (b[0::2, 1::2] << 2)
            | (b[1::2, 0::2] << 1)
            | b[1::2, 1::2]
        ).ravel()
        counts = np.bincount(symbols, minlength=16).astype(np.float64)
        total = float(np.sum(counts))
        if total <= 0.0:
            entropies.append(0.0)
            continue
        probs = counts[counts > 0.0] / total
        h_norm = float(-np.sum(probs * np.log2(probs)) / 4.0)
        entropies.append(min(max(h_norm, 0.0), 1.0))

    return _clean_float(float(np.mean(entropies)))


def _compute_texture_metrics(rgb_u8: np.ndarray) -> dict[str, Any]:
    """Compute inline OpenCV texture metrics and rule-based texture tier (no circular imports).

    Metrics:
    - local_variance: mean 7x7 box-blur local variance of grayscale luminance
    - edge_magnitude: mean 3x3 Sobel gradient magnitude
    - laplacian_energy: variance of 3x3 Laplacian response
    - texture_tier: rule-based "Low" | "Medium" | "High"
    """
    gray_f64 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float64)
    h, w = gray_f64.shape

    border_7 = _safe_border_type(h, w, min_dim=7)
    k7 = (max(1, min(7, w)), max(1, min(7, h)))
    local_mean = cv2.blur(gray_f64, k7, borderType=border_7)
    local_sq_mean = cv2.blur(gray_f64 * gray_f64, k7, borderType=border_7)
    local_var_map = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)
    local_variance = _clean_float(float(np.mean(local_var_map)))

    border_3 = _safe_border_type(h, w, min_dim=3)
    sobel_x = cv2.Sobel(gray_f64, cv2.CV_64F, 1, 0, ksize=3, borderType=border_3)
    sobel_y = cv2.Sobel(gray_f64, cv2.CV_64F, 0, 1, ksize=3, borderType=border_3)
    edge_magnitude = _clean_float(float(np.mean(np.hypot(sobel_x, sobel_y))))

    laplacian = cv2.Laplacian(gray_f64, cv2.CV_64F, ksize=3, borderType=border_3)
    laplacian_energy = _clean_float(float(np.var(laplacian)))

    # Rule-based multi-signal tiering (each metric votes 0=Low, 1=Medium, 2=High).
    score = 0
    if local_variance >= 450.0:
        score += 2
    elif local_variance >= 100.0:
        score += 1

    if edge_magnitude >= 85.0:
        score += 2
    elif edge_magnitude >= 30.0:
        score += 1

    if laplacian_energy >= 2500.0:
        score += 2
    elif laplacian_energy >= 500.0:
        score += 1

    if score <= 1:
        texture_tier = "Low"
    elif score <= 4:
        texture_tier = "Medium"
    else:
        texture_tier = "High"

    return {
        "local_variance": local_variance,
        "edge_magnitude": edge_magnitude,
        "laplacian_energy": laplacian_energy,
        "texture_tier": texture_tier,
    }


def compute_kv_residual_energy_map(img_rgb: np.ndarray, window: int = 16) -> np.ndarray:
    """Compute a robust 99th-percentile normalized [0, 1] 2D float32 KV residual energy map.

    Args:
        img_rgb: RGB image array of shape (H, W, 3) (uint8 or float).
        window: Sliding-window size (pixels) for local residual energy averaging.

    Returns:
        2D float32 numpy array of shape (H, W) with values in [0.0, 1.0].
    """
    rgb_u8 = _ensure_rgb_uint8(img_rgb)
    h, w = rgb_u8.shape[:2]

    residual = _compute_kv_residual(rgb_u8)
    pixel_energy = np.mean(residual * residual, axis=2).astype(np.float32)

    win = max(1, int(window))
    kw = max(1, min(win, w))
    kh = max(1, min(win, h))
    border = _safe_border_type(h, w, min_dim=max(kw, kh))

    local_energy = cv2.boxFilter(
        pixel_energy,
        ddepth=cv2.CV_32F,
        ksize=(kw, kh),
        normalize=True,
        borderType=border,
    )
    local_energy = np.maximum(np.nan_to_num(local_energy, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    p99 = float(np.percentile(local_energy, 99.0))
    if p99 > 1e-9:
        norm_map = np.clip(local_energy / np.float32(p99), 0.0, 1.0)
    else:
        max_val = float(np.max(local_energy))
        if max_val > 1e-9:
            norm_map = np.clip(local_energy / np.float32(max_val), 0.0, 1.0)
        else:
            norm_map = np.zeros((h, w), dtype=np.float32)

    return np.ascontiguousarray(norm_map, dtype=np.float32)


def extract_kv_residual_features(img_rgb: np.ndarray) -> np.ndarray:
    """Extract the 30-dimensional float32 KV residual & classical forensics feature vector.

    Feature layout (see KV_FEATURE_NAMES):
      [0..5]   Global residual mean, std, abs-mean, energy, skew, excess kurtosis
      [6..11]  Global residual quantiles (1st, 5th, 25th, 75th, 95th, 99th percentiles)
      [12..17] Per-channel (R, G, B) residual std and residual energy
      [18..23] Pixel (H, V, D) and residual (H, V, D) neighbor Pearson correlations
      [24..29] log1p(Chi-Square), Chi-Square p, PoV parity imbalance, RS estimate,
               bit-0 entropy, bit-3 entropy

    Args:
        img_rgb: RGB image array of shape (H, W, 3).

    Returns:
        1D float32 numpy array of shape (30,) with all finite values.
    """
    rgb_u8 = _ensure_rgb_uint8(img_rgb)
    residual = _compute_kv_residual(rgb_u8)
    res64 = residual.astype(np.float64, copy=False)
    res_flat = res64.ravel()

    res_mean = float(np.mean(res_flat))
    centered = res_flat - res_mean
    res_var = float(np.mean(centered * centered))
    res_std = math.sqrt(max(res_var, 0.0))
    res_abs_mean = float(np.mean(np.abs(res_flat)))
    res_energy = float(np.mean(res_flat * res_flat))

    if res_std > 1e-6:
        z = centered / res_std
        z2 = z * z
        res_skew = float(np.mean(z2 * z))
        res_kurtosis = float(np.mean(z2 * z2) - 3.0)
    else:
        res_skew = 0.0
        res_kurtosis = 0.0

    q01, q05, q25, q75, q95, q99 = [
        float(v) for v in np.percentile(res_flat, [1.0, 5.0, 25.0, 75.0, 95.0, 99.0])
    ]

    ch_stds = [float(np.std(res64[:, :, c])) for c in range(3)]
    ch_energies = [float(np.mean(res64[:, :, c] * res64[:, :, c])) for c in range(3)]

    px_h, px_v, px_d = _array_hvd_correlations(rgb_u8)
    res_h, res_v, res_d = _array_hvd_correlations(residual)

    chi_stat, chi_p = _compute_chi_square(rgb_u8)
    log_chi_stat = math.log1p(max(chi_stat, 0.0))
    pov_imbalance = _compute_pov_parity_imbalance(rgb_u8)
    rs_estimate = _compute_rs_stego_estimate(rgb_u8)
    bit0_entropy = _compute_bitplane_entropy(rgb_u8, bit=0)
    bit3_entropy = _compute_bitplane_entropy(rgb_u8, bit=3)

    features = np.array(
        [
            res_mean,
            res_std,
            res_abs_mean,
            res_energy,
            res_skew,
            res_kurtosis,
            q01,
            q05,
            q25,
            q75,
            q95,
            q99,
            ch_stds[0],
            ch_stds[1],
            ch_stds[2],
            ch_energies[0],
            ch_energies[1],
            ch_energies[2],
            px_h,
            px_v,
            px_d,
            res_h,
            res_v,
            res_d,
            log_chi_stat,
            chi_p,
            pov_imbalance,
            rs_estimate,
            bit0_entropy,
            bit3_entropy,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def compute_classical_forensics(img_rgb: np.ndarray) -> dict[str, Any]:
    """Compute classical image forensics metrics matching the StegShield frozen schema.

    Does not include ``tile_analysis`` (added downstream).

    Args:
        img_rgb: RGB image array of shape (H, W, 3).

    Returns:
        JSON-serializable dict matching the frozen ``forensic_metrics`` contract.
    """
    rgb_u8 = _ensure_rgb_uint8(img_rgb)
    residual = _compute_kv_residual(rgb_u8)

    chi_stat, chi_p = _compute_chi_square(rgb_u8)
    pov_imbalance = _compute_pov_parity_imbalance(rgb_u8)
    rs_estimate = _compute_rs_stego_estimate(rgb_u8)

    px_h, px_v, _ = _array_hvd_correlations(rgb_u8)
    res_h, res_v, _ = _array_hvd_correlations(residual)

    kv_residual_energy = _clean_float(float(np.mean(residual.astype(np.float64) ** 2)))
    lsb_entropy = _compute_bitplane_entropy(rgb_u8, bit=0)
    texture_metrics = _compute_texture_metrics(rgb_u8)

    return {
        "chi_square_stat": chi_stat,
        "chi_square_p": chi_p,
        "pov_parity_imbalance": pov_imbalance,
        "rs_stego_estimate": rs_estimate,
        "neighbor_correlation": {
            "pixel_horizontal": px_h,
            "pixel_vertical": px_v,
            "pixel_mean": _clean_float(0.5 * (px_h + px_v)),
            "residual_horizontal": res_h,
            "residual_vertical": res_v,
            "residual_mean": _clean_float(0.5 * (res_h + res_v)),
        },
        "kv_residual_energy": kv_residual_energy,
        "lsb_entropy": lsb_entropy,
        "texture_metrics": texture_metrics,
    }


__all__ = [
    "KV_KERNEL",
    "KV_FEATURE_NAMES",
    "compute_kv_residual_energy_map",
    "extract_kv_residual_features",
    "compute_classical_forensics",
]

extract_kv_features = extract_kv_residual_features
compute_classical_stats = compute_classical_forensics

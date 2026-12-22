"""Read-only steganographic payload preview extractor and bit-plane visualizer for StegShield.

All decoding operates on the FULL UNCROPPED RGB image (never center-cropped or resized)
so sequential headers starting at pixel (0, 0) are preserved. Extracted previews are
strictly read-only text strings truncated to ``max_preview_chars`` and are NEVER executed.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Maximum bytes decoded from a framed length header or scanned during raw fallback.
_MAX_HEADER_PAYLOAD_BYTES: int = 1_000_000
_MAX_RAW_SCAN_BYTES: int = 65_536
_MIN_HEADER_PAYLOAD_BYTES: int = 4
_PRINTABLE_THRESHOLD: float = 0.85

# Common sentinel markers appended by custom LSB/SSB encoders.
_EOF_SENTINELS: tuple[str, ...] = (
    "<<<END>>>",
    "#####",
    "==END==",
    "<EOF>",
    "[EOF]",
)

# Read-only IOC regex patterns.
_POWERSHELL_RE = re.compile(
    r"(?i)(?:"
    r"\bpowershell(?:\.exe)?\b"
    r"|\binvoke-expression\b"
    r"|\binvoke-webrequest\b"
    r"|\biex\s*\("
    r"|\bnew-object\s+net\.webclient\b"
    r"|\bdownloadstring\s*\("
    r"|\bfrombase64string\b"
    r"|-(?:enc|encodedcommand)\s+[A-Za-z0-9+/=]{8,}"
    r"|\bstart-process\b"
    r")"
)

_URL_RE = re.compile(
    r"(?i)\b(?:https?|ftp)://"
    r"(?:localhost|(?:\d{1,3}\.){3}\d{1,3}|[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)"
    r"(?::\d{1,5})?(?:/[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*)?"
)

_JS_HTML_RE = re.compile(
    r"(?i)(?:"
    r"<\s*script\b[^>]*>"
    r"|<\s*/\s*script\s*>"
    r"|<\s*iframe\b[^>]*>"
    r"|<\s*(?:html|body|img|svg|object|embed)\b[^>]*>"
    r"|\bjavascript\s*:"
    r"|\bdocument\.(?:cookie|write|location|createElement)\b"
    r"|\bwindow\.location\b"
    r"|\bon(?:error|load|click|mouseover)\s*="
    r"|\beval\s*\("
    r")"
)

_ETH_ADDR_RE = re.compile(r"\b0[xX][a-fA-F0-9]{40}\b")
_BTC_LEGACY_RE = re.compile(r"\b[13][a-km-zA-HJ-NP-Z1-9]{25,34}\b")
_BTC_BECH32_RE = re.compile(r"\bbc1[a-z0-9]{25,62}\b")

_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])"
)

# Contiguous printable ASCII byte runs used in raw fallback scanning.
_PRINTABLE_RUN_RE = re.compile(rb"[\x20-\x7e\t\r\n]{10,}")
_CLEAN_ALPHA_RE = re.compile(r"^[A-Za-z]+(?:['-][A-Za-z]+)*$")
_CLEAN_ALNUM_RE = re.compile(r"^(?:[0-9]+(?:[.,:/-][0-9]+)*|[A-Za-z]{2,}[0-9]+)$")
_OUTER_PUNCT = ".,!?;:'\"()[]{}"

_FAMILY_ID_MAP: dict[int, str] = {
    0: "Clean",
    1: "Sequential LSB",
    2: "Multi-Bit SSB",
    3: "Adaptive S-UNIWARD",
}

_NON_BASE64_IOC_TAGS: frozenset[str] = frozenset(
    {"PowerShell", "URL", "JavaScript/HTML", "Crypto Address"}
)


def _normalize_family(predicted_family: Any) -> str:
    """Normalize predicted family label (str or int class id) for routing decisions."""
    if predicted_family is None:
        return ""
    if isinstance(predicted_family, int):
        return _FAMILY_ID_MAP.get(predicted_family, "")
    return str(predicted_family).strip()


def _is_adaptive_family(family_name: str) -> bool:
    """Return True if the predicted family refers to Adaptive S-UNIWARD."""
    lower = family_name.lower()
    return "uniward" in lower or "adaptive" in lower


def _is_ssb_family(family_name: str) -> bool:
    """Return True if the predicted family refers to Multi-Bit SSB."""
    lower = family_name.lower()
    return "ssb" in lower or "multi-bit" in lower or "multibit" in lower


def _pil_to_full_rgb_array(pil_img: Image.Image | np.ndarray) -> np.ndarray:
    """Convert PIL image (or array) to a full uncropped contiguous (H, W, 3) uint8 RGB array."""
    if isinstance(pil_img, Image.Image):
        rgb_img = pil_img.convert("RGB")
        arr = np.asarray(rgb_img, dtype=np.uint8)
    else:
        arr = np.asarray(pil_img)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, np.newaxis], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected RGB PIL image or (H, W, 3) array, got shape {arr.shape}")
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.size == 0:
        raise ValueError("Input image is empty")
    return np.ascontiguousarray(arr)


def _is_printable_char(ch: str) -> bool:
    """Return True if ch is a valid printable UTF-8/ASCII text character or standard whitespace."""
    if ch == "\ufffd":
        return False
    if ch in ("\n", "\r", "\t"):
        return True
    code = ord(ch)
    if 32 <= code <= 126:
        return True
    return code >= 160 and ch.isprintable()


def _printable_ratio(text: str) -> float:
    """Compute fraction of printable UTF-8/ASCII characters in text."""
    if not text:
        return 0.0
    printable_count = sum(1 for ch in text if _is_printable_char(ch))
    return printable_count / float(len(text))


def _is_degenerate_repetition(text: str) -> bool:
    """Reject monotonous bit-plane stripe artifacts such as 'UUUUUUUUUUUUUUUU'."""
    stripped = text.strip()
    if len(stripped) < _MIN_HEADER_PAYLOAD_BYTES:
        return True
    if len(stripped) >= 16 and len(set(stripped)) <= 2:
        return True
    return False


def _is_valid_base64_token(token: str) -> bool:
    """Validate that a candidate token is plausible Base64 and not a 40-char 0x hex address."""
    if _ETH_ADDR_RE.fullmatch(token):
        return False
    if len(token) < 16 or (len(token) % 4) != 0:
        return False

    has_upper = any("A" <= c <= "Z" for c in token)
    has_lower = any("a" <= c <= "z" for c in token)
    has_digit = any("0" <= c <= "9" for c in token)
    has_sym = ("+" in token) or ("/" in token) or ("=" in token)
    if (int(has_upper) + int(has_lower) + int(has_digit) + int(has_sym)) < 2:
        return False

    try:
        decoded = base64.b64decode(token, validate=True)
    except Exception:
        return False
    return len(decoded) >= 12


def tag_iocs(text: str) -> list[str]:
    """Perform read-only regex IOC tagging on extracted payload text (never executed).

    Tags:
      - ``PowerShell``
      - ``URL``
      - ``JavaScript/HTML``
      - ``Crypto Address``
      - ``Base64`` (explicitly excluding 40-char ``0x`` hex addresses and matched crypto addresses)
      - ``Plaintext`` (assigned when text is non-empty and no specific IOC matched)
    """
    if not text or not text.strip():
        return []

    tags: list[str] = []

    if _POWERSHELL_RE.search(text):
        tags.append("PowerShell")
    if _URL_RE.search(text):
        tags.append("URL")
    if _JS_HTML_RE.search(text):
        tags.append("JavaScript/HTML")

    has_eth = bool(_ETH_ADDR_RE.search(text))
    has_btc = bool(_BTC_LEGACY_RE.search(text) or _BTC_BECH32_RE.search(text))
    if has_eth or has_btc:
        tags.append("Crypto Address")

    # Exclude 40-char 0x hex addresses (and matched crypto addresses) from Base64 detection.
    text_for_b64 = _ETH_ADDR_RE.sub(" ", text)
    if has_btc:
        text_for_b64 = _BTC_LEGACY_RE.sub(" ", text_for_b64)
        text_for_b64 = _BTC_BECH32_RE.sub(" ", text_for_b64)

    for match in _BASE64_CANDIDATE_RE.finditer(text_for_b64):
        if _is_valid_base64_token(match.group(0)):
            tags.append("Base64")
            break

    if not tags:
        tags.append("Plaintext")

    return tags


def _has_non_base64_ioc(text: str) -> bool:
    """Return True if text matches at least one non-Base64 IOC pattern."""
    tags = tag_iocs(text)
    return any(t in _NON_BASE64_IOC_TAGS for t in tags)


def _is_clean_casing(word: str) -> bool:
    """Return True if word is lowercase, UPPERCASE, or Title-case (not random mixed case)."""
    if len(word) <= 1:
        return True
    return word.islower() or word.isupper() or (word[0].isupper() and word[1:].islower())


def _is_coherent_multiword_text(text: str, min_chars: int = 20) -> bool:
    """Strict coherence heuristic so random S-UNIWARD bits never false-positive."""
    cleaned = text.strip()
    if len(cleaned) < min_chars or _is_degenerate_repetition(cleaned):
        return False
    if _printable_ratio(cleaned) < 0.95:
        return False

    tokens = cleaned.split()
    if len(tokens) < 3:
        return False

    space_ratio = cleaned.count(" ") / float(len(cleaned))
    if space_ratio < 0.05 or space_ratio > 0.35:
        return False

    non_space = [ch for ch in cleaned if not ch.isspace()]
    if not non_space:
        return False

    alnum_ratio = sum(1 for ch in non_space if ch.isalnum()) / float(len(non_space))
    if alnum_ratio < 0.78:
        return False

    clean_alpha_words: list[str] = []
    clean_tokens = 0
    well_cased_alpha = 0
    for tok in tokens:
        core = tok.strip(_OUTER_PUNCT)
        if not core:
            continue
        if _CLEAN_ALPHA_RE.match(core):
            clean_tokens += 1
            if len(core) >= 2:
                clean_alpha_words.append(core)
                if _is_clean_casing(core):
                    well_cased_alpha += 1
        elif _CLEAN_ALNUM_RE.match(core):
            clean_tokens += 1

    if len(clean_alpha_words) < 3:
        return False
    if (clean_tokens / float(len(tokens))) < 0.70:
        return False
    if (well_cased_alpha / float(len(clean_alpha_words))) < 0.75:
        return False
    if max(len(w) for w in clean_alpha_words) < 3:
        return False

    letters = "".join(clean_alpha_words)
    vowels = sum(1 for ch in letters if ch.lower() in "aeiouy")
    vowel_ratio = vowels / float(len(letters))
    if vowel_ratio < 0.18 or vowel_ratio > 0.70:
        return False

    return True


def _strip_eof_sentinels(text: str) -> str:
    """Truncate text before the earliest known EOF sentinel marker, if present."""
    earliest = len(text)
    for marker in _EOF_SENTINELS:
        idx = text.find(marker)
        if idx != -1 and idx < earliest:
            earliest = idx
    return text[:earliest]


def _unpack_bits_slice(bit_stream: np.ndarray, bit_offset: int, num_bytes: int) -> bytes:
    """Pack ``num_bytes * 8`` MSB-first bits starting at ``bit_offset`` into bytes."""
    end = bit_offset + (num_bytes * 8)
    if num_bytes <= 0 or bit_offset < 0 or end > bit_stream.size:
        return b""
    return np.packbits(bit_stream[bit_offset:end], bitorder="big").tobytes()


def _try_be_length_header_decode(
    bit_stream: np.ndarray,
    header_bits: int,
) -> str | None:
    """Decode big-endian length-prefixed payload (16/32/64-bit) with >=85% printable check."""
    if bit_stream.size < header_bits + (_MIN_HEADER_PAYLOAD_BYTES * 8):
        return None

    header_bytes = _unpack_bits_slice(bit_stream, 0, header_bits // 8)
    payload_len = int.from_bytes(header_bytes, byteorder="big", signed=False)

    max_avail_bytes = (bit_stream.size - header_bits) // 8
    max_allowed = min(max_avail_bytes, _MAX_HEADER_PAYLOAD_BYTES)
    if payload_len < _MIN_HEADER_PAYLOAD_BYTES or payload_len > max_allowed:
        return None

    payload_bytes = _unpack_bits_slice(bit_stream, header_bits, payload_len)
    if len(payload_bytes) != payload_len:
        return None

    # Reject binary blobs containing excessive NUL padding inside the declared length.
    if payload_bytes.count(0) > int(payload_len * (1.0 - _PRINTABLE_THRESHOLD)):
        return None

    text = payload_bytes.decode("utf-8", errors="replace")
    if _printable_ratio(text) < _PRINTABLE_THRESHOLD:
        return None
    if _is_degenerate_repetition(text):
        return None

    return text


def _decode_opencv_lsbsteg_bgr(rgb: np.ndarray) -> tuple[str, str, int] | None:
    """OpenCV LSBSteg BGR 1-bit decoder checking 16-bit and 64-bit big-endian length headers."""
    bgr_bits = (rgb[:, :, ::-1].ravel() & 1).astype(np.uint8, copy=False)

    for header_bits, label in ((16, "16bit"), (64, "64bit")):
        text = _try_be_length_header_decode(bgr_bits, header_bits=header_bits)
        if text is not None:
            return text, f"opencv_lsbsteg_bgr_{label}", 0

    return None


def _channel_bit_streams(rgb: np.ndarray, bit_plane: int) -> list[tuple[str, np.ndarray]]:
    """Extract bit-plane streams across RGB, BGR, R, G, B orderings."""
    bgr = rgb[:, :, ::-1]
    return [
        ("rgb", ((rgb.ravel() >> bit_plane) & 1).astype(np.uint8, copy=False)),
        ("bgr", ((bgr.ravel() >> bit_plane) & 1).astype(np.uint8, copy=False)),
        ("r", ((rgb[:, :, 0].ravel() >> bit_plane) & 1).astype(np.uint8, copy=False)),
        ("g", ((rgb[:, :, 1].ravel() >> bit_plane) & 1).astype(np.uint8, copy=False)),
        ("b", ((rgb[:, :, 2].ravel() >> bit_plane) & 1).astype(np.uint8, copy=False)),
    ]


def _scan_raw_stream_for_payload(
    bit_stream: np.ndarray,
    allow_nul_prefix: bool = False,
) -> str | None:
    """Scan the leading bytes of a bit stream for IOCs or coherent multi-word text."""
    n_bytes = min(bit_stream.size // 8, _MAX_RAW_SCAN_BYTES)
    if n_bytes < 10:
        return None

    raw_bytes = _unpack_bits_slice(bit_stream, 0, n_bytes)

    # Optional byte-0 NUL-terminated ASCII/UTF-8 check (used for SSB-4 unframed payloads).
    if allow_nul_prefix:
        nul_idx = raw_bytes.find(b"\x00")
        if 10 <= nul_idx <= 4096:
            prefix = _strip_eof_sentinels(raw_bytes[:nul_idx].decode("utf-8", errors="replace"))
            if (
                len(prefix.strip()) >= 10
                and _printable_ratio(prefix) >= 0.90
                and not _is_degenerate_repetition(prefix)
                and (_has_non_base64_ioc(prefix) or _is_coherent_multiword_text(prefix, min_chars=16))
            ):
                return prefix.strip()

    best_text: str | None = None
    best_score: tuple[int, int, int] = (-1, -1, 0)

    for match in _PRINTABLE_RUN_RE.finditer(raw_bytes):
        raw_run = match.group(0)
        candidate = _strip_eof_sentinels(raw_run.decode("ascii", errors="ignore")).strip()
        if not candidate or _is_degenerate_repetition(candidate):
            continue

        ioc_hit = _has_non_base64_ioc(candidate)
        coherent = _is_coherent_multiword_text(candidate, min_chars=20)
        if not (ioc_hit or coherent):
            continue

        # Prefer byte-0/early matches, non-Base64 IOC hits, and longer coherent strings.
        starts_near_zero = 1 if match.start() <= 16 else 0
        score = (starts_near_zero, int(ioc_hit), len(candidate))
        if score > best_score:
            best_score = score
            best_text = candidate

    return best_text


def _decode_ssb4_bitplane3(rgb: np.ndarray) -> tuple[str, str, int] | None:
    """Multi-Bit SSB-4 bit-plane 3 decoder ((pixel >> 3) & 1 across RGB/BGR/R/G/B)."""
    streams = _channel_bit_streams(rgb, bit_plane=3)

    # First check explicit big-endian length headers (16-bit, 64-bit, 32-bit).
    for layout, bit_stream in streams:
        for header_bits, label in ((16, "16bit"), (64, "64bit"), (32, "32bit")):
            text = _try_be_length_header_decode(bit_stream, header_bits=header_bits)
            if text is not None:
                return text, f"ssb4_bitplane3_{layout}_{label}", 3

    # Next check raw/NUL-terminated/IOC/coherent text streams on bit-plane 3.
    for layout, bit_stream in streams:
        text = _scan_raw_stream_for_payload(bit_stream, allow_nul_prefix=True)
        if text is not None:
            return text, f"ssb4_bitplane3_{layout}_raw", 3

    return None


def _decode_generic_lsb_fallback(rgb: np.ndarray) -> tuple[str, str, int] | None:
    """Generic sequential LSB fallback on bit-planes 0..2 with strict anti-FP gating.

    Requires either a non-Base64 IOC match or coherent multi-word text (>= 20 chars)
    so random S-UNIWARD embedding never produces false positives.
    """
    for plane in (0, 1, 2):
        for layout, bit_stream in _channel_bit_streams(rgb, bit_plane=plane):
            text = _scan_raw_stream_for_payload(bit_stream, allow_nul_prefix=False)
            if text is not None:
                return text, f"generic_lsb_bitplane{plane}_{layout}", plane

    return None


def _render_bitplane_slice_image(
    rgb: np.ndarray,
    bit_plane: int,
    slice_size: int | None = 256,
) -> Image.Image:
    """Render a top-left bit-plane visualization image (0 or 255 per RGB channel)."""
    if slice_size is not None and slice_size > 0:
        crop = rgb[:slice_size, :slice_size, :]
    else:
        crop = rgb
    plane_vis = (((crop >> bit_plane) & 1) * 255).astype(np.uint8)
    return Image.fromarray(plane_vis, mode="RGB")


def _encode_bitplane_preview_data_url(rgb: np.ndarray, bit_plane: int) -> str:
    """Encode the top-left 256x256 bit-plane slice as a PNG data URL."""
    img = _render_bitplane_slice_image(rgb, bit_plane=bit_plane, slice_size=256)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def save_bitplane_slices(
    pil_img: Image.Image | np.ndarray,
    output_dir: str | Path,
    slice_size: int | None = 256,
) -> list[str]:
    """Save bit-plane visualizations ``bitplane_0.png``..``bitplane_3.png`` into ``output_dir``.

    Args:
        pil_img: Full uncropped PIL image (or RGB array).
        output_dir: Destination directory (created if missing).
        slice_size: Top-left crop edge size in pixels (default 256; ``None`` for full image).

    Returns:
        List of saved file path strings for bit-planes 0..3.
    """
    rgb = _pil_to_full_rgb_array(pil_img)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved_paths: list[str] = []
    for bit_plane in range(4):
        img = _render_bitplane_slice_image(rgb, bit_plane=bit_plane, slice_size=slice_size)
        dest = out_path / f"bitplane_{bit_plane}.png"
        img.save(dest, format="PNG")
        saved_paths.append(str(dest))

    return saved_paths


def extract_payload_preview(
    pil_img: Image.Image | np.ndarray,
    predicted_family: str | int | None = None,
    max_preview_chars: int = 500,
) -> dict[str, Any]:
    """Attempt read-only stego payload preview extraction on the FULL UNCROPPED image.

    Extraction order:
      1. OpenCV LSBSteg BGR 1-bit decoder (16-bit and 64-bit big-endian length headers)
      2. Multi-Bit SSB-4 bit-plane 3 decoder across RGB/BGR/R/G/B
         (prioritized first when ``predicted_family`` indicates Multi-Bit SSB)
      3. Generic sequential LSB fallback on bit-planes 0..2 requiring either a
         non-Base64 IOC match or coherent multi-word text (>= 20 chars)

    Args:
        pil_img: Full uncropped PIL image (never center-cropped).
        predicted_family: Optional predicted stego family name or class ID.
        max_preview_chars: Maximum length of ``preview_text`` (truncated read-only).

    Returns:
        JSON-serializable dict matching the StegShield frozen payload preview schema.
    """
    rgb = _pil_to_full_rgb_array(pil_img)
    family_name = _normalize_family(predicted_family)
    max_chars = max(0, int(max_preview_chars))

    if _is_ssb_family(family_name):
        decoders = (
            _decode_ssb4_bitplane3,
            _decode_opencv_lsbsteg_bgr,
            _decode_generic_lsb_fallback,
        )
    else:
        decoders = (
            _decode_opencv_lsbsteg_bgr,
            _decode_ssb4_bitplane3,
            _decode_generic_lsb_fallback,
        )

    extracted: tuple[str, str, int] | None = None
    for decoder in decoders:
        extracted = decoder(rgb)
        if extracted is not None:
            break

    if extracted is not None:
        raw_text, method, bit_plane = extracted
        char_length = len(raw_text)
        truncated = char_length > max_chars
        preview_text = raw_text[:max_chars] if truncated else raw_text
        ioc_tags = tag_iocs(raw_text[: max(max_chars, 8192)])
        b64_preview = _encode_bitplane_preview_data_url(rgb, bit_plane=bit_plane)

        note = (
            f"Extracted {char_length}-character read-only payload via {method} "
            f"on bit-plane {bit_plane} (never executed)."
        )
        if truncated:
            note += f" Preview truncated to {max_chars} characters."

        return {
            "status": "extracted",
            "method": method,
            "preview_text": preview_text,
            "char_length": int(char_length),
            "truncated": bool(truncated),
            "ioc_tags": ioc_tags,
            "bit_plane_shown": int(bit_plane),
            "bitplane_preview_base64": b64_preview,
            "note": note,
        }

    default_bit_plane = 3 if _is_ssb_family(family_name) else 0
    b64_preview = _encode_bitplane_preview_data_url(rgb, bit_plane=default_bit_plane)

    if _is_adaptive_family(family_name):
        return {
            "status": "unextractable_adaptive",
            "method": "none",
            "preview_text": "",
            "char_length": 0,
            "truncated": False,
            "ioc_tags": [],
            "bit_plane_shown": int(default_bit_plane),
            "bitplane_preview_base64": b64_preview,
            "note": (
                "Predicted Adaptive S-UNIWARD embedding scatters payload bits across "
                "content-adaptive texture coordinates (typically with STC/stego-key); "
                "blind sequential payload extraction is not possible without the key."
            ),
        }

    return {
        "status": "none_found",
        "method": "none",
        "preview_text": "",
        "char_length": 0,
        "truncated": False,
        "ioc_tags": [],
        "bit_plane_shown": int(default_bit_plane),
        "bitplane_preview_base64": b64_preview,
        "note": (
            "No valid LSBSteg header, SSB-4 bit-plane 3 payload, or coherent sequential "
            "LSB text/IOC was detected in the full uncropped image."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for payload extraction and bit-plane slice export."""
    parser = argparse.ArgumentParser(
        description="StegShield read-only steganographic payload preview extractor."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input image (analyzed full and uncropped).",
    )
    parser.add_argument(
        "--family",
        default=None,
        help="Optional predicted stego family (e.g. 'Sequential LSB', 'Multi-Bit SSB', 'Adaptive S-UNIWARD').",
    )
    parser.add_argument(
        "--save-bitplanes",
        default=None,
        help="Optional directory to save bitplane_0.png..bitplane_3.png slices.",
    )
    parser.add_argument(
        "--max-preview-chars",
        type=int,
        default=500,
        help="Maximum preview characters to display (default: 500).",
    )
    args = parser.parse_args(argv)

    with Image.open(args.input) as pil_img:
        pil_img.load()
        result = extract_payload_preview(
            pil_img,
            predicted_family=args.family,
            max_preview_chars=args.max_preview_chars,
        )
        saved_paths: list[str] | None = None
        if args.save_bitplanes:
            saved_paths = save_bitplane_slices(pil_img, args.save_bitplanes)

    summary = {k: v for k, v in result.items() if k != "bitplane_preview_base64"}
    if saved_paths is not None:
        summary["saved_bitplanes"] = saved_paths

    print(json.dumps(summary, indent=2, ensure_ascii=False))


__all__ = [
    "extract_payload_preview",
    "save_bitplane_slices",
    "tag_iocs",
    "main",
]

if __name__ == "__main__":
    main()

def extract_payload(pil_img, predicted_family=None, predicted_class=None, max_preview_chars=500, **kwargs):
    fam = predicted_family or predicted_class
    if isinstance(fam, str) and ("uniward" in fam.lower() or "adaptive" in fam.lower()):
        fam = "Adaptive S-UNIWARD"
    elif fam in (2, 3):
        fam = "Adaptive S-UNIWARD"
    return extract_payload_preview(pil_img, predicted_family=fam, max_preview_chars=max_preview_chars)

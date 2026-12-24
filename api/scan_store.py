"""SQLite-backed scan history and capture artifact storage for StegShield.

Persists scan metadata in ``config.SCAN_HISTORY_DB_PATH`` and image evidence
artifacts under ``config.SCAN_CAPTURES_DIR/<scan_id>/``:
  - ``original.<ext>``
  - ``heatmap.png``
  - ``residual.png``
  - ``bitplane.png``
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import config

ALLOWED_IMAGE_KINDS = frozenset({"original", "heatmap", "residual", "bitplane"})
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SAFE_EXT_RE = re.compile(r"^[a-z0-9]{1,10}$")

# Val-calibrated thresholds matching the dashboard legend:
# Low < 40% · Medium 40–75% · High ≥ 75%
RISK_MEDIUM_THRESHOLD = 0.40
RISK_HIGH_THRESHOLD = 0.75

_MAGIC_EXTENSIONS: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
    (b"II*\x00", "tif"),
    (b"MM\x00*", "tif"),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _normalize_risk_score(value: Any) -> float:
    """Return a clamped risk score in [0.0, 1.0]. Accepts 0..1 or 0..100."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if score != score:  # NaN check
        return 0.0
    if score > 1.0 and score <= 100.0:
        score /= 100.0
    return max(0.0, min(1.0, score))


def _classify_risk_level(risk_score: float, explicit_level: str | None = None) -> str:
    if explicit_level:
        cleaned = str(explicit_level).strip().lower()
        if cleaned in {"low", "medium", "high"}:
            return cleaned.capitalize()
        if cleaned == "med":
            return "Medium"
    if risk_score >= RISK_HIGH_THRESHOLD:
        return "High"
    if risk_score >= RISK_MEDIUM_THRESHOLD:
        return "Medium"
    return "Low"


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _coerce_bytes(data: bytes | bytearray | memoryview | str | None) -> bytes | None:
    """Convert raw bytes or a base64 / data-URI string into bytes."""
    if data is None:
        return None
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        return raw if raw else None
    if isinstance(data, str):
        text = data.strip()
        if not text:
            return None
        if text.startswith("data:") and "," in text:
            text = text.split(",", 1)[1].strip()
        try:
            decoded = base64.b64decode(text, validate=False)
            return decoded if decoded else None
        except (ValueError, base64.binascii.Error):
            return None
    return None


def _detect_extension(
    original_ext: str | None = None,
    filename: str = "",
    mime_type: str = "",
    payload: bytes | None = None,
) -> str:
    """Infer a safe lowercase image extension without a leading dot."""
    candidates: list[str] = []
    if original_ext:
        candidates.append(str(original_ext))
    if filename and "." in filename:
        candidates.append(Path(filename).suffix)
    if mime_type:
        guessed = mimetypes.guess_extension(mime_type.split(";", 1)[0].strip().lower())
        if guessed:
            candidates.append(guessed)

    for cand in candidates:
        ext = cand.strip().lower().lstrip(".")
        if ext == "jpeg":
            ext = "jpg"
        if ext == "tiff":
            ext = "tif"
        if _SAFE_EXT_RE.match(ext):
            return ext

    if payload:
        if len(payload) >= 12 and payload[:4] == b"RIFF" and payload[8:12] == b"WEBP":
            return "webp"
        for magic, ext in _MAGIC_EXTENSIONS:
            if payload.startswith(magic):
                return ext

    return "png"


def _safe_filename(filename: str, fallback: str) -> str:
    name = Path(str(filename or "")).name.strip()
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    return name[:255] if name else fallback


def _safe_json_dumps(obj: Any, default_json: str) -> str:
    if obj is None:
        return default_json
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return default_json


def _parse_json_field(raw: Any, fallback: Any) -> Any:
    if raw is None:
        return fallback
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return fallback
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return fallback
    return fallback


def _serialize_payload_preview(payload_preview: str | Mapping[str, Any] | Sequence[Any] | None) -> tuple[str, int]:
    """Serialize payload preview for SQLite storage and detect presence."""
    if payload_preview is None:
        return "", 0
    if isinstance(payload_preview, str):
        text = payload_preview
        return text, int(bool(text.strip()))
    if isinstance(payload_preview, (bytes, bytearray)):
        text = bytes(payload_preview).decode("utf-8", errors="replace")
        return text, int(bool(text.strip()))
    serialized = _safe_json_dumps(payload_preview, "")
    if not serialized:
        return "", 0
    if isinstance(payload_preview, Mapping):
        status = str(payload_preview.get("status") or "").strip().lower()
        preview_text = str(payload_preview.get("preview_text") or "").strip()
        if status in {"none_found", "unextractable_adaptive", "none", "error"} and not preview_text:
            return serialized, 0
        has_content = bool(preview_text) or any(
            bool(payload_preview.get(k))
            for k in ("text", "preview", "content", "extracted", "raw", "ascii", "hex")
        ) or bool(payload_preview.get("found"))
        return serialized, int(has_content)
    return serialized, int(bool(payload_preview))


def _deserialize_payload_preview(raw: str | None) -> str | dict[str, Any] | list[Any]:
    if not raw:
        return ""
    stripped = raw.strip()
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass
    return raw


class ScanStore:
    """Thread-safe SQLite + filesystem store for StegShield forensic scans."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        captures_dir: str | Path | None = None,
    ) -> None:
        self.db_path = Path(
            db_path if db_path is not None else config.SCAN_HISTORY_DB_PATH
        ).expanduser()
        self.captures_dir = Path(
            captures_dir if captures_dir is not None else config.SCAN_CAPTURES_DIR
        ).expanduser()
        self._lock = threading.RLock()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.captures_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS scans (
                        scan_id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        filename TEXT NOT NULL DEFAULT '',
                        original_ext TEXT NOT NULL DEFAULT 'png',
                        mime_type TEXT NOT NULL DEFAULT 'image/png',
                        source_url TEXT NOT NULL DEFAULT '',
                        source_type TEXT NOT NULL DEFAULT 'upload',
                        is_blob INTEGER NOT NULL DEFAULT 0,
                        sha256 TEXT NOT NULL DEFAULT '',
                        file_size INTEGER NOT NULL DEFAULT 0,
                        width INTEGER,
                        height INTEGER,
                        risk_score REAL NOT NULL DEFAULT 0.0,
                        risk_level TEXT NOT NULL DEFAULT 'Low',
                        family TEXT NOT NULL DEFAULT 'Clean',
                        predicted_class TEXT NOT NULL DEFAULT '',
                        confidence REAL,
                        class_probs TEXT NOT NULL DEFAULT '{}',
                        forensic_metrics TEXT NOT NULL DEFAULT '{}',
                        payload_preview TEXT NOT NULL DEFAULT '',
                        has_payload INTEGER NOT NULL DEFAULT 0,
                        ioc_tags TEXT NOT NULL DEFAULT '[]',
                        recommended_command TEXT NOT NULL DEFAULT '',
                        has_original INTEGER NOT NULL DEFAULT 0,
                        has_heatmap INTEGER NOT NULL DEFAULT 0,
                        has_residual INTEGER NOT NULL DEFAULT 0,
                        has_bitplane INTEGER NOT NULL DEFAULT 0,
                        notes TEXT NOT NULL DEFAULT ''
                    );

                    CREATE INDEX IF NOT EXISTS idx_scans_created_at
                        ON scans (created_at DESC);
                    CREATE INDEX IF NOT EXISTS idx_scans_risk_level
                        ON scans (risk_level);
                    CREATE INDEX IF NOT EXISTS idx_scans_family
                        ON scans (family);
                    CREATE INDEX IF NOT EXISTS idx_scans_source_type
                        ON scans (source_type);
                    CREATE INDEX IF NOT EXISTS idx_scans_sha256
                        ON scans (sha256);
                    """
                )

    def _validate_scan_id(self, scan_id: str) -> str | None:
        if not isinstance(scan_id, str):
            return None
        candidate = scan_id.strip()
        if not _SAFE_ID_RE.match(candidate):
            return None
        return candidate

    def _scan_dir(self, scan_id: str) -> Path:
        root = self.captures_dir.resolve()
        target = (root / scan_id).resolve()
        if not target.is_relative_to(root) or target == root:
            raise ValueError(f"Invalid scan directory for scan_id={scan_id!r}")
        return target

    def _write_file(self, directory: Path, name: str, data: bytes | None) -> bool:
        if not data:
            return False
        path = directory / name
        tmp_path = directory / f".{name}.{uuid.uuid4().hex}.tmp"
        try:
            tmp_path.write_bytes(data)
            tmp_path.replace(path)
            return True
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        scan_id = row["scan_id"]
        class_probs = _parse_json_field(row["class_probs"], {})
        forensic_metrics = _parse_json_field(row["forensic_metrics"], {})
        ioc_tags = _parse_json_field(row["ioc_tags"], [])
        payload_preview = _deserialize_payload_preview(row["payload_preview"])

        has_original = bool(row["has_original"])
        has_heatmap = bool(row["has_heatmap"])
        has_residual = bool(row["has_residual"])
        has_bitplane = bool(row["has_bitplane"])

        image_urls: dict[str, str | None] = {
            "original": f"/api/scans/{scan_id}/image/original" if has_original else None,
            "heatmap": f"/api/scans/{scan_id}/image/heatmap" if has_heatmap else None,
            "residual": f"/api/scans/{scan_id}/image/residual" if has_residual else None,
            "bitplane": f"/api/scans/{scan_id}/image/bitplane" if has_bitplane else None,
        }

        risk_score = float(row["risk_score"] or 0.0)
        return {
            "scan_id": scan_id,
            "created_at": row["created_at"],
            "filename": row["filename"],
            "original_ext": row["original_ext"],
            "mime_type": row["mime_type"],
            "source_url": row["source_url"],
            "source_type": row["source_type"],
            "is_blob": bool(row["is_blob"]),
            "sha256": row["sha256"],
            "file_size": int(row["file_size"] or 0),
            "width": row["width"],
            "height": row["height"],
            "risk_score": risk_score,
            "risk_percent": round(risk_score * 100.0, 2),
            "risk_level": row["risk_level"],
            "family": row["family"],
            "predicted_class": row["predicted_class"],
            "confidence": row["confidence"],
            "class_probs": class_probs if isinstance(class_probs, dict) else {},
            "forensic_metrics": forensic_metrics if isinstance(forensic_metrics, dict) else {},
            "payload_preview": payload_preview,
            "has_payload": bool(row["has_payload"]),
            "ioc_tags": ioc_tags if isinstance(ioc_tags, list) else [],
            "recommended_command": row["recommended_command"],
            "artifacts": {
                "original": has_original,
                "heatmap": has_heatmap,
                "residual": has_residual,
                "bitplane": has_bitplane,
            },
            "image_urls": image_urls,
            "notes": row["notes"],
        }

    def save_scan(
        self,
        *,
        original_bytes: bytes | bytearray | memoryview | str | None = None,
        original_ext: str | None = None,
        filename: str = "",
        mime_type: str = "",
        source_url: str = "",
        source_type: str = "upload",
        risk_score: float = 0.0,
        risk_level: str | None = None,
        family: str = "Clean",
        predicted_class: str | None = None,
        confidence: float | None = None,
        class_probs: Mapping[str, Any] | None = None,
        forensic_metrics: Mapping[str, Any] | None = None,
        payload_preview: str | Mapping[str, Any] | Sequence[Any] | None = None,
        heatmap_bytes: bytes | bytearray | memoryview | str | None = None,
        residual_bytes: bytes | bytearray | memoryview | str | None = None,
        bitplane_bytes: bytes | bytearray | memoryview | str | None = None,
        sha256: str | None = None,
        file_size: int | None = None,
        width: int | None = None,
        height: int | None = None,
        ioc_tags: Sequence[str] | None = None,
        recommended_command: str = "",
        scan_id: str | None = None,
        created_at: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Persist a scan record and its capture images, returning the saved dict."""
        resolved_id = self._validate_scan_id(scan_id) if scan_id else uuid.uuid4().hex
        if not resolved_id:
            raise ValueError(f"Invalid scan_id: {scan_id!r}")

        orig_raw = _coerce_bytes(original_bytes)
        heat_raw = _coerce_bytes(heatmap_bytes)
        resid_raw = _coerce_bytes(residual_bytes)
        bit_raw = _coerce_bytes(bitplane_bytes)

        ext = _detect_extension(
            original_ext=original_ext,
            filename=filename,
            mime_type=mime_type,
            payload=orig_raw,
        )
        safe_name = _safe_filename(filename, f"capture_{resolved_id[:8]}.{ext}")
        guessed_mime = mime_type.strip() if mime_type else ""
        if not guessed_mime:
            guessed_mime = mimetypes.guess_type(f"file.{ext}")[0] or "image/png"

        src_url = str(source_url or "").strip()
        src_type = str(source_type or "upload").strip().lower() or "upload"
        is_blob = int(src_type == "blob" or src_url.lower().startswith("blob:"))
        if is_blob and src_type in {"", "url", "extension"}:
            src_type = "blob"

        digest = str(sha256 or "").strip().lower()
        if not digest and orig_raw:
            digest = hashlib.sha256(orig_raw).hexdigest()

        size = int(file_size) if file_size is not None else (len(orig_raw) if orig_raw else 0)
        norm_score = _normalize_risk_score(risk_score)
        norm_level = _classify_risk_level(norm_score, risk_level)
        norm_family = str(family or "Clean").strip() or "Clean"
        pred_cls = str(predicted_class if predicted_class is not None else norm_family).strip()

        metrics_dict = dict(forensic_metrics) if isinstance(forensic_metrics, Mapping) else {}
        probs_dict = dict(class_probs) if isinstance(class_probs, Mapping) else {}

        tags: list[str] = []
        if ioc_tags is not None:
            tags = [str(t).strip() for t in ioc_tags if str(t).strip()]
        elif isinstance(payload_preview, Mapping) and isinstance(payload_preview.get("ioc_tags"), Sequence) and not isinstance(payload_preview.get("ioc_tags"), (str, bytes)):
            tags = [str(t).strip() for t in payload_preview["ioc_tags"] if str(t).strip()]

        payload_str, has_payload = _serialize_payload_preview(payload_preview)
        rec_cmd = str(recommended_command or "").strip()
        if not rec_cmd and isinstance(payload_preview, Mapping):
            rec_cmd = str(payload_preview.get("recommended_command") or "").strip()

        timestamp = str(created_at).strip() if created_at else _utc_now_iso()

        capture_dir = self._scan_dir(resolved_id)
        capture_dir.mkdir(parents=True, exist_ok=True)

        has_original = int(self._write_file(capture_dir, f"original.{ext}", orig_raw))
        has_heatmap = int(self._write_file(capture_dir, "heatmap.png", heat_raw))
        has_residual = int(self._write_file(capture_dir, "residual.png", resid_raw))
        has_bitplane = int(self._write_file(capture_dir, "bitplane.png", bit_raw))

        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO scans (
                        scan_id, created_at, filename, original_ext, mime_type,
                        source_url, source_type, is_blob, sha256, file_size,
                        width, height, risk_score, risk_level, family,
                        predicted_class, confidence, class_probs, forensic_metrics,
                        payload_preview, has_payload, ioc_tags, recommended_command,
                        has_original, has_heatmap, has_residual, has_bitplane, notes
                    ) VALUES (
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, ?, ?, ?
                    )
                    ON CONFLICT(scan_id) DO UPDATE SET
                        created_at = excluded.created_at,
                        filename = excluded.filename,
                        original_ext = excluded.original_ext,
                        mime_type = excluded.mime_type,
                        source_url = excluded.source_url,
                        source_type = excluded.source_type,
                        is_blob = excluded.is_blob,
                        sha256 = excluded.sha256,
                        file_size = excluded.file_size,
                        width = excluded.width,
                        height = excluded.height,
                        risk_score = excluded.risk_score,
                        risk_level = excluded.risk_level,
                        family = excluded.family,
                        predicted_class = excluded.predicted_class,
                        confidence = excluded.confidence,
                        class_probs = excluded.class_probs,
                        forensic_metrics = excluded.forensic_metrics,
                        payload_preview = excluded.payload_preview,
                        has_payload = excluded.has_payload,
                        ioc_tags = excluded.ioc_tags,
                        recommended_command = excluded.recommended_command,
                        has_original = excluded.has_original,
                        has_heatmap = excluded.has_heatmap,
                        has_residual = excluded.has_residual,
                        has_bitplane = excluded.has_bitplane,
                        notes = excluded.notes
                    """,
                    (
                        resolved_id,
                        timestamp,
                        safe_name,
                        ext,
                        guessed_mime,
                        src_url,
                        src_type,
                        is_blob,
                        digest,
                        size,
                        int(width) if width is not None else None,
                        int(height) if height is not None else None,
                        norm_score,
                        norm_level,
                        norm_family,
                        pred_cls,
                        float(confidence) if confidence is not None else None,
                        _safe_json_dumps(probs_dict, "{}"),
                        _safe_json_dumps(metrics_dict, "{}"),
                        payload_str,
                        has_payload,
                        _safe_json_dumps(tags, "[]"),
                        rec_cmd,
                        has_original,
                        has_heatmap,
                        has_residual,
                        has_bitplane,
                        str(notes or ""),
                    ),
                )

        saved = self.get_scan(resolved_id)
        if saved is None:
            raise RuntimeError(f"Failed to retrieve saved scan {resolved_id!r}")
        return saved

    def list_scans(
        self,
        risk_level: str | None = None,
        family: str | None = None,
        source_type: str | None = None,
        q: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return filtered scan records ordered from newest to oldest."""
        clauses: list[str] = []
        params: list[Any] = []

        if risk_level and risk_level.strip().lower() != "all":
            clauses.append("LOWER(risk_level) = LOWER(?)")
            params.append(risk_level.strip())

        if family and family.strip().lower() != "all":
            clauses.append("LOWER(family) = LOWER(?)")
            params.append(family.strip())

        if source_type and source_type.strip().lower() != "all":
            src = source_type.strip().lower()
            if src == "blob":
                clauses.append("(LOWER(source_type) = 'blob' OR is_blob = 1 OR LOWER(source_url) LIKE 'blob:%')")
            else:
                clauses.append("LOWER(source_type) = ?")
                params.append(src)

        if q and q.strip():
            pattern = f"%{_escape_like(q.strip().lower())}%"
            clauses.append(
                "("
                "LOWER(scan_id) LIKE ? ESCAPE '\\' OR "
                "LOWER(filename) LIKE ? ESCAPE '\\' OR "
                "LOWER(source_url) LIKE ? ESCAPE '\\' OR "
                "LOWER(sha256) LIKE ? ESCAPE '\\' OR "
                "LOWER(family) LIKE ? ESCAPE '\\' OR "
                "LOWER(predicted_class) LIKE ? ESCAPE '\\' OR "
                "LOWER(payload_preview) LIKE ? ESCAPE '\\' OR "
                "LOWER(ioc_tags) LIKE ? ESCAPE '\\' OR "
                "LOWER(notes) LIKE ? ESCAPE '\\'"
                ")"
            )
            params.extend([pattern] * 9)

        try:
            safe_limit = max(1, min(int(limit), 1000))
        except (TypeError, ValueError):
            safe_limit = 100

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM scans {where_sql} ORDER BY created_at DESC, rowid DESC LIMIT ?"
        params.append(safe_limit)

        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(sql, params).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def get_scan(self, scan_id: str) -> dict[str, Any] | None:
        """Return a single scan record by ID, or None if missing/invalid."""
        valid_id = self._validate_scan_id(scan_id)
        if not valid_id:
            return None
        with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM scans WHERE scan_id = ?",
                    (valid_id,),
                ).fetchone()
        return self._row_to_dict(row) if row else None

    def get_image_path(self, scan_id: str, kind: str) -> Path | None:
        """Resolve a stored capture artifact path safely.

        ``kind`` must be one of: ``original``, ``heatmap``, ``residual``, ``bitplane``.
        """
        valid_id = self._validate_scan_id(scan_id)
        if not valid_id:
            return None

        norm_kind = str(kind or "").strip().lower()
        if norm_kind not in ALLOWED_IMAGE_KINDS:
            return None

        try:
            scan_dir = self._scan_dir(valid_id)
        except ValueError:
            return None

        if not scan_dir.is_dir():
            return None

        if norm_kind == "original":
            record = self.get_scan(valid_id)
            if record and record.get("original_ext"):
                ext = record["original_ext"].strip().lower().lstrip(".")
                if _SAFE_EXT_RE.match(ext):
                    candidate = (scan_dir / f"original.{ext}").resolve()
                    if candidate.is_relative_to(scan_dir) and candidate.is_file():
                        return candidate
            for candidate in sorted(scan_dir.glob("original.*")):
                resolved = candidate.resolve()
                if resolved.is_relative_to(scan_dir) and resolved.is_file():
                    return resolved
            return None

        candidate = (scan_dir / f"{norm_kind}.png").resolve()
        if candidate.is_relative_to(scan_dir) and candidate.is_file():
            return candidate
        return None

    def clear_all(self) -> int:
        """Delete all scan rows and capture directories, returning removed row count."""
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute("DELETE FROM scans")
                deleted = int(cursor.rowcount if cursor.rowcount is not None and cursor.rowcount >= 0 else 0)

            root = self.captures_dir.resolve()
            if root.is_dir():
                for child in root.iterdir():
                    resolved = child.resolve()
                    if not resolved.is_relative_to(root):
                        continue
                    if resolved.is_dir() and not child.is_symlink():
                        shutil.rmtree(resolved, ignore_errors=False)
                    else:
                        child.unlink(missing_ok=True)
            else:
                root.mkdir(parents=True, exist_ok=True)

        return deleted

ScanStore.clear = ScanStore.clear_all

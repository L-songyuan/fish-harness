"""Canonical visual emoji store with C7 exact-pixel/animation deduplication and collage renderer."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageSequence

from .db import HarnessDB


FINGERPRINT_PREFIX = "rgba-v1:"
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_SOURCE_PIXELS = 16_000_000
MAX_SCAN_FRAMES = 240
MAX_TOTAL_DECODE_PIXELS = 256_000_000
MAX_DURATION_MS = 30 * 60 * 1000
EXIF_ORIENTATION_TAG = 0x0112

_FORMAT_TO_EXT = {
    "GIF": ("gif", "image/gif"),
    "PNG": ("png", "image/png"),
    "JPEG": ("jpg", "image/jpeg"),
    "JPG": ("jpg", "image/jpeg"),
    "WEBP": ("webp", "image/webp"),
    "BMP": ("png", "image/png"),
}


class EmojiContentError(ValueError):
    """Raised when emoji bytes cannot be decoded safely within C7 bounds."""


@dataclass(frozen=True)
class CanonicalImageInfo:
    fingerprint: str
    raw_sha256: str
    width: int
    height: int
    is_animated: bool
    frame_count: int
    pil_format: str
    ext: str
    mime_type: str


@dataclass(frozen=True)
class EmojiIngestResult:
    status: str  # "created" | "duplicate" | "banned_duplicate"
    emoji: dict[str, Any]


def _normalize_duration_ms(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        if math.isfinite(value) and value >= 0:
            return min(int(round(value)), MAX_DURATION_MS)
        return 0
    return 0


def _normalize_loop(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, min(value, 0xFFFF))
    return 0


def _normalize_exif_orientation(image: Image.Image) -> int:
    try:
        exif = image.getexif()
    except Exception:
        return 1
    if not exif:
        return 1
    raw = exif.get(EXIF_ORIENTATION_TAG)
    if isinstance(raw, int) and 2 <= raw <= 8:
        return raw
    # EXIF orientation=0 (commonly written by QQ) and 1 are both unrotated.
    return 1


def _update_visual_info(hasher: "hashlib._Hash", image: Image.Image) -> None:
    icc = image.info.get("icc_profile")
    if isinstance(icc, (bytes, bytearray)) and icc:
        hasher.update(b"icc\x00")
        hasher.update(struct.pack(">I", len(icc)))
        hasher.update(icc)

    gamma = image.info.get("gamma")
    if isinstance(gamma, (int, float)) and not isinstance(gamma, bool) and math.isfinite(gamma):
        hasher.update(b"gamma\x00")
        hasher.update(struct.pack(">d", float(gamma)))

    chromaticity = image.info.get("chromaticity")
    if isinstance(chromaticity, (tuple, list)) and len(chromaticity) == 8:
        vals: list[float] = []
        valid = True
        for item in chromaticity:
            if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
                vals.append(float(item))
            else:
                valid = False
                break
        if valid:
            hasher.update(b"chrm\x00")
            hasher.update(struct.pack(">8d", *vals))

    srgb = image.info.get("srgb")
    if isinstance(srgb, int) and not isinstance(srgb, bool):
        hasher.update(b"srgb\x00")
        hasher.update(struct.pack(">i", srgb))

    orientation = _normalize_exif_orientation(image)
    hasher.update(b"orient\x00")
    hasher.update(struct.pack(">B", orientation))


def content_fingerprint(data: bytes) -> CanonicalImageInfo:
    """Compute C7 canonical exact-pixel / exact-animation-sequence fingerprint.

    - Ignores PNG/JPEG text comments, timestamps, software metadata, and QQ's
      EXIF ``orientation=0`` (normalized to ``1``).
    - Preserves real EXIF rotations (2..8), color profiles (ICC/gamma/sRGB/chrm),
      and animation sequence properties (loop count, default_image, per-frame
      duration, and RGBA pixel bytes).
    """
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise EmojiContentError("empty_image_bytes")
    raw = bytes(data)
    if len(raw) > MAX_INPUT_BYTES:
        raise EmojiContentError("image_too_large")

    raw_sha256 = hashlib.sha256(raw).hexdigest()
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or (width * height) > MAX_SOURCE_PIXELS:
                raise EmojiContentError("image_dimensions_exceeded")

            pil_format = (img.format or "PNG").upper()
            ext, mime_type = _FORMAT_TO_EXT.get(pil_format, ("png", "image/png"))
            hasher = hashlib.sha256()
            hasher.update(b"fish-emoji-rgba-v1\x00")
            _update_visual_info(hasher, img)

            raw_n_frames = int(getattr(img, "n_frames", 1) or 1)
            is_animated = bool(getattr(img, "is_animated", False)) and raw_n_frames > 1
            if raw_n_frames > MAX_SCAN_FRAMES:
                raise EmojiContentError("too_many_animation_frames")

            if is_animated:
                loop = _normalize_loop(img.info.get("loop", 0))
                default_image = 1 if bool(img.info.get("default_image", False)) else 0
                hasher.update(b"anim\x00")
                hasher.update(struct.pack(">IIB", raw_n_frames, loop, default_image))
                decoded_pixels = 0
                frame_count = 0
                for frame in ImageSequence.Iterator(img):
                    frame_count += 1
                    if frame_count > MAX_SCAN_FRAMES:
                        raise EmojiContentError("too_many_animation_frames")
                    fw, fh = frame.size
                    decoded_pixels += fw * fh
                    if decoded_pixels > MAX_TOTAL_DECODE_PIXELS:
                        raise EmojiContentError("animation_pixels_exceeded")
                    duration = _normalize_duration_ms(frame.info.get("duration", img.info.get("duration", 0)))
                    rgba = frame.convert("RGBA")
                    hasher.update(struct.pack(">III", fw, fh, duration))
                    hasher.update(rgba.tobytes())
            else:
                hasher.update(b"still\x00")
                rgba = img.convert("RGBA")
                hasher.update(struct.pack(">II", width, height))
                hasher.update(rgba.tobytes())
                frame_count = 1

            return CanonicalImageInfo(
                fingerprint=FINGERPRINT_PREFIX + hasher.hexdigest(),
                raw_sha256=raw_sha256,
                width=width,
                height=height,
                is_animated=is_animated,
                frame_count=frame_count,
                pil_format=pil_format,
                ext=ext,
                mime_type=mime_type,
            )
    except EmojiContentError:
        raise
    except Exception as exc:
        raise EmojiContentError(f"invalid_image:{type(exc).__name__}") from None
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _tokenize_emoji_query(query: str) -> list[str]:
    raw = str(query or "").strip()
    if not raw:
        return []
    parts = [p.strip().lstrip("#") for p in re.split(r"[\s,，、;|/]+", raw)]
    tokens = list(dict.fromkeys(p for p in parts if p))
    return tokens[:8] if tokens else [raw]


def _row_to_dict(row: Any) -> dict[str, Any]:
    tags: list[str] = []
    try:
        parsed = json.loads(row["tags_json"] or "[]")
        if isinstance(parsed, list):
            tags = [str(x) for x in parsed if str(x).strip()]
    except Exception:
        tags = []
    return {
        "emoji_id": str(row["emoji_id"]),
        "content_fingerprint": str(row["content_fingerprint"]),
        "raw_sha256": str(row["raw_sha256"]),
        "file_path": str(row["file_path"]),
        "mime_type": str(row["mime_type"]),
        "is_animated": bool(row["is_animated"]),
        "width": int(row["width"]),
        "height": int(row["height"]),
        "description": str(row["description"]),
        "tags": tags,
        "is_registered": bool(row["is_registered"]),
        "is_banned": bool(row["is_banned"]),
        "usage_count": int(row["usage_count"]),
        "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]),
        "last_used_at": float(row["last_used_at"]) if row["last_used_at"] is not None else None,
    }


class EmojiStore:
    """Thread-safe emoji store enforcing C7 canonical dedup and banned-canonical protection."""

    def __init__(self, db: HarnessDB, emoji_dir: str | Path) -> None:
        self.db = db
        self.emoji_dir = Path(emoji_dir)
        self.emoji_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _atomic_write_file(self, dest: Path, data: bytes) -> None:
        if dest.exists():
            return
        tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, dest)
        except Exception:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise

    def ingest(
        self,
        data: bytes,
        *,
        description: str = "",
        tags: list[str] | None = None,
        is_registered: bool = False,
        is_banned: bool = False,
        legacy_hash: str | None = None,
        usage_count: int = 0,
        created_at: float | None = None,
        last_used_at: float | None = None,
    ) -> EmojiIngestResult:
        """Ingest emoji bytes with single-flight canonical dedup and banned-canonical guard."""
        info = content_fingerprint(data)
        now = time.time()
        ts_created = float(created_at) if created_at is not None else now
        clean_desc = str(description or "").strip()
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()]
        if not clean_tags and clean_desc:
            clean_tags = [p.strip() for p in clean_desc.replace("，", ",").split(",") if p.strip()][:8]

        with self._lock:
            with self.db.transaction() as conn:
                existing = conn.execute(
                    "SELECT * FROM emoji_items WHERE content_fingerprint = ?",
                    (info.fingerprint,),
                ).fetchone()
                if existing is not None:
                    existing_dict = _row_to_dict(existing)
                    if existing_dict["is_banned"]:
                        # C7 banned-canonical guard: re-encoded or re-uploaded banned bytes stay banned.
                        return EmojiIngestResult(status="banned_duplicate", emoji=existing_dict)
                    new_desc = existing_dict["description"] or clean_desc
                    new_reg = 1 if (existing_dict["is_registered"] or (is_registered and not is_banned)) else 0
                    new_ban = 1 if is_banned else 0
                    if new_ban:
                        new_reg = 0
                    merged_tags = list(dict.fromkeys(existing_dict["tags"] + clean_tags))
                    if (
                        new_desc != existing_dict["description"]
                        or bool(new_reg) != existing_dict["is_registered"]
                        or bool(new_ban) != existing_dict["is_banned"]
                        or merged_tags != existing_dict["tags"]
                    ):
                        conn.execute(
                            """
                            UPDATE emoji_items
                            SET description = ?, tags_json = ?, is_registered = ?, is_banned = ?, updated_at = ?
                            WHERE emoji_id = ?
                            """,
                            (
                                new_desc,
                                json.dumps(merged_tags, ensure_ascii=False),
                                new_reg,
                                new_ban,
                                now,
                                existing_dict["emoji_id"],
                            ),
                        )
                        existing = conn.execute(
                            "SELECT * FROM emoji_items WHERE emoji_id = ?",
                            (existing_dict["emoji_id"],),
                        ).fetchone()
                        existing_dict = _row_to_dict(existing)
                    return EmojiIngestResult(status="duplicate", emoji=existing_dict)

                fp_hex = info.fingerprint[len(FINGERPRINT_PREFIX) :]
                candidate_id = (legacy_hash or "").strip() or fp_hex[:16]
                collision = conn.execute(
                    "SELECT 1 FROM emoji_items WHERE emoji_id = ?",
                    (candidate_id,),
                ).fetchone()
                if collision is not None:
                    candidate_id = fp_hex[:16]

                file_name = f"{candidate_id}.{info.ext}"
                dest_path = (self.emoji_dir / file_name).resolve()
                self._atomic_write_file(dest_path, bytes(data))

                effective_registered = 0 if is_banned else (1 if is_registered else 0)
                conn.execute(
                    """
                    INSERT INTO emoji_items (
                        emoji_id, content_fingerprint, raw_sha256, file_path, mime_type,
                        is_animated, width, height, description, tags_json,
                        is_registered, is_banned, usage_count, created_at, updated_at, last_used_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate_id,
                        info.fingerprint,
                        info.raw_sha256,
                        str(dest_path),
                        info.mime_type,
                        1 if info.is_animated else 0,
                        info.width,
                        info.height,
                        clean_desc,
                        json.dumps(clean_tags, ensure_ascii=False),
                        effective_registered,
                        1 if is_banned else 0,
                        max(0, int(usage_count)),
                        ts_created,
                        now,
                        last_used_at,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM emoji_items WHERE emoji_id = ?",
                    (candidate_id,),
                ).fetchone()
                return EmojiIngestResult(status="created", emoji=_row_to_dict(row))

    def get(self, emoji_id_or_hash: str) -> dict[str, Any] | None:
        key = str(emoji_id_or_hash or "").strip()
        if not key:
            return None
        conn = self.db.connect()
        row = conn.execute(
            """
            SELECT * FROM emoji_items
            WHERE emoji_id = ? OR raw_sha256 = ? OR content_fingerprint = ?
            LIMIT 1
            """,
            (key, key, key),
        ).fetchone()
        if row is not None:
            return _row_to_dict(row)
        # Support unambiguous 8..63-char hex prefix (matching the #idx <8-char> collage label).
        if re.fullmatch(r"[0-9a-fA-F]{8,63}", key):
            prefix_rows = conn.execute(
                "SELECT * FROM emoji_items WHERE emoji_id LIKE ? ESCAPE '\\' LIMIT 2",
                (_escape_like(key) + "%",),
            ).fetchall()
            if len(prefix_rows) == 1:
                return _row_to_dict(prefix_rows[0])
        return None

    def get_file_path(self, emoji_id_or_hash: str) -> Path | None:
        item = self.get(emoji_id_or_hash)
        if not item:
            return None
        path = Path(item["file_path"])
        return path if path.is_file() else None

    def list_emojis(
        self,
        *,
        query: str = "",
        registered_only: bool = False,
        include_banned: bool = False,
        page: int = 1,
        page_size: int = 25,
    ) -> dict[str, Any]:
        safe_page = max(1, int(page))
        safe_size = max(1, min(100, int(page_size)))
        base_clauses: list[str] = []
        base_params: list[Any] = []
        if registered_only:
            base_clauses.append("is_registered = 1")
        if not include_banned:
            base_clauses.append("is_banned = 0")

        tokens = _tokenize_emoji_query(query)
        conn = self.db.connect()
        offset = (safe_page - 1) * safe_size
        pred_sql = "(description LIKE ? ESCAPE '\\' OR tags_json LIKE ? ESCAPE '\\' OR emoji_id LIKE ? ESCAPE '\\')"

        def _query_rows(
            clauses: list[str],
            where_params: list[Any],
            *,
            order_prefix_sql: str = "",
            order_prefix_params: list[Any] | None = None,
        ) -> tuple[int, list[Any]]:
            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            total_row = conn.execute(f"SELECT COUNT(*) AS c FROM emoji_items {where_sql}", where_params).fetchone()
            total_cnt = int(total_row["c"]) if total_row else 0
            if total_cnt == 0:
                return 0, []
            rows_found = conn.execute(
                f"""
                SELECT * FROM emoji_items
                {where_sql}
                ORDER BY {order_prefix_sql}is_registered DESC, usage_count DESC, created_at DESC
                LIMIT ? OFFSET ?
                """,
                where_params + (order_prefix_params or []) + [safe_size, offset],
            ).fetchall()
            return total_cnt, rows_found

        if not tokens:
            total, rows = _query_rows(base_clauses, base_params)
        elif len(tokens) == 1:
            like = f"%{_escape_like(tokens[0])}%"
            total, rows = _query_rows(
                [*base_clauses, pred_sql],
                [*base_params, like, like, like],
            )
        else:
            # Multi-keyword query: try strict AND match first, then fall back to OR ranked by hit count.
            and_clauses = [*base_clauses]
            and_params = [*base_params]
            per_token_likes: list[list[str]] = []
            for tok in tokens:
                like = f"%{_escape_like(tok)}%"
                per_token_likes.append([like, like, like])
                and_clauses.append(pred_sql)
                and_params.extend([like, like, like])

            total, rows = _query_rows(and_clauses, and_params)
            if total == 0:
                or_clause = "(" + " OR ".join(pred_sql for _ in tokens) + ")"
                flat_likes = [p for triple in per_token_likes for p in triple]
                score_expr = "(" + " + ".join(f"(CASE WHEN {pred_sql} THEN 1 ELSE 0 END)" for _ in tokens) + ")"
                total, rows = _query_rows(
                    [*base_clauses, or_clause],
                    [*base_params, *flat_likes],
                    order_prefix_sql=f"{score_expr} DESC, ",
                    order_prefix_params=flat_likes,
                )

        return {
            "items": [_row_to_dict(r) for r in rows],
            "page": safe_page,
            "page_size": safe_size,
            "total": total,
            "total_pages": max(1, math.ceil(total / safe_size)) if total else 1,
        }

    def toggle_register(self, emoji_id: str, registered: bool | None = None) -> dict[str, Any] | None:
        with self._lock:
            item = self.get(emoji_id)
            if item is None:
                return None
            if item["is_banned"] and (registered is True or registered is None):
                return item
            new_val = (not item["is_registered"]) if registered is None else bool(registered)
            with self.db.transaction() as conn:
                conn.execute(
                    "UPDATE emoji_items SET is_registered = ?, updated_at = ? WHERE emoji_id = ?",
                    (1 if new_val else 0, time.time(), item["emoji_id"]),
                )
            return self.get(item["emoji_id"])

    def toggle_ban(self, emoji_id: str, banned: bool | None = None) -> dict[str, Any] | None:
        with self._lock:
            item = self.get(emoji_id)
            if item is None:
                return None
            new_val = (not item["is_banned"]) if banned is None else bool(banned)
            new_reg = 0 if new_val else (1 if item["is_registered"] else 0)
            with self.db.transaction() as conn:
                conn.execute(
                    "UPDATE emoji_items SET is_banned = ?, is_registered = ?, updated_at = ? WHERE emoji_id = ?",
                    (1 if new_val else 0, new_reg, time.time(), item["emoji_id"]),
                )
            return self.get(item["emoji_id"])

    def record_usage(self, emoji_id: str) -> None:
        now = time.time()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE emoji_items
                SET usage_count = usage_count + 1, last_used_at = ?, updated_at = ?
                WHERE emoji_id = ?
                """,
                (now, now, str(emoji_id)),
            )

    def render_emoji_catalog_collage(
        self,
        *,
        query: str = "",
        registered_only: bool = True,
        page: int = 1,
        page_size: int = 25,
        cell_size: int = 128,
        cols: int = 5,
    ) -> dict[str, Any]:
        """Render a labeled visual grid PNG so multimodal vision models can choose emojis directly."""
        listing = self.list_emojis(
            query=query,
            registered_only=registered_only,
            include_banned=False,
            page=page,
            page_size=min(25, max(1, int(page_size))),
        )
        items = listing["items"]
        if not items:
            return {
                **listing,
                "image_b64": None,
                "mime_type": None,
                "width": 0,
                "height": 0,
            }

        grid_cols = max(1, min(cols, len(items)))
        grid_rows = math.ceil(len(items) / grid_cols)
        label_h = 24
        pad = 6
        tile_w = cell_size + pad * 2
        tile_h = cell_size + label_h + pad * 2
        canvas = Image.new("RGB", (grid_cols * tile_w, grid_rows * tile_h), color=(24, 28, 36))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()

        for idx, item in enumerate(items):
            r, c = divmod(idx, grid_cols)
            x0 = c * tile_w + pad
            y0 = r * tile_h + pad
            draw.rectangle(
                [x0 - 2, y0 - 2, x0 + cell_size + 1, y0 + cell_size + label_h + 1],
                outline=(68, 78, 96),
                fill=(34, 40, 52),
            )
            file_path = Path(item["file_path"])
            if file_path.is_file():
                try:
                    with Image.open(file_path) as im:
                        im.seek(0)
                        rgba = im.convert("RGBA")
                        rgba.thumbnail((cell_size, cell_size))
                        bg = Image.new("RGB", (cell_size, cell_size), color=(42, 48, 60))
                        ox = (cell_size - rgba.width) // 2
                        oy = (cell_size - rgba.height) // 2
                        bg.paste(rgba, (ox, oy), mask=rgba)
                        canvas.paste(bg, (x0, y0))
                except Exception:
                    draw.text((x0 + 8, y0 + cell_size // 2), "ERR", fill=(220, 90, 90), font=font)
            else:
                draw.text((x0 + 8, y0 + cell_size // 2), "MISSING", fill=(220, 140, 90), font=font)

            short_id = item["emoji_id"][:8]
            label = f"#{idx + 1} {short_id}"
            draw.rectangle([x0, y0 + cell_size, x0 + cell_size, y0 + cell_size + label_h], fill=(16, 20, 28))
            draw.text((x0 + 4, y0 + cell_size + 5), label, fill=(235, 240, 250), font=font)

        buf = io.BytesIO()
        canvas.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return {
            **listing,
            "image_b64": b64,
            "mime_type": "image/png",
            "width": canvas.width,
            "height": canvas.height,
        }

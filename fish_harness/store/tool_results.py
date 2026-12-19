"""Bounded preview & persistent paged spool for oversized tool outputs."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .db import HarnessDB


DEFAULT_PREVIEW_CHARS = 3500
MAX_READ_LIMIT = 8000
DEFAULT_READ_LIMIT = 2500


@dataclass(frozen=True)
class StoredToolResult:
    result_id: str
    tool_name: str
    preview_text: str
    char_count: int
    truncated: bool


class ToolResultStore:
    """Stores full tool outputs in SQLite and serves bounded previews & paged slices."""

    def __init__(
        self,
        db: HarnessDB,
        *,
        preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> None:
        self.db = db
        self.preview_chars = max(256, int(preview_chars))

    @staticmethod
    def _build_preview(full_text: str, result_id: str, max_chars: int) -> tuple[str, bool]:
        if len(full_text) <= max_chars:
            return full_text, False
        footer = (
            f"\n...[truncated: total={len(full_text)} chars; "
            f'use read_tool_result(result_id="{result_id}", offset=..., limit=2500) to inspect more]'
        )
        head_budget = max(64, max_chars - len(footer))
        preview = full_text[:head_budget] + footer
        if len(preview) > max_chars:
            preview = preview[:max_chars]
        return preview, True

    def save(
        self,
        *,
        tool_name: str,
        full_text: str,
        session_key: str = "",
        turn_id: str = "",
        metadata: dict[str, Any] | None = None,
        preview_chars: int | None = None,
    ) -> StoredToolResult:
        result_id = f"tr_{uuid.uuid4().hex[:12]}"
        limit = self.preview_chars if preview_chars is None else max(256, int(preview_chars))
        preview_text, truncated = self._build_preview(full_text, result_id, limit)
        now = time.time()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tool_results (
                    result_id, session_key, turn_id, tool_name, full_text,
                    preview_text, char_count, truncated, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result_id,
                    str(session_key),
                    str(turn_id),
                    str(tool_name),
                    full_text,
                    preview_text,
                    len(full_text),
                    1 if truncated else 0,
                    json.dumps(metadata or {}, ensure_ascii=False, default=str),
                    now,
                ),
            )
        return StoredToolResult(
            result_id=result_id,
            tool_name=tool_name,
            preview_text=preview_text,
            char_count=len(full_text),
            truncated=truncated,
        )

    def maybe_spool(
        self,
        *,
        tool_name: str,
        output: str,
        session_key: str = "",
        turn_id: str = "",
        max_inline_chars: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> tuple[str, str | None]:
        """Return ``(inline_or_preview_text, result_id_if_spooled)``."""
        limit = self.preview_chars if max_inline_chars is None else max(256, int(max_inline_chars))
        if len(output) <= limit:
            return output, None
        stored = self.save(
            tool_name=tool_name,
            full_text=output,
            session_key=session_key,
            turn_id=turn_id,
            metadata=metadata,
            preview_chars=limit,
        )
        return stored.preview_text, stored.result_id

    def read(
        self,
        result_id: str,
        *,
        offset: int = 0,
        limit: int = DEFAULT_READ_LIMIT,
        keyword: str = "",
        session_key: str | None = None,
    ) -> dict[str, Any]:
        """Read a slice or keyword matches from a persisted tool result."""
        conn = self.db.connect()
        row = conn.execute(
            """
            SELECT result_id, tool_name, full_text, char_count, created_at
            FROM tool_results
            WHERE result_id = ? AND (? IS NULL OR session_key = ?)
            """,
            (str(result_id).strip(), session_key, session_key),
        ).fetchone()
        if row is None:
            return {
                "ok": False,
                "error": f"tool_result_not_found:{result_id}",
                "result_id": str(result_id),
            }

        full_text = str(row["full_text"])
        total_chars = len(full_text)
        safe_limit = max(1, min(MAX_READ_LIMIT, int(limit)))
        safe_offset = max(0, min(total_chars, int(offset)))

        kw = str(keyword or "").strip()
        if kw:
            kw_lower = kw.lower()
            text_lower = full_text.lower()
            matches: list[dict[str, Any]] = []
            pos = safe_offset
            budget = safe_limit
            while len(matches) < 20 and budget > 0:
                idx = text_lower.find(kw_lower, pos)
                if idx == -1:
                    break
                start = max(0, idx - 120)
                end = min(total_chars, idx + len(kw) + 240)
                snippet = full_text[start:end]
                if len(snippet) > budget:
                    snippet = snippet[:budget]
                matches.append({"offset": idx, "snippet": snippet})
                budget -= len(snippet)
                pos = idx + max(1, len(kw))
            return {
                "ok": True,
                "result_id": str(row["result_id"]),
                "tool_name": str(row["tool_name"]),
                "total_chars": total_chars,
                "keyword": kw,
                "match_count": len(matches),
                "matches": matches,
            }

        chunk = full_text[safe_offset : safe_offset + safe_limit]
        next_offset = safe_offset + len(chunk)
        return {
            "ok": True,
            "result_id": str(row["result_id"]),
            "tool_name": str(row["tool_name"]),
            "total_chars": total_chars,
            "offset": safe_offset,
            "limit": safe_limit,
            "next_offset": next_offset,
            "has_more": next_offset < total_chars,
            "content": chunk,
        }

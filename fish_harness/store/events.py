"""Append-only SessionEventStore, SurfaceCompaction checkpoints, and tool-pairing validation."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Sequence

from fish_harness.types import SessionEvent, SessionKey, SurfaceCompaction

from .db import HarnessDB


def _canon_key(session_key: SessionKey | str) -> str:
    if isinstance(session_key, SessionKey):
        return session_key.canonical
    return SessionKey.parse(session_key).canonical


def validate_tool_pairing(events: Sequence[SessionEvent]) -> tuple[bool, list[str]]:
    """Verify OpenAI-compatible tool-pairing and reasoning_content invariants on SessionEvents.

    Checks:
    1. Every ``tool_result`` event matches a preceding ``assistant_turn`` ``tool_call.id``
       within the same contiguous tool-result block (zero orphaned tool results).
    2. Every ``assistant_turn`` carrying ``tool_calls`` has every ``tool_call.id`` matched
       by an immediately following ``tool_result`` (zero dangling tool calls).
    3. Every ``assistant_turn`` explicitly carries a ``reasoning_content`` key (string, never None).
    """
    issues: list[str] = []
    ordered = sorted(events, key=lambda e: e.seq)
    idx = 0
    n = len(ordered)

    while idx < n:
        ev = ordered[idx]
        if ev.kind == "tool_result":
            issues.append(f"seq={ev.seq}: orphaned tool_result for tool_call_id={ev.payload.get('tool_call_id')!r}")
            idx += 1
            continue

        if ev.kind == "assistant_turn":
            if "reasoning_content" not in ev.payload or ev.payload.get("reasoning_content") is None:
                issues.append(f"seq={ev.seq}: assistant_turn missing string reasoning_content")
            raw_tcs = ev.payload.get("tool_calls") or []
            if raw_tcs:
                expected_ids: list[str] = []
                for tc in raw_tcs:
                    tc_id = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", "")
                    if tc_id:
                        expected_ids.append(str(tc_id))
                expected_set = set(expected_ids)
                found_ids: set[str] = set()
                lookahead = idx + 1
                while lookahead < n and ordered[lookahead].kind == "tool_result":
                    tr = ordered[lookahead]
                    tr_id = str(tr.payload.get("tool_call_id") or "")
                    if tr_id not in expected_set:
                        issues.append(
                            f"seq={tr.seq}: tool_result id={tr_id!r} does not match assistant_turn seq={ev.seq}"
                        )
                    elif tr_id in found_ids:
                        issues.append(f"seq={tr.seq}: duplicate tool_result for id={tr_id!r}")
                    else:
                        found_ids.add(tr_id)
                    lookahead += 1

                for missing in expected_ids:
                    if missing not in found_ids:
                        issues.append(
                            f"seq={ev.seq}: dangling tool_call id={missing!r} with no matching tool_result"
                        )
                idx = lookahead
                continue
        idx += 1

    return (len(issues) == 0), issues


class SessionEventStore:
    """SQLite-backed append-only SessionEvent & SurfaceCompaction store."""

    def __init__(self, db: HarnessDB) -> None:
        self.db = db

    def append(self, event: SessionEvent, *, event_uid: str | None = None) -> SessionEvent:
        """Append an immutable SessionEvent and return it with its assigned monotonic seq."""
        key = _canon_key(event.session_key)
        ts = float(event.timestamp or time.time())
        payload_json = json.dumps(event.payload, ensure_ascii=False, default=str)
        uid = event_uid or f"ev_{uuid.uuid4().hex}"
        with self.db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO session_events (
                    event_uid, session_key, kind, timestamp, payload_json, token_estimate
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (uid, key, event.kind, ts, payload_json, int(event.token_estimate or 0)),
            )
            seq = int(cur.lastrowid)
        return event.model_copy(update={"seq": seq, "timestamp": ts})

    def list_events(
        self,
        session_key: SessionKey | str,
        *,
        after_seq: int = 0,
        limit: int | None = None,
    ) -> list[SessionEvent]:
        """Return ordered raw events for a session (never mutates or deletes history)."""
        return self._range(_canon_key(session_key), after_seq, limit=limit)

    def _range(
        self, key: str, after: int, *, before: int | None = None, limit: int | None = None
    ) -> list[SessionEvent]:
        sql = """SELECT seq, session_key, kind, timestamp, payload_json, token_estimate
                 FROM session_events WHERE session_key = ? AND seq > ?"""
        args: list[Any] = [key, after]
        if before is not None:
            sql += " AND seq < ?"
            args.append(before)
        sql += " ORDER BY seq"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(max(1, int(limit)))
        return self._decode_events(self.db.connect().execute(sql, args))

    @staticmethod
    def _decode_events(rows: Any) -> list[SessionEvent]:
        events: list[SessionEvent] = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"])
            except Exception:
                payload = {}
            events.append(
                SessionEvent(
                    seq=int(row["seq"]),
                    session_key=SessionKey.parse(str(row["session_key"])),
                    kind=row["kind"],
                    timestamp=float(row["timestamp"]),
                    payload=payload if isinstance(payload, dict) else {},
                    token_estimate=int(row["token_estimate"] or 0),
                )
            )
        return events

    def list_turn_events(
        self, session_key: SessionKey, compactions: Sequence[SurfaceCompaction],
    ) -> list[SessionEvent]:
        """Skip decoding archived payloads. Keep raw tails needed by quote validation and crop_zoom.

        SurfaceBuilder emits one summary at the first event of each covered range.
        A lightweight marker suffices for an archived span. Never assume contiguous
        seq numbers — SQLite interleaves sessions, and manual compactions can have gaps.
        """
        if not compactions:
            return self.list_events(session_key)
        key = session_key.canonical
        row = self.db.connect().execute(
            """SELECT
                (SELECT seq FROM session_events WHERE session_key = ? ORDER BY seq DESC LIMIT 1 OFFSET 39),
                (SELECT seq FROM session_events WHERE session_key = ? AND kind = 'inbound_batch'
                 ORDER BY seq DESC LIMIT 1 OFFSET 24)""", (key, key)
        ).fetchone()
        if row[0] is None or row[1] is None:
            return self.list_events(session_key)
        keep_from = min(row[0], row[1])
        cursor = 0
        events = []
        for span in sorted(compactions, key=lambda c: (c.start_seq, c.end_seq)):
            if span.start_seq >= keep_from:
                break
            if span.start_seq <= cursor or span.session_key != session_key:
                return self.list_events(session_key)  # overlapping legacy spans
            if span.start_seq > cursor + 1:
                events.extend(self._range(key, cursor, before=span.start_seq))
            cursor = min(span.end_seq, keep_from - 1)
            first = self.db.connect().execute(
                """SELECT seq FROM session_events WHERE session_key = ? AND seq BETWEEN ? AND ?
                   ORDER BY seq LIMIT 1""", (key, span.start_seq, cursor),
            ).fetchone()
            if first:
                events.append(SessionEvent(
                    session_key=session_key, seq=first[0], kind="compaction_checkpoint",
                    timestamp=0, payload={}, token_estimate=span.token_estimate,
                ))
        events.extend(self._range(key, cursor))
        return events

    def recall_marks(self, session_key: SessionKey | str, *, after_seq: int = 0) -> list[SessionEvent]:
        """Read only recall IDs, including those outside the active surface."""
        return self._decode_events(self.db.connect().execute(
            """SELECT seq, session_key, kind, timestamp, payload_json, token_estimate
               FROM session_events WHERE session_key = ? AND seq > ? AND kind = 'system_note'
                 AND CASE WHEN json_valid(payload_json) THEN json_type(payload_json, '$.recall') END = 'object'
               ORDER BY seq""", (_canon_key(session_key), after_seq)
        ))

    def recent_notes(self, session_key: SessionKey) -> list[SessionEvent]:
        """Filter before LIMIT, using the partial idx_social_cues_session_seq index."""
        return self._decode_events(self.db.connect().execute(
            """SELECT seq, session_key, kind, timestamp, payload_json, token_estimate
               FROM session_events WHERE session_key = ? AND kind = 'system_note'
                 AND CASE WHEN json_valid(payload_json) THEN json_type(payload_json, '$.social_cue') END = 'object'
               ORDER BY seq DESC LIMIT 64""", (session_key.canonical,)
        ))

    def add_compaction(self, compaction: SurfaceCompaction) -> SurfaceCompaction:
        """Persist a SurfaceOp::replace checkpoint without touching raw session_events."""
        if compaction.end_seq < compaction.start_seq:
            raise ValueError(
                f"Invalid compaction span: start_seq={compaction.start_seq} > end_seq={compaction.end_seq}"
            )
        key = _canon_key(compaction.session_key)
        comp_uid = compaction.compaction_id or f"cmp_{uuid.uuid4().hex[:12]}"
        created_at = float(compaction.created_at or time.time())
        meta = {"compaction_uid": comp_uid, "source_msg_ids": compaction.source_msg_ids}
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO surface_compactions (
                    session_key, start_seq, end_seq, summary_text,
                    summary_tokens, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    int(compaction.start_seq),
                    int(compaction.end_seq),
                    compaction.summary_text,
                    int(compaction.token_estimate or 0),
                    created_at,
                    json.dumps(meta, ensure_ascii=False),
                ),
            )
        return compaction.model_copy(update={"compaction_id": comp_uid, "created_at": created_at})

    def apply_compaction(
        self,
        session_key: SessionKey | str,
        *,
        start_seq: int,
        end_seq: int,
        summary_text: str,
        token_estimate: int = 0,
        compaction_id: str | None = None,
    ) -> SurfaceCompaction:
        """Convenience wrapper around ``add_compaction`` matching SurfaceOp::replace semantics."""
        sk = session_key if isinstance(session_key, SessionKey) else SessionKey.parse(session_key)
        comp = SurfaceCompaction(
            compaction_id=compaction_id or f"cmp_{uuid.uuid4().hex[:12]}",
            session_key=sk,
            start_seq=int(start_seq),
            end_seq=int(end_seq),
            summary_text=summary_text,
            created_at=time.time(),
            token_estimate=int(token_estimate),
        )
        return self.add_compaction(comp)

    def list_compactions(self, session_key: SessionKey | str) -> list[SurfaceCompaction]:
        key = _canon_key(session_key)
        sk = SessionKey.parse(key)
        conn = self.db.connect()
        rows = conn.execute(
            """
            SELECT compaction_id, start_seq, end_seq, summary_text,
                   summary_tokens, created_at, metadata_json
            FROM surface_compactions
            WHERE session_key = ?
            ORDER BY start_seq ASC, end_seq ASC
            """,
            (key,),
        ).fetchall()
        out: list[SurfaceCompaction] = []
        for row in rows:
            uid = str(row["compaction_id"])
            source_ids = []
            try:
                meta = json.loads(row["metadata_json"] or "{}")
                if isinstance(meta, dict) and meta.get("compaction_uid"):
                    uid = str(meta["compaction_uid"])
                    if isinstance(meta.get("source_msg_ids"), list):
                        source_ids = [str(mid) for mid in meta["source_msg_ids"] if mid]
            except Exception:
                pass
            out.append(
                SurfaceCompaction(
                    compaction_id=uid,
                    source_msg_ids=source_ids,
                    session_key=sk,
                    start_seq=int(row["start_seq"]),
                    end_seq=int(row["end_seq"]),
                    summary_text=str(row["summary_text"]),
                    created_at=float(row["created_at"]),
                    token_estimate=int(row["summary_tokens"] or 0),
                )
            )
        return out

    def get_active_surface_events(self, session_key: SessionKey | str) -> list[SessionEvent]:
        """Return projected active events where compacted spans are replaced by checkpoint events.

        The underlying ``session_events`` table remains strictly append-only and intact.
        """
        raw = self.list_events(session_key)
        compactions = self.list_compactions(session_key)
        if not compactions:
            return raw

        emitted: set[str] = set()
        active: list[SessionEvent] = []
        for ev in raw:
            covering = next((c for c in compactions if c.start_seq <= ev.seq <= c.end_seq), None)
            if covering is not None:
                if covering.compaction_id not in emitted:
                    emitted.add(covering.compaction_id)
                    active.append(
                        SessionEvent(
                            seq=covering.end_seq,
                            session_key=covering.session_key,
                            kind="compaction_checkpoint",
                            timestamp=covering.created_at,
                            payload={
                                "compaction_id": covering.compaction_id,
                                "start_seq": covering.start_seq,
                                "end_seq": covering.end_seq,
                                "summary_text": covering.summary_text,
                            },
                            token_estimate=covering.token_estimate,
                        )
                    )
                continue
            active.append(ev)
        return active

    def latest_seq(self, session_key: SessionKey | str) -> int:
        row = self.db.connect().execute(
            "SELECT MAX(seq) FROM session_events WHERE session_key = ?", (_canon_key(session_key),)
        ).fetchone()
        return int(row[0] or 0)

    def last_activity_timestamp(self, session_key: SessionKey | str) -> float:
        key = _canon_key(session_key)
        row = self.db.connect().execute(
            "SELECT MAX(timestamp) AS ts FROM session_events WHERE session_key = ?",
            (key,),
        ).fetchone()
        return float(row["ts"]) if (row and row["ts"] is not None) else 0.0

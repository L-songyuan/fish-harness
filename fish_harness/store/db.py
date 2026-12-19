"""Standalone SQLite WAL database for FishHarness.

Safe with Unicode file paths across Windows, Linux, and macOS via Python's
native ``sqlite3`` module without external C++ path handling.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize_for_fts(text: str) -> str:
    """Produce unicode61-friendly tokens covering English words, numbers, and CJK unigrams/bigrams.

    SQLite's built-in ``unicode61`` tokenizer indexes contiguous CJK characters as
    one token, which prevents substring matching on Chinese phrases. Expanding CJK
    runs into overlapping unigrams and bigrams keeps FTS5 deterministic with zero
    external extensions.
    """
    if not text:
        return ""
    tokens: list[str] = []
    seen_words: set[str] = set()
    for match in _WORD_RE.finditer(text):
        word = match.group(0).lower()
        if word not in seen_words:
            seen_words.add(word)
            tokens.append(word)
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        n = len(run)
        if n <= 8:
            tokens.append(run)
        for i in range(n):
            tokens.append(run[i])
            if i + 1 < n:
                tokens.append(run[i : i + 2])
    return " ".join(tokens)


# One administrative row per person. Alias-only updates and directory timestamps
# must not hide an existing biography. Inference never reads this projection.
_LATEST_PERSON_PROFILES_SQL = """CREATE VIEW latest_person_profiles AS
SELECT p.person_id, p.platform, p.user_id,
       COALESCE(s.canonical_name, p.canonical_name) AS canonical_name,
       CASE WHEN json_valid(s.group_cards_json) AND json_valid(p.group_cards_json)
            THEN json_patch(p.group_cards_json, s.group_cards_json)
            ELSE COALESCE(NULLIF(s.group_cards_json, '{}'), p.group_cards_json)
       END AS group_cards_json,
       COALESCE(NULLIF(s.profile_text, ''), p.profile_text) AS profile_text,
       COALESCE(NULLIF(p.manual_override, ''), s.manual_override, '') AS manual_override,
       COALESCE(s.profile_version, p.profile_version) AS profile_version,
       COALESCE(s.updated_at, p.updated_at) AS updated_at,
       CASE WHEN s.person_id IS NULL THEN p.expires_at ELSE s.expires_at END AS expires_at,
       COALESCE(s.stale, p.stale) AS stale,
       COALESCE(s.source_note, p.source_note) AS source_note
FROM person_profiles p
LEFT JOIN session_person_profiles s ON s.rowid = (
    SELECT rowid FROM session_person_profiles
    WHERE person_id = p.person_id AND (p.profile_text = '' OR updated_at >= p.updated_at)
    ORDER BY (profile_text != '' OR manual_override != '') DESC, updated_at DESC, session_key
    LIMIT 1
)"""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS session_events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_uid TEXT UNIQUE,
    session_key TEXT NOT NULL,
    kind TEXT NOT NULL,
    timestamp REAL NOT NULL,
    payload_json TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_session_events_key_seq
    ON session_events(session_key, seq);

CREATE INDEX IF NOT EXISTS idx_session_events_activity
    ON session_events(session_key, timestamp);
CREATE INDEX IF NOT EXISTS idx_inbound_session_seq
    ON session_events(session_key, seq) WHERE kind = 'inbound_batch';
CREATE INDEX IF NOT EXISTS idx_session_recalls
    ON session_events(session_key, seq) WHERE kind = 'system_note'
    AND CASE WHEN json_valid(payload_json) THEN json_type(payload_json, '$.recall') END = 'object';
CREATE INDEX IF NOT EXISTS idx_social_cues_session_seq
    ON session_events(session_key, seq) WHERE kind = 'system_note'
    AND CASE WHEN json_valid(payload_json) THEN json_type(payload_json, '$.social_cue') END = 'object';

CREATE TABLE IF NOT EXISTS surface_compactions (
    compaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_key TEXT NOT NULL,
    start_seq INTEGER NOT NULL,
    end_seq INTEGER NOT NULL,
    summary_text TEXT NOT NULL,
    summary_tokens INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_surface_compactions_key_range
    ON surface_compactions(session_key, start_seq, end_seq);

CREATE TABLE IF NOT EXISTS pinned_facts (
    id TEXT PRIMARY KEY,
    session_key TEXT NOT NULL,
    alias TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    authority TEXT NOT NULL DEFAULT 'owner_pinned',
    created_by TEXT NOT NULL DEFAULT '',
    source_msg_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    source_hash TEXT UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_pinned_facts_session_active
    ON pinned_facts(session_key, is_active, updated_at);

CREATE TABLE IF NOT EXISTS memory_entries (
    entry_id TEXT PRIMARY KEY,
    entry_type TEXT NOT NULL,
    session_key TEXT NOT NULL DEFAULT '',
    person_id TEXT NOT NULL DEFAULT '',
    scope_type TEXT NOT NULL DEFAULT 'chat',
    scope_id TEXT NOT NULL DEFAULT '',
    fact_key TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    normalized_content TEXT NOT NULL DEFAULT '',
    authority TEXT NOT NULL DEFAULT 'summary_derived',
    stability TEXT NOT NULL DEFAULT 'stable',
    confidence REAL NOT NULL DEFAULT 1.0,
    valid_from REAL,
    valid_to REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    is_retracted INTEGER NOT NULL DEFAULT 0,
    retracted_at REAL,
    retract_reason TEXT,
    source TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_memory_entries_session
    ON memory_entries(session_key, is_retracted, updated_at);
CREATE INDEX IF NOT EXISTS idx_memory_entries_person
    ON memory_entries(person_id, is_retracted);
CREATE INDEX IF NOT EXISTS idx_memory_entries_scope
    ON memory_entries(scope_type, scope_id, is_retracted);
CREATE INDEX IF NOT EXISTS idx_memory_entries_type
    ON memory_entries(entry_type, is_retracted);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    entry_id UNINDEXED,
    session_key UNINDEXED,
    person_id UNINDEXED,
    authority UNINDEXED,
    content,
    tokens,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS memory_vectors (
    entry_id TEXT PRIMARY KEY,
    dimension INTEGER NOT NULL,
    model TEXT NOT NULL DEFAULT 'embedding',
    vector_blob BLOB NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS person_profiles (
    person_id TEXT PRIMARY KEY,
    platform TEXT NOT NULL DEFAULT 'qq',
    user_id TEXT NOT NULL DEFAULT '',
    canonical_name TEXT NOT NULL DEFAULT '',
    group_cards_json TEXT NOT NULL DEFAULT '{}',
    profile_text TEXT NOT NULL DEFAULT '',
    manual_override TEXT NOT NULL DEFAULT '',
    profile_version INTEGER NOT NULL DEFAULT 1,
    updated_at REAL NOT NULL,
    expires_at REAL,
    stale INTEGER NOT NULL DEFAULT 0,
    source_note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_person_profiles_platform_user
    ON person_profiles(platform, user_id);
CREATE INDEX IF NOT EXISTS idx_person_profiles_user_id
    ON person_profiles(user_id);

-- Keep the original table as the identity directory and unscoped legacy data.
-- Never infer a chat for legacy text, names or aliases.
CREATE TABLE IF NOT EXISTS session_person_profiles (
    session_key TEXT NOT NULL,
    person_id TEXT NOT NULL REFERENCES person_profiles(person_id),
    canonical_name TEXT NOT NULL,
    profile_text TEXT NOT NULL,
    manual_override TEXT NOT NULL DEFAULT '',
    group_cards_json TEXT NOT NULL DEFAULT '{}',
    profile_version INTEGER NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL,
    stale INTEGER NOT NULL DEFAULT 0,
    source_note TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (session_key, person_id)
);
CREATE INDEX IF NOT EXISTS idx_session_profiles_person_time
    ON session_person_profiles(person_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS person_aliases (
    person_id TEXT NOT NULL,
    alias TEXT NOT NULL,
    group_id TEXT NOT NULL DEFAULT '',
    first_seen REAL NOT NULL,
    last_seen REAL NOT NULL,
    PRIMARY KEY (person_id, alias, group_id)
);
CREATE INDEX IF NOT EXISTS idx_person_aliases_alias
    ON person_aliases(alias);
CREATE INDEX IF NOT EXISTS idx_person_aliases_session
    ON person_aliases(group_id, alias);

CREATE TABLE IF NOT EXISTS episodes (
    episode_id TEXT PRIMARY KEY,
    session_key TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    event_time_start REAL,
    event_time_end REAL,
    participants_json TEXT NOT NULL DEFAULT '[]',
    keywords_json TEXT NOT NULL DEFAULT '[]',
    evidence_ids_json TEXT NOT NULL DEFAULT '[]',
    confidence REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodes_session_time
    ON episodes(session_key, event_time_start);

CREATE TABLE IF NOT EXISTS emoji_items (
    emoji_id TEXT PRIMARY KEY,
    content_fingerprint TEXT NOT NULL UNIQUE,
    raw_sha256 TEXT NOT NULL DEFAULT '',
    file_path TEXT NOT NULL,
    mime_type TEXT NOT NULL DEFAULT 'image/png',
    is_animated INTEGER NOT NULL DEFAULT 0,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    description TEXT NOT NULL DEFAULT '',
    tags_json TEXT NOT NULL DEFAULT '[]',
    is_registered INTEGER NOT NULL DEFAULT 0,
    is_banned INTEGER NOT NULL DEFAULT 0,
    usage_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    last_used_at REAL
);
CREATE INDEX IF NOT EXISTS idx_emoji_items_flags
    ON emoji_items(is_registered, is_banned, usage_count DESC);
CREATE INDEX IF NOT EXISTS idx_emoji_items_raw_sha
    ON emoji_items(raw_sha256);

CREATE TABLE IF NOT EXISTS tool_results (
    result_id TEXT PRIMARY KEY,
    session_key TEXT NOT NULL DEFAULT '',
    turn_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL,
    full_text TEXT NOT NULL,
    preview_text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    truncated INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_tool_results_session_time
    ON tool_results(session_key, created_at DESC);

CREATE TABLE IF NOT EXISTS turn_traces (
    trace_id TEXT PRIMARY KEY,
    session_key TEXT NOT NULL,
    started_at REAL NOT NULL,
    ended_at REAL NOT NULL,
    trigger_reason TEXT NOT NULL DEFAULT '',
    inbound_msg_ids_json TEXT NOT NULL DEFAULT '[]',
    model TEXT NOT NULL DEFAULT '',
    effort TEXT NOT NULL DEFAULT '',
    rounds INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    ttft_ms REAL NOT NULL DEFAULT 0.0,
    total_ms REAL NOT NULL DEFAULT 0.0,
    action_taken TEXT NOT NULL DEFAULT '',
    bubbles_emitted INTEGER NOT NULL DEFAULT 0,
    bubbles_delivered INTEGER NOT NULL DEFAULT 0,
    shadow_mode INTEGER NOT NULL DEFAULT 1,
    error TEXT,
    trace_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_turn_traces_session_started
    ON turn_traces(session_key, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_turn_traces_started
    ON turn_traces(started_at DESC);

CREATE TABLE IF NOT EXISTS image_request_ledger (
    request_key TEXT PRIMARY KEY,
    session_key TEXT NOT NULL DEFAULT '',
    turn_id TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    prompt TEXT NOT NULL DEFAULT '',
    result_path TEXT,
    error TEXT,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS telemetry_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    event_type TEXT NOT NULL,
    session_key TEXT NOT NULL DEFAULT '',
    trace_id TEXT NOT NULL DEFAULT '',
    severity TEXT NOT NULL DEFAULT 'info',
    category TEXT NOT NULL DEFAULT '',
    duration_ms REAL NOT NULL DEFAULT 0.0,
    code TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_telemetry_events_ts
    ON telemetry_events(ts DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_events_type_ts
    ON telemetry_events(event_type, ts DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_events_session_ts
    ON telemetry_events(session_key, ts DESC);
CREATE INDEX IF NOT EXISTS idx_telemetry_events_trace
    ON telemetry_events(trace_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_events_cat_sev_ts
    ON telemetry_events(category, severity, ts DESC);

CREATE TABLE IF NOT EXISTS scheduled_tasks (
    task_id TEXT PRIMARY KEY,
    session_key TEXT NOT NULL,
    creator_user_id TEXT NOT NULL,
    creator_name TEXT NOT NULL DEFAULT '',
    creator_role TEXT NOT NULL DEFAULT 'owner',
    title TEXT NOT NULL,
    reminder_text TEXT NOT NULL,
    mention_user_ids_json TEXT NOT NULL DEFAULT '[]',
    schedule_kind TEXT NOT NULL DEFAULT 'once',
    due_at REAL NOT NULL,
    timezone_offset_hours REAL NOT NULL DEFAULT 8.0,
    recurrence_rule_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'pending',
    fire_count INTEGER NOT NULL DEFAULT 0,
    max_fires INTEGER,
    last_fired_at REAL,
    last_trace_id TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    dry_run_only INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_due
    ON scheduled_tasks(status, due_at);
CREATE INDEX IF NOT EXISTS idx_scheduled_tasks_session
    ON scheduled_tasks(session_key, status, due_at);
"""


class HarnessDB:
    """Thread-safe SQLite WAL database backing all FishHarness persistent stores."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._conn_lock = threading.Lock()
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._closed = False
        self.initialize()

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        with self._conn_lock:
            self._connections.append(conn)
        return conn

    def connect(self) -> sqlite3.Connection:
        """Return the current thread's SQLite connection (creating it lazily)."""
        if self._closed:
            raise RuntimeError("HarnessDB is closed")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            self._local.conn = conn
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize write transactions safely across threads."""
        with self._write_lock:
            conn = self.connect()
            in_nested = conn.in_transaction
            if not in_nested:
                conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
            except BaseException:
                if not in_nested and conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise
            else:
                if not in_nested and conn.in_transaction:
                    conn.execute("COMMIT;")

    def initialize(self) -> None:
        with self._write_lock:
            conn = self.connect()
            conn.executescript(SCHEMA_SQL)
            # SQLite has no CREATE OR REPLACE VIEW. Upgrade existing definitions atomically.
            with self.transaction():
                current = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type = 'view' AND name = 'latest_person_profiles'"
                ).fetchone()
                if current is None or current["sql"] != _LATEST_PERSON_PROFILES_SQL:
                    conn.execute("DROP VIEW IF EXISTS latest_person_profiles")
                    conn.execute(_LATEST_PERSON_PROFILES_SQL)

    def close(self) -> None:
        with self._write_lock:
            self._closed = True
            with self._conn_lock:
                conns = list(self._connections)
                self._connections.clear()
            for conn in conns:
                try:
                    conn.close()
                except Exception:
                    pass
            if hasattr(self._local, "conn"):
                self._local.conn = None

    def __enter__(self) -> "HarnessDB":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Telemetry, Session Summary & Image Ledger Helpers
    # ------------------------------------------------------------------

    def save_turn_trace(self, trace: Any) -> None:
        """Persist a TurnTrace dataclass, Pydantic model, or plain dict."""
        if hasattr(trace, "model_dump"):
            data = trace.model_dump()
        elif hasattr(trace, "__dataclass_fields__"):
            from dataclasses import asdict
            data = asdict(trace)
        elif isinstance(trace, dict):
            data = dict(trace)
        else:
            raise TypeError(f"Unsupported trace type: {type(trace)!r}")

        session_key = str(data.get("session_key", ""))
        trace_id = str(data.get("trace_id", ""))
        if not trace_id:
            raise ValueError("trace_id is required")

        inbound_ids = data.get("inbound_msg_ids") or []
        raw_emitted = data.get("bubbles_emitted", 0)
        raw_delivered = data.get("bubbles_delivered", 0)
        emitted_count = len(raw_emitted) if isinstance(raw_emitted, (list, tuple)) else int(raw_emitted or 0)
        if isinstance(raw_delivered, (list, tuple)):
            delivered_count = sum(
                int(r.get("node_count") or 1) if r.get("mode") == "forward" else 1
                for r in raw_delivered
                if isinstance(r, dict) and r.get("status") in ("sent", "dry_run")
            )
        else:
            delivered_count = int(raw_delivered or 0)
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO turn_traces (
                    trace_id, session_key, started_at, ended_at, trigger_reason,
                    inbound_msg_ids_json, model, effort, rounds, llm_calls,
                    prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens,
                    ttft_ms, total_ms, action_taken, bubbles_emitted, bubbles_delivered,
                    shadow_mode, error, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    ended_at=excluded.ended_at,
                    rounds=excluded.rounds,
                    llm_calls=excluded.llm_calls,
                    prompt_tokens=excluded.prompt_tokens,
                    cached_tokens=excluded.cached_tokens,
                    completion_tokens=excluded.completion_tokens,
                    reasoning_tokens=excluded.reasoning_tokens,
                    ttft_ms=excluded.ttft_ms,
                    total_ms=excluded.total_ms,
                    action_taken=excluded.action_taken,
                    bubbles_emitted=excluded.bubbles_emitted,
                    bubbles_delivered=excluded.bubbles_delivered,
                    shadow_mode=excluded.shadow_mode,
                    error=excluded.error,
                    trace_json=excluded.trace_json
                """,
                (
                    trace_id,
                    session_key,
                    float(data.get("started_at", time.time())),
                    float(data.get("ended_at", time.time())),
                    str(data.get("trigger_reason", "")),
                    json.dumps(list(inbound_ids), ensure_ascii=False),
                    str(data.get("model", "")),
                    str(data.get("effort", "")),
                    int(data.get("rounds", 0)),
                    int(data.get("llm_calls", 0)),
                    int(data.get("prompt_tokens", 0)),
                    int(data.get("cached_tokens", 0)),
                    int(data.get("completion_tokens", 0)),
                    int(data.get("reasoning_tokens", 0)),
                    float(data.get("ttft_ms", 0.0)),
                    float(data.get("total_ms", 0.0)),
                    str(data.get("action_taken", "")),
                    emitted_count,
                    delivered_count,
                    1 if data.get("shadow_mode", True) else 0,
                    data.get("error"),
                    json.dumps(data, ensure_ascii=False, default=str),
                ),
            )

    def list_turn_traces(
        self,
        *,
        session_key: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        conn = self.connect()
        if session_key:
            rows = conn.execute(
                "SELECT trace_json FROM turn_traces WHERE session_key = ? ORDER BY started_at DESC LIMIT ?",
                (str(session_key), safe_limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT trace_json FROM turn_traces ORDER BY started_at DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                out.append(json.loads(row["trace_json"]))
            except Exception:
                continue
        return out

    def list_sessions(self, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(500, int(limit)))
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT session_key,
                   COUNT(*) AS event_count,
                   MAX(timestamp) AS last_active_at,
                   MIN(timestamp) AS first_active_at
            FROM session_events
            GROUP BY session_key
            ORDER BY last_active_at DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        seen: dict[str, dict[str, Any]] = {}
        for row in rows:
            key = str(row["session_key"])
            seen[key] = {
                "session_key": key,
                "event_count": int(row["event_count"]),
                "trace_count": 0,
                "pinned_count": 0,
                "last_active_at": float(row["last_active_at"] or 0.0),
                "first_active_at": float(row["first_active_at"] or 0.0),
            }

        for row in conn.execute(
            """
            SELECT session_key, COUNT(*) AS cnt, MAX(started_at) AS last_ts
            FROM turn_traces GROUP BY session_key
            """
        ).fetchall():
            key = str(row["session_key"])
            item = seen.setdefault(
                key,
                {
                    "session_key": key,
                    "event_count": 0,
                    "trace_count": 0,
                    "pinned_count": 0,
                    "last_active_at": 0.0,
                    "first_active_at": float(row["last_ts"] or 0.0),
                },
            )
            item["trace_count"] = int(row["cnt"])
            item["last_active_at"] = max(item["last_active_at"], float(row["last_ts"] or 0.0))

        for row in conn.execute(
            """
            SELECT session_key, COUNT(*) AS cnt, MAX(updated_at) AS last_ts
            FROM pinned_facts WHERE is_active = 1 GROUP BY session_key
            """
        ).fetchall():
            key = str(row["session_key"])
            item = seen.setdefault(
                key,
                {
                    "session_key": key,
                    "event_count": 0,
                    "trace_count": 0,
                    "pinned_count": 0,
                    "last_active_at": 0.0,
                    "first_active_at": float(row["last_ts"] or 0.0),
                },
            )
            item["pinned_count"] = int(row["cnt"])
            item["last_active_at"] = max(item["last_active_at"], float(row["last_ts"] or 0.0))

        sessions = sorted(seen.values(), key=lambda x: x["last_active_at"], reverse=True)
        return sessions[:safe_limit]

    def get_metrics_summary(self, window_limit: int = 200) -> dict[str, Any]:
        safe_limit = max(1, min(1000, int(window_limit)))
        conn = self.connect()
        rows = conn.execute(
            """
            SELECT llm_calls, prompt_tokens, cached_tokens, completion_tokens,
                   reasoning_tokens, ttft_ms, total_ms, error
            FROM turn_traces
            ORDER BY started_at DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()
        if not rows:
            return {
                "sample_turns": 0,
                "kv_cache_hit_ratio": 0.0,
                "avg_llm_calls_per_turn": 0.0,
                "ttft_p50_ms": 0.0,
                "ttft_p95_ms": 0.0,
                "total_p50_ms": 0.0,
                "total_p95_ms": 0.0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "error_count": 0,
            }
        prompt_sum = sum(int(r["prompt_tokens"]) for r in rows)
        cached_sum = sum(int(r["cached_tokens"]) for r in rows)
        completion_sum = sum(int(r["completion_tokens"]) for r in rows)
        reasoning_sum = sum(int(r["reasoning_tokens"]) for r in rows)
        calls_sum = sum(int(r["llm_calls"]) for r in rows)
        errors = sum(1 for r in rows if r["error"])
        ttfts = sorted(float(r["ttft_ms"]) for r in rows if float(r["ttft_ms"]) > 0)
        totals = sorted(float(r["total_ms"]) for r in rows if float(r["total_ms"]) > 0)

        def _pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
            return round(vals[idx], 2)

        return {
            "sample_turns": len(rows),
            "kv_cache_hit_ratio": round(cached_sum / prompt_sum, 4) if prompt_sum > 0 else 0.0,
            "avg_llm_calls_per_turn": round(calls_sum / len(rows), 3),
            "ttft_p50_ms": _pct(ttfts, 0.50),
            "ttft_p95_ms": _pct(ttfts, 0.95),
            "total_p50_ms": _pct(totals, 0.50),
            "total_p95_ms": _pct(totals, 0.95),
            "prompt_tokens": prompt_sum,
            "cached_tokens": cached_sum,
            "completion_tokens": completion_sum,
            "reasoning_tokens": reasoning_sum,
            "error_count": errors,
        }

    def get_counts(self) -> dict[str, int]:
        conn = self.connect()
        tables = (
            "session_events",
            "surface_compactions",
            "pinned_facts",
            "memory_entries",
            "memory_vectors",
            "person_profiles",
            "person_aliases",
            "episodes",
            "emoji_items",
            "tool_results",
            "turn_traces",
            "image_request_ledger",
            "telemetry_events",
            "scheduled_tasks",
        )
        counts: dict[str, int] = {}
        for table in tables:
            row = conn.execute(f"SELECT COUNT(*) AS c FROM {table}").fetchone()
            counts[table] = int(row["c"]) if row else 0
        row = conn.execute("SELECT COUNT(*) AS c FROM pinned_facts WHERE is_active = 1").fetchone()
        counts["active_pinned_facts"] = int(row["c"]) if row else 0
        row = conn.execute("SELECT COUNT(*) AS c FROM memory_entries WHERE is_retracted = 0").fetchone()
        counts["active_memory_entries"] = int(row["c"]) if row else 0
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM emoji_items WHERE is_registered = 1 AND is_banned = 0"
        ).fetchone()
        counts["registered_emojis"] = int(row["c"]) if row else 0
        row = conn.execute(
            "SELECT COUNT(*) AS c FROM scheduled_tasks WHERE status = 'pending'"
        ).fetchone()
        counts["pending_scheduled_tasks"] = int(row["c"]) if row else 0
        return counts

    def claim_image_request(
        self,
        request_key: str,
        *,
        session_key: str = "",
        turn_id: str = "",
        prompt: str = "",
        stale_after: float = 300.0,
    ) -> str:
        """Atomically claim an image generation idempotency key.

        Returns ``"claimed"``, ``"sent"``, or ``"pending"``.
        """
        now = time.time()
        with self.transaction() as conn:
            row = conn.execute(
                "SELECT status, updated_at FROM image_request_ledger WHERE request_key = ?",
                (request_key,),
            ).fetchone()
            if row is not None:
                status = str(row["status"])
                updated_at = float(row["updated_at"])
                if status == "sent":
                    return "sent"
                if status == "pending" and (now - updated_at) < stale_after:
                    return "pending"
            conn.execute(
                """
                INSERT INTO image_request_ledger (
                    request_key, session_key, turn_id, status, prompt, result_path, error, updated_at
                ) VALUES (?, ?, ?, 'pending', ?, NULL, NULL, ?)
                ON CONFLICT(request_key) DO UPDATE SET
                    session_key=excluded.session_key,
                    turn_id=excluded.turn_id,
                    status='pending',
                    prompt=excluded.prompt,
                    result_path=NULL,
                    error=NULL,
                    updated_at=excluded.updated_at
                """,
                (request_key, session_key, turn_id, prompt[:1000], now),
            )
            return "claimed"

    def finish_image_request(
        self,
        request_key: str,
        status: str,
        *,
        result_path: str | None = None,
        error: str | None = None,
    ) -> None:
        if status not in {"sent", "failed", "dry_run"}:
            raise ValueError(f"Unsupported image request status: {status!r}")
        now = time.time()
        with self.transaction() as conn:
            conn.execute(
                """
                UPDATE image_request_ledger
                SET status = ?, result_path = ?, error = ?, updated_at = ?
                WHERE request_key = ?
                """,
                (status, result_path, error, now, request_key),
            )

    # ------------------------------------------------------------------
    # Structured Telemetry Events Helpers
    # ------------------------------------------------------------------

    def insert_telemetry_event(
        self,
        event_type: str,
        *,
        ts: float | None = None,
        session_key: str = "",
        trace_id: str = "",
        severity: str = "info",
        category: str = "",
        duration_ms: float = 0.0,
        code: str = "",
        payload: dict[str, Any] | None = None,
    ) -> int:
        """Append a structured telemetry event row and return its autoincrement id."""
        now_ts = float(time.time() if ts is None else ts)
        sev = str(severity or "info").strip().lower()
        if sev not in ("info", "warn", "error"):
            sev = "info"
        payload_str = json.dumps(payload or {}, ensure_ascii=False, default=str)
        with self.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO telemetry_events (
                    ts, event_type, session_key, trace_id, severity,
                    category, duration_ms, code, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_ts,
                    str(event_type or "").strip(),
                    str(session_key or ""),
                    str(trace_id or ""),
                    sev,
                    str(category or ""),
                    float(duration_ms or 0.0),
                    str(code or ""),
                    payload_str,
                ),
            )
            return int(cur.lastrowid or 0)

    def insert_telemetry_events_batch(self, events: list[dict[str, Any]]) -> int:
        """Atomically insert multiple telemetry event dicts in a single transaction."""
        if not events:
            return 0
        now_fallback = time.time()
        rows: list[tuple[Any, ...]] = []
        for ev in events:
            sev = str(ev.get("severity") or "info").strip().lower()
            if sev not in ("info", "warn", "error"):
                sev = "info"
            raw_payload = ev.get("payload")
            payload_str = (
                raw_payload
                if isinstance(raw_payload, str)
                else json.dumps(raw_payload or {}, ensure_ascii=False, default=str)
            )
            rows.append(
                (
                    float(now_fallback if ev.get("ts") is None else ev["ts"]),
                    str(ev.get("event_type") or "").strip(),
                    str(ev.get("session_key") or ""),
                    str(ev.get("trace_id") or ""),
                    sev,
                    str(ev.get("category") or ""),
                    float(ev.get("duration_ms") or 0.0),
                    str(ev.get("code") or ""),
                    payload_str,
                )
            )
        with self.transaction() as conn:
            conn.executemany(
                """
                INSERT INTO telemetry_events (
                    ts, event_type, session_key, trace_id, severity,
                    category, duration_ms, code, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def list_telemetry_events(
        self,
        *,
        event_type: str | None = None,
        session_key: str | None = None,
        trace_id: str | None = None,
        severity: str | None = None,
        category: str | None = None,
        code: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        limit: int = 200,
        ascending: bool = False,
    ) -> list[dict[str, Any]]:
        """Query structured telemetry events with optional indexed filters."""
        clauses: list[str] = []
        params: list[Any] = []
        if event_type:
            clauses.append("event_type = ?")
            params.append(str(event_type))
        if session_key:
            clauses.append("session_key = ?")
            params.append(str(session_key))
        if trace_id:
            clauses.append("trace_id = ?")
            params.append(str(trace_id))
        if severity:
            clauses.append("severity = ?")
            params.append(str(severity).lower())
        if category:
            clauses.append("category = ?")
            params.append(str(category))
        if code:
            clauses.append("code = ?")
            params.append(str(code))
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(since_ts))
        if until_ts is not None:
            clauses.append("ts <= ?")
            params.append(float(until_ts))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = "ORDER BY ts ASC, id ASC" if ascending else "ORDER BY ts DESC, id DESC"
        safe_limit = max(1, min(50_000, int(limit)))
        params.append(safe_limit)

        conn = self.connect()
        rows = conn.execute(
            f"""
            SELECT id, ts, event_type, session_key, trace_id, severity,
                   category, duration_ms, code, payload_json
            FROM telemetry_events
            {where_sql}
            {order_sql}
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()

        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
                if not isinstance(payload, dict):
                    payload = {"value": payload}
            except Exception:
                payload = {}
            out.append(
                {
                    "id": int(row["id"]),
                    "ts": float(row["ts"]),
                    "event_type": str(row["event_type"]),
                    "session_key": str(row["session_key"]),
                    "trace_id": str(row["trace_id"]),
                    "severity": str(row["severity"]),
                    "category": str(row["category"]),
                    "duration_ms": float(row["duration_ms"] or 0.0),
                    "code": str(row["code"]),
                    "payload": payload,
                }
            )
        return out

    def query_turn_traces(
        self,
        *,
        session_key: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        limit: int = 10_000,
        ascending: bool = True,
    ) -> list[dict[str, Any]]:
        """Query persisted turn traces over a time window for diagnostics and regression mining."""
        clauses: list[str] = []
        params: list[Any] = []
        if session_key:
            clauses.append("session_key = ?")
            params.append(str(session_key))
        if since_ts is not None:
            clauses.append("started_at >= ?")
            params.append(float(since_ts))
        if until_ts is not None:
            clauses.append("started_at <= ?")
            params.append(float(until_ts))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order_sql = "ORDER BY started_at ASC" if ascending else "ORDER BY started_at DESC"
        safe_limit = max(1, min(50_000, int(limit)))
        params.append(safe_limit)

        conn = self.connect()
        rows = conn.execute(
            f"SELECT trace_json FROM turn_traces {where_sql} {order_sql} LIMIT ?",
            tuple(params),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            try:
                parsed = json.loads(row["trace_json"])
                if isinstance(parsed, dict):
                    out.append(parsed)
            except Exception:
                continue
        return out

    def prune_telemetry_events(
        self,
        older_than_days: int = 30,
        max_rows: int = 200_000,
        *,
        now_ts: float | None = None,
    ) -> int:
        """Bound telemetry_events disk footprint by age and maximum row count.

        Returns the total number of deleted rows.
        """
        now = float(time.time() if now_ts is None else now_ts)
        deleted = 0
        with self.transaction() as conn:
            if older_than_days is not None and int(older_than_days) > 0:
                cutoff_ts = now - (float(older_than_days) * 86400.0)
                cur = conn.execute(
                    "DELETE FROM telemetry_events WHERE ts < ?",
                    (cutoff_ts,),
                )
                deleted += max(0, int(cur.rowcount or 0))

            if max_rows is not None and int(max_rows) > 0:
                cap = int(max_rows)
                cnt_row = conn.execute("SELECT COUNT(*) AS c FROM telemetry_events").fetchone()
                total = int(cnt_row["c"]) if cnt_row else 0
                if total > cap:
                    # Find the oldest row to KEEP (0-indexed position cap - 1 in newest-first order)
                    boundary = conn.execute(
                        """
                        SELECT ts, id
                        FROM telemetry_events
                        ORDER BY ts DESC, id DESC
                        LIMIT 1 OFFSET ?
                        """,
                        (cap - 1,),
                    ).fetchone()
                    if boundary is not None:
                        cut_ts = float(boundary["ts"])
                        cut_id = int(boundary["id"])
                        cur2 = conn.execute(
                            """
                            DELETE FROM telemetry_events
                            WHERE ts < ? OR (ts = ? AND id < ?)
                            """,
                            (cut_ts, cut_ts, cut_id),
                        )
                        deleted += max(0, int(cur2.rowcount or 0))
        return deleted

    def get_telemetry_counts(
        self,
        *,
        since_ts: float | None = None,
        session_key: str | None = None,
    ) -> dict[str, int]:
        """Return grouped telemetry event counts by ``event_type``."""
        clauses: list[str] = []
        params: list[Any] = []
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(since_ts))
        if session_key:
            clauses.append("session_key = ?")
            params.append(str(session_key))
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self.connect()
        rows = conn.execute(
            f"""
            SELECT event_type, COUNT(*) AS c
            FROM telemetry_events
            {where_sql}
            GROUP BY event_type
            """,
            tuple(params),
        ).fetchall()
        return {str(row["event_type"]): int(row["c"]) for row in rows}

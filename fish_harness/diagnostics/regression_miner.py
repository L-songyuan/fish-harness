"""Failure-to-Regression Miner and deterministic PII redactor for FishHarness.

Scans structured ``quality.signal`` telemetry and historical ``turn_traces`` /
``session_events`` to extract high-value anomaly cases directly into the
:class:`fish_harness.replay.ReplayDataset` / :class:`fish_harness.replay.ReplayScenario`
schema consumed by :class:`fish_harness.replay.ShadowReplayRunner`.

Privacy-first by default (``redact=True``):
- Deterministically pseudonymizes user IDs, group IDs, session keys, message IDs,
  and display names (``owner_1``, ``user_1``, ``peer_bot_1``, ``group_1``).
- Masks emails, phone numbers, API keys, Bearer tokens, URL secret query params,
  and local filesystem paths as a first pass before manual review.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from functools import cache
from typing import Any, Mapping, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fish_harness.engine.recall import RecallIndex
from fish_harness.replay import (
    LegacyBaseline,
    ReplayCategory,
    ReplayDataset,
    ReplayScenario,
)
from fish_harness.store.db import HarnessDB
from fish_harness.store.events import SessionEventStore
from fish_harness.store.telemetry import (
    EVENT_DELIVERY_OUTCOME,
    EVENT_QUALITY_SIGNAL,
    EVENT_TURN_WATERFALL,
    QualitySignal,
    detect_turn_quality_signals,
    detect_user_correction_hint,
)
from fish_harness.types import (
    InboundEvent,
    MediaAttachment,
    QuoteInfo,
    SenderRole,
    SessionKey,
)

# Secret, credential, PII, and local-path masking patterns.
_API_KEY_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|"
    r"AIza[0-9A-Za-z\-_]{20,}|AKIA[0-9A-Z]{16})\b"
)
_BEARER_RE = re.compile(r"\b(Bearer)\s+[A-Za-z0-9._\-/+]{10,}=*", re.IGNORECASE)
_KV_SECRET_RE = re.compile(
    r"\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|"
    r"secret|password|passwd|client_secret)\s*([:=])\s*([^\s&\"',;}{]{4,})",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", re.ASCII)
_CN_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)")
_INTL_PHONE_RE = re.compile(r"(?<!\d)\+\d{1,3}[-\s]?\d{2,4}[-\s]?\d{3,4}[-\s]?\d{3,4}(?!\d)")
_URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+")
# Keep ordinary trailing prose. Continue past spaces only when there is
# another directory separator or a filename extension in the next word.
_PATH_WORD = r"[^\s\"'<>|:*?，。！？；,;]+"
_LOCAL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/]|/(?:Users|home|root|var|etc|opt|mnt|tmp)/)"
    rf"{_PATH_WORD}(?:[ \t]+(?={_PATH_WORD}(?:[\\/]|\.[a-zA-Z0-9])){_PATH_WORD})*"
)
_BARE_NUMERIC_ID_RE = re.compile(r"(?<![A-Za-z0-9_.\-])([1-9]\d{7,11})(?![A-Za-z0-9_.\-])")

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "auth",
        "auth_token",
        "key",
        "api_key",
        "apikey",
        "sig",
        "signature",
        "secret",
        "password",
        "passwd",
        "session",
        "session_id",
        "cookie",
        "ticket",
        "rkey",
    }
)

_SEVERITY_WEIGHT: dict[str, int] = {"error": 3, "warn": 2, "info": 1}

# Anomaly signal codes considered high-value regression candidates.
_REGRESSION_SIGNAL_CODES = frozenset(
    {
        "tool_error",
        "emoji_hallucination",
        "draft_fallback_blocked",
        "empty_silent_anomaly",
        "cache_cliff",
        "overthinking_casual",
        "user_correction_hint",
        "delivery_failed",
        "forward_fallback",
        "max_rounds_stopped",
        "provider_error",
        "high_ttft",
        "preempt_waste",
    }
)


def _redact_url_tokens(match: re.Match[str]) -> str:
    raw = match.group(0)
    try:
        parts = urlsplit(raw)
        if not parts.query and not parts.username and not parts.password:
            return raw
        netloc = parts.netloc
        if "@" in netloc:
            _, host_part = netloc.rsplit("@", 1)
            netloc = f"[REDACTED]@{host_part}"
        q_items = parse_qsl(parts.query, keep_blank_values=True)
        redacted_q: list[tuple[str, str]] = []
        changed = netloc != parts.netloc
        for k, v in q_items:
            if k.strip().lower() in _SENSITIVE_QUERY_KEYS or len(v) >= 24:
                redacted_q.append((k, "REDACTED"))
                changed = True
            else:
                redacted_q.append((k, v))
        if not changed:
            return raw
        return urlunsplit((parts.scheme, netloc, parts.path, urlencode(redacted_q), parts.fragment))
    except Exception:
        return raw


class PIIRedactor:
    """Deterministic privacy redactor for QQ IDs, session keys, names, secrets, and local paths."""

    def __init__(self) -> None:
        self._user_map: dict[str, str] = {}
        self._group_map: dict[str, str] = {}
        self._msg_map: dict[tuple[str, str], str] = {}
        self._name_map: dict[str, str] = {}
        self._role_counters: Counter[str] = Counter()
        self._group_counter = 0
        self._msg_counter = 0
        self._alias_pattern: re.Pattern[str] | None = None
        self._aliases: dict[str, str] = {}

    def map_user_id(self, user_id: str, *, role: str = "human") -> str:
        raw = str(user_id or "").strip()
        if not raw:
            return "user_0"
        if raw in self._user_map:
            return self._user_map[raw]
        prefix_map = {
            "owner": "owner",
            "peer_bot": "peer_bot",
            "self": "bot",
            "system": "system",
        }
        prefix = prefix_map.get(role, "user")
        self._role_counters[prefix] += 1
        alias = f"{prefix}_{self._role_counters[prefix]}"
        self._user_map[raw] = alias
        self._alias_pattern = None
        return alias

    def register_name(self, name: str | None, pseudonym: str) -> None:
        cleaned = str(name or "").strip()
        if cleaned and cleaned not in self._name_map:
            self._name_map[cleaned] = pseudonym
            self._alias_pattern = None

    def map_group_id(self, group_id: str) -> str:
        raw = str(group_id or "").strip()
        if not raw:
            return "group_0"
        if raw in self._group_map:
            return self._group_map[raw]
        self._group_counter += 1
        alias = f"group_{self._group_counter}"
        self._group_map[raw] = alias
        self._alias_pattern = None
        return alias

    def map_msg_id(self, msg_id: str, *, session: str = "") -> str:
        raw = str(msg_id or "").strip()
        if not raw:
            return "msg_0"
        key = (session, raw)
        if key in self._msg_map:
            return self._msg_map[key]
        self._msg_counter += 1
        alias = f"msg_{self._msg_counter}"
        self._msg_map[key] = alias
        self._alias_pattern = None
        return alias

    def register_events(self, events: Sequence[InboundEvent]) -> None:
        """Learn identities before rendering earlier mentions or quoted previews."""
        for ev in events:
            self.redact_session_key(ev.session_key, private_role=ev.sender_role)
            sender = self.map_user_id(ev.sender_id, role=ev.sender_role)
            self.register_name(ev.sender_name, sender)
            self.register_name(ev.group_card, sender)
            self.map_msg_id(ev.msg_id, session=ev.session_key.canonical)
        for ev in events:
            if q := ev.quote:
                self.map_msg_id(q.msg_id, session=ev.session_key.canonical)
                self.register_name(q.sender_name, self.map_user_id(q.sender_id, role=q.sender_role))
        for ev in events:
            for uid in ev.mentioned_ids:
                if uid != "all":
                    self.map_user_id(uid)

    def redact_session_key(
        self,
        session_key: SessionKey | str,
        *,
        private_role: str = "owner",
    ) -> SessionKey:
        sk = session_key if isinstance(session_key, SessionKey) else SessionKey.parse(session_key)
        if sk.is_group:
            return SessionKey(chat_type="group", chat_id=self.map_group_id(sk.chat_id))
        return SessionKey(chat_type="private", chat_id=self.map_user_id(sk.chat_id, role=private_role))

    def redact_session_key_str(self, session_key: str, *, private_role: str = "owner") -> str:
        raw = str(session_key or "").strip()
        if not raw:
            return ""
        try:
            return self.redact_session_key(raw, private_role=private_role).canonical
        except Exception:
            return self.redact_text(raw)

    def _compile_aliases(self) -> None:
        # Bare message IDs are ambiguous across sessions. Mask them without
        # attribution. Replace in one pass so aliases cannot be remapped.
        ids = {mid: "[REDACTED_MSG]" for _, mid in self._msg_map}
        ids.update(self._group_map)
        ids.update(self._user_map)
        self._aliases = {k: v for k, v in ids.items() if len(k) >= 4}
        self._aliases.update(self._name_map)

        def pattern(key: str) -> str:
            escaped = re.escape(key)
            if len(key) == 1:
                return rf"(?<=[@＠]){escaped}(?!\w)"
            return rf"(?<!\d){escaped}(?!\d)" if key.isdecimal() else escaped

        regex = "|".join(pattern(k) for k in sorted(self._aliases, key=len, reverse=True))
        self._alias_pattern = re.compile(regex) if regex else None

    def redact_text(self, text: str) -> str:
        if not text:
            return ""
        out = str(text)
        # 1. Redact explicit credentials & URL tokens first.
        out = _API_KEY_RE.sub("[REDACTED_KEY]", out)
        out = _BEARER_RE.sub(r"\1 [REDACTED_TOKEN]", out)
        out = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", out)
        out = _URL_RE.sub(_redact_url_tokens, out)
        # 2. Redact emails, phones, and local filesystem paths.
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
        out = _CN_PHONE_RE.sub("[REDACTED_PHONE]", out)
        out = _INTL_PHONE_RE.sub("[REDACTED_PHONE]", out)
        out = _LOCAL_PATH_RE.sub("[REDACTED_PATH]", out)
        if self._alias_pattern is None:
            self._compile_aliases()
        if self._alias_pattern:
            out = self._alias_pattern.sub(lambda m: self._aliases[m[0]], out)
        # 4. Mask remaining bare 8-12 digit numeric IDs (except Unix epoch seconds ~17xxxxxxxx).
        def _mask_num(m: re.Match[str]) -> str:
            val = m.group(1)
            if len(val) == 10 and val.startswith(("16", "17", "18")):
                return val
            return "[REDACTED_ID]"

        out = _BARE_NUMERIC_ID_RE.sub(_mask_num, out)
        return out

    def redact_inbound_event(self, event: InboundEvent) -> InboundEvent:
        private_role = event.sender_role if event.sender_role in ("owner", "human", "peer_bot") else "owner"
        redacted_sk = self.redact_session_key(event.session_key, private_role=private_role)
        pseudo_sender = self.map_user_id(event.sender_id, role=event.sender_role)
        self.register_name(event.sender_name, pseudo_sender)
        self.register_name(event.group_card, pseudo_sender)

        redacted_mentions = [
            self.map_user_id(uid, role="human") if uid != "all" else "all"
            for uid in event.mentioned_ids
        ]

        redacted_quote: QuoteInfo | None = None
        if event.quote is not None:
            q = event.quote
            q_pseudo = self.map_user_id(q.sender_id, role=q.sender_role) if q.sender_id else ""
            if q.sender_name and q_pseudo:
                self.register_name(q.sender_name, q_pseudo)
            redacted_quote = QuoteInfo(
                msg_id=self.map_msg_id(q.msg_id, session=event.session_key.canonical) if q.msg_id else "",
                sender_id=q_pseudo,
                sender_name=q_pseudo or "user_0",
                sender_role=q.sender_role,
                text_preview=self.redact_text(q.text_preview),
                has_image=q.has_image,
                has_voice=q.has_voice,
                voice_transcript=self.redact_text(q.voice_transcript) if q.voice_transcript else None,
            )

        redacted_atts: list[MediaAttachment] = []
        for idx, att in enumerate(event.attachments):
            redacted_atts.append(
                MediaAttachment(
                    media_id=f"media_{idx + 1}_{att.kind}",
                    kind=att.kind,
                    mime_type=(
                        att.mime_type if re.fullmatch(r"[\w.+-]+/[\w.+-]+", att.mime_type)
                        else "application/octet-stream"
                    ),
                    local_path=None,
                    data_b64=None,
                    animated=att.animated,
                    frame_count=att.frame_count,
                    transcript=self.redact_text(att.transcript) if att.transcript else None,
                    caption=self.redact_text(att.caption) if att.caption else None,
                    width=att.width,
                    height=att.height,
                    sha256=None,
                    url=None,
                    extra={},
                )
            )

        pseudo_msg_id = self.map_msg_id(event.msg_id, session=event.session_key.canonical)
        return InboundEvent(
            event_id=f"ev_{pseudo_msg_id}",
            msg_id=pseudo_msg_id,
            session_key=redacted_sk,
            timestamp=event.timestamp,
            sender_id=pseudo_sender,
            sender_name=pseudo_sender,
            group_card=None,
            sender_role=event.sender_role,
            text=self.redact_text(event.text),
            raw_segments=[],
            attachments=redacted_atts,
            mentions_bot=event.mentions_bot,
            mentioned_ids=redacted_mentions,
            context_only=event.context_only,
            quote=redacted_quote,
            is_forward=event.is_forward,
            forward_preview=self.redact_text(event.forward_preview) if event.forward_preview else None,
        )


def _infer_replay_category(
    session_key: SessionKey,
    trigger_batch: Sequence[InboundEvent],
    trace: Mapping[str, Any],
) -> ReplayCategory:
    """Map an anomalous production turn onto a valid ReplayCategory for ShadowReplayRunner."""
    tool_names = {
        str(tc.get("name") or "")
        for tc in (trace.get("tool_calls_log") or [])
        if isinstance(tc, Mapping)
    }
    if any(
        ev.sender_role == "peer_bot" or (ev.quote and ev.quote.sender_role == "peer_bot")
        for ev in trigger_batch
    ):
        return "peer_bot_interaction"
    if tool_names & {"memory_upsert", "memory_search", "memory_retract"}:
        return "owner_explicit_memory"
    if tool_names - {"emit_reply", "stay_silent"}:
        return "web_search_and_tools"
    if any(
        any(a.kind == "gif_storyboard" or a.animated for a in ev.attachments)
        for ev in trigger_batch
    ):
        return "animated_gif_sticker"
    if any(
        ev.is_forward
        or any(a.kind == "voice" for a in ev.attachments)
        or bool(ev.quote and ev.quote.has_voice)
        for ev in trigger_batch
    ):
        return "voice_quote_or_forward"
    if any(ev.has_photo for ev in trigger_batch):
        return "bare_image_followup"
    if session_key.is_private and any(ev.sender_role == "owner" for ev in trigger_batch):
        return "owner_private"
    return "group_ambient_banter"


def _parse_inbound_events_from_row(payload_json: str, fallback_sk: str) -> list[InboundEvent]:
    try:
        payload = json.loads(payload_json or "{}")
    except Exception:
        return []
    if not isinstance(payload, dict):
        return []
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        return []
    out: list[InboundEvent] = []
    for idx, item in enumerate(raw_events):
        if not isinstance(item, dict):
            continue
        item_copy = dict(item)
        item_copy.setdefault("session_key", fallback_sk)
        item_copy.setdefault("event_id", f"re_{idx}")
        item_copy.setdefault("msg_id", f"m_{idx}")
        item_copy.setdefault("timestamp", 0.0)
        item_copy.setdefault("sender_id", "0")
        try:
            out.append(InboundEvent.model_validate(item_copy))
        except Exception:
            continue
    return out


def _reconstruct_from_trace_summary(trace: Mapping[str, Any], sk: SessionKey) -> list[InboundEvent]:
    raw_summary = trace.get("inbound_summary") or []
    started_at = float(trace.get("started_at") or time.time())
    out: list[InboundEvent] = []
    if isinstance(raw_summary, list):
        for idx, item in enumerate(raw_summary):
            if not isinstance(item, Mapping):
                continue
            role_raw = str(item.get("sender_role") or "human")
            role: SenderRole = (
                role_raw if role_raw in ("owner", "human", "peer_bot", "self", "system") else "human"
            )  # type: ignore[assignment]
            mid = str(item.get("msg_id") or f"sum_{trace.get('trace_id', 't')}_{idx}")
            sid = str(item.get("sender_id") or ("owner" if role == "owner" else f"u_{idx}"))
            sname = str(item.get("sender_name") or sid)
            out.append(
                InboundEvent(
                    event_id=f"ev_{mid}",
                    msg_id=mid,
                    session_key=sk,
                    timestamp=started_at,
                    sender_id=sid,
                    sender_name=sname,
                    sender_role=role,
                    text=str(item.get("text") or ""),
                    mentions_bot=bool(item.get("mentions_bot", False)),
                    context_only=bool(item.get("context_only", False)),
                )
            )
    return out


def _load_session_inbound_batches(
    db: HarnessDB,
    session_key: str,
) -> list[tuple[int, float, list[InboundEvent]]]:
    rows = db.connect().execute(
        """
        SELECT seq, timestamp, payload_json
        FROM session_events
        WHERE session_key = ? AND kind = 'inbound_batch'
        ORDER BY seq ASC
        """,
        (session_key,),
    ).fetchall()
    batches: list[tuple[int, float, list[InboundEvent]]] = []
    for row in rows:
        evs = _parse_inbound_events_from_row(str(row["payload_json"] or "{}"), session_key)
        if evs:
            batches.append((int(row["seq"]), float(row["timestamp"] or 0.0), evs))
    return batches


def _without_recalls(events: Sequence[InboundEvent], index: RecallIndex) -> list[InboundEvent]:
    visible = []
    for event in events:
        item = index.filter_inbound(event)
        if item is None:
            continue
        if event.quote and not item.quote:
            # Raw OneBot reply segments can duplicate the removed preview.
            item = item.model_copy(update={"raw_segments": []})
        visible.append(item)
    return visible


def _find_context_and_trigger(
    trace: Mapping[str, Any],
    sk: SessionKey,
    batches: Sequence[tuple[int, float, list[InboundEvent]]],
    *,
    context_window: int,
) -> tuple[list[InboundEvent], list[InboundEvent], str]:
    started = float(trace.get("started_at") or 0.0)
    summary = _reconstruct_from_trace_summary(trace, sk)
    ids = {str(mid) for mid in trace.get("inbound_msg_ids") or [] if mid}
    if not ids:
        ids = {
            str(row["msg_id"]) for row in trace.get("inbound_summary") or []
            if isinstance(row, Mapping) and row.get("msg_id")
        }

    # Never substitute a nearby conversation for a known, missing message.
    prior = [
        batch for batch in batches if 0 < batch[1] <= started
        and all(ev.session_key == sk and ev.timestamp <= started for ev in batch[2])
    ]
    # A partial or contradictory summary cannot stand in for the requested
    # batch. An exact persisted match still takes priority over a bad summary.
    def exact_match(events: Sequence[InboundEvent]) -> bool:
        return len(events) == len(ids) and {ev.msg_id for ev in events} == ids

    trigger = summary if not ids or exact_match(summary) else []
    source = "trace_summary"
    if ids:
        for idx in range(len(prior) - 1, -1, -1):
            events = prior[idx][2]
            if exact_match(events):
                trigger, source = events, "message_ids"
                prior = prior[:idx]
                break
    elif not summary and prior and started - prior[-1][1] <= 15:
        trigger, source = prior.pop()[2], "prior_timestamp"

    context = [
        ev for _, _, events in prior for ev in events
        if ev.msg_id not in ids
    ]
    return (context[-context_window:] if context_window > 0 else []), trigger, source


def _load_compaction_times(db: HarnessDB, session_key: str | None = None) -> dict[str, list[float]]:
    conn = db.connect()
    if session_key:
        rows = conn.execute(
            "SELECT session_key, created_at FROM surface_compactions WHERE session_key = ? ORDER BY created_at ASC",
            (session_key,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT session_key, created_at FROM surface_compactions ORDER BY created_at ASC"
        ).fetchall()
    out: dict[str, list[float]] = {}
    for row in rows:
        out.setdefault(str(row["session_key"]), []).append(float(row["created_at"] or 0.0))
    return out


def mine_regression_cases(
    db: HarnessDB,
    *,
    hours: float = 168.0,
    limit: int = 30,
    redact: bool = True,
    categories: Sequence[str] | None = None,
    session_key: str | None = None,
    context_window: int = 8,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Mine anomalous traces and quality signals into a ReplayDataset-compatible golden suite.

    The returned dict validates directly via :meth:`fish_harness.replay.ReplayDataset.model_validate`
    and can be executed end-to-end by :class:`fish_harness.replay.ShadowReplayRunner`.
    """
    now = float(time.time() if now_ts is None else now_ts)
    window_hours = max(0.01, float(hours))
    since_ts = now - window_hours * 3600.0
    max_cases = max(1, int(limit))
    filter_set = {str(c).strip().lower() for c in categories if str(c).strip()} if categories else None

    traces = db.query_turn_traces(
        session_key=session_key,
        since_ts=since_ts,
        until_ts=now,
        limit=10_000,
        ascending=True,
    )
    traces_by_id: dict[str, dict[str, Any]] = {
        str(t.get("trace_id") or ""): t for t in traces if t.get("trace_id")
    }

    # Index telemetry waterfall/delivery/quality signals by trace_id.
    waterfall_by_trace: dict[str, dict[str, Any]] = {}
    for ev in db.list_telemetry_events(
        event_type=EVENT_TURN_WATERFALL,
        session_key=session_key,
        since_ts=since_ts,
        until_ts=now,
        limit=20_000,
    ):
        if ev["trace_id"]:
            waterfall_by_trace[ev["trace_id"]] = ev["payload"]

    delivery_by_trace: dict[str, dict[str, Any]] = {}
    for ev in db.list_telemetry_events(
        event_type=EVENT_DELIVERY_OUTCOME,
        session_key=session_key,
        since_ts=since_ts,
        until_ts=now,
        limit=20_000,
    ):
        if ev["trace_id"]:
            delivery_by_trace[ev["trace_id"]] = ev["payload"]

    # Apply current withdrawals even to historical snapshots, including
    # correction excerpts that were recorded on an earlier bot turn.
    store = SessionEventStore(db)

    @cache
    def recalls(session: str) -> RecallIndex:
        return RecallIndex(store.recall_marks(session))

    signals_by_trace: dict[str, list[QualitySignal]] = {}
    seen_sig_keys: set[tuple[str, str, str]] = set()

    for ev in db.list_telemetry_events(
        event_type=EVENT_QUALITY_SIGNAL,
        session_key=session_key,
        since_ts=since_ts,
        until_ts=now,
        limit=20_000,
    ):
        tid = ev["trace_id"]
        if not tid or tid not in traces_by_id:
            continue
        p = ev["payload"]
        sig_code = str(p.get("signal_code") or ev["code"] or "")
        if not sig_code:
            continue
        details = p.get("details") if isinstance(p.get("details"), dict) else {}
        if sig_code == "user_correction_hint" and recalls(traces_by_id[tid]["session_key"]).withdrawn(
            str(details.get("msg_id") or "")
        ):
            continue
        dedup_key = (tid, sig_code, str(details.get("tool_name") or ""))
        if dedup_key in seen_sig_keys:
            continue
        seen_sig_keys.add(dedup_key)
        sev_raw = str(p.get("severity") or ev["severity"] or "warn")
        cat_raw = str(p.get("category") or ev["category"] or "quality")
        signals_by_trace.setdefault(tid, []).append(
            QualitySignal(
                signal_code=sig_code,
                severity=sev_raw if sev_raw in ("info", "warn", "error") else "warn",  # type: ignore[arg-type]
                category=cat_raw if cat_raw in ("latency", "cache", "tool", "gate", "quality", "delivery", "memory") else "quality",  # type: ignore[arg-type]
                summary=str(p.get("summary") or sig_code),
                session_key=ev["session_key"],
                trace_id=tid,
                duration_ms=ev["duration_ms"],
                details=details,
            )
        )

    # Retroactively scan all traces so Day-1 mining works even without telemetry_events.
    compaction_times = _load_compaction_times(db, session_key=session_key)
    prev_by_session: dict[str, dict[str, Any]] = {}
    for t in traces:
        tid = str(t.get("trace_id") or "")
        sk_str = str(t.get("session_key") or "")
        prev = prev_by_session.get(sk_str)
        prev_ts = float(prev.get("started_at") or 0.0) if prev else 0.0
        cur_ts = float(t.get("started_at") or 0.0)
        compacted = any(prev_ts < ct <= cur_ts for ct in compaction_times.get(sk_str, ())) if prev else False
        detected = detect_turn_quality_signals(
            t,
            waterfall=waterfall_by_trace.get(tid),
            previous_trace=prev,
            compacted_since_prev=compacted,
            delivery=delivery_by_trace.get(tid),
        )
        for sig in detected:
            dedup_key = (tid, sig.signal_code, str(sig.details.get("tool_name") or ""))
            if dedup_key in seen_sig_keys:
                continue
            seen_sig_keys.add(dedup_key)
            signals_by_trace.setdefault(tid, []).append(sig)
        prev_by_session[sk_str] = t

    # Retroactively check session_events for user correction hints after replied traces.
    session_batches_cache: dict[str, list[tuple[int, float, list[InboundEvent]]]] = {}

    def _get_batches(sk_str: str) -> list[tuple[int, float, list[InboundEvent]]]:
        if sk_str not in session_batches_cache:
            session_batches_cache[sk_str] = _load_session_inbound_batches(db, sk_str)
        return session_batches_cache[sk_str]

    for t in traces:
        tid = str(t.get("trace_id") or "")
        if not (t.get("bubbles_emitted") or []):
            continue
        sk_str = str(t.get("session_key") or "")
        if not sk_str or ":" not in sk_str:
            continue
        ended_at = float(t.get("ended_at") or t.get("started_at") or 0.0)
        if ended_at <= 0:
            continue
        batches = _get_batches(sk_str)
        is_private = sk_str.startswith("private:")
        for _, b_ts, evs in batches:
            if b_ts <= ended_at:
                continue
            delta_s = b_ts - ended_at
            if delta_s > 180.0:
                break
            for ev in evs:
                if ev.sender_role not in ("human", "owner") or recalls(sk_str).withdrawn(ev.msg_id, ev.sender_id):
                    continue
                replies_to_bot = bool(ev.quote and ev.quote.sender_role == "self")
                match = detect_user_correction_hint(
                    ev.text,
                    sender_role=ev.sender_role,
                    seconds_since_bot_reply=delta_s,
                    mentions_bot=ev.mentions_bot,
                    replies_to_bot=replies_to_bot,
                    is_private=is_private,
                )
                if match is not None:
                    dedup_key = (tid, "user_correction_hint", "")
                    if dedup_key not in seen_sig_keys:
                        seen_sig_keys.add(dedup_key)
                        signals_by_trace.setdefault(tid, []).append(
                            QualitySignal(
                                signal_code="user_correction_hint",
                                severity="warn",
                                category="quality",
                                summary=f"User correction ({match.reason_tag}): {match.excerpt[:80]}",
                                session_key=sk_str,
                                trace_id=tid,
                                details={
                                    "reason_tag": match.reason_tag,
                                    "matched_text": match.matched_text,
                                    "excerpt": match.excerpt,
                                    "seconds_since_bot_reply": round(delta_s, 2),
                                },
                            )
                        )
                    break
            else:
                continue
            break

    # Score and rank candidate traces.
    candidates: list[tuple[int, int, float, str, list[QualitySignal]]] = []
    for tid, sigs in signals_by_trace.items():
        relevant = [
            s
            for s in sigs
            if s.signal_code in _REGRESSION_SIGNAL_CODES or s.severity in ("warn", "error")
        ]
        if not relevant:
            continue
        trace = traces_by_id.get(tid)
        if trace is None:
            continue
        max_sev = max(_SEVERITY_WEIGHT.get(s.severity, 1) for s in relevant)
        started_at = float(trace.get("started_at") or 0.0)
        candidates.append((max_sev, len(relevant), started_at, tid, relevant))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)

    redactor = PIIRedactor() if redact else None
    scenarios: list[ReplayScenario] = []
    replay_cat_counts: Counter[str] = Counter()
    anomaly_code_counts: Counter[str] = Counter()
    anomaly_cat_counts: Counter[str] = Counter()

    selected = []
    skipped_missing_trigger = 0
    skipped_recalled_trigger = 0
    for _, _, _, tid, sigs in candidates:
        if len(selected) >= max_cases:
            break
        trace = traces_by_id[tid]
        sk_raw = str(trace.get("session_key") or "")
        try:
            sk = SessionKey.parse(sk_raw)
        except Exception:
            continue

        batches = _get_batches(sk.canonical)
        ctx_events, trig_events, source = _find_context_and_trigger(
            trace, sk, batches, context_window=context_window
        )
        index = recalls(sk.canonical)
        # Summary-only traces can have synthetic sender IDs. Match missing
        # authors by message ID, never by the placeholder generated above.
        known = {ev.msg_id for ev in trig_events} if source == "message_ids" else set()
        target_ids = {str(mid) for mid in trace.get("inbound_msg_ids") or []}
        if source == "trace_summary":
            target_ids.update(ev.msg_id for ev in trig_events)
        clean_trigger = _without_recalls(trig_events, index)
        if (
            trace.get("preemption_reason") == "recalled" or len(clean_trigger) != len(trig_events)
            or any(index.withdrawn(mid) for mid in target_ids - known)
        ):
            skipped_recalled_trigger += 1
            continue
        if not trig_events:
            skipped_missing_trigger += 1
            continue

        clean_context = _without_recalls(ctx_events, index)
        # Legacy output may repeat a withdrawn input or quoted preview.
        receipts = trace.get("bubbles_delivered") or []
        own_recall = isinstance(receipts, list) and any(
            index.own_withdrawn(str(r.get("msg_id") or "")) for r in receipts if isinstance(r, Mapping)
        )
        if clean_context != ctx_events or clean_trigger != trig_events or own_recall:
            trace = {**trace, "bubbles_emitted": []}
        ctx_events, trig_events = clean_context, clean_trigger
        replay_cat = _infer_replay_category(sk, trig_events, trace)

        # Apply optional categories filter (matches anomaly category, signal code, OR replay category).
        if filter_set is not None:
            matched_sigs = [
                s
                for s in sigs
                if s.category.lower() in filter_set
                or s.signal_code.lower() in filter_set
                or replay_cat.lower() in filter_set
            ]
            if not matched_sigs:
                continue
            sigs = matched_sigs

        selected.append((tid, trace, sk, sigs, replay_cat, ctx_events, trig_events, source))

    if redactor is not None:
        redactor.register_events([ev for *_, ctx, trig, _source in selected for ev in (*ctx, *trig)])

    for tid, trace, sk, sigs, replay_cat, ctx_events, trig_events, source in selected:
        # Ensure at least one trigger event is active (not context_only) when human/owner present.
        if all(ev.context_only for ev in trig_events):
            trig_events = [
                ev.model_copy(update={"context_only": False}) if i == len(trig_events) - 1 else ev
                for i, ev in enumerate(trig_events)
            ]

        raw_replies = [
            str(b.get("text") or "")[:240]
            for b in (trace.get("bubbles_emitted") or [])
            if isinstance(b, Mapping) and str(b.get("text") or "").strip()
        ]
        raw_tools = [
            str(tc.get("name") or "")
            for tc in (trace.get("tool_calls_log") or [])
            if isinstance(tc, Mapping) and tc.get("name")
        ]

        if redactor is not None:
            out_ctx = [redactor.redact_inbound_event(ev) for ev in ctx_events]
            out_trig = [redactor.redact_inbound_event(ev) for ev in trig_events]
            out_sk = out_trig[-1].session_key
            out_replies = [redactor.redact_text(r) for r in raw_replies]
            sig_summaries = [redactor.redact_text(s.summary) for s in sigs]
            source_trace_ref = f"mined_{len(scenarios) + 1:03d}"
        else:
            out_ctx = ctx_events
            out_trig = trig_events
            out_sk = sk
            out_replies = raw_replies
            sig_summaries = [s.summary for s in sigs]
            source_trace_ref = tid

        sig_codes = sorted({s.signal_code for s in sigs})
        sig_cats = sorted({s.category for s in sigs})
        highest_sev = max(sigs, key=lambda s: _SEVERITY_WEIGHT.get(s.severity, 1)).severity

        all_peer = all(ev.sender_role == "peer_bot" for ev in out_trig)
        scenario_id = f"reg_{sig_codes[0]}_{len(scenarios) + 1:03d}"
        desc = f"[{highest_sev.upper()}] {', '.join(sig_codes)}: {sig_summaries[0][:160]}"

        scenario = ReplayScenario(
            scenario_id=scenario_id,
            category=replay_cat,
            session_key=out_sk,
            description=desc,
            context_events=out_ctx,
            trigger_batch=out_trig,
            legacy_baseline=LegacyBaseline(
                legacy_reply_texts=out_replies[:4],
                legacy_tools=raw_tools[:10],
                legacy_llm_calls_est=int(trace.get("llm_calls") or 0),
                legacy_total_ms=float(trace.get("total_ms") or 0.0) or None,
            ),
            expect_silent_or_passive=all_peer,
            expect_reply=False,
            metadata={
                "mined_regression": True,
                "trigger_source": source,
                "redacted": bool(redact),
                "source_trace_ref": source_trace_ref,
                "severity": highest_sev,
                "anomaly_codes": sig_codes,
                "anomaly_categories": sig_cats,
                "anomaly_summaries": sig_summaries[:5],
                "original_action_taken": str(trace.get("action_taken") or ""),
                "original_rounds": int(trace.get("rounds") or 0),
                "original_prompt_tokens": int(trace.get("prompt_tokens") or 0),
                "original_cached_tokens": int(trace.get("cached_tokens") or 0),
            },
        )
        scenarios.append(scenario)
        replay_cat_counts[replay_cat] += 1
        for scode in sig_codes:
            anomaly_code_counts[scode] += 1
        for scat in sig_cats:
            anomaly_cat_counts[scat] += 1

    dataset = ReplayDataset(
        isolate_scenarios=True,
        exported_at=now,
        source_db="harness.db" if redact else str(db.db_path),
        total_source_messages=len(traces),
        category_counts=dict(replay_cat_counts),
        scenarios=scenarios,
    )
    result = dataset.model_dump(mode="json")
    result["mined_summary"] = {
        "total_mined": len(scenarios),
        "skipped_missing_trigger": skipped_missing_trigger,
        "skipped_recalled_trigger": skipped_recalled_trigger,
        "scanned_traces": len(traces),
        "window_hours": window_hours,
        "redacted": bool(redact),
        "anomaly_code_counts": dict(anomaly_code_counts),
        "anomaly_category_counts": dict(anomaly_cat_counts),
        "replay_category_counts": dict(replay_cat_counts),
    }
    return result


def mine_regression_dataset(
    db: HarnessDB,
    *,
    hours: float = 168.0,
    limit: int = 30,
    redact: bool = True,
    categories: Sequence[str] | None = None,
    session_key: str | None = None,
    context_window: int = 8,
    now_ts: float | None = None,
) -> ReplayDataset:
    """Convenience wrapper returning a validated :class:`ReplayDataset` instance directly."""
    bundle = mine_regression_cases(
        db,
        hours=hours,
        limit=limit,
        redact=redact,
        categories=categories,
        session_key=session_key,
        context_window=context_window,
        now_ts=now_ts,
    )
    return ReplayDataset.model_validate(bundle)

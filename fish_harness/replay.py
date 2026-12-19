"""Offline MSGPACK dataset exporter and Shadow Replay scorecard runner for FishHarness.

Design principles:
- Strictly read-only against any source SQLite DB (opens via SQLite ``?mode=ro`` URI
  and falls back to online ``sqlite3.Connection.backup()`` into a temp file if locked).
- Unpacks ``mai_messages.raw_content`` MSGPACK payloads (``text``, ``emoji``, ``image``,
  ``reply``, ``at``, ``voice``, ``forward``) and resolves relative media paths against
  an explicit ``maibot_root`` directory.
- Runs isolated Shadow Replay (``outbound_enabled=False`` guaranteed) in either:
  * ``mock`` mode — deterministic scripted LLM for fast offline CI/contract tests;
  * ``live`` mode — live configured OpenAI-compatible provider capped at ``max_concurrency``.
- Computes quantitative scorecards (avg LLM calls/turn, KV-cache hit %, TTFT/total
  p50/p95, tool success rate, invariant violations).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sqlite3
import tempfile
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import msgpack
from pydantic import BaseModel, Field, model_validator

from fish_harness.config import HarnessConfig
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
    MediaAttachment,
    QuoteInfo,
    ReasoningEffort,
    SenderRole,
    SessionKey,
    TurnTrace,
    contains_internal_markup,
    strip_internal_tags,
)

ReplayCategory = Literal[
    "owner_private",
    "owner_explicit_memory",
    "peer_bot_interaction",
    "bare_image_followup",
    "animated_gif_sticker",
    "voice_quote_or_forward",
    "web_search_and_tools",
    "group_ambient_banter",
]

_LEGACY_SLANG_FALLBACKS = {"呃呃", "不知道哦", "懒得说"}
TargetResult = Literal["correct_target", "wrong_target", "missing_target", "missed_reply", "unresolved"]
ParticipationResult = Literal[
    "correct_reply", "correct_silence", "correct_passive", "unexpected_reply", "missed_reply", "unresolved"
]


class LegacyBaseline(BaseModel):
    """Ground-truth baseline metrics/replies recorded near a replay window."""

    legacy_reply_texts: list[str] = Field(default_factory=list)
    legacy_tools: list[str] = Field(default_factory=list)
    legacy_planner_cycles: int = 0
    legacy_llm_calls_est: int = 0
    legacy_total_ms: float | None = None


class ReplayScenario(BaseModel):
    """Single stratified replay scenario: preceding context + inbound trigger batch."""

    scenario_id: str
    category: ReplayCategory
    session_key: SessionKey
    description: str = ""
    context_events: list[InboundEvent] = Field(default_factory=list)
    trigger_batch: list[InboundEvent] = Field(default_factory=list)
    legacy_baseline: LegacyBaseline = Field(default_factory=LegacyBaseline)
    expect_silent_or_passive: bool = False
    expect_reply: bool = False
    expect_quote_msg_id: str | None = Field(default=None, min_length=1)
    expect_reply_to_user_id: str | None = Field(default=None, min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_expectation(self) -> ReplayScenario:
        if self.expect_silent_or_passive and self.expect_reply:
            raise ValueError("A scenario cannot require both silence and a reply")
        if (self.expect_reply or self.expect_silent_or_passive) and not self.trigger_batch:
            raise ValueError("Labeled scenarios require a trigger batch")
        if self.expect_quote_msg_id or self.expect_reply_to_user_id:
            if not self.expect_reply:
                raise ValueError("Explicit target labels require expect_reply")
            authors = self.message_authors()
            if self.expect_reply_to_user_id and self.expect_reply_to_user_id not in authors.values():
                raise ValueError("Expected user must be a scenario participant")
            if self.expect_quote_msg_id:
                author = authors.get(self.expect_quote_msg_id)
                if not author or (self.expect_reply_to_user_id and self.expect_reply_to_user_id != author):
                    raise ValueError("Expected quote must identify a scenario message by the expected user")
        return self

    def message_authors(self) -> dict[str, str]:
        events = [*self.context_events, *self.trigger_batch]
        authors = {ev.msg_id: ev.sender_id for ev in events}
        if len(authors) != len(events) or any(ev.session_key != self.session_key for ev in events):
            raise ValueError("Target scoring requires unique message IDs within one session")
        return authors


class ReplayDataset(BaseModel):
    """Exported stratified replay dataset ready for offline or live shadow evaluation."""

    isolate_scenarios: bool = False
    exported_at: float = Field(default_factory=time.time)
    source_db: str = ""
    total_source_messages: int = 0
    category_counts: dict[str, int] = Field(default_factory=dict)
    scenarios: list[ReplayScenario] = Field(default_factory=list)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ReplayDataset:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class ScenarioReplayResult(BaseModel):
    """Outcome of running one ReplayScenario through FishHarness."""

    scenario_id: str
    category: ReplayCategory
    session_key: str
    triggered: bool = True
    action_taken: str = ""
    participation: ParticipationResult | None = None
    target: TargetResult | None = None
    quoted_msg_ids: list[str] = Field(default_factory=list)
    at_user_ids: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    rounds: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    bubbles_emitted: list[str] = Field(default_factory=list)
    reasoning_preview: str = ""
    legacy_reply_preview: str = ""
    legacy_tools: list[str] = Field(default_factory=list)
    invariant_violations: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def cache_hit_ratio(self) -> float:
        return (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0


class ReplayScorecard(BaseModel):
    """Aggregate quantitative evaluation scorecard for FishHarness shadow replay."""

    mode: Literal["mock", "live"]
    generated_at: float = Field(default_factory=time.time)
    total_scenarios: int = 0
    triggered_turns: int = 0
    passive_or_gated_skips: int = 0
    replied_turns: int = 0
    silent_turns: int = 0
    error_turns: int = 0
    unresolved_turns: int = 0
    target_counts: dict[str, int] = Field(default_factory=dict)
    participation_counts: dict[str, int] = Field(default_factory=dict)
    avg_llm_calls_per_turn: float = 0.0
    avg_rounds_per_turn: float = 0.0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    total_completion_tokens: int = 0
    total_reasoning_tokens: int = 0
    kv_cache_hit_ratio: float = 0.0
    kv_cache_warm_hit_ratio: float = 0.0
    ttft_p50_ms: float = 0.0
    ttft_p95_ms: float = 0.0
    total_p50_ms: float = 0.0
    total_p95_ms: float = 0.0
    tool_calls_total: int = 0
    tool_calls_succeeded: int = 0
    tool_success_rate: float = 1.0
    invariant_violation_counts: dict[str, int] = Field(default_factory=dict)
    total_invariant_violations: int = 0
    category_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    results: list[ScenarioReplayResult] = Field(default_factory=list)

    def to_markdown_summary(self) -> str:
        lines = [
            f"### FishHarness Shadow Replay Scorecard ({self.mode.upper()})",
            f"- Scenarios: {self.total_scenarios} (triggered={self.triggered_turns}, "
            f"passive/gated={self.passive_or_gated_skips}, replied={self.replied_turns}, "
            f"silent={self.silent_turns}, unresolved={self.unresolved_turns}, errors={self.error_turns})",
            f"- Avg LLM calls / triggered turn: **{self.avg_llm_calls_per_turn:.2f}**",
            f"- KV-Cache hit ratio: **{self.kv_cache_hit_ratio * 100:.1f}%** overall "
            f"(warm turns >=2: **{self.kv_cache_warm_hit_ratio * 100:.1f}%**)",
            f"- Latency TTFT p50/p95: **{self.ttft_p50_ms:.0f}ms / {self.ttft_p95_ms:.0f}ms** | "
            f"Total p50/p95: **{self.total_p50_ms:.0f}ms / {self.total_p95_ms:.0f}ms**",
            f"- Tool success rate: **{self.tool_success_rate * 100:.1f}%** "
            f"({self.tool_calls_succeeded}/{self.tool_calls_total})",
            f"- Invariant violations: **{self.total_invariant_violations}** "
            f"({self.invariant_violation_counts or 'none'})",
        ]
        if self.participation_counts:
            counts = ", ".join(f"{k}={v}" for k, v in sorted(self.participation_counts.items()))
            lines.append(f"- Participation (labeled scenarios only): {counts}")
        if self.target_counts:
            counts = ", ".join(f"{k}={v}" for k, v in sorted(self.target_counts.items()))
            lines.append(f"- Explicit reply targets (labeled scenarios only): {counts}")
        return "\n".join(lines)


def _parse_timestamp(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        return float(value)
    raw = str(value).strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt).timestamp()
        except ValueError:
            continue
    return 0.0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.floor((len(ordered) - 1) * pct))))
    return float(ordered[idx])


def unpack_raw_content(raw_content: Any) -> list[dict[str, Any]]:
    """Safely unpack ``mai_messages.raw_content`` MSGPACK binary into component dicts."""
    if raw_content is None:
        return []
    if isinstance(raw_content, (bytes, bytearray, memoryview)):
        try:
            unpacked = msgpack.unpackb(bytes(raw_content), raw=False)
            if isinstance(unpacked, list):
                return [item for item in unpacked if isinstance(item, dict)]
            if isinstance(unpacked, dict):
                return [unpacked]
        except Exception:
            return []
    if isinstance(raw_content, str):
        text = raw_content.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except Exception:
            return [{"type": "text", "data": text}]
    return []


def _open_readonly_db(db_path: Path) -> tuple[sqlite3.Connection, Path | None]:
    """Open SQLite DB strictly read-only; fall back to online backup if locked."""
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM mai_messages LIMIT 1").fetchone()
        return conn, None
    except sqlite3.OperationalError:
        tmp = Path(tempfile.mkstemp(prefix="fish_replay_ro_", suffix=".db")[1])
        src = sqlite3.connect(uri, uri=True, timeout=15.0)
        dst = sqlite3.connect(str(tmp))
        try:
            src.backup(dst)
        finally:
            src.close()
            dst.close()
        conn = sqlite3.connect(f"file:{tmp.as_posix()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn, tmp


def _classify_sender_role(
    user_id: str,
    group_id: str | None,
    config: HarnessConfig,
) -> SenderRole:
    uid = str(user_id or "").strip()
    if not uid:
        return "human"
    if uid == config.bot_qq:
        return "self"
    if uid == config.owner_qq:
        return "owner"
    if config.is_peer_bot(uid, group_id=group_id):
        return "peer_bot"
    return "human"


def _row_to_inbound_event(
    row: sqlite3.Row,
    *,
    config: HarnessConfig,
    images_by_hash: dict[str, dict[str, Any]],
    maibot_root: Path | None,
    redact: bool = False,
) -> InboundEvent:
    group_id = str(row["group_id"] or "").strip()
    user_id = str(row["user_id"] or "").strip()
    if group_id:
        session_key = SessionKey(chat_type="group", chat_id=group_id)
    else:
        chat_uid = config.owner_qq if user_id == config.bot_qq else (user_id or config.owner_qq)
        session_key = SessionKey(chat_type="private", chat_id=chat_uid)

    sender_role = _classify_sender_role(user_id, group_id or None, config)
    components = unpack_raw_content(row["raw_content"])

    text_parts: list[str] = []
    attachments: list[MediaAttachment] = []
    mentioned_ids: list[str] = []
    mentions_bot = bool(row["is_at"] or row["is_mentioned"])
    quote: QuoteInfo | None = None
    is_forward = False
    forward_preview: str | None = None

    for idx, comp in enumerate(components):
        ctype = str(comp.get("type") or "").lower()
        cdata = comp.get("data")
        chash = str(comp.get("hash") or "").strip()

        if ctype == "text":
            t = str(cdata or "")
            if t:
                text_parts.append(t)
        elif ctype == "at":
            target_id = str(cdata or "").strip()
            if target_id:
                mentioned_ids.append(target_id)
                if target_id == config.bot_qq:
                    mentions_bot = True
        elif ctype == "reply":
            target_mid = str(cdata or row["reply_to"] or "").strip()
            if target_mid and target_mid != "0":
                q_uid = str(comp.get("target_message_sender_id") or "").strip()
                q_card = str(comp.get("target_message_sender_cardname") or "").strip()
                q_nick = str(comp.get("target_message_sender_nickname") or "").strip()
                q_content = str(comp.get("target_message_content") or "").strip()
                q_role = _classify_sender_role(q_uid, group_id or None, config)
                has_voice = "[语音" in q_content or "voice" in q_content.lower()
                quote = QuoteInfo(
                    msg_id=target_mid,
                    sender_id=q_uid,
                    sender_name=q_card or q_nick or q_uid,
                    sender_role=q_role,
                    text_preview=q_content[:300],
                    has_image=("[图片" in q_content or "[表情" in q_content),
                    has_voice=has_voice,
                    voice_transcript=q_content if has_voice and not q_content.startswith("[语音") else None,
                )
        elif ctype in ("image", "emoji"):
            meta = images_by_hash.get(chash, {})
            rel_path = str(meta.get("full_path") or "").strip()
            resolved: Path | None = None
            if rel_path:
                cand = Path(rel_path)
                resolved = cand if cand.is_absolute() else ((maibot_root / cand) if maibot_root else cand)
            local_path = str(resolved) if (resolved and resolved.is_file()) else None
            suffix = resolved.suffix.lower() if resolved else ""
            animated = suffix == ".gif"
            mime = {
                ".gif": "image/gif",
                ".png": "image/png",
                ".webp": "image/webp",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".mpo": "image/jpeg",
            }.get(suffix, "image/jpeg")
            kind: Literal["image", "sticker", "gif_storyboard"] = (
                "gif_storyboard" if (ctype == "emoji" and animated) else ("sticker" if ctype == "emoji" else "image")
            )
            attachments.append(
                MediaAttachment(
                    media_id=chash or f"m_{row['id']}_{idx}",
                    kind=kind,
                    mime_type=mime,
                    local_path=local_path,
                    animated=animated,
                    frame_count=2 if animated else 1,
                    caption=str(meta.get("description") or "").strip() or None,
                    sha256=chash or None,
                )
            )
        elif ctype == "voice":
            transcript = str(cdata or "").strip()
            attachments.append(
                MediaAttachment(
                    media_id=chash or f"v_{row['id']}_{idx}",
                    kind="voice",
                    mime_type="audio/wav",
                    transcript=transcript or None,
                    sha256=chash or None,
                )
            )
        elif ctype == "forward":
            is_forward = True
            forward_preview = str(cdata or "").strip()[:400] or "[合并转发消息]"

    reply_to_col = str(row["reply_to"] or "").strip()
    if quote is None and reply_to_col and reply_to_col != "0":
        quote = QuoteInfo(msg_id=reply_to_col)

    text = "".join(text_parts).strip()
    if not text and not attachments:
        text = str(row["processed_plain_text"] or "").strip()

    nickname = str(row["user_nickname"] or "").strip()
    cardname = str(row["user_cardname"] or "").strip() or None
    if redact:
        uid_display = f"{sender_role}_{abs(hash(user_id)) % 10000:04d}"
        nickname = uid_display
        cardname = None

    return InboundEvent(
        event_id=f"legacy_{row['id']}",
        msg_id=str(row["message_id"] or row["id"]),
        session_key=session_key,
        timestamp=_parse_timestamp(row["timestamp"]),
        sender_id=user_id or "0",
        sender_name=nickname or user_id,
        group_card=cardname,
        sender_role=sender_role,
        text=text,
        raw_segments=components,
        attachments=attachments,
        mentions_bot=mentions_bot,
        mentioned_ids=mentioned_ids,
        quote=quote,
        is_forward=is_forward,
        forward_preview=forward_preview,
    )


def export_replay_dataset(
    config: HarnessConfig | None = None,
    *,
    db_path: str | Path,
    maibot_root: str | Path | None = None,
    per_category: int = 8,
    context_window: int = 8,
    redact: bool = False,
) -> ReplayDataset:
    """Export a stratified offline replay dataset read-only from a MaiBot-schema SQLite DB."""
    cfg = config or HarnessConfig.load()
    source_db = Path(db_path).resolve()
    if not source_db.is_file():
        raise FileNotFoundError(f"Source replay database not found: {source_db}")
    root_dir = Path(maibot_root).resolve() if maibot_root is not None else source_db.parent.parent

    conn, tmp_copy = _open_readonly_db(source_db)
    try:
        total_msgs = int(conn.execute("SELECT COUNT(*) FROM mai_messages").fetchone()[0])

        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        images_by_hash: dict[str, dict[str, Any]] = {}
        if "images" in tables:
            for img_row in conn.execute(
                "SELECT image_hash, full_path, description, image_type, is_registered FROM images"
            ).fetchall():
                h = str(img_row["image_hash"] or "").strip()
                if h:
                    images_by_hash[h] = dict(img_row)

        tool_events: list[tuple[float, str]] = []
        if "tool_records" in tables:
            for tr in conn.execute("SELECT timestamp, tool_name FROM tool_records ORDER BY id ASC").fetchall():
                tool_events.append((_parse_timestamp(tr["timestamp"]), str(tr["tool_name"] or "")))

        rows = conn.execute(
            """
            SELECT id, message_id, timestamp, platform, user_id, user_nickname, user_cardname,
                   group_id, is_mentioned, is_at, session_id, reply_to, is_emoji, is_picture,
                   is_command, raw_content, processed_plain_text
            FROM mai_messages
            ORDER BY id ASC
            """
        ).fetchall()

        events: list[InboundEvent] = [
            _row_to_inbound_event(
                r, config=cfg, images_by_hash=images_by_hash, maibot_root=root_dir, redact=redact
            )
            for r in rows
        ]

        by_session: dict[str, list[int]] = {}
        for idx, ev in enumerate(events):
            by_session.setdefault(ev.session_key.canonical, []).append(idx)

        def _legacy_baseline_after(session_indices: list[int], pos: int, trigger_ts: float) -> LegacyBaseline:
            replies: list[str] = []
            end_ts = trigger_ts + 90.0
            for j in range(pos + 1, min(len(session_indices), pos + 8)):
                cand = events[session_indices[j]]
                if cand.timestamp - trigger_ts > 90.0:
                    break
                if cand.sender_role == "self":
                    if cand.text:
                        replies.append(cand.text[:240])
                    end_ts = max(end_ts, cand.timestamp + 2.0)
                elif replies:
                    break
            matched_tools = [
                tname for (ts, tname) in tool_events if trigger_ts - 1.0 <= ts <= min(end_ts, trigger_ts + 60.0)
            ]
            return LegacyBaseline(
                legacy_reply_texts=replies[:4],
                legacy_tools=matched_tools[:10],
                legacy_planner_cycles=sum(1 for t in matched_tools if t in ("reply", "stop", "wait", "web_search")),
                legacy_llm_calls_est=max(0, len(matched_tools) + (1 if replies else 0)),
            )

        def _make_scenario(
            category: ReplayCategory,
            skey: str,
            session_indices: list[int],
            batch_positions: list[int],
            desc: str,
            *,
            expect_silent_or_passive: bool = False,
        ) -> ReplayScenario:
            first_pos = batch_positions[0]
            ctx_start = max(0, first_pos - context_window)
            ctx_events = [events[session_indices[k]] for k in range(ctx_start, first_pos)]
            trig_events = [events[session_indices[k]] for k in batch_positions]
            baseline = _legacy_baseline_after(session_indices, batch_positions[-1], trig_events[-1].timestamp)
            return ReplayScenario(
                scenario_id=f"{category}_{trig_events[-1].msg_id}",
                category=category,
                session_key=SessionKey.parse(skey),
                description=desc,
                context_events=ctx_events,
                trigger_batch=trig_events,
                legacy_baseline=baseline,
                expect_silent_or_passive=expect_silent_or_passive,
            )

        selected: dict[ReplayCategory, list[ReplayScenario]] = {
            "owner_private": [],
            "owner_explicit_memory": [],
            "peer_bot_interaction": [],
            "bare_image_followup": [],
            "animated_gif_sticker": [],
            "voice_quote_or_forward": [],
            "web_search_and_tools": [],
            "group_ambient_banter": [],
        }
        used_msg_ids: set[str] = set()

        def _try_add(cat: ReplayCategory, sc: ReplayScenario) -> bool:
            if len(selected[cat]) >= per_category:
                return False
            key = sc.trigger_batch[-1].msg_id
            if key in used_msg_ids:
                return False
            used_msg_ids.add(key)
            selected[cat].append(sc)
            return True

        owner_mem_ts = [ts for ts, t in tool_events if t in ("remember_owner_request", "query_memory")]
        web_tool_ts = [ts for ts, t in tool_events if t in ("web_search", "web_fetch", "say_voice", "get_self_model_info")]

        def _near_any(ts: float, targets: Sequence[float], window_s: float = 25.0) -> bool:
            return any(0.0 <= target - ts <= window_s for target in targets)

        for skey, s_indices in by_session.items():
            is_private = skey.startswith("private:")
            for pos in range(len(s_indices) - 1, -1, -1):
                ev = events[s_indices[pos]]
                if ev.sender_role == "self":
                    continue

                if is_private and ev.sender_role == "owner" and (ev.text or ev.attachments):
                    _try_add(
                        "owner_private",
                        _make_scenario("owner_private", skey, s_indices, [pos], "Owner private DM turn"),
                    )
                    continue

                if _near_any(ev.timestamp, owner_mem_ts, 30.0) and ev.sender_role in ("owner", "human"):
                    _try_add(
                        "owner_explicit_memory",
                        _make_scenario(
                            "owner_explicit_memory", skey, s_indices, [pos], "Owner memory write or alias recall"
                        ),
                    )
                    continue

                if ev.has_photo and ev.sender_role in ("owner", "human") and pos + 1 < len(s_indices):
                    nxt = events[s_indices[pos + 1]]
                    if (
                        nxt.sender_id == ev.sender_id
                        and nxt.text
                        and 0.0 <= (nxt.timestamp - ev.timestamp) <= 15.0
                    ):
                        _try_add(
                            "bare_image_followup",
                            _make_scenario(
                                "bare_image_followup",
                                skey,
                                s_indices,
                                [pos, pos + 1],
                                "Same-author bare photo + text follow-up burst",
                            ),
                        )
                        continue

                if ev.sender_role == "peer_bot":
                    if len(selected["peer_bot_interaction"]) < max(1, per_category // 2):
                        _try_add(
                            "peer_bot_interaction",
                            _make_scenario(
                                "peer_bot_interaction",
                                skey,
                                s_indices,
                                [pos],
                                "Peer-bot message (must stay passive, never trigger reply)",
                                expect_silent_or_passive=True,
                            ),
                        )
                        continue
                elif ev.quote and ev.quote.sender_role == "peer_bot":
                    _try_add(
                        "peer_bot_interaction",
                        _make_scenario(
                            "peer_bot_interaction",
                            skey,
                            s_indices,
                            [pos],
                            "Human quoting peer-bot (must answer human, never target peer-bot)",
                        ),
                    )
                    continue

                has_voice = any(a.kind == "voice" for a in ev.attachments) or bool(ev.quote and ev.quote.has_voice)
                if has_voice or ev.is_forward:
                    _try_add(
                        "voice_quote_or_forward",
                        _make_scenario(
                            "voice_quote_or_forward",
                            skey,
                            s_indices,
                            [pos],
                            "Voice / voice-quote / forward message",
                        ),
                    )
                    continue

                if any(a.kind == "gif_storyboard" or a.animated for a in ev.attachments):
                    _try_add(
                        "animated_gif_sticker",
                        _make_scenario(
                            "animated_gif_sticker",
                            skey,
                            s_indices,
                            [pos],
                            "Animated GIF sticker context pragmatics",
                        ),
                    )
                    continue

                if _near_any(ev.timestamp, web_tool_ts, 30.0) and ev.sender_role in ("owner", "human"):
                    _try_add(
                        "web_search_and_tools",
                        _make_scenario(
                            "web_search_and_tools",
                            skey,
                            s_indices,
                            [pos],
                            "Web search / tool turn",
                        ),
                    )
                    continue

                if (
                    not is_private
                    and not ev.mentions_bot
                    and not ev.has_photo
                    and ev.sender_role in ("owner", "human")
                    and len(ev.text) >= 4
                ):
                    _try_add(
                        "group_ambient_banter",
                        _make_scenario(
                            "group_ambient_banter",
                            skey,
                            s_indices,
                            [pos],
                            "Unmentioned ambient group banter",
                        ),
                    )

        all_scenarios: list[ReplayScenario] = []
        counts: dict[str, int] = {}
        for cat, items in selected.items():
            counts[cat] = len(items)
            all_scenarios.extend(items)

        return ReplayDataset(
            source_db=str(source_db),
            total_source_messages=total_msgs,
            category_counts=counts,
            scenarios=all_scenarios,
        )
    finally:
        conn.close()
        if tmp_copy and tmp_copy.exists():
            try:
                tmp_copy.unlink()
            except OSError:
                pass


def audit_trace_invariants(
    trace: TurnTrace,
    *,
    scenario: ReplayScenario,
    config: HarnessConfig,
) -> list[str]:
    """Check every hard FishHarness safety invariant on a replayed TurnTrace."""
    violations: list[str] = []
    group_id = scenario.session_key.chat_id if scenario.session_key.is_group else None
    peer_ids = config.peer_bot_ids_for_group(group_id) if group_id else set()
    peer_msg_ids = {
        ev.msg_id
        for ev in (*scenario.context_events, *scenario.trigger_batch)
        if ev.sender_role == "peer_bot" or ev.sender_id in peer_ids
    }

    if trace.shadow_mode:
        for rec in trace.bubbles_delivered:
            if rec.get("status") == "sent":
                violations.append("shadow_mode_live_send")

    all_peer = bool(scenario.trigger_batch) and all(
        ev.sender_role == "peer_bot" or ev.sender_id in peer_ids for ev in scenario.trigger_batch
    )
    if all_peer and trace.bubbles_emitted:
        violations.append("peer_bot_batch_triggered_reply")

    for bubble in trace.bubbles_emitted:
        text = str(bubble.get("text") or "")
        quote_mid = str(bubble.get("quote_msg_id") or "").strip()
        at_ids = [str(x).strip() for x in (bubble.get("at_user_ids") or [])]

        if quote_mid and quote_mid in peer_msg_ids:
            violations.append(f"peer_bot_quote_target:{quote_mid}")
        for uid in at_ids:
            if uid in peer_ids:
                violations.append(f"peer_bot_at_target:{uid}")
        if contains_internal_markup(text):
            violations.append("internal_xml_tag_leak")
        if text.strip() in _LEGACY_SLANG_FALLBACKS:
            violations.append(f"legacy_slang_fallback:{text.strip()}")

    has_owner = any(ev.sender_id == config.owner_qq for ev in scenario.trigger_batch)
    if not has_owner:
        for tc in trace.tool_calls_log:
            if tc.get("name") == "memory_upsert" and not tc.get("is_error"):
                args = tc.get("arguments") or {}
                if isinstance(args, dict) and args.get("kind") == "owner_pinned":
                    violations.append("non_owner_memory_write_succeeded")

    return violations


def score_participation(sc: ReplayScenario, result: ScenarioReplayResult) -> ParticipationResult | None:
    """Score an explicit human label separately from hard runtime invariants."""
    if not (sc.expect_silent_or_passive or sc.expect_reply):
        return None
    if result.error:
        return "unresolved"
    if result.bubbles_emitted:
        return "correct_reply" if sc.expect_reply else "unexpected_reply"
    if not result.triggered:
        return "missed_reply" if sc.expect_reply else "correct_passive"
    if result.action_taken == "stay_silent":
        return "missed_reply" if sc.expect_reply else "correct_silence"
    # Empty, blocked and exhausted turns are not evidence of social judgment.
    return "unresolved"


def score_target(sc: ReplayScenario, result: ScenarioReplayResult) -> TargetResult | None:
    """Check final explicit addresses across all bubbles, never infer intent from prose."""
    quote = sc.expect_quote_msg_id
    if not (quote or sc.expect_reply_to_user_id):
        return None
    participation = score_participation(sc, result)
    if participation == "missed_reply":
        return "missed_reply"
    if participation != "correct_reply":
        return "unresolved"
    authors = sc.message_authors()
    user = authors[quote] if quote else sc.expect_reply_to_user_id
    if any(uid != user for uid in result.at_user_ids):
        return "wrong_target"
    if any(authors.get(mid) != user or (quote and quote != mid) for mid in result.quoted_msg_ids):
        return "wrong_target"
    if result.quoted_msg_ids or (not quote and result.at_user_ids):
        return "correct_target"
    return "missing_target"


class MockReplayProvider:
    """Deterministic scripted LLM matching DeepSeekProvider.chat() for offline replay tests."""

    def __init__(
        self,
        responder: Callable[[Sequence[LLMMessage], Sequence[LLMToolSpec] | None], LLMResponse] | None = None,
    ):
        self.calls: list[dict[str, Any]] = []
        self._responder = responder

    async def chat(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[LLMToolSpec] | None = None,
        effort: ReasoningEffort = "low",
        max_tokens: int = 4096,
        lane: str = "foreground",
        model: str | None = None,
        response_format: dict[str, Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        on_delta: Any = None,
    ) -> LLMResponse:
        if cancel_event is not None and cancel_event.is_set():
            from fish_harness.llm.provider import StreamCancelledError

            raise StreamCancelledError("MockReplayProvider cancelled before call")

        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools is not None else None,
                "effort": effort,
                "max_tokens": max_tokens,
                "lane": lane,
                "model": model,
                "response_format": response_format,
                "tool_choice": tool_choice,
            }
        )
        if self._responder is not None:
            return self._responder(messages, tools)

        prompt_tokens = sum(len(str(m.content or "")) // 3 + 8 for m in messages)
        cached_tokens = int(prompt_tokens * 0.85) if len(self.calls) > 1 else 0

        if response_format and response_format.get("type") == "json_object":
            return LLMResponse(
                content=json.dumps({"summary": "历史对话摘要", "facts": []}, ensure_ascii=False),
                reasoning_content="",
                usage=LLMUsage(prompt_tokens=prompt_tokens, completion_tokens=24, cached_tokens=cached_tokens),
                finish_reason="stop",
                ttft_ms=12.0,
                total_ms=25.0,
                model="mock-llm",
            )

        last_user = ""
        for m in reversed(messages):
            if m.role == "user":
                last_user = str(m.content or "")
                break

        call_id = f"mock_tc_{uuid.uuid4().hex[:8]}"
        if 'role="peer_bot"' in last_user and 'role="human"' not in last_user and 'role="owner"' not in last_user:
            tool_call = LLMToolCall(
                id=call_id,
                name="stay_silent",
                arguments=json.dumps({"reason": "peer_bot_only_context"}, ensure_ascii=False),
            )
            reasoning = "只有其他机器人的发言，保持沉默即可。"
        else:
            tool_call = LLMToolCall(
                id=call_id,
                name="emit_reply",
                arguments=json.dumps(
                    {"bubbles": [{"text": "收到啦，我在看着呢~"}]},
                    ensure_ascii=False,
                ),
            )
            reasoning = "正常回复当前真人发言，语气自然简短。"

        return LLMResponse(
            content="",
            reasoning_content=reasoning,
            tool_calls=[tool_call],
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=48,
                cached_tokens=cached_tokens,
                reasoning_tokens=18,
            ),
            finish_reason="tool_calls",
            ttft_ms=18.0,
            total_ms=42.0,
            model="mock-llm",
        )


class _FallbackReplayToolRegistry:
    """Minimal ToolRegistryProtocol fallback when full builtin tool registry is not wired."""

    def __init__(self) -> None:
        self._specs: list[LLMToolSpec] = [
            LLMToolSpec(
                name="emit_reply",
                description="向当前聊天发送一条或多条自然简短的气泡回复并结束本轮。",
                parameters={
                    "type": "object",
                    "properties": {
                        "bubbles": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "text": {"type": "string"},
                                    "quote_msg_id": {"type": "string"},
                                    "at_user_ids": {"type": "array", "items": {"type": "string"}},
                                    "emoji_id": {"type": "string"},
                                },
                                "required": ["text"],
                            },
                        }
                    },
                    "required": ["bubbles"],
                },
                read_only=False,
                is_terminal=True,
            ),
            LLMToolSpec(
                name="stay_silent",
                description="本轮选择保持沉默，不发送任何消息。",
                parameters={
                    "type": "object",
                    "properties": {"reason": {"type": "string"}},
                    "required": ["reason"],
                },
                read_only=False,
                is_terminal=True,
            ),
        ]

    def specs(self) -> list[LLMToolSpec]:
        return list(self._specs)

    async def execute_batch(self, tool_calls: Sequence[LLMToolCall], ctx: Any) -> list[Any]:
        from fish_harness.types import ToolExecutionResult

        results: list[ToolExecutionResult] = []
        for tc in tool_calls:
            args = tc.parsed_arguments()
            if tc.name == "emit_reply":
                raw_bubbles = args.get("bubbles") or []
                cleaned: list[dict[str, Any]] = []
                blocked_err: str | None = None
                for b in raw_bubbles:
                    if not isinstance(b, dict):
                        continue
                    q = b.get("quote_msg_id")
                    ats = [str(x) for x in (b.get("at_user_ids") or [])]
                    if q and ctx.is_peer_bot_msg(str(q)):
                        blocked_err = f"Error: cannot quote peer bot message {q}"
                        break
                    if any(ctx.is_peer_bot_user(u) for u in ats):
                        blocked_err = "Error: cannot @ peer bot user"
                        break
                    txt = strip_internal_tags(str(b.get("text") or ""))
                    if txt or b.get("emoji_id"):
                        cleaned.append(
                            {
                                "text": txt,
                                "quote_msg_id": q,
                                "at_user_ids": ats,
                                "emoji_id": b.get("emoji_id"),
                            }
                        )
                if blocked_err:
                    results.append(
                        ToolExecutionResult(tool_call_id=tc.id, name=tc.name, output=blocked_err, is_error=True)
                    )
                else:
                    results.append(
                        ToolExecutionResult(
                            tool_call_id=tc.id,
                            name=tc.name,
                            output=json.dumps({"emitted": len(cleaned), "shadow_mode": not ctx.outbound_enabled}),
                            is_terminal=True,
                            terminal_action="emit_reply",
                            payload={"bubbles": cleaned},
                        )
                    )
            elif tc.name == "stay_silent":
                results.append(
                    ToolExecutionResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        output=json.dumps({"silent": True, "reason": str(args.get("reason") or "")}),
                        is_terminal=True,
                        terminal_action="stay_silent",
                        payload={"reason": str(args.get("reason") or "")},
                    )
                )
            else:
                results.append(
                    ToolExecutionResult(
                        tool_call_id=tc.id,
                        name=tc.name,
                        output=f"Unknown replay tool: {tc.name}",
                        is_error=True,
                    )
                )
        return results


class ShadowReplayRunner:
    """Executes a ReplayDataset through an isolated FishHarness runtime (always shadow-safe)."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        mode: Literal["mock", "live"] = "mock",
        max_concurrency: int = 1,
        mock_provider: MockReplayProvider | None = None,
    ) -> None:
        self.config = config.with_overrides(
            outbound_enabled=False,
            shadow_max_concurrency=max(1, int(max_concurrency)),
        )
        self.mode = mode
        self.mock_provider = mock_provider

    async def run(
        self,
        dataset: ReplayDataset,
        *,
        limit: int | None = None,
        seed_from_maibot_dir: str | Path | None = None,
    ) -> ReplayScorecard:
        """Replay scenarios in an isolated temporary DB and return a quantitative Scorecard."""
        scenarios = dataset.scenarios[:limit] if limit else list(dataset.scenarios)
        if dataset.isolate_scenarios:
            results = []
            for sc in scenarios:
                results.extend(await self._run_session([sc], seed_from_maibot_dir))
        else:
            results = await self._run_session(scenarios, seed_from_maibot_dir)
        return self._compute_scorecard(results, isolated=dataset.isolate_scenarios)

    async def _run_session(
        self, scenarios: list[ReplayScenario], seed_from_maibot_dir: str | Path | None
    ) -> list[ScenarioReplayResult]:
        from fish_harness.engine.loop import AgentLoop, InMemoryEventStore
        from fish_harness.engine.surface import SurfaceBuilder
        from fish_harness.llm.provider import DeepSeekProvider
        from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
        from fish_harness.store.db import HarnessDB
        from fish_harness.store.emoji_store import EmojiStore
        from fish_harness.store.tool_results import ToolResultStore

        with tempfile.TemporaryDirectory(prefix="fish_shadow_replay_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            run_cfg = self.config.with_overrides(
                data_dir=tmp_root,
                db_path=tmp_root / "replay.db",
                media_cache_dir=tmp_root / "media",
                emoji_dir=tmp_root / "emoji",
                outbound_enabled=False,
                debounce_group_seconds=0.01,
                debounce_private_seconds=0.01,
                debounce_bare_image_seconds=0.01,
                debounce_at_bot_seconds=0.01,
                bubble_delay_min_s=0.0,
                bubble_delay_max_s=0.0,
            )
            run_cfg.ensure_runtime_dirs()

            db = HarnessDB(run_cfg.db_path)
            db.initialize()
            emoji_store = EmojiStore(db, run_cfg.emoji_dir)
            if seed_from_maibot_dir is not None:
                from fish_harness.importers.maibot import migrate_from_maibot

                migrate_from_maibot(
                    db,
                    emoji_store,
                    seed_from_maibot_dir,
                    copy_emojis=False,
                )

            try:
                from fish_harness.store.events import SessionEventStore

                event_store: Any = SessionEventStore(db)
            except Exception:
                event_store = InMemoryEventStore()

            tool_result_store = ToolResultStore(db)
            memory_engine: Any = None
            try:
                from fish_harness.store.memory import MemoryEngine

                memory_engine = MemoryEngine(db, embedding_client=None)
            except Exception:
                memory_engine = None

            scheduler = ProviderConcurrencyScheduler(
                max_concurrency=run_cfg.effective_max_concurrency,
                default_provider_key=run_cfg.chat_provider_key,
            )
            if self.mode == "live":
                provider: Any = DeepSeekProvider(
                    run_cfg.chat,
                    scheduler=scheduler,
                    provider_key=run_cfg.chat_provider_key,
                    first_chunk_timeout_s=run_cfg.llm_first_chunk_timeout_s,
                    total_timeout_s=run_cfg.llm_total_timeout_s,
                )
            else:
                provider = self.mock_provider or MockReplayProvider()

            registry = self._build_replay_tool_registry(
                run_cfg, memory_engine, tool_result_store, emoji_store, db, provider
            )
            surface_builder = SurfaceBuilder(run_cfg)

            pinned_loader = None
            profile_loader = None
            alias_loader = None
            if memory_engine is not None:
                if hasattr(memory_engine, "list_pinned_facts"):
                    pinned_loader = lambda sk: memory_engine.list_pinned_facts(sk)
                if hasattr(memory_engine, "get_speaker_profiles_fast"):
                    profile_loader = lambda sk, uids: memory_engine.get_speaker_profiles_fast(sk, uids)
                if hasattr(memory_engine, "match_exact_aliases"):
                    alias_loader = lambda sk, batch: memory_engine.match_exact_aliases(sk, batch)

            loop = AgentLoop(
                run_cfg,
                provider,
                registry,
                event_store=event_store,
                surface_builder=surface_builder,
                pinned_facts_loader=pinned_loader,
                profile_loader=profile_loader,
                alias_hit_loader=alias_loader,
                on_trace_persisted=db.save_turn_trace,
            )

            results: list[ScenarioReplayResult] = []
            try:
                for sc in scenarios:
                    res = await self._run_single_scenario(
                        sc,
                        run_cfg=run_cfg,
                        loop=loop,
                        event_store=event_store,
                    )
                    res.participation = score_participation(sc, res)
                    res.target = score_target(sc, res)
                    results.append(res)
            finally:
                if hasattr(provider, "aclose"):
                    await provider.aclose()
                db.close()

        return results

    @staticmethod
    def _build_replay_tool_registry(
        cfg: HarnessConfig,
        memory_engine: Any,
        tool_result_store: Any,
        emoji_store: Any,
        db: Any,
        provider: Any = None,
    ) -> Any:
        try:
            from fish_harness.tools import build_default_tool_registry

            if memory_engine is not None:
                return build_default_tool_registry(
                    config=cfg,
                    db=db,
                    memory_engine=memory_engine,
                    emoji_store=emoji_store,
                    tool_result_store=tool_result_store,
                    provider=provider,
                    media_cache_dir=cfg.media_cache_dir,
                    freeze=True,
                )
        except Exception:
            pass
        return _FallbackReplayToolRegistry()

    async def _run_single_scenario(
        self,
        sc: ReplayScenario,
        *,
        run_cfg: HarnessConfig,
        loop: Any,
        event_store: Any,
    ) -> ScenarioReplayResult:
        from fish_harness.engine.sq_eq import evaluate_pre_gate, pick_highest_priority_reason
        from fish_harness.types import SessionEvent

        skey = sc.session_key

        existing = event_store.list_events(skey)
        if not existing and sc.context_events:
            event_store.append(
                SessionEvent(
                    session_key=skey,
                    kind="inbound_batch",
                    timestamp=sc.context_events[-1].timestamp or time.time(),
                    payload={"events": [ev.model_dump(mode="json") for ev in sc.context_events]},
                )
            )

        group_id = skey.chat_id if skey.is_group else None
        peer_ids = run_cfg.peer_bot_ids_for_group(group_id) if group_id else set()
        all_peer = bool(sc.trigger_batch) and all(
            ev.sender_role == "peer_bot" or ev.sender_id in peer_ids for ev in sc.trigger_batch
        )
        # Project the same trigger hint as the actor; don't leak benchmark
        # categories or expectations into the model's input.
        decisions = [evaluate_pre_gate(ev, run_cfg) for ev in sc.trigger_batch]
        reasons = [d.reason for d in decisions if d.action == "wake"]
        if not reasons:
            return ScenarioReplayResult(
                scenario_id=sc.scenario_id,
                category=sc.category,
                session_key=skey.canonical,
                triggered=False,
                action_taken="passive_peer_buffered" if all_peer else "passive_or_gated",
                legacy_reply_preview=" | ".join(sc.legacy_baseline.legacy_reply_texts[:2]),
                legacy_tools=list(sc.legacy_baseline.legacy_tools),
                invariant_violations=[],
            )

        outcome = await loop.run_turn(
            session_key=skey,
            inbound_batch=[
                ev if d.action == "wake" else ev.model_copy(update={"context_only": True})
                for ev, d in zip(sc.trigger_batch, decisions) if d.action != "ignore"
            ],
            trigger_reason=pick_highest_priority_reason(reasons),
            outbound_enabled=False,
            peer_bot_msg_ids={
                ev.msg_id
                for ev in (*sc.context_events, *sc.trigger_batch)
                if ev.sender_role == "peer_bot" or ev.sender_id in peer_ids
            },
        )
        trace: TurnTrace = outcome.trace if hasattr(outcome, "trace") else outcome
        violations = audit_trace_invariants(trace, scenario=sc, config=run_cfg)
        return ScenarioReplayResult(
            scenario_id=sc.scenario_id,
            category=sc.category,
            session_key=skey.canonical,
            triggered=True,
            action_taken=trace.action_taken or ("error" if trace.error else "unresolved"),
            llm_calls=trace.llm_calls,
            rounds=trace.rounds,
            prompt_tokens=trace.prompt_tokens,
            cached_tokens=trace.cached_tokens,
            completion_tokens=trace.completion_tokens,
            reasoning_tokens=trace.reasoning_tokens,
            ttft_ms=trace.ttft_ms,
            total_ms=trace.total_ms,
            tool_calls=list(trace.tool_calls_log),
            bubbles_emitted=[str(b.get("text") or "") for b in trace.bubbles_emitted],
            quoted_msg_ids=[str(b["quote_msg_id"]) for b in trace.bubbles_emitted if b.get("quote_msg_id")],
            at_user_ids=[str(uid) for b in trace.bubbles_emitted for uid in b.get("at_user_ids") or []],
            reasoning_preview=" / ".join(s[:160] for s in trace.reasoning_steps[:2]),
            legacy_reply_preview=" | ".join(sc.legacy_baseline.legacy_reply_texts[:2]),
            legacy_tools=list(sc.legacy_baseline.legacy_tools),
            invariant_violations=violations,
            error=trace.error,
        )

    def _compute_scorecard(
        self, results: list[ScenarioReplayResult], *, isolated: bool = False
    ) -> ReplayScorecard:
        triggered = [r for r in results if r.triggered]
        passive_skips = len(results) - len(triggered)
        tot_prompt = sum(r.prompt_tokens for r in triggered)
        tot_cached = sum(r.cached_tokens for r in triggered)
        tot_comp = sum(r.completion_tokens for r in triggered)
        tot_reas = sum(r.reasoning_tokens for r in triggered)

        seen_sessions: Counter[str] = Counter()
        warm_prompt = 0
        warm_cached = 0
        for r in triggered:
            seen_sessions[r.session_key] += 1
            if not isolated and seen_sessions[r.session_key] >= 2:
                warm_prompt += r.prompt_tokens
                warm_cached += r.cached_tokens

        ttfts = [r.ttft_ms for r in triggered if r.ttft_ms > 0]
        totals = [r.total_ms for r in triggered if r.total_ms > 0]

        tool_total = sum(len(r.tool_calls) for r in triggered)
        tool_ok = sum(1 for r in triggered for tc in r.tool_calls if not tc.get("is_error"))

        viol_counter: Counter[str] = Counter()
        for r in results:
            for v in r.invariant_violations:
                viol_counter[v.split(":", 1)[0]] += 1

        outcomes: Counter[str] = Counter()
        cat_summary: dict[str, dict[str, Any]] = {}
        for r in results:
            bucket = cat_summary.setdefault(
                r.category,
                {"total": 0, "triggered": 0, "replied": 0, "silent": 0, "errors": 0, "unresolved": 0, "violations": 0},
            )
            bucket["total"] += 1
            if r.triggered:
                bucket["triggered"] += 1
                if r.error:
                    outcome = "errors"
                elif r.bubbles_emitted:
                    outcome = "replied"
                elif r.action_taken == "stay_silent":
                    outcome = "silent"
                else:
                    outcome = "unresolved"
                bucket[outcome] += 1
                outcomes[outcome] += 1
            bucket["violations"] += len(r.invariant_violations)

        return ReplayScorecard(
            mode=self.mode,
            total_scenarios=len(results),
            triggered_turns=len(triggered),
            passive_or_gated_skips=passive_skips,
            replied_turns=outcomes["replied"],
            silent_turns=outcomes["silent"],
            error_turns=outcomes["errors"],
            unresolved_turns=outcomes["unresolved"],
            target_counts=dict(Counter(r.target for r in results if r.target)),
            participation_counts=dict(Counter(r.participation for r in results if r.participation)),
            avg_llm_calls_per_turn=(sum(r.llm_calls for r in triggered) / len(triggered)) if triggered else 0.0,
            avg_rounds_per_turn=(sum(r.rounds for r in triggered) / len(triggered)) if triggered else 0.0,
            total_prompt_tokens=tot_prompt,
            total_cached_tokens=tot_cached,
            total_completion_tokens=tot_comp,
            total_reasoning_tokens=tot_reas,
            kv_cache_hit_ratio=(tot_cached / tot_prompt) if tot_prompt > 0 else 0.0,
            kv_cache_warm_hit_ratio=(warm_cached / warm_prompt) if warm_prompt > 0 else 0.0,
            ttft_p50_ms=_percentile(ttfts, 0.50),
            ttft_p95_ms=_percentile(ttfts, 0.95),
            total_p50_ms=_percentile(totals, 0.50),
            total_p95_ms=_percentile(totals, 0.95),
            tool_calls_total=tool_total,
            tool_calls_succeeded=tool_ok,
            tool_success_rate=(tool_ok / tool_total) if tool_total > 0 else 1.0,
            invariant_violation_counts=dict(viol_counter),
            total_invariant_violations=sum(viol_counter.values()),
            category_summary=cat_summary,
            results=results,
        )


def _cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FishHarness offline MSGPACK replay exporter & runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export", help="Export stratified replay dataset read-only from a MaiBot SQLite DB")
    p_exp.add_argument("--db-path", type=Path, required=True, help="Path to source MaiBot.db")
    p_exp.add_argument("--maibot-dir", type=Path, default=None, help="Optional root directory for resolving media files")
    p_exp.add_argument("--config", type=Path, default=None, help="Optional config.toml path")
    p_exp.add_argument("--per-category", type=int, default=6)
    p_exp.add_argument("--context-window", type=int, default=8)
    p_exp.add_argument("--redact", action="store_true")
    p_exp.add_argument("--output", type=Path, required=True)

    p_run = sub.add_parser("run", help="Run shadow replay (mock or live)")
    p_run.add_argument("--dataset", type=Path, required=True)
    p_run.add_argument("--config", type=Path, default=None, help="Optional config.toml path")
    p_run.add_argument("--mode", choices=["mock", "live"], default="mock")
    p_run.add_argument("--limit", type=int, default=None)
    p_run.add_argument("--maibot-dir", type=Path, default=None, help="Optional MaiBot dir to seed memory before replay")
    p_run.add_argument("--output", type=Path, default=None)

    args = parser.parse_args(argv)
    cfg = HarnessConfig.load(config_path=args.config, outbound_enabled=False)

    if args.cmd == "export":
        ds = export_replay_dataset(
            cfg,
            db_path=args.db_path,
            maibot_root=args.maibot_dir,
            per_category=args.per_category,
            context_window=args.context_window,
            redact=args.redact,
        )
        ds.save(args.output)
        print(json.dumps({"exported": len(ds.scenarios), "categories": ds.category_counts}, ensure_ascii=False))
        return 0

    if args.cmd == "run":
        ds = ReplayDataset.load(args.dataset)
        runner = ShadowReplayRunner(cfg, mode=args.mode, max_concurrency=1)
        scorecard = asyncio.run(runner.run(ds, limit=args.limit, seed_from_maibot_dir=args.maibot_dir))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
        print(scorecard.to_markdown_summary())
        return 0 if scorecard.total_invariant_violations == 0 else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

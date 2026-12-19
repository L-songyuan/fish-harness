"""Shared typed domain models for FishHarness across engine, LLM, OneBot, store, tools, and GUI."""

from __future__ import annotations

import base64
import html
import json
import mimetypes
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator

ChatType = Literal["private", "group"]
SenderRole = Literal["owner", "human", "peer_bot", "self", "system"]
MediaKind = Literal["image", "sticker", "gif_storyboard", "voice", "file", "video"]
SessionEventKind = Literal[
    "inbound_batch",
    "assistant_turn",
    "tool_result",
    "delivery_receipt",
    "compaction_checkpoint",
    "system_note",
]
ReasoningEffort = Literal["off", "none", "low", "high", "max"]
PriorityLane = Literal["foreground", "background"]
ScheduleKind = Literal["once", "daily", "weekly", "interval"]
ScheduledTaskStatus = Literal["pending", "firing", "completed", "cancelled", "expired", "failed"]

_CHINESE_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def format_local_timestamp(ts: float, timezone_offset_hours: float = 8.0) -> str:
    """Format a POSIX timestamp in a fixed UTC offset with Chinese weekday suffix.

    Example: ``2026-12-19 08:00:00 CST (周六)`` for +8.0h, or
    ``2026-12-19 08:00:00 UTC-05:00 (周六)`` for other offsets.
    """
    offset_hours = float(timezone_offset_hours)
    tz = timezone(timedelta(hours=offset_hours))
    dt = datetime.fromtimestamp(float(ts), tz=tz)
    weekday = _CHINESE_WEEKDAYS[dt.weekday()]
    if abs(offset_hours - 8.0) < 1e-6:
        tz_label = "CST"
    else:
        total_mins = int(round(offset_hours * 60.0))
        sign = "+" if total_mins >= 0 else "-"
        hh, mm = divmod(abs(total_mins), 60)
        tz_label = f"UTC{sign}{hh:02d}:{mm:02d}"
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {tz_label} ({weekday})"


_INTERNAL_TAG_NAMES = (
    "event",
    "sender",
    "message",
    "turn_context",
    "pinned_memory",
    "system_note",
    "quote",
    "media",
    "tool_context",
    "scheduled_task_trigger",
)
_INTERNAL_TAG_RE = re.compile(
    r"</?(?:" + "|".join(_INTERNAL_TAG_NAMES) + r")(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)
_FALLBACK_MARKUP_RE = re.compile(
    r"<\s*/?\s*(?:" + "|".join(_INTERNAL_TAG_NAMES) + r"|compaction_summary|think|thinking|analysis|reasoning)(?=[\s/>]|$)",
    re.IGNORECASE,
)


def contains_internal_markup(text: str) -> bool:
    """Recognize context/reasoning markers even if the closing '>' was truncated."""
    return bool(_FALLBACK_MARKUP_RE.search(html.unescape(text)))


def strip_internal_tags(text: str) -> str:
    """Strip leaked internal XML-like metadata tags from outbound text.

    Returns an empty string (fail-closed) when nothing meaningful remains.
    Never replaces empty/tag-only output with placeholder slang.
    Preserves paragraph breaks (``\\n\\n``) and fenced code block indentation.
    """
    if not text:
        return ""
    cleaned = _INTERNAL_TAG_RE.sub("", text)
    out_lines: list[str] = []
    in_fence = False
    for raw_line in cleaned.splitlines():
        fence_marker = raw_line.strip().startswith("```")
        if in_fence or fence_marker:
            out_lines.append(raw_line.rstrip())
            if fence_marker:
                in_fence = not in_fence
            continue
        stripped = re.sub(r"[ \t]{2,}", " ", raw_line).strip()
        if not stripped:
            # Keep at most one blank line between non-empty paragraphs.
            if out_lines and out_lines[-1] != "":
                out_lines.append("")
            continue
        out_lines.append(stripped)
    while out_lines and out_lines[0] == "":
        out_lines.pop(0)
    while out_lines and out_lines[-1] == "":
        out_lines.pop()
    return "\n".join(out_lines)


class SessionKey(BaseModel):
    """Canonical chat session identifier: ``private:<uid>`` or ``group:<gid>``."""

    model_config = ConfigDict(frozen=True)

    chat_type: ChatType
    chat_id: str

    @field_validator("chat_id", mode="before")
    @classmethod
    def _coerce_chat_id(cls, value: Any) -> str:
        s = str(value).strip()
        if not s:
            raise ValueError("chat_id must be non-empty")
        return s

    @property
    def canonical(self) -> str:
        return f"{self.chat_type}:{self.chat_id}"

    @property
    def is_private(self) -> bool:
        return self.chat_type == "private"

    @property
    def is_group(self) -> bool:
        return self.chat_type == "group"

    def __str__(self) -> str:
        return self.canonical

    @classmethod
    def parse(cls, value: str | SessionKey) -> SessionKey:
        if isinstance(value, cls):
            return value
        raw = str(value).strip()
        if ":" not in raw:
            raise ValueError(f"Invalid SessionKey string: {raw!r}")
        chat_type, chat_id = raw.split(":", 1)
        if chat_type not in ("private", "group"):
            raise ValueError(f"Unsupported chat_type in SessionKey: {chat_type!r}")
        return cls(chat_type=chat_type, chat_id=chat_id)


class PeerBotInfo(BaseModel):
    """Host-confirmed peer bot entry for a group."""

    group_id: str
    qq: str
    nickname: str = ""
    owner_qq: str | None = None
    owner_name: str | None = None

    @field_validator("group_id", "qq", mode="before")
    @classmethod
    def _coerce_id(cls, value: Any) -> str:
        return str(value).strip()


class MediaAttachment(BaseModel):
    """Normalized multimodal attachment (photo, sticker, GIF storyboard, voice, file, video)."""

    media_id: str
    kind: MediaKind
    mime_type: str = "application/octet-stream"
    local_path: str | None = None
    data_b64: str | None = None
    animated: bool = False
    frame_count: int = 1
    transcript: str | None = None
    caption: str | None = None
    width: int | None = None
    height: int | None = None
    sha256: str | None = None
    url: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_visual(self) -> bool:
        return self.kind in ("image", "sticker", "gif_storyboard")

    def to_data_url(self) -> str | None:
        if self.data_b64:
            if self.data_b64.startswith("data:"):
                return self.data_b64
            mime = self.mime_type if self.mime_type and self.mime_type != "application/octet-stream" else "image/jpeg"
            return f"data:{mime};base64,{self.data_b64}"
        if self.local_path:
            path = Path(self.local_path)
            try:
                if not path.is_file():
                    return None
                raw = path.read_bytes()
            except OSError:
                return None
            if not raw:
                return None
            mime = self.mime_type
            if not mime or mime == "application/octet-stream":
                guessed, _ = mimetypes.guess_type(str(path))
                mime = guessed or "image/jpeg"
            encoded = base64.b64encode(raw).decode("ascii")
            return f"data:{mime};base64,{encoded}"
        return None


class QuoteInfo(BaseModel):
    """Resolved quoted/replied-to message preview, strictly scoped to a chat route."""

    msg_id: str
    sender_id: str = ""
    sender_name: str = ""
    sender_role: SenderRole = "human"
    text_preview: str = ""
    has_image: bool = False
    has_voice: bool = False
    voice_transcript: str | None = None

    @field_validator("msg_id", "sender_id", mode="before")
    @classmethod
    def _coerce_str(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()


class InboundEvent(BaseModel):
    """Normalized inbound QQ / sandbox message event."""

    event_id: str
    msg_id: str
    session_key: SessionKey
    timestamp: float
    sender_id: str
    sender_name: str = ""
    group_card: str | None = None
    sender_role: SenderRole = "human"
    text: str = ""
    raw_segments: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[MediaAttachment] = Field(default_factory=list)
    mentions_bot: bool = False
    mentioned_ids: list[str] = Field(default_factory=list)
    context_only: bool = False  # Actor-buffered background, never proof for a tool action.
    quote: QuoteInfo | None = None
    is_forward: bool = False
    forward_preview: str | None = None

    @field_validator("session_key", mode="before")
    @classmethod
    def _coerce_session_key(cls, value: Any) -> SessionKey:
        if isinstance(value, SessionKey):
            return value
        if isinstance(value, str):
            return SessionKey.parse(value)
        if isinstance(value, dict):
            return SessionKey(**value)
        raise ValueError(f"Invalid session_key: {value!r}")

    @field_validator("msg_id", "sender_id", mode="before")
    @classmethod
    def _coerce_ids(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @property
    def display_name(self) -> str:
        if self.group_card and self.group_card.strip():
            return self.group_card.strip()
        if self.sender_name and self.sender_name.strip():
            return self.sender_name.strip()
        return self.sender_id

    @property
    def has_visual_media(self) -> bool:
        return any(att.is_visual for att in self.attachments)

    @property
    def has_photo(self) -> bool:
        return any(att.kind == "image" for att in self.attachments)

    @property
    def is_bare_visual(self) -> bool:
        return self.has_visual_media and not self.text.strip()

    @property
    def is_sticker_only(self) -> bool:
        return (
            bool(self.attachments)
            and all(att.kind in ("sticker", "gif_storyboard") for att in self.attachments)
            and not self.text.strip()
        )


class SessionEvent(BaseModel):
    """Append-only event-sourced log record for a session."""

    seq: int = 0
    session_key: SessionKey
    kind: SessionEventKind
    timestamp: float
    payload: dict[str, Any] = Field(default_factory=dict)
    token_estimate: int = 0

    @field_validator("session_key", mode="before")
    @classmethod
    def _coerce_session_key(cls, value: Any) -> SessionKey:
        if isinstance(value, SessionKey):
            return value
        if isinstance(value, str):
            return SessionKey.parse(value)
        if isinstance(value, dict):
            return SessionKey(**value)
        raise ValueError(f"Invalid session_key: {value!r}")


class SurfaceCompaction(BaseModel):
    """SurfaceOp::replace checkpoint replacing raw events [start_seq..end_seq] on the active Surface."""

    compaction_id: str
    session_key: SessionKey
    start_seq: int
    end_seq: int
    summary_text: str
    created_at: float
    token_estimate: int = 0
    source_msg_ids: list[str] = Field(default_factory=list)

    @field_validator("session_key", mode="before")
    @classmethod
    def _coerce_session_key(cls, value: Any) -> SessionKey:
        return SessionKey.parse(value) if isinstance(value, str) else value


class LLMToolCall(BaseModel):
    """Tool invocation emitted by an LLM assistant message."""

    id: str
    name: str
    arguments: str = "{}"

    def parsed_arguments(self) -> dict[str, Any]:
        if not self.arguments or not self.arguments.strip():
            return {}
        try:
            data = json.loads(self.arguments)
            return data if isinstance(data, dict) else {"value": data}
        except json.JSONDecodeError:
            return {"_raw": self.arguments, "_parse_error": True}


class LLMToolSpec(BaseModel):
    """Static tool schema registered on ToolRegistry and passed in `tools=`."""

    name: str
    description: str
    parameters: dict[str, Any]
    read_only: bool = False
    is_terminal: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class LLMMessage(BaseModel):
    """Wire-level chat message supporting multimodal content and DeepSeek reasoning_content."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    reasoning_content: str | None = None
    tool_calls: list[LLMToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class LLMUsage(BaseModel):
    """Token usage metrics returned by the LLM provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_ratio(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return min(1.0, max(0.0, self.cached_tokens / self.prompt_tokens))


class LLMResponse(BaseModel):
    """Parsed completion response from DeepSeekProvider."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    usage: LLMUsage = Field(default_factory=LLMUsage)
    finish_reason: str = ""
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    queue_wait_ms: float = 0.0
    decode_ms: float = 0.0
    retry_count: int = 0
    model: str = ""


class ToolContext(BaseModel):
    """Host-verified per-turn context supplied to every tool execution (unforgeable by LLM)."""

    session_key: SessionKey
    turn_id: str
    inbound_batch: list[InboundEvent] = Field(default_factory=list)
    owner_qq: str
    bot_qq: str
    peer_bot_ids: set[str] = Field(default_factory=set)
    outbound_enabled: bool = False
    trace_id: str = ""
    peer_bot_msg_ids: set[str] = Field(default_factory=set)
    extra: dict[str, Any] = Field(default_factory=dict)
    sender_id: str = ""
    sender_name: str = ""
    sender_role: str = ""
    dry_run: bool = False

    @field_validator("session_key", mode="before")
    @classmethod
    def _coerce_session_key(cls, value: Any) -> SessionKey:
        if isinstance(value, SessionKey):
            return value
        if isinstance(value, str):
            return SessionKey.parse(value)
        if isinstance(value, dict):
            return SessionKey(**value)
        raise ValueError(f"Invalid session_key: {value!r}")

    @field_validator("sender_id", "sender_name", "sender_role", mode="before")
    @classmethod
    def _coerce_sender_fields(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    def model_post_init(self, __context: Any) -> None:
        if not self.sender_id and self.inbound_batch:
            non_ctx = [ev for ev in self.inbound_batch if not ev.context_only]
            candidates = non_ctx if non_ctx else list(self.inbound_batch)
            chosen = candidates[-1]
            if self.session_key.is_group and non_ctx:
                direct_humans = [
                    ev
                    for ev in non_ctx
                    if ev.mentions_bot
                    and ev.sender_role not in ("peer_bot", "self", "system")
                    and ev.sender_id not in self.peer_bot_ids
                ]
                if direct_humans:
                    chosen = direct_humans[-1]
                else:
                    humans = [
                        ev
                        for ev in non_ctx
                        if ev.sender_role not in ("peer_bot", "self", "system")
                        and ev.sender_id not in self.peer_bot_ids
                    ]
                    if humans:
                        chosen = humans[-1]
            self.sender_id = str(chosen.sender_id or "").strip()
            if not self.sender_name:
                self.sender_name = chosen.display_name
            if not self.sender_role:
                self.sender_role = str(chosen.sender_role or "").strip()
        elif self.sender_id and not self.sender_role and self.inbound_batch:
            for ev in reversed(self.inbound_batch):
                if str(ev.sender_id or "").strip() == self.sender_id:
                    self.sender_role = str(ev.sender_role or "").strip()
                    if not self.sender_name:
                        self.sender_name = ev.display_name
                    break

    def is_peer_bot_user(self, user_id: str | None) -> bool:
        if not user_id:
            return False
        return str(user_id).strip() in self.peer_bot_ids

    def is_peer_bot_msg(self, msg_id: str | None) -> bool:
        if not msg_id:
            return False
        mid = str(msg_id).strip()
        if mid in self.peer_bot_msg_ids:
            return True
        for ev in self.inbound_batch:
            if ev.msg_id == mid and (ev.sender_role == "peer_bot" or ev.sender_id in self.peer_bot_ids):
                return True
        return False


class ToolExecutionResult(BaseModel):
    """Result returned by a tool handler."""

    tool_call_id: str
    name: str
    output: str
    is_error: bool = False
    is_terminal: bool = False
    terminal_action: str | None = None
    payload: dict[str, Any] | None = None
    duration_ms: float = 0.0
    image_attachments: list[MediaAttachment] = Field(default_factory=list)


class BubbleSpec(BaseModel):
    """Single outbound chat bubble produced by emit_reply / send_emoji / send_voice."""

    text: str = ""
    quote_msg_id: str | None = None
    at_user_ids: list[str] = Field(default_factory=list)
    emoji_id: str | None = None
    image_path: str | None = None
    voice_bytes: bytes | None = None
    voice_path: str | None = None
    as_forward: bool = False
    forward_title: str | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "quote_msg_id": self.quote_msg_id,
            "at_user_ids": list(self.at_user_ids),
            "emoji_id": self.emoji_id,
            "image_path": self.image_path,
            "has_voice": bool(self.voice_bytes or self.voice_path),
            "as_forward": self.as_forward,
            "forward_title": self.forward_title,
        }


class DeliveryReceipt(BaseModel):
    """Committed outbound delivery outcome for a single bubble or merged forward card."""

    bubble_index: int
    status: Literal["sent", "dry_run", "aborted", "failed", "blocked"]
    msg_id: str | None = None
    text_preview: str = ""
    error: str | None = None
    timestamp: float = 0.0
    mode: Literal["normal", "forward"] = "normal"
    node_count: int = 0


class PinnedFact(BaseModel):
    """Pinned core memory fact (e.g., owner-explicit convention or group alias)."""

    fact_id: str
    session_key: str
    key: str = ""
    content: str
    authority: str = "owner_pinned"
    source_msg_id: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0


class PersonProfileSummary(BaseModel):
    """Compact non-blocking person profile snapshot for tail turn_context injection."""

    user_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    summary: str = ""
    updated_at: float = 0.0


class SchedulerSnapshot(BaseModel):
    """Live telemetry snapshot from ProviderConcurrencyScheduler."""

    provider_key: str
    max_concurrency: int | None = None
    active_fg: int = 0
    active_bg: int = 0
    queued_fg: int = 0
    queued_bg: int = 0
    total_429s: int = 0
    total_requests: int = 0
    cooldown_remaining_s: float = 0.0

    @field_validator("max_concurrency", mode="before")
    @classmethod
    def _normalize_max_concurrency(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("max_concurrency must be an integer or None")
        iv = int(value)
        return iv if iv > 0 else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def limit_enabled(self) -> bool:
        return self.max_concurrency is not None


class TurnTrace(BaseModel):
    """Structured telemetry record for GUI live traces, replay scoring, and SQLite persistence."""

    trace_id: str
    session_key: str
    started_at: float
    ended_at: float = 0.0
    trigger_reason: str = ""
    inbound_msg_ids: list[str] = Field(default_factory=list)
    inbound_summary: list[dict[str, Any]] = Field(default_factory=list)
    model: str = ""
    effort: str = "low"
    rounds: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    reasoning_steps: list[str] = Field(default_factory=list)
    tool_calls_log: list[dict[str, Any]] = Field(default_factory=list)
    action_taken: str = ""
    preemption_reason: str = ""
    conversation_cue_count: int = 0
    fallback_block_reason: Literal["policy", "internal_markup", "incomplete"] | None = None
    bubbles_emitted: list[dict[str, Any]] = Field(default_factory=list)
    bubbles_delivered: list[dict[str, Any]] = Field(default_factory=list)
    shadow_mode: bool = True
    error: str | None = None

    @field_validator("session_key", mode="before")
    @classmethod
    def _coerce_session_key_str(cls, value: Any) -> str:
        if isinstance(value, SessionKey):
            return value.canonical
        return str(value)

    @property
    def cache_hit_ratio(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return min(1.0, max(0.0, self.cached_tokens / self.prompt_tokens))


class ScheduledTask(BaseModel):
    """Persistent scheduled task / proactive reminder scoped to a single chat session."""

    task_id: str
    session_key: SessionKey
    creator_user_id: str
    creator_name: str = ""
    creator_role: SenderRole = "owner"
    title: str
    reminder_text: str
    mention_user_ids: list[str] = Field(default_factory=list)
    schedule_kind: ScheduleKind = "once"
    due_at: float
    timezone_offset_hours: float = 8.0
    recurrence_rule: dict[str, Any] = Field(default_factory=dict)
    status: ScheduledTaskStatus = "pending"
    fire_count: int = 0
    max_fires: int | None = None
    last_fired_at: float | None = None
    last_trace_id: str = ""
    last_error: str = ""
    dry_run_only: bool = False
    created_at: float
    updated_at: float

    @field_validator("session_key", mode="before")
    @classmethod
    def _coerce_session_key(cls, value: Any) -> SessionKey:
        if isinstance(value, SessionKey):
            return value
        if isinstance(value, str):
            return SessionKey.parse(value)
        if isinstance(value, dict):
            return SessionKey(**value)
        raise ValueError(f"Invalid session_key: {value!r}")

    @field_validator("creator_user_id", mode="before")
    @classmethod
    def _coerce_creator_uid(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("mention_user_ids", mode="before")
    @classmethod
    def _coerce_mentions(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            out: list[str] = []
            seen: set[str] = set()
            for item in value:
                s = str(item).strip()
                if s and s not in seen:
                    seen.add(s)
                    out.append(s)
            return out
        s = str(value).strip()
        return [s] if s else []

    def due_at_local_str(self) -> str:
        """Format ``due_at`` in this task's local offset with Chinese weekday."""
        return format_local_timestamp(self.due_at, self.timezone_offset_hours)

    def to_api_dict(self) -> dict[str, Any]:
        """Serialize task cleanly for tool outputs and Web GUI JSON responses."""
        data = self.model_dump()
        data["session_key"] = self.session_key.canonical
        data["due_at_local"] = self.due_at_local_str()
        return data

"""Unified Single-Brain Turn Loop (AgentLoop) with parallel read-only tool dispatch & TraceBus."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol, Sequence, runtime_checkable

from fish_harness.config import HarnessConfig
from fish_harness.engine.surface import (
    SurfaceBuilder,
    estimate_text_tokens,
    format_turn_context,
)
from fish_harness.llm.provider import DeepSeekProvider, LLMProviderError, StreamCancelledError
from fish_harness.types import (
    BubbleSpec,
    InboundEvent,
    LLMToolCall,
    LLMToolSpec,
    MediaAttachment,
    PersonProfileSummary,
    PinnedFact,
    SessionEvent,
    SessionKey,
    SurfaceCompaction,
    ToolContext,
    ToolExecutionResult,
    TurnTrace,
    contains_internal_markup,
    strip_internal_tags,
)

logger = logging.getLogger("fish_harness.engine.loop")


@runtime_checkable
class EventStoreProtocol(Protocol):
    """Minimal append-only session event store interface implemented by store/events.py."""

    def append(self, event: SessionEvent) -> SessionEvent: ...
    def list_events(self, session_key: SessionKey) -> list[SessionEvent]: ...
    def list_compactions(self, session_key: SessionKey) -> list[SurfaceCompaction]: ...


@runtime_checkable
class ToolRegistryProtocol(Protocol):
    """Minimal static tool registry interface implemented by tools/registry.py."""

    def specs(self) -> list[LLMToolSpec]: ...

    async def execute_batch(
        self,
        tool_calls: Sequence[LLMToolCall],
        ctx: ToolContext,
    ) -> list[ToolExecutionResult]: ...


class InMemoryEventStore:
    """Thread/async-safe in-memory EventStore fallback for sandbox & unit testing."""

    def __init__(self) -> None:
        self._events: dict[str, list[SessionEvent]] = {}
        self._compactions: dict[str, list[SurfaceCompaction]] = {}
        self._seq: dict[str, int] = {}

    def append(self, event: SessionEvent) -> SessionEvent:
        key = event.session_key.canonical
        next_seq = self._seq.get(key, 0) + 1
        self._seq[key] = next_seq
        stored = event.model_copy(update={"seq": next_seq})
        self._events.setdefault(key, []).append(stored)
        return stored

    def list_events(self, session_key: SessionKey) -> list[SessionEvent]:
        return list(self._events.get(session_key.canonical, []))

    def add_compaction(self, compaction: SurfaceCompaction) -> None:
        key = compaction.session_key.canonical
        self._compactions.setdefault(key, []).append(compaction)

    def list_compactions(self, session_key: SessionKey) -> list[SurfaceCompaction]:
        return list(self._compactions.get(session_key.canonical, []))


class TraceBus:
    """Async pub/sub telemetry bus feeding GUI SSE `/api/traces/stream` and metrics."""

    def __init__(
        self,
        *,
        max_history: int = 200,
        gui_bus: Any | None = None,
        publish_trace_to_gui: bool = True,
    ) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._traces: deque[TurnTrace] = deque(maxlen=max_history)
        self._gui_bus = gui_bus
        self._publish_trace_to_gui = publish_trace_to_gui

    def subscribe(self, *, maxsize: int = 128) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def publish(self, event_type: str, data: dict[str, Any]) -> None:
        envelope = {
            "type": event_type,
            "timestamp": time.time(),
            "data": data,
        }
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(envelope)
            except asyncio.QueueFull:
                pass
        if self._gui_bus is not None and hasattr(self._gui_bus, "_broadcast"):
            try:
                self._gui_bus._broadcast(event_type, data)
            except Exception:
                pass

    def record_trace(self, trace: TurnTrace) -> None:
        self._traces.append(trace)
        self.publish("turn_completed", trace.model_dump())
        if (
            self._gui_bus is not None
            and self._publish_trace_to_gui
            and hasattr(self._gui_bus, "publish_trace")
        ):
            try:
                self._gui_bus.publish_trace(trace)
            except Exception:
                pass

    def recent_traces(
        self,
        *,
        session_key: str | None = None,
        limit: int = 50,
    ) -> list[TurnTrace]:
        items = list(self._traces)
        if session_key:
            items = [t for t in items if t.session_key == session_key]
        return list(reversed(items[-max(1, limit) :]))


@dataclass
class TurnOutcome:
    """Final result of one AgentLoop turn (delivery happens asynchronously on EQ)."""

    trace: TurnTrace
    bubbles: list[BubbleSpec] = field(default_factory=list)
    action_taken: str = ""
    preempted: bool = False
    inbound_committed: bool = False
    terminal_payload: dict[str, Any] | None = None


_MIME_TO_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
}


def externalize_media_attachment(
    att: MediaAttachment,
    media_cache_dir: Path | None,
) -> tuple[MediaAttachment, MediaAttachment]:
    """Persist inline base64 media to disk and return `(in_memory_att, persisted_att_without_b64)`."""
    if not att.data_b64:
        return att, att

    if att.local_path:
        try:
            if Path(att.local_path).is_file():
                return att, att.model_copy(update={"data_b64": None})
        except OSError:
            pass

    if media_cache_dir is None:
        return att, att

    raw_b64 = att.data_b64.strip()
    mime = att.mime_type or "application/octet-stream"
    if raw_b64.startswith("data:"):
        header, _, payload_part = raw_b64.partition(",")
        if ":" in header:
            mime = header.split(":", 1)[1].split(";", 1)[0].strip() or mime
        raw_b64 = payload_part.strip()

    try:
        raw_bytes = base64.b64decode(raw_b64, validate=False)
    except Exception:
        return att, att
    if not raw_bytes:
        return att, att

    digest = att.sha256 or hashlib.sha256(raw_bytes).hexdigest()
    ext = _MIME_TO_EXT.get(mime.lower(), ".bin")
    try:
        media_cache_dir.mkdir(parents=True, exist_ok=True)
        target = media_cache_dir / f"{digest[:24]}{ext}"
        if not target.exists():
            tmp = media_cache_dir / f".tmp_{digest[:16]}_{uuid.uuid4().hex[:6]}{ext}"
            tmp.write_bytes(raw_bytes)
            tmp.replace(target)
    except OSError:
        return att, att

    in_mem = att.model_copy(update={"local_path": str(target), "sha256": digest, "mime_type": mime})
    persisted = in_mem.model_copy(update={"data_b64": None})
    return in_mem, persisted


def _externalize_inbound_batch(
    batch: Sequence[InboundEvent],
    media_cache_dir: Path | None,
) -> tuple[list[InboundEvent], list[dict[str, Any]]]:
    in_mem_events: list[InboundEvent] = []
    persisted_dicts: list[dict[str, Any]] = []
    for ev in batch:
        if not ev.attachments:
            in_mem_events.append(ev)
            persisted_dicts.append(ev.model_dump())
            continue
        mem_atts: list[MediaAttachment] = []
        persisted_atts: list[MediaAttachment] = []
        for att in ev.attachments:
            m_att, p_att = externalize_media_attachment(att, media_cache_dir)
            mem_atts.append(m_att)
            persisted_atts.append(p_att)
        in_mem_events.append(ev.model_copy(update={"attachments": mem_atts}))
        persisted_dicts.append(ev.model_copy(update={"attachments": persisted_atts}).model_dump())
    return in_mem_events, persisted_dicts


def _collect_recent_media_attachments(
    events: Sequence[SessionEvent],
    *,
    max_batches: int = 25,
) -> list[MediaAttachment]:
    """Scan the last ~25 inbound_batch events for media attachment metadata (newest first, zero disk I/O)."""
    inbound_events = [ev for ev in events if ev.kind == "inbound_batch"]
    recent: list[MediaAttachment] = []
    seen_ids: set[str] = set()
    for se in reversed(inbound_events[-max_batches:]):
        raw_events = se.payload.get("events") or []
        for raw_ev in reversed(raw_events):
            if isinstance(raw_ev, InboundEvent):
                raw_atts = raw_ev.attachments
            elif isinstance(raw_ev, dict):
                raw_atts = raw_ev.get("attachments") or []
            else:
                continue
            for raw_att in reversed(raw_atts):
                try:
                    att = (
                        raw_att
                        if isinstance(raw_att, MediaAttachment)
                        else MediaAttachment.model_validate(raw_att)
                    )
                except Exception:
                    continue
                if att.media_id in seen_ids:
                    continue
                seen_ids.add(att.media_id)
                recent.append(att)
    return recent


def _split_fallback_bubbles(cleaned: str, *, max_bubbles: int = 3) -> list[BubbleSpec]:
    """Split plain-text fallback output on paragraph/newline breaks into 1-3 concise bubbles."""
    if not cleaned:
        return []
    if "```" in cleaned:
        return [BubbleSpec(text=cleaned)]
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    parts = paragraphs if len(paragraphs) > 1 else [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not parts:
        return []
    if len(parts) > max_bubbles:
        joiner = "\n\n" if len(paragraphs) > 1 else "\n"
        parts = [*parts[: max_bubbles - 1], joiner.join(parts[max_bubbles - 1 :])]
    return [BubbleSpec(text=p) for p in parts if p]


def _bubbles_from_terminal_result(
    result: ToolExecutionResult,
    *,
    outbound_enabled: bool = True,
) -> list[BubbleSpec]:
    """Extract normalized BubbleSpec list from a terminal tool result payload."""
    payload = result.payload or {}
    bubbles: list[BubbleSpec] = []

    raw_bubbles = payload.get("bubbles")
    top_as_forward = bool(payload.get("as_forward", False))
    top_forward_title = strip_internal_tags(str(payload.get("forward_title") or "")).strip()[:60] or None
    if isinstance(raw_bubbles, list):
        for item in raw_bubbles:
            if isinstance(item, BubbleSpec):
                spec = item
            elif isinstance(item, dict):
                spec = BubbleSpec(**item)
            else:
                continue
            cleaned_text = strip_internal_tags(spec.text)
            if cleaned_text or spec.emoji_id or spec.image_path or spec.voice_bytes or spec.voice_path:
                bubbles.append(
                    spec.model_copy(
                        update={
                            "text": cleaned_text,
                            "as_forward": bool(spec.as_forward or top_as_forward),
                            "forward_title": spec.forward_title or top_forward_title,
                        }
                    )
                )
        return bubbles

    if result.terminal_action == "send_emoji" and payload.get("emoji_id"):
        bubbles.append(
            BubbleSpec(
                text="",
                emoji_id=str(payload["emoji_id"]),
                quote_msg_id=payload.get("quote_msg_id"),
            )
        )
    elif result.terminal_action == "send_voice":
        cleaned_voice_text = strip_internal_tags(
            str(payload.get("text_preview") or payload.get("text") or "")
        )
        if payload.get("voice_bytes") or payload.get("voice_path"):
            bubbles.append(
                BubbleSpec(
                    text=cleaned_voice_text,
                    voice_bytes=payload.get("voice_bytes"),
                    voice_path=payload.get("voice_path"),
                    quote_msg_id=payload.get("quote_msg_id") or payload.get("reference_msg_id"),
                )
            )
        elif not outbound_enabled or payload.get("dry_run"):
            preview = f"[语音预览] {cleaned_voice_text}" if cleaned_voice_text else "[语音预览]"
            bubbles.append(
                BubbleSpec(
                    text=preview,
                    quote_msg_id=payload.get("quote_msg_id") or payload.get("reference_msg_id"),
                )
            )
    return bubbles


class AgentLoop:
    """Unified Single-Brain Turn Loop running with frozen effort & static tools."""

    def __init__(
        self,
        config: HarnessConfig,
        provider: DeepSeekProvider,
        tool_registry: ToolRegistryProtocol,
        event_store: EventStoreProtocol | None = None,
        *,
        surface_builder: SurfaceBuilder | None = None,
        trace_bus: TraceBus | None = None,
        pinned_facts_loader: Callable[[SessionKey], Awaitable[list[PinnedFact]] | list[PinnedFact]] | None = None,
        profile_loader: Callable[[SessionKey, list[str]], Awaitable[list[PersonProfileSummary]] | list[PersonProfileSummary]] | None = None,
        alias_hit_loader: Callable[[SessionKey, list[InboundEvent]], Awaitable[list[str]] | list[str]] | None = None,
        on_trace_persisted: Callable[[TurnTrace], Awaitable[None] | None] | None = None,
        enrichment_deadline_s: float = 1.5,
    ) -> None:
        self.config = config
        self.provider = provider
        self.tool_registry = tool_registry
        self.event_store: EventStoreProtocol = event_store or InMemoryEventStore()
        self.surface_builder = surface_builder or SurfaceBuilder(config)
        if trace_bus is None:
            self.trace_bus = TraceBus()
        elif hasattr(trace_bus, "publish") and hasattr(trace_bus, "record_trace"):
            self.trace_bus = trace_bus
        elif hasattr(trace_bus, "publish_trace"):
            self.trace_bus = TraceBus(
                gui_bus=trace_bus,
                publish_trace_to_gui=(on_trace_persisted is None),
            )
        else:
            self.trace_bus = TraceBus()
        self._pinned_facts_loader = pinned_facts_loader
        self._profile_loader = profile_loader
        self._alias_hit_loader = alias_hit_loader
        self._on_trace_persisted = on_trace_persisted
        self.enrichment_deadline_s = max(0.1, float(enrichment_deadline_s))
        self._session_image_cutoff: dict[str, int] = {}
        self._session_shown_emoji_ids: dict[str, set[str]] = {}

    async def _maybe_await(self, value: Any) -> Any:
        if asyncio.iscoroutine(value) or isinstance(value, asyncio.Future):
            return await value
        return value

    async def _load_enrichment_bounded(
        self,
        session_key: SessionKey,
        inbound_batch: Sequence[InboundEvent],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> tuple[list[PinnedFact], list[PersonProfileSummary], list[str]]:
        """Load pinned memory, speaker profiles, and exact alias hits under a hard 1.5s deadline."""
        if cancel_event is not None and cancel_event.is_set():
            raise StreamCancelledError("Turn preempted before enrichment")

        pinned: list[PinnedFact] = []
        profiles: list[PersonProfileSummary] = []
        alias_hits: list[str] = []

        speaker_ids = sorted(
            {
                ev.sender_id
                for ev in inbound_batch
                if ev.sender_id and ev.sender_role != "self"
            }
        )

        async def _fetch_pinned() -> None:
            nonlocal pinned
            if self._pinned_facts_loader is not None:
                res = await self._maybe_await(self._pinned_facts_loader(session_key))
                if res:
                    pinned = list(res)

        async def _fetch_profiles() -> None:
            nonlocal profiles
            if self._profile_loader is not None and speaker_ids:
                res = await self._maybe_await(self._profile_loader(session_key, speaker_ids))
                if res:
                    profiles = list(res)

        async def _fetch_aliases() -> None:
            nonlocal alias_hits
            if self._alias_hit_loader is not None and inbound_batch:
                res = await self._maybe_await(self._alias_hit_loader(session_key, list(inbound_batch)))
                if res:
                    alias_hits = list(res)

        tasks = [
            asyncio.create_task(_fetch_pinned()),
            asyncio.create_task(_fetch_profiles()),
            asyncio.create_task(_fetch_aliases()),
        ]
        if cancel_event is None:
            _, pending = await asyncio.wait(tasks, timeout=self.enrichment_deadline_s)
        else:
            cancel_task = asyncio.create_task(cancel_event.wait())
            pending_data: set[asyncio.Task[Any]] = set(tasks)
            deadline = time.monotonic() + self.enrichment_deadline_s
            try:
                while pending_data:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    done, _ = await asyncio.wait(
                        [*pending_data, cancel_task],
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        break
                    if cancel_task in done and cancel_event.is_set():
                        for t in tasks:
                            if not t.done():
                                t.cancel()
                                try:
                                    await t
                                except BaseException:
                                    pass
                            elif not t.cancelled():
                                _ = t.exception()
                        raise StreamCancelledError("Turn preempted during enrichment")
                    pending_data.difference_update(done)
            finally:
                if not cancel_task.done():
                    cancel_task.cancel()
                    try:
                        await cancel_task
                    except BaseException:
                        pass
                pending = {t for t in tasks if not t.done()}

        for p in pending:
            p.cancel()
            try:
                await p
            except BaseException:
                pass
        for done_t in tasks:
            if done_t.done() and not done_t.cancelled():
                _ = done_t.exception()

        return pinned, profiles, alias_hits

    async def _dispatch_tools(
        self,
        tool_calls: Sequence[LLMToolCall],
        ctx: ToolContext,
        specs_by_name: dict[str, LLMToolSpec],
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> list[ToolExecutionResult]:
        """Dispatch read-only tools concurrently via asyncio.gather; side-effect/terminal sequentially."""
        if cancel_event is not None and cancel_event.is_set():
            raise StreamCancelledError("Turn preempted before tool execution")

        async def _run_batch() -> list[ToolExecutionResult]:
            if hasattr(self.tool_registry, "execute_batch"):
                return await self.tool_registry.execute_batch(tool_calls, ctx)

            execute_one = getattr(self.tool_registry, "execute")
            read_indices: list[int] = []
            write_indices: list[int] = []
            for idx, tc in enumerate(tool_calls):
                spec = specs_by_name.get(tc.name)
                if spec and spec.read_only and not spec.is_terminal:
                    read_indices.append(idx)
                else:
                    write_indices.append(idx)

            results: dict[int, ToolExecutionResult] = {}
            if read_indices:
                read_res = await asyncio.gather(
                    *(execute_one(tool_calls[i], ctx) for i in read_indices),
                    return_exceptions=False,
                )
                for idx, r in zip(read_indices, read_res):
                    results[idx] = r

            for idx in write_indices:
                results[idx] = await execute_one(tool_calls[idx], ctx)

            return [results[i] for i in range(len(tool_calls))]

        if cancel_event is None:
            return await _run_batch()

        dispatch_task = asyncio.create_task(_run_batch())
        cancel_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait(
                {dispatch_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and cancel_event.is_set() and dispatch_task not in done:
                dispatch_task.cancel()
                try:
                    await dispatch_task
                except BaseException:
                    pass
                raise StreamCancelledError("Turn preempted during tool execution")
            return dispatch_task.result()
        finally:
            for t in (dispatch_task, cancel_task):
                if not t.done():
                    t.cancel()
                    try:
                        await t
                    except BaseException:
                        pass

    async def run_turn(
        self,
        session_key: SessionKey,
        inbound_batch: Sequence[InboundEvent],
        *,
        trigger_reason: str = "inbound",
        cancel_event: asyncio.Event | None = None,
        outbound_enabled: bool | None = None,
        peer_bot_msg_ids: set[str] | None = None,
        dry_run: bool = False,
        record_inbound_event: bool = True,
        on_inbound_committed: Callable[[], None] | None = None,
        has_pending_human: Callable[[], bool] | None = None,
    ) -> TurnOutcome:
        """Execute a complete single-brain turn and return bubbles for async EQ delivery."""
        started_at = time.time()
        start_mono = time.monotonic()
        turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        effective_outbound = (
            False
            if dry_run
            else (self.config.outbound_enabled if outbound_enabled is None else outbound_enabled)
        )

        peer_ids = (
            self.config.peer_bot_ids_for_group(session_key.chat_id)
            if session_key.is_group
            else set()
        )
        known_peer_msgs = set(peer_bot_msg_ids or ())
        for ev in inbound_batch:
            if ev.sender_role == "peer_bot" or ev.sender_id in peer_ids:
                known_peer_msgs.add(ev.msg_id)
            if ev.quote and (ev.quote.sender_role == "peer_bot" or ev.quote.sender_id in peer_ids):
                known_peer_msgs.add(ev.quote.msg_id)

        trace = TurnTrace(
            trace_id=trace_id,
            session_key=session_key.canonical,
            started_at=started_at,
            trigger_reason=trigger_reason,
            inbound_msg_ids=[ev.msg_id for ev in inbound_batch],
            inbound_summary=[
                {
                    "msg_id": ev.msg_id,
                    "sender_id": ev.sender_id,
                    "sender_name": ev.display_name,
                    "sender_role": ev.sender_role,
                    "text": ev.text[:200],
                    "attachments": len(ev.attachments),
                    "mentions_bot": ev.mentions_bot,
                    "context_only": ev.context_only,
                }
                for ev in inbound_batch
            ],
            model=self.config.active_chat_provider.model,
            effort=self.config.main_reasoning_effort,
            shadow_mode=not effective_outbound,
        )
        self.trace_bus.publish(
            "turn_started",
            {
                "trace_id": trace_id,
                "session_key": session_key.canonical,
                "trigger_reason": trigger_reason,
                "inbound_count": len(inbound_batch),
                "shadow_mode": trace.shadow_mode,
            },
        )
        logger.info(
            "Turn started trace=%s session=%s reason=%s msgs=%d shadow=%s",
            trace_id,
            session_key.canonical,
            trigger_reason,
            len(inbound_batch),
            trace.shadow_mode,
        )

        in_mem_batch, persisted_batch_dicts = _externalize_inbound_batch(
            inbound_batch,
            self.config.media_cache_dir,
        )

        static_tools = list(self.tool_registry.specs())
        specs_by_name = {spec.name: spec for spec in static_tools}
        shown_emoji_ids = self._session_shown_emoji_ids.setdefault(session_key.canonical, set())
        tool_ctx = ToolContext(
            session_key=session_key,
            turn_id=turn_id,
            inbound_batch=[ev for ev in in_mem_batch if not ev.context_only],
            owner_qq=self.config.owner_qq,
            bot_qq=self.config.bot_qq,
            peer_bot_ids=peer_ids,
            outbound_enabled=effective_outbound,
            trace_id=trace_id,
            peer_bot_msg_ids=known_peer_msgs,
            extra={
                "shown_emoji_ids": shown_emoji_ids,
                "recent_media_attachments": [],
            },
        )

        bubbles: list[BubbleSpec] = []
        action_taken = ""
        terminal_payload: dict[str, Any] | None = None
        first_ttft_recorded = False
        inbound_committed = False
        pending_inbound_event: SessionEvent | None = None
        pinned_facts: list[PinnedFact] = []

        def _commit_pending_inbound() -> None:
            nonlocal inbound_committed
            if pending_inbound_event is not None and not inbound_committed:
                self.event_store.append(pending_inbound_event)
                inbound_committed = True
                if on_inbound_committed is not None:
                    try:
                        on_inbound_committed()
                    except Exception:
                        pass

        try:
            pinned_facts, speaker_profiles, alias_hits = await self._load_enrichment_bounded(
                session_key,
                inbound_batch,
                cancel_event=cancel_event,
            )

            if record_inbound_event and persisted_batch_dicts:
                turn_ctx_text = format_turn_context(
                    session_key=session_key,
                    now_ts=started_at,
                    trigger_reason=trigger_reason,
                    profiles=speaker_profiles,
                    exact_alias_hits=alias_hits,
                )
                inbound_payload = {
                    "turn_id": turn_id,
                    "events": persisted_batch_dicts,
                    "turn_context": turn_ctx_text,
                }
                visual_tokens = sum(
                    1200
                    for ev in in_mem_batch
                    for att in ev.attachments
                    if att.is_visual
                )
                pending_inbound_event = SessionEvent(
                    session_key=session_key,
                    kind="inbound_batch",
                    timestamp=started_at,
                    payload=inbound_payload,
                    token_estimate=estimate_text_tokens(turn_ctx_text)
                    + sum(estimate_text_tokens(ev.text) + 12 for ev in in_mem_batch)
                    + visual_tokens,
                )

            base_events = self.event_store.list_events(session_key)
            # Background images are still readable by crop_zoom, even though
            # their messages cannot authorize writes or a new drawing request.
            tool_ctx.extra["recent_media_attachments"] = [
                att for ev in reversed(in_mem_batch) if ev.context_only for att in reversed(ev.attachments)
            ] + _collect_recent_media_attachments(base_events, max_batches=25)
            base_compactions = self.event_store.list_compactions(session_key)
            current_turn_first_seq = (base_events[-1].seq + 1) if base_events else 1
            preview_events = list(base_events)
            if pending_inbound_event is not None:
                preview_events.append(pending_inbound_event.model_copy(update={"seq": current_turn_first_seq}))
            prev_cutoff = self._session_image_cutoff.get(session_key.canonical, 0)
            if prev_cutoff >= current_turn_first_seq:
                prev_cutoff = 0
            turn_image_cutoff = self.surface_builder.compute_image_cutoff_seq(
                preview_events,
                compactions=base_compactions,
                min_cutoff_seq=prev_cutoff,
            )
            self._session_image_cutoff[session_key.canonical] = turn_image_cutoff

            for round_idx in range(1, self.config.max_tool_rounds + 1):
                if cancel_event is not None and cancel_event.is_set():
                    raise StreamCancelledError("Turn preempted before LLM round")
                if round_idx > 1 and has_pending_human and has_pending_human():
                    # The next burst can reuse the completed read-only tool pairs.
                    action_taken = "superseded"
                    break

                events = self.event_store.list_events(session_key)
                if pending_inbound_event is not None and not inbound_committed:
                    next_seq = (events[-1].seq + 1) if events else 1
                    events = [*events, pending_inbound_event.model_copy(update={"seq": next_seq})]
                compactions = self.event_store.list_compactions(session_key)
                messages = self.surface_builder.build(
                    events,
                    compactions=compactions,
                    pinned_facts=pinned_facts,
                    image_cutoff_seq=turn_image_cutoff,
                )

                resp = await self.provider.chat(
                    messages,
                    tools=static_tools,
                    effort=self.config.main_reasoning_effort,
                    max_tokens=self.config.max_tokens_main,
                    lane="foreground",
                    cancel_event=cancel_event,
                )

                trace.rounds = round_idx
                trace.llm_calls += 1
                trace.model = resp.model or trace.model
                trace.prompt_tokens += resp.usage.prompt_tokens
                trace.cached_tokens += resp.usage.cached_tokens
                trace.completion_tokens += resp.usage.completion_tokens
                trace.reasoning_tokens += resp.usage.reasoning_tokens
                if not first_ttft_recorded:
                    trace.ttft_ms = resp.ttft_ms
                    first_ttft_recorded = True
                if resp.reasoning_content:
                    trace.reasoning_steps.append(resp.reasoning_content)

                self.trace_bus.publish(
                    "llm_round_completed",
                    {
                        "trace_id": trace_id,
                        "session_key": session_key.canonical,
                        "round": round_idx,
                        "ttft_ms": resp.ttft_ms,
                        "total_ms": resp.total_ms,
                        "usage": resp.usage.model_dump(),
                        "tool_calls": [tc.name for tc in resp.tool_calls],
                        "has_reasoning": bool(resp.reasoning_content),
                    },
                )

                if cancel_event is not None and cancel_event.is_set():
                    raise StreamCancelledError("Turn preempted after model response")

                if resp.tool_calls:
                    if has_pending_human:
                        specs = [specs_by_name.get(tc.name) for tc in resp.tool_calls]
                        if has_pending_human() and all(
                            spec and spec.is_terminal and spec.name != "stay_silent" for spec in specs
                        ):
                            action_taken = "superseded"
                            break
                        # Once a tool can have side effects, finish this turn normally.
                        if any(spec is None or not spec.read_only for spec in specs):
                            has_pending_human = None
                    tool_results = await self._dispatch_tools(
                        resp.tool_calls,
                        tool_ctx,
                        specs_by_name,
                        cancel_event=cancel_event,
                    )
                    if cancel_event is not None and cancel_event.is_set():
                        raise StreamCancelledError("Turn preempted after tool execution")

                    _commit_pending_inbound()
                    self.event_store.append(
                        SessionEvent(
                            session_key=session_key,
                            kind="assistant_turn",
                            timestamp=time.time(),
                            payload={
                                "turn_id": turn_id,
                                "round": round_idx,
                                "content": resp.content,
                                "reasoning_content": resp.reasoning_content,
                                "tool_calls": [tc.model_dump() for tc in resp.tool_calls],
                            },
                            token_estimate=estimate_text_tokens(resp.reasoning_content)
                            + estimate_text_tokens(resp.content)
                            + 32 * len(resp.tool_calls),
                        )
                    )

                    terminal_hit: ToolExecutionResult | None = None
                    for tc, tr in zip(resp.tool_calls, tool_results):
                        persisted_tool_imgs = [
                            externalize_media_attachment(att, self.config.media_cache_dir)[1].model_dump()
                            for att in tr.image_attachments
                        ]
                        self.event_store.append(
                            SessionEvent(
                                session_key=session_key,
                                kind="tool_result",
                                timestamp=time.time(),
                                payload={
                                    "turn_id": turn_id,
                                    "tool_call_id": tr.tool_call_id,
                                    "name": tr.name,
                                    "output": tr.output,
                                    "is_error": tr.is_error,
                                    "is_terminal": tr.is_terminal,
                                    "terminal_action": tr.terminal_action,
                                    "image_attachments": persisted_tool_imgs,
                                },
                                token_estimate=estimate_text_tokens(tr.output) + 12 + 1200 * len(persisted_tool_imgs),
                            )
                        )
                        trace.tool_calls_log.append(
                            {
                                "round": round_idx,
                                "tool_call_id": tr.tool_call_id,
                                "name": tr.name,
                                "arguments": tc.arguments[:500],
                                "output_preview": tr.output[:500],
                                "is_error": tr.is_error,
                                "is_terminal": tr.is_terminal,
                                "duration_ms": round(tr.duration_ms, 2),
                            }
                        )
                        self.trace_bus.publish(
                            "tool_completed",
                            {
                                "trace_id": trace_id,
                                "name": tr.name,
                                "is_error": tr.is_error,
                                "is_terminal": tr.is_terminal,
                                "duration_ms": tr.duration_ms,
                            },
                        )
                        if tr.is_terminal and not tr.is_error and terminal_hit is None:
                            terminal_hit = tr

                    if terminal_hit is not None:
                        action_taken = terminal_hit.terminal_action or terminal_hit.name
                        terminal_payload = terminal_hit.payload
                        bubbles = _bubbles_from_terminal_result(
                            terminal_hit,
                            outbound_enabled=effective_outbound,
                        )
                        bubbles = self._filter_peer_bot_targets(bubbles, tool_ctx)
                        break

                    continue

                _commit_pending_inbound()
                # No terminal action: content can be a draft mixed with echoed input.
                # Check the raw response, since stripping the tags keeps their body.
                mode = self.config.plain_text_fallback
                cleaned = strip_internal_tags(resp.content)
                if not cleaned:
                    action_taken = "stay_silent_empty"
                    break
                if contains_internal_markup(resp.content):
                    trace.fallback_block_reason = "internal_markup"
                elif (resp.finish_reason or "").strip().lower() not in ("", "stop"):
                    trace.fallback_block_reason = "incomplete"
                elif mode == "off" or (mode == "private" and session_key.is_group):
                    trace.fallback_block_reason = "policy"
                if trace.fallback_block_reason:
                    action_taken = "stay_silent_fallback_blocked"
                elif has_pending_human and has_pending_human():
                    action_taken = "superseded"
                else:
                    self.event_store.append(
                        SessionEvent(
                            session_key=session_key,
                            kind="assistant_turn",
                            timestamp=time.time(),
                            payload={
                                "turn_id": turn_id,
                                "round": round_idx,
                                "content": resp.content,
                                "reasoning_content": resp.reasoning_content,
                                "tool_calls": [],
                            },
                            token_estimate=estimate_text_tokens(resp.reasoning_content)
                            + estimate_text_tokens(resp.content),
                        )
                    )
                    action_taken = "emit_reply_fallback"
                    bubbles = _split_fallback_bubbles(cleaned)
                break
            else:
                action_taken = "max_rounds_stopped"
                bubbles = []

            if action_taken == "superseded":
                # Keep the inbound context but never replay an unexecuted draft as
                # an assistant message or synthesize tool results for it.
                _commit_pending_inbound()
                self.event_store.append(
                    SessionEvent(
                        session_key=session_key,
                        kind="system_note",
                        timestamp=time.time(),
                        payload={"turn_id": turn_id, "text": "上轮旁听时有新消息，尚未发言。请结合后续对话判断是否仍需接话。"},
                        token_estimate=32,
                    )
                )

        except (StreamCancelledError, asyncio.CancelledError):
            trace.action_taken = "preempted"
            trace.ended_at = time.time()
            trace.total_ms = round((time.monotonic() - start_mono) * 1000.0, 2)
            logger.info(
                "Turn preempted trace=%s session=%s rounds=%d inbound_committed=%s total=%.0fms",
                trace_id,
                session_key.canonical,
                trace.rounds,
                inbound_committed,
                trace.total_ms,
            )
            self.trace_bus.record_trace(trace)
            if self._on_trace_persisted is not None:
                try:
                    await self._maybe_await(self._on_trace_persisted(trace))
                except Exception:
                    pass
            return TurnOutcome(
                trace=trace,
                bubbles=[],
                action_taken="preempted",
                preempted=True,
                inbound_committed=inbound_committed,
            )
        except LLMProviderError as exc:
            trace.error = f"{type(exc).__name__}: {exc}"
            trace.action_taken = "error"
            trace.ended_at = time.time()
            trace.total_ms = round((time.monotonic() - start_mono) * 1000.0, 2)
            logger.error(
                "Turn failed trace=%s session=%s total=%.0fms error=%s",
                trace_id,
                session_key.canonical,
                trace.total_ms,
                trace.error,
            )
            # Persist inbound_batch + brief note so user messages are never silently lost on timeout.
            if pending_inbound_event is not None and not inbound_committed:
                _commit_pending_inbound()
                self.event_store.append(
                    SessionEvent(
                        session_key=session_key,
                        kind="system_note",
                        timestamp=time.time(),
                        payload={
                            "turn_id": turn_id,
                            "text": f"上轮模型请求异常({type(exc).__name__})，未能回复上述消息。",
                        },
                        token_estimate=24,
                    )
                )
            self.trace_bus.record_trace(trace)
            if self._on_trace_persisted is not None:
                try:
                    await self._maybe_await(self._on_trace_persisted(trace))
                except Exception:
                    pass
            return TurnOutcome(
                trace=trace,
                bubbles=[],
                action_taken="error",
                preempted=False,
                inbound_committed=inbound_committed,
            )
        except Exception as exc:
            trace.error = f"{type(exc).__name__}: {exc}"
            trace.action_taken = "error"
            trace.ended_at = time.time()
            trace.total_ms = round((time.monotonic() - start_mono) * 1000.0, 2)
            logger.exception(
                "Turn crashed unexpectedly trace=%s session=%s: %s",
                trace_id,
                session_key.canonical,
                trace.error,
            )
            self.trace_bus.record_trace(trace)
            if self._on_trace_persisted is not None:
                try:
                    await self._maybe_await(self._on_trace_persisted(trace))
                except Exception:
                    pass
            raise

        trace.action_taken = action_taken
        trace.bubbles_emitted = [b.to_trace_dict() for b in bubbles]
        trace.ended_at = time.time()
        trace.total_ms = round((time.monotonic() - start_mono) * 1000.0, 2)
        logger.info(
            "Turn finished trace=%s session=%s action=%s rounds=%d ttft=%.0fms total=%.0fms prompt=%d cached=%d",
            trace_id,
            session_key.canonical,
            action_taken,
            trace.rounds,
            trace.ttft_ms,
            trace.total_ms,
            trace.prompt_tokens,
            trace.cached_tokens,
        )

        self.trace_bus.record_trace(trace)
        if self._on_trace_persisted is not None:
            try:
                await self._maybe_await(self._on_trace_persisted(trace))
            except Exception:
                pass

        return TurnOutcome(
            trace=trace,
            bubbles=bubbles,
            action_taken=action_taken,
            preempted=False,
            inbound_committed=inbound_committed,
            terminal_payload=terminal_payload,
        )

    def _filter_peer_bot_targets(
        self,
        bubbles: list[BubbleSpec],
        ctx: ToolContext,
    ) -> list[BubbleSpec]:
        """Host defense-in-depth: strip any @peer_bot or quote of a peer-bot message."""
        sanitized: list[BubbleSpec] = []
        for b in bubbles:
            clean_at = [uid for uid in b.at_user_ids if not ctx.is_peer_bot_user(uid)]
            quote_id = None if ctx.is_peer_bot_msg(b.quote_msg_id) else b.quote_msg_id
            clean_text = strip_internal_tags(b.text)
            if clean_text or b.emoji_id or b.image_path or b.voice_bytes or b.voice_path:
                sanitized.append(
                    b.model_copy(
                        update={
                            "text": clean_text,
                            "at_user_ids": clean_at,
                            "quote_msg_id": quote_id,
                        }
                    )
                )
        return sanitized

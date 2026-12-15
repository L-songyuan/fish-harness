"""Sleep-time idle-window consolidation daemon (0% foreground latency, background lane only)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Awaitable, Callable, Sequence

from pydantic import BaseModel, Field

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import EventStoreProtocol
from fish_harness.engine.surface import CompactionManager, SurfaceBuilder
from fish_harness.llm.provider import DeepSeekProvider
from fish_harness.types import InboundEvent, LLMMessage, SessionEvent, SessionKey, SurfaceCompaction


class ExtractedClaim(BaseModel):
    """Bi-temporal fact claim extracted during idle sleep-time consolidation."""

    scope_type: str = "session"  # "session" | "person"
    fact_key: str
    value_text: str
    subject_uid: str | None = None
    authority: str = "summary_derived"
    confidence: float = 0.75
    valid_from: float | None = None


class ProfileRefreshNote(BaseModel):
    """Incremental person profile refresh produced off the foreground path."""

    user_id: str
    canonical_name: str = ""
    add_aliases: list[str] = Field(default_factory=list)
    summary_delta: str = ""


class ConsolidationPayload(BaseModel):
    """Structured Pydantic output of one sleep-time consolidation LLM pass."""

    episode_title: str = ""
    episode_summary: str = ""
    keywords: list[str] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)
    profile_updates: list[ProfileRefreshNote] = Field(default_factory=list)


class SleepTimeDaemon:
    """Idle-window consolidation & compaction daemon running strictly on the background lane."""

    def __init__(
        self,
        config: HarnessConfig,
        provider: DeepSeekProvider,
        event_store: EventStoreProtocol,
        *,
        compaction_manager: CompactionManager | None = None,
        surface_builder: SurfaceBuilder | None = None,
        session_activity_provider: Callable[[], dict[str, float]] | None = None,
        on_save_consolidation: Callable[[SessionKey, ConsolidationPayload, list[SessionEvent]], Awaitable[None] | None] | None = None,
        on_save_compaction: Callable[[SurfaceCompaction], Awaitable[None] | None] | None = None,
        poll_interval_s: float = 30.0,
    ) -> None:
        self.config = config
        self.provider = provider
        self.event_store = event_store
        self.surface_builder = surface_builder or SurfaceBuilder(config)
        self.compaction_manager = compaction_manager or CompactionManager(config, self.surface_builder)
        self._session_activity_provider = session_activity_provider
        self._on_save_consolidation = on_save_consolidation
        self._on_save_compaction = on_save_compaction
        self.poll_interval_s = max(0.5, float(poll_interval_s))

        self._last_consolidated_seq: dict[str, int] = {}
        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._running = False
        self._last_run_at: float | None = None
        self._runs_completed: int = 0
        self._sessions_consolidated: int = 0
        self._compactions_created: int = 0
        self._last_error: str | None = None

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "idle_threshold_s": self.config.sleep_time_idle_seconds,
            "last_run_at": self._last_run_at,
            "runs_completed": self._runs_completed,
            "sessions_consolidated": self._sessions_consolidated,
            "compactions_created": self._compactions_created,
            "last_error": self._last_error,
            "tracked_sessions": dict(self._last_consolidated_seq),
        }

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop_event.clear()
        self._running = True
        self._task = asyncio.create_task(self._poll_loop())

    async def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except BaseException:
                pass
        self._task = None

    async def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self.poll_interval_s)
                break
            except asyncio.TimeoutError:
                pass
            try:
                await self.run_idle_sweep()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"

    async def run_idle_sweep(self, *, force: bool = False) -> dict[str, Any]:
        """Inspect all known sessions and consolidate any that passed the idle quiet threshold."""
        now = time.time()
        activity_map = self._session_activity_provider() if self._session_activity_provider else {}
        processed: list[str] = []
        compacted: list[str] = []

        for key_str, last_ts in list(activity_map.items()):
            idle_s = now - last_ts
            if not force and idle_s < self.config.sleep_time_idle_seconds:
                continue
            sk = SessionKey.parse(key_str)
            result = await self.consolidate_session(sk)
            if result.get("consolidated"):
                processed.append(key_str)
            if result.get("compacted"):
                compacted.append(key_str)

        self._last_run_at = time.time()
        self._runs_completed += 1
        return {
            "checked_sessions": len(activity_map),
            "consolidated_sessions": processed,
            "compacted_sessions": compacted,
            "ran_at": self._last_run_at,
        }

    async def consolidate_session(
        self,
        session_key: SessionKey | str,
        *,
        force_compaction_check: bool = True,
    ) -> dict[str, Any]:
        """Run one background consolidation + optional compaction pass for a single session."""
        sk = SessionKey.parse(session_key)
        events = self.event_store.list_events(sk)
        compactions = self.event_store.list_compactions(sk)

        consolidated = False
        compacted = False
        payload: ConsolidationPayload | None = None

        last_seq = self._last_consolidated_seq.get(sk.canonical, 0)
        new_events = [e for e in events if e.seq > last_seq and e.kind in ("inbound_batch", "assistant_turn")]

        if new_events:
            transcript = self._render_transcript(new_events)
            if transcript.strip():
                messages = [
                    LLMMessage(
                        role="system",
                        content=(
                            "你是后台记忆整理器（Sleep-Time Consolidation）。请从下面这段近期对话中提取：\n"
                            "1. 一个简短的情节标题和摘要（episode_title, episode_summary, keywords）\n"
                            "2. 可验证的事实主张（claims），每条含 scope_type('session'|'person'), fact_key, value_text, subject_uid, authority('summary_derived'|'direct_user'), confidence(0-1)\n"
                            "3. 活跃说话人的画像增量更新（profile_updates: user_id, canonical_name, add_aliases, summary_delta）\n"
                            "禁止编造未出现的信息，不要把群友玩笑当成确认事实。必须返回严格合法的 JSON 对象。"
                        ),
                    ),
                    LLMMessage(
                        role="user",
                        content=f"会话 {sk.canonical} 近期记录如下，请提取 JSON：\n\n{transcript}",
                    ),
                ]
                resp = await self.provider.chat(
                    messages,
                    effort=self.config.utility_reasoning_effort,
                    max_tokens=self.config.max_tokens_utility,
                    lane="background",
                    response_format={"type": "json_object"},
                )
                payload = self._parse_payload(resp.content)
                if self._on_save_consolidation is not None:
                    res = self._on_save_consolidation(sk, payload, new_events)
                    if asyncio.iscoroutine(res):
                        await res
                self._last_consolidated_seq[sk.canonical] = max(e.seq for e in new_events)
                self._sessions_consolidated += 1
                consolidated = True

        if force_compaction_check and self.compaction_manager.should_compact(events, compactions):
            comp = await self.compaction_manager.compact(
                sk,
                events,
                compactions,
                self.provider,
            )
            if comp is not None:
                if self._on_save_compaction is not None:
                    res = self._on_save_compaction(comp)
                    if asyncio.iscoroutine(res):
                        await res
                elif hasattr(self.event_store, "add_compaction"):
                    getattr(self.event_store, "add_compaction")(comp)
                self._compactions_created += 1
                compacted = True

        return {
            "session_key": sk.canonical,
            "consolidated": consolidated,
            "compacted": compacted,
            "claims_count": len(payload.claims) if payload else 0,
            "profile_updates_count": len(payload.profile_updates) if payload else 0,
            "episode_title": payload.episode_title if payload else "",
        }

    def _render_transcript(self, events: Sequence[SessionEvent]) -> str:
        lines: list[str] = []
        for ev in events:
            if ev.kind == "inbound_batch":
                for raw in ev.payload.get("events") or []:
                    item = raw if isinstance(raw, InboundEvent) else InboundEvent(**raw)
                    if item.text.strip():
                        lines.append(
                            f"[{item.display_name} uid={item.sender_id} role={item.sender_role}]: {item.text.strip()}"
                        )
            elif ev.kind == "assistant_turn":
                content = str(ev.payload.get("content") or "").strip()
                if content:
                    lines.append(f"[{self.config.nickname} role=self]: {content}")
        return "\n".join(lines)[-16000:]

    def _parse_payload(self, raw_content: str) -> ConsolidationPayload:
        text = (raw_content or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:].strip()
        try:
            data = json.loads(text)
            return ConsolidationPayload.model_validate(data)
        except Exception:
            return ConsolidationPayload(episode_summary=text[:600] if text else "")

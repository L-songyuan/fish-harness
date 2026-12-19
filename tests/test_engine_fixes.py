"""Regression tests for FishHarness Phase-2 engine, surface, SQ/EQ, sleep-time & app fixes."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Sequence

import pytest
from PIL import Image

from fish_harness.app import FishHarnessApp
from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop, InMemoryEventStore, StreamCancelledError
from fish_harness.engine.sleep_time import SleepTimeDaemon
from fish_harness.engine.sq_eq import SessionActor
from fish_harness.engine.surface import SurfaceBuilder, estimate_messages_tokens
from fish_harness.llm.provider import LLMProviderError
from fish_harness.store.db import HarnessDB
from fish_harness.store.events import SessionEventStore
from fish_harness.store.memory import MemoryEngine
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    MediaAttachment,
    SessionEvent,
    SessionKey,
    ToolContext,
    ToolExecutionResult,
)

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
PEER_BOT_QQ = "400001"
HUMAN_A = "500001"
HUMAN_B = "500002"


def _make_cfg(tmp_path: Path, **overrides: Any) -> HarnessConfig:
    defaults: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "bot_qq": BOT_QQ,
        "owner_qq": OWNER_QQ,
        "nickname": "FishBot",
        "allowed_group_ids": [GROUP_ID],
        "outbound_enabled": False,
        "debounce_private_seconds": 0.03,
        "debounce_at_bot_seconds": 0.03,
        "debounce_group_seconds": 0.03,
        "debounce_bare_image_seconds": 0.04,
    }
    defaults.update(overrides)
    return HarnessConfig(**defaults)


def _make_jpeg_b64(color: tuple[int, int, int] = (220, 80, 40), size: tuple[int, int] = (64, 64)) -> str:
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_inbound(
    *,
    msg_id: str,
    sender_id: str = HUMAN_A,
    display_name: str = "群友",
    sender_role: str = "human",
    text: str = "你好",
    mentions_bot: bool = False,
    chat_type: str = "group",
    chat_id: str = GROUP_ID,
    attachments: Sequence[MediaAttachment] = (),
    timestamp: float | None = None,
) -> InboundEvent:
    sk = SessionKey(chat_type=chat_type, chat_id=chat_id)  # type: ignore[arg-type]
    return InboundEvent(
        event_id=msg_id,
        msg_id=msg_id,
        session_key=sk,
        sender_id=sender_id,
        display_name=display_name,
        sender_role=sender_role,  # type: ignore[arg-type]
        timestamp=time.time() if timestamp is None else timestamp,
        text=text,
        mentions_bot=mentions_bot,
        attachments=list(attachments),
    )


def _build_registry(cfg: HarnessConfig, *, slow_tool_event: asyncio.Event | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    register_action_tools(reg, config=cfg)

    async def read_note(_args: dict[str, Any], _ctx: ToolContext) -> ToolExecutionResult:
        if slow_tool_event is not None:
            await asyncio.wait_for(slow_tool_event.wait(), timeout=2.0)
        return ToolExecutionResult(tool_call_id="", name="read_note", output="note=ok")

    reg.register(
        LLMToolSpec(
            name="read_note",
            description="Read scratch note",
            parameters={"type": "object", "properties": {}},
            read_only=True,
        ),
        read_note,
    )
    return reg.freeze()


def _count_image_urls(messages: Sequence[LLMMessage]) -> list[str]:
    urls: list[str] = []
    for msg in messages:
        if isinstance(msg.content, list):
            for part in msg.content:
                if part.get("type") == "image_url":
                    urls.append(str(part["image_url"]["url"]))
    return urls


def test_surface_recent_image_turns_keep_pruning_and_token_estimates(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, recent_image_turns_keep=2)
    builder = SurfaceBuilder(cfg)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    store = InMemoryEventStore()

    for turn_idx in range(1, 5):
        img = MediaAttachment(
            media_id=f"img_{turn_idx}",
            kind="image",
            mime_type="image/jpeg",
            data_b64=_make_jpeg_b64((turn_idx * 40, 50, 90)),
        )
        store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=100.0 + turn_idx * 10,
                payload={"events": [_make_inbound(msg_id=f"m{turn_idx}", text=f"图{turn_idx}", attachments=[img]).model_dump()]},
            )
        )
        store.append(
            SessionEvent(
                session_key=sk,
                kind="assistant_turn",
                timestamp=101.0 + turn_idx * 10,
                payload={"content": f"收到图{turn_idx}", "reasoning_content": f"r{turn_idx}"},
            )
        )

    events = store.list_events(sk)
    cutoff = builder.compute_image_cutoff_seq(events)
    assert cutoff > 0

    msgs = builder.build(events)
    urls = _count_image_urls(msgs)
    assert len(urls) == 2

    # Estimate for visual message reflects ~1000+ vision tokens instead of legacy 350.
    img_msgs = [m for m in msgs if isinstance(m.content, list)]
    assert len(img_msgs) == 2
    assert estimate_messages_tokens([img_msgs[-1]]) >= 1000

    # Multi-image newest turn is never pruned below itself even when > image_budget.
    store2 = InMemoryEventStore()
    img_old = MediaAttachment(media_id="old", kind="image", mime_type="image/jpeg", data_b64=_make_jpeg_b64((10, 10, 10)))
    store2.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=10.0,
            payload={"events": [_make_inbound(msg_id="old_m", text="旧图", attachments=[img_old]).model_dump()]},
        )
    )
    burst_imgs = [
        MediaAttachment(media_id=f"new_{i}", kind="image", mime_type="image/jpeg", data_b64=_make_jpeg_b64((i * 50, 20, 20)))
        for i in range(4)
    ]
    store2.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=20.0,
            payload={"events": [_make_inbound(msg_id="new_m", text="四连图", attachments=burst_imgs).model_dump()]},
        )
    )
    burst_events = store2.list_events(sk)
    burst_msgs = builder.build(burst_events)
    assert len(_count_image_urls(burst_msgs)) == 4


@pytest.mark.asyncio
async def test_sq_eq_trigger_priority_preserves_at_bot_over_trailing_ambient(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, debounce_at_bot_seconds=0.06, debounce_group_seconds=0.06)
    seen_reasons: list[str] = []

    class CapturingLoop(AgentLoop):
        async def run_turn(self, session_key: SessionKey, inbound_batch: Sequence[InboundEvent], **kwargs: Any) -> Any:
            seen_reasons.append(str(kwargs.get("trigger_reason") or ""))
            return await super().run_turn(session_key, inbound_batch, **kwargs)

    class OkProvider:
        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "在呢"}]}),
                    )
                ]
            )

    store = InMemoryEventStore()
    loop = CapturingLoop(cfg, OkProvider(), _build_registry(cfg), event_store=store)  # type: ignore[arg-type]
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    actor = SessionActor(sk, cfg, loop)
    try:
        actor.enqueue(_make_inbound(msg_id="m_at", sender_id=HUMAN_A, text="@FishBot 帮我看下", mentions_bot=True))
        actor.enqueue(_make_inbound(msg_id="m_amb", sender_id=HUMAN_B, text="哈哈确实", mentions_bot=False))
        await actor.wait_idle(timeout=2.0)
    finally:
        await actor.close()

    assert seen_reasons == ["at_bot"]
    assert actor._debounce_handle is None


@pytest.mark.asyncio
async def test_sq_eq_post_commit_and_grace_window_prevent_preemption_storm(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, debounce_group_seconds=0.03)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    # Part A: After Round 1 commits inbound_batch and Round 2 tool runs slowly, follow-up must NOT preempt or duplicate m1.
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    reg = ToolRegistry()
    register_action_tools(reg, config=cfg)
    tool_call_count = 0

    async def slow_read(_args: dict[str, Any], _ctx: ToolContext) -> ToolExecutionResult:
        nonlocal tool_call_count
        tool_call_count += 1
        if tool_call_count == 2:
            tool_started.set()
            await asyncio.wait_for(release_tool.wait(), timeout=2.0)
        return ToolExecutionResult(tool_call_id="", name="read_note", output="ok")

    reg.register(
        LLMToolSpec(
            name="read_note",
            description="Slow read tool",
            parameters={"type": "object", "properties": {}},
            read_only=True,
        ),
        slow_read,
    )
    reg.freeze()

    class TwoRoundProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls in (1, 2):
                return LLMResponse(tool_calls=[LLMToolCall(id=f"t{self.calls}", name="read_note", arguments="{}")])
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id=f"rep_{self.calls}",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": f"回复{self.calls}"}]}),
                    )
                ]
            )

    store = InMemoryEventStore()
    loop = AgentLoop(cfg, TwoRoundProvider(), reg, event_store=store)  # type: ignore[arg-type]
    actor = SessionActor(sk, cfg, loop, preempt_grace_window_s=8.0)
    try:
        actor.enqueue(_make_inbound(msg_id="m1", sender_id=HUMAN_A, text="@FishBot 第一句", mentions_bot=True))
        await asyncio.wait_for(tool_started.wait(), timeout=2.0)
        actor.enqueue(_make_inbound(msg_id="m2", sender_id=HUMAN_A, text="补充一句", mentions_bot=False))
        assert actor._active_cancel_event is not None
        assert actor._active_cancel_event.is_set() is False
        release_tool.set()
        await actor.wait_idle(timeout=3.0)
    finally:
        await actor.close()

    inbound_ids = [
        ev["msg_id"]
        for se in store.list_events(sk)
        if se.kind == "inbound_batch"
        for ev in se.payload.get("events", [])
    ]
    assert inbound_ids == ["m1", "m2"]

    # Part B: Pre-commit follow-up arriving AFTER preempt_grace_window_s must NOT preempt Turn 1.
    call1_started = asyncio.Event()
    release_call1 = asyncio.Event()
    saw_cancel_in_call1: list[bool] = []

    class SlowRound1Provider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages: Sequence[LLMMessage], *, cancel_event: asyncio.Event | None = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                call1_started.set()
                await asyncio.wait_for(release_call1.wait(), timeout=2.0)
                saw_cancel_in_call1.append(bool(cancel_event and cancel_event.is_set()))
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id=f"c{self.calls}",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": f"第{self.calls}轮"}]}),
                    )
                ]
            )

    store2 = InMemoryEventStore()
    loop2 = AgentLoop(cfg, SlowRound1Provider(), _build_registry(cfg), event_store=store2)  # type: ignore[arg-type]
    actor2 = SessionActor(sk, cfg, loop2, preempt_grace_window_s=0.04)
    try:
        actor2.enqueue(_make_inbound(msg_id="g1", sender_id=HUMAN_A, text="@FishBot 等一下", mentions_bot=True))
        await asyncio.wait_for(call1_started.wait(), timeout=2.0)
        await asyncio.sleep(0.08)
        actor2.enqueue(_make_inbound(msg_id="g2", sender_id=HUMAN_A, text="超时后的追问", mentions_bot=True))
        release_call1.set()
        await actor2.wait_idle(timeout=3.0)
    finally:
        await actor2.close()

    assert saw_cancel_in_call1 == [False]
    g_ids = [
        ev["msg_id"]
        for se in store2.list_events(sk)
        if se.kind == "inbound_batch"
        for ev in se.payload.get("events", [])
    ]
    assert g_ids == ["g1", "g2"]


@pytest.mark.asyncio
async def test_sq_eq_pre_commit_preemption_restores_passive_buffer_and_refunds_ambient(tmp_path: Path) -> None:
    cfg = _make_cfg(
        tmp_path,
        ambient_rate_max_turns=2,
        ambient_rate_window_seconds=60.0,
        ambient_post_reply_cooldown_s=0.0,
        group_talk_value=1.0,
        debounce_group_seconds=0.04,
    )
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    first_started = asyncio.Event()
    calls_batches: list[list[str]] = []

    class PreemptOnceProvider:
        async def chat(
            self,
            messages: Sequence[LLMMessage],
            *,
            cancel_event: asyncio.Event | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            calls_batches.append([str(m.content) for m in messages if m.role == "user"])
            if len(calls_batches) == 1:
                first_started.set()
                assert cancel_event is not None
                await asyncio.wait_for(cancel_event.wait(), timeout=2.0)
                raise StreamCancelledError("preempted")
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c_ok",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "合并看懂啦"}]}),
                    )
                ]
            )

    store = InMemoryEventStore()
    loop = AgentLoop(cfg, PreemptOnceProvider(), _build_registry(cfg), event_store=store)  # type: ignore[arg-type]
    actor = SessionActor(sk, cfg, loop, preempt_grace_window_s=8.0)
    try:
        # Passive peer-bot message + ambient human trigger
        d_peer = actor.enqueue(
            _make_inbound(msg_id="peer_1", sender_id=PEER_BOT_QQ, display_name="PeerBot", sender_role="peer_bot", text="bot旁白")
        )
        assert d_peer.action == "passive_buffer"
        d_h1 = actor.enqueue(_make_inbound(msg_id="h1", sender_id=HUMAN_A, text="第一条闲聊"))
        assert d_h1.action == "wake"

        await asyncio.wait_for(first_started.wait(), timeout=2.0)
        d_h2 = actor.enqueue(_make_inbound(msg_id="h2", sender_id=HUMAN_A, text="补充第二条"))
        assert d_h2.action == "wake"
        await actor.wait_idle(timeout=3.0)

        # Ambient budget was refunded on preemption and charged exactly once for Turn 2.
        assert len(actor._ambient_turn_times) == 1
        d_h3 = actor.enqueue(_make_inbound(msg_id="h3", sender_id=HUMAN_B, text="第三条使用剩余额度"))
        assert d_h3.action == "wake"
        await actor.wait_idle(timeout=3.0)
        assert len(actor._ambient_turn_times) == 2

        d_h4 = actor.enqueue(_make_inbound(msg_id="h4", sender_id=HUMAN_B, text="第四条应被限流"))
        assert d_h4.action == "passive_buffer"
        assert d_h4.reason == "ambient_rate_limited"
    finally:
        await actor.close()

    batches = [
        [ev["msg_id"] for ev in se.payload.get("events", [])]
        for se in store.list_events(sk)
        if se.kind == "inbound_batch"
    ]
    assert batches == [["peer_1", "h1", "h2"], ["h3"]]


@pytest.mark.asyncio
async def test_agent_loop_error_persistence_silent_empty_and_app_trace_bus(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _make_cfg(tmp_path)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    class FailingProvider:
        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            raise LLMProviderError("SSE idle timeout after 120.0s")

    class _SpyGuiBus:
        def __init__(self) -> None:
            self.traces: list[Any] = []
            self.broadcasts: list[tuple[str, dict[str, Any]]] = []

        def publish_trace(self, trace: Any) -> None:
            self.traces.append(trace)

        def _broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
            self.broadcasts.append((event_type, payload))

    gui_bus = _SpyGuiBus()
    store = InMemoryEventStore()
    loop = AgentLoop(cfg, FailingProvider(), _build_registry(cfg), event_store=store, trace_bus=gui_bus)  # type: ignore[arg-type]

    with caplog.at_level(logging.ERROR, logger="fish_harness.engine.loop"):
        outcome = await loop.run_turn(
            sk,
            [_make_inbound(msg_id="err_m1", text="@FishBot 超时复现", mentions_bot=True)],
            trigger_reason="at_bot",
        )

    assert outcome.action_taken == "error"
    assert outcome.inbound_committed is True
    assert any("SSE idle timeout after 120.0s" in rec.message for rec in caplog.records)
    events = store.list_events(sk)
    assert [e.kind for e in events] == ["inbound_batch", "system_note"]
    assert "LLMProviderError" in str(events[1].payload.get("text") or "")
    assert len(gui_bus.traces) == 1
    assert gui_bus.traces[0].action_taken == "error"
    assert any(ev_type == "turn_completed" for ev_type, _ in gui_bus.broadcasts)

    # Empty response without tool calls -> stay_silent_empty MUST NOT pollute session_events with empty assistant_turn.
    class EmptyProvider:
        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            return LLMResponse(content="", reasoning_content="thinking only", tool_calls=[])

    store_empty = InMemoryEventStore()
    loop_empty = AgentLoop(cfg, EmptyProvider(), _build_registry(cfg), event_store=store_empty)  # type: ignore[arg-type]
    empty_outcome = await loop_empty.run_turn(
        sk,
        [_make_inbound(msg_id="empty_m1", text="在吗", mentions_bot=True)],
        trigger_reason="at_bot",
    )
    assert empty_outcome.action_taken == "stay_silent_empty"
    assert [e.kind for e in store_empty.list_events(sk)] == ["inbound_batch"]

    # FishHarnessApp wires trace_bus=self.trace_bus into AgentLoop.
    app = FishHarnessApp(cfg, enable_onebot=False)
    try:
        assert app.agent_loop.trace_bus._gui_bus is app.trace_bus
    finally:
        app.db.close()


@pytest.mark.asyncio
async def test_sleep_time_skips_global_survives_session_error_and_persists_seq(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, sleep_time_idle_seconds=0.0)
    db = HarnessDB(tmp_path / "data" / "harness.db")
    try:
        store = SessionEventStore(db)
        mem = MemoryEngine(db)
        sk_fail = SessionKey(chat_type="private", chat_id=OWNER_QQ)
        sk_ok = SessionKey(chat_type="group", chat_id=GROUP_ID)

        store.append(
            SessionEvent(
                session_key=sk_fail,
                kind="inbound_batch",
                timestamp=100.0,
                payload={"events": [_make_inbound(msg_id="p1", chat_type="private", chat_id=OWNER_QQ, text="私聊问题").model_dump()]},
            )
        )
        store.append(
            SessionEvent(
                session_key=sk_ok,
                kind="inbound_batch",
                timestamp=200.0,
                payload={"events": [_make_inbound(msg_id="g1", text="群聊讨论咖啡").model_dump()]},
            )
        )
        store.append(
            SessionEvent(
                session_key=sk_ok,
                kind="assistant_turn",
                timestamp=205.0,
                payload={"content": "我也喜欢手冲"},
            )
        )

        llm_calls: list[str] = []

        class SelectiveProvider:
            async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
                prompt = str(messages[-1].content)
                llm_calls.append(prompt)
                if f"private:{OWNER_QQ}" in prompt:
                    raise RuntimeError("transient single-session failure")
                return LLMResponse(
                    content=json.dumps(
                        {
                            "episode_title": "讨论咖啡",
                            "episode_summary": "聊了手冲咖啡。",
                            "keywords": ["咖啡"],
                            "claims": [],
                            "profile_updates": [],
                        },
                        ensure_ascii=False,
                    )
                )

        saved: list[str] = []

        def on_save(sk: SessionKey, payload: Any, events: list[SessionEvent]) -> None:
            saved.append(sk.canonical)
            mem.add_episode(
                title=payload.episode_title or "summary",
                summary=payload.episode_summary or "summary",
                session_key=sk.canonical,
                event_time_start=min(e.timestamp for e in events),
                event_time_end=max(e.timestamp for e in events),
                keywords=list(payload.keywords),
                source="sleep_time",
            )

        daemon1 = SleepTimeDaemon(
            cfg,
            SelectiveProvider(),  # type: ignore[arg-type]
            store,
            session_activity_provider=lambda: {
                "global": 0.0,
                sk_fail.canonical: 0.0,
                sk_ok.canonical: 0.0,
            },
            on_save_consolidation=on_save,
        )
        sweep = await daemon1.run_idle_sweep(force=True)
        assert sweep["checked_sessions"] == 2
        assert sweep["consolidated_sessions"] == [sk_ok.canonical]
        assert saved == [sk_ok.canonical]
        assert daemon1.status()["last_error"] is not None
        state_file = tmp_path / "data" / "sleep_time_state.json"
        assert state_file.exists()

        # Restarted daemon loads sidecar seq state and skips already-consolidated events.
        llm_calls.clear()
        daemon2 = SleepTimeDaemon(cfg, SelectiveProvider(), store)  # type: ignore[arg-type]
        res2 = await daemon2.consolidate_session(sk_ok)
        assert res2["consolidated"] is False
        assert llm_calls == []

        # Missing sidecar state falls back to saved sleep_time episodes' event_time_end.
        state_file.unlink()
        daemon3 = SleepTimeDaemon(cfg, SelectiveProvider(), store)  # type: ignore[arg-type]
        res3 = await daemon3.consolidate_session(sk_ok)
        assert res3["consolidated"] is False
        assert llm_calls == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_enrichment_with_cancel_event_returns_immediately_without_dead_sleep(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    class DummyProvider:
        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            return LLMResponse(content="ok")

    async def fast_pinned(_sk: SessionKey) -> list[Any]:
        await asyncio.sleep(0.002)
        return []

    async def fast_profiles(_sk: SessionKey, _uids: list[str]) -> list[Any]:
        await asyncio.sleep(0.002)
        return []

    async def fast_aliases(_sk: SessionKey, _batch: list[InboundEvent]) -> list[str]:
        await asyncio.sleep(0.002)
        return ["命中别称"]

    loop = AgentLoop(
        cfg,
        DummyProvider(),  # type: ignore[arg-type]
        _build_registry(cfg),
        event_store=InMemoryEventStore(),
        pinned_facts_loader=fast_pinned,
        profile_loader=fast_profiles,
        alias_hit_loader=fast_aliases,
        enrichment_deadline_s=1.5,
    )
    cancel_ev = asyncio.Event()
    t0 = time.monotonic()
    pinned, profiles, aliases = await loop._load_enrichment_bounded(
        sk,
        [_make_inbound(msg_id="fast_1", text="测试")],
        cancel_event=cancel_ev,
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 0.15, f"Enrichment dead-slept for {elapsed:.3f}s instead of returning immediately!"
    assert pinned == []
    assert profiles == []
    assert aliases == ["命中别称"]

    # Also verify cancellation during slow enrichment still preempts promptly!
    slow_started = asyncio.Event()

    async def slow_pinned(_sk: SessionKey) -> list[Any]:
        slow_started.set()
        await asyncio.sleep(5.0)
        return []

    loop_slow = AgentLoop(
        cfg,
        DummyProvider(),  # type: ignore[arg-type]
        _build_registry(cfg),
        event_store=InMemoryEventStore(),
        pinned_facts_loader=slow_pinned,
        enrichment_deadline_s=1.5,
    )
    cancel_ev2 = asyncio.Event()

    async def _trigger_cancel() -> None:
        await asyncio.wait_for(slow_started.wait(), timeout=1.0)
        cancel_ev2.set()

    canceller = asyncio.create_task(_trigger_cancel())
    t1 = time.monotonic()
    with pytest.raises(StreamCancelledError):
        await loop_slow._load_enrichment_bounded(
            sk,
            [_make_inbound(msg_id="slow_1", text="测试取消")],
            cancel_event=cancel_ev2,
        )
    await canceller
    assert (time.monotonic() - t1) < 0.3


@pytest.mark.asyncio
async def test_emoji_id_contract_rejects_chinese_and_unshown_hex_and_persists_across_turns(
    tmp_path: Path,
) -> None:
    from fish_harness.store.emoji_store import EmojiStore
    from fish_harness.tools.builtin_media import register_media_tools

    def _make_png_bytes(rgb: tuple[int, int, int]) -> bytes:
        img = Image.new("RGB", (32, 32), rgb)
        buf = BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    cfg = _make_cfg(tmp_path, outbound_enabled=True)
    db = HarnessDB(tmp_path / "data" / "emoji_contract.db")
    try:
        emoji_store = EmojiStore(db, tmp_path / "data" / "emoji")
        e_cat = emoji_store.ingest(
            _make_png_bytes((240, 120, 40)),
            description="轻松 猫猫 抱头 打滚",
            tags=["猫猫", "轻松", "打滚"],
            is_registered=True,
        ).emoji
        e_dog = emoji_store.ingest(
            _make_png_bytes((40, 160, 240)),
            description="柴犬 点赞 开心",
            tags=["柴犬", "点赞"],
            is_registered=True,
        ).emoji

        reg = ToolRegistry()
        register_action_tools(reg, config=cfg, emoji_store=emoji_store)
        register_media_tools(reg, config=cfg, db=db, emoji_store=emoji_store)
        reg.freeze()

        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        shared_shown: set[str] = set()
        ctx = ToolContext(
            session_key=sk,
            turn_id="t_em_1",
            owner_qq=cfg.owner_qq,
            bot_qq=cfg.bot_qq,
            outbound_enabled=True,
            extra={"shown_emoji_ids": shared_shown},
        )

        # 1) Chinese/hallucinated ID rejected immediately with suggested_candidates!
        res_bad_fmt = await reg.execute(
            LLMToolCall(id="c_bad_fmt", name="send_emoji", arguments='{"emoji_id":"轻松猫猫抱头打滚"}'),
            ctx,
        )
        assert res_bad_fmt.is_error is True
        bad_fmt_payload = json.loads(res_bad_fmt.output)
        assert bad_fmt_payload["error"] == "invalid_emoji_id_format"
        assert "show_emoji_list" in bad_fmt_payload["message"]
        cands = bad_fmt_payload.get("suggested_candidates") or []
        assert len(cands) >= 1
        assert any(c["emoji_id"] == e_cat["emoji_id"][:8] for c in cands)

        # 2) show_emoji_list(query="猫猫") populates shown_emoji_ids with ONLY e_cat and emits valid_emoji_ids + contract!
        res_list = await reg.execute(
            LLMToolCall(id="c_list", name="show_emoji_list", arguments='{"query":"猫猫"}'),
            ctx,
        )
        assert res_list.is_error is False
        list_payload = json.loads(res_list.output)
        assert list_payload["valid_emoji_ids"] == [e_cat["emoji_id"][:8]]
        assert "valid_emoji_ids" in list_payload["contract"]
        assert e_cat["emoji_id"] in shared_shown
        assert e_cat["emoji_id"][:8] in shared_shown
        assert e_dog["emoji_id"][:8] not in shared_shown

        # 3) Unshown hex ID (e_dog) rejected with emoji_id_not_in_shown_list listing valid_emoji_ids!
        res_unshown = await reg.execute(
            LLMToolCall(id="c_unshown", name="send_emoji", arguments=json.dumps({"emoji_id": e_dog["emoji_id"][:8]})),
            ctx,
        )
        assert res_unshown.is_error is True
        unshown_payload = json.loads(res_unshown.output)
        assert unshown_payload["error"] == "emoji_id_not_in_shown_list"
        assert e_cat["emoji_id"][:8] in unshown_payload["valid_emoji_ids"]

        # 4) Picking a shown short_id succeeds!
        res_ok = await reg.execute(
            LLMToolCall(id="c_ok", name="send_emoji", arguments=json.dumps({"emoji_id": e_cat["emoji_id"][:8]})),
            ctx,
        )
        assert res_ok.is_error is False
        assert res_ok.is_terminal is True
        assert res_ok.payload["emoji_id"] == e_cat["emoji_id"]

        # 5) Multi-turn AgentLoop persists shown_emoji_ids across turns for the same session!
        class TwoTurnEmojiProvider:
            def __init__(self) -> None:
                self.step = 0

            async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
                self.step += 1
                if self.step == 1:
                    return LLMResponse(
                        tool_calls=[LLMToolCall(id="s1", name="show_emoji_list", arguments='{"query":"猫猫"}')]
                    )
                if self.step == 2:
                    return LLMResponse(
                        tool_calls=[
                            LLMToolCall(
                                id="s2",
                                name="emit_reply",
                                arguments=json.dumps({"bubbles": [{"text": "看好了"}]}, ensure_ascii=False),
                            )
                        ]
                    )
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="s3",
                            name="send_emoji",
                            arguments=json.dumps({"emoji_id": e_cat["emoji_id"][:8]}),
                        )
                    ]
                )

        loop = AgentLoop(cfg, TwoTurnEmojiProvider(), reg, event_store=InMemoryEventStore())  # type: ignore[arg-type]
        o1 = await loop.run_turn(sk, [_make_inbound(msg_id="em_t1", text="看表情")], trigger_reason="at_bot")
        assert o1.action_taken == "emit_reply"
        assert e_cat["emoji_id"][:8] in loop._session_shown_emoji_ids[sk.canonical]

        o2 = await loop.run_turn(sk, [_make_inbound(msg_id="em_t2", text="发刚才那个")], trigger_reason="at_bot")
        assert o2.action_taken == "send_emoji"
        assert len(o2.bubbles) == 1
        assert o2.bubbles[0].emoji_id == e_cat["emoji_id"]
    finally:
        db.close()


@pytest.mark.asyncio
async def test_ambient_stay_silent_refunds_speaking_budget_and_default_limit_is_6(tmp_path: Path) -> None:
    default_cfg = _make_cfg(tmp_path)
    assert default_cfg.ambient_rate_max_turns == 6

    cfg = _make_cfg(
        tmp_path,
        ambient_rate_max_turns=1,
        ambient_rate_window_seconds=60.0,
        group_talk_value=1.0,
        debounce_group_seconds=0.02,
    )
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    class SilentThenSpeakProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="st_1",
                            name="stay_silent",
                            arguments=json.dumps({"reason": "群友闲聊无需插话"}, ensure_ascii=False),
                        )
                    ]
                )
            if self.calls == 2:
                # Empty output -> stay_silent_empty should ALSO refund ambient budget!
                return LLMResponse(content="", reasoning_content="skip", tool_calls=[])
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="sp_1",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "这句我来接！"}]}, ensure_ascii=False),
                    )
                ]
            )

    provider = SilentThenSpeakProvider()
    loop = AgentLoop(cfg, provider, _build_registry(cfg), event_store=InMemoryEventStore())  # type: ignore[arg-type]
    actor = SessionActor(sk, cfg, loop)
    try:
        # Turn 1: ambient -> stay_silent -> refunded (budget stays 0/1)
        d1 = actor.enqueue(_make_inbound(msg_id="amb_s1", sender_id="u1", text="今晚吃啥"))
        assert d1.action == "wake" and d1.reason == "ambient_human_group"
        await actor.wait_idle(timeout=2.0)
        assert len(actor._ambient_turn_times) == 0

        # Turn 2: ambient -> stay_silent_empty -> refunded (budget stays 0/1)
        d2 = actor.enqueue(_make_inbound(msg_id="amb_s2", sender_id="u2", text="黄焖鸡吧"))
        assert d2.action == "wake" and d2.reason == "ambient_human_group"
        await actor.wait_idle(timeout=2.0)
        assert len(actor._ambient_turn_times) == 0

        # Turn 3: ambient -> actually speaks -> consumes budget (1/1)
        d3 = actor.enqueue(_make_inbound(msg_id="amb_s3", sender_id="u3", text="这题太难了"))
        assert d3.action == "wake" and d3.reason == "ambient_human_group"
        await actor.wait_idle(timeout=2.0)
        assert len(actor._ambient_turn_times) == 1

        # Turn 4: ambient now hits budget 1/1 -> ambient_rate_limited!
        d4 = actor.enqueue(_make_inbound(msg_id="amb_s4", sender_id="u4", text="再聊一句"))
        assert d4.action == "passive_buffer" and d4.reason == "ambient_rate_limited"
    finally:
        await actor.close()


@pytest.mark.asyncio
async def test_emit_reply_at_mention_restraint_and_dedup(tmp_path: Path) -> None:
    """Suppress gratuitous ambient/private @-mentions, dedup across bubbles, and keep Contract C2."""
    from fish_harness.engine.surface import build_frozen_system_prompt

    cfg = _make_cfg(tmp_path)
    p1 = build_frozen_system_prompt(cfg)
    p2 = build_frozen_system_prompt(cfg)
    assert p1 == p2
    assert "日常群聊接话默认不要填写 `at_user_ids`" in p1

    reg = _build_registry(cfg)
    group_sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    priv_sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)

    async def _emit(
        sk: SessionKey,
        bubbles: list[dict[str, Any]],
        *,
        trigger_reason: str = "",
    ) -> ToolExecutionResult:
        extra: dict[str, Any] = {}
        if trigger_reason:
            extra["trigger_reason"] = trigger_reason
        ctx = ToolContext(
            session_key=sk,
            turn_id="t_at_test",
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_QQ},
            extra=extra,
        )
        return await reg.execute(
            LLMToolCall(
                id="call_emit_at",
                name="emit_reply",
                arguments=json.dumps({"bubbles": bubbles}, ensure_ascii=False),
            ),
            ctx,
        )

    # 1. Cross-bubble dedup keeps @ only on the first surviving bubble.
    r_dedup = await _emit(
        group_sk,
        [
            {"text": "第一条提醒", "at_user_ids": [OWNER_QQ]},
            {"text": "第二条补充", "at_user_ids": [OWNER_QQ, HUMAN_A]},
            {"text": "第三条尾巴", "at_user_ids": [HUMAN_A]},
        ],
        trigger_reason="at_bot",
    )
    assert not r_dedup.is_error
    d_dedup = json.loads(r_dedup.output)
    assert d_dedup["deduped_at_user_ids"] == [OWNER_QQ, HUMAN_A]
    assert [b["at_user_ids"] for b in r_dedup.payload["bubbles"]] == [
        [OWNER_QQ],
        [HUMAN_A],
        [],
    ]

    # 2. If bubble 0 is empty after internal tag stripping and dropped, bubble 1 retains the @.
    r_drop0 = await _emit(
        group_sk,
        [
            {"text": "<event></event>", "at_user_ids": [OWNER_QQ]},
            {"text": "实际回复", "at_user_ids": [OWNER_QQ]},
        ],
        trigger_reason="at_bot",
    )
    assert not r_drop0.is_error
    assert len(r_drop0.payload["bubbles"]) == 1
    assert r_drop0.payload["bubbles"][0]["at_user_ids"] == [OWNER_QQ]

    # 3. Ambient group triggers suppress non-peer-bot at_user_ids cleanly while keeping text.
    for trig in ("ambient_human_group", "human_group_photo"):
        r_amb = await _emit(
            group_sk,
            [{"text": "顺便接个话", "at_user_ids": [OWNER_QQ, OWNER_QQ, HUMAN_A]}],
            trigger_reason=trig,
        )
        assert not r_amb.is_error
        d_amb = json.loads(r_amb.output)
        assert d_amb["suppressed_ambient_at_user_ids"] == [OWNER_QQ, HUMAN_A]
        assert "at_note" in d_amb
        assert r_amb.payload["bubbles"][0]["at_user_ids"] == []
        assert r_amb.payload["bubbles"][0]["text"] == "顺便接个话"

    # 4. Direct / scheduled / unset triggers preserve valid human at_user_ids.
    for trig in ("at_bot", "reply_to_bot", "name_mentioned", "scheduled_task", ""):
        r_keep = await _emit(
            group_sk,
            [{"text": "直接提醒你", "at_user_ids": [OWNER_QQ]}],
            trigger_reason=trig,
        )
        assert not r_keep.is_error
        assert r_keep.payload["bubbles"][0]["at_user_ids"] == [OWNER_QQ]

    # 5. Private chat strips non-peer-bot at_user_ids silently.
    r_priv = await _emit(
        priv_sk,
        [{"text": "私聊不用@", "at_user_ids": [OWNER_QQ]}],
        trigger_reason="private_chat",
    )
    assert not r_priv.is_error
    assert r_priv.payload["bubbles"][0]["at_user_ids"] == []

    # 6. Contract C2 preserved: confirmed peer bot is ALWAYS rejected even in ambient/private turns.
    for sk, trig in (
        (group_sk, "ambient_human_group"),
        (group_sk, "human_group_photo"),
        (priv_sk, "private_chat"),
    ):
        r_peer = await _emit(
            sk,
            [{"text": "不应放行", "at_user_ids": [PEER_BOT_QQ]}],
            trigger_reason=trig,
        )
        assert r_peer.is_error
        assert json.loads(r_peer.output)["error"] == "peer_bot_target_forbidden"

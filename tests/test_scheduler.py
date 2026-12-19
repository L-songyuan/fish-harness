"""Comprehensive unit and integration tests for FishHarness Scheduled Tasks / Reminders."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

import httpx
import pytest
from pydantic import SecretStr

from fish_harness.app import FishHarnessApp
from fish_harness.config import (
    ChatProviderConfig,
    HarnessConfig,
    SchedulerConfig,
)
from fish_harness.engine.loop import AgentLoop
from fish_harness.engine.scheduler import SchedulerDaemon
from fish_harness.engine.sq_eq import OutboundDeliveryWorker, SessionManager
from fish_harness.engine.surface import (
    SurfaceBuilder,
    build_frozen_system_prompt,
    format_scheduled_task_trigger,
    format_turn_context,
)
from fish_harness.gui.server import TraceEventBus, create_gui_app
from fish_harness.llm.provider import LLMProviderError
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.onebot.outbound import (
    OneBotOutboundCodec,
    PeerBotTargetError,
    sanitize_outbound_text,
)
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.store.events import SessionEventStore
from fish_harness.store.memory import MemoryEngine
from fish_harness.store.scheduler import (
    ScheduledTaskStore,
    check_scheduler_permission,
    compute_next_due_at,
    is_task_delivery_authorized,
    parse_schedule_spec,
)
from fish_harness.store.tool_results import ToolResultStore
from fish_harness.tools import build_default_tool_registry
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMUsage,
    PeerBotInfo,
    ScheduledTask,
    SessionKey,
    ToolContext,
)

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
HUMAN_A = "500001"
HUMAN_B = "500002"
PEER_BOT_A = "999001"

CST = timezone(timedelta(hours=8))


def _make_config(
    tmp_path: Path,
    *,
    outbound_enabled: bool = False,
    scheduler_overrides: dict[str, Any] | None = None,
) -> HarnessConfig:
    sched = SchedulerConfig(**(scheduler_overrides or {}))
    return HarnessConfig(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "harness.db",
        media_cache_dir=tmp_path / "data" / "media",
        emoji_dir=tmp_path / "data" / "emoji",
        bot_qq=BOT_QQ,
        owner_qq=OWNER_QQ,
        nickname="FishBot",
        alias_names=["FishBot"],
        allowed_group_ids=[GROUP_ID],
        allowed_private_user_ids=[OWNER_QQ, HUMAN_A],
        peer_bots=[
            PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_A, nickname="PeerBotA"),
        ],
        outbound_enabled=outbound_enabled,
        chat=ChatProviderConfig(
            name="MockChat",
            base_url="https://api.example.com/v1",
            api_key=SecretStr("TEST_MOCK_KEY_0001"),
            model="mock-chat-v1",
            max_concurrency=3,
            shadow_max_concurrency=1,
        ),
        scheduler=sched,
        debounce_group_seconds=0.02,
        debounce_private_seconds=0.02,
        debounce_at_bot_seconds=0.02,
        debounce_max_batch_seconds=0.5,
        bubble_delay_min_s=0.0,
        bubble_delay_max_s=0.0,
    )


class _ScriptedProvider:
    """Deterministic mock LLM provider supporting scripted responses or failures."""

    def __init__(self, responses: Sequence[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[Any] | None = None,
        effort: str = "low",
        max_tokens: int = 2048,
        cancel_event: asyncio.Event | None = None,
        on_delta: Any = None,
        session_key: str = "",
        trace_id: str = "",
        round_index: int = 1,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools or []),
                "effort": effort,
                "session_key": session_key,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedProvider ran out of scripted responses")
        nxt = self._responses.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    async def aclose(self) -> None:
        return None


def _emit_reply_response(bubbles: list[dict[str, Any]], call_id: str = "tc_emit_1") -> LLMResponse:
    return LLMResponse(
        content="",
        reasoning_content="time to remind",
        tool_calls=[
            LLMToolCall(
                id=call_id,
                name="emit_reply",
                arguments=json.dumps({"bubbles": bubbles}, ensure_ascii=False),
            )
        ],
        finish_reason="tool_calls",
        usage=LLMUsage(prompt_tokens=120, cached_tokens=80, completion_tokens=30),
        model="mock-chat-v1",
        ttft_ms=12.0,
        total_ms=25.0,
    )


async def _exec_tool(
    registry: Any,
    name: str,
    args: dict[str, Any],
    ctx: ToolContext,
) -> Any:
    return await registry.execute(
        LLMToolCall(
            id=f"tc_{name}_{time.time_ns()}",
            name=name,
            arguments=json.dumps(args, ensure_ascii=False),
        ),
        ctx,
    )


def _build_engine_stack(
    tmp_path: Path,
    provider: _ScriptedProvider,
    *,
    outbound_enabled: bool = False,
    scheduler_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = _make_config(
        tmp_path,
        outbound_enabled=outbound_enabled,
        scheduler_overrides=scheduler_overrides,
    )
    cfg.ensure_runtime_dirs()
    db = HarnessDB(cfg.db_path)
    event_store = SessionEventStore(db)
    memory_engine = MemoryEngine(db)
    emoji_store = EmojiStore(db, cfg.emoji_dir)
    tool_result_store = ToolResultStore(db)
    sched_store = ScheduledTaskStore(db)
    concurrency = ProviderConcurrencyScheduler(max_concurrency=3)

    sent_live: list[tuple[SessionKey, BubbleSpec]] = []
    sent_forward: list[tuple[SessionKey, list[BubbleSpec]]] = []

    async def _live_sender(
        sk: SessionKey,
        bubble: BubbleSpec,
        is_live: bool,
    ) -> DeliveryReceipt:
        if is_live:
            sent_live.append((sk, bubble))
        return DeliveryReceipt(
            bubble_index=0,
            status="sent" if is_live else "dry_run",
            mode="normal",
            onebot_msg_id=f"msg_{len(sent_live)}" if is_live else None,
            text_preview=bubble.text[:80],
        )

    async def _forward_sender(
        sk: SessionKey,
        bubbles: Sequence[BubbleSpec],
        quote_msg_id: str | None,
        is_live: bool,
    ) -> DeliveryReceipt:
        if is_live:
            sent_forward.append((sk, list(bubbles)))
        return DeliveryReceipt(
            bubble_index=0,
            status="sent" if is_live else "dry_run",
            mode="forward",
            node_count=len(bubbles),
            onebot_msg_id=f"fwd_{len(sent_forward)}" if is_live else None,
            text_preview="forward",
        )

    woke_count = [0]
    daemon_holder: list[SchedulerDaemon | None] = [None]

    def _on_changed() -> None:
        woke_count[0] += 1
        if daemon_holder[0] is not None:
            daemon_holder[0].wake()

    registry = build_default_tool_registry(
        config=cfg,
        db=db,
        memory_engine=memory_engine,
        emoji_store=emoji_store,
        tool_result_store=tool_result_store,
        scheduler_store=sched_store,
        on_tasks_changed=_on_changed,
    )
    surface = SurfaceBuilder(cfg)
    trace_bus = TraceEventBus()
    loop = AgentLoop(
        config=cfg,
        provider=provider,  # type: ignore[arg-type]
        tool_registry=registry,
        event_store=event_store,
        surface_builder=surface,
        trace_bus=trace_bus,
    )
    delivery_worker = OutboundDeliveryWorker(
        cfg,
        sender=_live_sender,
        forward_sender=_forward_sender,
    )
    session_manager = SessionManager(
        cfg,
        agent_loop=loop,
        delivery_worker=delivery_worker,
    )
    daemon = SchedulerDaemon(
        cfg,
        sched_store,
        session_manager,
    )
    daemon_holder[0] = daemon

    return {
        "config": cfg,
        "db": db,
        "event_store": event_store,
        "memory_engine": memory_engine,
        "sched_store": sched_store,
        "registry": registry,
        "loop": loop,
        "delivery_worker": delivery_worker,
        "session_manager": session_manager,
        "daemon": daemon,
        "sent_live": sent_live,
        "sent_forward": sent_forward,
        "woke_count": woke_count,
    }


# =====================================================================
# 1. Token-0 KV-Cache Stability, Config Loading & Tag Sanitization
# =====================================================================


def test_kv_cache_prompt_and_static_tools_stability(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.ensure_runtime_dirs()
    p1 = build_frozen_system_prompt(cfg)
    p2 = build_frozen_system_prompt(cfg)
    assert p1 == p2
    assert p1.encode("utf-8") == p2.encode("utf-8")
    assert "schedule_task_create" in p1
    assert "scheduled_task_trigger" in p1

    db = HarnessDB(cfg.db_path)
    try:
        reg = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=MemoryEngine(db),
            emoji_store=EmojiStore(db, cfg.emoji_dir),
            tool_result_store=ToolResultStore(db),
            scheduler_store=ScheduledTaskStore(db),
        )
        t_priv = reg.openai_tools()
        t_grp = reg.openai_tools()
        assert t_priv == t_grp
        names = [t["function"]["name"] for t in t_priv]
        assert len(names) == 19
        for required_tool in (
            "schedule_task_create",
            "schedule_task_list",
            "schedule_task_update",
            "schedule_task_cancel",
        ):
            assert required_tool in names
    finally:
        db.close()


def test_config_example_loads_scheduler_defaults_and_sanitizes_trigger_tags() -> None:
    example_toml = Path(__file__).resolve().parent.parent / "config.example.toml"
    cfg = HarnessConfig.load(example_toml)
    assert cfg.scheduler.enabled is True
    assert cfg.scheduler.allow_owner_private is True
    assert cfg.scheduler.allow_owner_group is False
    assert cfg.scheduler.allow_human_private is False
    assert cfg.scheduler.allow_human_group is False
    assert cfg.scheduler.allowed_user_ids == []
    safe = cfg.to_safe_dict()
    assert safe["scheduler"]["allow_owner_private"] is True
    assert safe["scheduler"]["allow_owner_group"] is False

    # Turn context includes Chinese weekday and scheduled_task trigger in private chats too.
    sat_ts = datetime(2026, 12, 19, 8, 30, 0, tzinfo=CST).timestamp()
    tc_priv = format_turn_context(
        session_key=SessionKey(chat_type="private", chat_id=OWNER_QQ),
        now_ts=sat_ts,
        trigger_reason="scheduled_task",
    )
    assert "2026-12-19 08:30:00 CST (周六)" in tc_priv
    assert "trigger: scheduled_task" in tc_priv

    # Structural outbound tag sanitizer strips complete & unclosed scheduled_task_trigger tags.
    leaked = '<scheduled_task_trigger task_id="tsk_1">内部提醒</scheduled_task_trigger>记得喝水'
    cleaned_leaked = sanitize_outbound_text(leaked)
    assert "<scheduled_task_trigger" not in cleaned_leaked
    assert "</scheduled_task_trigger>" not in cleaned_leaked
    assert "记得喝水" in cleaned_leaked
    assert sanitize_outbound_text('<scheduled_task_trigger task_id="tsk_1"></scheduled_task_trigger>') == ""
    truncated = '记得喝水 <scheduled_task_trigger task_id="tsk_1"'
    assert sanitize_outbound_text(truncated) == "记得喝水"


# =====================================================================
# 2. ACL Matrix (Fail-Closed) & Cross-Session Isolation
# =====================================================================


def test_acl_matrix_fail_closed(tmp_path: Path) -> None:
    priv_owner = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    priv_sandbox_owner = SessionKey(chat_type="private", chat_id=f"sandbox_private_{OWNER_QQ}")
    grp_main = SessionKey(chat_type="group", chat_id=GROUP_ID)
    priv_human = SessionKey(chat_type="private", chat_id=HUMAN_A)

    # Default config: ONLY owner private allowed.
    cfg_default = _make_config(tmp_path)
    assert check_scheduler_permission(cfg_default, session_key=priv_owner, sender_id=OWNER_QQ, sender_role="owner") == (
        True,
        "allowed",
    )
    assert check_scheduler_permission(
        cfg_default, session_key=priv_sandbox_owner, sender_id=OWNER_QQ, sender_role="owner"
    ) == (True, "allowed")

    # Owner private denied when allow_owner_private=False.
    cfg_no_owner_priv = _make_config(tmp_path, scheduler_overrides={"allow_owner_private": False})
    ok, reason = check_scheduler_permission(
        cfg_no_owner_priv, session_key=priv_owner, sender_id=OWNER_QQ, sender_role="owner"
    )
    assert ok is False and reason == "scope_not_allowed:owner_private"

    # Owner private denied when allowed_user_ids excludes owner.
    cfg_allowlist_other = _make_config(tmp_path, scheduler_overrides={"allowed_user_ids": ["999999"]})
    ok, reason = check_scheduler_permission(
        cfg_allowlist_other, session_key=priv_owner, sender_id=OWNER_QQ, sender_role="owner"
    )
    assert ok is False and reason == "user_not_in_allowlist"

    # Owner group: denied by default, allowed when allow_owner_group=True.
    ok, reason = check_scheduler_permission(
        cfg_default, session_key=grp_main, sender_id=OWNER_QQ, sender_role="owner"
    )
    assert ok is False and reason == "scope_not_allowed:owner_group"
    cfg_owner_grp = _make_config(tmp_path, scheduler_overrides={"allow_owner_group": True})
    assert check_scheduler_permission(
        cfg_owner_grp, session_key=grp_main, sender_id=OWNER_QQ, sender_role="owner"
    ) == (True, "allowed")

    # Non-owner human private: denied when False, allowed when True.
    ok, reason = check_scheduler_permission(
        cfg_default, session_key=priv_human, sender_id=HUMAN_A, sender_role="human"
    )
    assert ok is False and reason == "scope_not_allowed:human_private"
    # Even if role="owner" is spoofed in another user's private session, NEVER treated as owner_private.
    ok_spoof, reason_spoof = check_scheduler_permission(
        cfg_default, session_key=priv_human, sender_id=OWNER_QQ, sender_role="owner"
    )
    assert ok_spoof is False and reason_spoof == "scope_not_allowed:human_private"
    cfg_human_priv = _make_config(tmp_path, scheduler_overrides={"allow_human_private": True})
    assert check_scheduler_permission(
        cfg_human_priv, session_key=priv_human, sender_id=HUMAN_A, sender_role="human"
    ) == (True, "allowed")

    # Non-owner human group: denied when False, allowed when True.
    ok, reason = check_scheduler_permission(
        cfg_default, session_key=grp_main, sender_id=HUMAN_A, sender_role="human"
    )
    assert ok is False and reason == "scope_not_allowed:human_group"
    cfg_human_grp = _make_config(tmp_path, scheduler_overrides={"allow_human_group": True})
    assert check_scheduler_permission(
        cfg_human_grp, session_key=grp_main, sender_id=HUMAN_A, sender_role="human"
    ) == (True, "allowed")

    # Peer bot, bot_qq, context_only, nested scheduled_trigger, and disabled scheduler:
    # ALWAYS DENIED even when all 4 scope flags are True!
    cfg_all_open = _make_config(
        tmp_path,
        scheduler_overrides={
            "allow_owner_private": True,
            "allow_owner_group": True,
            "allow_human_private": True,
            "allow_human_group": True,
            "allowed_user_ids": [],
        },
    )
    for bad_uid, bad_role, expected_reason in (
        (PEER_BOT_A, "peer_bot", "peer_bot_forbidden"),
        (PEER_BOT_A, "human", "peer_bot_forbidden"),
        (BOT_QQ, "self", "peer_bot_forbidden"),
        (BOT_QQ, "owner", "peer_bot_forbidden"),
        ("scheduler", "system", "peer_bot_forbidden"),
    ):
        ok, reason = check_scheduler_permission(
            cfg_all_open, session_key=grp_main, sender_id=bad_uid, sender_role=bad_role
        )
        assert ok is False and reason == expected_reason

    ok_ctx, reason_ctx = check_scheduler_permission(
        cfg_all_open,
        session_key=priv_owner,
        sender_id=OWNER_QQ,
        sender_role="owner",
        is_context_only=True,
    )
    assert ok_ctx is False and reason_ctx == "context_only_forbidden"

    ok_nested, reason_nested = check_scheduler_permission(
        cfg_all_open,
        session_key=priv_owner,
        sender_id=OWNER_QQ,
        sender_role="owner",
        is_scheduled_trigger=True,
    )
    assert ok_nested is False and reason_nested == "nested_schedule_forbidden"

    cfg_disabled = _make_config(
        tmp_path,
        scheduler_overrides={
            "enabled": False,
            "allow_owner_private": True,
        },
    )
    ok_dis, reason_dis = check_scheduler_permission(
        cfg_disabled, session_key=priv_owner, sender_id=OWNER_QQ, sender_role="owner"
    )
    assert ok_dis is False and reason_dis == "scheduler_disabled"


@pytest.mark.asyncio
async def test_scheduler_tools_acl_and_cross_session_isolation(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        scheduler_overrides={
            "allow_owner_private": True,
            "allow_owner_group": True,
            "allow_human_private": True,
            "allow_human_group": False,
        },
    )
    cfg.ensure_runtime_dirs()
    db = HarnessDB(cfg.db_path)
    try:
        store = ScheduledTaskStore(db)
        woke = [0]
        reg = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=MemoryEngine(db),
            emoji_store=EmojiStore(db, cfg.emoji_dir),
            tool_result_store=ToolResultStore(db),
            scheduler_store=store,
            on_tasks_changed=lambda: woke.__setitem__(0, woke[0] + 1),
        )

        ctx_owner_priv = ToolContext(
            session_key=SessionKey(chat_type="private", chat_id=OWNER_QQ),
            turn_id="t1",
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_A},
            sender_id=OWNER_QQ,
            sender_name="Owner",
            sender_role="owner",
        )
        ctx_human_priv = ToolContext(
            session_key=SessionKey(chat_type="private", chat_id=HUMAN_A),
            turn_id="t2",
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_A},
            sender_id=HUMAN_A,
            sender_name="Alice",
            sender_role="human",
        )
        ctx_human_grp = ToolContext(
            session_key=SessionKey(chat_type="group", chat_id=GROUP_ID),
            turn_id="t3",
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_A},
            sender_id=HUMAN_A,
            sender_name="Alice",
            sender_role="human",
        )
        ctx_nested = ctx_owner_priv.model_copy(update={"extra": {"is_scheduled_trigger": True}})
        ctx_context_only = ctx_owner_priv.model_copy(update={"extra": {"is_context_only": True}})

        # 1. Owner private creates a task cleanly; private mention_user_ids forced empty.
        res_create = await _exec_tool(
            reg,
            "schedule_task_create",
            {
                "title": "体检提醒",
                "reminder_text": "记得去医院体检",
                "delay_seconds": 300,
                "mention_user_ids": [OWNER_QQ],
            },
            ctx_owner_priv,
        )
        assert res_create.is_error is False
        data_create = json.loads(res_create.output)
        assert data_create["ok"] is True
        assert data_create["mention_user_ids"] == []
        assert data_create["dry_run_only"] is False
        task_id = data_create["task_id"]
        assert woke[0] == 1

        # 2. Denied for human_group, nested scheduled trigger, and context_only.
        for denied_ctx, expected_reason in (
            (ctx_human_grp, "scope_not_allowed:human_group"),
            (ctx_nested, "nested_schedule_forbidden"),
            (ctx_context_only, "context_only_forbidden"),
        ):
            res_den = await _exec_tool(
                reg,
                "schedule_task_create",
                {"title": "test", "reminder_text": "test", "delay_seconds": 60},
                denied_ctx,
            )
            assert res_den.is_error is True
            payload_den = json.loads(res_den.output)
            assert payload_den["error"] == "scheduler_permission_denied"
            assert payload_den["reason"] == expected_reason

        # 3. Cross-session isolation: Session B (private:HUMAN_A) CANNOT see, update, or cancel Session A's task.
        res_list_b = await _exec_tool(reg, "schedule_task_list", {"status": "all"}, ctx_human_priv)
        assert res_list_b.is_error is False
        assert json.loads(res_list_b.output)["count"] == 0

        res_upd_b = await _exec_tool(
            reg,
            "schedule_task_update",
            {"task_id": task_id, "title": "篡改标题"},
            ctx_human_priv,
        )
        assert res_upd_b.is_error is True
        assert json.loads(res_upd_b.output)["error"] == "task_not_found"

        res_can_b = await _exec_tool(
            reg,
            "schedule_task_cancel",
            {"task_id": task_id},
            ctx_human_priv,
        )
        assert res_can_b.is_error is True
        assert json.loads(res_can_b.output)["error"] == "task_not_found"

        # Original task untouched and visible to Session A.
        res_list_a = await _exec_tool(reg, "schedule_task_list", {"status": "pending"}, ctx_owner_priv)
        list_a = json.loads(res_list_a.output)
        assert list_a["count"] == 1
        assert list_a["tasks"][0]["title"] == "体检提醒"

        # Session A can update and then cancel its own task.
        res_upd_a = await _exec_tool(
            reg,
            "schedule_task_update",
            {"task_id": task_id, "title": "心脏体检提醒", "delay_seconds": 600},
            ctx_owner_priv,
        )
        assert res_upd_a.is_error is False
        assert json.loads(res_upd_a.output)["task"]["title"] == "心脏体检提醒"

        res_can_a = await _exec_tool(reg, "schedule_task_cancel", {"task_id": task_id}, ctx_owner_priv)
        assert res_can_a.is_error is False
        assert json.loads(res_can_a.output)["status"] == "cancelled"
        assert woke[0] == 3
    finally:
        db.close()


# =====================================================================
# 3. Time Parsing & Recurrence
# =====================================================================


def test_time_parsing_validation_and_recurrence(tmp_path: Path) -> None:
    # Anchor: 2026-12-19 10:00:00 CST (Saturday, ISO weekday = 6)
    now_dt = datetime(2026, 12, 19, 10, 0, 0, tzinfo=CST)
    now_ts = now_dt.timestamp()

    # ISO naive CST & explicit offset (+08:00 and Z)
    due_naive, rule_naive = parse_schedule_spec(
        now_ts=now_ts,
        timezone_offset_hours=8.0,
        schedule_kind="once",
        trigger_at="2026-12-20 08:30",
    )
    assert rule_naive == {}
    assert datetime.fromtimestamp(due_naive, tz=CST) == datetime(2026, 12, 20, 8, 30, 0, tzinfo=CST)

    due_iso, _ = parse_schedule_spec(
        now_ts=now_ts,
        timezone_offset_hours=8.0,
        schedule_kind="once",
        trigger_at="2026-12-20T08:30:00+08:00",
    )
    assert due_iso == due_naive

    due_utc, _ = parse_schedule_spec(
        now_ts=now_ts,
        timezone_offset_hours=8.0,
        schedule_kind="once",
        trigger_at="2026-12-20T00:30:00Z",
    )
    assert due_utc == due_naive

    # Relative delay_seconds
    due_rel, _ = parse_schedule_spec(
        now_ts=now_ts,
        timezone_offset_hours=8.0,
        schedule_kind="once",
        delay_seconds=180,
    )
    assert due_rel == pytest.approx(now_ts + 180.0)

    # Past timestamp rejected with helpful current local time
    with pytest.raises(ValueError) as exc_past:
        parse_schedule_spec(
            now_ts=now_ts,
            timezone_offset_hours=8.0,
            schedule_kind="once",
            trigger_at="2026-12-19 09:00",
        )
    assert "2026-12-19 10:00:00 CST" in str(exc_past.value)

    # Below min_delay_seconds rejected
    with pytest.raises(ValueError, match="min_delay_seconds"):
        parse_schedule_spec(
            now_ts=now_ts,
            schedule_kind="once",
            delay_seconds=5,
            min_delay_seconds=10.0,
        )
    with pytest.raises(ValueError, match="10s"):
        parse_schedule_spec(
            now_ts=now_ts,
            schedule_kind="once",
            trigger_at="2026-12-19 10:00:05",
            min_delay_seconds=10.0,
        )

    # Beyond max_horizon_days rejected
    with pytest.raises(ValueError, match="max_horizon_days"):
        parse_schedule_spec(
            now_ts=now_ts,
            schedule_kind="once",
            trigger_at="2028-05-01 08:00",
            max_horizon_days=365,
        )

    # Daily: 08:00 already passed at 10:00 -> next day 08:00; 18:00 -> same day 18:00
    due_daily_next, rule_daily = parse_schedule_spec(
        now_ts=now_ts,
        schedule_kind="daily",
        trigger_at="08:00",
    )
    assert rule_daily == {"hour": 8, "minute": 0}
    assert datetime.fromtimestamp(due_daily_next, tz=CST) == datetime(2026, 12, 20, 8, 0, 0, tzinfo=CST)

    due_daily_today, _ = parse_schedule_spec(
        now_ts=now_ts,
        schedule_kind="daily",
        trigger_at="18:00",
    )
    assert datetime.fromtimestamp(due_daily_today, tz=CST) == datetime(2026, 12, 19, 18, 0, 0, tzinfo=CST)

    # Weekly: Saturday 10:00 with weekdays=[1, 3, 7] (Mon, Wed, Sun) -> Sunday 2026-12-20 09:00
    due_weekly, rule_weekly = parse_schedule_spec(
        now_ts=now_ts,
        schedule_kind="weekly",
        trigger_at="09:00",
        weekdays=[7, 1, 3, 1],
    )
    assert rule_weekly == {"weekdays": [1, 3, 7], "hour": 9, "minute": 0}
    assert datetime.fromtimestamp(due_weekly, tz=CST) == datetime(2026, 12, 20, 9, 0, 0, tzinfo=CST)

    # Invalid weekdays rejected
    with pytest.raises(ValueError):
        parse_schedule_spec(now_ts=now_ts, schedule_kind="weekly", trigger_at="09:00", weekdays=[0, 8])

    # Interval: <60s rejected, >=60s accepted
    with pytest.raises(ValueError, match="at least 60s"):
        parse_schedule_spec(now_ts=now_ts, schedule_kind="interval", interval_seconds=30)

    due_iv, rule_iv = parse_schedule_spec(
        now_ts=now_ts,
        schedule_kind="interval",
        interval_seconds=120,
    )
    assert rule_iv == {"interval_seconds": 120.0}
    assert due_iv == pytest.approx(now_ts + 120.0)

    # Store recurrence advancement after mark_fire_succeeded
    cfg = _make_config(tmp_path)
    cfg.ensure_runtime_dirs()
    db = HarnessDB(cfg.db_path)
    try:
        store = ScheduledTaskStore(db)
        sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)

        t_daily = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="每日早安",
            reminder_text="喝水",
            schedule_kind="daily",
            due_at=due_daily_next,
            recurrence_rule=rule_daily,
            max_fires=2,
            now_ts=now_ts,
        )
        assert store.claim_task_now(t_daily.task_id) is not None
        after_fire1 = store.mark_fire_succeeded(t_daily.task_id, trace_id="tr_1", fired_at=due_daily_next + 1.0)
        assert after_fire1 is not None
        assert after_fire1.status == "pending"
        assert after_fire1.fire_count == 1
        assert datetime.fromtimestamp(after_fire1.due_at, tz=CST) == datetime(2026, 12, 21, 8, 0, 0, tzinfo=CST)

        # Second fire reaches max_fires=2 -> completed
        assert store.claim_task_now(t_daily.task_id) is not None
        after_fire2 = store.mark_fire_succeeded(
            t_daily.task_id, trace_id="tr_2", fired_at=after_fire1.due_at + 1.0
        )
        assert after_fire2 is not None
        assert after_fire2.status == "completed"
        assert after_fire2.fire_count == 2

        # Weekly advancement: Sun Dec 20 09:00 -> Mon Dec 21 09:00 -> Wed Dec 23 09:00
        t_weekly = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="周报提醒",
            reminder_text="写周报",
            schedule_kind="weekly",
            due_at=due_weekly,
            recurrence_rule=rule_weekly,
            now_ts=now_ts,
        )
        assert store.claim_task_now(t_weekly.task_id) is not None
        w1 = store.mark_fire_succeeded(t_weekly.task_id, trace_id="tr_w1", fired_at=due_weekly + 2.0)
        assert w1 is not None and w1.status == "pending"
        assert datetime.fromtimestamp(w1.due_at, tz=CST) == datetime(2026, 12, 21, 9, 0, 0, tzinfo=CST)
        assert store.claim_task_now(t_weekly.task_id) is not None
        w2 = store.mark_fire_succeeded(t_weekly.task_id, trace_id="tr_w2", fired_at=w1.due_at + 2.0)
        assert w2 is not None and w2.status == "pending"
        assert datetime.fromtimestamp(w2.due_at, tz=CST) == datetime(2026, 12, 23, 9, 0, 0, tzinfo=CST)

        # Interval advancement
        t_iv = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="休息",
            reminder_text="活动颈椎",
            schedule_kind="interval",
            due_at=due_iv,
            recurrence_rule=rule_iv,
            now_ts=now_ts,
        )
        assert store.claim_task_now(t_iv.task_id) is not None
        iv1 = store.mark_fire_succeeded(t_iv.task_id, trace_id="tr_iv1", fired_at=due_iv + 1.0)
        assert iv1 is not None and iv1.status == "pending"
        assert iv1.due_at == pytest.approx(due_iv + 120.0)
    finally:
        db.close()


# =====================================================================
# 4. Persistence, Crash Recovery, Misfire Grace & Atomic Claim
# =====================================================================


def test_persistence_crash_recovery_misfire_grace_and_atomic_claim(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.ensure_runtime_dirs()
    sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    base_now = datetime(2026, 12, 19, 12, 0, 0, tzinfo=CST).timestamp()

    # Create tasks in DB #1 and simulate crash while one is 'firing'.
    db1 = HarnessDB(cfg.db_path)
    try:
        store1 = ScheduledTaskStore(db1)
        t_survive = store1.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="跨重启存活",
            reminder_text="重启后也要记得提醒",
            due_at=base_now + 600,
            now_ts=base_now,
        )
        t_stuck_recent = store1.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="卡住的近期任务",
            reminder_text="崩溃前刚认领",
            due_at=base_now - 30,
            now_ts=base_now - 100,
        )
        t_stuck_stale = store1.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="卡住的过期任务",
            reminder_text="很久前卡住",
            due_at=base_now - 7200,
            now_ts=base_now - 8000,
        )
        with db1.transaction() as conn:
            conn.execute(
                "UPDATE scheduled_tasks SET status = 'firing' WHERE task_id IN (?, ?)",
                (t_stuck_recent.task_id, t_stuck_stale.task_id),
            )
    finally:
        db1.close()

    # Recreate HarnessDB / ScheduledTaskStore on the same SQLite file.
    db2 = HarnessDB(cfg.db_path)
    try:
        store2 = ScheduledTaskStore(db2)
        reloaded = store2.get_task(t_survive.task_id)
        assert reloaded is not None
        assert reloaded.title == "跨重启存活"
        assert reloaded.status == "pending"

        # Crash recovery on startup
        rec = store2.recover_stuck_firing(now_ts=base_now, misfire_grace_s=3600.0)
        assert rec["requeued"] == 1
        assert rec["expired"] == 1
        assert store2.get_task(t_stuck_recent.task_id).status == "pending"  # type: ignore[union-attr]
        assert store2.get_task(t_stuck_stale.task_id).status == "expired"  # type: ignore[union-attr]

        # Misfire grace on claim_due_tasks:
        # 1) overdue once within grace (30s overdue <= 3600s) -> claimed
        # 2) overdue once past grace (4000s overdue > 3600s) -> expired cleanly
        # 3) overdue recurring past grace -> skips ahead to next future slot, NOT claimed
        t_once_expired = store2.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="过期单次",
            reminder_text="已超过宽限期",
            due_at=base_now - 4000,
            now_ts=base_now - 5000,
        )
        t_rec_stale = store2.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            title="过期重复",
            reminder_text="跳到下次",
            schedule_kind="interval",
            due_at=base_now - 5000,
            recurrence_rule={"interval_seconds": 600.0},
            now_ts=base_now - 6000,
        )

        claimed_1 = store2.claim_due_tasks(now_ts=base_now, misfire_grace_s=3600.0)
        assert [t.task_id for t in claimed_1] == [t_stuck_recent.task_id]
        assert claimed_1[0].status == "firing"

        # Atomic claim prevents double-firing
        claimed_2 = store2.claim_due_tasks(now_ts=base_now, misfire_grace_s=3600.0)
        assert claimed_2 == []
        assert store2.claim_task_now(t_stuck_recent.task_id, now_ts=base_now) is None

        # Verify expired once & skipped-ahead recurring task
        assert store2.get_task(t_once_expired.task_id).status == "expired"  # type: ignore[union-attr]
        rec_after = store2.get_task(t_rec_stale.task_id)
        assert rec_after is not None
        assert rec_after.status == "pending"
        assert rec_after.due_at > base_now
        assert rec_after.fire_count == 0
    finally:
        db2.close()


# =====================================================================
# 5. Proactive Execution, Group @-Mention Enforcement & Peer-Bot Guard
# =====================================================================


@pytest.mark.asyncio
async def test_private_reminder_execution_persists_events_and_trace(tmp_path: Path) -> None:
    provider = _ScriptedProvider(
        [_emit_reply_response([{"text": "早上好呀，别忘了去医院做心脏体检～"}])]
    )
    stack = _build_engine_stack(tmp_path, provider, outbound_enabled=True)
    db: HarnessDB = stack["db"]
    store: ScheduledTaskStore = stack["sched_store"]
    daemon: SchedulerDaemon = stack["daemon"]
    event_store: SessionEventStore = stack["event_store"]
    sent_live: list[tuple[SessionKey, BubbleSpec]] = stack["sent_live"]

    try:
        sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
        now_ts = time.time()
        task = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            creator_name="Owner",
            creator_role="owner",
            title="心脏体检提醒",
            reminder_text="早上8点去医院体检心脏",
            due_at=now_ts - 5.0,
            now_ts=now_ts - 60.0,
        )

        tick = await daemon.run_once(now_ts=now_ts)
        assert tick["claimed"] == 1
        assert tick["succeeded"] == 1
        assert tick["failed"] == 0
        assert tick["results"][0]["fallback_used"] is False
        assert len(provider.calls) == 1

        # Outbound bubble delivered with empty at_user_ids in private chat.
        assert len(sent_live) == 1
        delivered_sk, delivered_bubble = sent_live[0]
        assert delivered_sk == sk
        assert "早上好呀" in delivered_bubble.text
        assert delivered_bubble.at_user_ids == []

        # Persisted to session_events and TurnTrace produced.
        events = event_store.list_events(sk)
        kinds = [e.kind for e in events]
        assert "inbound_batch" in kinds
        assert "assistant_turn" in kinds
        assert "delivery_receipt" in kinds
        inbound_ev = next(e for e in events if e.kind == "inbound_batch")
        assert "<scheduled_task_trigger" in inbound_ev.payload["events"][0]["text"]

        trace = tick["results"][0]["trace"]
        assert trace.trigger_reason == "scheduled_task"
        assert trace.action_taken == "emit_reply"
        assert len(trace.bubbles_delivered) == 1
        assert trace.bubbles_delivered[0]["status"] == "sent"

        done_task = store.get_task(task.task_id)
        assert done_task is not None
        assert done_task.status == "completed"
        assert done_task.fire_count == 1
        assert done_task.last_trace_id == trace.trace_id
    finally:
        await stack["session_manager"].close_all()
        db.close()


@pytest.mark.asyncio
async def test_group_reminder_enforces_at_mention_and_onebot_at_segment(tmp_path: Path) -> None:
    # Mock LLM intentionally FORGETS at_user_ids AND returns long text that would normally auto-forward.
    long_body = "到点啦！\n" + "\n".join(f"提醒事项 {i}: 记得按时出发去开会" for i in range(1, 14))
    provider = _ScriptedProvider(
        [_emit_reply_response([{"text": long_body, "at_user_ids": []}])]
    )
    stack = _build_engine_stack(
        tmp_path,
        provider,
        outbound_enabled=True,
        scheduler_overrides={"allow_owner_group": True},
    )
    db: HarnessDB = stack["db"]
    store: ScheduledTaskStore = stack["sched_store"]
    daemon: SchedulerDaemon = stack["daemon"]
    sent_live: list[tuple[SessionKey, BubbleSpec]] = stack["sent_live"]
    sent_forward: list[tuple[SessionKey, list[BubbleSpec]]] = stack["sent_forward"]

    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        now_ts = time.time()
        task = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            creator_name="Owner",
            creator_role="owner",
            title="群会议提醒",
            reminder_text="提醒大家出发开会",
            mention_user_ids=[OWNER_QQ, HUMAN_A],
            due_at=now_ts - 2.0,
            now_ts=now_ts - 60.0,
        )

        tick = await daemon.run_once(now_ts=now_ts)
        assert tick["succeeded"] == 1
        assert tick["results"][0]["fallback_used"] is False
        assert len(provider.calls) == 1
        # Normal bubble delivery (NOT swallowed into merged forward card that drops @ pings).
        assert len(sent_forward) == 0
        assert len(sent_live) == 1

        delivered_sk, bubble = sent_live[0]
        assert delivered_sk == sk
        assert OWNER_QQ in bubble.at_user_ids
        assert HUMAN_A in bubble.at_user_ids

        # Verify OneBotOutboundCodec produces real OneBot {"type": "at", "data": {"qq": ...}} segments!
        codec = OneBotOutboundCodec(actions=None)  # type: ignore[arg-type]
        segments = codec.encode_bubble(
            bubble,
            session_key=sk,
            peer_bot_ids={PEER_BOT_A},
        )
        assert {"type": "at", "data": {"qq": OWNER_QQ}} in segments
        assert {"type": "at", "data": {"qq": HUMAN_A}} in segments
        assert any(s.get("type") == "text" and "到点啦" in s["data"]["text"] for s in segments)
    finally:
        await stack["session_manager"].close_all()
        db.close()


@pytest.mark.asyncio
async def test_peer_bot_mention_rejected_at_creation_and_stripped_at_delivery(tmp_path: Path) -> None:
    # Round 1: Mock LLM tries to @ PEER_BOT_A in emit_reply -> emit_reply rejects it (Contract C2).
    # Round 2: Mock LLM retries without at_user_ids -> host deterministically attaches safe OWNER_QQ only!
    provider = _ScriptedProvider(
        [
            _emit_reply_response([{"text": "时间到啦", "at_user_ids": [PEER_BOT_A, OWNER_QQ]}], call_id="tc_bad_at"),
            _emit_reply_response([{"text": "时间到啦，记得打卡～", "at_user_ids": []}], call_id="tc_ok_at"),
        ]
    )
    stack = _build_engine_stack(
        tmp_path,
        provider,
        outbound_enabled=True,
        scheduler_overrides={"allow_owner_group": True},
    )
    db: HarnessDB = stack["db"]
    store: ScheduledTaskStore = stack["sched_store"]
    registry = stack["registry"]
    daemon: SchedulerDaemon = stack["daemon"]
    sent_live: list[tuple[SessionKey, BubbleSpec]] = stack["sent_live"]

    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        ctx_grp = ToolContext(
            session_key=sk,
            turn_id="t_grp_peer",
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_A},
            sender_id=OWNER_QQ,
            sender_name="Owner",
            sender_role="owner",
        )

        # 1. Creation via tool strictly REJECTS peer_bot in mention_user_ids.
        res_peer = await _exec_tool(
            registry,
            "schedule_task_create",
            {
                "title": "禁止@机器人",
                "reminder_text": "测试",
                "delay_seconds": 60,
                "mention_user_ids": [PEER_BOT_A],
            },
            ctx_grp,
        )
        assert res_peer.is_error is True
        assert json.loads(res_peer.output)["error"] == "peer_bot_mention_forbidden"

        # 2. Even if peer_bot UID is manually injected into SQLite row, delivery strips it (Contract C2).
        now_ts = time.time()
        task = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            creator_role="owner",
            title="防御性过滤测试",
            reminder_text="测试剥离peer_bot",
            mention_user_ids=[PEER_BOT_A, OWNER_QQ],
            due_at=now_ts - 2.0,
            now_ts=now_ts - 60.0,
        )
        tick = await daemon.run_once(now_ts=now_ts)
        assert tick["succeeded"] == 1
        assert tick["results"][0]["fallback_used"] is False
        # Round 1 rejected peer_bot @mention -> Round 2 succeeded with safe OWNER_QQ only.
        assert len(provider.calls) == 2
        # Verify trigger prompt itself already stripped PEER_BOT_A before reaching the LLM.
        trigger_msg_text = str(provider.calls[0]["messages"][-1].content)
        assert PEER_BOT_A not in trigger_msg_text
        assert f'mention_uids="{OWNER_QQ}"' in trigger_msg_text

        assert len(sent_live) == 1
        _, bubble = sent_live[0]
        assert PEER_BOT_A not in bubble.at_user_ids
        assert bubble.at_user_ids == [OWNER_QQ]

        # Direct codec validation still hard-blocks any peer bot target.
        codec = OneBotOutboundCodec(actions=None)  # type: ignore[arg-type]
        with pytest.raises(PeerBotTargetError):
            codec.encode_bubble(
                BubbleSpec(text="hi", at_user_ids=[PEER_BOT_A]),
                session_key=sk,
                peer_bot_ids={PEER_BOT_A},
            )
    finally:
        await stack["session_manager"].close_all()
        db.close()


@pytest.mark.asyncio
async def test_acl_revocation_cancels_task_before_delivery(tmp_path: Path) -> None:
    provider = _ScriptedProvider([])  # Must never be invoked!
    stack = _build_engine_stack(
        tmp_path,
        provider,
        outbound_enabled=True,
        scheduler_overrides={"allow_owner_group": True},
    )
    cfg: HarnessConfig = stack["config"]
    db: HarnessDB = stack["db"]
    store: ScheduledTaskStore = stack["sched_store"]
    daemon: SchedulerDaemon = stack["daemon"]

    try:
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        now_ts = time.time()
        task = store.create_task(
            session_key=sk,
            creator_user_id=OWNER_QQ,
            creator_role="owner",
            title="权限撤销测试",
            reminder_text="群里提醒",
            mention_user_ids=[OWNER_QQ],
            due_at=now_ts - 2.0,
            now_ts=now_ts - 60.0,
        )
        # Revoke group permission before fire time.
        cfg.scheduler.allow_owner_group = False

        tick = await daemon.run_once(now_ts=now_ts)
        assert tick["revoked"] == 1
        assert tick["succeeded"] == 0
        assert len(stack["sent_live"]) == 0
        assert len(provider.calls) == 0

        after = store.get_task(task.task_id)
        assert after is not None
        assert after.status == "cancelled"
        assert "delivery_revoked" in after.last_error
    finally:
        await stack["session_manager"].close_all()
        db.close()


# =====================================================================
# 6. Deterministic Fallback on LLM Error
# =====================================================================


@pytest.mark.asyncio
async def test_deterministic_fallback_on_llm_error_private_and_group(tmp_path: Path) -> None:
    provider = _ScriptedProvider(
        [
            LLMProviderError("upstream 503 timeout"),
            RuntimeError("unexpected provider crash"),
        ]
    )
    stack = _build_engine_stack(
        tmp_path,
        provider,
        outbound_enabled=True,
        scheduler_overrides={"allow_owner_group": True, "fallback_on_llm_error": True},
    )
    db: HarnessDB = stack["db"]
    store: ScheduledTaskStore = stack["sched_store"]
    daemon: SchedulerDaemon = stack["daemon"]
    sent_live: list[tuple[SessionKey, BubbleSpec]] = stack["sent_live"]

    try:
        now_ts = time.time()
        t_priv = store.create_task(
            session_key=SessionKey(chat_type="private", chat_id=OWNER_QQ),
            creator_user_id=OWNER_QQ,
            creator_role="owner",
            title="吃药提醒",
            reminder_text="记得饭后吃维生素",
            due_at=now_ts - 5.0,
            now_ts=now_ts - 60.0,
        )
        t_grp = store.create_task(
            session_key=SessionKey(chat_type="group", chat_id=GROUP_ID),
            creator_user_id=OWNER_QQ,
            creator_role="owner",
            title="群内打卡",
            reminder_text="大家记得群内打卡",
            mention_user_ids=[OWNER_QQ, PEER_BOT_A],
            due_at=now_ts - 2.0,
            now_ts=now_ts - 60.0,
        )

        tick = await daemon.run_once(now_ts=now_ts)
        assert tick["claimed"] == 2
        assert tick["succeeded"] == 2
        assert len(sent_live) == 2

        # Private fallback bubble
        sk1, b1 = sent_live[0]
        assert sk1.canonical == f"private:{OWNER_QQ}"
        assert "⏰ 定时提醒：记得饭后吃维生素" == b1.text
        assert b1.at_user_ids == []
        assert tick["results"][0]["fallback_used"] is True

        # Group fallback bubble carries safe group @-mention (owner included, peer bot stripped)
        sk2, b2 = sent_live[1]
        assert sk2.canonical == f"group:{GROUP_ID}"
        assert "⏰ 定时提醒：大家记得群内打卡" == b2.text
        assert b2.at_user_ids == [OWNER_QQ]
        assert tick["results"][1]["fallback_used"] is True

        codec = OneBotOutboundCodec(actions=None)  # type: ignore[arg-type]
        segs = codec.encode_bubble(b2, session_key=sk2, peer_bot_ids={PEER_BOT_A})
        assert {"type": "at", "data": {"qq": OWNER_QQ}} in segs

        assert store.get_task(t_priv.task_id).status == "completed"  # type: ignore[union-attr]
        assert store.get_task(t_grp.task_id).status == "completed"  # type: ignore[union-attr]
    finally:
        await stack["session_manager"].close_all()
        db.close()


# =====================================================================
# 7. Sandbox Dry-Run Isolation & Web GUI API
# =====================================================================


@pytest.mark.asyncio
async def test_sandbox_dry_run_isolation_and_web_gui_api(tmp_path: Path) -> None:
    provider = _ScriptedProvider(
        [
            _emit_reply_response([{"text": "沙盒预览提醒：喝杯温水休息一下～"}]),
        ]
    )
    cfg = _make_config(
        tmp_path,
        outbound_enabled=True,  # Live mode enabled! Dry-run tasks must STILL NEVER hit live QQ!
        scheduler_overrides={
            "allow_owner_private": True,
            "allow_owner_group": False,
            "allowed_user_ids": [OWNER_QQ],
        },
    )
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        enable_scheduler=False,
        enable_update_check=False,
        provider=provider,  # type: ignore[arg-type]
    )
    sent_live: list[tuple[SessionKey, BubbleSpec]] = []

    async def _trap_live_sender(
        sk: SessionKey,
        bubble: BubbleSpec,
        is_live: bool,
    ) -> DeliveryReceipt:
        if is_live:
            sent_live.append((sk, bubble))
        return DeliveryReceipt(
            bubble_index=0,
            status="sent" if is_live else "dry_run",
            mode="normal",
            text_preview=bubble.text[:60],
        )

    app.delivery_worker.sender = _trap_live_sender

    try:
        # 1. Task created via tool with dry_run=True gets dry_run_only=True.
        sbx_sk = SessionKey(chat_type="private", chat_id=f"sandbox_private_{OWNER_QQ}")
        ctx_sbx = ToolContext(
            session_key=sbx_sk,
            turn_id="t_sbx",
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_A},
            sender_id=OWNER_QQ,
            sender_name="Owner",
            sender_role="owner",
            dry_run=True,
        )
        res_create = await _exec_tool(
            app.tool_registry,
            "schedule_task_create",
            {"title": "沙盒喝水提醒", "reminder_text": "喝杯温水", "delay_seconds": 30},
            ctx_sbx,
        )
        assert res_create.is_error is False
        sbx_task_id = json.loads(res_create.output)["task_id"]
        sbx_task = app.scheduler_store.get_task(sbx_task_id)
        assert sbx_task is not None
        assert sbx_task.dry_run_only is True

        # 2. Automatic SchedulerDaemon tick NEVER claims or delivers dry_run_only tasks even past due_at!
        tick_auto = await app.scheduler_daemon.run_once(now_ts=sbx_task.due_at + 10.0)
        assert tick_auto["claimed"] == 0
        assert len(sent_live) == 0
        assert app.scheduler_store.get_task(sbx_task_id).status == "pending"  # type: ignore[union-attr]

        # 3. Exercise Web GUI endpoints via ASGI test client.
        gui_app = create_gui_app(app, event_bus=app.trace_bus)
        transport = httpx.ASGITransport(app=gui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # GET /api/status preserves `scheduler` concurrency info and exposes `scheduled_tasks` & pending count.
            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            st_data = r_status.json()
            assert "scheduler" in st_data
            assert "scheduled_tasks" in st_data
            assert st_data["counts"]["scheduled_tasks_pending"] == 1
            assert st_data["scheduled_tasks"]["acl"]["allow_owner_private"] is True
            assert st_data["scheduled_tasks"]["acl"]["allow_owner_group"] is False
            assert st_data["scheduled_tasks"]["acl"]["allowed_user_ids"] == [OWNER_QQ]

            # GET /api/scheduled-tasks lists the pending task with due_at_local.
            r_list = await client.get("/api/scheduled-tasks")
            assert r_list.status_code == 200
            list_data = r_list.json()
            assert list_data["ok"] is True
            assert len(list_data["tasks"]) == 1
            assert list_data["tasks"][0]["task_id"] == sbx_task_id
            assert list_data["tasks"][0]["dry_run_only"] is True
            assert "CST" in list_data["tasks"][0]["due_at_local"]

            # POST /api/scheduled-tasks/{id}/trigger-now fires dry-run task safely WITHOUT touching real QQ!
            r_trig = await client.post(f"/api/scheduled-tasks/{sbx_task_id}/trigger-now")
            assert r_trig.status_code == 200
            trig_data = r_trig.json()
            assert trig_data["ok"] is True
            assert trig_data["dry_run"] is True
            assert trig_data["result"]["fallback_used"] is False
            assert len(provider.calls) == 1
            assert len(sent_live) == 0  # ZERO real QQ messages sent!
            assert trig_data["result"]["bubbles_delivered"][0]["status"] == "dry_run"
            assert app.scheduler_store.get_task(sbx_task_id) == sbx_task

            # POST /api/scheduled-tasks creates an authorized owner-private task & rejects unauthorized group/peer-bot.
            r_bad_grp = await client.post(
                "/api/scheduled-tasks",
                json={
                    "session_key": f"group:{GROUP_ID}",
                    "title": "未开放群任务",
                    "reminder_text": "应被ACL拒绝",
                    "delay_seconds": 120,
                    "dry_run_only": True,
                },
            )
            assert r_bad_grp.status_code == 403

            r_bad_peer = await client.post(
                "/api/scheduled-tasks",
                json={
                    "session_key": f"private:{PEER_BOT_A}",
                    "title": "禁止对机器人发任务",
                    "reminder_text": "应被拒绝",
                    "creator_user_id": PEER_BOT_A,
                    "creator_role": "peer_bot",
                    "delay_seconds": 120,
                },
            )
            assert r_bad_peer.status_code == 403

            r_create_api = await client.post(
                "/api/scheduled-tasks",
                json={
                    "session_key": f"private:{OWNER_QQ}",
                    "title": "API创建的提醒",
                    "reminder_text": "记得拉伸",
                    "delay_seconds": 600,
                    "dry_run_only": True,
                },
            )
            assert r_create_api.status_code == 200
            created_id = r_create_api.json()["task"]["task_id"]

            # POST /api/scheduled-tasks/{id}/cancel cancels pending task cleanly.
            r_cancel = await client.post(f"/api/scheduled-tasks/{created_id}/cancel")
            assert r_cancel.status_code == 200
            assert r_cancel.json()["task"]["status"] == "cancelled"

            # Verify FishHarnessApp.status() exposes scheduler daemon status cleanly.
            app_st = app.status()
            assert "scheduler" in app_st
            assert app_st["scheduler"]["acl"]["allowed_user_ids"] == [OWNER_QQ]
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_group_human_creator_isolation_and_mention_guard(tmp_path: Path):
    """Non-owner group members can manage only their own tasks and can only @ themselves."""
    cfg = _make_config(
        tmp_path,
        scheduler_overrides={
            "enabled": True,
            "allow_owner_private": True,
            "allow_owner_group": True,
            "allow_human_private": False,
            "allow_human_group": True,
            "allowed_user_ids": [],
        },
    )
    db = HarnessDB(cfg.db_path)
    store = ScheduledTaskStore(db)
    registry = build_default_tool_registry(
        config=cfg,
        db=db,
        memory_engine=MemoryEngine(db),
        emoji_store=EmojiStore(db, cfg.emoji_dir),
        tool_result_store=ToolResultStore(db),
        scheduler_store=store,
    )
    group_sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    def _ctx(uid: str, role: str) -> ToolContext:
        return ToolContext(
            session_key=group_sk,
            turn_id=f"turn_{uid}",
            bot_qq=BOT_QQ,
            owner_qq=OWNER_QQ,
            peer_bot_ids={PEER_BOT_A},
            sender_id=uid,
            sender_name=f"User-{uid}",
            sender_role=role,  # type: ignore[arg-type]
        )

    async def _call(name: str, args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
        res = await registry.execute(
            LLMToolCall(id=f"call_{name}", name=name, arguments=json.dumps(args, ensure_ascii=False)),
            ctx,
        )
        data = json.loads(res.output)
        assert (not res.is_error) == bool(data.get("ok"))
        return data

    ctx_a = _ctx(HUMAN_A, "human")
    ctx_b = _ctx(HUMAN_B, "human")
    ctx_owner = _ctx(OWNER_QQ, "owner")

    # 1. HUMAN_A creates own task (default @ self) -> allowed.
    created_a = await _call(
        "schedule_task_create",
        {"title": "A的提醒", "reminder_text": "记得开会", "delay_seconds": 300},
        ctx_a,
    )
    assert created_a["ok"] is True
    assert created_a["mention_user_ids"] == [HUMAN_A]
    task_a_id = created_a["task_id"]

    # 2. HUMAN_A can explicitly @ self or omit mentions via empty list.
    updated_self = await _call(
        "schedule_task_update",
        {"task_id": task_a_id, "mention_user_ids": [HUMAN_A], "title": "A的新提醒"},
        ctx_a,
    )
    assert updated_self["ok"] is True
    assert updated_self["task"]["mention_user_ids"] == [HUMAN_A]
    updated_empty = await _call(
        "schedule_task_update",
        {"task_id": task_a_id, "mention_user_ids": []},
        ctx_a,
    )
    assert updated_empty["ok"] is True
    assert updated_empty["task"]["mention_user_ids"] == []

    # 3. HUMAN_A is blocked from @-mentioning OWNER_QQ or HUMAN_B on create and update.
    for bad_target in (OWNER_QQ, HUMAN_B):
        deny_create = await _call(
            "schedule_task_create",
            {
                "title": "代@他人",
                "reminder_text": "测试",
                "delay_seconds": 300,
                "mention_user_ids": [bad_target],
            },
            ctx_a,
        )
        assert deny_create["ok"] is False
        assert deny_create["error"] == "third_party_mention_forbidden"

        deny_update = await _call(
            "schedule_task_update",
            {"task_id": task_a_id, "mention_user_ids": [HUMAN_A, bad_target]},
            ctx_a,
        )
        assert deny_update["ok"] is False
        assert deny_update["error"] == "third_party_mention_forbidden"

    # 4. HUMAN_B is blocked from updating or cancelling HUMAN_A's task.
    deny_b_upd = await _call(
        "schedule_task_update",
        {"task_id": task_a_id, "title": "越权修改"},
        ctx_b,
    )
    assert deny_b_upd["ok"] is False
    assert deny_b_upd["error"] == "task_owner_mismatch"

    deny_b_cancel = await _call(
        "schedule_task_cancel",
        {"task_id": task_a_id},
        ctx_b,
    )
    assert deny_b_cancel["ok"] is False
    assert deny_b_cancel["error"] == "task_owner_mismatch"

    # 5. Verified owner can manage HUMAN_A's task and @ another human member.
    owner_upd = await _call(
        "schedule_task_update",
        {"task_id": task_a_id, "mention_user_ids": [HUMAN_A, HUMAN_B]},
        ctx_owner,
    )
    assert owner_upd["ok"] is True
    assert owner_upd["task"]["mention_user_ids"] == [HUMAN_A, HUMAN_B]

    owner_task = await _call(
        "schedule_task_create",
        {
            "title": "主人提醒",
            "reminder_text": "喊B起来",
            "delay_seconds": 300,
            "mention_user_ids": [HUMAN_B],
        },
        ctx_owner,
    )
    assert owner_task["ok"] is True
    assert owner_task["mention_user_ids"] == [HUMAN_B]

    # HUMAN_A cannot cancel owner's task.
    deny_a_cancel_owner = await _call(
        "schedule_task_cancel",
        {"task_id": owner_task["task_id"]},
        ctx_a,
    )
    assert deny_a_cancel_owner["ok"] is False
    assert deny_a_cancel_owner["error"] == "task_owner_mismatch"

    # Owner can cancel HUMAN_A's task, and HUMAN_A can cancel a task they own.
    owner_cancel_a = await _call("schedule_task_cancel", {"task_id": task_a_id}, ctx_owner)
    assert owner_cancel_a["ok"] is True
    assert owner_cancel_a["status"] == "cancelled"

    own_task_a2 = await _call(
        "schedule_task_create",
        {"title": "A的自建任务", "reminder_text": "喝水", "delay_seconds": 300},
        ctx_a,
    )
    self_cancel = await _call("schedule_task_cancel", {"task_id": own_task_a2["task_id"]}, ctx_a)
    assert self_cancel["ok"] is True
    assert self_cancel["status"] == "cancelled"


@pytest.mark.asyncio
async def test_preview_preserves_real_task_history_and_permissions(tmp_path):
    response = _emit_reply_response([{"text": "准备出发"}])
    provider = _ScriptedProvider([response, response])
    stack = _build_engine_stack(tmp_path, provider, outbound_enabled=True,
                                scheduler_overrides={"allow_owner_group": True})
    store, daemon = stack["sched_store"], stack["daemon"]
    try:
        task = store.create_task(
            session_key=f"group:{GROUP_ID}", creator_user_id=OWNER_QQ,
            title="集合", reminder_text="准备出发", due_at=time.time() + 3600,
            mention_user_ids=[OWNER_QQ],
        )
        result = await daemon.trigger_task_now(task.task_id, dry_run_override=True)
        assert result["status"] == "preview"
        assert result["bubbles_emitted"][0]["at_user_ids"] == [OWNER_QQ]
        assert result["bubbles_delivered"][0]["status"] == "dry_run"
        assert {spec.name for spec in provider.calls[0]["tools"]} == {"emit_reply", "stay_silent"}
        assert not stack["sent_live"] and not stack["sent_forward"]
        assert store.get_task(task.task_id) == task
        assert not stack["event_store"].list_events(task.session_key)
        assert daemon.status()["fires_succeeded"] == 0

        stack["config"].scheduler.allow_owner_group = False
        denied = await daemon.trigger_task_now(task.task_id, dry_run_override=True)
        assert denied["status"] == "revoked"
        assert denied["task_id"] == task.task_id
        assert store.get_task(task.task_id) == task and len(provider.calls) == 1

        stack["config"].scheduler.allow_owner_group = True
        real = await daemon.trigger_task_now(task.task_id, dry_run_override=False)
        assert real["status"] == "succeeded" and len(stack["sent_live"]) == 1
        assert store.get_task(task.task_id).fire_count == 1
    finally:
        await stack["session_manager"].close_all()
        stack["db"].close()


@pytest.mark.asyncio
async def test_cancel_during_inference_blocks_delivery_and_late_writebacks(tmp_path):
    started, resume = asyncio.Event(), asyncio.Event()

    class PausedProvider(_ScriptedProvider):
        async def chat(self, *args, **kwargs):
            started.set()
            await resume.wait()
            return await super().chat(*args, **kwargs)

    provider = PausedProvider([_emit_reply_response([{"text": "提醒"}])])
    stack = _build_engine_stack(tmp_path, provider, outbound_enabled=True)
    store, daemon = stack["sched_store"], stack["daemon"]
    try:
        now = time.time()
        tasks = [
            store.create_task(
                session_key=f"private:{OWNER_QQ}", creator_user_id=OWNER_QQ,
                title="周期提醒", reminder_text="休息", due_at=now - delta, now_ts=now - 60,
                schedule_kind="interval", recurrence_rule={"interval_seconds": 600},
            )
            for delta in (2, 1)
        ]
        tick = asyncio.create_task(daemon.run_once(now_ts=now))
        await asyncio.wait_for(started.wait(), timeout=3)
        for task in tasks:
            assert store.get_task(task.task_id).status == "firing"
            store.cancel_task(task.task_id)
        resume.set()
        result = await asyncio.wait_for(tick, timeout=3)
        assert result["cancelled"] == 2 and result["succeeded"] == result["failed"] == 0
        assert not stack["sent_live"] and len(provider.calls) == 1
        for task in tasks:
            cancelled = store.get_task(task.task_id)
            assert cancelled.status == "cancelled" and cancelled.fire_count == 0
            assert store.mark_fire_succeeded(task.task_id) == cancelled
            assert store.mark_fire_failed(task.task_id, error="late") == cancelled
            assert store.get_task(task.task_id) == cancelled
    finally:
        resume.set()
        await stack["session_manager"].close_all()
        stack["db"].close()


@pytest.mark.asyncio
async def test_silent_reminder_does_not_count_as_delivered(tmp_path):
    silent = LLMResponse(tool_calls=[LLMToolCall(id="quiet", name="stay_silent", arguments="{}")])
    stack = _build_engine_stack(tmp_path, _ScriptedProvider([silent]))
    try:
        task = stack["sched_store"].create_task(
            session_key=f"private:{OWNER_QQ}", creator_user_id=OWNER_QQ,
            title="提醒", reminder_text="喝水", due_at=time.time() + 60,
        )
        result = await stack["daemon"].trigger_task_now(task.task_id)
        assert result["status"] == "delivery_failed"
        assert result["error"] == "no_delivery_receipt:stay_silent"
        assert result["task"].status == "failed" and result["task"].fire_count == 0
        assert stack["daemon"].status()["fires_succeeded"] == 0
    finally:
        await stack["session_manager"].close_all()
        stack["db"].close()


@pytest.mark.asyncio
async def test_preview_exception_is_safe_and_delay_overrides_are_isolated(tmp_path, monkeypatch):
    stack = _build_engine_stack(
        tmp_path, _ScriptedProvider([]), scheduler_overrides={"fallback_on_llm_error": False},
    )
    store, daemon = stack["sched_store"], stack["daemon"]
    cfg = stack["config"]
    cfg.engine.bubble_delay_min_s, cfg.engine.bubble_delay_max_s = 1.0, 2.0
    seen = []

    async def fail_preview(self, task, **kwargs):
        seen.append((self.config.bubble_delay_min_s, self.config.bubble_delay_max_s))
        raise RuntimeError("sensitive provider detail")

    monkeypatch.setattr(SessionManager, "run_scheduled_task", fail_preview)
    try:
        task = store.create_task(
            session_key=f"private:{OWNER_QQ}", creator_user_id=OWNER_QQ,
            title="提醒", reminder_text="喝水", due_at=time.time() + 60,
        )
        result = await daemon.trigger_task_now(task.task_id, dry_run_override=True)
        assert result["ok"] is False and result["status"] == "preview_failed"
        assert result["dry_run"] is True and result["task_id"] == task.task_id
        assert result["error"] and "sensitive provider detail" not in str(result)
        assert seen == [(0.0, 0.0)]
        assert (cfg.bubble_delay_min_s, cfg.bubble_delay_max_s) == (1.0, 2.0)
        assert store.get_task(task.task_id) == task
        assert daemon.status()["fires_failed"] == 0
    finally:
        await stack["session_manager"].close_all()
        stack["db"].close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["exception", "turn_error", "delivery_failed"])
async def test_cancel_at_failure_writeback_suppresses_failure(tmp_path, monkeypatch, failure):
    stack = _build_engine_stack(tmp_path, _ScriptedProvider([]))
    store, daemon = stack["sched_store"], stack["daemon"]
    mark_failed = store.mark_fire_failed

    def cancel_then_fail(task_id, **kwargs):
        store.cancel_task(task_id)
        return mark_failed(task_id, **kwargs)

    async def fail_task(task, **kwargs):
        if failure == "exception":
            raise RuntimeError("failed")
        return SimpleNamespace(
            action_taken="error" if failure == "turn_error" else "stay_silent",
            bubbles=[],
            trace=SimpleNamespace(trace_id="test", error="failed", bubbles_delivered=[], shadow_mode=True),
        )

    monkeypatch.setattr(store, "mark_fire_failed", cancel_then_fail)
    monkeypatch.setattr(stack["session_manager"], "run_scheduled_task", fail_task)
    try:
        task = store.create_task(
            session_key=f"private:{OWNER_QQ}", creator_user_id=OWNER_QQ,
            title="提醒", reminder_text="喝水", due_at=time.time() + 60,
        )
        before = daemon.status()
        result = await daemon.trigger_task_now(task.task_id)
        assert result["status"] == result["task"].status == "cancelled"
        assert daemon.status()["fires_failed"] == 0
        assert daemon.status()["last_error"] == before["last_error"]
    finally:
        await stack["session_manager"].close_all()
        stack["db"].close()

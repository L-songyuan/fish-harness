"""Comprehensive tests for all 7 real-world Harness fixes (P0/P1/P2), 7-stage telemetry probes,
and the `fish-harness diagnose` CLI subcommand.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import httpx
import pytest
from PIL import Image, ImageDraw

from fish_harness.app import FishHarnessApp, _is_trivial_claim, _merge_profile_summary
from fish_harness.cli import _configure_logging, main as cli_main
from fish_harness.config import ChatProviderConfig, HarnessConfig
from fish_harness.engine.loop import AgentLoop, InMemoryEventStore
from fish_harness.engine.sleep_time import SleepTimeDaemon
from fish_harness.engine.sq_eq import (
    OutboundDeliveryWorker,
    SessionActor,
    evaluate_pre_gate,
)
from fish_harness.engine.surface import SurfaceBuilder
from fish_harness.llm.provider import DeepSeekProvider, StreamCancelledError
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.onebot import (
    OneBotActions,
    OneBotGateway,
    OneBotOutboundCodec,
    slice_long_image,
)
from fish_harness.store.db import HarnessDB
from fish_harness.store.events import SessionEventStore
from fish_harness.store.telemetry import (
    EVENT_DELIVERY_OUTCOME,
    EVENT_GATE_DECISION,
    EVENT_INGRESS_DECODED,
    EVENT_LLM_CALL,
    EVENT_ONEBOT_WS,
    EVENT_QUALITY_SIGNAL,
    EVENT_SLEEP_CONSOLIDATION,
    EVENT_TOOL_OUTCOME,
    EVENT_TURN_WATERFALL,
    TelemetryStore,
)
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.builtin_web import register_web_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import (
    BubbleSpec,
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
    MediaAttachment,
    PeerBotInfo,
    PersonProfileSummary,
    PinnedFact,
    QuoteInfo,
    SessionEvent,
    SessionKey,
    SurfaceCompaction,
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
        "alias_names": ["FishBot"],
        "allowed_group_ids": [GROUP_ID],
        "peer_bots": [PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_QQ, nickname="PeerBot")],
        "outbound_enabled": False,
        "debounce_group_seconds": 0.02,
        "debounce_at_bot_seconds": 0.02,
        "debounce_private_seconds": 0.02,
        "debounce_bare_image_seconds": 0.03,
        "bubble_delay_min_s": 0.0,
        "bubble_delay_max_s": 0.0,
    }
    defaults.update(overrides)
    return HarnessConfig(**defaults)


def _make_inbound(
    *,
    msg_id: str,
    sender_id: str = HUMAN_A,
    sender_name: str = "Alice",
    sender_role: str = "human",
    text: str = "你好",
    mentions_bot: bool = False,
    chat_type: str = "group",
    chat_id: str = GROUP_ID,
    attachments: Sequence[MediaAttachment] = (),
    quote: QuoteInfo | None = None,
    timestamp: float | None = None,
) -> InboundEvent:
    sk = SessionKey(chat_type=chat_type, chat_id=chat_id)  # type: ignore[arg-type]
    return InboundEvent(
        event_id=f"ev_{msg_id}",
        msg_id=msg_id,
        session_key=sk,
        sender_id=sender_id,
        sender_name=sender_name,
        sender_role=sender_role,  # type: ignore[arg-type]
        timestamp=time.time() if timestamp is None else timestamp,
        text=text,
        mentions_bot=mentions_bot,
        attachments=list(attachments),
        quote=quote,
    )


def _make_png(size: tuple[int, int], color: tuple[int, int, int] = (230, 235, 245)) -> bytes:
    img = Image.new("RGB", size, color)
    draw = ImageDraw.Draw(img)
    for y in range(0, size[1], 300):
        draw.line([(0, y), (size[0] - 1, y)], fill=(190, 200, 215), width=2)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_b64(color: tuple[int, int, int] = (200, 100, 60)) -> str:
    img = Image.new("RGB", (64, 64), color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _count_image_urls(messages: Sequence[LLMMessage]) -> int:
    return sum(
        1
        for m in messages
        if isinstance(m.content, list)
        for p in m.content
        if isinstance(p, dict) and p.get("type") == "image_url"
    )


# ---------------------------------------------------------------------------
# 1. [P0-1] Frozen KV-Cache image_cutoff_seq & Exact Cliff Attribution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_1_kv_cache_cutoff_frozen_on_hot_turns_and_prunes_only_at_compaction_or_cold_idle(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(tmp_path, recent_image_turns_keep=2)
    db = HarnessDB(cfg.db_path)
    try:
        telemetry = TelemetryStore(db)
        store = SessionEventStore(db)
        reg = ToolRegistry(telemetry=telemetry)
        register_action_tools(reg, config=cfg, telemetry=telemetry)
        reg.freeze()

        seen_surfaces: list[list[LLMMessage]] = []

        class RecordingProvider:
            async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
                seen_surfaces.append(list(messages))
                return LLMResponse(
                    reasoning_content="ok",
                    tool_calls=[
                        LLMToolCall(
                            id=f"c_{len(seen_surfaces)}",
                            name="emit_reply",
                            arguments=json.dumps({"bubbles": [{"text": f"收到第{len(seen_surfaces)}张"}]}),
                        )
                    ],
                    usage=LLMUsage(prompt_tokens=3000, cached_tokens=2850, completion_tokens=40),
                    ttft_ms=120.0,
                    total_ms=260.0,
                    model="demo-chat",
                )

        pinned = [PinnedFact(fact_id="p1", session_key=f"group:{GROUP_ID}", key="规则", content="保持友好", created_at=1.0)]
        loop = AgentLoop(
            cfg,
            RecordingProvider(),  # type: ignore[arg-type]
            reg,
            event_store=store,
            pinned_facts_loader=lambda _sk: pinned,
            telemetry=telemetry,
            cold_idle_prune_seconds=1800.0,
        )
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

        # 5 hot turns (10s apart), each with an image -> cutoff MUST stay frozen at 0 (zero mid-prefix busts!)
        base_ts = time.time() - 50.0
        for i in range(1, 6):
            img = MediaAttachment(media_id=f"hot_img_{i}", kind="image", mime_type="image/jpeg", data_b64=_make_jpeg_b64((i * 40, 60, 80)))
            ev = _make_inbound(msg_id=f"m_hot_{i}", text=f"第{i}张图", attachments=[img], timestamp=base_ts + i * 10.0)
            await loop.run_turn(sk, [ev], trigger_reason="human_group_photo")

        # All 5 hot turns retained every image without mid-prefix mutation!
        assert [_count_image_urls(s) for s in seen_surfaces] == [1, 2, 3, 4, 5]
        # Exact prefix immutability across consecutive hot turns:
        for i in range(1, 5):
            prev_len = len(seen_surfaces[i - 1])
            assert [m.model_dump() for m in seen_surfaces[i][:prev_len]] == [
                m.model_dump() for m in seen_surfaces[i - 1]
            ]

        wf_events = telemetry.list_events(event_type=EVENT_TURN_WATERFALL, ascending=True)
        assert len(wf_events) == 5
        for wf in wf_events:
            p = wf["payload"]
            assert len(p.get("system_prompt_sha8", "")) == 8
            assert len(p.get("pinned_facts_sha8", "")) == 8
            assert p.get("pruned_image_events", 0) == 0

        # Add a compaction covering the first 6 seqs -> Turn 6 advances cutoff strictly to compaction.end_seq!
        store.add_compaction(
            SurfaceCompaction(
                compaction_id="cmp_1",
                session_key=sk,
                start_seq=1,
                end_seq=6,
                summary_text="早期图片已摘要",
                created_at=time.time(),
                token_estimate=40,
            )
        )
        ev6 = _make_inbound(msg_id="m_hot_6", text="压缩后继续", timestamp=time.time())
        await loop.run_turn(sk, [ev6], trigger_reason="ambient_human_group")
        assert loop._session_image_cutoff[sk.canonical] == 6

        # Simulate cold idle (>= 30min) by backdating stored event timestamps by 2000s -> prunes once while cold!
        with db.transaction() as conn:
            conn.execute("UPDATE session_events SET timestamp = timestamp - 2000.0 WHERE session_key = ?", (sk.canonical,))
        ev7 = _make_inbound(msg_id="m_cold_7", text="隔了半小时回来", timestamp=time.time())
        await loop.run_turn(sk, [ev7], trigger_reason="ambient_human_group")
        cutoff_after_cold = loop._session_image_cutoff[sk.canonical]
        assert cutoff_after_cold > 6
        assert _count_image_urls(seen_surfaces[-1]) <= 2
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. [P0-2] Ambient Preemption Past Grace Window & Gate Decision Telemetry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_2_uncommitted_ambient_cancels_past_grace_and_records_gate_decisions(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(
        tmp_path,
        group_talk_value=1.0,
        ambient_rate_max_turns=6,
        ambient_post_reply_cooldown_s=0.0,
    )
    db = HarnessDB(cfg.db_path)
    try:
        telemetry = TelemetryStore(db)
        reg = ToolRegistry(telemetry=telemetry)
        register_action_tools(reg, config=cfg, telemetry=telemetry)
        reg.freeze()

        call1_started = asyncio.Event()
        call1_cancelled = asyncio.Event()
        seen_user_texts: list[str] = []

        class SlowCancelAwareProvider:
            def __init__(self) -> None:
                self.n = 0

            async def chat(
                self,
                messages: Sequence[LLMMessage],
                *,
                cancel_event: asyncio.Event | None = None,
                **kwargs: Any,
            ) -> LLMResponse:
                self.n += 1
                seen_user_texts.append(" ".join(str(m.content) for m in messages if m.role == "user"))
                if self.n == 1:
                    call1_started.set()
                    assert cancel_event is not None
                    await asyncio.wait_for(cancel_event.wait(), timeout=2.0)
                    call1_cancelled.set()
                    raise StreamCancelledError("aborted SSE")
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="c_final",
                            name="emit_reply",
                            arguments=json.dumps({"bubbles": [{"text": "合并一起回啦"}]}),
                        )
                    ]
                )

        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        loop = AgentLoop(cfg, SlowCancelAwareProvider(), reg, event_store=InMemoryEventStore(), telemetry=telemetry)  # type: ignore[arg-type]
        actor = SessionActor(sk, cfg, loop, preempt_grace_window_s=0.03, telemetry=telemetry)
        try:
            # Passive peer_bot + sticker-only decisions -> gate.decision telemetry
            d_peer = actor.enqueue(_make_inbound(msg_id="p1", sender_id=PEER_BOT_QQ, sender_role="peer_bot", text="bot说"))
            assert d_peer.reason == "peer_bot_passive"
            sticker = MediaAttachment(media_id="stk1", kind="sticker", mime_type="image/png")
            d_stk = actor.enqueue(_make_inbound(msg_id="s1", sender_id=HUMAN_A, text="", attachments=[sticker]))
            assert d_stk.reason == "ambient_sticker_only"

            # Launch uncommitted ambient turn, wait PAST preempt_grace_window_s (0.07s > 0.03s),
            # then another human sends a message -> MUST cancel in-flight SSE immediately!
            actor.enqueue(_make_inbound(msg_id="amb_1", sender_id=HUMAN_A, text="大家晚上吃啥"))
            await asyncio.wait_for(call1_started.wait(), timeout=2.0)
            await asyncio.sleep(0.07)
            actor.enqueue(_make_inbound(msg_id="amb_2", sender_id=HUMAN_B, text="去吃火锅吧"))
            await asyncio.wait_for(call1_cancelled.wait(), timeout=1.0)
            await actor.wait_idle(timeout=2.0)
        finally:
            await actor.close()

        assert call1_cancelled.is_set()
        assert len(seen_user_texts) == 2
        assert "大家晚上吃啥" in seen_user_texts[1] and "去吃火锅吧" in seen_user_texts[1]

        # Part B: Direct @bot past grace window skips preemption and emits preempt_skipped gate telemetry!
        at_started = asyncio.Event()
        release_at = asyncio.Event()

        class SlowAtProvider:
            async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
                if not at_started.is_set():
                    at_started.set()
                    await asyncio.wait_for(release_at.wait(), timeout=2.0)
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="c_at",
                            name="emit_reply",
                            arguments=json.dumps({"bubbles": [{"text": "在呢"}]}),
                        )
                    ]
                )

        loop2 = AgentLoop(cfg, SlowAtProvider(), reg, event_store=InMemoryEventStore(), telemetry=telemetry)  # type: ignore[arg-type]
        actor2 = SessionActor(sk, cfg, loop2, preempt_grace_window_s=0.03, telemetry=telemetry)
        try:
            actor2.enqueue(_make_inbound(msg_id="at_1", sender_id=HUMAN_A, text="@FishBot 问个事", mentions_bot=True))
            await asyncio.wait_for(at_started.wait(), timeout=2.0)
            await asyncio.sleep(0.07)
            actor2.enqueue(_make_inbound(msg_id="at_2", sender_id=HUMAN_A, text="补充下", mentions_bot=True))
            release_at.set()
            await actor2.wait_idle(timeout=2.0)
        finally:
            await actor2.close()

        gate_evs = telemetry.list_events(event_type=EVENT_GATE_DECISION, limit=50)
        reasons = {e["payload"].get("reason") for e in gate_evs}
        assert {"peer_bot_passive", "ambient_sticker_only", "ambient_human_group", "at_bot", "preempt_skipped"} <= reasons
        skip_ev = next(e for e in gate_evs if e["payload"].get("reason") == "preempt_skipped")
        assert skip_ev["payload"]["elapsed_s"] >= 0.03
        assert skip_ev["payload"]["grace_s"] == 0.03
        assert skip_ev["payload"]["committed"] is False
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. [P0-3] & [P1-1] Sleep-Time Canonical person_id, Vectorization, Peer-Bot Exclusion & Rollover
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p0_3_and_p1_1_sleep_time_canonical_person_id_embedding_peer_bot_exclusion_and_rollover(
    tmp_path: Path,
) -> None:
    # Unit test bounded rollover & trivial claim filter
    assert _is_trivial_claim("k", "") is True
    assert _is_trivial_claim("k", "user_uid") is True
    assert _is_trivial_claim("k", "lyria4") is True
    assert _is_trivial_claim("k", "短") is True
    assert _is_trivial_claim("coffee", "Alice 喜欢喝手冲浅烘咖啡") is False

    merged = ""
    any_trunc = False
    for i in range(18):
        merged, trunc = _merge_profile_summary(merged, f"喜欢第{i}种风格的手冲豆子", max_chars=260, max_bullets=6)
        any_trunc = any_trunc or trunc
    assert any_trunc is True
    assert len(merged) <= 260
    assert "第17种" in merged
    assert "第0种" not in merged  # Oldest bullets rolled off cleanly instead of freezing new updates!

    # End-to-end FishHarnessApp Sleep-Time test with fake embedding client + fake LLM provider
    class FakeEmbeddingClient:
        async def embed_one(self, text: str, *, lane: str = "background") -> list[float]:
            assert lane == "background"
            return [0.6, 0.8, 0.0, 0.0]

    class FakeSleepProvider:
        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            payload = {
                "episode_title": "咖啡与工具讨论",
                "episode_summary": "Alice 分享了自己喜欢浅烘手冲咖啡。",
                "keywords": ["咖啡", "手冲"],
                "claims": [
                    {
                        "scope_type": "person",
                        "fact_key": "coffee_pref",
                        "value_text": "Alice 喜欢喝耶加雪菲手冲咖啡",
                        "subject_uid": HUMAN_A,
                        "authority": "direct_user",
                        "confidence": 0.9,
                    },
                    {
                        "scope_type": "person",
                        "fact_key": "junk",
                        "value_text": "user_uid",
                        "subject_uid": "user_uid",
                    },
                    {
                        "scope_type": "person",
                        "fact_key": "unmapped_fact",
                        "value_text": "未建档群友提到了喜欢打羽毛球",
                        "subject_uid": "599999",
                    },
                ],
                "profile_updates": [
                    {
                        "user_id": HUMAN_A,
                        "canonical_name": "Alice",
                        "add_aliases": ["小爱"],
                        "summary_delta": "喜欢喝手冲咖啡\nAlice是FishBot的主人",
                    },
                    {
                        "user_id": PEER_BOT_QQ,
                        "canonical_name": "PeerBot",
                        "add_aliases": ["友鱼"],
                        "summary_delta": "不应该被写入画像的同群机器人",
                    },
                ],
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                usage=LLMUsage(prompt_tokens=400, completion_tokens=150),
            )

    cfg = _make_cfg(tmp_path, sleep_time_idle_seconds=0.0)
    app = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=FakeSleepProvider(),  # type: ignore[arg-type]
        embedding_client=FakeEmbeddingClient(),  # type: ignore[arg-type]
    )
    try:
        # Pre-create canonical profile for HUMAN_A with a 32-hex style person_id (like migrated MaiBot DBs)
        canonical_pid = "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4"
        app.memory_engine.upsert_person_profile(
            person_id=canonical_pid,
            user_id=HUMAN_A,
            canonical_name="Alice",
            profile_text="- 群里常见技术群友",
        )
        # Pre-create a legacy peer_bot profile to confirm loop.py also excludes it during enrichment!
        app.memory_engine.upsert_person_profile(
            person_id="peer_legacy_pid",
            user_id=PEER_BOT_QQ,
            canonical_name="PeerBot",
            profile_text="- 旧的机器人画像",
        )

        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        app.event_store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=time.time() - 60.0,
                payload={
                    "events": [
                        _make_inbound(msg_id="m_slp_1", sender_id=HUMAN_A, text="我超爱喝耶加雪菲手冲咖啡").model_dump(),
                        _make_inbound(
                            msg_id="m_slp_2",
                            sender_id=PEER_BOT_QQ,
                            sender_name="PeerBot",
                            sender_role="peer_bot",
                            text="我也知道耶加雪菲",
                        ).model_dump(),
                    ]
                },
            )
        )

        # Verify AgentLoop._load_enrichment_bounded excludes peer_bot profile!
        _, loaded_profiles, _ = await app.agent_loop._load_enrichment_bounded(
            sk,
            [
                _make_inbound(msg_id="m_enr_1", sender_id=HUMAN_A, text="hi"),
                _make_inbound(msg_id="m_enr_2", sender_id=PEER_BOT_QQ, sender_role="peer_bot", text="bot"),
            ],
        )
        assert [p.user_id for p in loaded_profiles] == [HUMAN_A]

        # Run Sleep-Time consolidation!
        res = await app.run_sleep_time_now(session_key=sk.canonical)
        assert res["consolidated"] is True
        assert res["claims_added"] == 2  # "user_uid" junk filtered!
        assert res["claims_embedded_count"] == 2  # Both persisted claims vectorized!
        assert res["claims_unmapped_person_id_count"] == 1  # 599999 has no profile
        assert res["profiles_updated_count"] == 1  # peer_bot excluded!
        assert res["episodes_added"] == 1

        # Verify DB person_id matches canonical_pid (NOT raw QQ UID!) and vectors exist!
        rows = app.db.connect().execute(
            "SELECT entry_id, person_id, content FROM memory_entries WHERE source = 'sleep_time'"
        ).fetchall()
        assert len(rows) == 2
        alice_row = next(r for r in rows if "耶加雪菲" in str(r["content"]))
        assert str(alice_row["person_id"]) == canonical_pid
        vec_cnt = app.db.connect().execute(
            "SELECT COUNT(*) FROM memory_vectors WHERE entry_id IN (?, ?)",
            (rows[0]["entry_id"], rows[1]["entry_id"]),
        ).fetchone()[0]
        assert vec_cnt == 2

        # Verify non-owner ownership claim was stripped and peer_bot profile was NOT modified!
        alice_prof = app.memory_engine.get_person_profile(HUMAN_A)
        assert alice_prof is not None
        assert "手冲咖啡" in alice_prof["profile_text"]
        assert "主人" not in alice_prof["profile_text"]
        peer_prof = app.memory_engine.get_person_profile(PEER_BOT_QQ)
        assert peer_prof is not None
        assert "不应该被写入" not in peer_prof["profile_text"]

        # Verify sleep.consolidation telemetry event recorded!
        sleep_evs = app.telemetry.list_events(event_type=EVENT_SLEEP_CONSOLIDATION)
        assert len(sleep_evs) == 1
        sp = sleep_evs[0]["payload"]
        assert sp["claims_added"] == 2
        assert sp["claims_embedded_count"] == 2
        assert sp["claims_unmapped_person_id_count"] == 1
        assert sp["profiles_updated_count"] == 1
    finally:
        await app.stop()


# ---------------------------------------------------------------------------
# 4. [P1-3] Ambient Post-Reply Cooldown & Bypass Rules
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p1_3_ambient_post_reply_cooldown_and_bypass_rules(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, group_talk_value=1.0, ambient_rate_max_turns=6)
    assert cfg.ambient_post_reply_cooldown_s == 12.0
    assert cfg.telemetry_enabled is True
    assert cfg.telemetry_retention_days == 30
    assert cfg.telemetry_max_rows == 200_000
    assert "ambient_post_reply_cooldown_s = 12.0" in HarnessConfig.render_starter_toml()
    assert "telemetry_enabled = true" in HarnessConfig.render_starter_toml()
    assert cfg.to_safe_dict()["engine"]["ambient_post_reply_cooldown_s"] == 12.0

    now = 1000.0
    # Within 12s of an ambient reply -> trailing ambient chatter buffered passively!
    d_cool = evaluate_pre_gate(
        _make_inbound(msg_id="c1", text="哈哈确实"),
        cfg,
        now_mono=now,
        last_ambient_reply_mono=now - 5.0,
    )
    assert d_cool.action == "passive_buffer"
    assert d_cool.reason == "ambient_post_reply_cooldown"

    # Past 12s -> ambient wakes normally!
    d_after = evaluate_pre_gate(
        _make_inbound(msg_id="c2", text="聊点别的"),
        cfg,
        now_mono=now,
        last_ambient_reply_mono=now - 13.0,
    )
    assert d_after.action == "wake" and d_after.reason == "ambient_human_group"

    # @bot, reply_to_bot, human_group_photo, and private chat ALL bypass cooldown immediately!
    assert evaluate_pre_gate(
        _make_inbound(msg_id="b1", text="@FishBot 帮我看下", mentions_bot=True),
        cfg,
        now_mono=now,
        last_ambient_reply_mono=now - 1.0,
    ).action == "wake"
    assert evaluate_pre_gate(
        _make_inbound(msg_id="b2", text="展开讲讲", quote=QuoteInfo(msg_id="bot1", sender_id=BOT_QQ, sender_role="self")),
        cfg,
        now_mono=now,
        last_ambient_reply_mono=now - 1.0,
    ).action == "wake"
    photo = MediaAttachment(media_id="ph1", kind="image", mime_type="image/jpeg")
    assert evaluate_pre_gate(
        _make_inbound(msg_id="b3", text="", attachments=[photo]),
        cfg,
        now_mono=now,
        last_ambient_reply_mono=now - 1.0,
    ).action == "wake"
    assert evaluate_pre_gate(
        _make_inbound(msg_id="b4", chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="私聊"),
        cfg,
        now_mono=now,
        last_ambient_reply_mono=now - 1.0,
    ).action == "wake"

    # SessionActor integration: stay_silent does NOT activate cooldown, emit_reply DOES activate cooldown!
    class SilentThenReplyProvider:
        def __init__(self) -> None:
            self.n = 0

        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                return LLMResponse(tool_calls=[LLMToolCall(id="s1", name="stay_silent", arguments='{"reason":"闲聊"}')])
            return LLMResponse(tool_calls=[LLMToolCall(id="r1", name="emit_reply", arguments='{"bubbles":[{"text":"哈哈不错"}]}')])

    reg = ToolRegistry()
    register_action_tools(reg, config=cfg)
    reg.freeze()
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    loop = AgentLoop(cfg, SilentThenReplyProvider(), reg, event_store=InMemoryEventStore())  # type: ignore[arg-type]
    actor = SessionActor(sk, cfg, loop)
    try:
        # Turn 1: stay_silent -> NO cooldown
        d1 = actor.enqueue(_make_inbound(msg_id="a1", text="今晚吃啥"))
        assert d1.action == "wake"
        await actor.wait_idle(timeout=2.0)

        # Turn 2: immediately wakes and replies!
        d2 = actor.enqueue(_make_inbound(msg_id="a2", sender_id=HUMAN_B, text="吃火锅"))
        assert d2.action == "wake"
        await actor.wait_idle(timeout=2.0)

        # Turn 3: immediately after ambient reply -> buffered by cooldown!
        d3 = actor.enqueue(_make_inbound(msg_id="a3", sender_id=HUMAN_A, text="附议附议"))
        assert d3.action == "passive_buffer"
        assert d3.reason == "ambient_post_reply_cooldown"
    finally:
        await actor.close()


# ---------------------------------------------------------------------------
# 5. [P1-4] Long-Image Tiling Uniform Overlap (No 88% Tail Overlap!)
# ---------------------------------------------------------------------------


def test_p1_4_long_image_tiling_uniform_overlap_eliminates_88pct_tail() -> None:
    # Exact live bug dimensions from #115: 1260x2800 previously yielded 88% overlap on tiles 2 vs 3!
    img_2800 = _make_png((1260, 2800))
    res_2800 = slice_long_image(img_2800)
    assert res_2800 is not None
    assert res_2800.total_tiles == 3
    overlaps_2800 = [
        res_2800.tiles[i - 1].box[3] - res_2800.tiles[i].box[1]
        for i in range(1, len(res_2800.tiles))
    ]
    assert max(overlaps_2800) - min(overlaps_2800) <= 2
    assert res_2800.tile_max_overlap_ratio <= 0.50  # Reduced from 0.88 -> 0.50 (theoretical minimum for 3x1400 on 2800)!

    # Tall 1080x4200 screenshot: balanced ~18% overlap across all junctions!
    img_4200 = _make_png((1080, 4200))
    res_4200 = slice_long_image(img_4200)
    assert res_4200 is not None
    overlaps_4200 = [
        res_4200.tiles[i - 1].box[3] - res_4200.tiles[i].box[1]
        for i in range(1, len(res_4200.tiles))
    ]
    assert max(overlaps_4200) - min(overlaps_4200) <= 2
    assert 0.12 <= res_4200.tile_max_overlap_ratio <= 0.30


# ---------------------------------------------------------------------------
# 6. [P2-1] quote_msg_id Validation, web_search Error Detail, OneBot WARNING & ISO Logs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p2_1_quote_msg_id_validation_web_search_detail_onebot_warning_and_iso_logs(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = _make_cfg(tmp_path)
    db = HarnessDB(cfg.db_path)
    try:
        telemetry = TelemetryStore(db)
        reg = ToolRegistry(telemetry=telemetry)
        register_action_tools(reg, config=cfg, telemetry=telemetry)

        async def failing_backend(_q: str, _n: int) -> list[dict[str, Any]]:
            raise RuntimeError("Upstream connect reset api_key=SECRET_SHOULD_HIDE_999")

        register_web_tools(reg, config=cfg, search_backends={"exa": failing_backend})
        reg.freeze()

        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        ctx = ToolContext(
            session_key=sk,
            turn_id="t_p2",
            trace_id="tr_p2_1",
            inbound_batch=[_make_inbound(msg_id="893926074", text="帮我查一下")],
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_QQ},
            peer_bot_msg_ids={"peer_999"},
            extra={"recent_msg_ids": {"893926074", "893926000"}},
        )

        # 1) Hallucinated quote_msg_id is gracefully dropped & emits quote_msg_id_dropped quality signal!
        res_drop = await reg.execute(
            LLMToolCall(
                id="c_drop",
                name="emit_reply",
                arguments=json.dumps({"bubbles": [{"text": "回答你", "quote_msg_id": "893095034"}]}),
            ),
            ctx,
        )
        assert not res_drop.is_error
        assert res_drop.payload is not None
        assert res_drop.payload["bubbles"][0]["quote_msg_id"] is None
        out_drop = json.loads(res_drop.output)
        assert out_drop["dropped_quote_msg_ids"] == ["893095034"]
        q_sigs = telemetry.list_events(event_type=EVENT_QUALITY_SIGNAL, code="quote_msg_id_dropped")
        assert len(q_sigs) == 1
        assert q_sigs[0]["payload"]["details"]["quote_msg_id"] == "893095034"

        # 2) Valid known quote_msg_id is preserved; peer-bot quote_msg_id is still hard-blocked!
        res_ok = await reg.execute(
            LLMToolCall(
                id="c_ok",
                name="emit_reply",
                arguments=json.dumps({"bubbles": [{"text": "精准引用", "quote_msg_id": "893926074"}]}),
            ),
            ctx,
        )
        assert not res_ok.is_error
        assert res_ok.payload is not None
        assert res_ok.payload["bubbles"][0]["quote_msg_id"] == "893926074"

        res_peer = await reg.execute(
            LLMToolCall(
                id="c_peer",
                name="emit_reply",
                arguments=json.dumps({"bubbles": [{"text": "错引用", "quote_msg_id": "peer_999"}]}),
            ),
            ctx,
        )
        assert res_peer.is_error is True
        assert json.loads(res_peer.output)["error"] == "peer_bot_target_forbidden"

        # 3) web_search preserves sanitized truncated error detail instead of bare "RuntimeError"!
        res_ws = await reg.execute(
            LLMToolCall(id="c_ws", name="web_search", arguments='{"query":"python 3.13"}'),
            ctx,
        )
        assert res_ws.is_error is True
        ws_out = json.loads(res_ws.output)
        attempt0 = ws_out["attempts"][0]
        assert attempt0["engine"] == "exa"
        assert attempt0["error"] == "RuntimeError"
        assert "Upstream connect reset" in attempt0["detail"]
        assert "SECRET_SHOULD_HIDE_999" not in attempt0["detail"]

        # 4) OneBotOutboundCodec logs at WARNING with retcode on send failure!
        class FailingTransport:
            outbound_locked = False
            outbound_lock_reason = ""

            async def call_action(self, action_name: str, params: Mapping[str, Any], *, timeout: Optional[float] = None) -> dict[str, Any]:
                return {"status": "failed", "retcode": 1200, "wording": "NTEvent timeout"}

        actions = OneBotActions(FailingTransport(), outbound_enabled=True)  # type: ignore[arg-type]
        outbound = OneBotOutboundCodec(actions)
        with caplog.at_level(logging.WARNING, logger="fish_harness.onebot.outbound"):
            receipt = await outbound.send_bubble(sk, BubbleSpec(text="测试失败日志"))
        assert receipt.status == "failed"
        assert any("retcode=1200" in r.message for r in caplog.records)

        # 5) cli._configure_logging uses ISO date + milliseconds format!
        log_path = tmp_path / "iso_test.log"
        root_logger = logging.getLogger()
        orig_handlers = list(root_logger.handlers)
        orig_level = root_logger.level
        try:
            _configure_logging("INFO", log_file=str(log_path))
            logging.getLogger("fish_harness.test_iso").info("iso-check-line")
            for h in root_logger.handlers:
                h.flush()
        finally:
            for h in list(root_logger.handlers):
                if h not in orig_handlers:
                    root_logger.removeHandler(h)
                    h.close()
            root_logger.handlers[:] = orig_handlers
            root_logger.setLevel(orig_level)

        log_text = log_path.read_text(encoding="utf-8")
        assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} \| INFO", log_text)
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 7. All 7 Structured Telemetry Stages End-to-End + `fish-harness diagnose` CLI
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_all_7_telemetry_stages_end_to_end_and_diagnose_cli(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path, group_talk_value=1.0, ambient_post_reply_cooldown_s=0.0)
    cfg.ensure_runtime_dirs()
    db = HarnessDB(cfg.db_path)
    try:
        telemetry = TelemetryStore(db)
        event_store = SessionEventStore(db)
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

        # Stage 1: ingress.decoded + onebot.ws_event via OneBotGateway
        received_events: list[InboundEvent] = []
        gateway = OneBotGateway(
            cfg,
            on_inbound_event=lambda ev: asyncio.sleep(0, result=received_events.append(ev)),
            telemetry=telemetry,
        )
        # Unapproved group drop
        await gateway._handle_raw_payload(
            {
                "post_type": "message",
                "message_type": "group",
                "group_id": 999999,
                "user_id": int(HUMAN_A),
                "message_id": 1001,
                "message": [{"type": "text", "data": {"text": "未授权群"}}],
            }
        )
        # Approved long image message
        tall_png = _make_png((1080, 4200))
        await gateway._handle_raw_payload(
            {
                "post_type": "message",
                "message_type": "group",
                "group_id": int(GROUP_ID),
                "user_id": int(HUMAN_A),
                "message_id": 1002,
                "sender": {"user_id": int(HUMAN_A), "nickname": "Alice"},
                "message": [
                    {"type": "text", "data": {"text": "看这张长截图"}},
                    {"type": "image", "data": {"base64": base64.b64encode(tall_png).decode("ascii")}},
                ],
            }
        )
        gateway.transport._emit_ws_telemetry("connected")
        assert len(received_events) == 1

        # Stage 3: Real DeepSeekProvider.chat (both foreground & background) emitting llm.call
        def _sse(chunks: list[dict[str, Any]]) -> bytes:
            return ("\n\n".join(f"data: {json.dumps(c, ensure_ascii=False)}" for c in chunks) + "\n\ndata: [DONE]\n\n").encode("utf-8")

        call_counter = 0

        def mock_llm_handler(_req: httpx.Request) -> httpx.Response:
            nonlocal call_counter
            call_counter += 1
            if call_counter == 1:
                # Round 1: 2 parallel read-only tool calls!
                body = _sse(
                    [
                        {
                            "model": "demo-chat",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {"index": 0, "id": "tc1", "type": "function", "function": {"name": "ro_alpha", "arguments": "{}"}},
                                            {"index": 1, "id": "tc2", "type": "function", "function": {"name": "ro_beta", "arguments": "{}"}},
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                        },
                        {
                            "choices": [],
                            "usage": {"prompt_tokens": 2500, "cached_tokens": 2200, "completion_tokens": 40, "prompt_cache_hit_tokens": 2200},
                        },
                    ]
                )
            elif call_counter == 2:
                # Round 2: terminal emit_reply
                body = _sse(
                    [
                        {
                            "model": "demo-chat",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "tc3",
                                                "type": "function",
                                                "function": {
                                                    "name": "emit_reply",
                                                    "arguments": json.dumps({"bubbles": [{"text": "查完啦，长图很清晰"}]}),
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                        },
                        {
                            "choices": [],
                            "usage": {"prompt_tokens": 2600, "cached_tokens": 2400, "completion_tokens": 30, "prompt_cache_hit_tokens": 2400},
                        },
                    ]
                )
            else:
                # Background sleep-time consolidation call
                body = _sse(
                    [
                        {
                            "model": "demo-chat",
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "content": json.dumps(
                                            {
                                                "episode_title": "长图查看",
                                                "episode_summary": "Alice 发了长图。",
                                                "keywords": ["长图"],
                                                "claims": [],
                                                "profile_updates": [],
                                            },
                                            ensure_ascii=False,
                                        )
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                        },
                        {"choices": [], "usage": {"prompt_tokens": 300, "completion_tokens": 60}},
                    ]
                )
            return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})

        sched = ProviderConcurrencyScheduler(max_concurrency=2)
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(mock_llm_handler))
        provider = DeepSeekProvider(
            ChatProviderConfig(name="MockChat", base_url="https://mock.example/v1", model="demo-chat"),
            sched,
            http_client=http_client,
            telemetry=telemetry,
        )

        # Stage 4: ToolRegistry with 2 parallel read-only tools + terminal actions
        reg = ToolRegistry(telemetry=telemetry)
        register_action_tools(reg, config=cfg, telemetry=telemetry)
        reg.register(
            LLMToolSpec(name="ro_alpha", description="alpha", parameters={"type": "object"}, read_only=True),
            lambda _a, _c: ToolExecutionResult(tool_call_id="", name="ro_alpha", output='{"ok":true}'),
        )
        reg.register(
            LLMToolSpec(name="ro_beta", description="beta", parameters={"type": "object"}, read_only=True),
            lambda _a, _c: ToolExecutionResult(tool_call_id="", name="ro_beta", output='{"ok":true}'),
        )
        reg.freeze()

        # This fixture simulates a *delivered* reply followed by a correction.
        # Only the in-memory default sender below runs, never the gateway.
        cfg = cfg.with_overrides(outbound_enabled=True)
        loop = AgentLoop(
            cfg,
            provider,
            reg,
            event_store=event_store,
            on_trace_persisted=db.save_turn_trace,
            telemetry=telemetry,
        )
        actor = SessionActor(
            sk,
            cfg,
            loop,
            OutboundDeliveryWorker(cfg),
            on_turn_finished=lambda _sk, out, dlv: db.save_turn_trace(out.trace) if dlv is not None else None,
            telemetry=telemetry,
        )

        try:
            # Stage 2, 3, 4, 5, 6: enqueue decoded event -> turn -> parallel tools -> waterfall -> delivery!
            actor.enqueue(received_events[0])
            await actor.wait_idle(timeout=3.0)

            # Trigger implicit user correction right after bot reply!
            actor.enqueue(
                _make_inbound(
                    msg_id="1003",
                    sender_id=HUMAN_A,
                    text="你答非所问了",
                    mentions_bot=True,
                )
            )
            # Cancel debounce immediately so we don't trigger a 3rd foreground LLM call
            if actor._debounce_handle is not None:
                actor._debounce_handle.cancel()
                actor._debounce_handle = None
                actor._pending_burst.clear()

            # Stage 7: sleep.consolidation via SleepTimeDaemon (background lane!)
            daemon = SleepTimeDaemon(cfg, provider, event_store, telemetry=telemetry)
            await daemon.consolidate_session(sk, force_compaction_check=False)
        finally:
            await actor.close()
            await http_client.aclose()

        # Verify EVERY SINGLE one of the 7 canonical telemetry stages (+ llm.call + onebot.ws_event) is populated!
        counts = telemetry.get_event_counts()
        assert counts.get(EVENT_INGRESS_DECODED, 0) >= 2
        assert counts.get(EVENT_ONEBOT_WS, 0) >= 1
        assert counts.get(EVENT_GATE_DECISION, 0) >= 2
        assert counts.get(EVENT_LLM_CALL, 0) >= 3  # 2 foreground + 1 background!
        assert counts.get(EVENT_TOOL_OUTCOME, 0) >= 3
        assert counts.get(EVENT_TURN_WATERFALL, 0) >= 1
        assert counts.get(EVENT_DELIVERY_OUTCOME, 0) >= 1
        assert counts.get(EVENT_QUALITY_SIGNAL, 0) >= 1
        assert counts.get(EVENT_SLEEP_CONSOLIDATION, 0) >= 1

        # Verify parallel_group_size == 2 on the read-only tools!
        tool_evs = telemetry.list_events(event_type=EVENT_TOOL_OUTCOME)
        ro_evs = [e for e in tool_evs if e["payload"]["tool_name"] in ("ro_alpha", "ro_beta")]
        assert len(ro_evs) == 2
        assert all(e["payload"]["parallel_group_size"] == 2 for e in ro_evs)

        # Verify both foreground & background lanes recorded in llm.call!
        llm_evs = telemetry.list_events(event_type=EVENT_LLM_CALL)
        lanes = {e["payload"]["lane"] for e in llm_evs}
        assert lanes == {"foreground", "background"}

        # Verify implicit user_correction_hint was recorded!
        corr_evs = telemetry.list_events(event_type=EVENT_QUALITY_SIGNAL, code="user_correction_hint")
        assert len(corr_evs) >= 1
    finally:
        db.close()

    # Exercise `fish-harness diagnose` CLI (JSON + Markdown + --output + --export-regressions)!
    out_json = tmp_path / "diag_report.json"
    out_md = tmp_path / "diag_report.md"
    out_reg = tmp_path / "mined_regressions.json"

    rc_json = cli_main(
        [
            "diagnose",
            "--db-path",
            str(cfg.db_path),
            "--hours",
            "24",
            "--json",
            "--output",
            str(out_json),
            "--export-regressions",
            str(out_reg),
        ]
    )
    assert rc_json == 0
    assert out_json.is_file()
    assert out_reg.is_file()
    report_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert report_data["overview"]["total_turns"] >= 1
    assert report_data["latency_waterfall"]["has_telemetry_waterfall"] is True
    assert report_data["tool_health"]["parallel_batches"] >= 1
    assert report_data["sleep_health"]["runs"] >= 1
    reg_data = json.loads(out_reg.read_text(encoding="utf-8"))
    assert "scenarios" in reg_data
    assert HUMAN_A not in out_reg.read_text(encoding="utf-8")  # Redacted by default!

    rc_md = cli_main(["diagnose", "--db-path", str(cfg.db_path), "--hours", "24", "--output", str(out_md)])
    assert rc_md == 0
    md_text = out_md.read_text(encoding="utf-8")
    assert "FishHarness" in md_text
    assert "Health" in md_text or "健康" in md_text


@pytest.mark.asyncio
async def test_direct_at_bot_preempts_stalled_reconsidering_ambient_turn(
    tmp_path: Path,
) -> None:
    cfg = _make_cfg(
        tmp_path,
        group_talk_value=1.0,
        ambient_rate_max_turns=6,
        ambient_post_reply_cooldown_s=0.0,
    )
    reg = ToolRegistry()
    register_action_tools(reg, config=cfg)
    reg.freeze()

    call1_started = asyncio.Event()
    call1_cancelled = asyncio.Event()
    seen_user_texts: list[str] = []

    class StalledAmbientProvider:
        def __init__(self) -> None:
            self.n = 0

        async def chat(
            self,
            messages: Sequence[LLMMessage],
            *,
            cancel_event: asyncio.Event | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            del kwargs
            self.n += 1
            seen_user_texts.append(" ".join(str(m.content) for m in messages if m.role == "user"))
            if self.n == 1:
                call1_started.set()
                assert cancel_event is not None
                await asyncio.wait_for(cancel_event.wait(), timeout=2.0)
                call1_cancelled.set()
                raise StreamCancelledError("aborted stalled ambient SSE")
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c_at_reply",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "在呢，这就评价"}]}),
                    )
                ]
            )

    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    loop = AgentLoop(cfg, StalledAmbientProvider(), reg, event_store=InMemoryEventStore())  # type: ignore[arg-type]
    actor = SessionActor(sk, cfg, loop, preempt_grace_window_s=0.03)
    try:
        actor._reconsidering = True
        actor.enqueue(_make_inbound(msg_id="amb_stall_1", sender_id=HUMAN_A, text="在室外自习室冻僵了"))
        await asyncio.wait_for(call1_started.wait(), timeout=2.0)
        # Wait past preempt_grace_window_s so normal grace preemption would NOT fire.
        await asyncio.sleep(0.07)
        # Different user sends direct @bot -> must preempt stalled reconsidering ambient immediately.
        actor.enqueue(_make_inbound(msg_id="at_direct_1", sender_id=HUMAN_B, text="@FishBot 评价一下", mentions_bot=True))
        await asyncio.wait_for(call1_cancelled.wait(), timeout=1.0)
        await actor.wait_idle(timeout=2.0)
        assert actor._reconsidering is False
    finally:
        await actor.close()

    assert call1_cancelled.is_set()
    assert len(seen_user_texts) == 2
    assert "在室外自习室冻僵了" in seen_user_texts[1]
    assert "@FishBot 评价一下" in seen_user_texts[1]
    traces = loop.trace_bus.recent_traces()
    assert traces[0].action_taken == "emit_reply"
    assert traces[0].trigger_reason == "at_bot"
    assert traces[1].action_taken == "preempted"
    assert traces[1].trigger_reason == "ambient_human_group"

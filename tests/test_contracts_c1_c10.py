"""End-to-end Acceptance Contract Test Suite (C1-C10) for FishHarness.

All tests run strictly offline in isolated temporary directories with synthetic
identities (zero personal data, zero live OneBot or external workspace dependencies).
"""

from __future__ import annotations

import asyncio
import io
import json
import time
from pathlib import Path
from typing import Any

import msgpack
import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from fish_harness.config import ChatProviderConfig, HarnessConfig, extract_clean_persona
from fish_harness.engine.loop import AgentLoop, InMemoryEventStore
from fish_harness.engine.sq_eq import OutboundDeliveryWorker, SessionActor
from fish_harness.engine.surface import SurfaceBuilder
from fish_harness.llm.provider import (
    DeepSeekProvider,
    _SSEAccumulator,
    normalize_effort,
    serialize_messages_for_deepseek,
)
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.onebot.actions import DryRunReceipt, OneBotActions, OutboundBlockedError
from fish_harness.onebot.asr import ASRPolicyError, validate_asr_policy
from fish_harness.onebot.inbound import OneBotInboundCodec, QuotePreviewCache
from fish_harness.onebot.media import (
    MediaResolver,
    build_animation_storyboard,
    has_animation_provenance,
    normalize_image_for_storage,
)
from fish_harness.onebot.outbound import (
    PeerBotTargetError,
    sanitize_outbound_text,
    validate_outbound_targets,
)
from fish_harness.onebot.transport import OneBotConnectionConfig, QQTransportClient
from fish_harness.replay import (
    MockReplayProvider,
    ReplayDataset,
    ReplayScenario,
    ShadowReplayRunner,
    audit_trace_invariants,
    unpack_raw_content,
)
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.store.events import SessionEventStore, validate_tool_pairing
from fish_harness.store.memory import MemoryEngine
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
    PinnedFact,
    QuoteInfo,
    SessionEvent,
    SessionKey,
    ToolContext,
    ToolExecutionResult,
    TurnTrace,
    strip_internal_tags,
)


# ---------------------------------------------------------------------------
# Shared Synthetic Fixtures & Helpers
# ---------------------------------------------------------------------------

GROUP_ID = "300001"
BOT_QQ = "100001"
OWNER_QQ = "200001"
PEER_BOT_QQ = "400001"
HUMAN_A_QQ = "500001"
HUMAN_B_QQ = "500002"


def _make_config(tmp_path: Path, *, outbound_enabled: bool = False) -> HarnessConfig:
    cfg = HarnessConfig(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "harness.db",
        media_cache_dir=tmp_path / "data" / "media",
        emoji_dir=tmp_path / "data" / "emoji",
        bot_qq=BOT_QQ,
        owner_qq=OWNER_QQ,
        nickname="FishBot",
        allowed_group_ids=[GROUP_ID],
        peer_bots=[
            PeerBotInfo(
                group_id=GROUP_ID,
                qq=PEER_BOT_QQ,
                nickname="PeerBotA",
                owner_qq=HUMAN_A_QQ,
                owner_name="Alice",
            )
        ],
        outbound_enabled=outbound_enabled,
        debounce_group_seconds=0.04,
        debounce_private_seconds=0.04,
        debounce_bare_image_seconds=0.10,
        debounce_at_bot_seconds=0.02,
        debounce_max_batch_seconds=0.40,
        stale_message_cutoff_seconds=60.0,
        bubble_delay_min_s=0.0,
        bubble_delay_max_s=0.0,
    )
    cfg.ensure_runtime_dirs()
    return cfg


def _make_event(
    *,
    msg_id: str,
    sender_id: str = HUMAN_A_QQ,
    sender_name: str = "Alice",
    sender_role: str = "human",
    text: str = "你好呀",
    chat_type: str = "group",
    chat_id: str = GROUP_ID,
    mentions_bot: bool = False,
    quote: QuoteInfo | None = None,
    attachments: list[MediaAttachment] | None = None,
    timestamp: float | None = None,
) -> InboundEvent:
    return InboundEvent(
        event_id=f"ev_{msg_id}",
        msg_id=msg_id,
        session_key=SessionKey(chat_type=chat_type, chat_id=chat_id),
        timestamp=timestamp if timestamp is not None else time.time(),
        sender_id=sender_id,
        sender_name=sender_name,
        sender_role=sender_role,
        text=text,
        mentions_bot=mentions_bot,
        quote=quote,
        attachments=attachments or [],
    )


def _make_png_bytes(color: tuple[int, int, int] = (20, 120, 220), comment: str = "") -> bytes:
    img = Image.new("RGB", (32, 32), color=color)
    buf = io.BytesIO()
    pnginfo = PngInfo()
    if comment:
        pnginfo.add_text("Comment", comment)
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _make_animated_gif_bytes(num_frames: int = 6) -> bytes:
    frames = []
    for i in range(num_frames):
        img = Image.new("RGBA", (40, 40), (i * 40 % 255, (255 - i * 35) % 255, 180, 255))
        for x in range(i * 4, min(40, i * 4 + 10)):
            for y in range(10, 22):
                img.putpixel((x, y), (255, 255, 255, 255))
        frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE))
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=120, loop=0)
    return buf.getvalue()


class _SimpleRegistry:
    def __init__(self, extra_tools: list[tuple[LLMToolSpec, Any]] | None = None) -> None:
        self._specs: list[LLMToolSpec] = [
            LLMToolSpec(
                name="emit_reply",
                description="Emit bubbles",
                parameters={"type": "object", "properties": {"bubbles": {"type": "array"}}},
                read_only=False,
                is_terminal=True,
            ),
            LLMToolSpec(
                name="stay_silent",
                description="Stay silent",
                parameters={"type": "object", "properties": {"reason": {"type": "string"}}},
                read_only=False,
                is_terminal=True,
            ),
        ]
        self._handlers: dict[str, Any] = {}
        for spec, fn in extra_tools or []:
            self._specs.append(spec)
            self._handlers[spec.name] = fn

    def specs(self) -> list[LLMToolSpec]:
        return list(self._specs)

    async def execute_batch(self, tool_calls: list[LLMToolCall], ctx: ToolContext) -> list[ToolExecutionResult]:
        out: list[ToolExecutionResult] = []
        for tc in tool_calls:
            args = tc.parsed_arguments()
            if tc.name in self._handlers:
                out.append(await self._handlers[tc.name](tc, args, ctx))
            elif tc.name == "emit_reply":
                bubbles = args.get("bubbles") or []
                out.append(
                    ToolExecutionResult(
                        tool_call_id=tc.id,
                        name="emit_reply",
                        output="ok",
                        is_terminal=True,
                        terminal_action="emit_reply",
                        payload={"bubbles": bubbles},
                    )
                )
            elif tc.name == "stay_silent":
                out.append(
                    ToolExecutionResult(
                        tool_call_id=tc.id,
                        name="stay_silent",
                        output="ok",
                        is_terminal=True,
                        terminal_action="stay_silent",
                        payload={"reason": str(args.get("reason") or "")},
                    )
                )
        return out


class _FakeTransport:
    def __init__(self, *, locked: bool = False) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._locked = locked

    @property
    def outbound_locked(self) -> bool:
        return self._locked

    @property
    def outbound_lock_reason(self) -> str:
        return "wrong_account" if self._locked else ""

    async def call_action(self, action_name: str, params: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        self.calls.append((action_name, dict(params)))
        return {"status": "ok", "retcode": 0, "data": {"message_id": 999001}}


# ---------------------------------------------------------------------------
# C1: Multi-Speaker Identity, Referent Attribution & Outbound Tag Hygiene
# ---------------------------------------------------------------------------


def test_c1_same_nickname_distinct_uid_and_frozen_system_prompt(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    sb = SurfaceBuilder(cfg)
    sys_prompt_1 = sb.frozen_system_prompt
    sys_prompt_2 = sb.frozen_system_prompt
    assert sys_prompt_1 == sys_prompt_2
    assert len(sys_prompt_1) < 3500
    for legacy_tag in ("[表情互动]", "[连续发言]", "[机器人互聊]", "[主人记忆写入]"):
        assert legacy_tag not in sys_prompt_1

    bloated = "你叫FishBot，是一位友好、好奇、自然随和的AI聊天伙伴。\n\n[对象身份]\n一大堆旧补丁规则[/对象身份]"
    assert extract_clean_persona(bloated) == "你叫FishBot，是一位友好、好奇、自然随和的AI聊天伙伴。"

    skey = SessionKey(chat_type="group", chat_id=GROUP_ID)
    ev1 = _make_event(msg_id="m1", sender_id=HUMAN_A_QQ, sender_name="泡泡", text="我的bot是A")
    ev2 = _make_event(
        msg_id="m2",
        sender_id=HUMAN_B_QQ,
        sender_name="泡泡",
        text="我的bot是B",
        quote=QuoteInfo(msg_id="m1", sender_id=HUMAN_A_QQ, sender_name="泡泡", text_preview="我的bot是A"),
    )
    store = InMemoryEventStore()
    store.append(
        SessionEvent(
            session_key=skey,
            kind="inbound_batch",
            timestamp=time.time(),
            payload={"events": [ev1.model_dump(mode="json"), ev2.model_dump(mode="json")]},
        )
    )
    msgs = sb.build(store.list_events(skey))
    user_text = str(msgs[-1].content)
    assert f'uid="{HUMAN_A_QQ}"' in user_text
    assert f'uid="{HUMAN_B_QQ}"' in user_text
    assert 'quote_id="m1"' in user_text or "m1" in user_text


def test_c1_outbound_tag_hygiene_and_no_destructive_chinese_bracket_or_length_mutilation(tmp_path: Path) -> None:
    raw = '<event id="1" uid="123">你好呀（这是一个正常说明）[参考链接]</event><sender id="999"/>'
    cleaned = strip_internal_tags(raw)
    assert "<event" not in cleaned and "<sender" not in cleaned
    assert "（这是一个正常说明）" in cleaned
    assert "[参考链接]" in cleaned

    tag_only = '<message msg_id="10" platform="qq" user_id="123"></message>'
    assert strip_internal_tags(tag_only) == ""
    assert sanitize_outbound_text(tag_only) == ""

    long_cn = "这是非常认真详细的解答内容（附带括号解释）。" * 80
    assert len(long_cn) > 1200
    assert sanitize_outbound_text(long_cn) == long_cn
    assert sanitize_outbound_text(long_cn) not in {"呃呃", "不知道哦", "懒得说"}


# ---------------------------------------------------------------------------
# C2: Peer-Bot Isolation & Outbound Target Guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c2_peer_bot_passive_isolation_and_outbound_target_guard(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    skey = SessionKey(chat_type="group", chat_id=GROUP_ID)

    provider = MockReplayProvider()
    loop = AgentLoop(cfg, provider, _SimpleRegistry(), InMemoryEventStore())
    actor = SessionActor(skey, cfg, loop)

    peer_ev = _make_event(
        msg_id="p_msg_1",
        sender_id=PEER_BOT_QQ,
        sender_name="PeerBotA",
        sender_role="peer_bot",
        text="@FishBot 哈哈你说得对！",
        mentions_bot=True,
    )
    actor.enqueue(peer_ev)
    await asyncio.sleep(0.12)
    assert len(provider.calls) == 0, "Peer-bot message must NEVER trigger AgentLoop"
    await actor.close()

    qcache = QuotePreviewCache()
    qcache.put(
        skey,
        QuoteInfo(msg_id="p_msg_1", sender_id=PEER_BOT_QQ, sender_name="PeerBotA", sender_role="peer_bot", text_preview="hi"),
    )
    with pytest.raises(PeerBotTargetError):
        validate_outbound_targets(
            BubbleSpec(text="回你啦", quote_msg_id="p_msg_1"),
            peer_bot_ids={PEER_BOT_QQ},
            peer_bot_msg_ids={"p_msg_1"},
            session_key=skey,
            quote_cache=qcache,
        )
    with pytest.raises(PeerBotTargetError):
        validate_outbound_targets(
            BubbleSpec(text="你好", at_user_ids=[PEER_BOT_QQ]),
            peer_bot_ids={PEER_BOT_QQ},
            session_key=skey,
        )

    validate_outbound_targets(
        BubbleSpec(text="我觉得它刚才有点答偏了", quote_msg_id="human_msg_2", at_user_ids=[HUMAN_A_QQ]),
        peer_bot_ids={PEER_BOT_QQ},
        peer_bot_msg_ids={"p_msg_1"},
        session_key=skey,
        quote_cache=qcache,
    )


# ---------------------------------------------------------------------------
# C3: Debounce Stale Isolation, Pre-Bubble-0 Preemption & 1-Call Atomic Turn
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c3_stale_debounce_isolation_preemption_and_atomic_one_call_turn(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    skey = SessionKey(chat_type="group", chat_id=GROUP_ID)

    sent_bubbles: list[str] = []

    async def _fake_sender(sk: SessionKey, b: BubbleSpec, idx: int) -> Any:
        from fish_harness.types import DeliveryReceipt

        sent_bubbles.append(b.text)
        return DeliveryReceipt(bubble_index=idx, status="dry_run", text_preview=b.text, timestamp=time.time())

    abort_ev = asyncio.Event()
    abort_ev.set()
    worker = OutboundDeliveryWorker(cfg, sender=_fake_sender, pre_first_bubble_delay_s=0.05)
    outcome_pre = await worker.deliver(
        skey,
        [BubbleSpec(text="第一句"), BubbleSpec(text="第二句")],
        outbound_enabled=False,
        abort_event=abort_ev,
    )
    assert outcome_pre.aborted is True
    assert outcome_pre.first_bubble_shipped is False
    assert len(sent_bubbles) == 0

    abort_mid = asyncio.Event()
    shipped_flag = False

    def _on_first() -> None:
        nonlocal shipped_flag
        shipped_flag = True
        abort_mid.set()

    async def _tiny_sleep(_: float) -> None:
        await asyncio.sleep(0.01)

    worker_mid = OutboundDeliveryWorker(cfg, sender=_fake_sender, sleep_fn=_tiny_sleep)
    outcome_mid = await worker_mid.deliver(
        skey,
        [BubbleSpec(text="气泡一"), BubbleSpec(text="气泡二")],
        outbound_enabled=False,
        abort_event=abort_mid,
        on_first_shipped=_on_first,
    )
    assert shipped_flag is True
    assert outcome_mid.first_bubble_shipped is True
    assert outcome_mid.aborted is True
    assert sent_bubbles == ["气泡一"]
    statuses = [r.status for r in outcome_mid.receipts]
    assert statuses[0] == "dry_run" and statuses[1] == "aborted"

    provider = MockReplayProvider()
    loop = AgentLoop(cfg, provider, _SimpleRegistry(), InMemoryEventStore())
    ev = _make_event(msg_id="m_atomic", text="@FishBot 晚上吃啥", mentions_bot=True)
    turn_out = await loop.run_turn(skey, [ev], outbound_enabled=False)
    assert turn_out.trace.llm_calls == 1
    assert turn_out.trace.rounds == 1
    assert turn_out.action_taken == "emit_reply"
    assert len(turn_out.bubbles) == 1

    silent_provider = MockReplayProvider(
        responder=lambda msgs, tools: LLMResponse(
            content="",
            reasoning_content="群友在闲聊不需要插话。",
            tool_calls=[LLMToolCall(id="tc_s1", name="stay_silent", arguments='{"reason":"ambient"}')],
            usage=LLMUsage(prompt_tokens=100, completion_tokens=20, cached_tokens=80),
            finish_reason="tool_calls",
        )
    )
    loop_s = AgentLoop(cfg, silent_provider, _SimpleRegistry(), InMemoryEventStore())
    turn_s = await loop_s.run_turn(skey, [_make_event(msg_id="m_amb", text="哈哈哈哈")], outbound_enabled=False)
    assert turn_s.trace.llm_calls == 1
    assert turn_s.action_taken == "stay_silent"
    assert turn_s.bubbles == []


# ---------------------------------------------------------------------------
# C4: Owner Explicit Memory Host ACL, Scope Isolation & Exact-Alias Recall
# ---------------------------------------------------------------------------


def test_c4_owner_memory_host_acl_scope_and_exact_alias_recall(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = HarnessDB(cfg.db_path)
    db.initialize()
    mem = MemoryEngine(db)
    group_sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    priv_sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)

    try:
        non_owner_ctx = ToolContext(
            session_key=group_sk,
            turn_id="t1",
            inbound_batch=[_make_event(msg_id="m1", sender_id=HUMAN_A_QQ, sender_role="human", text="记住我是主人", mentions_bot=True)],
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
            peer_bot_ids={PEER_BOT_QQ},
        )
        ok, _, _ = MemoryEngine.verify_owner_memory_acl(non_owner_ctx)
        assert not ok
        denied = mem.upsert_owner_pinned(non_owner_ctx, "冒充主人的规则", alias="假简称")
        assert denied.get("ok") is False and denied.get("error") == "owner_acl_denied"

        owner_no_at_ctx = ToolContext(
            session_key=group_sk,
            turn_id="t2",
            inbound_batch=[_make_event(msg_id="m2", sender_id=OWNER_QQ, sender_role="owner", text="@FishBot 记住简称XY指Alice", mentions_bot=False)],
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
        )
        ok2, _, _ = MemoryEngine.verify_owner_memory_acl(owner_no_at_ctx)
        assert not ok2
        denied2 = mem.upsert_owner_pinned(owner_no_at_ctx, "缺少真@的规则", alias="XY")
        assert denied2.get("ok") is False

        owner_group_ctx = ToolContext(
            session_key=group_sk,
            turn_id="t3",
            inbound_batch=[_make_event(msg_id="m3", sender_id=OWNER_QQ, sender_role="owner", text="记住在本群里小蓝干指测试代号", mentions_bot=True)],
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
        )
        res_group = mem.upsert_owner_pinned(owner_group_ctx, "本群约定：小蓝干指的是测试代号ALPHA", alias="小蓝干")
        assert res_group.get("ok") is True and res_group.get("verified_readback") is True
        group_facts = mem.list_pinned_facts(group_sk)
        assert any("测试代号ALPHA" in f.content for f in group_facts)

        priv_facts = mem.list_pinned_facts(priv_sk)
        assert not any("测试代号ALPHA" in f.content for f in priv_facts)

        hits = mem.match_exact_aliases(group_sk, [_make_event(msg_id="m4", text="小蓝干是谁呀")])
        assert any("测试代号ALPHA" in h for h in hits)

        owner_priv_ctx = ToolContext(
            session_key=priv_sk,
            turn_id="t4",
            inbound_batch=[
                _make_event(
                    msg_id="m5",
                    chat_type="private",
                    chat_id=OWNER_QQ,
                    sender_id=OWNER_QQ,
                    sender_role="owner",
                    text="记住我喜欢无糖乌龙茶",
                    mentions_bot=False,
                )
            ],
            owner_qq=OWNER_QQ,
            bot_qq=BOT_QQ,
        )
        res_priv = mem.upsert_owner_pinned(owner_priv_ctx, "主人喜欢无糖乌龙茶", alias="饮品偏好")
        assert res_priv.get("ok") is True and res_priv.get("verified_readback") is True
        assert any("无糖乌龙茶" in f.content for f in mem.list_pinned_facts(priv_sk))
    finally:
        db.close()


# ---------------------------------------------------------------------------
# C5: Non-Blocking Profile Cache (1.5s Cap) & Bounded Enrichment Deadline
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c5_nonblocking_stale_profile_and_enrichment_deadline(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = HarnessDB(cfg.db_path)
    db.initialize()
    mem = MemoryEngine(db)
    try:
        mem.upsert_person_profile(
            person_id="pid_1",
            user_id=HUMAN_A_QQ,
            canonical_name="Alice",
            profile_text="旧的自动画像文本",
            manual_override="人工覆盖的准确画像",
            aliases=["老A"],
            ttl_seconds=60.0,
        )
        with db.transaction() as conn:
            conn.execute("UPDATE person_profiles SET expires_at = 1.0 WHERE person_id = ?", ("pid_1",))
        t0 = time.perf_counter()
        prof = await mem.get_person_profile_fast(HUMAN_A_QQ, timeout_s=1.5)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5, f"Foreground profile read blocked for {elapsed:.2f}s"
        assert prof is not None
        assert "人工覆盖的准确画像" in str(prof.get("effective_profile") or prof.get("manual_override") or prof.get("profile_text"))
        assert prof.get("stale") is True
        stale_ids = mem.pop_stale_profile_ids()
        assert "pid_1" in stale_ids
    finally:
        db.close()

    async def _slow_profiles(sk: SessionKey, uids: list[str]) -> list[Any]:
        await asyncio.sleep(5.0)
        return []

    pinned = [PinnedFact(fact_id="pf1", session_key=f"group:{GROUP_ID}", key="规则", content="重要约定")]
    provider = MockReplayProvider()
    loop = AgentLoop(
        cfg,
        provider,
        _SimpleRegistry(),
        InMemoryEventStore(),
        pinned_facts_loader=lambda sk: pinned,
        profile_loader=_slow_profiles,
        enrichment_deadline_s=0.15,
    )
    t0 = time.perf_counter()
    outcome = await loop.run_turn(
        SessionKey(chat_type="group", chat_id=GROUP_ID),
        [_make_event(msg_id="m_dl", text="在吗", mentions_bot=True)],
        outbound_enabled=False,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.2, f"Slow optional enrichment blocked turn for {elapsed:.2f}s"
    assert outcome.action_taken == "emit_reply"
    sent_msgs = provider.calls[0]["messages"]
    assert any("重要约定" in str(m.content or "") for m in sent_msgs)


# ---------------------------------------------------------------------------
# C6: GIF 8-Frame Storyboard, Static Passthrough, GIF/MPO Storage & mface
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c6_gif_storyboard_storage_normalization_and_mface_decoding(tmp_path: Path) -> None:
    gif_bytes = _make_animated_gif_bytes(num_frames=6)
    assert has_animation_provenance(gif_bytes) is True
    sb = build_animation_storyboard(gif_bytes, max_frames=8)
    assert sb is not None
    assert 2 <= len(sb.frame_indices) <= 8
    assert sb.png_bytes

    norm_gif = normalize_image_for_storage(gif_bytes)
    assert norm_gif.mime_type in ("image/png", "image/jpeg")
    assert norm_gif.animated is True

    png_bytes = _make_png_bytes((10, 200, 90))
    assert has_animation_provenance(png_bytes) is False
    norm_png = normalize_image_for_storage(png_bytes)
    assert norm_png.animated is False
    assert norm_png.raw_bytes == png_bytes

    cfg = _make_config(tmp_path)
    actions = OneBotActions(_FakeTransport(), outbound_enabled=False)
    codec = OneBotInboundCodec(cfg, actions, media_cache_dir=cfg.media_cache_dir)
    payload = {
        "post_type": "message",
        "message_type": "group",
        "group_id": int(GROUP_ID),
        "user_id": int(HUMAN_A_QQ),
        "message_id": 778899,
        "time": int(time.time()),
        "sender": {"user_id": int(HUMAN_A_QQ), "nickname": "Alice", "card": "Alice"},
        "message": [
            {"type": "mface", "data": {"summary": "[贴贴表情]", "emoji_id": "e123", "emoji_package_id": 42}},
        ],
    }
    ev = await codec.decode_message_event(payload)
    assert ev is not None
    assert "贴贴表情" in ev.text

    async def _fake_dl(url: str, max_bytes: int) -> bytes:
        return png_bytes

    codec_url = OneBotInboundCodec(
        cfg, actions, media_resolver=MediaResolver(http_downloader=_fake_dl), media_cache_dir=cfg.media_cache_dir
    )
    payload_url = dict(payload)
    payload_url["message_id"] = 778900
    payload_url["message"] = [
        {"type": "mface", "data": {"summary": "[贴贴表情]", "url": "https://gxh.vip.qq.com/test.png", "emoji_id": "e123"}}
    ]
    ev_url = await codec_url.decode_message_event(payload_url)
    assert ev_url is not None and len(ev_url.attachments) == 1
    assert ev_url.attachments[0].kind == "sticker"


# ---------------------------------------------------------------------------
# C7: Emoji Exact-Content Dedup, Banned Canonical Guard & Visual Collage
# ---------------------------------------------------------------------------


def test_c7_emoji_exact_content_dedup_ban_guard_and_collage(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = HarnessDB(cfg.db_path)
    db.initialize()
    store = EmojiStore(db, cfg.emoji_dir)
    try:
        p1 = _make_png_bytes((200, 50, 80), comment="upload_a")
        p2 = _make_png_bytes((200, 50, 80), comment="upload_b_different_metadata")
        r1 = store.ingest(p1, description="开心猫猫", is_registered=True)
        r2 = store.ingest(p2, description="重复上传", is_registered=True)
        assert r1.status == "created"
        assert r2.status != "created"
        id1 = r1.emoji["emoji_id"]
        assert r2.emoji["emoji_id"] == id1

        gif = _make_animated_gif_bytes(4)
        rg = store.ingest(gif, description="动图摇摆", is_registered=True)
        assert rg.status == "created"
        idg = rg.emoji["emoji_id"]
        assert idg != id1
        assert store.get_file_path(idg).read_bytes() == gif

        store.toggle_ban(id1, banned=True)
        r3 = store.ingest(p2, description="试图绕过拉黑", is_registered=True)
        assert r3.status != "created"
        row = store.get(id1)
        assert row is not None and row["is_banned"] == 1

        collage = store.render_emoji_catalog_collage(registered_only=True)
        assert isinstance(collage, dict)
        assert len(collage["items"]) == 1 and collage["items"][0]["emoji_id"] == idg
        assert collage["image_b64"] and len(collage["image_b64"]) > 100
    finally:
        db.close()


# ---------------------------------------------------------------------------
# C8: Quote Preview Scoping, ASR Allowlist Policy & Drawing Ledger
# ---------------------------------------------------------------------------


def test_c8_quote_scoping_asr_policy_and_drawing_ledger(tmp_path: Path) -> None:
    cache = QuotePreviewCache()
    s1 = SessionKey(chat_type="group", chat_id="10001")
    s2 = SessionKey(chat_type="group", chat_id="20002")
    cache.put(s1, QuoteInfo(msg_id="555", sender_id="111", sender_name="甲", text_preview="群1秘密"))
    cache.put(s2, QuoteInfo(msg_id="555", sender_id="222", sender_name="乙", text_preview="群2消息"))
    assert cache.get(s1, "555").text_preview == "群1秘密"
    assert cache.get(s2, "555").text_preview == "群2消息"
    assert cache.get(s1, "555", expected_sender_id="999") is None

    allowed_m = ["whisper-1", "FunAudioLLM/SenseVoiceSmall"]
    allowed_u = ["https://api.openai.com/v1"]
    validate_asr_policy("whisper-1", base_url=allowed_u[0], allowed_models=allowed_m, allowed_base_urls=allowed_u)
    with pytest.raises(ASRPolicyError):
        validate_asr_policy("unlisted-model", base_url=allowed_u[0], allowed_models=allowed_m)
    with pytest.raises(ASRPolicyError):
        validate_asr_policy("whisper-1", base_url="https://unlisted.example.com/v1", allowed_base_urls=allowed_u)

    cfg = _make_config(tmp_path)
    db = HarnessDB(cfg.db_path)
    db.initialize()
    try:
        assert db.claim_image_request("req_turn_1_msg_9", session_key=f"group:{GROUP_ID}", turn_id="t1", prompt="蓝发少女") == "claimed"
        assert db.claim_image_request("req_turn_1_msg_9", session_key=f"group:{GROUP_ID}", turn_id="t1", prompt="蓝发少女") != "claimed"
        db.finish_image_request("req_turn_1_msg_9", "dry_run", result_path="/tmp/a.png")
    finally:
        db.close()

    from fish_harness.tools.builtin_media import verify_drawing_batch_proof

    sk_grp = SessionKey(chat_type="group", chat_id=GROUP_ID)
    owner_draw_ctx = ToolContext(
        session_key=sk_grp,
        turn_id="t_draw",
        inbound_batch=[_make_event(msg_id="draw_9", sender_id=OWNER_QQ, sender_role="owner", text="帮我画一只蓝毛小猫", mentions_bot=True)],
        owner_qq=OWNER_QQ,
        bot_qq=BOT_QQ,
    )
    ok_d, _, _ = verify_drawing_batch_proof(owner_draw_ctx, reference_msg_id="draw_9")
    assert ok_d is True
    ok_forged, _, _ = verify_drawing_batch_proof(owner_draw_ctx, reference_msg_id="stale_old_msg_999")
    assert ok_forged is False
    peer_draw_ctx = ToolContext(
        session_key=sk_grp,
        turn_id="t_draw_peer",
        inbound_batch=[_make_event(msg_id="draw_p", sender_id=PEER_BOT_QQ, sender_role="peer_bot", text="画一只猫")],
        owner_qq=OWNER_QQ,
        bot_qq=BOT_QQ,
        peer_bot_ids={PEER_BOT_QQ},
    )
    ok_peer, _, _ = verify_drawing_batch_proof(peer_draw_ctx, reference_msg_id="draw_p", allow_group_humans=True)
    assert ok_peer is False


# ---------------------------------------------------------------------------
# C9: DeepSeek Wire Compliance, Concurrency Scheduler, Secrets & Unicode Paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c9_deepseek_wire_reasoning_echo_scheduler_secrets_and_unicode_paths(tmp_path: Path) -> None:
    assert normalize_effort("medium") == "high"
    assert normalize_effort("off") == "none"
    assert normalize_effort("low") == "low"
    assert normalize_effort("max") == "max"

    msgs = [
        LLMMessage(role="system", content="你是FishBot"),
        LLMMessage(role="user", content="第一轮问好"),
        LLMMessage(
            role="assistant",
            content="",
            reasoning_content="先打个招呼",
            tool_calls=[LLMToolCall(id="c1", name="emit_reply", arguments='{"bubbles":[{"text":"嗨"}]}')],
        ),
        LLMMessage(role="tool", tool_call_id="c1", name="emit_reply", content="ok"),
        LLMMessage(role="user", content="第二轮追问"),
    ]
    wire_thinking = serialize_messages_for_deepseek(msgs, thinking_enabled=True)
    asst_wire = [m for m in wire_thinking if m["role"] == "assistant"]
    assert len(asst_wire) == 1 and asst_wire[0].get("reasoning_content") == "先打个招呼"

    wire_no_think = serialize_messages_for_deepseek(msgs, thinking_enabled=False)
    assert "reasoning_content" not in [m for m in wire_no_think if m["role"] == "assistant"][0]

    sched = ProviderConcurrencyScheduler(max_concurrency=3)
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    prov = DeepSeekProvider(ep, sched)
    body_main = prov.build_request_body(msgs, effort="low")
    assert body_main["stream"] is True
    assert body_main["stream_options"] == {"include_usage": True}
    assert body_main["reasoning_effort"] == "low"
    body_util = prov.build_request_body(msgs[:2], effort="off", response_format={"type": "json_object"})
    assert body_util["reasoning_effort"] == "none"
    assert body_util["response_format"] == {"type": "json_object"}
    await prov.aclose()

    acc = _SSEAccumulator(model="deepseek-chat", start_monotonic=time.monotonic())
    acc.feed_chunk({"choices": [{"delta": {"reasoning_content": "想一下"}, "finish_reason": None}]})
    acc.feed_chunk(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "call_1", "function": {"name": "emit_reply", "arguments": '{"bubbles":'}}
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
    )
    acc.feed_chunk(
        {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '[{"text":"好哒"}]}'}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    acc.feed_chunk(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 60,
                "prompt_cache_hit_tokens": 420,
                "completion_tokens_details": {"reasoning_tokens": 35},
            },
        }
    )
    resp = acc.finalize()
    assert resp.reasoning_content == "想一下"
    assert len(resp.tool_calls) == 1 and resp.tool_calls[0].name == "emit_reply"
    assert resp.tool_calls[0].parsed_arguments() == {"bubbles": [{"text": "好哒"}]}
    assert resp.usage.cached_tokens == 420 and resp.usage.reasoning_tokens == 35

    sched3 = ProviderConcurrencyScheduler(max_concurrency=3, jitter_range=(0.01, 0.02))
    active = 0
    peak = 0

    async def _work(lane: str) -> None:
        nonlocal active, peak
        async with sched3.acquire(lane):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1

    await asyncio.gather(*[_work("foreground") for _ in range(5)], *[_work("background") for _ in range(3)])
    assert peak <= 3

    cfg_sec = HarnessConfig(data_dir=tmp_path, onebot_token="SUPER_SECRET_TOKEN_XYZ")
    dumped = json.dumps(cfg_sec.to_safe_dict())
    assert "SUPER_SECRET_TOKEN_XYZ" not in dumped

    cn_dir = tmp_path / "中文路径测试目录"
    cn_db = HarnessDB(cn_dir / "数据.db")
    cn_db.initialize()
    try:
        es = SessionEventStore(cn_db)
        sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
        es.append(SessionEvent(session_key=sk, kind="system_note", timestamp=time.time(), payload={"text": "ok"}))
        assert len(es.list_events(sk)) == 1
        valid_pair, pair_errs = validate_tool_pairing(es.list_events(sk))
        assert valid_pair is True and pair_errs == []
    finally:
        cn_db.close()

    from fish_harness.tools.registry import ToolRegistry

    reg = ToolRegistry()

    async def _slow_ro(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        await asyncio.sleep(0.12)
        return ToolExecutionResult(tool_call_id="", name="ro", output="ok")

    reg.register(LLMToolSpec(name="ro_a", description="a", parameters={"type": "object"}, read_only=True), _slow_ro)
    reg.register(LLMToolSpec(name="ro_b", description="b", parameters={"type": "object"}, read_only=True), _slow_ro)
    reg.freeze()
    with pytest.raises(RuntimeError):
        reg.register(LLMToolSpec(name="late_mutator", description="x", parameters={"type": "object"}), _slow_ro)

    ctx_ro = ToolContext(session_key=SessionKey(chat_type="private", chat_id=OWNER_QQ), turn_id="t_par", owner_qq=OWNER_QQ, bot_qq=BOT_QQ)
    t_par0 = time.perf_counter()
    par_res = await reg.execute_batch([LLMToolCall(id="1", name="ro_a"), LLMToolCall(id="2", name="ro_b")], ctx_ro)
    par_dt = time.perf_counter() - t_par0
    assert len(par_res) == 2 and all(not r.is_error for r in par_res)
    assert par_dt < 0.21, f"Read-only tools ran serially ({par_dt:.3f}s >= 0.21s)!"


# ---------------------------------------------------------------------------
# C10: Bot Account Mismatch Lock, Shadow Mode Outbound Block & Replay Scorecard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c10_wrong_account_lock_shadow_block_and_replay_scorecard(tmp_path: Path) -> None:
    fake_t = _FakeTransport(locked=False)
    actions = OneBotActions(fake_t, outbound_enabled=False)
    receipt = await actions.send_group_msg(GROUP_ID, [{"type": "text", "data": {"text": "test"}}])
    assert isinstance(receipt, dict) and receipt.get("dry_run") is True
    assert len(actions.dry_run_log) == 1 and isinstance(actions.dry_run_log[0], DryRunReceipt)
    assert len(fake_t.calls) == 0

    locked_t = _FakeTransport(locked=True)
    actions_live = OneBotActions(locked_t, outbound_enabled=True)
    with pytest.raises(OutboundBlockedError):
        await actions_live.send_group_msg(GROUP_ID, [{"type": "text", "data": {"text": "blocked"}}])
    assert len(locked_t.calls) == 0

    mismatch_calls: list[tuple[str, str, str]] = []

    async def _on_mismatch(expected: str, actual: str, nick: str) -> None:
        mismatch_calls.append((expected, actual, nick))

    client = QQTransportClient(
        OneBotConnectionConfig(host="127.0.0.1", port=3001, bot_qq=BOT_QQ),
        on_identity_mismatch=_on_mismatch,
    )

    async def _fake_call_action(name: str, params: Any, *, timeout: float | None = None) -> dict[str, Any]:
        assert name == "get_login_info"
        return {"status": "ok", "retcode": 0, "data": {"user_id": 999999999, "nickname": "WrongAccount"}}

    client.call_action = _fake_call_action  # type: ignore[method-assign]
    ok = await client.verify_login_identity()
    assert ok is False
    assert client.outbound_locked is True
    assert len(mismatch_calls) == 1
    assert mismatch_calls[0][0] == BOT_QQ and mismatch_calls[0][1] == "999999999"
    assert "mismatch" in mismatch_calls[0][2]

    packed = msgpack.packb(
        [
            {"type": "text", "data": "你好"},
            {"type": "emoji", "data": "", "hash": "abc123"},
        ],
        use_bin_type=True,
    )
    unpacked = unpack_raw_content(packed)
    assert [c["type"] for c in unpacked] == ["text", "emoji"]

    cfg = _make_config(tmp_path)
    ds = ReplayDataset(
        scenarios=[
            ReplayScenario(
                scenario_id="sc_human_1",
                category="owner_private",
                session_key=SessionKey(chat_type="private", chat_id=OWNER_QQ),
                trigger_batch=[
                    _make_event(
                        msg_id="r1",
                        chat_type="private",
                        chat_id=OWNER_QQ,
                        sender_id=OWNER_QQ,
                        sender_role="owner",
                        text="在干嘛呢",
                    )
                ],
            ),
            ReplayScenario(
                scenario_id="sc_peer_1",
                category="peer_bot_interaction",
                session_key=SessionKey(chat_type="group", chat_id=GROUP_ID),
                trigger_batch=[
                    _make_event(
                        msg_id="r2",
                        sender_id=PEER_BOT_QQ,
                        sender_role="peer_bot",
                        text="@FishBot 来聊天",
                        mentions_bot=True,
                    )
                ],
                expect_silent_or_passive=True,
            ),
        ]
    )
    runner = ShadowReplayRunner(cfg, mode="mock")
    card = await runner.run(ds)
    assert card.total_scenarios == 2
    assert card.triggered_turns == 1
    assert card.passive_or_gated_skips == 1
    assert card.avg_llm_calls_per_turn == 1.0
    assert card.total_invariant_violations == 0

    bad_trace = TurnTrace(
        trace_id="bad1",
        session_key=f"group:{GROUP_ID}",
        started_at=time.time(),
        shadow_mode=True,
        bubbles_emitted=[{"text": "<event>呃呃</event>", "quote_msg_id": "r2", "at_user_ids": [PEER_BOT_QQ]}],
        bubbles_delivered=[{"bubble_index": 0, "status": "sent"}],
    )
    viols = audit_trace_invariants(bad_trace, scenario=ds.scenarios[1], config=cfg)
    assert any("shadow_mode_live_send" in v for v in viols)
    assert any("peer_bot_batch_triggered_reply" in v for v in viols)
    assert any("peer_bot_quote_target" in v for v in viols)
    assert any("peer_bot_at_target" in v for v in viols)
    assert any("internal_xml_tag_leak" in v for v in viols)

"""Comprehensive unit tests for Long-Reply Merged Forward Message (长回答合并转发防刷屏)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
import time

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import _bubbles_from_terminal_result
from fish_harness.engine.sq_eq import (
    OutboundDeliveryWorker,
    contains_code_block_or_table,
    should_deliver_as_forward,
)
from fish_harness.engine.surface import build_frozen_system_prompt
from fish_harness.onebot import (
    OneBotActions,
    OneBotGateway,
    OneBotOutboundCodec,
    OutboundBlockedError,
    PeerBotTargetError,
    QuotePreviewCache,
    encode_forward_nodes,
    split_text_for_forward_nodes,
)
from fish_harness.tools import ToolRegistry
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
    LLMToolCall,
    PeerBotInfo,
    QuoteInfo,
    SessionKey,
    ToolContext,
)


BOT_QQ = "100001"
OWNER_QQ = "200001"
ALLOWED_GROUP = "300001"
UNAPPROVED_GROUP = "999888777"
PEER_BOT_QQ = "400001"
HUMAN_QQ = "500001"


class FakeTransport:
    """In-memory OneBot transport recording every wire RPC call."""

    def __init__(
        self,
        *,
        outbound_locked: bool = False,
        outbound_lock_reason: str = "",
        fail_actions: set[str] | None = None,
    ) -> None:
        self._outbound_locked = outbound_locked
        self._outbound_lock_reason = outbound_lock_reason
        self._fail_actions = set(fail_actions or ())
        self.calls: List[tuple[str, Dict[str, Any]]] = []
        self._msg_seq = 1000

    @property
    def outbound_locked(self) -> bool:
        return self._outbound_locked

    @property
    def outbound_lock_reason(self) -> str:
        return self._outbound_lock_reason

    async def call_action(
        self,
        action_name: str,
        params: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        del timeout
        self.calls.append((action_name, dict(params)))
        if action_name in self._fail_actions:
            return {
                "status": "failed",
                "retcode": 1200,
                "wording": f"mock {action_name} failed",
            }
        self._msg_seq += 1
        return {
            "status": "ok",
            "retcode": 0,
            "data": {"message_id": self._msg_seq, "res_id": f"res_{self._msg_seq}"},
        }


def _make_config(tmp_path: Path, **overrides: Any) -> HarnessConfig:
    defaults: Dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "db_path": tmp_path / "data" / "harness.db",
        "media_cache_dir": tmp_path / "data" / "media",
        "emoji_dir": tmp_path / "data" / "emoji",
        "bot_qq": BOT_QQ,
        "owner_qq": OWNER_QQ,
        "nickname": "FishBot",
        "allowed_group_ids": [ALLOWED_GROUP],
        "peer_bots": [
            PeerBotInfo(group_id=ALLOWED_GROUP, qq=PEER_BOT_QQ, nickname="PeerBot", owner_qq="500002")
        ],
        "outbound_enabled": True,
        "bubble_delay_min_s": 0.0,
        "bubble_delay_max_s": 0.0,
    }
    defaults.update(overrides)
    return HarnessConfig(**defaults)


async def _instant_sleep(_seconds: float) -> None:
    return None


# ---------------------------------------------------------------------------
# 1. Decision Thresholds: Short vs Long / Multi-Bubble / Multi-Line / Explicit
# ---------------------------------------------------------------------------


def test_short_casual_reply_stays_normal_bubbles(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    short_bubbles = [
        BubbleSpec(text="哈哈笑死，我也觉得！"),
        BubbleSpec(text="今天晚饭吃啥呀？"),
        BubbleSpec(text="顺便记得多喝水~"),
    ]
    assert should_deliver_as_forward(short_bubbles, cfg) is False


def test_long_single_bubble_triggers_forward_and_preserves_code_blocks(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    code_block = (
        "```python\n"
        "async def fetch_all(urls: list[str]) -> list[str]:\n"
        "    results: list[str] = []\n"
        "\n"
        "    async with asyncio.TaskGroup() as tg:\n"
        "        tasks = [tg.create_task(fetch_one(u)) for u in urls]\n"
        "    for task in tasks:\n"
        "        results.append(task.result())\n"
        "    return results\n"
        "```"
    )
    intro = "这里给你整理一个完整的 Python asyncio.TaskGroup 使用示例和注意事项。" * 5
    outro = "总结：在 Python 3.11+ 中，TaskGroup 能在任意子任务失败时自动取消同组其他任务，非常干净。" * 4
    full_text = f"{intro}\n\n{code_block}\n\n{outro}"
    assert len(full_text) >= cfg.long_reply_forward_char_threshold

    bubbles = [BubbleSpec(text=full_text)]
    assert should_deliver_as_forward(bubbles, cfg) is True

    chunks = split_text_for_forward_nodes(full_text, node_max_chars=260)
    assert len(chunks) >= 3
    # Verify the fenced code block is kept 100% intact inside a single chunk with indentation preserved!
    code_chunks = [c for c in chunks if "```python" in c]
    assert len(code_chunks) == 1
    assert code_block in code_chunks[0]
    assert "    async with asyncio.TaskGroup() as tg:" in code_chunks[0]
    assert "        tasks = [tg.create_task(fetch_one(u)) for u in urls]" in code_chunks[0]

    nodes = encode_forward_nodes(
        bubbles,
        bot_qq=BOT_QQ,
        nickname="FishBot",
        node_max_chars=260,
        peer_bot_ids={PEER_BOT_QQ},
    )
    assert len(nodes) == len(chunks)
    for node in nodes:
        assert node["type"] == "node"
        assert node["data"]["user_id"] == BOT_QQ
        assert node["data"]["nickname"] == "FishBot"
        assert isinstance(node["data"]["content"], list) and node["data"]["content"]


def test_multi_bubble_and_multi_line_trigger_forward(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    # 5 short text bubbles -> triggers bubble threshold (>=5)
    five_bubbles = [BubbleSpec(text=f"第{i}点：很简短") for i in range(1, 6)]
    assert should_deliver_as_forward(five_bubbles, cfg) is True

    # 4 short bubbles -> stays normal
    assert should_deliver_as_forward(five_bubbles[:4], cfg) is False

    # 10 non-empty lines in 1 bubble (even if total chars < 360) -> triggers line threshold (>=10)
    ten_line_text = "\n".join(f"{i}. 步骤{i}" for i in range(1, 11))
    assert len(ten_line_text) < cfg.long_reply_forward_char_threshold
    assert should_deliver_as_forward([BubbleSpec(text=ten_line_text)], cfg) is True

    # Config kill-switch disables auto/explicit forwarding
    cfg_off = _make_config(tmp_path, long_reply_forward_enabled=False)
    assert should_deliver_as_forward(five_bubbles, cfg_off) is False
    assert should_deliver_as_forward([BubbleSpec(text="短内容", as_forward=True)], cfg_off) is False


def test_voice_only_never_forwarded_while_mixed_splits_cleanly(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    voice_only = [BubbleSpec(text="这是一段语音台词" * 30, voice_bytes=b"RIFF....", as_forward=True)]
    assert should_deliver_as_forward(voice_only, cfg) is False

    mixed = [
        BubbleSpec(text="长回答内容。" * 80),
        BubbleSpec(text="顺便发一段语音", voice_bytes=b"RIFF...."),
    ]
    assert should_deliver_as_forward(mixed, cfg) is True
    nodes = encode_forward_nodes(mixed, bot_qq=BOT_QQ, nickname="FishBot")
    assert len(nodes) >= 1
    assert all(
        seg.get("type") != "record"
        for n in nodes
        for seg in n["data"]["content"]
    )


# ---------------------------------------------------------------------------
# 2. Explicit emit_reply(..., as_forward=True, forward_title="...") Tool Flow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_emit_reply_explicit_as_forward_and_title(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    registry = ToolRegistry()
    register_action_tools(registry, config=cfg)
    registry.freeze()

    emit_spec = next(s for s in registry.specs() if s.name == "emit_reply")
    assert "as_forward" in emit_spec.parameters["properties"]
    assert "forward_title" in emit_spec.parameters["properties"]
    assert emit_spec.parameters["required"] == ["bubbles"]  # backwards-compatible!

    ctx = ToolContext(
        session_key=SessionKey(chat_type="group", chat_id=ALLOWED_GROUP),
        turn_id="turn_fwd_1",
        owner_qq=OWNER_QQ,
        bot_qq=BOT_QQ,
        peer_bot_ids={PEER_BOT_QQ},
        outbound_enabled=True,
    )
    res = await registry.execute(
        LLMToolCall(
            id="call_fwd_1",
            name="emit_reply",
            arguments=json.dumps(
                {
                    "bubbles": [{"text": "简短但需要转发归档的清单：\n1. A\n2. B"}],
                    "as_forward": True,
                    "forward_title": "待办清单",
                },
                ensure_ascii=False,
            ),
        ),
        ctx,
    )
    assert res.is_error is False
    assert res.is_terminal is True
    assert res.terminal_action == "emit_reply"
    bubbles = _bubbles_from_terminal_result(res, outbound_enabled=True)
    assert len(bubbles) == 1
    assert bubbles[0].as_forward is True
    assert bubbles[0].forward_title == "待办清单"
    assert should_deliver_as_forward(bubbles, cfg) is True

    # Backwards-compatible normal call without as_forward still defaults to False
    res_norm = await registry.execute(
        LLMToolCall(
            id="call_norm_1",
            name="emit_reply",
            arguments=json.dumps({"bubbles": [{"text": "早呀~"}]}, ensure_ascii=False),
        ),
        ctx,
    )
    assert res_norm.is_error is False
    norm_bubbles = _bubbles_from_terminal_result(res_norm, outbound_enabled=True)
    assert norm_bubbles[0].as_forward is False
    assert norm_bubbles[0].forward_title is None
    assert should_deliver_as_forward(norm_bubbles, cfg) is False


# ---------------------------------------------------------------------------
# 3. Safety Guards: Tag Sanitization, Peer-Bot, Shadow Dry-Run, Wrong Account, Allowlist
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_forward_tag_sanitization_and_peer_bot_guard(tmp_path: Path) -> None:
    del tmp_path
    transport = FakeTransport()
    actions = OneBotActions(transport, outbound_enabled=True)
    quote_cache = QuotePreviewCache()
    group_sk = SessionKey(chat_type="group", chat_id=ALLOWED_GROUP)
    quote_cache.put(
        group_sk,
        QuoteInfo(msg_id="777001", sender_id=PEER_BOT_QQ, sender_name="PeerBot", sender_role="peer_bot"),
    )
    codec = OneBotOutboundCodec(actions, quote_cache=quote_cache)

    # 1) Leaked internal tags stripped; tag-only bubble fails closed (aborted, 0 wire calls!)
    receipt_empty = await codec.send_forward_bubbles(
        group_sk,
        [BubbleSpec(text='<event id="1"><sender uid="1"/></event><turn_context>  </turn_context>', as_forward=True)],
        bot_qq=BOT_QQ,
        nickname="FishBot",
    )
    assert receipt_empty.status == "aborted"
    assert receipt_empty.mode == "forward"
    assert receipt_empty.node_count == 0
    assert transport.calls == []

    # 2) Valid text with leaked tags stripped cleanly before sending
    receipt_clean = await codec.send_forward_bubbles(
        group_sk,
        [BubbleSpec(text='<event id="1">这是干净的正文</event>\n\n第二段内容', as_forward=True, forward_title="干净标题")],
        bot_qq=BOT_QQ,
        nickname="FishBot",
    )
    assert receipt_clean.status == "sent"
    assert receipt_clean.mode == "forward"
    assert receipt_clean.node_count == 1
    assert len(transport.calls) == 1
    action_name, params = transport.calls[0]
    assert action_name == "send_group_forward_msg"
    assert params["group_id"] == int(ALLOWED_GROUP)
    assert params["source"] == "干净标题"
    assert "共 1 段" in params["summary"]
    assert params["prompt"] == "[合并转发] 干净标题"
    sent_text = params["messages"][0]["data"]["content"][0]["data"]["text"]
    assert "<event" not in sent_text
    assert "这是干净的正文" in sent_text

    # 3) Peer-bot @mention blocked!
    with pytest.raises(PeerBotTargetError):
        encode_forward_nodes(
            [BubbleSpec(text="回复你", at_user_ids=[PEER_BOT_QQ], as_forward=True)],
            bot_qq=BOT_QQ,
            nickname="FishBot",
            peer_bot_ids={PEER_BOT_QQ},
        )

    receipt_at_peer = await codec.send_forward_bubbles(
        group_sk,
        [BubbleSpec(text="回复你", at_user_ids=[PEER_BOT_QQ], as_forward=True)],
        bot_qq=BOT_QQ,
        nickname="FishBot",
        peer_bot_ids={PEER_BOT_QQ},
    )
    assert receipt_at_peer.status == "blocked"
    assert receipt_at_peer.mode == "forward"
    assert len(transport.calls) == 1  # no new wire call!

    # 4) Peer-bot quoted msg_id (via QuotePreviewCache) blocked!
    receipt_quote_peer = await codec.send_forward_bubbles(
        group_sk,
        [BubbleSpec(text="回复你", quote_msg_id="777001", as_forward=True)],
        bot_qq=BOT_QQ,
        nickname="FishBot",
        peer_bot_ids={PEER_BOT_QQ},
    )
    assert receipt_quote_peer.status == "blocked"
    assert receipt_quote_peer.mode == "forward"
    assert len(transport.calls) == 1


@pytest.mark.asyncio
async def test_forward_shadow_dry_run_wrong_account_lock_and_allowlist(tmp_path: Path) -> None:
    group_sk = SessionKey(chat_type="group", chat_id=ALLOWED_GROUP)
    owner_sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    bad_group_sk = SessionKey(chat_type="group", chat_id=UNAPPROVED_GROUP)
    stranger_sk = SessionKey(chat_type="private", chat_id=HUMAN_QQ)

    # 1) Shadow Mode: dry_run receipt recorded, ZERO wire calls!
    shadow_transport = FakeTransport()
    shadow_cfg = _make_config(tmp_path, outbound_enabled=False)
    gw_shadow = OneBotGateway(shadow_cfg)
    gw_shadow.actions = OneBotActions(shadow_transport, outbound_enabled=False)
    gw_shadow.outbound = OneBotOutboundCodec(gw_shadow.actions, quote_cache=gw_shadow.quote_cache)

    rec_shadow = await gw_shadow.deliver_forward_bubbles(
        owner_sk,
        [BubbleSpec(text="私聊长解答内容" * 70, forward_title="私聊教程")],
    )
    assert rec_shadow.status == "dry_run"
    assert rec_shadow.mode == "forward"
    assert rec_shadow.node_count >= 1
    assert shadow_transport.calls == []
    assert len(gw_shadow.actions.dry_run_log) == 1
    assert gw_shadow.actions.dry_run_log[0].action == "send_private_forward_msg"
    assert gw_shadow.actions.dry_run_log[0].params["user_id"] == int(OWNER_QQ)

    # 2) Wrong-account identity lock: OutboundBlockedError -> status="blocked", ZERO wire calls!
    locked_transport = FakeTransport(outbound_locked=True, outbound_lock_reason="wrong_account_mismatch")
    live_cfg = _make_config(tmp_path, outbound_enabled=True)
    gw_locked = OneBotGateway(live_cfg)
    gw_locked.actions = OneBotActions(locked_transport, outbound_enabled=True)
    gw_locked.outbound = OneBotOutboundCodec(gw_locked.actions, quote_cache=gw_locked.quote_cache)

    with pytest.raises(OutboundBlockedError):
        await gw_locked.actions.send_group_forward_msg(ALLOWED_GROUP, [])

    rec_locked = await gw_locked.deliver_forward_bubbles(
        group_sk,
        [BubbleSpec(text="应该被账号锁拦住" * 60)],
    )
    assert rec_locked.status == "blocked"
    assert rec_locked.mode == "forward"
    assert "wrong_account_mismatch" in (rec_locked.error or "")
    assert locked_transport.calls == []

    # 3) Outbound session allowlist block (unapproved group & stranger DM -> blocked, ZERO wire calls!)
    ok_transport = FakeTransport()
    gw_live = OneBotGateway(live_cfg)
    gw_live.actions = OneBotActions(ok_transport, outbound_enabled=True)
    gw_live.outbound = OneBotOutboundCodec(gw_live.actions, quote_cache=gw_live.quote_cache)

    rec_bad_grp = await gw_live.deliver_forward_bubbles(bad_group_sk, [BubbleSpec(text="不该发" * 100)])
    assert rec_bad_grp.status == "blocked"
    assert rec_bad_grp.error == "session_not_allowed"
    rec_stranger = await gw_live.deliver_forward_bubbles(stranger_sk, [BubbleSpec(text="不该发" * 100)])
    assert rec_stranger.status == "blocked"
    assert rec_stranger.error == "session_not_allowed"
    assert ok_transport.calls == []

    # Approved private owner DM succeeds with send_private_forward_msg!
    rec_owner = await gw_live.deliver_forward_bubbles(
        owner_sk,
        [BubbleSpec(text="第一段" * 80 + "\n\n" + "第二段" * 80, forward_title="给主人的说明")],
    )
    assert rec_owner.status == "sent"
    assert rec_owner.mode == "forward"
    assert rec_owner.node_count >= 1
    assert len(ok_transport.calls) == 1
    assert ok_transport.calls[0][0] == "send_private_forward_msg"
    assert ok_transport.calls[0][1]["user_id"] == int(OWNER_QQ)


# ---------------------------------------------------------------------------
# 4. OutboundDeliveryWorker: Forward Card + Trailing Voice + Automatic Fallback!
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_routes_short_normal_long_forward_and_trailing_voice(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, outbound_enabled=True)
    group_sk = SessionKey(chat_type="group", chat_id=ALLOWED_GROUP)
    normal_sent: List[BubbleSpec] = []
    forward_sent: List[tuple[List[BubbleSpec], str | None]] = []

    async def fake_normal_sender(_sk: SessionKey, bubble: BubbleSpec, _out: bool) -> DeliveryReceipt:
        normal_sent.append(bubble)
        return DeliveryReceipt(
            bubble_index=0,
            status="sent",
            msg_id=f"norm_{len(normal_sent)}",
            text_preview=bubble.text[:60],
            timestamp=time.time(),
            mode="normal",
        )

    async def fake_forward_sender(
        _sk: SessionKey,
        bubbles: Any,
        title: str | None,
        _out: bool,
    ) -> DeliveryReceipt:
        b_list = list(bubbles)
        forward_sent.append((b_list, title))
        return DeliveryReceipt(
            bubble_index=0,
            status="sent",
            msg_id=f"fwd_{len(forward_sent)}",
            text_preview=f"[合并转发:{title or '详细回复'}]",
            timestamp=time.time(),
            mode="forward",
            node_count=len(b_list),
        )

    worker = OutboundDeliveryWorker(
        cfg,
        sender=fake_normal_sender,
        forward_sender=fake_forward_sender,
        sleep_fn=_instant_sleep,
    )

    # A) Short 2-bubble casual chat -> stays normal bubbles!
    out_short = await worker.enqueue_and_deliver(
        group_sk,
        [BubbleSpec(text="晚上好呀~"), BubbleSpec(text="今天过得怎么样")],
        outbound_enabled=True,
    )
    assert len(normal_sent) == 2
    assert len(forward_sent) == 0
    assert all(r.mode == "normal" and r.status == "sent" for r in out_short.receipts)

    # B) Long 5-bubble spam + 1 trailing voice -> ONE forward card + 1 normal trailing voice!
    normal_sent.clear()
    forward_sent.clear()
    mixed_bubbles = [
        BubbleSpec(text=f"要点 {i}：说明内容", forward_title="五个要点" if i == 1 else None)
        for i in range(1, 6)
    ] + [BubbleSpec(text="顺口念一下", voice_bytes=b"RIFF1234")]

    out_mixed = await worker.enqueue_and_deliver(group_sk, mixed_bubbles, outbound_enabled=True)
    assert len(forward_sent) == 1
    assert len(forward_sent[0][0]) == 5
    assert forward_sent[0][1] == "五个要点"
    assert len(normal_sent) == 1
    assert normal_sent[0].voice_bytes == b"RIFF1234"
    assert len(out_mixed.receipts) == 2
    assert out_mixed.receipts[0].mode == "forward"
    assert out_mixed.receipts[0].node_count == 5
    assert out_mixed.receipts[1].mode == "normal"
    assert out_mixed.first_bubble_shipped is True


@pytest.mark.asyncio
async def test_worker_graceful_automatic_fallback_on_forward_rpc_failure(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, outbound_enabled=True)
    group_sk = SessionKey(chat_type="group", chat_id=ALLOWED_GROUP)

    # NapCat fails send_group_forward_msg, succeeds send_group_msg!
    transport = FakeTransport(fail_actions={"send_group_forward_msg"})
    gw = OneBotGateway(cfg)
    gw.actions = OneBotActions(transport, outbound_enabled=True)
    gw.outbound = OneBotOutboundCodec(gw.actions, quote_cache=gw.quote_cache)

    async def _normal(sk: SessionKey, b: BubbleSpec, out: bool) -> DeliveryReceipt:
        return await gw.deliver_bubble(sk, b, out)

    async def _forward(sk: SessionKey, bs: Any, title: str | None, out: bool) -> DeliveryReceipt:
        return await gw.deliver_forward_bubbles(sk, bs, title=title, outbound_enabled=out)

    worker = OutboundDeliveryWorker(
        cfg,
        sender=_normal,
        forward_sender=_forward,
        sleep_fn=_instant_sleep,
    )

    long_bubbles = [
        BubbleSpec(text="第一段详细解释：" + "内容" * 120),
        BubbleSpec(text="第二段详细解释：" + "内容" * 120),
    ]
    outcome = await worker.deliver(
        group_sk,
        long_bubbles,
        outbound_enabled=True,
        abort_event=asyncio.Event(),
    )

    # Forward RPC was attempted first, failed, then automatically fell back to 2 normal sends!
    called_actions = [name for name, _ in transport.calls]
    assert called_actions == ["send_group_forward_msg", "send_group_msg", "send_group_msg"]
    assert outcome.first_bubble_shipped is True
    assert outcome.aborted is False
    assert len(outcome.receipts) == 2
    assert all(r.status == "sent" and r.mode == "normal" for r in outcome.receipts)


@pytest.mark.asyncio
async def test_forward_nodes_support_text_plus_image_segment(tmp_path: Path) -> None:
    img_file = tmp_path / "demo.png"
    img_file.write_bytes(b"\x89PNG\r\n\x1a\nfake_png_bytes")

    bubbles = [
        BubbleSpec(
            text="这是图文并茂的长解答：" + "细节说明。" * 100,
            image_path=str(img_file),
            as_forward=True,
        )
    ]
    nodes = encode_forward_nodes(bubbles, bot_qq=BOT_QQ, nickname="FishBot", node_max_chars=300)
    assert len(nodes) >= 2
    last_segments = nodes[-1]["data"]["content"]
    img_segs = [s for s in last_segments if s.get("type") == "image"]
    assert len(img_segs) == 1
    assert img_segs[0]["data"]["sub_type"] == 0
    assert img_segs[0]["data"]["file"].startswith("base64://")


def test_frozen_system_prompt_config_and_gui_badge(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    p1 = build_frozen_system_prompt(cfg)
    p2 = build_frozen_system_prompt(cfg)
    assert p1 == p2
    assert "合并转发" in p1
    assert "as_forward" in p1

    safe = cfg.to_safe_dict()
    engine_safe = safe["engine"]
    assert engine_safe["long_reply_forward_enabled"] is True
    assert engine_safe["long_reply_forward_on_code_or_table"] is True
    assert engine_safe["long_reply_forward_char_threshold"] == 360
    assert engine_safe["long_reply_forward_bubble_threshold"] == 5
    assert engine_safe["long_reply_forward_line_threshold"] == 10
    assert engine_safe["long_reply_forward_node_max_chars"] == 500
    assert "Markdown" in p1
    assert "并行" in p1

    html_path = Path(__file__).resolve().parents[1] / "fish_harness" / "gui" / "static" / "index.html"
    html_text = html_path.read_text(encoding="utf-8")
    assert "合并转发" in html_text
    assert "mode === 'forward'" in html_text


@pytest.mark.asyncio
async def test_fish_harness_app_wires_forward_sender_and_enforces_allowlist(tmp_path: Path) -> None:
    from fish_harness.app import FishHarnessApp

    cfg = _make_config(tmp_path, outbound_enabled=True)
    harness = FishHarnessApp(cfg, enable_onebot=False, enable_sleep_time=False)
    try:
        assert harness.delivery_worker.forward_sender is not None

        # Unapproved group blocked even when live!
        bad_rec = await harness._deliver_forward_bubbles(
            SessionKey(chat_type="group", chat_id=UNAPPROVED_GROUP),
            [BubbleSpec(text="长内容" * 150)],
            "标题",
            True,
        )
        assert bad_rec.status == "blocked"
        assert bad_rec.mode == "forward"
        assert bad_rec.error == "session_not_allowed"

        # Approved group works cleanly through delivery_worker (offline fallback mode)
        out = await harness.delivery_worker.enqueue_and_deliver(
            SessionKey(chat_type="group", chat_id=ALLOWED_GROUP),
            [BubbleSpec(text="长解答段落一。" * 45 + "\n\n" + "长解答段落二。" * 45, forward_title="端到端测试")],
            outbound_enabled=True,
        )
        assert len(out.receipts) == 1
        assert out.receipts[0].status == "sent"
        assert out.receipts[0].mode == "forward"
        assert out.receipts[0].node_count >= 2
        assert out.first_bubble_shipped is True
    finally:
        await harness.stop()


def test_short_code_block_and_markdown_table_auto_forward_and_stay_intact(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    assert cfg.long_reply_forward_on_code_or_table is True

    # 1) Short reply (<100 chars) with fenced code block triggers auto-forward.
    short_code = "示例：\n```python\nprint(42)\n```"
    assert len(short_code) < 100
    assert contains_code_block_or_table(short_code) is True
    assert should_deliver_as_forward([BubbleSpec(text=short_code)], cfg) is True

    # Inline single backticks or plain pipes must NOT false-positive.
    assert contains_code_block_or_table("直接用 `print(42)` 就行啦") is False
    assert contains_code_block_or_table("选 A | 选 B 都可以") is False
    assert should_deliver_as_forward([BubbleSpec(text="直接用 `print(42)` 就行啦")], cfg) is False

    # 2) Short reply (<150 chars) with Markdown table triggers auto-forward.
    short_table = (
        "对比如下：\n"
        "| 模型 | 延迟 |\n"
        "| --- | ---: |\n"
        "| V4.1 | 0.8s |"
    )
    assert len(short_table) < 150
    assert contains_code_block_or_table(short_table) is True
    assert should_deliver_as_forward([BubbleSpec(text=short_table)], cfg) is True

    # Toggle off disables short code/table auto-forward (while long threshold still works).
    cfg_no_code_fwd = _make_config(tmp_path, long_reply_forward_on_code_or_table=False)
    assert should_deliver_as_forward([BubbleSpec(text=short_code)], cfg_no_code_fwd) is False
    assert should_deliver_as_forward([BubbleSpec(text=short_table)], cfg_no_code_fwd) is False

    # 3) split_text_for_forward_nodes keeps an entire Markdown table intact inside ONE node!
    intro = "下面是几种常见方案的详细参数与适用场景对比，方便你直接参考。" * 4
    md_table = (
        "| 方案名称 | 吞吐表现 | 延迟特征 | 适用场景说明 |\n"
        "| :--- | :---: | :---: | :--- |\n"
        "| 方案A-直连 | 高吞吐 | 超低延迟 | 适合实时交互与短响应 |\n"
        "| 方案B-批处理 | 极高吞吐 | 中等延迟 | 适合离线汇总与大批量计算 |\n"
        "| 方案C-流式代理 | 均衡吞吐 | 低首字延迟 | 适合长回答与多轮工具调用 |"
    )
    outro = "总体建议优先选流式方案，既稳又不刷屏。" * 4
    full_reply = f"{intro}\n\n{md_table}\n\n{outro}"
    chunks = split_text_for_forward_nodes(full_reply, node_max_chars=180)
    assert len(chunks) >= 3
    table_chunks = [c for c in chunks if "| 方案名称 |" in c]
    assert len(table_chunks) == 1
    assert md_table in table_chunks[0]
    assert "| 方案C-流式代理 |" in table_chunks[0]

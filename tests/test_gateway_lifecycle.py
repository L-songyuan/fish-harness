"""OneBot replay, recall and native replies, with no live QQ or model calls."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.engine.sq_eq import evaluate_pre_gate
from fish_harness.onebot import OneBotGateway
from fish_harness.types import BubbleSpec, SessionKey

GROUP = SessionKey.parse("group:300001")
OTHER = SessionKey.parse("group:300002")
DM = SessionKey.parse("private:200001")


def message(mid=-11, *segments, **changes):
    return {
        "post_type": "message",
        "self_id": 100001,
        "message_type": "group",
        "group_id": 300001,
        "user_id": 500001,
        "message_id": mid,
        "message": [*segments, {"type": "text", "data": {"text": "几点开？"}}],
        **changes,
    }


def notice(**changes):
    return {
        "post_type": "notice",
        "notice_type": "group_recall",
        "self_id": 100001,
        "group_id": 300001,
        "user_id": 500001,
        "operator_id": 500002,
        "message_id": -11,
        **changes,
    }


@pytest.fixture
def gateway(tmp_path):
    cfg = HarnessConfig(
        data_dir=tmp_path,
        allowed_group_ids=["300001", "300002"],
        group_talk_value=0,
    )
    return OneBotGateway(cfg, on_inbound_event=AsyncMock(), on_recall=AsyncMock())


async def test_replays_coalesce_after_success_only(gateway):
    callback = gateway._on_inbound_event
    callback.side_effect = [RuntimeError("retry"), None, None, None]
    raw = message(-11, {"type": "at", "data": {"qq": "100001"}})
    with pytest.raises(RuntimeError):
        await gateway._handle_raw_payload(raw)
    await asyncio.gather(*(gateway._handle_raw_payload(raw) for _ in range(3)))
    await gateway._handle_raw_payload({**raw, "message_id": "-11"})
    await gateway._handle_raw_payload(message(group_id=300002))
    await gateway._handle_raw_payload(message(-12))
    assert callback.await_count == 4
    assert callback.await_args_list[1].args[0].mentions_bot
    assert gateway.quote_cache.get(OTHER, "-11").sender_id == "500001"


async def test_invalid_ids_cannot_alias_unrelated_messages(gateway):
    for mid in (0, "0", None, "x", "x"):
        await gateway._handle_raw_payload(message(mid))
    ids = {call.args[0].msg_id for call in gateway._on_inbound_event.await_args_list}
    assert len(ids) == 5 and all(mid.startswith("evt-") for mid in ids)


async def test_recall_routes_by_original_author_and_account_even_when_paused(gateway):
    await gateway._handle_raw_payload(message())
    await gateway._handle_raw_payload(message(group_id=300002))
    gateway._config.engine.group_chat_paused = True
    for override in (
        {"self_id": 100002},
        {"self_id": None},
        {"group_id": 300003},
        {"user_id": 500002},
        {"message_id": 0},
        {"message_id": "invalid"},
        {"user_id": 0},
        {"notice_type": "friend_recall"},
        {"notice_type": "friend_recall", "group_id": None},
    ):
        await gateway._handle_raw_payload(notice(**override))
    gateway._on_recall.assert_not_awaited()
    assert gateway.quote_cache.get(GROUP, "-11")
    for _ in range(2):
        await gateway._handle_raw_payload(notice())
    gateway._on_recall.assert_awaited_once_with(GROUP, "-11", "500001")
    assert gateway.quote_cache.get(GROUP, "-11") is None
    assert gateway.quote_cache.get(OTHER, "-11")
    await gateway._handle_raw_payload(notice(notice_type="friend_recall", user_id=200001, group_id=None))
    gateway._on_recall.assert_awaited_with(DM, "-11", "200001")


@pytest.mark.parametrize("phase", ["image", "get_msg"])
async def test_recall_overtakes_slow_media_and_prevents_quote_recovery(gateway, phase):
    started, resume = asyncio.Event(), asyncio.Event()

    async def slow(*args, **kwargs):
        started.set()
        await resume.wait()
        if phase == "image":
            return [], "[图片]"
        return message()

    gateway.actions.get_msg = AsyncMock(side_effect=slow)
    gateway.inbound._decode_image_segment = slow
    reply = {"type": "reply", "data": {"id": "-11"}}
    pending = message(-11, {"type": "image", "data": {}}) if phase == "image" else message(12, reply)
    task = asyncio.create_task(gateway._handle_raw_payload(pending))
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        await asyncio.wait_for(gateway._handle_raw_payload(notice()), timeout=2)
        gateway._on_recall.assert_awaited_once_with(GROUP, "-11", "500001")
    finally:
        resume.set()
        await task
    await gateway._handle_raw_payload(message())
    await gateway._handle_raw_payload(message(13, reply))
    assert gateway.quote_cache.get(GROUP, "-11") is None
    events = [call.args[0] for call in gateway._on_inbound_event.await_args_list]
    assert [ev.msg_id for ev in events] == (["13"] if phase == "image" else ["12", "13"])
    assert all(ev.quote is None for ev in events)
    assert gateway.actions.get_msg.await_count == (1 if phase == "get_msg" else 0)
    segments = gateway.outbound.encode_bubble(BubbleSpec(text="好", quote_msg_id="-11"), session_key=GROUP)
    assert [seg["type"] for seg in segments] == ["text"]


@pytest.mark.parametrize("kind", ["text", "voice", "forward"])
async def test_real_send_is_quotable_without_rpc_and_self_echo_cannot_wake(gateway, kind, tmp_path):
    gateway.actions.get_msg = AsyncMock(return_value=None)
    ok = {"status": "ok", "retcode": 0, "data": {"message_id": -11}}
    gateway.transport.call_action = AsyncMock(
        side_effect=[
            {"status": "ok", "retcode": 0, "data": {"user_id": 100001}},
            ok,
        ]
    )
    assert await gateway.transport.verify_login_identity()
    gateway.outbound_enabled = True
    bubble = BubbleSpec(text="周六", image_path=str(tmp_path / "missing.png"))
    if kind == "voice":
        bubble = BubbleSpec(text="没有发出的文字", voice_bytes=b"audio")
    if kind == "forward":
        await gateway.deliver_forward_bubbles(GROUP, [bubble], title="活动安排")
    else:
        await gateway.send_bubble(GROUP, bubble)
    await gateway._handle_raw_payload(message(user_id=100001))
    gateway._on_inbound_event.assert_not_awaited()
    assert gateway.quote_cache.get(OTHER, "-11") is None
    assert gateway.quote_cache.get(DM, "-11") is None
    await gateway._handle_raw_payload(message(12, {"type": "reply", "data": {"id": "-11"}}))
    ev = gateway._on_inbound_event.await_args.args[0]
    gateway.actions.get_msg.assert_not_awaited()
    assert evaluate_pre_gate(ev, gateway._config).reason == "reply_to_bot"
    assert not ev.quote.has_image
    assert ev.quote.sender_id == "100001" and ev.quote.sender_role == "self"
    if kind == "voice":
        assert ev.quote.has_voice and ev.quote.text_preview == "[语音消息]"
    else:
        assert "周六" in ev.quote.text_preview
        assert ("活动安排" in ev.quote.text_preview) == (kind == "forward")
    await gateway._handle_raw_payload(notice(user_id=100001))
    gateway._on_recall.assert_awaited_once_with(GROUP, "-11", "100001")
    assert gateway.quote_cache.get(GROUP, "-11") is None


async def test_get_msg_cannot_recover_another_sessions_self_reply(gateway):
    wrong = message(user_id=100001)
    gateway.actions.get_msg = AsyncMock(
        side_effect=[
            {**wrong, "group_id": None},
            {**wrong, "message_id": -12},
            {**wrong, "group_id": None, "message_type": "private", "target_id": 200002},
        ]
    )
    for sk in (GROUP, GROUP, DM):
        quote = await gateway.inbound._resolve_quote(sk, "-11")
        assert not quote.text_preview and quote.sender_role != "self"
    assert len(gateway.quote_cache) == 0


async def test_late_send_ack_cannot_revive_recalled_self_quote(gateway):
    async def send(*args):
        await gateway._handle_raw_payload(notice(user_id=100001))
        return {"status": "ok", "retcode": 0, "data": {"message_id": -11}}

    gateway.actions.send_group_msg = send
    await gateway.send_bubble(GROUP, BubbleSpec(text="周六"))
    assert gateway.quote_cache.get(GROUP, "-11") is None


@pytest.mark.parametrize("forward", [False, True])
async def test_unsent_or_unaddressable_receipts_do_not_seed_self_quotes(gateway, forward):
    replies = [
        {"dry_run": True, "data": {"message_id": 11}},
        {"retcode": 100, "data": {"message_id": 12}},
        {"retcode": 0, "data": {"message_id": "0"}},
    ]
    send = AsyncMock(side_effect=replies)
    gateway.actions.send_group_msg = gateway.actions.send_group_forward_msg = send
    bubble = BubbleSpec(text="不应进入缓存")
    for _ in replies:
        if forward:
            await gateway.deliver_forward_bubbles(GROUP, [bubble])
        else:
            await gateway.send_bubble(GROUP, bubble)
    assert len(gateway.quote_cache) == 0

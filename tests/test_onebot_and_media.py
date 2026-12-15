"""Standalone unit tests for FishHarness OneBot v11 Gateway, Clean-Room Face Map, Media & OpenAI-Compatible ASR."""

from __future__ import annotations

import asyncio
import base64
import json
import wave
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import httpx
import pytest
from PIL import Image

from fish_harness.config import ASRProviderConfig, HarnessConfig
from fish_harness.onebot import (
    ASRError,
    ASRPolicyError,
    DEFAULT_ASR_BASE_URL,
    MediaResolver,
    OneBotActions,
    OneBotConnectionConfig,
    OneBotGateway,
    OneBotInboundCodec,
    OneBotOutboundCodec,
    OpenAIASRClient,
    OutboundBlockedError,
    PeerBotTargetError,
    QQHeartbeatMonitor,
    QQTransportClient,
    QuotePreviewCache,
    build_animation_storyboard,
    build_member_aliases,
    convert_text_mentions,
    describe_qq_face,
    find_qq_face_id_by_name,
    has_animation_provenance,
    merge_adjacent_mentions,
    normalize_image_for_storage,
    sanitize_outbound_text,
)
from fish_harness.types import BubbleSpec, PeerBotInfo, QuoteInfo, SessionKey

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
PEER_BOT_A = "400001"
PEER_BOT_B = "400002"
HUMAN_A = "500001"
ALLOWED_PM_USER = "500009"


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


def _make_png_bytes(color: tuple[int, int, int] = (40, 120, 220), size: tuple[int, int] = (32, 32)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(color: tuple[int, int, int] = (200, 90, 30), size: tuple[int, int] = (32, 32)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_animated_gif_bytes(frame_count: int = 10, size: tuple[int, int] = (48, 48)) -> bytes:
    frames: List[Image.Image] = []
    for i in range(frame_count):
        if i == 0:
            col = (0, 0, 0, 255)
        elif i == 1:
            col = (255, 255, 255, 255)
        else:
            col = ((i * 37) % 255, (i * 83) % 255, (i * 131) % 255, 200)
        img = Image.new("RGBA", size, (0, 0, 0, 0))
        patch = Image.new("RGBA", (size[0] // 2, size[1] // 2), col)
        img.paste(patch, ((i * 3) % (size[0] // 2), (i * 2) % (size[1] // 2)))
        frames.append(img)
    buf = BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        disposal=2,
    )
    return buf.getvalue()


def _make_mpo_bytes(size: tuple[int, int] = (40, 40)) -> bytes:
    f1 = Image.new("RGB", size, (220, 40, 40))
    f2 = Image.new("RGB", size, (40, 220, 40))
    buf = BytesIO()
    f1.save(buf, format="MPO", save_all=True, append_images=[f2])
    raw = buf.getvalue()
    with Image.open(BytesIO(raw)) as check:
        assert check.format == "MPO"
    return raw


def _make_wav_bytes(duration_ms: int = 100, sample_rate: int = 16000) -> bytes:
    buf = BytesIO()
    n_frames = int(sample_rate * duration_ms / 1000)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


def _make_test_config(tmp_path: Path, *, outbound_enabled: bool = False) -> HarnessConfig:
    return HarnessConfig(
        data_dir=tmp_path / "data",
        bot_qq=BOT_QQ,
        owner_qq=OWNER_QQ,
        nickname="FishBot",
        allowed_group_ids=[GROUP_ID],
        allowed_private_user_ids=[ALLOWED_PM_USER],
        peer_bots=[
            PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_A, nickname="PeerBotA"),
            PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_B, nickname="PeerBotB"),
        ],
        outbound_enabled=outbound_enabled,
        asr=ASRProviderConfig(enabled=True, model="whisper-1"),
    )


@dataclass
class _FakeWSMessage:
    type: int
    data: Any


class _FakeWebSocket:
    TEXT = 1
    CLOSE = 8

    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self._queue: asyncio.Queue[Optional[_FakeWSMessage]] = asyncio.Queue()
        self.sent_frames: List[Dict[str, Any]] = []
        self.closed = False
        self.close_code: Optional[int] = None

    async def send_str(self, data: str) -> None:
        frame = json.loads(data)
        self.sent_frames.append(frame)
        reply = self._responder(frame)
        if reply is not None:
            await self._queue.put(_FakeWSMessage(type=self.TEXT, data=json.dumps(reply)))

    async def push_event(self, event: Dict[str, Any]) -> None:
        await self._queue.put(_FakeWSMessage(type=self.TEXT, data=json.dumps(event)))

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.close_code = 1000
            await self._queue.put(_FakeWSMessage(type=self.CLOSE, data=1000))

    def __aiter__(self):
        return self

    async def __anext__(self) -> _FakeWSMessage:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


class _StubTransport:
    def __init__(self, *, outbound_locked: bool = False, lock_reason: str = "") -> None:
        self.outbound_locked = outbound_locked
        self.outbound_lock_reason = lock_reason
        self.calls: List[tuple[str, Dict[str, Any]]] = []
        self.handlers: Dict[str, Any] = {}

    async def call_action(
        self,
        action_name: str,
        params: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        p = dict(params)
        self.calls.append((action_name, p))
        handler = self.handlers.get(action_name)
        if callable(handler):
            res = handler(p)
            if asyncio.iscoroutine(res):
                return await res
            return res
        return {"status": "ok", "retcode": 0, "data": {"message_id": 999001}}


# ---------------------------------------------------------------------------
# 1. Transport, Dual-Channel Auth, Identity Guard & Heartbeat Monitor
# ---------------------------------------------------------------------------


def test_connection_config_redacts_token_in_display_url():
    cfg = OneBotConnectionConfig(host="127.0.0.1", port=3001, token="TEST_WS_TOK_001", bot_qq=BOT_QQ)
    assert cfg.build_ws_url() == "ws://127.0.0.1:3001"
    display = cfg.build_display_url()
    assert "TEST_WS_TOK_001" not in display
    assert display == "ws://127.0.0.1:3001?access_token=***"


@pytest.mark.asyncio
async def test_transport_identity_guard_unlocks_on_matching_bot_qq():
    captured_connect: Dict[str, Any] = {}
    opened = asyncio.Event()
    received_events: List[Dict[str, Any]] = []

    def responder(frame: Dict[str, Any]) -> Dict[str, Any]:
        action = frame["action"]
        echo = frame["echo"]
        if action == "get_login_info":
            return {"status": "ok", "retcode": 0, "echo": echo, "data": {"user_id": int(BOT_QQ), "nickname": "FishBot"}}
        return {"status": "ok", "retcode": 0, "echo": echo, "data": {"echoed": action}}

    fake_ws = _FakeWebSocket(responder)

    @asynccontextmanager
    async def connector(ws_url: str, headers: Dict[str, str], heartbeat: Optional[float]):
        captured_connect["ws_url"] = ws_url
        captured_connect["headers"] = headers
        captured_connect["heartbeat"] = heartbeat
        yield fake_ws

    async def on_opened():
        opened.set()

    async def on_payload(payload: Dict[str, Any]):
        received_events.append(payload)

    cfg = OneBotConnectionConfig(
        host="127.0.0.1",
        port=3001,
        token="tok123",
        bot_qq=BOT_QQ,
        reconnect_delay_sec=0.05,
    )
    client = QQTransportClient(
        cfg,
        on_payload=on_payload,
        on_connection_opened=on_opened,
        ws_connector=connector,
    )
    assert client.outbound_locked is True

    await client.start()
    try:
        await asyncio.wait_for(opened.wait(), timeout=2.0)
        assert "access_token=tok123" in captured_connect["ws_url"]
        assert captured_connect["headers"] == {"Authorization": "Bearer tok123"}
        assert client.identity_verified is True
        assert client.outbound_locked is False
        assert client.verified_bot_qq == BOT_QQ
        assert "tok123" not in json.dumps(client.status_snapshot())

        rpc_resp = await client.call_action("get_group_info", {"group_id": GROUP_ID})
        assert rpc_resp["data"]["echoed"] == "get_group_info"

        await fake_ws.push_event({"post_type": "message", "message_id": 123})
        await asyncio.sleep(0.05)
        assert any(ev.get("message_id") == 123 for ev in received_events)
    finally:
        await client.stop()
    assert client.outbound_locked is True


@pytest.mark.asyncio
async def test_transport_wrong_account_hard_locks_outbound_and_alerts():
    opened = asyncio.Event()
    mismatches: List[tuple[str, str, str]] = []

    def responder(frame: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "ok",
            "retcode": 0,
            "echo": frame["echo"],
            "data": {"user_id": int(OWNER_QQ), "nickname": "WrongMainAccount"},
        }

    fake_ws = _FakeWebSocket(responder)

    @asynccontextmanager
    async def connector(ws_url: str, headers: Dict[str, str], heartbeat: Optional[float]):
        yield fake_ws

    async def on_opened():
        opened.set()

    async def on_mismatch(expected: str, actual: str, reason: str):
        mismatches.append((expected, actual, reason))

    cfg = OneBotConnectionConfig(bot_qq=BOT_QQ, reconnect_delay_sec=0.05)
    client = QQTransportClient(
        cfg,
        on_connection_opened=on_opened,
        on_identity_mismatch=on_mismatch,
        ws_connector=connector,
    )
    await client.start()
    try:
        await asyncio.wait_for(opened.wait(), timeout=2.0)
        assert client.identity_verified is False
        assert client.outbound_locked is True
        assert "bot_qq_mismatch" in client.outbound_lock_reason
        assert len(mismatches) == 1
        assert mismatches[0][0] == BOT_QQ
        assert mismatches[0][1] == OWNER_QQ

        actions = OneBotActions(client, outbound_enabled=True)
        with pytest.raises(OutboundBlockedError):
            await actions.send_private_msg(OWNER_QQ, [{"type": "text", "data": {"text": "blocked"}}])
        assert not any(f["action"] == "send_private_msg" for f in fake_ws.sent_frames)
    finally:
        await client.stop()


@pytest.mark.asyncio
async def test_heartbeat_monitor_tracks_events_and_fires_timeout():
    timed_out = asyncio.Event()
    timed_out_ids: List[str] = []

    async def on_timeout(self_id: str):
        timed_out_ids.append(self_id)
        timed_out.set()

    mon = QQHeartbeatMonitor(on_timeout)
    await mon.observe_meta_event(
        {"meta_event_type": "lifecycle", "sub_type": "connect", "self_id": BOT_QQ},
        default_interval_sec=1.0,
    )
    await mon.observe_meta_event(
        {"meta_event_type": "heartbeat", "self_id": BOT_QQ, "interval": 1000, "status": {"online": True, "good": True}},
        default_interval_sec=1.0,
    )
    mon._last_heartbeat_at -= 5.0
    await asyncio.wait_for(timed_out.wait(), timeout=2.5)
    assert timed_out_ids == [BOT_QQ]
    await mon.stop()


# ---------------------------------------------------------------------------
# 2. Actions & Shadow Mode Hard Safety Gate
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_actions_shadow_mode_blocks_all_mutations_but_allows_queries():
    stub = _StubTransport(outbound_locked=False)
    stub.handlers["get_msg"] = lambda p: {"status": "ok", "retcode": 0, "data": {"message_id": p["message_id"]}}
    stub.handlers["get_forward_msg"] = lambda p: {
        "status": "ok",
        "retcode": 0,
        "data": {"data": {"content": [{"nickname": "A", "content": "hi"}]}},
    }

    actions = OneBotActions(stub, outbound_enabled=False)

    r1 = await actions.send_group_msg(GROUP_ID, [{"type": "text", "data": {"text": "hello"}}])
    r2 = await actions.send_private_msg(OWNER_QQ, [{"type": "text", "data": {"text": "hi"}}])
    r3 = await actions.delete_msg(12345)
    r4 = await actions.send_poke(int(OWNER_QQ), group_id=int(GROUP_ID))
    r5 = await actions.set_msg_emoji_like(12345, 76)
    r6 = await actions.send_group_ai_record(int(GROUP_ID), "voice-sample", "测试")

    for r in (r1, r2, r3, r4, r5, r6):
        assert r["dry_run"] is True
        assert r["status"] == "ok"
        assert str(r["data"]["message_id"]).startswith("dryrun-")

    assert len(stub.calls) == 0
    assert len(actions.dry_run_log) == 6

    msg = await actions.get_msg("555")
    assert msg == {"message_id": 555}
    fwd = await actions.get_forward_msg(forward_id="fwd-1")
    assert fwd == {"messages": [{"nickname": "A", "content": "hi"}]}
    assert [c[0] for c in stub.calls] == ["get_msg", "get_forward_msg"]


@pytest.mark.asyncio
async def test_actions_live_mode_respects_ai_record_zero_sentinel():
    stub = _StubTransport(outbound_locked=False)
    stub.handlers["send_group_ai_record"] = lambda p: {"status": "ok", "retcode": 0, "data": {"message_id": "0"}}
    actions = OneBotActions(stub, outbound_enabled=True)
    res = await actions.send_group_ai_record(GROUP_ID, "voice-sample", "你好呀")
    assert res["accepted_sentinel"] is True
    assert stub.calls[0][0] == "send_group_ai_record"


# ---------------------------------------------------------------------------
# 3. Clean-Room QQ Face Map
# ---------------------------------------------------------------------------


def test_clean_room_qq_face_map_lookup_fallback_and_reverse():
    assert describe_qq_face("179") == "[QQ表情:doge]"
    assert describe_qq_face(76) == "[QQ表情:赞]"
    assert describe_qq_face("999999") == "[QQ表情#999999]"
    assert find_qq_face_id_by_name("doge") == "179"
    assert find_qq_face_id_by_name("不存在的表情名") is None


# ---------------------------------------------------------------------------
# 4. Media Normalization (GIF Storyboard, MPO, Static Byte-Identical, Resolver)
# ---------------------------------------------------------------------------


def test_static_images_remain_byte_identical_without_animation_labels():
    png_raw = _make_png_bytes()
    jpg_raw = _make_jpeg_bytes()

    assert build_animation_storyboard(png_raw) is None
    assert build_animation_storyboard(jpg_raw) is None
    assert has_animation_provenance(png_raw) is False
    assert has_animation_provenance(jpg_raw) is False

    norm_png = normalize_image_for_storage(png_raw)
    assert norm_png.storage_bytes == png_raw
    assert norm_png.vision_bytes == png_raw
    assert norm_png.animated is False
    assert norm_png.frame_count == 1
    assert norm_png.mime_type == "image/png"

    norm_jpg = normalize_image_for_storage(jpg_raw)
    assert norm_jpg.storage_bytes == jpg_raw
    assert norm_jpg.vision_bytes == jpg_raw
    assert norm_jpg.animated is False
    assert norm_jpg.mime_type == "image/jpeg"


def test_animated_gif_builds_bounded_chronological_storyboard_and_clean_png():
    gif_raw = _make_animated_gif_bytes(frame_count=12)
    assert has_animation_provenance(gif_raw) is True

    sb = build_animation_storyboard(gif_raw, max_frames=8)
    assert sb is not None
    assert len(sb.frame_indices) <= 8
    assert sb.frame_indices == tuple(sorted(sb.frame_indices))
    assert sb.frame_indices[0] == 0
    assert sb.frame_indices[-1] == 11
    assert sb.source_frame_count == 12
    assert has_animation_provenance(sb.png_bytes) is True

    norm = normalize_image_for_storage(gif_raw)
    assert norm.raw_bytes == gif_raw
    assert norm.animated is True
    assert norm.frame_count == 12
    assert norm.mime_type == "image/png"
    assert norm.vision_mime_type == "image/png"
    assert norm.storyboard is not None
    with Image.open(BytesIO(norm.storage_bytes)) as storage_img:
        assert storage_img.format == "PNG"
        assert storage_img.mode == "RGB"


def test_mpo_image_normalizes_cleanly_to_rgb_png():
    mpo_raw = _make_mpo_bytes()
    norm = normalize_image_for_storage(mpo_raw)
    assert norm.source_format == "MPO"
    assert norm.animated is False
    assert norm.mime_type == "image/png"
    assert norm.vision_mime_type == "image/png"
    with Image.open(BytesIO(norm.storage_bytes)) as img:
        assert img.format == "PNG"
        assert img.mode == "RGB"


@pytest.mark.asyncio
async def test_media_resolver_fallback_chain_and_unicode_path(tmp_path: Path):
    png = _make_png_bytes()
    b64 = base64.b64encode(png).decode("ascii")

    resolver = MediaResolver()
    assert await resolver.resolve_image_bytes({"base64": b64}) == png
    assert await resolver.resolve_image_bytes({"file": f"base64://{b64}"}) == png

    cn_dir = tmp_path / "中文媒体缓存"
    cn_dir.mkdir()
    local_img = cn_dir / "猫猫.png"
    local_img.write_bytes(png)
    assert await resolver.resolve_image_bytes({"file": str(local_img)}) == png

    http_attempts: List[str] = []

    async def fake_http(url: str, max_bytes: int) -> Optional[bytes]:
        http_attempts.append(url)
        if "expired" in url:
            return None
        return png

    async def fake_get_image(file_id: str) -> Optional[Dict[str, Any]]:
        assert file_id == "abc123.jpg"
        return {"url": "https://fresh.qq.example/abc123.jpg"}

    resolver2 = MediaResolver(get_image_fn=fake_get_image, http_downloader=fake_http)
    got = await resolver2.resolve_image_bytes(
        {"file": "abc123.jpg", "url": "https://expired.qq.example/abc123.jpg"}
    )
    assert got == png
    assert http_attempts == [
        "https://expired.qq.example/abc123.jpg",
        "https://fresh.qq.example/abc123.jpg",
    ]


# ---------------------------------------------------------------------------
# 5. Generalized OpenAI-Compatible ASR Policy & Wire Call
# ---------------------------------------------------------------------------


def test_asr_optional_allowlist_policy_rejects_disallowed_models_and_endpoints():
    allowed_models = ["whisper-1", "FunAudioLLM/SenseVoiceSmall"]
    allowed_urls = ["https://api.openai.com/v1", "https://api.siliconflow.cn/v1"]

    for model in allowed_models:
        asr = OpenAIASRClient(
            api_key="dummy-key",
            model=model,
            base_url=allowed_urls[0],
            allowed_models=allowed_models,
            allowed_base_urls=allowed_urls,
        )
        assert asr.model == model

    with pytest.raises(ASRPolicyError):
        OpenAIASRClient(
            api_key="dummy-key",
            model="expensive-unlisted-model",
            base_url=allowed_urls[0],
            allowed_models=allowed_models,
        )

    with pytest.raises(ASRPolicyError):
        OpenAIASRClient(
            api_key="dummy-key",
            model="whisper-1",
            base_url="https://evil.example/v1",
            allowed_base_urls=allowed_urls,
        )


@pytest.mark.asyncio
async def test_asr_transcribes_wav_and_never_leaks_key():
    secret_val = "ASR_TEST_KEY_98765_SECRET"
    seen_auth: List[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization", ""))
        assert str(request.url) == f"{DEFAULT_ASR_BASE_URL}/audio/transcriptions"
        return httpx.Response(200, json={"text": "今天晚饭吃什么呀"})

    asr = OpenAIASRClient(
        api_key=secret_val,
        model="whisper-1",
        transport=httpx.MockTransport(handler),
    )
    text = await asr.transcribe_bytes(_make_wav_bytes())
    assert text == "今天晚饭吃什么呀"
    assert seen_auth == [f"Bearer {secret_val}"]

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "invalid"})

    asr_fail = OpenAIASRClient(
        api_key=secret_val,
        model="whisper-1",
        transport=httpx.MockTransport(fail_handler),
    )
    with pytest.raises(ASRError) as exc_info:
        await asr_fail.transcribe_bytes(_make_wav_bytes())
    assert secret_val not in str(exc_info.value)
    assert str(exc_info.value) == "asr_auth_rejected"


# ---------------------------------------------------------------------------
# 6. Inbound Codec (All Segments, mface, Role Tagging, Scoped Quotes & Voice Recovery)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_inbound_decodes_at_face_mface_gif_forward_and_roles(tmp_path: Path):
    cfg = _make_test_config(tmp_path)
    stub = _StubTransport()
    stub.handlers["get_group_member_info"] = lambda p: {
        "status": "ok",
        "retcode": 0,
        "data": {"card": "群名片A", "nickname": "Alice"},
    }
    stub.handlers["get_forward_msg"] = lambda p: {
        "status": "ok",
        "retcode": 0,
        "data": {
            "messages": [
                {"nickname": "张三", "content": [{"type": "text", "data": {"text": "第一条转发"}}]},
                {"nickname": "李四", "content": [{"type": "text", "data": {"text": "第二条转发"}}]},
            ]
        },
    }
    actions = OneBotActions(stub, outbound_enabled=False)

    gif_bytes = _make_animated_gif_bytes(frame_count=6)
    mface_png = _make_png_bytes((255, 200, 50))

    async def fake_http(url: str, max_bytes: int) -> Optional[bytes]:
        if "mface-ok" in url:
            return mface_png
        return None

    resolver = MediaResolver(get_image_fn=actions.get_image, http_downloader=fake_http)
    codec = OneBotInboundCodec(cfg, actions, media_resolver=resolver)

    payload = {
        "post_type": "message",
        "message_type": "group",
        "group_id": int(GROUP_ID),
        "user_id": int(OWNER_QQ),
        "message_id": 5001,
        "time": 1730000000,
        "sender": {"user_id": int(OWNER_QQ), "nickname": "主人昵称", "card": "主人名片"},
        "message": [
            {"type": "at", "data": {"qq": BOT_QQ}},
            {"type": "text", "data": {"text": " 看看这个 "}},
            {"type": "face", "data": {"id": "179"}},
            {"type": "image", "data": {"base64": base64.b64encode(gif_bytes).decode("ascii"), "sub_type": 1, "summary": "[搞笑动图]"}},
            {"type": "mface", "data": {"url": "https://gxh.vip.qq.com/mface-ok.png", "summary": "[商城贴纸]", "emoji_id": "e1"}},
            {"type": "mface", "data": {"url": "https://gxh.vip.qq.com/mface-404.png", "summary": "[离线商城表情]", "emoji_id": "e2"}},
            {"type": "forward", "data": {"id": "fwd-abc"}},
        ],
    }

    ev = await codec.decode_message_event(payload)
    assert ev is not None
    assert ev.session_key == SessionKey(chat_type="group", chat_id=GROUP_ID)
    assert ev.sender_role == "owner"
    assert ev.display_name == "主人名片"
    assert ev.mentions_bot is True
    assert BOT_QQ in ev.mentioned_ids
    assert "[QQ表情:doge]" in ev.text
    assert "[离线商城表情]" in ev.text
    assert ev.is_forward is True
    assert ev.forward_preview is not None
    assert "张三: 第一条转发" in ev.forward_preview
    assert "李四: 第二条转发" in ev.forward_preview

    kinds = [a.kind for a in ev.attachments]
    assert "gif_storyboard" in kinds
    assert "sticker" in kinds
    mface_att = next(a for a in ev.attachments if a.extra.get("source") == "mface")
    assert mface_att.caption == "[商城贴纸]"

    # Plain-text "@FishBot" WITHOUT real OneBot `at` segment MUST NOT set mentions_bot=True!
    plain_payload = {
        "post_type": "message",
        "message_type": "group",
        "group_id": int(GROUP_ID),
        "user_id": int(PEER_BOT_A),
        "message_id": 5002,
        "sender": {"user_id": int(PEER_BOT_A), "nickname": "PeerBotA"},
        "message": [{"type": "text", "data": {"text": "@FishBot 你好"}}],
    }
    ev_peer = await codec.decode_message_event(plain_payload)
    assert ev_peer is not None
    assert ev_peer.sender_role == "peer_bot"
    assert ev_peer.mentions_bot is False

    # Private allowlist allows owner + configured allowed_private_user_ids, rejects strangers
    assert codec.is_allowed_session(SessionKey(chat_type="private", chat_id=OWNER_QQ)) is True
    assert codec.is_allowed_session(SessionKey(chat_type="private", chat_id=ALLOWED_PM_USER)) is True
    assert codec.is_allowed_session(SessionKey(chat_type="private", chat_id="888888")) is False


@pytest.mark.asyncio
async def test_inbound_quote_scoping_and_voice_only_quote_asr_recovery(tmp_path: Path):
    cfg = _make_test_config(tmp_path)
    stub = _StubTransport()
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")

    def get_msg_handler(params: Dict[str, Any]) -> Dict[str, Any]:
        mid = str(params["message_id"])
        if mid == "7001":
            return {
                "status": "ok",
                "retcode": 0,
                "data": {
                    "message_id": 7001,
                    "message_type": "group",
                    "group_id": int(GROUP_ID),
                    "user_id": int(HUMAN_A),
                    "sender": {"user_id": int(HUMAN_A), "nickname": "群友A"},
                    "message": [{"type": "record", "data": {"file_id": "rec_7001"}}],
                },
            }
        if mid == "7002":
            return {
                "status": "ok",
                "retcode": 0,
                "data": {
                    "message_id": 7002,
                    "message_type": "group",
                    "group_id": 999999,
                    "user_id": 777777,
                    "sender": {"user_id": 777777, "nickname": "外群人"},
                    "message": [{"type": "text", "data": {"text": "外群机密消息"}}],
                },
            }
        return {"status": "failed", "retcode": 100}

    stub.handlers["get_msg"] = get_msg_handler
    stub.handlers["get_record"] = lambda p: {
        "status": "ok",
        "retcode": 0,
        "data": {"base64": wav_b64},
    }

    asr = OpenAIASRClient(
        api_key="asr-test-key",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "帮我定个八点闹钟"})),
    )
    actions = OneBotActions(stub, outbound_enabled=False)
    cache = QuotePreviewCache()
    cache.put(
        SessionKey(chat_type="group", chat_id="999999"),
        QuoteInfo(msg_id="8888", sender_id="1", text_preview="外群缓存"),
    )
    codec = OneBotInboundCodec(cfg, actions, asr=asr, quote_cache=cache)

    ev1 = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(OWNER_QQ),
            "message_id": 7010,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "reply", "data": {"id": "7001"}},
                {"type": "text", "data": {"text": "他刚才说啥"}},
            ],
        }
    )
    assert ev1 is not None and ev1.quote is not None
    assert ev1.quote.has_voice is True
    assert ev1.quote.voice_transcript == "帮我定个八点闹钟"
    assert "帮我定个八点闹钟" in ev1.quote.text_preview

    ev2 = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(OWNER_QQ),
            "message_id": 7011,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "reply", "data": {"id": "7002"}},
                {"type": "text", "data": {"text": "测试跨群隔离"}},
            ],
        }
    )
    assert ev2 is not None and ev2.quote is not None
    assert "外群机密消息" not in ev2.quote.text_preview

    assert cache.get(SessionKey(chat_type="group", chat_id=GROUP_ID), "8888") is None
    assert cache.get(SessionKey(chat_type="group", chat_id="999999"), "8888") is not None

    ev3 = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": int(OWNER_QQ),
            "message_id": 7012,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "reply", "data": {"id": "0"}},
                {"type": "text", "data": {"text": "普通消息"}},
            ],
        }
    )
    assert ev3 is not None and ev3.quote is None


# ---------------------------------------------------------------------------
# 7. Outbound Codec, Structural Tag Sanitizer & HARD Peer-Bot Target Guard
# ---------------------------------------------------------------------------


def test_outbound_tag_sanitizer_strips_internal_tags_and_fails_closed():
    assert sanitize_outbound_text('<event id="1" speaker="主">你好呀</event>') == "你好呀"
    assert sanitize_outbound_text(f'<sender user_id="{OWNER_QQ}">主人</sender> 晚安') == "主人 晚安"
    assert sanitize_outbound_text("你好 <turn_context ts='12:00'") == "你好"

    for leaked in (
        '<event id="123" role="owner"></event>',
        "<message><sender></sender></message>",
        "<system_note/>",
    ):
        cleaned = sanitize_outbound_text(leaked)
        assert cleaned == ""
        assert "呃呃" not in cleaned
        assert "懒得说" not in cleaned


@pytest.mark.asyncio
async def test_outbound_peer_bot_hard_guard_and_segment_encoding(tmp_path: Path):
    stub = _StubTransport(outbound_locked=False)
    actions = OneBotActions(stub, outbound_enabled=True)
    cache = QuotePreviewCache()
    session_key = SessionKey(chat_type="group", chat_id=GROUP_ID)
    cache.put(
        session_key,
        QuoteInfo(msg_id="666001", sender_id=PEER_BOT_A, sender_name="PeerBotA", sender_role="peer_bot"),
    )

    emoji_file = tmp_path / "cat.gif"
    emoji_raw = _make_animated_gif_bytes(frame_count=3)
    emoji_file.write_bytes(emoji_raw)

    codec = OneBotOutboundCodec(
        actions,
        quote_cache=cache,
        emoji_path_resolver=lambda eid: emoji_file if eid == "cat_emoji" else None,
        convert_face_slash=True,
    )

    with pytest.raises(PeerBotTargetError):
        codec.encode_bubble(
            BubbleSpec(text="你好", at_user_ids=[PEER_BOT_A]),
            session_key=session_key,
            peer_bot_ids={PEER_BOT_A},
        )
    receipt_at = await codec.send_bubble(
        session_key,
        BubbleSpec(text="你好", at_user_ids=[PEER_BOT_A]),
        peer_bot_ids={PEER_BOT_A},
    )
    assert receipt_at.status == "blocked"
    assert len(stub.calls) == 0

    with pytest.raises(PeerBotTargetError):
        codec.encode_bubble(
            BubbleSpec(text="回复你", quote_msg_id="666001"),
            session_key=session_key,
            peer_bot_ids={PEER_BOT_A},
        )
    receipt_quote = await codec.send_bubble(
        session_key,
        BubbleSpec(text="回复你", quote_msg_id="666002"),
        peer_bot_ids={PEER_BOT_A},
        peer_bot_msg_ids={"666002"},
    )
    assert receipt_quote.status == "blocked"
    assert len(stub.calls) == 0

    receipt_empty = await codec.send_bubble(
        session_key,
        BubbleSpec(text='<event id="1"></event>'),
    )
    assert receipt_empty.status == "aborted"
    assert len(stub.calls) == 0

    segs = codec.encode_bubble(
        BubbleSpec(
            text="<event>早上好</event> /doge",
            quote_msg_id="5001",
            at_user_ids=[OWNER_QQ, OWNER_QQ],
            emoji_id="cat_emoji",
        ),
        session_key=session_key,
        peer_bot_ids={PEER_BOT_A},
    )
    assert segs[0] == {"type": "reply", "data": {"id": "5001"}}
    assert [s for s in segs if s["type"] == "at"] == [{"type": "at", "data": {"qq": OWNER_QQ}}]
    assert any(s["type"] == "face" and s["data"]["id"] == "179" for s in segs)
    emoji_seg = next(s for s in segs if s["type"] == "image")
    assert emoji_seg["data"]["sub_type"] == 1
    assert emoji_seg["data"]["summary"] == "[动画表情]"
    assert base64.b64decode(emoji_seg["data"]["file"].removeprefix("base64://")) == emoji_raw

    wav = _make_wav_bytes()
    voice_segs = codec.encode_bubble(BubbleSpec(voice_bytes=wav))
    assert voice_segs == [{"type": "record", "data": {"file": f"base64://{base64.b64encode(wav).decode('ascii')}"}}]

    aliases = build_member_aliases(
        [
            {"user_id": OWNER_QQ, "card": "主人", "nickname": "主人"},
            {"user_id": PEER_BOT_A, "card": "PeerBotA", "nickname": "PeerBotA"},
        ],
        exclude_user_ids={PEER_BOT_A},
    )
    assert "PeerBotA" not in aliases
    converted = convert_text_mentions(
        [{"type": "text", "data": {"text": "@主人 @主人 @PeerBotA 来看"}}],
        aliases,
        forbidden_user_ids={PEER_BOT_A},
    )
    merged = merge_adjacent_mentions(converted)
    assert [s for s in merged if s["type"] == "at"] == [{"type": "at", "data": {"qq": OWNER_QQ}}]


# ---------------------------------------------------------------------------
# 8. End-to-End OneBotGateway Shadow-Mode Wiring
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_onebot_gateway_shadow_mode_end_to_end(tmp_path: Path):
    cfg = _make_test_config(tmp_path, outbound_enabled=False)
    inbound_events = []
    got_event = asyncio.Event()

    def responder(frame: Dict[str, Any]) -> Dict[str, Any]:
        if frame["action"] == "get_login_info":
            return {"status": "ok", "retcode": 0, "echo": frame["echo"], "data": {"user_id": int(BOT_QQ), "nickname": "FishBot"}}
        return {"status": "ok", "retcode": 0, "echo": frame["echo"], "data": {"message_id": 1}}

    fake_ws = _FakeWebSocket(responder)

    @asynccontextmanager
    async def connector(ws_url: str, headers: Dict[str, str], heartbeat: Optional[float]):
        yield fake_ws

    async def on_inbound(ev):
        inbound_events.append(ev)
        got_event.set()

    gw = OneBotGateway(cfg, on_inbound_event=on_inbound, ws_connector=connector)
    await gw.start()
    try:
        for _ in range(40):
            if gw.transport.identity_verified:
                break
            await asyncio.sleep(0.02)
        assert gw.transport.identity_verified is True

        await fake_ws.push_event(
            {
                "post_type": "message",
                "message_type": "group",
                "group_id": int(GROUP_ID),
                "user_id": int(OWNER_QQ),
                "message_id": 8801,
                "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
                "message": [{"type": "text", "data": {"text": "影子模式测试"}}],
            }
        )
        await asyncio.wait_for(got_event.wait(), timeout=2.0)
        assert len(inbound_events) == 1
        assert inbound_events[0].text == "影子模式测试"

        receipt = await gw.send_bubble(
            SessionKey(chat_type="group", chat_id=GROUP_ID),
            BubbleSpec(text="影子回复"),
        )
        assert receipt.status == "dry_run"
        assert not any(f["action"] == "send_group_msg" for f in fake_ws.sent_frames)
        assert gw.status_snapshot()["dry_run_count"] == 1

        gw.outbound_enabled = True
        sandbox_receipt = await gw.deliver_bubble(
            SessionKey(chat_type="group", chat_id=GROUP_ID),
            BubbleSpec(text="沙盒测试回复"),
            False,
        )
        assert sandbox_receipt.status == "dry_run"
        assert not any(f["action"] == "send_group_msg" for f in fake_ws.sent_frames)
    finally:
        await gw.stop()


@pytest.mark.asyncio
async def test_transport_reconnect_re_verifies_identity_and_locks_on_mismatch():
    attempt = 0
    connect_events = [asyncio.Event(), asyncio.Event()]
    ws_instances: List[_FakeWebSocket] = []

    @asynccontextmanager
    async def connector(ws_url: str, headers: Dict[str, str], heartbeat: Optional[float]):
        nonlocal attempt
        idx = attempt
        attempt += 1

        def responder(frame: Dict[str, Any]) -> Dict[str, Any]:
            if frame["action"] == "get_login_info":
                uid = int(BOT_QQ) if idx == 0 else 999999999
                return {"status": "ok", "retcode": 0, "echo": frame["echo"], "data": {"user_id": uid, "nickname": "x"}}
            return {"status": "ok", "retcode": 0, "echo": frame["echo"], "data": {}}

        ws = _FakeWebSocket(responder)
        ws_instances.append(ws)
        yield ws

    async def on_opened():
        if attempt - 1 < len(connect_events):
            connect_events[attempt - 1].set()

    cfg = OneBotConnectionConfig(bot_qq=BOT_QQ, reconnect_delay_sec=0.05)
    client = QQTransportClient(cfg, on_connection_opened=on_opened, ws_connector=connector)
    await client.start()
    try:
        await asyncio.wait_for(connect_events[0].wait(), timeout=2.0)
        assert client.identity_verified is True
        assert client.outbound_locked is False

        await ws_instances[0].close()
        await asyncio.wait_for(connect_events[1].wait(), timeout=2.0)
        assert client.identity_verified is False
        assert client.outbound_locked is True
        assert "bot_qq_mismatch" in client.outbound_lock_reason
    finally:
        await client.stop()


def test_static_single_frame_gif_and_animated_webp_normalization():
    static_gif_buf = BytesIO()
    Image.new("P", (32, 32), 1).save(static_gif_buf, format="GIF")
    norm_static_gif = normalize_image_for_storage(static_gif_buf.getvalue())
    assert norm_static_gif.source_format == "GIF"
    assert norm_static_gif.animated is False
    assert norm_static_gif.storyboard is None
    assert norm_static_gif.mime_type == "image/png"

    frames = [Image.new("RGBA", (40, 40), (i * 50, 255 - i * 40, 80, 255)) for i in range(5)]
    webp_buf = BytesIO()
    frames[0].save(webp_buf, format="WEBP", save_all=True, append_images=frames[1:], duration=90, loop=0)
    norm_webp = normalize_image_for_storage(webp_buf.getvalue())
    assert norm_webp.source_format == "WEBP"
    assert norm_webp.animated is True
    assert norm_webp.storyboard is not None
    assert norm_webp.frame_count == 5
    assert has_animation_provenance(norm_webp.vision_bytes) is True


@pytest.mark.asyncio
async def test_inbound_direct_record_json_cards_markdown_video_file_and_corrupt_image(tmp_path: Path):
    cfg = _make_test_config(tmp_path)
    stub = _StubTransport()
    wav_b64 = base64.b64encode(_make_wav_bytes()).decode("ascii")
    stub.handlers["get_record"] = lambda p: {"status": "ok", "retcode": 0, "data": {"base64": wav_b64}}
    actions = OneBotActions(stub, outbound_enabled=False)
    asr = OpenAIASRClient(
        api_key="asr-test-key",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"text": "直接语音消息测试"})),
    )
    codec = OneBotInboundCodec(cfg, actions, asr=asr)

    miniapp_json = json.dumps(
        {
            "app": "com.tencent.miniapp_01",
            "meta": {"detail_1": {"title": "哔哩哔哩", "desc": "搞笑猫猫合集", "qqdocurl": "https://b23.tv/abc"}},
        }
    )
    mannounce_json = json.dumps(
        {
            "app": "com.tencent.mannounce",
            "meta": {"mannounce": {"title": "群规", "text": "文明聊天", "encode": 0}},
        }
    )
    corrupt_b64 = base64.b64encode(b"not-a-valid-image-bytes").decode("ascii")

    ev = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": int(OWNER_QQ),
            "message_id": 9101,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "markdown", "data": {"content": "标题正文"}},
                {"type": "text", "data": {"text": "[markdown]"}},
                {"type": "record", "data": {"file_id": "rec_9101"}},
                {"type": "json", "data": {"data": miniapp_json}},
                {"type": "json", "data": {"data": mannounce_json}},
                {"type": "video", "data": {"file": "demo.mp4"}},
                {"type": "file", "data": {"name": "notes.pdf"}},
                {"type": "image", "data": {"base64": corrupt_b64, "summary": "[损坏图片]"}},
            ],
        }
    )
    assert ev is not None
    assert ev.sender_role == "owner"
    assert "标题正文" in ev.text
    assert "[markdown]" not in ev.text
    assert "[语音] 直接语音消息测试" in ev.text
    assert "[哔哩哔哩]" in ev.text and "搞笑猫猫合集" in ev.text
    assert "[群公告] 群规 - 文明聊天" in ev.text
    assert "[视频]" in ev.text
    assert "[文件: notes.pdf]" in ev.text
    assert "[损坏图片]" in ev.text
    assert any(a.kind == "voice" and a.transcript == "直接语音消息测试" for a in ev.attachments)
    assert any(a.kind == "video" for a in ev.attachments)
    assert any(a.kind == "file" for a in ev.attachments)


@pytest.mark.asyncio
async def test_outbound_live_private_image_and_voice_path_delivery(tmp_path: Path):
    stub = _StubTransport(outbound_locked=False)
    actions = OneBotActions(stub, outbound_enabled=True)
    codec = OneBotOutboundCodec(actions)

    img_path = tmp_path / "photo.png"
    img_raw = _make_png_bytes()
    img_path.write_bytes(img_raw)

    voice_path = tmp_path / "reply.wav"
    wav_raw = _make_wav_bytes()
    voice_path.write_bytes(wav_raw)

    pm = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    r_img = await codec.send_bubble(pm, BubbleSpec(text="给你看图", image_path=str(img_path)))
    assert r_img.status == "sent"
    assert stub.calls[0][0] == "send_private_msg"
    sent_segs = stub.calls[0][1]["message"]
    assert any(s["type"] == "image" and s["data"]["sub_type"] == 0 for s in sent_segs)

    r_voice = await codec.send_bubble(pm, BubbleSpec(voice_path=str(voice_path)))
    assert r_voice.status == "sent"
    assert stub.calls[1][0] == "send_private_msg"
    assert stub.calls[1][1]["message"][0]["type"] == "record"


# ---------------------------------------------------------------------------
# 9. Seam D Regressions: D1 (Pre-Decode Gate), D2 (Outbound Allowlist), D3 (Pause Bypass)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d1_unapproved_chats_drop_before_decode_with_zero_rpc_download_or_asr(tmp_path: Path):
    cfg = _make_test_config(tmp_path, outbound_enabled=False)
    emitted: List[Any] = []
    rpc_calls: List[str] = []
    http_calls: List[str] = []
    asr_calls: List[str] = []

    async def on_inbound(ev):
        emitted.append(ev)

    gw = OneBotGateway(cfg, on_inbound_event=on_inbound)
    stub = _StubTransport(outbound_locked=False)

    async def spy_call(action_name: str, params: Mapping[str, Any], *, timeout: Optional[float] = None):
        rpc_calls.append(action_name)
        return {"status": "ok", "retcode": 0, "data": {}}

    stub.call_action = spy_call  # type: ignore[method-assign]
    gw.actions = OneBotActions(stub, outbound_enabled=False)

    async def spy_http(url: str, max_bytes: int) -> Optional[bytes]:
        http_calls.append(url)
        return _make_png_bytes()

    gw.media_resolver = MediaResolver(get_image_fn=gw.actions.get_image, http_downloader=spy_http)
    gw.asr = OpenAIASRClient(
        api_key="asr-test-key",
        transport=httpx.MockTransport(lambda req: (asr_calls.append(str(req.url)), httpx.Response(200, json={"text": "x"}))[1]),
    )
    gw.inbound = OneBotInboundCodec(
        cfg,
        gw.actions,
        media_resolver=gw.media_resolver,
        asr=gw.asr,
        quote_cache=gw.quote_cache,
    )

    heavy_segments = [
        {"type": "reply", "data": {"id": "77001"}},
        {"type": "at", "data": {"qq": BOT_QQ}},
        {"type": "image", "data": {"file": "a.jpg", "url": "https://cdn.qq.example/a.jpg"}},
        {"type": "mface", "data": {"url": "https://gxh.vip.qq.com/m1.png", "summary": "[商城]"}},
        {"type": "record", "data": {"file_id": "rec_unapproved"}},
        {"type": "forward", "data": {"id": "fwd_unapproved"}},
    ]

    await gw._handle_raw_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": 999999,
            "user_id": int(OWNER_QQ),
            "message_id": 9901,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": heavy_segments,
        }
    )

    await gw._handle_raw_payload(
        {
            "post_type": "message",
            "message_type": "private",
            "user_id": 555555,
            "message_id": 9902,
            "sender": {"user_id": 555555, "nickname": "陌生人"},
            "message": heavy_segments,
        }
    )

    assert emitted == []
    assert rpc_calls == []
    assert http_calls == []
    assert asr_calls == []


@pytest.mark.asyncio
async def test_d2_outbound_defense_in_depth_blocks_unapproved_sessions_even_when_live(tmp_path: Path):
    cfg = _make_test_config(tmp_path, outbound_enabled=True)
    gw = OneBotGateway(cfg)
    stub = _StubTransport(outbound_locked=False)
    gw.transport = stub  # type: ignore[assignment]
    gw.actions = OneBotActions(stub, outbound_enabled=True)
    gw.outbound = OneBotOutboundCodec(gw.actions, quote_cache=gw.quote_cache)

    r_bad_group = await gw.deliver_bubble(
        SessionKey(chat_type="group", chat_id="999999"),
        BubbleSpec(text="不该发到外群"),
        True,
    )
    assert r_bad_group.status == "blocked"
    assert r_bad_group.error == "session_not_allowed"

    r_bad_dm = await gw.send_bubble(
        SessionKey(chat_type="private", chat_id="555555"),
        BubbleSpec(text="不该发给陌生人"),
    )
    assert r_bad_dm.status == "blocked"
    assert r_bad_dm.error == "session_not_allowed"

    r_bad_sbx = await gw.deliver_bubble(
        SessionKey(chat_type="private", chat_id="sandbox_owner"),
        BubbleSpec(text="沙盒不该外发"),
        True,
    )
    assert r_bad_sbx.status == "blocked"
    assert r_bad_sbx.error == "session_not_allowed"
    assert len(stub.calls) == 0

    r_ok_group = await gw.deliver_bubble(
        SessionKey(chat_type="group", chat_id=GROUP_ID),
        BubbleSpec(text="白名单群OK"),
        True,
    )
    assert r_ok_group.status == "sent"

    r_ok_dm = await gw.deliver_bubble(
        SessionKey(chat_type="private", chat_id=OWNER_QQ),
        BubbleSpec(text="主人私聊OK"),
        True,
    )
    assert r_ok_dm.status == "sent"

    r_ok_allowed_pm = await gw.deliver_bubble(
        SessionKey(chat_type="private", chat_id=ALLOWED_PM_USER),
        BubbleSpec(text="白名单私聊OK"),
        True,
    )
    assert r_ok_allowed_pm.status == "sent"
    assert [c[0] for c in stub.calls] == ["send_group_msg", "send_private_msg", "send_private_msg"]


@pytest.mark.asyncio
async def test_d3_group_chat_paused_allows_owner_at_bot_and_drops_others(tmp_path: Path):
    cfg = _make_test_config(tmp_path, outbound_enabled=True)
    cfg.group_chat_paused = True

    emitted: List[Any] = []
    rpc_calls: List[str] = []

    async def on_inbound(ev):
        emitted.append(ev)

    gw = OneBotGateway(cfg, on_inbound_event=on_inbound)
    stub = _StubTransport(outbound_locked=False)
    orig_call = stub.call_action

    async def spy_call(action_name: str, params: Mapping[str, Any], *, timeout: Optional[float] = None):
        rpc_calls.append(action_name)
        return await orig_call(action_name, params, timeout=timeout)

    stub.call_action = spy_call  # type: ignore[method-assign]
    gw.transport = stub  # type: ignore[assignment]
    gw.actions = OneBotActions(stub, outbound_enabled=True)
    gw.inbound = OneBotInboundCodec(cfg, gw.actions, quote_cache=gw.quote_cache)
    gw.outbound = OneBotOutboundCodec(gw.actions, quote_cache=gw.quote_cache)

    await gw._handle_raw_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(HUMAN_A),
            "message_id": 9801,
            "sender": {"user_id": int(HUMAN_A), "nickname": "Alice"},
            "message": [
                {"type": "reply", "data": {"id": "77001"}},
                {"type": "at", "data": {"qq": BOT_QQ}},
                {"type": "text", "data": {"text": "在吗"}},
            ],
        }
    )

    await gw._handle_raw_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(OWNER_QQ),
            "message_id": 9802,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "reply", "data": {"id": "77002"}},
                {"type": "text", "data": {"text": "@FishBot 随便聊聊"}},
            ],
        }
    )

    await gw._handle_raw_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": 999999,
            "user_id": int(OWNER_QQ),
            "message_id": 9803,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "at", "data": {"qq": BOT_QQ}},
                {"type": "text", "data": {"text": "外群叫你"}},
            ],
        }
    )

    assert emitted == []
    assert rpc_calls == []

    await gw._handle_raw_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(OWNER_QQ),
            "message_id": 9804,
            "sender": {"user_id": int(OWNER_QQ), "nickname": "主人"},
            "message": [
                {"type": "at", "data": {"qq": BOT_QQ}},
                {"type": "text", "data": {"text": " 出来一下"}},
            ],
        }
    )
    assert len(emitted) == 1
    assert emitted[0].sender_role == "owner"
    assert emitted[0].mentions_bot is True
    assert emitted[0].msg_id == "9804"

    reply_receipt = await gw.deliver_bubble(
        SessionKey(chat_type="group", chat_id=GROUP_ID),
        BubbleSpec(text="主人我来啦"),
        True,
    )
    assert reply_receipt.status == "sent"


# ---------------------------------------------------------------------------
# 10. Media Vision Bounds, Malformed GIF Duration Guard & Per-Session Ordering
# ---------------------------------------------------------------------------


def test_vision_downscaling_and_compression_preserves_small_static_images() -> None:
    from fish_harness.onebot.media import MAX_VISION_BYTES, MAX_VISION_SIDE

    small_png = _make_png_bytes((20, 140, 210), (64, 64))
    small_norm = normalize_image_for_storage(small_png)
    assert small_norm.vision_bytes == small_png
    assert small_norm.vision_width == 64
    assert small_norm.vision_height == 64

    # High-entropy 1800x1200 image exceeds both MAX_VISION_SIDE and MAX_VISION_BYTES as PNG.
    noise = Image.effect_noise((1800, 1200), 64.0).convert("RGB")
    buf = BytesIO()
    noise.save(buf, format="PNG")
    large_png = buf.getvalue()
    assert len(large_png) > MAX_VISION_BYTES

    large_norm = normalize_image_for_storage(large_png)
    assert large_norm.width == 1800
    assert large_norm.height == 1200
    assert max(large_norm.vision_width, large_norm.vision_height) <= MAX_VISION_SIDE
    assert len(large_norm.vision_bytes) <= MAX_VISION_BYTES
    with Image.open(BytesIO(large_norm.vision_bytes)) as check_img:
        assert check_img.size == (large_norm.vision_width, large_norm.vision_height)


def test_animation_storyboard_guards_invalid_and_none_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    import fish_harness.onebot.media as media_mod

    gif_bytes = _make_animated_gif_bytes(frame_count=4, size=(48, 48))
    real_open = media_mod.Image.open

    class _PoisonedDurationImage:
        def __init__(self, inner: Image.Image) -> None:
            self._inner = inner
            self._idx = 0

        def seek(self, idx: int) -> None:
            self._idx = idx
            self._inner.seek(idx)
            # Simulate GIF/WebP decoders emitting missing or malformed durations.
            self._inner.info["duration"] = None if idx == 0 else "bad-ms"

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __enter__(self) -> "_PoisonedDurationImage":
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
            return self._inner.__exit__(exc_type, exc, tb)

    with monkeypatch.context() as mp:
        mp.setattr(media_mod.Image, "open", lambda fp: _PoisonedDurationImage(real_open(fp)))
        sb = build_animation_storyboard(gif_bytes)
    assert sb is not None
    assert sb.source_frame_count == 4
    assert has_animation_provenance(sb.png_bytes) is True
    with Image.open(BytesIO(sb.png_bytes)) as sb_img:
        assert sb_img.size[0] > 0 and sb_img.size[1] > 0


@pytest.mark.asyncio
async def test_animated_inbound_storyboard_persisted_in_local_path_for_followup_turns(tmp_path: Path) -> None:
    from fish_harness.engine.surface import SurfaceBuilder
    from fish_harness.types import SessionEvent

    cfg = _make_test_config(tmp_path)
    gif_bytes = _make_animated_gif_bytes(frame_count=4, size=(40, 40))
    stub = _StubTransport()
    stub.handlers["get_image"] = lambda _p: {
        "status": "ok",
        "retcode": 0,
        "data": {"base64": base64.b64encode(gif_bytes).decode("ascii")},
    }
    actions = OneBotActions(stub, outbound_enabled=False)
    codec = OneBotInboundCodec(cfg, actions)

    ev = await codec.decode_message_event(
        {
            "post_type": "message",
            "message_type": "group",
            "group_id": int(GROUP_ID),
            "user_id": int(HUMAN_A),
            "message_id": 9901,
            "sender": {"user_id": int(HUMAN_A), "nickname": "群友"},
            "message": [{"type": "image", "data": {"file": "anim9901.gif"}}],
        }
    )
    assert ev is not None
    assert len(ev.attachments) == 1
    att = ev.attachments[0]
    assert att.animated is True
    assert att.local_path is not None
    assert Path(att.local_path).exists()
    assert has_animation_provenance(Path(att.local_path).read_bytes()) is True
    assert att.extra.get("storage_path") is not None
    assert att.extra["storage_path"] != att.local_path
    assert Path(att.extra["storage_path"]).exists()

    # After Turn 1 strips data_b64, Turn 2 SurfaceBuilder must rehydrate storyboard (not Frame 0).
    stripped = att.model_copy(update={"data_b64": None})
    ev_turn2 = ev.model_copy(update={"attachments": [stripped]})
    se = SessionEvent(
        session_key=ev.session_key,
        kind="inbound_batch",
        timestamp=ev.timestamp,
        payload={"events": [ev_turn2.model_dump()]},
    )
    msgs = SurfaceBuilder(cfg).build([se])
    image_urls = [
        part["image_url"]["url"]
        for m in msgs
        if isinstance(m.content, list)
        for part in m.content
        if part.get("type") == "image_url"
    ]
    assert len(image_urls) == 1
    b64_part = image_urls[0].split(",", 1)[1]
    rehydrated = base64.b64decode(b64_part)
    assert has_animation_provenance(rehydrated) is True
    assert rehydrated == Path(att.local_path).read_bytes()


@pytest.mark.asyncio
async def test_onebot_gateway_per_session_decode_preserves_arrival_order(tmp_path: Path) -> None:
    group_b = "300002"
    cfg = _make_test_config(tmp_path).with_overrides(allowed_group_ids=[GROUP_ID, group_b])

    emitted: List[tuple[str, str]] = []
    img_started = asyncio.Event()
    release_img = asyncio.Event()

    async def on_inbound(ev: Any) -> None:
        emitted.append((ev.session_key.canonical, ev.msg_id))

    gw = OneBotGateway(cfg, on_inbound_event=on_inbound)
    stub = _StubTransport()
    png_b64 = base64.b64encode(_make_png_bytes((90, 90, 220), (32, 32))).decode("ascii")

    async def slow_get_image(_params: Mapping[str, Any]) -> Dict[str, Any]:
        img_started.set()
        await asyncio.wait_for(release_img.wait(), timeout=2.0)
        return {"status": "ok", "retcode": 0, "data": {"base64": png_b64}}

    stub.handlers["get_image"] = slow_get_image
    gw.transport = stub  # type: ignore[assignment]
    gw.actions = OneBotActions(stub, outbound_enabled=False)
    gw.inbound = OneBotInboundCodec(cfg, gw.actions, quote_cache=gw.quote_cache)

    t_img = asyncio.create_task(
        gw._handle_raw_payload(
            {
                "post_type": "message",
                "message_type": "group",
                "group_id": int(GROUP_ID),
                "user_id": int(HUMAN_A),
                "message_id": 1001,
                "sender": {"user_id": int(HUMAN_A), "nickname": "群友"},
                "message": [{"type": "image", "data": {"file": "slow1001.png"}}],
            }
        )
    )
    await asyncio.wait_for(img_started.wait(), timeout=2.0)

    t_txt_same = asyncio.create_task(
        gw._handle_raw_payload(
            {
                "post_type": "message",
                "message_type": "group",
                "group_id": int(GROUP_ID),
                "user_id": int(HUMAN_A),
                "message_id": 1002,
                "sender": {"user_id": int(HUMAN_A), "nickname": "群友"},
                "message": [{"type": "text", "data": {"text": "这张图咋样"}}],
            }
        )
    )
    t_txt_other = asyncio.create_task(
        gw._handle_raw_payload(
            {
                "post_type": "message",
                "message_type": "group",
                "group_id": int(group_b),
                "user_id": int(HUMAN_A),
                "message_id": 2001,
                "sender": {"user_id": int(HUMAN_A), "nickname": "群友"},
                "message": [{"type": "text", "data": {"text": "另一个群消息"}}],
            }
        )
    )

    await asyncio.sleep(0.05)
    # Different session proceeds immediately while same session waits behind image decode.
    assert (f"group:{group_b}", "2001") in emitted
    assert (f"group:{GROUP_ID}", "1002") not in emitted

    release_img.set()
    await asyncio.gather(t_img, t_txt_same, t_txt_other)

    g1_msgs = [mid for sk, mid in emitted if sk == f"group:{GROUP_ID}"]
    assert g1_msgs == ["1001", "1002"]

"""Standalone ASGI, Web GUI, Support Assets, CLI & FishHarnessApp integration tests."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
import msgpack
import pytest
from PIL import Image
from pydantic import SecretStr

from fish_harness.cli import build_parser, main as cli_main
from fish_harness.config import (
    ASRProviderConfig,
    ChatProviderConfig,
    EmbeddingProviderConfig,
    HarnessConfig,
    ImageGenProviderConfig,
    TTSProviderConfig,
    WebSearchConfig,
)
from fish_harness.gui.server import TraceEventBus, create_gui_app, sanitize_secrets
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.store.memory import MemoryEngine
from fish_harness.types import InboundEvent, LLMToolSpec, PeerBotInfo, TurnTrace

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
PEER_BOT_A = "400001"
HUMAN_A = "500001"


def _make_png_bytes(color: tuple[int, int, int] = (56, 189, 248)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeToolRegistry:
    def specs(self) -> list[LLMToolSpec]:
        return [
            LLMToolSpec(
                name="memory_search",
                description="Search memory",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
                read_only=True,
                is_terminal=False,
            ),
            LLMToolSpec(
                name="emit_reply",
                description="Emit reply bubbles",
                parameters={"type": "object", "properties": {"bubbles": {"type": "array"}}},
                read_only=False,
                is_terminal=True,
            ),
        ]


class _FakeSleepDaemon:
    def __init__(self) -> None:
        self.running = True
        self.runs_completed = 1
        self.last_run_at = time.time() - 60
        self.triggered_sessions: list[str | None] = []

    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "idle_threshold_s": 300.0,
            "last_run_at": self.last_run_at,
            "runs_completed": self.runs_completed,
            "sessions_consolidated": 2,
            "compactions_created": 0,
            "last_error": None,
        }

    async def run_idle_sweep(self, *, force: bool = False) -> dict[str, Any]:
        self.triggered_sessions.append(None)
        self.runs_completed += 1
        self.last_run_at = time.time()
        return {"checked_sessions": 2, "consolidated_sessions": [f"private:{OWNER_QQ}"], "force": force}

    async def consolidate_session(self, session_key: str) -> dict[str, Any]:
        self.triggered_sessions.append(session_key)
        self.runs_completed += 1
        self.last_run_at = time.time()
        return {"session_key": session_key, "consolidated": True, "compacted": False}


class _FakeRuntime:
    def __init__(self, tmp_path: Path) -> None:
        self.config = HarnessConfig(
            data_dir=tmp_path / "data",
            db_path=tmp_path / "data" / "harness.db",
            media_cache_dir=tmp_path / "data" / "media",
            emoji_dir=tmp_path / "data" / "emoji",
            bot_qq=BOT_QQ,
            owner_qq=OWNER_QQ,
            nickname="FishBot",
            allowed_group_ids=[GROUP_ID],
            outbound_enabled=False,
            peer_bots=[
                PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_A, nickname="PeerBotA"),
            ],
            onebot_token=SecretStr("TEST_ONEBOT_TOKEN_SECRET_11111"),
            chat=ChatProviderConfig(
                name="Primary-DeepSeek",
                base_url="https://api.deepseek.com/v1",
                api_key=SecretStr("TEST_CHAT_KEY_SECRET_33333"),
                model="deepseek-chat",
                max_concurrency=3,
                shadow_max_concurrency=1,
            ),
            embedding=EmbeddingProviderConfig(
                enabled=True,
                name="Embedding",
                base_url="https://api.openai.com/v1",
                api_key=SecretStr("TEST_EMB_KEY_SECRET_44444"),
                model="text-embedding-3-small",
            ),
            image_gen=ImageGenProviderConfig(
                enabled=True,
                name="ImageGen",
                base_url="https://api.openai.com/v1",
                api_key=SecretStr("TEST_IMG_KEY_SECRET_55555"),
                model="gpt-image-1",
            ),
            asr=ASRProviderConfig(
                enabled=True,
                name="ASR",
                base_url="https://api.openai.com/v1",
                api_key=SecretStr("TEST_ASR_KEY_SECRET_66666"),
                model="whisper-1",
            ),
            tts=TTSProviderConfig(
                enabled=True,
                name="TTS",
                base_url="https://api.openai.com/v1",
                api_key=SecretStr("TEST_TTS_KEY_SECRET_77777"),
                model="gpt-4o-mini-tts",
            ),
            web_search=WebSearchConfig(
                tavily_api_key=SecretStr("TEST_TAVILY_SECRET_88888"),
                exa_api_key=SecretStr("TEST_EXA_SECRET_99999"),
            ),
        )
        self.config.ensure_runtime_dirs()
        self.db = HarnessDB(self.config.db_path)
        self.memory_engine = MemoryEngine(self.db)
        self.emoji_store = EmojiStore(self.db, self.config.emoji_dir)
        self.scheduler = ProviderConcurrencyScheduler(max_concurrency=self.config.effective_max_concurrency)
        self.tool_registry = _FakeToolRegistry()
        self.sleep_time_daemon = _FakeSleepDaemon()
        self.trace_bus = TraceEventBus()
        self.wrong_account_locked = False
        self.sandbox_calls: list[tuple[InboundEvent, bool]] = []
        self.qq_sends: int = 0

    def get_onebot_status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "connected": True,
            "login_verified": not self.wrong_account_locked,
            "verified_qq": "999999999" if self.wrong_account_locked else self.config.bot_qq,
            "ws_url": "ws://127.0.0.1:3001?access_token=TEST_ONEBOT_TOKEN_SECRET_11111",
            "last_heartbeat_at": None,
            "reconnect_count": 0,
            "wrong_account_locked": self.wrong_account_locked,
        }

    async def run_sandbox_turn(self, event: InboundEvent, *, reset_session: bool = False) -> TurnTrace:
        self.sandbox_calls.append((event, reset_session))
        action = "stay_silent" if event.sender_role == "peer_bot" else "emit_reply"
        bubbles = [] if action == "stay_silent" else [{"text": f"收到啦：{event.text}"}]
        trace = TurnTrace(
            trace_id=f"tr_sbx_{len(self.sandbox_calls)}",
            session_key=event.session_key.canonical,
            started_at=time.time() - 0.5,
            ended_at=time.time(),
            trigger_reason="sandbox",
            inbound_msg_ids=[event.msg_id],
            inbound_summary=[
                {
                    "msg_id": event.msg_id,
                    "sender_id": event.sender_id,
                    "sender_name": event.display_name,
                    "sender_role": event.sender_role,
                    "text": event.text,
                    "attachments": len(event.attachments),
                    "mentions_bot": event.mentions_bot,
                }
            ],
            model="deepseek-chat",
            effort="low",
            rounds=1,
            llm_calls=1,
            prompt_tokens=1000,
            cached_tokens=850,
            completion_tokens=60,
            reasoning_tokens=30,
            ttft_ms=420.0,
            total_ms=1150.0,
            reasoning_steps=["这是一条沙盒思考过程"],
            tool_calls_log=[
                {
                    "round": 1,
                    "tool_call_id": "call_1",
                    "name": action,
                    "arguments": "{}",
                    "output_preview": "ok",
                    "is_error": False,
                    "is_terminal": True,
                    "duration_ms": 2.5,
                }
            ],
            action_taken=action,
            bubbles_emitted=bubbles,
            bubbles_delivered=[],
            shadow_mode=False,
        )
        self.db.save_turn_trace(trace)
        return trace


@pytest.fixture()
def gui_env(tmp_path: Path):
    rt = _FakeRuntime(tmp_path)
    app = create_gui_app(rt, event_bus=rt.trace_bus, sse_keepalive_sec=1.0)
    yield rt, app
    rt.db.close()


@pytest.mark.asyncio
async def test_index_html_served_support_assets_and_zero_external_cdn(gui_env):
    _, app = gui_env
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        resp = await client.get("/")
        assert resp.status_code == 200
        html = resp.text
        for tab_label in ("总览", "实时对话与思维链", "记忆与画像", "表情包库", "测试沙盒", "系统与配置"):
            assert tab_label in html
        assert "cdn.jsdelivr" not in html.lower()
        assert "unpkg.com" not in html.lower()
        assert "googleapis.com" not in html.lower()

        # Voluntary sponsor UI + disclaimer present in GUI
        assert "支持项目" in html
        assert "/support-assets/alipay.jpg" in html
        assert "/support-assets/wechat-pay.png" in html
        assert "https://paypal.me/buzhengzhe" in html
        assert "本项目始终免费、源码可用。赞助完全自愿，不影响软件功能、授权或问题处理。" in html
        assert "MITNC-1.0 · 完全自愿" in html
        assert "Apache-2.0" not in html

        # Authorized support assets serve cleanly with strict allowlist
        r_ali = await client.get("/support-assets/alipay.jpg")
        assert r_ali.status_code == 200
        assert r_ali.headers["content-type"].startswith("image/jpeg")
        assert len(r_ali.content) > 1000

        r_wx = await client.get("/support-assets/wechat-pay.png")
        assert r_wx.status_code == 200
        assert r_wx.headers["content-type"].startswith("image/png")
        assert len(r_wx.content) > 1000

        # Non-allowlisted files and path traversal MUST return 404
        for bad_path in (
            "/support-assets/index.html",
            "/support-assets/..%2Findex.html",
            "/support-assets/secret.txt",
        ):
            r_bad = await client.get(bad_path)
            assert r_bad.status_code == 404


@pytest.mark.asyncio
async def test_health_status_config_and_secret_masking(gui_env):
    rt, app = gui_env
    bad_trace = TurnTrace(
        trace_id="tr_secret_test",
        session_key=f"private:{OWNER_QQ}",
        started_at=time.time() - 2,
        ended_at=time.time() - 1,
        trigger_reason="private_chat",
        model="deepseek-chat",
        effort="low",
        rounds=1,
        llm_calls=1,
        prompt_tokens=2000,
        cached_tokens=1600,
        completion_tokens=120,
        reasoning_tokens=40,
        ttft_ms=500.0,
        total_ms=1500.0,
        action_taken="error",
        error="Upstream echoed TEST_CHAT_KEY_SECRET_33333 and TEST_ONEBOT_TOKEN_SECRET_11111",
        shadow_mode=True,
    )
    rt.db.save_turn_trace(bad_trace)

    forbidden_secrets = [
        "TEST_ONEBOT_TOKEN_SECRET_11111",
        "TEST_CHAT_KEY_SECRET_33333",
        "TEST_EMB_KEY_SECRET_44444",
        "TEST_IMG_KEY_SECRET_55555",
        "TEST_ASR_KEY_SECRET_66666",
        "TEST_TTS_KEY_SECRET_77777",
        "TEST_TAVILY_SECRET_88888",
        "TEST_EXA_SECRET_99999",
    ]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        for path in ("/api/health", "/api/status", "/api/config", "/api/metrics", "/api/traces", "/api/sessions"):
            resp = await client.get(path)
            assert resp.status_code == 200, path
            body = resp.text
            for sec in forbidden_secrets:
                assert sec not in body, f"Secret leaked in {path}: {sec}"

        status_data = (await client.get("/api/status")).json()
        assert status_data["mode"] == "shadow"
        assert status_data["outbound_enabled"] is False
        assert status_data["bot_qq"] == BOT_QQ
        assert status_data["owner_qq"] == OWNER_QQ
        assert status_data["nickname"] == "FishBot"
        assert status_data["allowed_group_ids"] == [GROUP_ID]
        assert status_data["chat_provider_name"] == "Primary-DeepSeek"
        assert status_data["chat_model"] == "deepseek-chat"
        assert status_data["scheduler"]["max_concurrency"] == 1

        cfg_data = (await client.get("/api/config")).json()
        assert len(cfg_data["tools"]) == 2
        assert cfg_data["config"]["providers"]["chat"]["has_api_key"] is True
        assert cfg_data["config"]["providers"]["embedding"]["has_api_key"] is True

        traces_data = (await client.get("/api/traces")).json()
        assert "***REDACTED***" in traces_data["traces"][0]["error"]


@pytest.mark.asyncio
async def test_metrics_aggregation_and_sessions(gui_env):
    rt, app = gui_env
    now = time.time()
    for i, (pt, ct, calls, ttft, total, act) in enumerate(
        [
            (1000, 800, 1, 400.0, 1200.0, "emit_reply"),
            (2000, 1800, 2, 600.0, 2400.0, "emit_reply"),
            (1000, 900, 1, 500.0, 900.0, "stay_silent"),
        ],
        start=1,
    ):
        rt.db.save_turn_trace(
            TurnTrace(
                trace_id=f"tr_m_{i}",
                session_key=f"group:{GROUP_ID}",
                started_at=now - (10 - i),
                ended_at=now - (9 - i),
                trigger_reason="at_bot",
                llm_calls=calls,
                prompt_tokens=pt,
                cached_tokens=ct,
                completion_tokens=100,
                reasoning_tokens=50,
                ttft_ms=ttft,
                total_ms=total,
                action_taken=act,
                shadow_mode=True,
            )
        )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        mt = (await client.get("/api/metrics")).json()
        assert mt["total_turns"] == 3
        assert mt["kv_cache_hit_rate"] == pytest.approx(3500 / 4000, rel=1e-3)
        assert mt["avg_llm_calls_per_turn"] == pytest.approx(4 / 3, rel=1e-2)
        assert mt["ttft_p50_ms"] == 500.0
        assert mt["ttft_p95_ms"] == 600.0
        assert mt["actions_breakdown"]["emit_reply"] == 2
        assert mt["actions_breakdown"]["stay_silent"] == 1

        sess = (await client.get("/api/sessions")).json()["sessions"]
        assert len(sess) == 1
        assert sess[0]["session_key"] == f"group:{GROUP_ID}"
        assert sess[0]["trace_count"] == 3


@pytest.mark.asyncio
async def test_sse_traces_stream_pushes_events_and_masks_secrets(gui_env):
    rt, app = gui_env
    transport = httpx.ASGITransport(app=app)
    received: list[tuple[str, dict[str, Any]]] = []

    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        r_once = await client.get("/api/traces/stream?once=true")
        assert r_once.status_code == 200
        assert "event: connected" in r_once.text

        async def _publisher():
            for _ in range(100):
                if rt.trace_bus.subscriber_count > 0:
                    break
                await asyncio.sleep(0.01)
            rt.trace_bus.publish_trace(
                TurnTrace(
                    trace_id="tr_live_sse_1",
                    session_key=f"private:{OWNER_QQ}",
                    started_at=time.time(),
                    ended_at=time.time(),
                    action_taken="emit_reply",
                    bubbles_emitted=[{"text": "hi from sse TEST_CHAT_KEY_SECRET_33333"}],
                    shadow_mode=True,
                )
            )

        pub_task = asyncio.create_task(_publisher())
        resp = await client.get("/api/traces/stream?max_events=1")
        await asyncio.wait_for(pub_task, timeout=3.0)
        assert resp.status_code == 200
        cur_event = ""
        for line in resp.text.splitlines():
            if line.startswith("event:"):
                cur_event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                received.append((cur_event, json.loads(line.split(":", 1)[1].strip())))

    event_names = [e for e, _ in received]
    assert "connected" in event_names
    assert "trace" in event_names
    trace_payload = next(p for e, p in received if e == "trace")
    assert trace_payload["trace_id"] == "tr_live_sse_1"
    assert "TEST_CHAT_KEY_SECRET_33333" not in json.dumps(trace_payload)
    assert "***REDACTED***" in trace_payload["bubbles_emitted"][0]["text"]


@pytest.mark.asyncio
async def test_memory_pinned_crud_search_and_profiles(gui_env):
    rt, app = gui_env
    rt.memory_engine.upsert_fact(
        content="小蓝猫喜欢蓝白配色的针织衫",
        session_key=f"group:{GROUP_ID}",
        fact_key="style_pref",
        authority="direct_user",
    )
    rt.memory_engine.add_episode(
        title="深夜猫猫讨论",
        summary="大家一起聊了橘猫和三花猫",
        session_key=f"group:{GROUP_ID}",
        participants=["Owner", "FishBot"],
    )
    rt.memory_engine.upsert_person_profile(
        person_id="p_owner",
        user_id=OWNER_QQ,
        canonical_name="Owner",
        profile_text="温柔且喜欢调试 AI",
        aliases=["老大", "群主"],
    )
    rt.memory_engine.upsert_person_profile(
        person_id="p_bot",
        user_id=PEER_BOT_A,
        canonical_name="PeerBotA",
        profile_text="群内另一个机器人",
        aliases=["同伴机器人"],
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        r_create = await client.post(
            "/api/memory/pinned",
            json={"scope_key": f"group:{GROUP_ID}", "key": "暗号", "content": "喊开饭啦就休息"},
        )
        assert r_create.status_code == 200
        created = r_create.json()["item"]
        assert created["key"] == "暗号"

        pinned = (await client.get("/api/memory/pinned")).json()["items"]
        assert any(p["id"] == created["id"] for p in pinned)

        res = (await client.get("/api/memory/search", params={"q": "针织衫"})).json()
        assert len(res["entries"]) >= 1
        res_ep = (await client.get("/api/memory/search", params={"q": "橘猫"})).json()
        assert len(res_ep["episodes"]) >= 1

        profiles = (await client.get("/api/memory/profiles")).json()["profiles"]
        by_uid = {p["user_id"]: p for p in profiles}
        assert by_uid[OWNER_QQ]["is_owner"] is True
        assert "老大" in by_uid[OWNER_QQ]["aliases"]
        assert by_uid[PEER_BOT_A]["is_peer_bot"] is True

        r_del = await client.delete(f"/api/memory/pinned/{created['id']}")
        assert r_del.status_code == 200
        r_del2 = await client.delete(f"/api/memory/pinned/{created['id']}")
        assert r_del2.status_code == 404


@pytest.mark.asyncio
async def test_emoji_gallery_serve_toggle_and_traversal_guard(gui_env):
    rt, app = gui_env
    png_bytes = _make_png_bytes((20, 184, 166))
    ingest = rt.emoji_store.ingest(png_bytes, description="开心猫猫", is_registered=False)
    eid = ingest.emoji["emoji_id"]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        listing = (await client.get("/api/emojis")).json()
        assert listing["total"] == 1
        assert listing["items"][0]["emoji_hash"] == eid

        file_resp = await client.get(f"/api/emojis/{eid}/file")
        assert file_resp.status_code == 200
        assert file_resp.headers["content-type"].startswith("image/png")
        assert file_resp.content == png_bytes

        bad_resp = await client.get("/api/emojis/..%5C..%5Csecret/file")
        assert bad_resp.status_code in (400, 404)

        r_reg = await client.post(f"/api/emojis/{eid}/toggle", json={"action": "register"})
        assert r_reg.status_code == 200
        assert r_reg.json()["item"]["is_registered"] is True

        r_ban = await client.post(f"/api/emojis/{eid}/toggle", json={"action": "ban"})
        assert r_ban.status_code == 200
        assert r_ban.json()["item"]["is_banned"] is True
        assert r_ban.json()["item"]["is_registered"] is False

        r_bad_act = await client.post(f"/api/emojis/{eid}/toggle", json={"action": "explode"})
        assert r_bad_act.status_code == 400


@pytest.mark.asyncio
async def test_outbound_killswitch_confirmation_and_wrong_account_lock(gui_env):
    rt, app = gui_env
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        r1 = await client.post("/api/control/outbound", json={"outbound_enabled": True, "confirm": False})
        assert r1.status_code == 400
        assert rt.config.outbound_enabled is False

        rt.wrong_account_locked = True
        r2 = await client.post("/api/control/outbound", json={"outbound_enabled": True, "confirm": True})
        assert r2.status_code == 409
        assert rt.config.outbound_enabled is False

        rt.wrong_account_locked = False
        r3 = await client.post("/api/control/outbound", json={"outbound_enabled": True, "confirm": True})
        assert r3.status_code == 200
        assert r3.json()["outbound_enabled"] is True
        assert r3.json()["max_concurrency"] == 3
        assert rt.scheduler.snapshot().max_concurrency == 3

        r4 = await client.post("/api/control/outbound", json={"outbound_enabled": False})
        assert r4.status_code == 200
        assert r4.json()["outbound_enabled"] is False
        assert r4.json()["max_concurrency"] == 1
        assert rt.scheduler.snapshot().max_concurrency == 1


@pytest.mark.asyncio
async def test_sandbox_send_forces_dry_run_and_sleep_time_trigger(gui_env):
    rt, app = gui_env
    rt.config.outbound_enabled = True
    img_b64 = base64.b64encode(_make_png_bytes()).decode("ascii")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        r_sbx = await client.post(
            "/api/sandbox/send",
            json={
                "chat_type": "group",
                "chat_id": GROUP_ID,
                "sender_role": "owner",
                "sender_id": OWNER_QQ,
                "sender_name": "主人",
                "text": "沙盒测试图片",
                "mentions_bot": True,
                "quote_text": "上一句",
                "image_b64": img_b64,
                "image_mime": "image/png",
            },
        )
        assert r_sbx.status_code == 200
        trace = r_sbx.json()["trace"]
        assert trace["shadow_mode"] is True
        assert trace["session_key"] == f"group:sandbox_{GROUP_ID}"
        assert trace["bubbles_emitted"][0]["text"] == "收到啦：沙盒测试图片"
        assert rt.qq_sends == 0
        assert len(rt.sandbox_calls) == 1
        ev, _ = rt.sandbox_calls[0]
        assert len(ev.attachments) == 1
        assert ev.quote is not None and ev.quote.text_preview == "上一句"

        r_pb = await client.post(
            "/api/sandbox/send",
            json={
                "chat_type": "group",
                "chat_id": f"sandbox_{GROUP_ID}",
                "sender_role": "peer_bot",
                "sender_id": PEER_BOT_A,
                "sender_name": "PeerBotA",
                "text": "我是同伴机器人",
                "mentions_bot": False,
            },
        )
        assert r_pb.status_code == 200
        assert r_pb.json()["trace"]["action_taken"] == "stay_silent"

        r_sleep = await client.post("/api/control/sleep-time/run", json={})
        assert r_sleep.status_code == 200
        assert r_sleep.json()["result"]["force"] is True
        r_sleep_sk = await client.post("/api/control/sleep-time/run", json={"session_key": f"private:{OWNER_QQ}"})
        assert r_sleep_sk.status_code == 200
        assert r_sleep_sk.json()["result"]["session_key"] == f"private:{OWNER_QQ}"


def test_sanitize_secrets_helper():
    raw = {
        "api_key": "secret-val",
        "has_api_key": True,
        "prompt_tokens": 1200,
        "nested": {"access_token": "tok-123", "note": "leaked MY_SECRET_999 here"},
    }
    cleaned = sanitize_secrets(raw, secret_values=["MY_SECRET_999"])
    assert cleaned["api_key"] == "***REDACTED***"
    assert cleaned["has_api_key"] is True
    assert cleaned["prompt_tokens"] == 1200
    assert cleaned["nested"]["access_token"] == "***REDACTED***"
    assert "MY_SECRET_999" not in cleaned["nested"]["note"]


# ------------------------------------------------------------------
# Full FishHarnessApp Integration & Live Uvicorn Loopback Tests
# ------------------------------------------------------------------


class _ScriptedLLMProvider:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def aclose(self) -> None:
        return None

    async def chat(
        self,
        messages: Any,
        *,
        tools: Any = None,
        effort: str = "low",
        max_tokens: int = 4096,
        lane: str = "foreground",
        response_format: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        from fish_harness.types import LLMResponse, LLMToolCall, LLMUsage

        self.calls.append({"effort": effort, "lane": lane, "tools_count": len(tools or []), "response_format": response_format})

        if lane == "background" and response_format and response_format.get("type") == "json_object":
            payload = {
                "episode_title": "午后喝茶闲聊",
                "episode_summary": "主人和FishBot聊了乌龙茶和猫猫。",
                "keywords": ["乌龙茶", "猫猫"],
                "claims": [
                    {
                        "scope_type": "person",
                        "fact_key": "favorite_tea",
                        "value_text": "主人下午喜欢喝无糖乌龙茶",
                        "subject_uid": OWNER_QQ,
                        "authority": "direct_user",
                        "confidence": 0.9,
                    }
                ],
                "profile_updates": [
                    {
                        "user_id": OWNER_QQ,
                        "canonical_name": "Owner",
                        "add_aliases": ["茶友"],
                        "summary_delta": "喜欢无糖乌龙茶。",
                    }
                ],
            }
            return LLMResponse(
                content=json.dumps(payload, ensure_ascii=False),
                reasoning_content="",
                tool_calls=[],
                usage=LLMUsage(prompt_tokens=300, completion_tokens=120, cached_tokens=0, reasoning_tokens=0),
                finish_reason="stop",
                ttft_ms=110.0,
                total_ms=260.0,
                model="deepseek-chat",
            )

        return LLMResponse(
            content="",
            reasoning_content="主人在沙盒里和我打招呼，直接自然温柔地回应一句就好。",
            tool_calls=[
                LLMToolCall(
                    id="call_emit_1",
                    name="emit_reply",
                    arguments=json.dumps({"bubbles": [{"text": "晚上好呀！今天过得还顺心吗？"}]}, ensure_ascii=False),
                )
            ],
            usage=LLMUsage(prompt_tokens=1500, completion_tokens=80, cached_tokens=1200, reasoning_tokens=35),
            finish_reason="tool_calls",
            ttft_ms=340.0,
            total_ms=890.0,
            model="deepseek-chat",
        )


def _make_app_config(tmp_path: Path, *, port: int = 18002) -> HarnessConfig:
    return HarnessConfig(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "harness.db",
        media_cache_dir=tmp_path / "data" / "media",
        emoji_dir=tmp_path / "data" / "emoji",
        bot_qq=BOT_QQ,
        owner_qq=OWNER_QQ,
        nickname="FishBot",
        allowed_group_ids=[GROUP_ID],
        outbound_enabled=False,
        gui_host="127.0.0.1",
        gui_port=port,
        peer_bots=[PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_A, nickname="PeerBotA")],
        onebot_token=SecretStr("APP_ONEBOT_SECRET_XYZ999"),
        chat=ChatProviderConfig(
            name="Primary-DeepSeek",
            base_url="https://api.deepseek.com/v1",
            api_key=SecretStr("APP_CHAT_SECRET_XYZ888"),
            model="deepseek-chat",
            max_concurrency=3,
            shadow_max_concurrency=1,
        ),
        embedding=EmbeddingProviderConfig(enabled=False),
    )


@pytest.mark.asyncio
async def test_fish_harness_app_full_wiring_sandbox_and_sleep_time(tmp_path: Path):
    from fish_harness.app import FishHarnessApp
    from fish_harness.types import SessionEvent, SessionKey

    cfg = _make_app_config(tmp_path)
    fake_llm = _ScriptedLLMProvider()
    harness = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=fake_llm,  # type: ignore[arg-type]
    )

    try:
        # When embedding is disabled by default, embedding_client stays None (FTS5-only fallback)
        assert harness.embedding_client is None
        assert harness.tool_registry.is_frozen is True
        tool_names = {spec.name for spec in harness.tool_registry.specs()}
        for expected in (
            "emit_reply",
            "stay_silent",
            "send_voice",
            "send_emoji",
            "memory_search",
            "memory_upsert",
            "memory_retract",
            "person_profile_get",
            "read_tool_result",
            "show_emoji_list",
            "crop_zoom",
            "generate_image",
            "web_search",
            "web_fetch",
            "spawn_subagent",
        ):
            assert expected in tool_names, f"Missing tool in frozen registry: {expected}"

        transport = httpx.ASGITransport(app=harness.gui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
            cfg_resp = await client.get("/api/config")
            assert cfg_resp.status_code == 200
            assert "APP_CHAT_SECRET_XYZ888" not in cfg_resp.text
            assert "APP_ONEBOT_SECRET_XYZ999" not in cfg_resp.text
            assert len(cfg_resp.json()["tools"]) == len(tool_names)

            sbx = await client.post(
                "/api/sandbox/send",
                json={
                    "chat_type": "private",
                    "chat_id": "owner_test",
                    "sender_role": "owner",
                    "sender_id": OWNER_QQ,
                    "sender_name": "主人",
                    "text": "FishBot晚上好！",
                    "mentions_bot": True,
                },
            )
            assert sbx.status_code == 200
            tr = sbx.json()["trace"]
            assert tr["shadow_mode"] is True
            assert tr["action_taken"] == "emit_reply"
            assert tr["llm_calls"] == 1
            assert tr["kv_cache_hit_rate"] == pytest.approx(0.8, rel=1e-3)
            assert tr["bubbles_emitted"][0]["text"] == "晚上好呀！今天过得还顺心吗？"
            assert len(tr["reasoning_steps"]) == 1

            prev_calls = len(fake_llm.calls)
            sbx_pb = await client.post(
                "/api/sandbox/send",
                json={
                    "chat_type": "group",
                    "chat_id": GROUP_ID,
                    "sender_role": "peer_bot",
                    "sender_id": PEER_BOT_A,
                    "sender_name": "PeerBotA",
                    "text": "你好呀",
                    "mentions_bot": False,
                },
            )
            assert sbx_pb.status_code == 200
            assert sbx_pb.json()["trace"]["action_taken"] == "stay_silent"
            assert sbx_pb.json()["trace"]["llm_calls"] == 0
            assert len(fake_llm.calls) == prev_calls

            live_sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
            harness.event_store.append(
                SessionEvent(
                    session_key=live_sk,
                    kind="inbound_batch",
                    timestamp=time.time() - 600,
                    payload={
                        "turn_id": "t1",
                        "events": [
                            InboundEvent(
                                event_id="ev1",
                                msg_id="m1",
                                session_key=live_sk,
                                timestamp=time.time() - 600,
                                sender_id=OWNER_QQ,
                                sender_name="主人",
                                sender_role="owner",
                                text="我下午最喜欢喝无糖乌龙茶了",
                            ).model_dump()
                        ],
                    },
                )
            )
            sleep_resp = await client.post("/api/control/sleep-time/run", json={})
            assert sleep_resp.status_code == 200
            assert f"private:{OWNER_QQ}" in sleep_resp.json()["result"]["consolidated_sessions"]

            mem_res = (await client.get("/api/memory/search", params={"q": "乌龙茶"})).json()
            assert len(mem_res["entries"]) >= 1
            assert len(mem_res["episodes"]) >= 1
            profiles = (await client.get("/api/memory/profiles")).json()["profiles"]
            assert any(p["user_id"] == OWNER_QQ and "茶友" in p["aliases"] for p in profiles)

            t_live = await client.post("/api/control/outbound", json={"outbound_enabled": True, "confirm": True})
            assert t_live.status_code == 200
            assert harness.scheduler.snapshot().max_concurrency == 3
            t_shadow = await client.post("/api/control/outbound", json={"outbound_enabled": False})
            assert t_shadow.status_code == 200
            assert harness.scheduler.snapshot().max_concurrency == 1
    finally:
        await harness.stop()
        await harness.stop()


@pytest.mark.asyncio
async def test_fish_harness_app_live_uvicorn_loopback_and_tcp_sse(tmp_path: Path):
    import socket

    from fish_harness.app import FishHarnessApp

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    cfg = _make_app_config(tmp_path, port=port)
    harness = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=_ScriptedLLMProvider(),  # type: ignore[arg-type]
    )
    stop_event = asyncio.Event()
    server_task = asyncio.create_task(harness.serve_forever(stop_event=stop_event))

    base_url = f"http://127.0.0.1:{port}"
    try:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=5.0) as client:
            healthy = False
            for _ in range(60):
                try:
                    r = await client.get("/api/health")
                    if r.status_code == 200:
                        healthy = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.05)
            assert healthy, "Uvicorn GUI server did not become healthy in time"

            received: list[tuple[str, dict[str, Any]]] = []

            async def _sse_reader():
                async with client.stream("GET", "/api/traces/stream") as resp:
                    assert resp.status_code == 200
                    ev_name = ""
                    async for line in resp.aiter_lines():
                        if line.startswith("event:"):
                            ev_name = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            received.append((ev_name, json.loads(line.split(":", 1)[1].strip())))
                            if ev_name == "trace":
                                break

            reader = asyncio.create_task(_sse_reader())
            for _ in range(60):
                if harness.trace_bus.subscriber_count > 0:
                    break
                await asyncio.sleep(0.02)

            harness.trace_bus.publish_trace(
                TurnTrace(
                    trace_id="tr_tcp_sse",
                    session_key=f"private:{OWNER_QQ}",
                    started_at=time.time(),
                    ended_at=time.time(),
                    action_taken="emit_reply",
                    bubbles_emitted=[{"text": "hello over tcp sse"}],
                    shadow_mode=True,
                )
            )
            await asyncio.wait_for(reader, timeout=4.0)
            assert any(e == "connected" for e, _ in received)
            assert any(e == "trace" and p["trace_id"] == "tr_tcp_sse" for e, p in received)
    finally:
        stop_event.set()
        await asyncio.wait_for(server_task, timeout=5.0)
        await harness.stop()


@pytest.mark.asyncio
async def test_favicon_204_and_inline_svg_icon(gui_env):
    _, app = gui_env
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        r_index = await client.get("/")
        assert r_index.status_code == 200
        assert 'rel="icon"' in r_index.text
        assert "data:image/svg+xml" in r_index.text

        r_fav = await client.get("/favicon.ico")
        assert r_fav.status_code == 204


@pytest.mark.asyncio
async def test_app_outbound_allowlist_defense_in_depth(tmp_path: Path):
    from fish_harness.app import FishHarnessApp
    from fish_harness.types import BubbleSpec, SessionKey, ToolContext

    cfg = _make_app_config(tmp_path)
    cfg.outbound_enabled = True
    harness = FishHarnessApp(
        cfg,
        enable_onebot=False,
        enable_sleep_time=False,
        provider=_ScriptedLLMProvider(),  # type: ignore[arg-type]
    )
    try:
        bad_group = SessionKey(chat_type="group", chat_id="999999999")
        r1 = await harness._deliver_bubble(bad_group, BubbleSpec(text="hi"), True)
        assert r1.status == "blocked"
        assert r1.error == "session_not_allowed"

        bad_dm = SessionKey(chat_type="private", chat_id="888888888")
        r2 = await harness._deliver_bubble(bad_dm, BubbleSpec(text="hi"), True)
        assert r2.status == "blocked"
        assert r2.error == "session_not_allowed"

        ctx = ToolContext(
            session_key=bad_group,
            turn_id="t1",
            owner_qq=cfg.owner_qq,
            bot_qq=cfg.bot_qq,
            outbound_enabled=True,
        )
        r3 = await harness._send_generated_image(ctx, tmp_path / "x.png", None)
        assert r3["status"] == "blocked"
        assert r3["error"] == "session_not_allowed"

        good_dm = SessionKey(chat_type="private", chat_id=cfg.owner_qq)
        r4 = await harness._deliver_bubble(good_dm, BubbleSpec(text="hi"), True)
        assert r4.status == "sent"
    finally:
        await harness.stop()


# ------------------------------------------------------------------
# Standalone CLI Tests (`fish-harness init / run / migrate-maibot / replay`)
# ------------------------------------------------------------------


def test_cli_parser_init_migrate_and_replay_subcommands(tmp_path: Path):
    parser = build_parser()
    ns_run = parser.parse_args(["run", "--live", "--no-onebot", "--port", "18099"])
    assert ns_run.command == "run"
    assert ns_run.live is True
    assert ns_run.no_onebot is True
    assert ns_run.port == 18099

    with pytest.raises(SystemExit):
        parser.parse_args(["run", "--shadow", "--live"])

    # 1. `fish-harness init --output ...` generates loadable starter config
    out_cfg = tmp_path / "starter" / "config.toml"
    assert cli_main(["init", "--output", str(out_cfg)]) == 0
    assert out_cfg.is_file()
    loaded = HarnessConfig.load(config_path=out_cfg)
    assert loaded.bot_qq == "100001"
    assert loaded.outbound_enabled is False
    # Refuses overwrite without --force, succeeds with --force
    assert cli_main(["init", "--output", str(out_cfg)]) == 1
    assert cli_main(["init", "--output", str(out_cfg), "--force"]) == 0

    # 2. `fish-harness migrate-maibot` against minimal synthetic MaiBot.db
    mb_dir = tmp_path / "mb"
    (mb_dir / "data").mkdir(parents=True, exist_ok=True)
    mb_db = mb_dir / "data" / "MaiBot.db"
    conn = sqlite3.connect(str(mb_db))
    conn.executescript(
        """
        CREATE TABLE chat_sessions (session_id TEXT PRIMARY KEY, user_id TEXT, group_id TEXT);
        CREATE TABLE mai_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            message_id TEXT,
            timestamp REAL,
            platform TEXT,
            user_id TEXT,
            user_nickname TEXT,
            user_cardname TEXT,
            group_id TEXT,
            is_mentioned INTEGER,
            is_at INTEGER,
            session_id TEXT,
            reply_to TEXT,
            is_emoji INTEGER,
            is_picture INTEGER,
            is_command INTEGER,
            raw_content BLOB,
            processed_plain_text TEXT
        );
        """
    )
    conn.execute("INSERT INTO chat_sessions VALUES ('s1', '', ?)", (GROUP_ID,))
    raw_owner = msgpack.packb([{"type": "text", "data": "你好呀FishBot"}], use_bin_type=True)
    conn.execute(
        """
        INSERT INTO mai_messages (
            message_id, timestamp, platform, user_id, user_nickname, user_cardname,
            group_id, is_mentioned, is_at, session_id, reply_to, is_emoji, is_picture,
            is_command, raw_content, processed_plain_text
        ) VALUES ('msg_1', ?, 'qq', ?, 'Owner', '', '', 0, 0, 's_pm', '', 0, 0, 0, ?, '你好呀FishBot')
        """,
        (time.time(), OWNER_QQ, raw_owner),
    )
    conn.commit()
    conn.close()

    assert cli_main(["migrate-maibot", "--maibot-dir", str(mb_dir), "--config", str(out_cfg)]) == 0

    # 3. `fish-harness replay export` + `fish-harness replay run --mode mock`
    ds_path = tmp_path / "replay_ds.json"
    score_path = tmp_path / "scorecard.json"
    assert (
        cli_main(
            [
                "replay",
                "export",
                "--db-path",
                str(mb_db),
                "--config",
                str(out_cfg),
                "--output",
                str(ds_path),
            ]
        )
        == 0
    )
    assert ds_path.is_file()
    assert (
        cli_main(
            [
                "replay",
                "run",
                "--dataset",
                str(ds_path),
                "--config",
                str(out_cfg),
                "--mode",
                "mock",
                "--output",
                str(score_path),
            ]
        )
        == 0
    )
    assert score_path.is_file()
    sc = json.loads(score_path.read_text(encoding="utf-8"))
    assert sc["total_scenarios"] >= 1
    assert sc["total_invariant_violations"] == 0


@pytest.mark.asyncio
async def test_gui_utf8_json_charset_heartbeat_iso_and_trace_ui_states(gui_env):
    rt, app = gui_env
    hb_epoch = 1797342236.286
    rt.get_onebot_status = lambda: {  # type: ignore[method-assign]
        "enabled": True,
        "connected": True,
        "login_verified": True,
        "verified_qq": rt.config.bot_qq,
        "ws_url": "ws://127.0.0.1:3001?access_token=TEST_ONEBOT_TOKEN_PLACEHOLDER",
        "last_heartbeat_at": hb_epoch,
        "reconnect_count": 0,
        "wrong_account_locked": False,
    }
    rt.db.save_turn_trace(
        TurnTrace(
            trace_id="tr_preempt_check",
            session_key=f"group:{GROUP_ID}",
            started_at=time.time() - 5,
            ended_at=time.time() - 4,
            trigger_reason="at_bot",
            action_taken="preempted",
            shadow_mode=True,
        )
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        for path in ("/api/health", "/api/status", "/api/metrics", "/api/sessions", "/api/traces", "/api/config", "/api/update"):
            resp = await client.get(path)
            assert resp.status_code == 200
            assert resp.headers["content-type"].lower() == "application/json; charset=utf-8"

        upd = (await client.get("/api/update")).json()
        assert upd["upgrade_command_docker"] == "git pull && docker compose up -d --build"

        # 4xx JSON error responses also include explicit charset=utf-8.
        err_resp = await client.post("/api/control/outbound", json={"outbound_enabled": True, "confirm": False})
        assert err_resp.status_code == 400
        assert err_resp.headers["content-type"].lower() == "application/json; charset=utf-8"

        st = (await client.get("/api/status")).json()
        assert isinstance(st["onebot"]["last_heartbeat_at"], str)
        assert st["onebot"]["last_heartbeat_at"].endswith("+08:00")

        html = (await client.get("/")).text
        assert '<option value="preempted">' in html
        assert '<option value="error">' in html
        assert "actionBadgeClass" in html
        assert "本轮被新消息打断/抢占 (preempted)" in html
        assert "trace-session-filter" in html


@pytest.mark.asyncio
async def test_gui_unlimited_concurrency_status_config_and_dashboard(tmp_path: Path):
    from fish_harness.app import FishHarnessApp

    cfg = HarnessConfig(
        data_dir=tmp_path / "unlimited_rt",
        bot_qq=BOT_QQ,
        owner_qq=OWNER_QQ,
        allowed_group_ids=[GROUP_ID],
        outbound_enabled=False,
    )
    assert cfg.chat.max_concurrency is None
    assert cfg.effective_max_concurrency is None

    harness = FishHarnessApp(cfg, enable_onebot=False, enable_sleep_time=False)
    try:
        transport = httpx.ASGITransport(app=harness.gui_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
            st = (await client.get("/api/status")).json()
            assert st["chat_max_concurrency"] is None
            assert st["scheduler"]["max_concurrency"] is None
            assert st["scheduler"]["limit_enabled"] is False
            assert st["scheduler"]["configured_max_concurrency"] is None

            cfg_json = (await client.get("/api/config")).json()["config"]
            assert cfg_json["providers"]["chat"]["max_concurrency"] is None
            assert cfg_json["providers"]["chat"]["shadow_max_concurrency"] is None
            assert cfg_json["effective_max_concurrency"] is None

            # Outbound mode toggle in unlimited mode must serialize null cleanly and never fail logging!
            r_live = await client.post("/api/control/outbound", json={"outbound_enabled": True, "confirm": True})
            assert r_live.status_code == 200
            assert r_live.json()["max_concurrency"] is None
            assert harness.scheduler.snapshot().max_concurrency is None

            r_shadow = await client.post("/api/control/outbound", json={"outbound_enabled": False})
            assert r_shadow.status_code == 200
            assert r_shadow.json()["max_concurrency"] is None
            assert harness.scheduler.snapshot().max_concurrency is None

            html = (await client.get("/")).text
            assert "无上限" in html
            assert "未启用客户端并发上限" in html
    finally:
        await harness.stop()


@pytest.mark.asyncio
async def test_insights_tab_html_preserves_hidden_settings_and_sponsor_modal(gui_env):
    _, app = gui_env
    assert app.state.telemetry is not None

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        resp = await client.get("/")
        assert resp.status_code == 200
        html = resp.text

        # All 7 tabs present
        for tab_label in (
            "总览",
            "实时对话与思维链",
            "记忆与画像",
            "表情包库",
            "测试沙盒",
            "改进洞察",
            "系统与配置",
        ):
            assert tab_label in html

        # Insights tab structure & interactive controls
        for marker in (
            'data-tab="insights"',
            'id="tab-insights"',
            'id="ins-hours"',
            'id="ins-session-filter"',
            "刷新诊断",
            "复制 Markdown 报告",
            "导出脱敏回归集 (.json)",
            "健康总评卡片",
            "阶段耗时瀑布图",
            "门控漏斗",
            "KV-Cache 断崖归因",
            "工具健康与并行度",
            "自动优化建议",
            "隐式用户纠正",
            "jumpToTrace",
            "copyInsightsMarkdown",
            "exportRegressionsJson",
        ):
            assert marker in html, f"Missing Insights marker in index.html: {marker}"

        # PR #2 [hidden] settings editor and Sponsor modal preserved intact
        assert "[hidden] { display: none !important; }" in html
        assert 'id="chat-edit" hidden' in html
        assert 'id="edit-restart" hidden' in html
        assert 'id="support-modal"' in html
        assert "/support-assets/alipay.jpg" in html
        assert "/support-assets/wechat-pay.png" in html
        assert "https://paypal.me/buzhengzhe" in html

        # Zero external CDN dependencies
        low = html.lower()
        assert "cdn.jsdelivr" not in low
        assert "unpkg.com" not in low
        assert "googleapis.com" not in low


@pytest.mark.asyncio
async def test_diagnostics_report_events_and_export_regressions_apis(tmp_path: Path):
    from fish_harness.replay import ReplayDataset
    from fish_harness.store.events import SessionEventStore
    from fish_harness.store.telemetry import TelemetryStore
    from fish_harness.types import SessionEvent, SessionKey

    rt = _FakeRuntime(tmp_path)
    tel = TelemetryStore(rt.db)
    app = create_gui_app(rt, event_bus=rt.trace_bus, telemetry=tel, sse_keepalive_sec=1.0)
    assert app.state.telemetry is tel

    try:
        now = time.time()
        group_sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        priv_sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
        ev_store = SessionEventStore(rt.db)

        # Seed inbound batch containing real PII + leaked secret to test redaction & scrubbing
        ev_store.append(
            SessionEvent(
                session_key=group_sk,
                kind="inbound_batch",
                timestamp=now - 120,
                payload={
                    "turn_id": "tr_diag_cliff_1",
                    "events": [
                        InboundEvent(
                            event_id="ev_diag_1",
                            msg_id="msg_diag_9001",
                            session_key=group_sk,
                            timestamp=now - 120,
                            sender_id=HUMAN_A,
                            sender_name="张三测试",
                            sender_role="human",
                            text="帮我查一下 alice@example.com 电话 13812345678 还有 TEST_CHAT_KEY_SECRET_33333",
                            mentions_bot=True,
                        ).model_dump()
                    ],
                },
            )
        )

        # Trace 1: healthy warm private reply
        rt.db.save_turn_trace(
            TurnTrace(
                trace_id="tr_diag_ok_1",
                session_key=priv_sk.canonical,
                started_at=now - 180,
                ended_at=now - 178,
                trigger_reason="private_chat",
                inbound_msg_ids=["msg_priv_1"],
                model="deepseek-chat",
                effort="low",
                rounds=1,
                llm_calls=1,
                prompt_tokens=3000,
                cached_tokens=2700,
                completion_tokens=90,
                reasoning_tokens=20,
                ttft_ms=420.0,
                total_ms=1100.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "没问题，已经记下啦"}],
                bubbles_delivered=[{"bubble_index": 0, "status": "sent", "mode": "normal"}],
                shadow_mode=False,
            )
        )

        # Trace 2: group turn with KV-cache cliff + tool error + secret in error string
        rt.db.save_turn_trace(
            TurnTrace(
                trace_id="tr_diag_cliff_1",
                session_key=group_sk.canonical,
                started_at=now - 120,
                ended_at=now - 115,
                trigger_reason="at_bot",
                inbound_msg_ids=["msg_diag_9001"],
                inbound_summary=[
                    {
                        "msg_id": "msg_diag_9001",
                        "sender_id": HUMAN_A,
                        "sender_name": "张三测试",
                        "sender_role": "human",
                        "text": "帮我查一下 alice@example.com 电话 13812345678",
                        "mentions_bot": True,
                    }
                ],
                model="deepseek-chat",
                effort="low",
                rounds=2,
                llm_calls=2,
                prompt_tokens=4500,
                cached_tokens=450,
                completion_tokens=150,
                reasoning_tokens=60,
                ttft_ms=1800.0,
                total_ms=4800.0,
                tool_calls_log=[
                    {
                        "round": 1,
                        "tool_call_id": "tc_1",
                        "name": "web_search",
                        "arguments": "{\"query\": \"test\"}",
                        "output_preview": "{\"error\": \"backend_timeout\", \"detail\": \"TEST_CHAT_KEY_SECRET_33333\"}",
                        "is_error": True,
                        "is_terminal": False,
                        "duration_ms": 620.0,
                    },
                    {
                        "round": 1,
                        "tool_call_id": "tc_2",
                        "name": "memory_search",
                        "arguments": "{\"query\": \"test\"}",
                        "output_preview": "ok",
                        "is_error": False,
                        "is_terminal": False,
                        "duration_ms": 18.0,
                    },
                ],
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "刚刚搜索超时了，待会儿再试"}],
                bubbles_delivered=[{"bubble_index": 0, "status": "sent", "mode": "normal"}],
                error="upstream warning TEST_ONEBOT_TOKEN_SECRET_11111",
                shadow_mode=False,
            )
        )

        # Structured telemetry events across stages (including a secret in payload to verify scrubbing)
        tel.record_gate(
            session_key=group_sk.canonical,
            msg_id="msg_diag_9001",
            sender_role="human",
            action="wake",
            reason="at_bot",
            ts=now - 121,
        )
        tel.record_waterfall(
            session_key=group_sk.canonical,
            trace_id="tr_diag_cliff_1",
            trigger_reason="at_bot",
            action_taken="emit_reply",
            rounds=2,
            llm_calls=2,
            enrichment_ms=25.0,
            surface_build_ms=14.0,
            queue_wait_ms=110.0,
            llm_ttft_ms=1800.0,
            llm_decode_ms=2100.0,
            tool_exec_ms=638.0,
            delivery_ms=85.0,
            total_ms=4800.0,
            prompt_tokens=4500,
            cached_tokens=450,
            cache_cliff_reason="prefix_shift",
            parallel_tool_batches=1,
            ts=now - 115,
        )
        tel.record_tool(
            session_key=group_sk.canonical,
            trace_id="tr_diag_cliff_1",
            round_index=1,
            tool_name="web_search",
            read_only=True,
            is_terminal=False,
            parallel_group_size=2,
            duration_ms=620.0,
            is_error=True,
            error_code="backend_timeout",
            error_detail="failed with TEST_TAVILY_SECRET_88888",
            ts=now - 117,
        )
        tel.record_quality_signal(
            session_key=group_sk.canonical,
            trace_id="tr_diag_cliff_1",
            signal_code="tool_error",
            severity="error",
            category="tool",
            summary="web_search failed with TEST_CHAT_KEY_SECRET_33333",
            details={"access_token": "raw_tok_should_redact"},
            ts=now - 115,
        )

        forbidden_secrets = [
            "TEST_ONEBOT_TOKEN_SECRET_11111",
            "TEST_CHAT_KEY_SECRET_33333",
            "TEST_EMB_KEY_SECRET_44444",
            "TEST_IMG_KEY_SECRET_55555",
            "TEST_ASR_KEY_SECRET_66666",
            "TEST_TTS_KEY_SECRET_77777",
            "TEST_TAVILY_SECRET_88888",
            "TEST_EXA_SECRET_99999",
            "raw_tok_should_redact",
        ]

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
            # 1. GET /api/diagnostics/report
            rep_resp = await client.get("/api/diagnostics/report", params={"hours": 24})
            assert rep_resp.status_code == 200
            assert rep_resp.headers["content-type"].lower() == "application/json; charset=utf-8"
            for sec in forbidden_secrets:
                assert sec not in rep_resp.text, f"Secret leaked in /api/diagnostics/report: {sec}"

            rep = rep_resp.json()
            assert rep["overview"]["total_turns"] == 2
            assert 0 <= rep["overview"]["health_score"] <= 100
            assert rep["overview"]["health_grade"] in ("A", "B", "C", "D", "F")
            assert rep["latency_waterfall"]["has_telemetry_waterfall"] is True
            assert rep["latency_waterfall"]["enrichment_ms"]["p50_ms"] == 25.0
            assert rep["latency_waterfall"]["total_ms"]["count"] >= 2
            assert rep["gate_funnel"]["wake"] >= 1
            assert rep["cache_analysis"]["cliff_count"] >= 1
            assert any(c["trace_id"] == "tr_diag_cliff_1" for c in rep["cache_analysis"]["sample_cliffs"])
            assert rep["tool_health"]["total_calls"] >= 1
            assert isinstance(rep["markdown"], str) and rep["markdown"].startswith("# FishHarness Diagnostics Report")

            # Session-scoped report filter
            rep_sk = (
                await client.get(
                    "/api/diagnostics/report",
                    params={"hours": 24, "session_key": group_sk.canonical},
                )
            ).json()
            assert rep_sk["session_key"] == group_sk.canonical
            assert rep_sk["overview"]["total_turns"] == 1

            # 2. GET /api/diagnostics/events with filters
            ev_resp = await client.get(
                "/api/diagnostics/events",
                params={
                    "event_type": "quality.signal",
                    "severity": "error",
                    "category": "tool",
                    "session_key": group_sk.canonical,
                    "limit": 50,
                },
            )
            assert ev_resp.status_code == 200
            assert ev_resp.headers["content-type"].lower() == "application/json; charset=utf-8"
            for sec in forbidden_secrets:
                assert sec not in ev_resp.text, f"Secret leaked in /api/diagnostics/events: {sec}"
            ev_data = ev_resp.json()
            assert ev_data["total"] == 1
            assert ev_data["events"][0]["trace_id"] == "tr_diag_cliff_1"
            assert ev_data["events"][0]["ts_iso"] is not None
            assert "***REDACTED***" in ev_data["events"][0]["payload"]["summary"]
            assert ev_data["events"][0]["payload"]["details"]["access_token"] == "***REDACTED***"

            # 3. POST /api/diagnostics/export-regressions (PII redaction + ReplayDataset validation)
            exp_resp = await client.post(
                "/api/diagnostics/export-regressions",
                json={"hours": 168, "limit": 30, "redact": True, "session_key": None},
            )
            assert exp_resp.status_code == 200
            assert exp_resp.headers["content-type"].lower() == "application/json; charset=utf-8"
            exp_text = exp_resp.text
            for sec in forbidden_secrets:
                assert sec not in exp_text, f"Secret leaked in export-regressions: {sec}"
            for pii in (GROUP_ID, HUMAN_A, "张三测试", "alice@example.com", "13812345678"):
                assert pii not in exp_text, f"PII leaked in redacted export-regressions: {pii}"

            exp_json = exp_resp.json()
            validated = ReplayDataset.model_validate(exp_json)
            assert len(validated.scenarios) >= 1
            assert exp_json["mined_summary"]["redacted"] is True
            assert "[REDACTED_EMAIL]" in exp_text
            assert "[REDACTED_PHONE]" in exp_text

            # 4. Direct trace_id lookup used by Insights click-to-jump
            tr_resp = await client.get("/api/traces", params={"trace_id": "tr_diag_cliff_1"})
            assert tr_resp.status_code == 200
            tr_list = tr_resp.json()["traces"]
            assert len(tr_list) == 1
            assert tr_list[0]["trace_id"] == "tr_diag_cliff_1"
            assert "TEST_ONEBOT_TOKEN_SECRET_11111" not in tr_resp.text
    finally:
        rt.db.close()


@pytest.mark.asyncio
async def test_trace_bus_overflow_past_maxlen_and_api_traces_ordering(gui_env):
    bus = TraceEventBus(history_size=10)
    base_ts = time.time() - 1000.0
    for i in range(15):
        bus.publish_trace(
            TurnTrace(
                trace_id=f"tr_bus_{i}",
                session_key=f"group:{GROUP_ID}",
                started_at=base_ts + i,
                ended_at=base_ts + i + 0.5,
                action_taken="emit_reply",
                shadow_mode=True,
            )
        )
    recent = bus.recent_traces(limit=10)
    assert [t["trace_id"] for t in recent] == [f"tr_bus_{i}" for i in range(14, 4, -1)]

    # Re-publishing an existing trace_id updates it in place at index 0 without growing past maxlen.
    bus.publish_trace(
        TurnTrace(
            trace_id="tr_bus_14",
            session_key=f"group:{GROUP_ID}",
            started_at=base_ts + 14,
            ended_at=base_ts + 14.9,
            action_taken="emit_reply",
            bubbles_emitted=[{"text": "updated delivery"}],
            shadow_mode=True,
        )
    )
    updated_recent = bus.recent_traces(limit=20)
    assert len(updated_recent) == 10
    assert updated_recent[0]["trace_id"] == "tr_bus_14"
    assert updated_recent[0]["bubbles_emitted"] == [{"text": "updated delivery"}]
    assert [t["trace_id"] for t in updated_recent] == [f"tr_bus_{i}" for i in range(14, 4, -1)]

    rt, app = gui_env
    now = time.time()
    # Seed stale traces into the live bus that are NOT in the top-5 DB slice.
    for i in range(6):
        rt.trace_bus.publish_trace(
            TurnTrace(
                trace_id=f"tr_stale_{i}",
                session_key=f"group:{GROUP_ID}",
                started_at=now - 500 + i,
                ended_at=now - 499 + i,
                action_taken="emit_reply",
                shadow_mode=True,
            )
        )
    # Seed 8 newer traces into SQLite.
    for i in range(8):
        rt.db.save_turn_trace(
            TurnTrace(
                trace_id=f"tr_db_{i}",
                session_key=f"group:{GROUP_ID}",
                started_at=now - 10 + i,
                ended_at=now - 9.5 + i,
                action_taken="emit_reply",
                shadow_mode=True,
            )
        )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18002") as client:
        resp = await client.get("/api/traces", params={"limit": 5})
        assert resp.status_code == 200
        rows = resp.json()["traces"]
        assert [t["trace_id"] for t in rows] == ["tr_db_7", "tr_db_6", "tr_db_5", "tr_db_4", "tr_db_3"]
        ts_list = [t["started_at_ts"] for t in rows]
        assert ts_list == sorted(ts_list, reverse=True)

        # A brand-new bus-only trace appears at index 0 ahead of the 4 newest DB traces.
        rt.trace_bus.publish_trace(
            TurnTrace(
                trace_id="tr_live_newest",
                session_key=f"group:{GROUP_ID}",
                started_at=now,
                ended_at=now + 0.5,
                action_taken="emit_reply",
                shadow_mode=True,
            )
        )
        resp2 = await client.get("/api/traces", params={"limit": 5})
        assert resp2.status_code == 200
        rows2 = resp2.json()["traces"]
        assert [t["trace_id"] for t in rows2] == ["tr_live_newest", "tr_db_7", "tr_db_6", "tr_db_5", "tr_db_4"]

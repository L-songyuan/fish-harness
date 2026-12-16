"""Standalone unit tests for FishHarness config, LLM wire/scheduler/embeddings, and Agent Engine."""

from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import httpx
import pytest
from pydantic import SecretStr

from fish_harness.config import (
    ChatProviderConfig,
    DEFAULT_PERSONA_CORE,
    EmbeddingProviderConfig,
    HarnessConfig,
    ImageGenProviderConfig,
    ProviderEndpointConfig,
    TTSProviderConfig,
    extract_clean_persona,
)
from fish_harness.engine.loop import AgentLoop, InMemoryEventStore, TraceBus
from fish_harness.engine.sleep_time import ConsolidationPayload, SleepTimeDaemon
from fish_harness.engine.sq_eq import (
    OutboundDeliveryWorker,
    SessionActor,
    SessionManager,
    evaluate_pre_gate,
)
from fish_harness.engine.surface import (
    CompactionManager,
    SurfaceBuilder,
    build_frozen_system_prompt,
    validate_and_repair_surface_messages,
)
from fish_harness.llm.embeddings import OpenAIEmbeddingClient
from fish_harness.llm.provider import (
    DeepSeekProvider,
    LLMProviderError,
    RateLimitError,
    StreamCancelledError,
    normalize_effort,
    serialize_messages_for_deepseek,
)
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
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
    ToolContext,
    ToolExecutionResult,
    strip_internal_tags,
)

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
PEER_BOT_A = "400001"
PEER_BOT_B = "400002"
HUMAN_A = "500001"
HUMAN_B = "500002"


def _make_test_config(**overrides: Any) -> HarnessConfig:
    tmp_rt = Path(tempfile.gettempdir()) / "fish_harness_oss_unit_test_rt"
    defaults: dict[str, Any] = {
        "data_dir": tmp_rt,
        "media_cache_dir": tmp_rt / "media",
        "emoji_dir": tmp_rt / "emoji",
        "bot_qq": BOT_QQ,
        "owner_qq": OWNER_QQ,
        "nickname": "FishBot",
        "alias_names": ["FishBot"],
        "allowed_group_ids": [GROUP_ID],
        "peer_bots": [
            PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_A, nickname="PeerBotA"),
            PeerBotInfo(
                group_id=GROUP_ID,
                qq=PEER_BOT_B,
                nickname="PeerBotB",
                owner_qq=HUMAN_B,
                owner_name="Bob",
            ),
        ],
        "outbound_enabled": False,
        "max_concurrency": 3,
        "shadow_max_concurrency": 1,
        "debounce_group_seconds": 0.05,
        "debounce_private_seconds": 0.05,
        "debounce_bare_image_seconds": 0.25,
        "debounce_at_bot_seconds": 0.04,
        "debounce_max_batch_seconds": 1.0,
        "bubble_delay_min_s": 0.0,
        "bubble_delay_max_s": 0.0,
    }
    defaults.update(overrides)
    return HarnessConfig(**defaults)


def _make_inbound(
    *,
    msg_id: str = "m1",
    chat_type: str = "group",
    chat_id: str = GROUP_ID,
    sender_id: str = HUMAN_A,
    sender_name: str = "Alice",
    sender_role: str = "human",
    text: str = "你好呀",
    mentions_bot: bool = False,
    attachments: list[MediaAttachment] | None = None,
    quote: QuoteInfo | None = None,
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
        attachments=attachments or [],
        quote=quote,
    )


def _sse_bytes(chunks: list[dict[str, Any] | str]) -> bytes:
    lines: list[str] = []
    for ch in chunks:
        if isinstance(ch, str):
            lines.append(ch)
        else:
            lines.append(f"data: {json.dumps(ch, ensure_ascii=False)}")
        lines.append("")
    lines.append("data: [DONE]")
    lines.append("")
    return "\n".join(lines).encode("utf-8")


# =====================================================================
# 1. Foundation: types.py & standalone config.py (TOML + .env + env)
# =====================================================================


def test_session_key_and_tag_sanitizer() -> None:
    sk = SessionKey.parse(f"group:{GROUP_ID}")
    assert sk.chat_type == "group"
    assert sk.chat_id == GROUP_ID
    assert sk.canonical == f"group:{GROUP_ID}"
    assert str(sk) == f"group:{GROUP_ID}"
    assert sk == SessionKey(chat_type="group", chat_id=GROUP_ID)
    assert hash(sk) == hash(SessionKey(chat_type="group", chat_id=GROUP_ID))

    # Tag sanitizer strips internal XML tags and fails closed on tag-only text.
    assert strip_internal_tags('<event id="1" speaker="A">你好呀</event>') == "你好呀"
    assert strip_internal_tags('<sender uid="123"></sender><turn_context></turn_context>') == ""
    assert strip_internal_tags("   ") == ""
    assert strip_internal_tags("正常 <sender id='1'> 聊天") == "正常 聊天"


def test_clean_persona_starter_toml_and_secret_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    messy = DEFAULT_PERSONA_CORE + "\n\n[对象规则]\n7000 chars of legacy patch rules...\n[/对象规则]"
    clean = extract_clean_persona(messy)
    assert clean == DEFAULT_PERSONA_CORE
    assert "[" not in clean

    # Isolate from ambient environment variables for deterministic standalone load test.
    for var in (
        "FISH_HARNESS_CONFIG",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "EMBEDDING_API_KEY",
        "ONEBOT_ACCESS_TOKEN",
        "IMAGE_GEN_API_KEY",
        "TTS_API_KEY",
        "ASR_API_KEY",
        "TAVILY_API_KEY",
        "EXA_API_KEY",
        "SEARXNG_URL",
    ):
        monkeypatch.delenv(var, raising=False)

    # Starter TOML round-trip + .env + os.environ precedence
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(HarnessConfig.render_starter_toml(), encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "DEEPSEEK_API_KEY=DOTENV_CHAT_SECRET_001",
                "EMBEDDING_API_KEY=DOTENV_EMB_SECRET_002",
                "ONEBOT_ACCESS_TOKEN=DOTENV_ONEBOT_SECRET_003",
                "TTS_API_KEY=DOTENV_TTS_SECRET_004",
                "ASR_API_KEY=DOTENV_ASR_SECRET_005",
                "TAVILY_API_KEY=DOTENV_TAVILY_SECRET_006",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "OSENV_CHAT_SECRET_OVERRIDE_999")

    cfg = HarnessConfig.load(config_path=cfg_file, gui_port=18999)
    assert cfg.outbound_enabled is False
    assert cfg.chat.max_concurrency is None
    assert cfg.chat.shadow_max_concurrency is None
    assert cfg.effective_max_concurrency is None
    assert cfg.gui_port == 18999
    assert cfg.chat.get_api_key() == "OSENV_CHAT_SECRET_OVERRIDE_999"
    assert cfg.embedding.get_api_key() == "DOTENV_EMB_SECRET_002"
    assert cfg.embedding.enabled is False  # Starter TOML keeps embedding.enabled = false until opted in
    assert cfg.embedding.is_active is False
    assert cfg.get_onebot_token() == "DOTENV_ONEBOT_SECRET_003"
    assert cfg.tts.get_api_key() == "DOTENV_TTS_SECRET_004"
    assert cfg.asr.get_api_key() == "DOTENV_ASR_SECRET_005"
    assert cfg.web_search.get_tavily_api_key() == "DOTENV_TAVILY_SECRET_006"
    assert "[" not in cfg.persona_core
    assert 40 <= len(cfg.persona_core) <= 320

    # Allowed private user check includes owner + explicit allowed_private_user_ids
    cfg_priv = cfg.with_overrides(allowed_private_user_ids=["500009"])
    assert cfg_priv.is_allowed_private_user(cfg_priv.owner_qq) is True
    assert cfg_priv.is_allowed_private_user("500009") is True
    assert cfg_priv.is_allowed_private_user("999999") is False

    # Pure defaults without any key -> embedding disabled & inactive, concurrency unlimited
    cfg_default = HarnessConfig()
    assert cfg_default.embedding.enabled is False
    assert cfg_default.embedding.is_active is False
    assert cfg_default.onebot_ws_url == "ws://127.0.0.1:3001"
    assert cfg_default.chat.max_concurrency is None
    assert cfg_default.chat.shadow_max_concurrency is None
    assert cfg_default.effective_max_concurrency is None

    # Repo config.example.toml loads cleanly with unlimited default
    example_toml = Path(__file__).resolve().parents[1] / "config.example.toml"
    cfg_example = HarnessConfig.load(config_path=example_toml)
    assert cfg_example.chat.max_concurrency is None
    assert cfg_example.chat.shadow_max_concurrency is None
    assert cfg_example.effective_max_concurrency is None
    assert cfg_example.with_overrides(outbound_enabled=True).effective_max_concurrency is None

    # Capped concurrency semantics: shadow falls back to min(1, max_concurrency) unless overridden
    cfg_capped = HarnessConfig(max_concurrency=3, outbound_enabled=False)
    assert cfg_capped.chat.max_concurrency == 3
    assert cfg_capped.chat.shadow_max_concurrency is None
    assert cfg_capped.effective_max_concurrency == 1
    assert cfg_capped.with_overrides(outbound_enabled=True).effective_max_concurrency == 3
    assert cfg_capped.with_overrides(shadow_max_concurrency=2, outbound_enabled=False).effective_max_concurrency == 2
    assert HarnessConfig(max_concurrency=0, shadow_max_concurrency=-1).effective_max_concurrency is None

    # Secrets MUST NEVER leak in to_safe_dict() or repr()
    safe_json = json.dumps(cfg.to_safe_dict(), ensure_ascii=False)
    repr_text = repr(cfg)
    for raw in (
        "OSENV_CHAT_SECRET_OVERRIDE_999",
        "DOTENV_EMB_SECRET_002",
        "DOTENV_ONEBOT_SECRET_003",
        "DOTENV_TTS_SECRET_004",
        "DOTENV_ASR_SECRET_005",
        "DOTENV_TAVILY_SECRET_006",
    ):
        assert raw not in safe_json
        assert raw not in repr_text


# =====================================================================
# 2. Scheduler: priority lanes, cancel safety, permit-releasing 429
# =====================================================================


@pytest.mark.asyncio
async def test_scheduler_priority_and_bg_yield() -> None:
    sched = ProviderConcurrencyScheduler(max_concurrency=3, default_provider_key="chat")

    # 2 foreground slots active -> background MUST yield even though 3rd slot exists!
    bg_entered = asyncio.Event()
    release_fg = asyncio.Event()

    async def hold_fg() -> None:
        async with sched.acquire("foreground"):
            await release_fg.wait()

    async def try_bg() -> None:
        async with sched.acquire("background"):
            bg_entered.set()

    fg1 = asyncio.create_task(hold_fg())
    fg2 = asyncio.create_task(hold_fg())
    await asyncio.sleep(0.02)
    assert sched.snapshot().active_fg == 2

    bg_task = asyncio.create_task(try_bg())
    await asyncio.sleep(0.03)
    assert not bg_entered.is_set(), "Background must yield when >=2 foreground active"
    assert sched.snapshot().queued_bg == 1

    release_fg.set()
    await asyncio.gather(fg1, fg2, bg_task)
    snap = sched.snapshot()
    assert snap.active_fg == 0 and snap.active_bg == 0
    assert snap.queued_fg == 0 and snap.queued_bg == 0


@pytest.mark.asyncio
async def test_scheduler_unlimited_mode_counters_and_429_retry() -> None:
    for init_val in (None, 0, -3):
        sched = ProviderConcurrencyScheduler(max_concurrency=init_val, jitter_range=(0.02, 0.03))
        snap0 = sched.snapshot()
        assert snap0.max_concurrency is None
        assert snap0.limit_enabled is False

        # 6 FG + 2 BG simultaneous callers MUST all enter without blocking/queuing!
        all_entered = asyncio.Event()
        release = asyncio.Event()
        entered = 0

        async def _worker(lane: str) -> None:
            nonlocal entered
            async with sched.acquire(lane):  # type: ignore[arg-type]
                entered += 1
                if entered == 8:
                    all_entered.set()
                await release.wait()

        tasks = [
            *[asyncio.create_task(_worker("foreground")) for _ in range(6)],
            *[asyncio.create_task(_worker("background")) for _ in range(2)],
        ]
        await asyncio.wait_for(all_entered.wait(), timeout=1.0)
        snap_mid = sched.snapshot()
        assert snap_mid.active_fg == 6
        assert snap_mid.active_bg == 2
        assert snap_mid.queued_fg == 0
        assert snap_mid.queued_bg == 0
        assert snap_mid.total_requests == 8
        release.set()
        await asyncio.gather(*tasks)
        snap_done = sched.snapshot()
        assert snap_done.active_fg == 0 and snap_done.active_bg == 0

        # 429 retry + cooldown still works cleanly in unlimited mode.
        attempts = 0

        async def _flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RateLimitError("rate limited", retry_after=0.03)
            return "recovered"

        res = await sched.run_with_retry(_flaky, lane="foreground", max_retries=2)
        assert res == "recovered"
        assert attempts == 2
        snap_429 = sched.snapshot()
        assert snap_429.total_429s == 1
        assert snap_429.active_fg == 0


@pytest.mark.asyncio
async def test_scheduler_dynamic_set_max_concurrency_unlimited_wakes_waiters() -> None:
    sched = ProviderConcurrencyScheduler(max_concurrency=1)
    assert sched.snapshot().limit_enabled is True

    hold_first = asyncio.Event()
    release_all = asyncio.Event()
    woke_count = 0
    all_woke = asyncio.Event()

    async def _first_fg() -> None:
        async with sched.acquire("foreground"):
            hold_first.set()
            await release_all.wait()

    async def _waiter(lane: str) -> None:
        nonlocal woke_count
        async with sched.acquire(lane):  # type: ignore[arg-type]
            woke_count += 1
            if woke_count == 4:
                all_woke.set()
            await release_all.wait()

    t0 = asyncio.create_task(_first_fg())
    await asyncio.wait_for(hold_first.wait(), timeout=1.0)
    waiters = [
        asyncio.create_task(_waiter("foreground")),
        asyncio.create_task(_waiter("foreground")),
        asyncio.create_task(_waiter("background")),
        asyncio.create_task(_waiter("background")),
    ]
    await asyncio.sleep(0.03)
    assert sched.snapshot().queued_fg == 2
    assert sched.snapshot().queued_bg == 2

    # Switching to unlimited (None) MUST immediately wake every queued FG and BG waiter!
    sched.set_max_concurrency(None)
    await asyncio.wait_for(all_woke.wait(), timeout=1.0)
    snap = sched.snapshot()
    assert snap.max_concurrency is None
    assert snap.limit_enabled is False
    assert snap.active_fg == 3
    assert snap.active_bg == 2
    assert snap.queued_fg == 0 and snap.queued_bg == 0

    release_all.set()
    await asyncio.gather(t0, *waiters)
    assert sched.snapshot().active_fg == 0 and sched.snapshot().active_bg == 0

    # Switching back to capped N=2 preserves fg >= max(1, N - 1) background yield semantics.
    sched.set_max_concurrency(2)
    assert sched.snapshot().max_concurrency == 2
    assert sched.snapshot().limit_enabled is True
    bg_entered = asyncio.Event()
    fg_release = asyncio.Event()

    async def _hold_one_fg() -> None:
        async with sched.acquire("foreground"):
            await fg_release.wait()

    async def _try_bg() -> None:
        async with sched.acquire("background"):
            bg_entered.set()

    tf = asyncio.create_task(_hold_one_fg())
    await asyncio.sleep(0.02)
    tb = asyncio.create_task(_try_bg())
    await asyncio.sleep(0.03)
    assert not bg_entered.is_set(), "For N=2, background must yield when active_fg >= max(1, N-1) == 1"
    fg_release.set()
    await asyncio.gather(tf, tb)
    assert bg_entered.is_set()


@pytest.mark.asyncio
async def test_scheduler_shadow_mode_single_slot_fg_preempts_bg() -> None:
    sched = ProviderConcurrencyScheduler(max_concurrency=1)
    order: list[str] = []
    hold = asyncio.Event()

    async def holder() -> None:
        async with sched.acquire("foreground"):
            order.append("fg0")
            await hold.wait()

    async def bg_waiter() -> None:
        async with sched.acquire("background"):
            order.append("bg")

    async def fg_waiter() -> None:
        async with sched.acquire("foreground"):
            order.append("fg1")

    t0 = asyncio.create_task(holder())
    await asyncio.sleep(0.01)
    t_bg = asyncio.create_task(bg_waiter())
    await asyncio.sleep(0.01)
    t_fg = asyncio.create_task(fg_waiter())
    await asyncio.sleep(0.01)

    hold.set()
    await asyncio.gather(t0, t_bg, t_fg)
    assert order == ["fg0", "fg1", "bg"], f"FG must wake before BG, got {order}"


@pytest.mark.asyncio
async def test_scheduler_cancel_safety_zero_permit_leak() -> None:
    sched = ProviderConcurrencyScheduler(max_concurrency=1)
    hold = asyncio.Event()

    async def holder() -> None:
        async with sched.acquire("foreground"):
            await hold.wait()

    t_hold = asyncio.create_task(holder())
    await asyncio.sleep(0.01)

    waiters = [
        asyncio.create_task(sched.acquire("foreground" if i % 2 == 0 else "background").__aenter__())
        for i in range(10)
    ]
    await asyncio.sleep(0.01)
    for w in waiters[:8]:
        w.cancel()

    hold.set()
    waiters[8].cancel()
    waiters[9].cancel()
    await t_hold
    await asyncio.gather(*waiters, return_exceptions=True)

    snap = sched.snapshot()
    assert snap.active_fg == 0
    assert snap.active_bg == 0
    assert snap.queued_fg == 0
    assert snap.queued_bg == 0

    async with sched.acquire("foreground"):
        assert sched.snapshot().active_fg == 1
    assert sched.snapshot().active_fg == 0


@pytest.mark.asyncio
async def test_scheduler_429_releases_permit_during_backoff() -> None:
    sched = ProviderConcurrencyScheduler(max_concurrency=1, jitter_range=(0.08, 0.1))
    attempts = 0
    other_acquired_during_backoff = False

    async def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RateLimitError("too many requests", retry_after=0.08)
        return "ok"

    task = asyncio.create_task(sched.run_with_retry(flaky, lane="foreground", max_retries=2))
    await asyncio.sleep(0.02)

    async with sched.acquire("foreground"):
        other_acquired_during_backoff = True

    res = await task
    assert res == "ok"
    assert attempts == 2
    assert other_acquired_during_backoff is True
    assert sched.snapshot().total_429s == 1


# =====================================================================
# 3. DeepSeek / OpenAI-Compatible Provider: wire, effort_map, SSE, 429, cancel
# =====================================================================


def test_deepseek_serialize_reasoning_content_and_effort_map() -> None:
    assert normalize_effort("off") == "none"
    assert normalize_effort("none") == "none"
    assert normalize_effort("minimal") == "low"
    assert normalize_effort("low") == "low"
    assert normalize_effort("medium") == "high"
    assert normalize_effort("high") == "high"
    assert normalize_effort("max") == "max"
    # Custom provider effort_map override
    assert normalize_effort("medium", effort_map={"medium": "medium"}) == "medium"

    msgs = [
        LLMMessage(role="system", content="sys"),
        LLMMessage(role="user", content="turn 1"),
        LLMMessage(
            role="assistant",
            content="hi 1",
            reasoning_content="thought turn 1",
            tool_calls=[LLMToolCall(id="c1", name="emit_reply", arguments='{"bubbles":[{"text":"hi 1"}]}')],
        ),
        LLMMessage(role="tool", tool_call_id="c1", name="emit_reply", content='{"ok":true}'),
        LLMMessage(role="user", content="turn 2"),
        LLMMessage(role="assistant", content="plain turn 2", reasoning_content="thought turn 2"),
        LLMMessage(role="user", content="turn 3"),
    ]

    wire_thinking = serialize_messages_for_deepseek(msgs, thinking_enabled=True)
    asst_msgs = [m for m in wire_thinking if m["role"] == "assistant"]
    assert len(asst_msgs) == 2
    assert asst_msgs[0]["reasoning_content"] == "thought turn 1"
    assert asst_msgs[1]["reasoning_content"] == "thought turn 2"

    wire_off = serialize_messages_for_deepseek(msgs, thinking_enabled=False)
    for m in wire_off:
        if m["role"] == "assistant":
            assert "reasoning_content" not in m

    # send_reasoning_effort=False omits reasoning_effort cleanly for non-reasoning OpenAI models
    sched = ProviderConcurrencyScheduler(max_concurrency=2)
    ep_no_reason = ChatProviderConfig(
        name="Plain-OpenAI",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini",
        send_reasoning_effort=False,
    )
    prov = DeepSeekProvider(ep_no_reason, sched)
    body = prov.build_request_body(msgs[:2], effort="low")
    assert "reasoning_effort" not in body


@pytest.mark.asyncio
async def test_deepseek_provider_sse_multimodal_tool_calls_and_usage() -> None:
    captured_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_body
        captured_body = json.loads(request.content.decode("utf-8"))
        body = _sse_bytes(
            [
                ": keepalive ping",
                {
                    "model": "deepseek-chat",
                    "choices": [{"index": 0, "delta": {"reasoning_content": "先想一下"}}],
                },
                {
                    "choices": [{"index": 0, "delta": {"reasoning_content": "怎么回复"}}],
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_abc",
                                        "type": "function",
                                        "function": {"name": "emit_reply", "arguments": '{"bubbles":'},
                                    }
                                ]
                            },
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '[{"text":"好呀~"}]}'},
                                    }
                                ]
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 120,
                        "prompt_cache_hit_tokens": 850,
                        "completion_tokens_details": {"reasoning_tokens": 80},
                    },
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"Content-Type": "text/event-stream"})

    sched = ProviderConcurrencyScheduler(max_concurrency=3)
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = DeepSeekProvider(ep, sched, http_client=client)

    try:
        tools = [
            LLMToolSpec(
                name="emit_reply",
                description="Send bubbles",
                parameters={"type": "object", "properties": {}},
                is_terminal=True,
            )
        ]
        msgs = [
            LLMMessage(role="system", content="sys"),
            LLMMessage(
                role="user",
                content=[
                    {"type": "text", "text": "看图"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            ),
        ]
        resp = await provider.chat(msgs, tools=tools, effort="low")
    finally:
        await client.aclose()

    assert captured_body["stream"] is True
    assert captured_body["stream_options"] == {"include_usage": True}
    assert captured_body["reasoning_effort"] == "low"
    assert "temperature" not in captured_body
    assert resp.reasoning_content == "先想一下怎么回复"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc"
    assert resp.tool_calls[0].name == "emit_reply"
    assert resp.tool_calls[0].parsed_arguments() == {"bubbles": [{"text": "好呀~"}]}
    assert resp.usage.prompt_tokens == 1000
    assert resp.usage.cached_tokens == 850
    assert resp.usage.reasoning_tokens == 80
    assert abs(resp.usage.cache_hit_ratio - 0.85) < 1e-6


@pytest.mark.asyncio
async def test_deepseek_provider_midstream_cancellation() -> None:
    chunk_sent = asyncio.Event()

    class SlowSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}\n\n'
            chunk_sent.set()
            await asyncio.sleep(5.0)
            yield b"data: [DONE]\n\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=SlowSSEStream(), headers={"Content-Type": "text/event-stream"})

    sched = ProviderConcurrencyScheduler(max_concurrency=2)
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = DeepSeekProvider(ep, sched, http_client=client)

    cancel_ev = asyncio.Event()
    try:
        task = asyncio.create_task(
            provider.chat([LLMMessage(role="user", content="hello")], effort="low", cancel_event=cancel_ev)
        )
        await asyncio.wait_for(chunk_sent.wait(), timeout=2.0)
        cancel_ev.set()
        with pytest.raises(StreamCancelledError):
            await asyncio.wait_for(task, timeout=2.0)
    finally:
        await client.aclose()

    assert sched.snapshot().active_fg == 0


# =====================================================================
# 4. Generic OpenAI-Compatible Batched Embeddings
# =====================================================================


@pytest.mark.asyncio
async def test_openai_compatible_batched_embeddings() -> None:
    batch_sizes_seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        batch_sizes_seen.append(len(inputs))
        data = [
            {"index": i, "embedding": [float(len(txt))] * 512}
            for i, txt in reversed(list(enumerate(inputs)))
        ]
        return httpx.Response(200, json={"data": data})

    sched = ProviderConcurrencyScheduler(max_concurrency=2)
    ep = EmbeddingProviderConfig(
        enabled=True,
        name="Embedding",
        base_url="https://api.openai.com/v1",
        model="text-embedding-3-small",
        dimensions=512,
        batch_size=16,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    emb = OpenAIEmbeddingClient(ep, sched, expected_dim=512, batch_size=16, http_client=client)

    try:
        texts = [f"text_{i}" for i in range(25)]
        vecs = await emb.embed_texts(texts)
    finally:
        await client.aclose()

    assert batch_sizes_seen == [16, 9]
    assert len(vecs) == 25
    assert all(len(v) == 512 for v in vecs)
    assert vecs[0][0] == float(len("text_0"))
    assert vecs[24][0] == float(len("text_24"))


# =====================================================================
# 5. Surface Projector & CompactionManager
# =====================================================================


def test_surface_prefix_byte_immutability_and_tool_pairing() -> None:
    cfg = _make_test_config(
        image_gen=ImageGenProviderConfig(enabled=True, api_key=SecretStr("TEST_IMG_KEY"), model="gpt-image-1"),
        tts=TTSProviderConfig(enabled=True, api_key=SecretStr("TEST_TTS_KEY"), model="gpt-4o-mini-tts"),
    )
    builder = SurfaceBuilder(cfg)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    prompt_a = build_frozen_system_prompt(cfg)
    prompt_b = build_frozen_system_prompt(cfg)
    assert prompt_a == prompt_b
    assert cfg.chat.model in prompt_a
    assert "PeerBotA" in prompt_a
    assert "gpt-image-1" in prompt_a
    assert "gpt-4o-mini-tts" in prompt_a

    pinned = [
        PinnedFact(fact_id="p1", session_key=sk.canonical, key="老大", content=f"老大指QQ {OWNER_QQ}", created_at=100.0)
    ]

    store = InMemoryEventStore()
    img_att = MediaAttachment(media_id="img1", kind="image", mime_type="image/jpeg", data_b64="ZmFrZQ==")
    store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=1000.0,
            payload={
                "events": [_make_inbound(msg_id="m1", text="看这张图", attachments=[img_att], timestamp=1000.0).model_dump()],
                "turn_context": "<turn_context>\ntime: 2026-12-15 20:00:00 CST\n</turn_context>",
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="assistant_turn",
            timestamp=1001.0,
            payload={
                "content": "",
                "reasoning_content": "看到图了",
                "tool_calls": [{"id": "c1", "name": "emit_reply", "arguments": '{"bubbles":[{"text":"好看"}]}'}],
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="tool_result",
            timestamp=1001.1,
            payload={"tool_call_id": "c1", "name": "emit_reply", "output": '{"ok":true}'},
        )
    )

    surf_t1 = builder.build(store.list_events(sk), pinned_facts=pinned)
    wire_t1 = serialize_messages_for_deepseek(surf_t1, thinking_enabled=True)

    store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=1020.0,
            payload={
                "events": [_make_inbound(msg_id="m2", text="真的吗", timestamp=1020.0).model_dump()],
                "turn_context": "<turn_context>\ntime: 2026-12-15 20:00:20 CST\n</turn_context>",
            },
        )
    )
    surf_t2 = builder.build(store.list_events(sk), pinned_facts=pinned)
    wire_t2 = serialize_messages_for_deepseek(surf_t2, thinking_enabled=True)

    assert len(wire_t2) == len(wire_t1) + 1
    assert json.dumps(wire_t2[: len(wire_t1)], ensure_ascii=False) == json.dumps(wire_t1, ensure_ascii=False)

    broken = [
        LLMMessage(role="tool", tool_call_id="orphan", content="oops"),
        LLMMessage(
            role="assistant",
            content="",
            reasoning_content=None,
            tool_calls=[LLMToolCall(id="missing_res", name="web_search", arguments="{}")],
        ),
        LLMMessage(role="user", content="next"),
    ]
    fixed = validate_and_repair_surface_messages(broken)
    assert [m.role for m in fixed] == ["assistant", "tool", "user"]
    assert fixed[0].reasoning_content == ""
    assert fixed[1].tool_call_id == "missing_res"


@pytest.mark.asyncio
async def test_compaction_manager_surface_replace_preserves_raw_log() -> None:
    cfg = _make_test_config(compaction_trigger_tokens=200, compaction_keep_tokens=80)
    builder = SurfaceBuilder(cfg)
    compactor = CompactionManager(cfg, builder)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    store = InMemoryEventStore()

    for i in range(6):
        store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=1000.0 + i * 10,
                payload={"events": [_make_inbound(msg_id=f"m{i}", text=f"第{i}轮长消息 " * 15).model_dump()]},
                token_estimate=60,
            )
        )
        store.append(
            SessionEvent(
                session_key=sk,
                kind="assistant_turn",
                timestamp=1001.0 + i * 10,
                payload={
                    "content": "",
                    "reasoning_content": f"思考{i}",
                    "tool_calls": [{"id": f"c{i}", "name": "emit_reply", "arguments": '{"bubbles":[{"text":"ok"}]}'}],
                },
                token_estimate=40,
            )
        )
        store.append(
            SessionEvent(
                session_key=sk,
                kind="tool_result",
                timestamp=1001.5 + i * 10,
                payload={"tool_call_id": f"c{i}", "name": "emit_reply", "output": '{"ok":true}'},
                token_estimate=20,
            )
        )

    assert compactor.should_compact(store.list_events(sk), trigger_tokens=200)

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured
        captured = json.loads(request.content.decode("utf-8"))
        summary_json = json.dumps(
            {
                "summary": "群里聊了前几轮测试消息。",
                "active_topics": ["测试话题"],
                "open_questions": [],
                "participant_notes": ["Alice参与讨论"],
            },
            ensure_ascii=False,
        )
        return httpx.Response(
            200,
            content=_sse_bytes([{"choices": [{"delta": {"content": summary_json}, "finish_reason": "stop"}]}]),
        )

    sched = ProviderConcurrencyScheduler(max_concurrency=2)
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = DeepSeekProvider(ep, sched, http_client=client)
    try:
        comp = await compactor.compact(sk, store.list_events(sk), [], provider, keep_tokens=150)
    finally:
        await client.aclose()

    assert comp is not None
    assert captured["reasoning_effort"] == "none"
    assert captured["response_format"] == {"type": "json_object"}
    store.add_compaction(comp)

    assert len(store.list_events(sk)) == 18
    projected = builder.build(store.list_events(sk), compactions=store.list_compactions(sk))
    assert any("<compaction_summary" in str(m.content) for m in projected)
    for idx, msg in enumerate(projected):
        if msg.role == "assistant" and msg.tool_calls:
            assert projected[idx + 1].role == "tool"
            assert projected[idx + 1].tool_call_id == msg.tool_calls[0].id


# =====================================================================
# 6. Unified AgentLoop: 1-call trivial turn, parallel read_only, fallback
# =====================================================================


class _FakeProvider:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": list(messages), **kwargs})
        if not self._responses:
            raise AssertionError("No more fake responses")
        return self._responses.pop(0)


class _FakeToolRegistry:
    def __init__(self, *, slow_read_s: float = 0.0) -> None:
        self.slow_read_s = slow_read_s
        self.active_reads = 0
        self.max_concurrent_reads = 0
        self._specs = [
            LLMToolSpec(name="web_search", description="search", parameters={"type": "object"}, read_only=True),
            LLMToolSpec(name="memory_search", description="mem", parameters={"type": "object"}, read_only=True),
            LLMToolSpec(name="emit_reply", description="reply", parameters={"type": "object"}, is_terminal=True),
            LLMToolSpec(name="stay_silent", description="quiet", parameters={"type": "object"}, is_terminal=True),
        ]

    def specs(self) -> list[LLMToolSpec]:
        return list(self._specs)

    async def execute(self, call: LLMToolCall, ctx: ToolContext) -> ToolExecutionResult:
        args = call.parsed_arguments()
        if call.name in ("web_search", "memory_search"):
            self.active_reads += 1
            self.max_concurrent_reads = max(self.max_concurrent_reads, self.active_reads)
            try:
                if self.slow_read_s > 0:
                    await asyncio.sleep(self.slow_read_s)
                return ToolExecutionResult(
                    tool_call_id=call.id,
                    name=call.name,
                    output=json.dumps({"hits": [f"result for {args.get('q', '')}"]}, ensure_ascii=False),
                )
            finally:
                self.active_reads -= 1

        if call.name == "emit_reply":
            bubbles = args.get("bubbles") or []
            for b in bubbles:
                if ctx.is_peer_bot_msg(b.get("quote_msg_id")):
                    return ToolExecutionResult(
                        tool_call_id=call.id,
                        name=call.name,
                        output="Error: cannot quote peer-bot message",
                        is_error=True,
                        is_terminal=False,
                    )
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                output='{"ok": true}',
                is_terminal=True,
                terminal_action="emit_reply",
                payload={"bubbles": bubbles},
            )

        if call.name == "stay_silent":
            return ToolExecutionResult(
                tool_call_id=call.id,
                name=call.name,
                output='{"ok": true}',
                is_terminal=True,
                terminal_action="stay_silent",
                payload={"reason": args.get("reason", "")},
            )
        raise AssertionError(f"Unknown tool {call.name}")


@pytest.mark.asyncio
async def test_agent_loop_trivial_one_call_and_trace_bus() -> None:
    cfg = _make_test_config()
    provider = _FakeProvider(
        [
            LLMResponse(
                reasoning_content="直接回一句就行",
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "早安呀~"}]}, ensure_ascii=False),
                    )
                ],
                usage=LLMUsage(prompt_tokens=500, cached_tokens=400, completion_tokens=40, reasoning_tokens=20),
                ttft_ms=120.0,
                total_ms=350.0,
                model="deepseek-chat",
            )
        ]
    )
    reg = _FakeToolRegistry()
    bus = TraceBus()
    sub = bus.subscribe()
    loop = AgentLoop(cfg, provider, reg, trace_bus=bus)  # type: ignore[arg-type]

    sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    outcome = await loop.run_turn(
        sk, [_make_inbound(chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="早安")]
    )

    assert outcome.trace.llm_calls == 1
    assert outcome.trace.rounds == 1
    assert outcome.action_taken == "emit_reply"
    assert [b.text for b in outcome.bubbles] == ["早安呀~"]
    assert outcome.trace.cache_hit_ratio == pytest.approx(0.8)

    seen_types: list[str] = []
    while not sub.empty():
        seen_types.append(sub.get_nowait()["type"])
    assert "turn_started" in seen_types
    assert "llm_round_completed" in seen_types
    assert "tool_completed" in seen_types
    assert "turn_completed" in seen_types


@pytest.mark.asyncio
async def test_agent_loop_parallel_readonly_tools_and_peer_bot_self_correction() -> None:
    cfg = _make_test_config()
    provider = _FakeProvider(
        [
            LLMResponse(
                reasoning_content="同时搜记忆和网页",
                tool_calls=[
                    LLMToolCall(id="r1", name="web_search", arguments='{"q":"python"}'),
                    LLMToolCall(id="r2", name="memory_search", arguments='{"q":"老大"}'),
                ],
            ),
            LLMResponse(
                reasoning_content="先引用试试",
                tool_calls=[
                    LLMToolCall(
                        id="r3",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "不对哦", "quote_msg_id": "peer_m1"}]}),
                    )
                ],
            ),
            LLMResponse(
                reasoning_content="改成回复真人",
                tool_calls=[
                    LLMToolCall(
                        id="r4",
                        name="emit_reply",
                        arguments=json.dumps(
                            {"bubbles": [{"text": "查到啦~", "quote_msg_id": "human_m2", "at_user_ids": [PEER_BOT_A, HUMAN_A]}]}
                        ),
                    )
                ],
            ),
        ]
    )
    reg = _FakeToolRegistry(slow_read_s=0.05)
    loop = AgentLoop(cfg, provider, reg)  # type: ignore[arg-type]

    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    batch = [
        _make_inbound(msg_id="peer_m1", sender_id=PEER_BOT_A, sender_name="PeerBotA", sender_role="peer_bot", text="胡说一句"),
        _make_inbound(msg_id="human_m2", sender_id=HUMAN_A, sender_name="Alice", sender_role="human", text="它说的对吗", mentions_bot=True),
    ]
    outcome = await loop.run_turn(sk, batch)

    assert reg.max_concurrent_reads == 2, "read_only tools must run concurrently via asyncio.gather"
    assert outcome.trace.llm_calls == 3
    assert outcome.action_taken == "emit_reply"
    assert len(outcome.bubbles) == 1
    assert outcome.bubbles[0].quote_msg_id == "human_m2"
    assert outcome.bubbles[0].at_user_ids == [HUMAN_A]


@pytest.mark.asyncio
async def test_agent_loop_fallback_fail_closed_and_enrichment_deadline() -> None:
    cfg = _make_test_config()
    provider = _FakeProvider(
        [
            LLMResponse(content='<event id="1" speaker="A"></event><sender uid="123"/>', reasoning_content="hmm"),
        ]
    )
    reg = _FakeToolRegistry()

    async def slow_profiles(_sk: SessionKey, _uids: list[str]) -> list[PersonProfileSummary]:
        await asyncio.sleep(5.0)
        return []

    async def fast_aliases(_sk: SessionKey, _batch: list[InboundEvent]) -> list[str]:
        return [f"老大=主人({OWNER_QQ})"]

    loop = AgentLoop(
        cfg,
        provider,
        reg,  # type: ignore[arg-type]
        profile_loader=slow_profiles,
        alias_hit_loader=fast_aliases,
        enrichment_deadline_s=0.12,
    )

    t0 = time.monotonic()
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    outcome = await loop.run_turn(sk, [_make_inbound(text="老大是谁")])
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0, "Slow profile loader must be cut off by enrichment deadline (C5)"
    assert outcome.action_taken == "stay_silent_empty"
    assert outcome.bubbles == []
    first_call_msgs = provider.calls[0]["messages"]
    assert any(f"老大=主人({OWNER_QQ})" in str(m.content) for m in first_call_msgs)


# =====================================================================
# 7. SQ/EQ SessionActor: Pre-Gate, C3 Stale Isolation, Live Preemption
# =====================================================================


def test_pre_gate_rules_peer_bot_photo_sticker_and_budget() -> None:
    cfg = _make_test_config(group_talk_value=0.7, ambient_rate_max_turns=2)
    now = time.monotonic()

    assert evaluate_pre_gate(_make_inbound(sender_id=cfg.bot_qq, sender_role="self"), cfg).action == "ignore"
    d_peer = evaluate_pre_gate(
        _make_inbound(sender_id=PEER_BOT_A, sender_role="peer_bot", mentions_bot=True, text="@FishBot 你好"),
        cfg,
    )
    assert d_peer.action == "passive_buffer"

    photo = MediaAttachment(media_id="p1", kind="image", mime_type="image/jpeg", data_b64="AA==")
    d_photo = evaluate_pre_gate(_make_inbound(text="", attachments=[photo]), cfg)
    assert d_photo.action == "wake"
    assert d_photo.debounce_s == cfg.debounce_bare_image_seconds

    sticker = MediaAttachment(media_id="s1", kind="sticker", mime_type="image/gif", animated=True, frame_count=6)
    d_sticker = evaluate_pre_gate(_make_inbound(text="", attachments=[sticker]), cfg)
    assert d_sticker.action == "passive_buffer"

    d_amb_ok = evaluate_pre_gate(_make_inbound(text="今天天气真好"), cfg, ambient_turn_times=[], now_mono=now)
    assert d_amb_ok.action == "wake"
    d_amb_cap = evaluate_pre_gate(
        _make_inbound(text="今天天气真好"),
        cfg,
        ambient_turn_times=[now - 5.0, now - 2.0],
        now_mono=now,
    )
    assert d_amb_cap.action == "passive_buffer"


@pytest.mark.asyncio
async def test_session_actor_stale_msg_does_not_poison_bare_photo_debounce() -> None:
    cfg = _make_test_config(debounce_bare_image_seconds=0.22, debounce_group_seconds=0.05)
    turns_seen: list[list[str]] = []

    class RecordingLoop(AgentLoop):
        async def run_turn(self, session_key: SessionKey, inbound_batch: Sequence[InboundEvent], **kwargs: Any):
            turns_seen.append([e.msg_id for e in inbound_batch])
            return await super().run_turn(session_key, inbound_batch, **kwargs)

    provider = _FakeProvider(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "合并回答图和追问啦"}]}),
                    )
                ]
            )
        ]
    )
    loop = RecordingLoop(cfg, provider, _FakeToolRegistry())  # type: ignore[arg-type]
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    actor = SessionActor(sk, cfg, loop)

    try:
        stale_dec = actor.enqueue(_make_inbound(msg_id="stale_old", text="旧表情", timestamp=time.time() - 686.0))
        assert stale_dec.action == "passive_buffer"

        photo = MediaAttachment(media_id="p1", kind="image", mime_type="image/jpeg", data_b64="AA==")
        t_photo = time.monotonic()
        actor.enqueue(_make_inbound(msg_id="photo_1", sender_id="u1", text="", attachments=[photo]))

        await asyncio.sleep(0.08)
        assert len(turns_seen) == 0, "Bare photo fired too early — stale message poisoned debounce!"

        actor.enqueue(_make_inbound(msg_id="followup_2", sender_id="u1", text="这是什么意思"))
        await actor.wait_idle(timeout=3.0)
        assert (time.monotonic() - t_photo) >= 0.08
    finally:
        await actor.close()

    assert len(turns_seen) == 1
    assert "photo_1" in turns_seen[0] and "followup_2" in turns_seen[0]


@pytest.mark.asyncio
async def test_session_actor_live_steering_preempts_inflight_llm_stream() -> None:
    cfg = _make_test_config(debounce_group_seconds=0.04, debounce_bare_image_seconds=0.04)
    first_call_started = asyncio.Event()
    calls_received: list[list[str]] = []

    class PreemptableProvider:
        async def chat(
            self,
            messages: Sequence[LLMMessage],
            *,
            cancel_event: asyncio.Event | None = None,
            **kwargs: Any,
        ) -> LLMResponse:
            user_texts = [str(m.content) for m in messages if m.role == "user"]
            calls_received.append(user_texts)
            if len(calls_received) == 1:
                first_call_started.set()
                assert cancel_event is not None
                await asyncio.wait_for(cancel_event.wait(), timeout=2.0)
                raise StreamCancelledError("preempted!")
            return LLMResponse(
                reasoning_content="合并后回答",
                tool_calls=[
                    LLMToolCall(
                        id="c_merged",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "一起答完啦"}]}),
                    )
                ],
            )

    delivered: list[str] = []

    async def mock_send(_sk: SessionKey, bubble: BubbleSpec, _out: bool) -> DeliveryReceipt:
        delivered.append(bubble.text)
        return DeliveryReceipt(bubble_index=0, status="sent", msg_id="out_1", text_preview=bubble.text)

    store = InMemoryEventStore()
    loop = AgentLoop(cfg, PreemptableProvider(), _FakeToolRegistry(), event_store=store)  # type: ignore[arg-type]
    worker = OutboundDeliveryWorker(cfg, sender=mock_send)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    actor = SessionActor(sk, cfg, loop, worker)

    try:
        photo = MediaAttachment(media_id="p1", kind="image", mime_type="image/jpeg", data_b64="AA==")
        actor.enqueue(_make_inbound(msg_id="p_msg", sender_id="u1", text="", attachments=[photo]))
        await asyncio.wait_for(first_call_started.wait(), timeout=2.0)

        actor.enqueue(_make_inbound(msg_id="peer_noise", sender_id=PEER_BOT_A, sender_role="peer_bot", text="路过"))
        await asyncio.sleep(0.02)
        assert len(calls_received) == 1

        actor.enqueue(_make_inbound(msg_id="t_msg", sender_id="u1", text="帮我翻译一下"))
        await actor.wait_idle(timeout=3.0)
    finally:
        await actor.close()

    assert len(calls_received) == 2
    assert delivered == ["一起答完啦"]
    inbound_events = [e for e in store.list_events(sk) if e.kind == "inbound_batch"]
    assert len(inbound_events) == 1
    msg_ids = [ev["msg_id"] for ev in inbound_events[0].payload["events"]]
    assert "p_msg" in msg_ids and "t_msg" in msg_ids


@pytest.mark.asyncio
async def test_eq_delivery_post_bubble_0_abort_commits_exact_receipts() -> None:
    cfg = _make_test_config(
        outbound_enabled=True,
        debounce_private_seconds=0.03,
        bubble_delay_min_s=0.15,
        bubble_delay_max_s=0.15,
    )
    bubble0_sent = asyncio.Event()
    sent_texts: list[str] = []

    async def mock_send(_sk: SessionKey, bubble: BubbleSpec, _out: bool) -> DeliveryReceipt:
        sent_texts.append(bubble.text)
        if len(sent_texts) == 1:
            bubble0_sent.set()
        return DeliveryReceipt(bubble_index=0, status="sent", msg_id=f"qq_{len(sent_texts)}", text_preview=bubble.text)

    provider = _FakeProvider(
        [
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c1",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "第一句"}, {"text": "第二句会被打断"}]}),
                    )
                ]
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "收到你的补充啦"}]}),
                    )
                ]
            ),
        ]
    )
    store = InMemoryEventStore()
    loop = AgentLoop(cfg, provider, _FakeToolRegistry(), event_store=store)  # type: ignore[arg-type]
    worker = OutboundDeliveryWorker(cfg, sender=mock_send)
    mgr = SessionManager(cfg, loop, worker)
    sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)

    try:
        mgr.enqueue(_make_inbound(msg_id="u1", chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="先说一声"))
        await asyncio.wait_for(bubble0_sent.wait(), timeout=2.0)

        mgr.enqueue(_make_inbound(msg_id="u2", chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="等等还有补充"))
        await mgr.get_actor(sk).wait_idle(timeout=3.0)
    finally:
        await mgr.close_all()

    assert sent_texts == ["第一句", "收到你的补充啦"]
    receipt_events = [e for e in store.list_events(sk) if e.kind == "delivery_receipt"]
    assert len(receipt_events) >= 1
    first_receipts = receipt_events[0].payload["receipts"]
    assert [r["status"] for r in first_receipts] == ["sent", "aborted"]


# =====================================================================
# 8. SleepTimeDaemon: idle background consolidation & compaction
# =====================================================================


@pytest.mark.asyncio
async def test_sleep_time_daemon_background_consolidation() -> None:
    cfg = _make_test_config(sleep_time_idle_seconds=60.0)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    store = InMemoryEventStore()
    store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=1000.0,
            payload={"events": [_make_inbound(msg_id="m1", sender_id=OWNER_QQ, sender_role="owner", text="我最近在写FishHarness").model_dump()]},
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="assistant_turn",
            timestamp=1001.0,
            payload={"content": "加油呀主人~", "reasoning_content": "鼓励一下"},
        )
    )

    seen_calls: list[dict[str, Any]] = []

    class FakeSleepProvider:
        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            seen_calls.append(kwargs)
            return LLMResponse(
                content=json.dumps(
                    {
                        "episode_title": "开发FishHarness",
                        "episode_summary": "主人正在开发FishHarness新架构。",
                        "keywords": ["FishHarness"],
                        "claims": [
                            {
                                "scope_type": "person",
                                "fact_key": "current_project",
                                "value_text": "FishHarness",
                                "subject_uid": OWNER_QQ,
                                "authority": "direct_user",
                                "confidence": 0.95,
                            }
                        ],
                        "profile_updates": [
                            {
                                "user_id": OWNER_QQ,
                                "canonical_name": "Owner",
                                "add_aliases": ["老大"],
                                "summary_delta": "在开发FishHarness",
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )

    saved: list[ConsolidationPayload] = []

    def on_save(_sk: SessionKey, payload: ConsolidationPayload, _evs: list[SessionEvent]) -> None:
        saved.append(payload)

    daemon = SleepTimeDaemon(
        cfg,
        FakeSleepProvider(),  # type: ignore[arg-type]
        store,
        session_activity_provider=lambda: {sk.canonical: time.time() - 400.0},
        on_save_consolidation=on_save,
    )

    sweep1 = await daemon.run_idle_sweep()
    assert sweep1["consolidated_sessions"] == [sk.canonical]
    assert len(seen_calls) == 1
    assert seen_calls[0]["lane"] == "background"
    assert seen_calls[0]["effort"] == "none"
    assert seen_calls[0]["response_format"] == {"type": "json_object"}
    assert len(saved) == 1
    assert saved[0].episode_title == "开发FishHarness"
    assert saved[0].claims[0].value_text == "FishHarness"

    sweep2 = await daemon.run_idle_sweep()
    assert sweep2["consolidated_sessions"] == []
    assert len(seen_calls) == 1


@pytest.mark.asyncio
async def test_deepseek_provider_429_retry_and_effort_off_json_object() -> None:
    attempts = 0
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.04"}, text="rate limited")
        return httpx.Response(
            200,
            content=_sse_bytes(
                [
                    {
                        "choices": [{"delta": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 10,
                            "prompt_tokens_details": {"cached_tokens": 60},
                        },
                    }
                ]
            ),
            headers={"Content-Type": "text/event-stream"},
        )

    sched = ProviderConcurrencyScheduler(max_concurrency=1, jitter_range=(0.03, 0.05))
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = DeepSeekProvider(ep, sched, http_client=client)
    try:
        resp = await provider.chat(
            [
                LLMMessage(role="user", content="extract json"),
                LLMMessage(role="assistant", content="prev", reasoning_content="old thought"),
                LLMMessage(role="user", content="now"),
            ],
            effort="off",
            response_format={"type": "json_object"},
        )
    finally:
        await client.aclose()

    assert attempts == 2
    assert sched.snapshot().total_429s == 1
    assert resp.content == '{"ok": true}'
    assert resp.usage.cached_tokens == 60
    assert captured_bodies[1]["reasoning_effort"] == "none"
    assert captured_bodies[1]["response_format"] == {"type": "json_object"}
    for m in captured_bodies[1]["messages"]:
        if m["role"] == "assistant":
            assert "reasoning_content" not in m


@pytest.mark.asyncio
async def test_eq_delivery_pre_bubble_0_preemption_ships_zero_from_aborted_turn() -> None:
    cfg = _make_test_config(
        outbound_enabled=True,
        debounce_private_seconds=0.03,
        bubble_delay_min_s=0.05,
        bubble_delay_max_s=0.05,
    )
    sent_texts: list[str] = []
    turn1_completed = asyncio.Event()

    async def mock_send(_sk: SessionKey, bubble: BubbleSpec, _out: bool) -> DeliveryReceipt:
        sent_texts.append(bubble.text)
        return DeliveryReceipt(bubble_index=0, status="sent", msg_id=f"qq_{len(sent_texts)}", text_preview=bubble.text)

    class TwoTurnProvider:
        def __init__(self) -> None:
            self.n = 0

        async def chat(self, messages: Sequence[LLMMessage], **kwargs: Any) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                turn1_completed.set()
                return LLMResponse(
                    tool_calls=[
                        LLMToolCall(
                            id="c1",
                            name="emit_reply",
                            arguments=json.dumps({"bubbles": [{"text": "旧回复不应发出"}]}),
                        )
                    ]
                )
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c2",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "合并后的唯一回复"}]}),
                    )
                ]
            )

    store = InMemoryEventStore()
    loop = AgentLoop(cfg, TwoTurnProvider(), _FakeToolRegistry(), event_store=store)  # type: ignore[arg-type]
    worker = OutboundDeliveryWorker(cfg, sender=mock_send, pre_first_bubble_delay_s=0.14)
    sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    actor = SessionActor(sk, cfg, loop, worker)

    try:
        actor.enqueue(_make_inbound(msg_id="p1", chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="先发一条"))
        await asyncio.wait_for(turn1_completed.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        actor.enqueue(_make_inbound(msg_id="p2", chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="等等再补充一句"))
        await actor.wait_idle(timeout=3.0)
    finally:
        await actor.close()

    assert sent_texts == ["合并后的唯一回复"]
    receipts = [e for e in store.list_events(sk) if e.kind == "delivery_receipt"]
    assert receipts[0].payload["first_bubble_shipped"] is False
    assert receipts[0].payload["receipts"][0]["status"] == "aborted"


def test_surface_image_pruning_only_at_compaction_boundary() -> None:
    cfg = _make_test_config()
    builder = SurfaceBuilder(cfg)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    store = InMemoryEventStore()

    img1 = MediaAttachment(media_id="old_img", kind="image", mime_type="image/jpeg", data_b64="T0xE")
    img2 = MediaAttachment(media_id="new_img", kind="image", mime_type="image/jpeg", data_b64="TkVX")
    store.append(SessionEvent(session_key=sk, kind="inbound_batch", timestamp=100.0, payload={"events": [_make_inbound(msg_id="m1", text="旧图", attachments=[img1]).model_dump()]}))
    store.append(SessionEvent(session_key=sk, kind="assistant_turn", timestamp=101.0, payload={"content": "看到了旧图", "reasoning_content": "r1"}))
    store.append(SessionEvent(session_key=sk, kind="inbound_batch", timestamp=200.0, payload={"events": [_make_inbound(msg_id="m2", text="新图", attachments=[img2]).model_dump()]}))

    before = builder.build(store.list_events(sk))
    img_urls_before = [
        p["image_url"]["url"]
        for m in before
        if isinstance(m.content, list)
        for p in m.content
        if p.get("type") == "image_url"
    ]
    assert len(img_urls_before) == 2

    after = builder.build(store.list_events(sk), image_cutoff_seq=2)
    img_urls_after = [
        p["image_url"]["url"]
        for m in after
        if isinstance(m.content, list)
        for p in m.content
        if p.get("type") == "image_url"
    ]
    assert len(img_urls_after) == 1
    assert "TkVX" in img_urls_after[0]


# =====================================================================
# 9. Seam Audit Regression Tests (B1, G2, C1, A1/E1/G5-fb)
# =====================================================================


def test_b1_parallel_multimodal_tool_calls_preserve_tool_pairing() -> None:
    cfg = _make_test_config()
    builder = SurfaceBuilder(cfg)
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
    store = InMemoryEventStore()

    store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=100.0,
            payload={"events": [_make_inbound(msg_id="m1", text="发个开心表情顺便查一下记忆").model_dump()]},
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="assistant_turn",
            timestamp=101.0,
            payload={
                "content": "",
                "reasoning_content": "并行调用表情列表和记忆检索",
                "tool_calls": [
                    {"id": "call_img", "name": "show_emoji_list", "arguments": '{"query":"开心"}'},
                    {"id": "call_mem", "name": "memory_search", "arguments": '{"query":"老大"}'},
                ],
            },
        )
    )
    collage_att = MediaAttachment(
        media_id="collage_1",
        kind="image",
        mime_type="image/png",
        data_b64="iVBORw0KGgo=",
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="tool_result",
            timestamp=101.2,
            payload={
                "tool_call_id": "call_img",
                "name": "show_emoji_list",
                "output": '{"count": 5}',
                "image_attachments": [collage_att.model_dump()],
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="tool_result",
            timestamp=101.3,
            payload={
                "tool_call_id": "call_mem",
                "name": "memory_search",
                "output": '{"hits": ["老大是主人"]}',
                "image_attachments": [],
            },
        )
    )

    projected = builder.build(store.list_events(sk))
    roles = [m.role for m in projected]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"], f"Unexpected roles: {roles}"
    assert projected[3].tool_call_id == "call_img"
    assert projected[4].tool_call_id == "call_mem"
    assert "老大是主人" in str(projected[4].content)
    assert "interrupted" not in str(projected[4].content)
    assert isinstance(projected[5].content, list)
    assert any(p.get("type") == "image_url" for p in projected[5].content)

    store.append(
        SessionEvent(
            session_key=sk,
            kind="assistant_turn",
            timestamp=102.0,
            payload={
                "content": "",
                "reasoning_content": "两个看图工具并行",
                "tool_calls": [
                    {"id": "c_crop", "name": "crop_zoom", "arguments": "{}"},
                    {"id": "c_emoji", "name": "show_emoji_list", "arguments": "{}"},
                ],
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="tool_result",
            timestamp=102.1,
            payload={
                "tool_call_id": "c_crop",
                "name": "crop_zoom",
                "output": '{"ok":true}',
                "image_attachments": [MediaAttachment(media_id="crop1", kind="image", mime_type="image/png", data_b64="QUFB").model_dump()],
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="tool_result",
            timestamp=102.2,
            payload={
                "tool_call_id": "c_emoji",
                "name": "show_emoji_list",
                "output": '{"ok":true}',
                "image_attachments": [MediaAttachment(media_id="em1", kind="image", mime_type="image/png", data_b64="QkJC").model_dump()],
            },
        )
    )
    store.append(
        SessionEvent(
            session_key=sk,
            kind="assistant_turn",
            timestamp=103.0,
            payload={"content": "选好啦", "reasoning_content": "完成"},
        )
    )
    projected2 = builder.build(store.list_events(sk))
    roles2 = [m.role for m in projected2]
    assert roles2 == ["system", "user", "assistant", "tool", "tool", "user", "assistant", "tool", "tool", "user", "assistant"]
    combined_user = projected2[9]
    assert isinstance(combined_user.content, list)
    img_blocks = [p for p in combined_user.content if p.get("type") == "image_url"]
    assert len(img_blocks) == 2


@pytest.mark.asyncio
async def test_g2_effort_timeouts_and_graceful_llm_provider_error_handling() -> None:
    cfg = _make_test_config()
    assert cfg.llm_first_chunk_timeout_s == 240.0
    assert cfg.llm_high_effort_first_chunk_timeout_s == 300.0
    assert cfg.llm_total_timeout_s == 360.0

    sched = ProviderConcurrencyScheduler(max_concurrency=2)
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")

    class HangingStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(5.0)
            yield b"data: [DONE]\n\n"

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, stream=HangingStream(), headers={"Content-Type": "text/event-stream"})
        )
    )
    provider = DeepSeekProvider(ep, sched, http_client=client)
    assert provider.effective_idle_timeout_s("low") == 240.0
    assert provider.effective_idle_timeout_s("none") == 240.0
    assert provider.effective_idle_timeout_s("high") == 300.0
    assert provider.effective_idle_timeout_s("max") == 300.0

    # Custom endpoint.timeout_s is honored when first_chunk_timeout_s is omitted.
    ep_custom = ChatProviderConfig(
        name="Primary-Custom",
        base_url="https://api.deepseek.com/v1",
        model="deepseek-chat",
        timeout_s=195.0,
    )
    prov_custom = DeepSeekProvider(ep_custom, sched, http_client=client)
    assert prov_custom.effective_idle_timeout_s("low") == 195.0
    assert prov_custom.effective_idle_timeout_s("high") == 300.0

    provider.first_chunk_timeout_s = 0.06
    provider.high_effort_first_chunk_timeout_s = 0.06
    persisted_traces: list[Any] = []
    bus = TraceBus()
    sub = bus.subscribe()

    try:
        loop = AgentLoop(
            cfg,
            provider,
            _FakeToolRegistry(),  # type: ignore[arg-type]
            trace_bus=bus,
            on_trace_persisted=lambda tr: persisted_traces.append(tr),
        )
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)
        outcome = await loop.run_turn(sk, [_make_inbound(text="试试超时")])
    finally:
        await client.aclose()

    assert outcome.action_taken == "error"
    assert outcome.bubbles == []
    assert outcome.trace.error is not None
    assert "SSE idle timeout" in outcome.trace.error
    assert len(persisted_traces) == 1
    assert persisted_traces[0].error == outcome.trace.error
    assert sched.snapshot().active_fg == 0

    seen_events: list[dict[str, Any]] = []
    while not sub.empty():
        seen_events.append(sub.get_nowait())
    assert any(ev["type"] == "turn_completed" and ev["data"].get("error") for ev in seen_events)


@pytest.mark.asyncio
async def test_c1_media_lazy_local_path_and_zero_sqlite_b64_bloat(tmp_path: Path) -> None:
    unicode_dir = tmp_path / "中文路径测试图片"
    unicode_dir.mkdir(parents=True, exist_ok=True)
    disk_img = unicode_dir / "sample.png"
    raw_png = b"\x89PNG\r\n\x1a\nFAKEPNGDATA123"
    disk_img.write_bytes(raw_png)

    att_from_disk = MediaAttachment(
        media_id="hist_1",
        kind="image",
        mime_type="application/octet-stream",
        local_path=str(disk_img),
        data_b64=None,
    )
    url = att_from_disk.to_data_url()
    assert url is not None
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == raw_png

    cache_dir = tmp_path / "media_cache"
    cfg = _make_test_config(data_dir=tmp_path, media_cache_dir=cache_dir)
    store = InMemoryEventStore()
    tool_img_bytes = b"\x89PNG\r\n\x1a\nTOOLCOLLAGE999"
    tool_img_b64 = base64.b64encode(tool_img_bytes).decode("ascii")
    inbound_img_b64 = base64.b64encode(raw_png).decode("ascii")

    class ImageToolRegistry(_FakeToolRegistry):
        def __init__(self) -> None:
            super().__init__()
            self._specs.append(
                LLMToolSpec(name="show_emoji_list", description="emojis", parameters={"type": "object"}, read_only=True)
            )
            self.seen_inbound_local_path: str | None = None

        async def execute(self, call: LLMToolCall, ctx: ToolContext) -> ToolExecutionResult:
            if call.name == "show_emoji_list":
                if ctx.inbound_batch and ctx.inbound_batch[0].attachments:
                    self.seen_inbound_local_path = ctx.inbound_batch[0].attachments[0].local_path
                return ToolExecutionResult(
                    tool_call_id=call.id,
                    name=call.name,
                    output='{"count": 1}',
                    image_attachments=[
                        MediaAttachment(
                            media_id="collage_tool",
                            kind="image",
                            mime_type="image/png",
                            data_b64=tool_img_b64,
                        )
                    ],
                )
            return await super().execute(call, ctx)

    provider = _FakeProvider(
        [
            LLMResponse(
                reasoning_content="先看表情列表",
                tool_calls=[LLMToolCall(id="t1", name="show_emoji_list", arguments="{}")],
            ),
            LLMResponse(
                reasoning_content="看到了图和表情",
                tool_calls=[
                    LLMToolCall(
                        id="t2",
                        name="emit_reply",
                        arguments=json.dumps({"bubbles": [{"text": "两张图都看到啦~"}]}),
                    )
                ],
            ),
        ]
    )
    reg = ImageToolRegistry()
    loop = AgentLoop(cfg, provider, reg, event_store=store)  # type: ignore[arg-type]
    sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

    inbound_att = MediaAttachment(
        media_id="in_1",
        kind="image",
        mime_type="image/png",
        data_b64=inbound_img_b64,
    )
    outcome = await loop.run_turn(sk, [_make_inbound(msg_id="m_img", text="看看这张", attachments=[inbound_att])])
    assert outcome.action_taken == "emit_reply"
    assert reg.seen_inbound_local_path is not None
    assert Path(reg.seen_inbound_local_path).is_file()

    all_evs = store.list_events(sk)
    inbound_ev = next(e for e in all_evs if e.kind == "inbound_batch")
    stored_in_att = inbound_ev.payload["events"][0]["attachments"][0]
    assert stored_in_att["data_b64"] is None
    assert stored_in_att["local_path"] and Path(stored_in_att["local_path"]).is_file()

    tool_ev = next(e for e in all_evs if e.kind == "tool_result" and e.payload["name"] == "show_emoji_list")
    stored_tool_att = tool_ev.payload["image_attachments"][0]
    assert stored_tool_att["data_b64"] is None
    assert stored_tool_att["local_path"] and Path(stored_tool_att["local_path"]).is_file()

    round2_msgs = provider.calls[1]["messages"]
    round2_img_urls = [
        p["image_url"]["url"]
        for m in round2_msgs
        if isinstance(m.content, list)
        for p in m.content
        if p.get("type") == "image_url"
    ]
    assert len(round2_img_urls) == 2
    assert any(inbound_img_b64 in u for u in round2_img_urls)
    assert any(tool_img_b64 in u for u in round2_img_urls)


@pytest.mark.asyncio
async def test_a1_e1_g5fb_polish_fixes() -> None:
    """Verify A1 (shadow voice preview), E1 (all-bucket concurrency), G5-fb (newline bubble split)."""
    # E1: set_max_concurrency(3) with provider_key=None updates ALL buckets!
    sched = ProviderConcurrencyScheduler(max_concurrency=1, default_provider_key="chat")
    async with sched.acquire("foreground", provider_key="image_gen"):
        assert sched.snapshot("image_gen").max_concurrency == 1
    sched.set_max_concurrency(3)
    assert sched.snapshot("chat").max_concurrency == 3
    assert sched.snapshot("image_gen").max_concurrency == 3

    # A1: Shadow send_voice (voice_bytes=None) still produces readable dry-run voice preview bubble!
    class VoiceRegistry(_FakeToolRegistry):
        def __init__(self) -> None:
            super().__init__()
            self._specs.append(
                LLMToolSpec(name="send_voice", description="tts", parameters={"type": "object"}, is_terminal=True)
            )

        async def execute(self, call: LLMToolCall, ctx: ToolContext) -> ToolExecutionResult:
            if call.name == "send_voice":
                return ToolExecutionResult(
                    tool_call_id=call.id,
                    name="send_voice",
                    output='{"ok": true, "dry_run": true}',
                    is_terminal=True,
                    terminal_action="send_voice",
                    payload={"text": "晚安呀主人", "text_preview": "晚安呀主人", "voice_bytes": None, "dry_run": True},
                )
            return await super().execute(call, ctx)

    cfg = _make_test_config(outbound_enabled=False)
    sk = SessionKey(chat_type="private", chat_id=OWNER_QQ)
    loop_voice = AgentLoop(
        cfg,
        _FakeProvider(
            [LLMResponse(tool_calls=[LLMToolCall(id="v1", name="send_voice", arguments='{"text":"晚安呀主人"}')])]
        ),  # type: ignore[arg-type]
        VoiceRegistry(),  # type: ignore[arg-type]
    )
    out_voice = await loop_voice.run_turn(
        sk, [_make_inbound(chat_type="private", chat_id=OWNER_QQ, sender_id=OWNER_QQ, sender_role="owner", text="发条语音")]
    )
    assert out_voice.action_taken == "send_voice"
    assert len(out_voice.bubbles) == 1
    assert "语音预览" in out_voice.bubbles[0].text and "晚安呀主人" in out_voice.bubbles[0].text
    assert len(out_voice.trace.bubbles_emitted) == 1

    # G5-fb: plain-text fallback splits newlines into 1-3 concise bubbles (preserving code blocks).
    loop_fb = AgentLoop(
        cfg,
        _FakeProvider(
            [
                LLMResponse(content="哈哈这种手滑真是上天送的加餐\n不过两盒炸鸡确实有点多，明天当午饭吧~"),
                LLMResponse(content="```python\nprint(1)\nprint(2)\n```"),
            ]
        ),  # type: ignore[arg-type]
        _FakeToolRegistry(),  # type: ignore[arg-type]
    )
    out_fb1 = await loop_fb.run_turn(sk, [_make_inbound(chat_type="private", chat_id=OWNER_QQ, text="点了两盒炸鸡")])
    assert out_fb1.action_taken == "emit_reply_fallback"
    assert [b.text for b in out_fb1.bubbles] == [
        "哈哈这种手滑真是上天送的加餐",
        "不过两盒炸鸡确实有点多，明天当午饭吧~",
    ]
    out_fb2 = await loop_fb.run_turn(sk, [_make_inbound(chat_type="private", chat_id=OWNER_QQ, text="写段代码")])
    assert len(out_fb2.bubbles) == 1
    assert "```python" in out_fb2.bubbles[0].text


@pytest.mark.asyncio
async def test_provider_delta_reasoning_field_and_true_ttft() -> None:
    """OpenAI/vLLM servers emitting delta['reasoning'] must capture reasoning_content & true TTFT."""
    delta_events: list[tuple[str, str]] = []

    class DelayedSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":""}}]}\n\n'
            await asyncio.sleep(0.03)
            yield ('data: {"choices":[{"index":0,"delta":{"reasoning":"先想一想"}}]}\n\n').encode("utf-8")
            await asyncio.sleep(0.14)
            yield ('data: {"choices":[{"index":0,"delta":{"reasoning":"再作答"}}]}\n\n').encode("utf-8")
            yield (
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"emit_reply","arguments":"{\\"bubbles\\":[{\\"text\\":\\"收到~\\"}]}"}}]},"finish_reason":"tool_calls"}]}\n\n'
            ).encode("utf-8")
            yield b'data: {"choices":[],"usage":{"prompt_tokens":200,"completion_tokens":30,"prompt_tokens_details":{"cached_tokens":150},"completion_tokens_details":{"reasoning_tokens":20}}}\n\n'
            yield b"data: [DONE]\n\n"

    sched = ProviderConcurrencyScheduler(max_concurrency=2)
    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, stream=DelayedSSEStream(), headers={"Content-Type": "text/event-stream"})
        )
    )
    provider = DeepSeekProvider(ep, sched, http_client=client)
    try:
        async def _on_delta(kind: str, text: str) -> None:
            delta_events.append((kind, text))

        resp = await provider.chat(
            [LLMMessage(role="user", content="你好")],
            effort="low",
            on_delta=_on_delta,
        )
    finally:
        await client.aclose()

    assert resp.reasoning_content == "先想一想再作答"
    assert resp.tool_calls and resp.tool_calls[0].name == "emit_reply"
    assert resp.usage.cached_tokens == 150
    assert resp.usage.reasoning_tokens == 20
    # True TTFT reflects first delta['reasoning'] (~30ms), NOT the post-reasoning tool_calls (~170ms).
    assert resp.ttft_ms < resp.total_ms - 80.0
    assert delta_events == [("reasoning", "先想一想"), ("reasoning", "再作答")]


@pytest.mark.asyncio
async def test_provider_pre_header_cancellation_closes_socket_and_frees_slot() -> None:
    """Setting cancel_event while awaiting HTTP response headers must abort immediately & leak 0 sockets/slots."""
    request_arrived = asyncio.Event()

    async def handle_conn(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read(4096)
        request_arrived.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            pass
        finally:
            writer.close()

    srv = await asyncio.start_server(handle_conn, "127.0.0.1", 0)
    port = srv.sockets[0].getsockname()[1]

    sched = ProviderConcurrencyScheduler(max_concurrency=1)
    ep = ProviderEndpointConfig(
        name="Local-Mock",
        base_url=f"http://127.0.0.1:{port}/v1",
        model="deepseek-chat",
        timeout_s=60.0,
    )
    client = httpx.AsyncClient(trust_env=False)
    provider = DeepSeekProvider(ep, sched, http_client=client)
    cancel_ev = asyncio.Event()

    try:
        task = asyncio.create_task(
            provider.chat([LLMMessage(role="user", content="hello")], effort="low", cancel_event=cancel_ev)
        )
        await asyncio.wait_for(request_arrived.wait(), timeout=2.0)
        cancel_ev.set()
        with pytest.raises(StreamCancelledError):
            await asyncio.wait_for(task, timeout=2.0)
        assert sched.snapshot().active_fg == 0
        assert client._transport._pool.connections == []  # type: ignore[attr-defined]
    finally:
        await client.aclose()
        srv.close()
        await srv.wait_closed()


@pytest.mark.asyncio
async def test_provider_outer_task_cancel_not_swallowed_and_transient_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify transient pre-first-chunk retries, no post-chunk retry, and outer CancelledError propagation."""
    monkeypatch.setattr("fish_harness.llm.provider.random.uniform", lambda _a, _b: 0.02)

    attempts = 0
    seen_during_backoff = False
    sched = ProviderConcurrencyScheduler(max_concurrency=1)

    def handler_transient_recover(_req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(502, text="bad gateway")
        if attempts == 2:
            raise httpx.RemoteProtocolError("upstream closed idle keepalive")
        return httpx.Response(
            200,
            content=_sse_bytes([{"choices": [{"delta": {"content": "恢复成功"}, "finish_reason": "stop"}]}]),
            headers={"Content-Type": "text/event-stream"},
        )

    ep = ChatProviderConfig(name="Primary-DeepSeek", base_url="https://api.deepseek.com/v1", model="deepseek-chat")
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler_transient_recover))
    provider = DeepSeekProvider(ep, sched, http_client=client, max_transient_retries=2)
    try:
        task = asyncio.create_task(provider.chat([LLMMessage(role="user", content="hi")], effort="none"))
        await asyncio.sleep(0.01)
        async with sched.acquire("foreground"):
            seen_during_backoff = True
        resp = await task
    finally:
        await client.aclose()

    assert attempts == 3
    assert seen_during_backoff is True
    assert resp.content == "恢复成功"
    assert sched.snapshot().total_429s == 0
    assert sched.snapshot().active_fg == 0

    # Post-first-chunk transport error MUST NOT retry (would duplicate partial output).
    post_attempts = 0

    class MidDropStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            raise httpx.RemoteProtocolError("dropped mid-stream")

    def handler_mid_drop(_req: httpx.Request) -> httpx.Response:
        nonlocal post_attempts
        post_attempts += 1
        return httpx.Response(200, stream=MidDropStream(), headers={"Content-Type": "text/event-stream"})

    client_mid = httpx.AsyncClient(transport=httpx.MockTransport(handler_mid_drop))
    prov_mid = DeepSeekProvider(ep, sched, http_client=client_mid, max_transient_retries=2)
    try:
        with pytest.raises(LLMProviderError, match="HTTP transport error"):
            await prov_mid.chat([LLMMessage(role="user", content="hi")], effort="none")
    finally:
        await client_mid.aclose()
    assert post_attempts == 1

    # Outer task.cancel() while waiting with cancel_event must propagate CancelledError cleanly.
    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(5.0)
            yield b"data: [DONE]\n\n"

    client_slow = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, stream=SlowStream(), headers={"Content-Type": "text/event-stream"})
        )
    )
    prov_slow = DeepSeekProvider(ep, sched, http_client=client_slow)
    try:
        cancel_ev = asyncio.Event()
        outer_task = asyncio.create_task(
            prov_slow.chat([LLMMessage(role="user", content="hi")], effort="none", cancel_event=cancel_ev)
        )
        await asyncio.sleep(0.03)
        outer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(outer_task, timeout=2.0)
        assert sched.snapshot().active_fg == 0
    finally:
        await client_slow.aclose()


@pytest.mark.asyncio
async def test_embeddings_wraps_transport_json_errors_and_config_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OpenAIEmbeddingClient wraps httpx/JSON errors as LLMProviderError & TOML timeout overrides work."""
    monkeypatch.setattr("fish_harness.llm.embeddings.random.uniform", lambda _a, _b: 0.01)
    sched = ProviderConcurrencyScheduler(max_concurrency=1)
    ep = EmbeddingProviderConfig(enabled=True, name="Embedding", base_url="https://api.openai.com/v1", model="text-embedding-3-small")

    # 1. Invalid JSON -> LLMProviderError
    client_bad_json = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="<html>not json</html>"))
    )
    emb_json = OpenAIEmbeddingClient(ep, sched, http_client=client_bad_json)
    try:
        with pytest.raises(LLMProviderError, match="invalid JSON"):
            await emb_json.embed_one("hello")
    finally:
        await client_bad_json.aclose()

    # 2. ReadTimeout -> LLMProviderError (not raw httpx.ReadTimeout)
    def raise_timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    client_to = httpx.AsyncClient(transport=httpx.MockTransport(raise_timeout))
    emb_to = OpenAIEmbeddingClient(ep, sched, http_client=client_to)
    try:
        with pytest.raises(LLMProviderError, match="Embedding HTTP timeout"):
            await emb_to.embed_one("hello")
    finally:
        await client_to.aclose()

    # 3. TOML config overrides & to_safe_dict expose aligned timeouts + recent_image_turns_keep
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        "\n".join(
            [
                "[chat]",
                "first_chunk_timeout_s = 210.0",
                "high_effort_first_chunk_timeout_s = 270.0",
                "total_timeout_s = 420.0",
                "[engine]",
                "recent_image_turns_keep = 4",
            ]
        ),
        encoding="utf-8",
    )
    loaded = HarnessConfig.load(cfg_path)
    assert loaded.llm_first_chunk_timeout_s == 210.0
    assert loaded.llm_high_effort_first_chunk_timeout_s == 270.0
    assert loaded.llm_total_timeout_s == 420.0
    assert loaded.recent_image_turns_keep == 4
    safe = loaded.to_safe_dict()
    assert safe["providers"]["chat"]["first_chunk_timeout_s"] == 210.0
    assert safe["providers"]["chat"]["high_effort_first_chunk_timeout_s"] == 270.0
    assert safe["providers"]["chat"]["total_timeout_s"] == 420.0
    assert safe["engine"]["recent_image_turns_keep"] == 4


def test_cli_headless_rotating_logging_single_fd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """cli._configure_logging under headless pythonw uses one RotatingFileHandler and clamps noisy loggers."""
    import logging
    import logging.handlers
    import sys

    import fish_harness.cli as cli_mod

    log_path = tmp_path / "harness-live.log"
    root_logger = logging.getLogger()
    orig_handlers = list(root_logger.handlers)
    orig_level = root_logger.level
    orig_stdout = sys.stdout
    orig_stderr = sys.stderr
    orig_excepthook = sys.excepthook

    try:
        monkeypatch.setattr(sys, "stdout", None)
        monkeypatch.setattr(sys, "stderr", None)
        cli_mod._configure_logging("INFO", log_file=str(log_path))

        assert sys.stdout is not None and sys.stderr is not None
        assert sys.stdout is sys.stderr
        rotating_handlers = [
            h for h in root_logger.handlers if isinstance(h, logging.handlers.RotatingFileHandler)
        ]
        assert len(rotating_handlers) == 1
        assert rotating_handlers[0].maxBytes == 10 * 1024 * 1024
        assert rotating_handlers[0].backupCount == 5

        assert logging.getLogger("httpx").level == logging.WARNING
        assert logging.getLogger("httpcore").level == logging.WARNING
        assert logging.getLogger("mcp.client.streamable_http").level == logging.WARNING

        logging.getLogger("fish_harness.llm.provider").info("provider ok")
        logging.getLogger("mcp.client.streamable_http").info("noisy mcp ignored")
        print("stdout proxy line")

        for h in root_logger.handlers:
            h.flush()
    finally:
        for h in list(root_logger.handlers):
            if h not in orig_handlers:
                root_logger.removeHandler(h)
                h.close()
        root_logger.handlers[:] = orig_handlers
        root_logger.setLevel(orig_level)
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        sys.excepthook = orig_excepthook

    content = log_path.read_text(encoding="utf-8")
    assert "provider ok" in content
    assert "stdout proxy line" in content
    assert "noisy mcp ignored" not in content

"""Unit tests for shared-origin scheduler buckets, TLS SNI pinning, image_gen options, and keyless Exa MCP."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import SecretStr

from fish_harness.app import FishHarnessApp
from fish_harness.config import (
    ChatProviderConfig,
    EmbeddingProviderConfig,
    HarnessConfig,
    ImageGenProviderConfig,
    WebSearchConfig,
)
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.store.memory import MemoryEngine
from fish_harness.store.tool_results import ToolResultStore
from fish_harness.tools import (
    ImageGenerationError,
    build_default_tool_registry,
    generate_openai_compatible_image,
    parse_exa_mcp_text,
    search_exa_mcp,
)
from fish_harness.tools.builtin_web import _build_pinned_request
from fish_harness.types import InboundEvent, LLMToolCall, SessionKey, ToolContext


def _tiny_png_bytes() -> bytes:
    img = Image.new("RGB", (8, 8), color=(30, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_shared_origin_scheduler_bucket_key_and_secret_safety(tmp_path: Path) -> None:
    shared_key = "TEST_SHARED_RELAY_KEY_001"
    other_key = "TEST_OTHER_RELAY_KEY_002"

    cfg = HarnessConfig(
        data_dir=tmp_path / "data",
        outbound_enabled=True,
        chat=ChatProviderConfig(
            name="SharedRelay",
            base_url="https://relay.example.com/v1",
            api_key=SecretStr(shared_key),
            model="demo-chat",
            max_concurrency=3,
        ),
        embedding=EmbeddingProviderConfig(
            enabled=True,
            base_url="https://relay.example.com:443/v1/",
            api_key=SecretStr(shared_key),
            model="demo-embed",
            dimension=1024,
            batch_size=24,
        ),
        image_gen=ImageGenProviderConfig(
            enabled=True,
            base_url="https://relay.example.com",
            endpoint_path="/nonstandard/t2i/demo-image",
            api_key=SecretStr(shared_key),
            model="demo-image",
            response_format="url",
            max_prompt_chars=856,
        ),
    )

    chat_bucket = cfg.chat_scheduler_key
    emb_bucket = cfg.embedding_scheduler_key
    img_bucket = cfg.image_gen_scheduler_key

    assert chat_bucket == emb_bucket == img_bucket
    assert chat_bucket.startswith("origin:https://relay.example.com#")
    assert shared_key not in chat_bucket

    # Full URL endpoint_path on the same origin with default port still shares the same bucket.
    full_url_img = ImageGenProviderConfig(
        enabled=True,
        base_url="https://ignored.example.net/v1",
        endpoint_path="https://relay.example.com:443/custom/t2i",
        api_key=SecretStr(shared_key),
    )
    assert full_url_img.scheduler_bucket_key() == chat_bucket

    # Different API key or different origin must NOT collide.
    diff_key_ep = EmbeddingProviderConfig(
        enabled=True,
        base_url="https://relay.example.com/v1",
        api_key=SecretStr(other_key),
    )
    diff_host_ep = EmbeddingProviderConfig(
        enabled=True,
        base_url="https://other.example.com/v1",
        api_key=SecretStr(shared_key),
    )
    assert diff_key_ep.scheduler_bucket_key("embedding") != chat_bucket
    assert diff_host_ep.scheduler_bucket_key("embedding") != chat_bucket

    # Blank key falls back cleanly to fallback label.
    no_key_ep = EmbeddingProviderConfig(enabled=False, base_url="https://relay.example.com/v1")
    assert no_key_ep.scheduler_bucket_key("embedding") == "embedding"

    # FishHarnessApp wires identical bucket keys + embedding.batch_size.
    app = FishHarnessApp(cfg, enable_onebot=False, enable_sleep_time=False)
    try:
        assert app.scheduler.default_provider_key == chat_bucket
        assert app.provider.provider_key == chat_bucket
        assert app.embedding_client is not None
        assert app.embedding_client.provider_key == chat_bucket
        assert app.embedding_client.batch_size == 24
        assert len(app.scheduler.all_snapshots()) == 1
    finally:
        asyncio.run(app.stop())


@pytest.mark.asyncio
async def test_shared_origin_bucket_enforces_single_concurrency_pool(tmp_path: Path) -> None:
    shared_key = "TEST_POOL_KEY_001"
    cfg = HarnessConfig(
        data_dir=tmp_path / "data",
        outbound_enabled=True,
        chat=ChatProviderConfig(
            name="SharedPool",
            base_url="https://pool.example.com/v1",
            api_key=SecretStr(shared_key),
            max_concurrency=2,
        ),
        embedding=EmbeddingProviderConfig(
            enabled=True,
            base_url="https://pool.example.com/v1",
            api_key=SecretStr(shared_key),
        ),
        image_gen=ImageGenProviderConfig(
            enabled=True,
            base_url="https://pool.example.com",
            endpoint_path="/custom/image",
            api_key=SecretStr(shared_key),
        ),
    )
    app = FishHarnessApp(cfg, enable_onebot=False, enable_sleep_time=False)
    try:
        # Holding 2 slots across chat + image_gen fills the shared 2-slot bucket so a 3rd waiter blocks.
        entered_third = asyncio.Event()
        release = asyncio.Event()

        async def _third_caller() -> None:
            async with app.scheduler.acquire("foreground", provider_key=cfg.embedding_scheduler_key):
                entered_third.set()

        async with app.scheduler.acquire("foreground", provider_key=cfg.chat_scheduler_key):
            async with app.scheduler.acquire("foreground", provider_key=cfg.image_gen_scheduler_key):
                t3 = asyncio.create_task(_third_caller())
                await asyncio.sleep(0.05)
                assert not entered_third.is_set()
                assert app.scheduler.snapshot().active_fg == 2
                assert app.scheduler.snapshot().queued_fg == 1
            await asyncio.wait_for(entered_third.wait(), timeout=1.0)
            await t3
        release.set()
    finally:
        await app.stop()


def test_build_pinned_request_uses_str_sni_hostname() -> None:
    pinned_url, headers, extensions = _build_pinned_request(
        "https://cdn.example.com/images/signed.png?sig=abc",
        "93.184.216.34",
    )
    assert pinned_url == "https://93.184.216.34/images/signed.png?sig=abc"
    assert headers == {"Host": "cdn.example.com"}
    assert "sni_hostname" in extensions
    assert isinstance(extensions["sni_hostname"], str)
    assert extensions["sni_hostname"] == "cdn.example.com"

    # HTTP leaves sni_hostname unset; IPv6 literal is bracketed.
    http_url, http_headers, http_ext = _build_pinned_request("http://plain.example.com/a", "2001:db8::1")
    assert http_url == "http://[2001:db8::1]/a"
    assert http_headers == {"Host": "plain.example.com"}
    assert http_ext == {}


@pytest.mark.asyncio
async def test_image_gen_optional_response_format_and_max_prompt_chars(tmp_path: Path) -> None:
    png_b64 = base64.b64encode(_tiny_png_bytes()).decode("ascii")
    seen_payloads: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        seen_payloads.append(body)
        return httpx.Response(200, json={"data": [{"b64_json": png_b64}]})

    transport = httpx.MockTransport(handler)

    # Default response_format="" omits response_format field (OpenAI gpt-image-1 compatible).
    out1 = await generate_openai_compatible_image(
        "a cozy cat",
        api_key="TEST_IMG_KEY_001",
        transport=transport,
    )
    assert out1.startswith(b"\x89PNG")
    assert "response_format" not in seen_payloads[-1]

    # Explicit response_format="url" includes it in payload.
    out2 = await generate_openai_compatible_image(
        "a cozy cat",
        api_key="TEST_IMG_KEY_001",
        response_format="url",
        max_prompt_chars=856,
        transport=transport,
    )
    assert out2.startswith(b"\x89PNG")
    assert seen_payloads[-1]["response_format"] == "url"

    # Prompt exceeding max_prompt_chars is rejected cleanly.
    with pytest.raises(ImageGenerationError, match="invalid_prompt"):
        await generate_openai_compatible_image(
            "x" * 857,
            api_key="TEST_IMG_KEY_001",
            max_prompt_chars=856,
            transport=transport,
        )

    # Tool handler also honors config.image_gen.max_prompt_chars and emit_reply schema maxItems == 12.
    cfg = HarnessConfig(
        data_dir=tmp_path / "data",
        image_gen=ImageGenProviderConfig(
            enabled=True,
            response_format="url",
            max_prompt_chars=50,
        ),
    )
    cfg.ensure_runtime_dirs()
    assert cfg.image_gen.to_safe_dict()["response_format"] == "url"
    assert cfg.image_gen.to_safe_dict()["max_prompt_chars"] == 50

    db = HarnessDB(cfg.db_path)
    try:
        reg = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=MemoryEngine(db),
            emoji_store=EmojiStore(db, cfg.emoji_dir),
            tool_result_store=ToolResultStore(db),
            freeze=True,
        )
        emit_spec = reg.get("emit_reply").spec
        assert emit_spec.parameters["properties"]["bubbles"]["maxItems"] == 12

        ctx = ToolContext(
            session_key=SessionKey(chat_type="private", chat_id=cfg.owner_qq),
            turn_id="t1",
            bot_qq=cfg.bot_qq,
            owner_qq=cfg.owner_qq,
            inbound_batch=[
                InboundEvent(
                    event_id="ev1",
                    msg_id="m1",
                    timestamp=1700000000.0,
                    session_key=SessionKey(chat_type="private", chat_id=cfg.owner_qq),
                    sender_id=cfg.owner_qq,
                    sender_role="owner",
                    text="帮我画一只猫",
                    mentions_bot=True,
                )
            ],
        )
        res = await reg.execute(
            LLMToolCall(id="tc_img_1", name="generate_image", arguments=json.dumps({"prompt": "画" * 51})),
            ctx,
        )
        assert res.is_error
        assert json.loads(res.output)["error"] == "invalid_prompt"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_keyless_exa_mcp_parsing_ssrf_and_auto_registration(tmp_path: Path) -> None:
    sample_text = (
        "Title: Python 3.13 Release\n"
        "URL: https://www.python.org/downloads/release/python-3130/\n"
        "Published: N/A\n"
        "Author: N/A\n"
        "Highlights:\n"
        "Release date: Oct. 7, 2024.\n"
        "\n---\n\n"
        "Title: Internal Admin\n"
        "URL: http://127.0.0.1/admin\n"
        "Published: 2026-01-01\n"
        "Highlights:\n"
        "Should be dropped by SSRF check.\n"
        "\n---\n\n"
        "Title: What's New in Python 3.13\n"
        "URL: https://docs.python.org/3/whatsnew/3.13.html\n"
        "Published: 2026-12-15T00:00:00.000Z\n"
        "Author: Python Docs\n"
        "Highlights:\n"
        "New interactive interpreter and free-threaded mode."
    )

    parsed = parse_exa_mcp_text(sample_text)
    assert len(parsed) == 3
    assert parsed[0]["published_at"] is None
    assert parsed[2]["published_at"] == "2026-12-15T00:00:00.000Z"

    sse_body = "event: message\ndata: " + json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {"content": [{"type": "text", "text": sample_text}]},
        }
    ) + "\n\n"

    def sse_handler(req: httpx.Request) -> httpx.Response:
        assert "authorization" not in {k.lower() for k in req.headers.keys()}
        assert "x-api-key" not in {k.lower() for k in req.headers.keys()}
        body = json.loads(req.content.decode("utf-8"))
        assert body["method"] == "tools/call"
        assert body["params"]["name"] == "web_search_exa"
        assert body["params"]["arguments"]["query"] == "Python 3.13"
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    rows = await search_exa_mcp("Python 3.13", 5, transport=httpx.MockTransport(sse_handler))
    # 127.0.0.1 hit MUST be stripped by validate_public_url!
    assert len(rows) == 2
    assert rows[0]["url"] == "https://www.python.org/downloads/release/python-3130/"
    assert "Oct. 7, 2024" in rows[0]["snippet"]
    assert rows[1]["url"] == "https://docs.python.org/3/whatsnew/3.13.html"

    # Also handles direct JSON response cleanly.
    json_rpc_resp = {
        "jsonrpc": "2.0",
        "id": 1,
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(
                        {
                            "results": [
                                {
                                    "title": "JSON Result",
                                    "url": "https://example.org/json",
                                    "highlights": ["Direct JSON payload works"],
                                }
                            ]
                        }
                    ),
                }
            ]
        },
    }
    json_rows = await search_exa_mcp(
        "json test",
        3,
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=json_rpc_resp)),
    )
    assert len(json_rows) == 1
    assert json_rows[0]["url"] == "https://example.org/json"

    # Verify default registration with NO API keys registers keyless `exa` ahead of `duckduckgo`.
    cfg = HarnessConfig(data_dir=tmp_path / "data_ws", web_search=WebSearchConfig(enabled=True, provider="auto"))
    cfg.ensure_runtime_dirs()
    db = HarnessDB(cfg.db_path)
    try:
        called: list[str] = []

        async def fake_exa_mcp(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
            called.append("exa_mcp")
            return [{"title": "Live Exa MCP", "url": "https://example.org/mcp", "snippet": f"Hit for {query}"}]

        monkeypatch_orig = __import__("fish_harness.tools.builtin_web", fromlist=["search_exa_mcp"])
        saved = monkeypatch_orig.search_exa_mcp
        monkeypatch_orig.search_exa_mcp = fake_exa_mcp
        try:
            reg = build_default_tool_registry(
                config=cfg,
                db=db,
                memory_engine=MemoryEngine(db),
                emoji_store=EmojiStore(db, cfg.emoji_dir),
                tool_result_store=ToolResultStore(db),
                freeze=True,
            )
            ctx = ToolContext(
                session_key=SessionKey(chat_type="private", chat_id=cfg.owner_qq),
                turn_id="t_ws",
                bot_qq=cfg.bot_qq,
                owner_qq=cfg.owner_qq,
            )
            res = await reg.execute(
                LLMToolCall(id="tc_ws_1", name="web_search", arguments=json.dumps({"query": "fish harness"})),
                ctx,
            )
            assert not res.is_error
            payload = json.loads(res.output)
            assert payload["ok"] is True
            assert payload["engine"] == "exa"
            assert called == ["exa_mcp"]
        finally:
            monkeypatch_orig.search_exa_mcp = saved
    finally:
        db.close()

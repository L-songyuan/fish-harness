"""Offline regressions for incomplete streams, preemption and terminal tool batches."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from fish_harness.config import ChatProviderConfig, HarnessConfig
from fish_harness.engine.loop import AgentLoop
from fish_harness.llm.provider import DeepSeekProvider, LLMProviderError, RateLimitError
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.tools import ToolRegistry, register_action_tools
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMToolCall,
    LLMToolSpec,
    SessionKey,
    ToolContext,
    ToolExecutionResult,
)


def _event(delta: dict[str, Any], finish: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}) + "\n\n"


def _provider(client: httpx.AsyncClient) -> DeepSeekProvider:
    ep = ChatProviderConfig(name="test", base_url="https://example.invalid", model="test", api_key_env="")
    return DeepSeekProvider(ep, ProviderConcurrencyScheduler(1), http_client=client)


_DONE = "data: [DONE]\n\n"
_REPLY = {
    "index": 0,
    "id": "c1",
    "type": "function",
    "function": {"name": "emit_reply", "arguments": '{"bubbles":[{"text":"hello"}]}'},
}
_TOOL = {"tool_calls": [_REPLY]}


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (_event(_TOOL, "tool_calls") + _DONE, "emit_reply"),
        (_event(_TOOL), "error"),
        (_event({"content": "partial"}), "error"),
        (
            _event({"tool_calls": [dict(_REPLY, function={"name": "emit_reply", "arguments": '{"bubbles":'})]})
            + _event({"tool_calls": [{"index": 0, "function": {"arguments": '[{"text":"好哒"}]'}}]}, "tool_calls")
            + _DONE,
            "error",
        ),
        (_event(_TOOL, "length") + _DONE, "error"),
        (_event(_TOOL, "content_filter") + _DONE, "error"),
        (_event(_TOOL) + 'data: {"broken":\n\n' + _event({}, "tool_calls") + _DONE, "error"),
    ],
)
async def test_agent_loop_only_dispatches_complete_streams(tmp_path: Path, body: str, expected: str) -> None:
    config = HarnessConfig(
        data_dir=tmp_path,
        bot_qq="100001",
        owner_qq="200001",
        outbound_enabled=False,
    )
    registry = ToolRegistry()
    register_action_tools(registry, config=config)
    session = SessionKey(chat_type="private", chat_id="200001")
    incoming = InboundEvent(
        event_id="e1",
        msg_id="m1",
        timestamp=time.time(),
        session_key=session,
        sender_id="200001",
        sender_role="owner",
        text="hello",
    )
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(200, text=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = _provider(client)
        loop = AgentLoop(config, provider, registry.freeze())
        result = await loop.run_turn(session, [incoming], dry_run=True)
        assert result.action_taken == expected and result.inbound_committed
        assert attempts == 1 and provider.scheduler.snapshot().active_fg == 0
        if expected == "error":
            assert not result.bubbles and not result.trace.tool_calls_log
            assert "LLMProviderError" in result.trace.error
        else:
            assert [bubble.text for bubble in result.bubbles] == ["hello"]


@pytest.mark.parametrize("terminator", [_DONE, _event({}, "tool_calls"), _event({}, "stop") + _DONE])
async def test_gateways_with_either_end_marker_keep_reasoning_and_usage(terminator: str) -> None:
    body = (
        ': ping\n\ndata: {"choices":[\ndata: {"delta":{"reasoning_content":"  a "}}]}\n\n'
        + _event({"reasoning": "b "})
        + _event(_TOOL)
        + 'data: {"choices":[],"usage":{"prompt_tokens":42}}\n\n'
        + terminator
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body))) as client:
        response = await _provider(client).chat([LLMMessage(role="user", content="test")])
    assert response.reasoning_content == "  a b "
    assert response.usage.prompt_tokens == 42
    assert response.tool_calls[0].arguments == _REPLY["function"]["arguments"]


@pytest.mark.parametrize(
    "body",
    [
        _DONE,
        _event({}, "tool_calls"),
        _event({"tool_calls": [_REPLY, dict(_REPLY, index=1)]}, "tool_calls"),
        _event({"tool_calls": [_REPLY, {"index": 1, "id": "c2"}]}, "tool_calls"),
        _event({"tool_calls": [dict(_REPLY, index="bad")]}),
        _event(
            {
                "tool_calls": [
                    _REPLY,
                    {"index": 1, "id": "c2", "function": {"name": "write", "arguments": '{"private marker":'}},
                ]
            },
            "tool_calls",
        ),
        _event({"tool_calls": [dict(_REPLY, function={"name": "write", "arguments": "[]"})]}),
        _event({"content": "done"}, "stop") + _event(_TOOL),
        _event(_TOOL) + 'data: {"error":{"message":"private marker"}}\n\n',
        _event(_TOOL) + 'data: ["private marker"]\n\n',
    ],
)
async def test_invalid_streams_report_safe_provider_errors(body: str) -> None:
    transport = httpx.MockTransport(lambda _: httpx.Response(200, text=body + _DONE))
    async with httpx.AsyncClient(transport=transport) as client:
        with pytest.raises(LLMProviderError) as exc:
            await _provider(client).chat([LLMMessage(role="user", content="test")])
        assert "private marker" not in str(exc.value)


@pytest.mark.parametrize("lane", ["foreground", "background"])
@pytest.mark.parametrize("race_grant", [False, True])
async def test_pending_request_preempted_even_during_grant(lane: str, race_grant: bool) -> None:
    sched = ProviderConcurrencyScheduler(1)
    cancel = asyncio.Event()

    async def forbidden() -> None:
        pytest.fail("Cancelled waiter entered the provider")

    async with sched.acquire():
        task = asyncio.create_task(sched.run_with_retry(forbidden, lane=lane, cancel_event=cancel))
        await asyncio.sleep(0)
        assert sched.snapshot().queued_fg + sched.snapshot().queued_bg == 1
        cancel.set()
        if not race_grant:
            done, _ = await asyncio.wait({task}, timeout=1)
            assert task in done
            assert sched.snapshot().queued_fg == sched.snapshot().queued_bg == 0

    with pytest.raises(asyncio.CancelledError):
        await task
    snap = sched.snapshot()
    assert snap.active_fg == snap.active_bg == snap.queued_fg == snap.queued_bg == 0


@pytest.mark.parametrize("max_retries", [0, 1])
async def test_queued_peer_honors_new_cooldown_even_on_exhaustion(max_retries: int) -> None:
    sched = ProviderConcurrencyScheduler(1)
    release = asyncio.Event()
    attempts = 0

    async def limited() -> None:
        nonlocal attempts
        attempts += 1
        await release.wait()
        if attempts == 1:
            raise RateLimitError(retry_after=0.05)

    async def peer() -> float:
        return sched.snapshot().cooldown_remaining_s

    first = asyncio.create_task(sched.run_with_retry(limited, max_retries=max_retries))
    second = asyncio.create_task(sched.run_with_retry(peer, cancel_event=asyncio.Event()))
    await asyncio.sleep(0)
    assert sched.snapshot().queued_fg == 1
    release.set()
    first_result, remaining = await asyncio.gather(first, second, return_exceptions=True)
    assert isinstance(first_result, RateLimitError) if not max_retries else first_result is None
    assert remaining == 0 and attempts == 1 + max_retries
    assert sched.snapshot().active_fg == 0 and sched.snapshot().total_429s == 1


async def test_terminal_batch_keeps_paired_results_without_running_discarded_writes(tmp_path: Path) -> None:
    config = HarnessConfig(data_dir=tmp_path, bot_qq="100001", owner_qq="200001", outbound_enabled=False)
    registry = ToolRegistry()
    register_action_tools(registry, config=config)
    writes = []

    def write(args: dict, ctx: ToolContext) -> ToolExecutionResult:
        writes.append(args["tag"])
        return ToolExecutionResult(tool_call_id="", name="write", output="ok")

    registry.register(LLMToolSpec(name="write", parameters={"type": "object"}, description="write"), write)
    ctx = ToolContext(session_key="private:200001", turn_id="t", bot_qq="100001", owner_qq="200001")
    calls = [
        LLMToolCall(id="c0", name="emit_reply", arguments="{}"),  # invalid, no terminal result
        LLMToolCall(id="c1", name="write", arguments='{"tag":"before"}'),
        LLMToolCall(id="c2", name="stay_silent", arguments='{"reason":"done"}'),
        LLMToolCall(id="c3", name="emit_reply", arguments=_REPLY["function"]["arguments"]),
        LLMToolCall(id="c4", name="write", arguments='{"tag":"after"}'),
    ]
    results = await registry.freeze().execute_batch(calls, ctx)
    assert writes == ["before"]
    assert [result.tool_call_id for result in results] == [call.id for call in calls]
    assert results[0].is_error and results[2].terminal_action == "stay_silent"
    for result in results[3:]:
        assert result.is_error and not result.is_terminal
        assert json.loads(result.output)["error"] == "skipped_after_terminal"


@pytest.mark.parametrize("first_read_only", [True, False])
async def test_withdrawal_allows_inflight_handler_to_finish_but_no_next_write(first_read_only: bool) -> None:
    registry = ToolRegistry()
    started, withdrawn = asyncio.Event(), asyncio.Event()
    log = []

    async def first(args: dict, ctx: ToolContext) -> ToolExecutionResult:
        started.set()
        await withdrawn.wait()
        log.append("finished")
        return ToolExecutionResult(tool_call_id="", name="first", output="done")

    def write(args: dict, ctx: ToolContext) -> ToolExecutionResult:
        log.append("wrote")
        return ToolExecutionResult(tool_call_id="", name="write", output="done")

    registry.register(LLMToolSpec(name="first", description="first", parameters={}, read_only=first_read_only), first)
    registry.register(LLMToolSpec(name="write", description="write", parameters={}), write)
    ctx = ToolContext(
        session_key="private:200001",
        turn_id="t",
        bot_qq="100001",
        owner_qq="200001",
        extra={"cancel_event": withdrawn},
    )
    calls = [LLMToolCall(id="c1", name="first"), LLMToolCall(id="c2", name="write")]
    batch = asyncio.create_task(registry.freeze().execute_batch(calls, ctx))
    await asyncio.wait_for(started.wait(), timeout=1)
    withdrawn.set()
    with pytest.raises(asyncio.CancelledError):
        await batch
    with pytest.raises(asyncio.CancelledError):
        await registry.execute(calls[1], ctx)
    assert log == ["finished"]

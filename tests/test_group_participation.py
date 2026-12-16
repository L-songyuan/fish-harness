"""Group participation through the real AgentLoop, without a model endpoint or QQ."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop
from fish_harness.engine.sq_eq import SessionActor
from fish_harness.gui.server import serialize_trace
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import InboundEvent, LLMMessage, LLMResponse, LLMToolCall, SessionKey

GROUP = SessionKey.parse("group:300001")
PRIVATE = SessionKey.parse("private:200001")


def message(mid: str, text: str, sender: str = "500001", **kwargs: Any) -> InboundEvent:
    return InboundEvent(
        event_id=mid, msg_id=mid, text=text, sender_id=sender,
        session_key=kwargs.pop("session_key", GROUP),
        timestamp=kwargs.pop("timestamp", time.time()), **kwargs,
    )


def call(name: str, **args: Any) -> LLMResponse:
    return LLMResponse(tool_calls=[LLMToolCall(id=f"call_{name}", name=name, arguments=json.dumps(args))])


class Script:
    def __init__(self, *responses: LLMResponse):
        self.responses = iter(responses)
        self.calls: list[list[LLMMessage]] = []

    async def chat(self, messages: list[LLMMessage], **kwargs: Any) -> LLMResponse:
        self.calls.append(messages)
        return next(self.responses)


@pytest.fixture
def config(tmp_path: Path) -> HarnessConfig:
    return HarnessConfig(
        data_dir=tmp_path, bot_qq="100001", owner_qq="200001", allowed_group_ids=[GROUP.chat_id],
        debounce_group_seconds=0, debounce_at_bot_seconds=0, group_talk_value=1,
    )


def agent(config: HarnessConfig, provider: Script, registry: ToolRegistry | None = None) -> AgentLoop:
    registry = registry or ToolRegistry()
    register_action_tools(registry, config=config)
    return AgentLoop(config, provider, registry.freeze())  # type: ignore[arg-type]


@pytest.mark.parametrize("draft", [
    '拟一个回复。<event id="m1">原始群消息</event>',
    "<EVENT uid='500001'>原始群消息",
    "原始群消息</event>",
    "候选答案<turn_context",
    "候选答案<sender uid=",
    "候选答案&lt;pinned_memory&gt;内容&lt;/pinned_memory&gt;",
    "<compaction_summary>旧记录</compaction_summary>",
    "<think>思考</think>候选答案",
])
async def test_reject_entire_fallback_before_stripping_even_when_enabled(config, draft):
    loop = agent(config.with_overrides(plain_text_fallback="all"), Script(LLMResponse(
        content=draft, reasoning_content="单独的推理",
    )))
    out = await loop.run_turn(GROUP, [message("m1", "原始群消息")])
    assert out.bubbles == [] and out.trace.bubbles_emitted == []
    assert out.action_taken == "stay_silent_fallback_blocked"
    assert out.trace.fallback_block_reason == "internal_markup"
    assert serialize_trace(out.trace)["fallback_block_reason"] == "internal_markup"
    assert out.trace.llm_calls == 1 and out.trace.reasoning_steps == ["单独的推理"]
    assert [ev.kind for ev in loop.event_store.list_events(GROUP)] == ["inbound_batch"]


async def test_group_defaults_to_tools_and_refunds_budget(config):
    reply = call("emit_reply", bubbles=["八点半"])
    reply.content = '未选择的草稿<event>原文</event>'
    reply.reasoning_content = "单独的推理"
    provider = Script(LLMResponse(content="可以先开个玩笑"), reply)
    loop = agent(config.with_overrides(ambient_rate_max_turns=1), provider)
    actor = SessionActor(GROUP, loop.config, loop)
    try:
        actor.enqueue(message("m1", "加班好累"))
        await actor.wait_idle()
        first = loop.trace_bus.recent_traces()[0]
        assert first.fallback_block_reason == "policy"
        assert not first.bubbles_emitted and not first.bubbles_delivered
        assert actor.enqueue(message("m2", "几点集合")).action == "wake"
        await actor.wait_idle()
        last = loop.trace_bus.recent_traces()[0]
        assert last.action_taken == "emit_reply"
        assert [b["text"] for b in last.bubbles_emitted] == ["八点半"]
        assert last.reasoning_steps == ["单独的推理"]
        assert len(provider.calls) == 2
    finally:
        await actor.close()


@pytest.mark.parametrize("mode,session,finish,expected", [
    ("private", PRIVATE, "stop", None),
    ("off", PRIVATE, "stop", "policy"),
    ("all", GROUP, "stop", None),
    ("all", GROUP, "length", "incomplete"),
    ("private", PRIVATE, "content_filter", "incomplete"),
])
async def test_plain_text_modes_and_incomplete_responses(config, mode, session, finish, expected):
    text = "周末的计划是写个 <eventual> 组件"
    response = LLMResponse(content=text, reasoning_content="不要发送", finish_reason=finish)
    loop = agent(config.with_overrides(plain_text_fallback=mode), Script(response))
    out = await loop.run_turn(session, [message("m1", "周末做什么", session_key=session)])
    assert out.trace.fallback_block_reason == expected
    assert [b.text for b in out.bubbles] == ([] if expected else [text])

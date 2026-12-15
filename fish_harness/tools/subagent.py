"""Isolated high/max-effort research subagent tool (`spawn_subagent`).

Runs a fresh LLM loop restricted strictly to read-only tools
(`web_search`, `web_fetch`, `memory_search`, `read_tool_result`, `person_profile_get`)
so deep multi-step verification never pollutes the main session's KV cache.
"""

from __future__ import annotations

import json
from typing import Any, Protocol, Sequence

from fish_harness.config import HarnessConfig
from fish_harness.types import (
    LLMMessage,
    LLMResponse,
    LLMToolSpec,
    PriorityLane,
    ReasoningEffort,
    ToolContext,
    ToolExecutionResult,
)

from .registry import ToolRegistry


SUBAGENT_ALLOWED_TOOLS = frozenset(
    {
        "web_search",
        "web_fetch",
        "memory_search",
        "read_tool_result",
        "person_profile_get",
    }
)

SUBAGENT_SYSTEM_PROMPT = (
    "你是一个独立运行的深度检索与核查子代理（只读模式）。\n"
    "要求：\n"
    "1. 根据任务灵活并行调用只读工具（web_search / web_fetch / memory_search / read_tool_result / person_profile_get）交叉核实事实。\n"
    "2. 严禁编造未查证的信息或来源；若信息冲突或查不到，明确说明差距。\n"
    "3. 最终用简洁、结构清晰、带关键出处链接的中文直接给出核查结论，方便主聊天角色自然转述。"
)


class ChatProviderProtocol(Protocol):
    async def chat(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[LLMToolSpec] | None = None,
        effort: ReasoningEffort = "high",
        max_tokens: int = 4096,
        lane: PriorityLane = "foreground",
        **kwargs: Any,
    ) -> LLMResponse: ...


def register_subagent_tool(
    registry: ToolRegistry,
    *,
    config: HarnessConfig,
    provider: ChatProviderProtocol | None,
    max_rounds: int = 6,
) -> None:
    """Register `spawn_subagent` on the static ToolRegistry.

    Call AFTER registering read-only tools (`web_search`, `web_fetch`,
    `memory_search`, `read_tool_result`, `person_profile_get`) so the isolated
    sub-registry captures the exact static read-only subset without recursion.
    """
    readonly_subregistry = registry.create_readonly_subregistry(set(SUBAGENT_ALLOWED_TOOLS))
    readonly_specs = readonly_subregistry.specs()

    async def handle_spawn_subagent(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        if provider is None:
            return ToolExecutionResult(
                tool_call_id="",
                name="spawn_subagent",
                output=json.dumps(
                    {"ok": False, "error": "subagent_provider_unavailable"},
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        task = str(args.get("task") or "").strip()
        if not task:
            return ToolExecutionResult(
                tool_call_id="",
                name="spawn_subagent",
                output=json.dumps({"ok": False, "error": "empty_task"}, ensure_ascii=False),
                is_error=True,
            )

        raw_effort = str(args.get("effort") or config.subagent_reasoning_effort or "high").strip().lower()
        effort: ReasoningEffort = "max" if raw_effort == "max" else "high"
        context_summary = str(args.get("context_summary") or "").strip()[:3000]

        user_prompt = f"任务：{task}"
        if context_summary:
            user_prompt += f"\n\n已知上下文摘要：\n{context_summary}"

        messages: list[LLMMessage] = [
            LLMMessage(role="system", content=SUBAGENT_SYSTEM_PROMPT),
            LLMMessage(role="user", content=user_prompt),
        ]

        sub_ctx = ctx.model_copy(update={"outbound_enabled": False})
        rounds_used = 0
        tool_calls_used: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        reasoning_tokens = 0
        final_answer = ""

        for round_idx in range(1, max(1, int(max_rounds)) + 1):
            rounds_used = round_idx
            resp = await provider.chat(
                messages,
                tools=readonly_specs if readonly_specs else None,
                effort=effort,
                max_tokens=config.max_tokens_subagent,
                lane="foreground",
            )
            prompt_tokens += resp.usage.prompt_tokens
            completion_tokens += resp.usage.completion_tokens
            reasoning_tokens += resp.usage.reasoning_tokens

            if resp.tool_calls:
                messages.append(
                    LLMMessage(
                        role="assistant",
                        content=resp.content,
                        reasoning_content=resp.reasoning_content or "",
                        tool_calls=list(resp.tool_calls),
                    )
                )
                results = await readonly_subregistry.execute_batch(resp.tool_calls, sub_ctx)
                for tc, tr in zip(resp.tool_calls, results):
                    tool_calls_used.append(tc.name)
                    messages.append(
                        LLMMessage(
                            role="tool",
                            tool_call_id=tr.tool_call_id,
                            name=tr.name,
                            content=tr.output,
                        )
                    )
                continue

            final_answer = (resp.content or "").strip()
            break

        if not final_answer:
            final_answer = "子代理已达到最大检索轮数，未能汇总完整文本结论。"

        return ToolExecutionResult(
            tool_call_id="",
            name="spawn_subagent",
            output=json.dumps(
                {
                    "ok": True,
                    "effort": effort,
                    "rounds": rounds_used,
                    "tool_calls_used": tool_calls_used,
                    "answer": final_answer,
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "reasoning_tokens": reasoning_tokens,
                    },
                },
                ensure_ascii=False,
            ),
            is_error=False,
        )

    registry.register(
        LLMToolSpec(
            name="spawn_subagent",
            description=(
                "启动隔离的高推理深度子代理（high/max）执行复杂多步调研、多网页交叉比对或长文/技术核查；"
                "子代理仅使用只读工具，不污染当前主会话上下文缓存，完成后返回精炼核查结论。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "需要深度调研或核查的具体任务说明"},
                    "effort": {
                        "type": "string",
                        "enum": ["high", "max"],
                        "description": "推理深度：默认 high，极复杂分析用 max",
                    },
                    "context_summary": {"type": "string", "description": "可选：传给子代理的必要背景摘要"},
                },
                "required": ["task"],
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_spawn_subagent,
    )

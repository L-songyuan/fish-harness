"""Frozen static ToolRegistry with concurrent read-only and sequential side-effect dispatch."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

from fish_harness.store.tool_results import DEFAULT_PREVIEW_CHARS, ToolResultStore
from fish_harness.types import LLMToolCall, LLMToolSpec, ToolContext, ToolExecutionResult


ToolHandler = Callable[
    [dict[str, Any], ToolContext],
    Awaitable[ToolExecutionResult] | ToolExecutionResult,
]


@dataclass(frozen=True)
class RegisteredTool:
    spec: LLMToolSpec
    handler: ToolHandler


class ToolRegistry:
    """Static tool registry whose schema array stays frozen for KV-cache prefix stability."""

    def __init__(
        self,
        *,
        tool_result_store: ToolResultStore | None = None,
        max_inline_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._order: list[str] = []
        self._frozen = False
        self.tool_result_store = tool_result_store
        self.max_inline_chars = max(256, int(max_inline_chars))

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def register(self, spec: LLMToolSpec, handler: ToolHandler) -> None:
        """Register a tool before freezing. Mutating a frozen registry raises RuntimeError."""
        if self._frozen:
            raise RuntimeError(
                f"ToolRegistry is frozen; cannot register tool {spec.name!r} mid-session"
            )
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool registration: {spec.name!r}")
        self._tools[spec.name] = RegisteredTool(spec=spec, handler=handler)
        self._order.append(spec.name)

    def freeze(self) -> "ToolRegistry":
        self._frozen = True
        return self

    def specs(self) -> list[LLMToolSpec]:
        """Return deterministic static tool specs in registration order."""
        return [self._tools[name].spec for name in self._order]

    def openai_tools(self) -> list[dict[str, Any]]:
        return [spec.to_openai_tool() for spec in self.specs()]

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> RegisteredTool | None:
        return self._tools.get(name)

    def create_readonly_subregistry(
        self,
        allowed_names: set[str] | None = None,
    ) -> "ToolRegistry":
        """Build a frozen sub-registry containing ONLY non-terminal read-only tools."""
        sub = ToolRegistry(
            tool_result_store=self.tool_result_store,
            max_inline_chars=self.max_inline_chars,
        )
        for name in self._order:
            reg = self._tools[name]
            if not reg.spec.read_only or reg.spec.is_terminal:
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            sub.register(reg.spec, reg.handler)
        return sub.freeze()

    async def execute(
        self,
        tool_call: LLMToolCall,
        ctx: ToolContext,
    ) -> ToolExecutionResult:
        """Execute a single tool call safely, spooling oversized outputs to ToolResultStore."""
        started = time.perf_counter()
        reg = self._tools.get(tool_call.name)
        if reg is None:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=json.dumps(
                    {"ok": False, "error": f"unknown_tool:{tool_call.name}"},
                    ensure_ascii=False,
                ),
                is_error=True,
                is_terminal=False,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        args = tool_call.parsed_arguments()
        if args.get("_parse_error"):
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "invalid_json_arguments",
                        "message": "Tool arguments must be a valid JSON object.",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
                is_terminal=False,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        try:
            raw_result = reg.handler(args, ctx)
            if asyncio.iscoroutine(raw_result) or isinstance(raw_result, asyncio.Future):
                result = await raw_result
            else:
                result = raw_result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                output=json.dumps(
                    {
                        "ok": False,
                        "error": f"tool_execution_error:{type(exc).__name__}",
                        "message": str(exc)[:300],
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
                is_terminal=False,
                duration_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        output_text = result.output
        payload = dict(result.payload) if isinstance(result.payload, dict) else result.payload

        if (
            not result.is_terminal
            and self.tool_result_store is not None
            and len(output_text) > self.max_inline_chars
        ):
            preview, result_id = self.tool_result_store.maybe_spool(
                tool_name=tool_call.name,
                output=output_text,
                session_key=ctx.session_key.canonical,
                turn_id=ctx.turn_id,
                max_inline_chars=self.max_inline_chars,
            )
            output_text = preview
            if result_id is not None:
                payload = dict(payload or {})
                payload["spooled_result_id"] = result_id

        return result.model_copy(
            update={
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "output": output_text,
                "payload": payload,
                "duration_ms": elapsed_ms,
            }
        )

    async def execute_batch(
        self,
        tool_calls: Sequence[LLMToolCall],
        ctx: ToolContext,
    ) -> list[ToolExecutionResult]:
        """Dispatch all read-only calls concurrently via asyncio.gather; side-effect/terminal sequentially."""
        if not tool_calls:
            return []

        read_indices: list[int] = []
        serial_indices: list[int] = []
        for idx, tc in enumerate(tool_calls):
            reg = self._tools.get(tc.name)
            if reg is not None and reg.spec.read_only and not reg.spec.is_terminal:
                read_indices.append(idx)
            else:
                serial_indices.append(idx)

        results: dict[int, ToolExecutionResult] = {}

        if read_indices:
            read_outputs = await asyncio.gather(
                *(self.execute(tool_calls[i], ctx) for i in read_indices)
            )
            for idx, res in zip(read_indices, read_outputs):
                results[idx] = res

        for idx in serial_indices:
            results[idx] = await self.execute(tool_calls[idx], ctx)

        return [results[i] for i in range(len(tool_calls))]

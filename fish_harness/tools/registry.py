"""Frozen static ToolRegistry with concurrent read-only and sequential side-effect dispatch."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

from fish_harness.store.telemetry import extract_tool_error_code
from fish_harness.store.tool_results import DEFAULT_PREVIEW_CHARS, ToolResultStore
from fish_harness.types import LLMToolCall, LLMToolSpec, ToolContext, ToolExecutionResult


def _extract_error_detail(output: str) -> str:
    raw = str(output or "").strip()
    if not raw:
        return ""
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                msg = parsed.get("message") or parsed.get("detail") or parsed.get("reason")
                if msg:
                    return str(msg).strip()[:200]
                attempts = parsed.get("attempts")
                if isinstance(attempts, list) and attempts:
                    parts = [
                        f"{a.get('engine', '?')}:{a.get('error', '?')}"
                        + (f"({a.get('detail')})" if a.get("detail") else "")
                        for a in attempts[:3]
                        if isinstance(a, dict)
                    ]
                    if parts:
                        return "; ".join(parts)[:200]
        except Exception:
            pass
    return raw[:200]


ToolHandler = Callable[
    [dict[str, Any], ToolContext],
    Awaitable[ToolExecutionResult] | ToolExecutionResult,
]


def skipped_after_terminal(tool_call: LLMToolCall) -> ToolExecutionResult:
    """Keep the assistant/tool history paired without performing a discarded action."""
    return ToolExecutionResult(
        tool_call_id=tool_call.id,
        name=tool_call.name,
        output=json.dumps({"ok": False, "error": "skipped_after_terminal"}),
        is_error=True,
        is_terminal=False,
    )


def _raise_if_cancelled(ctx: ToolContext) -> None:
    cancel_event = ctx.extra.get("cancel_event")
    if isinstance(cancel_event, asyncio.Event) and cancel_event.is_set():
        raise asyncio.CancelledError("Turn cancelled before tool execution")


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
        telemetry: Any = None,
    ) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._order: list[str] = []
        self._frozen = False
        self.tool_result_store = tool_result_store
        self.max_inline_chars = max(256, int(max_inline_chars))
        self.telemetry = telemetry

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
            telemetry=self.telemetry,
        )
        for name in self._order:
            reg = self._tools[name]
            if not reg.spec.read_only or reg.spec.is_terminal:
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            sub.register(reg.spec, reg.handler)
        return sub.freeze()

    def _emit_tool_telemetry(
        self,
        result: ToolExecutionResult,
        ctx: ToolContext,
        *,
        read_only: bool,
        round_index: int | None,
        parallel_group_size: int,
        spooled: bool = False,
    ) -> None:
        tel = self.telemetry or ctx.extra.get("telemetry")
        if tel is None:
            return
        eff_round = round_index if round_index is not None else int(ctx.extra.get("round_index") or 1)
        err_code = extract_tool_error_code(result.output) if result.is_error else ""
        err_detail = _extract_error_detail(result.output) if result.is_error else ""
        tel.record_tool(
            session_key=ctx.session_key.canonical,
            trace_id=ctx.trace_id,
            round_index=eff_round,
            tool_name=result.name,
            read_only=read_only,
            is_terminal=result.is_terminal,
            parallel_group_size=parallel_group_size,
            duration_ms=result.duration_ms,
            is_error=result.is_error,
            error_code=err_code,
            error_detail=err_detail,
            output_chars=len(result.output or ""),
            spooled=spooled,
        )

    async def execute(
        self,
        tool_call: LLMToolCall,
        ctx: ToolContext,
        *,
        round_index: int | None = None,
        parallel_group_size: int = 1,
    ) -> ToolExecutionResult:
        """Execute a single tool call safely, spooling oversized outputs to ToolResultStore."""
        started = time.perf_counter()
        reg = self._tools.get(tool_call.name)
        if reg is None:
            res = ToolExecutionResult(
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
            self._emit_tool_telemetry(
                res,
                ctx,
                read_only=False,
                round_index=round_index,
                parallel_group_size=parallel_group_size,
            )
            return res

        args = tool_call.parsed_arguments()
        if args.get("_parse_error"):
            res = ToolExecutionResult(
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
            self._emit_tool_telemetry(
                res,
                ctx,
                read_only=reg.spec.read_only,
                round_index=round_index,
                parallel_group_size=parallel_group_size,
            )
            return res

        try:
            _raise_if_cancelled(ctx)
            raw_result = reg.handler(args, ctx)
            if asyncio.iscoroutine(raw_result) or isinstance(raw_result, asyncio.Future):
                result = await raw_result
            else:
                result = raw_result
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            res = ToolExecutionResult(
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
            self._emit_tool_telemetry(
                res,
                ctx,
                read_only=reg.spec.read_only,
                round_index=round_index,
                parallel_group_size=parallel_group_size,
            )
            return res

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        output_text = result.output
        payload = dict(result.payload) if isinstance(result.payload, dict) else result.payload
        spooled = False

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
                spooled = True

        final = result.model_copy(
            update={
                "tool_call_id": tool_call.id,
                "name": tool_call.name,
                "output": output_text,
                "payload": payload,
                "duration_ms": elapsed_ms,
            }
        )
        self._emit_tool_telemetry(
            final,
            ctx,
            read_only=reg.spec.read_only,
            round_index=round_index,
            parallel_group_size=parallel_group_size,
            spooled=spooled,
        )
        return final

    async def execute_batch(
        self,
        tool_calls: Sequence[LLMToolCall],
        ctx: ToolContext,
        *,
        round_index: int | None = None,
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
            par_size = len(read_indices)
            read_outputs = await asyncio.gather(
                *(
                    self.execute(
                        tool_calls[i],
                        ctx,
                        round_index=round_index,
                        parallel_group_size=par_size,
                    )
                    for i in read_indices
                )
            )
            for idx, res in zip(read_indices, read_outputs):
                results[idx] = res

        terminal_hit = False
        for idx in serial_indices:
            # An in-flight write can finish after withdrawal. Never start the
            # next one, even when a custom registry overrides execute().
            _raise_if_cancelled(ctx)
            if terminal_hit:
                results[idx] = skipped_after_terminal(tool_calls[idx])
                self._emit_tool_telemetry(
                    results[idx], ctx, read_only=False, round_index=round_index, parallel_group_size=1,
                )
                continue
            results[idx] = await self.execute(
                tool_calls[idx],
                ctx,
                round_index=round_index,
                parallel_group_size=1,
            )
            terminal_hit = results[idx].is_terminal and not results[idx].is_error

        return [results[i] for i in range(len(tool_calls))]

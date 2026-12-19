"""DeepSeek-V4.1 / OpenAI-compatible streaming wire client with reasoning_content & live cancellation."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from typing import Any, Awaitable, Callable, Mapping, Sequence

import httpx

from fish_harness.config import ChatProviderConfig, DEFAULT_EFFORT_MAP, ProviderEndpointConfig
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.types import (
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
    PriorityLane,
    ReasoningEffort,
)

logger = logging.getLogger("fish_harness.llm.provider")


class LLMProviderError(RuntimeError):
    """Non-retriable or exhausted LLM wire error (never contains raw credentials)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class _TransientProviderError(LLMProviderError):
    """Pre-first-chunk transport or 502/503/504 error safe for short jittered retry."""


class RateLimitError(LLMProviderError):
    """HTTP 429 rate-limit response signaling permit-releasing jittered backoff."""

    def __init__(self, message: str = "Rate limit exceeded (429)", *, retry_after: float | None = None) -> None:
        super().__init__(message, status_code=429)
        self.retry_after = retry_after


class StreamCancelledError(asyncio.CancelledError):
    """Raised when an in-flight LLM stream is preempted by Codex live steering."""


async def _await_cancelled_child(task: asyncio.Task[Any]) -> None:
    """Await a cancelled child task while preserving any outer task cancellation."""
    try:
        await task
    except asyncio.CancelledError:
        cur = asyncio.current_task()
        if cur is not None and cur.cancelling():
            raise
    except Exception:
        pass


def normalize_effort(
    effort: str | None,
    *,
    effort_map: Mapping[str, str] | None = None,
) -> str:
    """Map logical effort (`off|none|low|high|max`) to the target provider's native enum."""
    raw = (effort or "low").strip().lower()
    if effort_map and raw in effort_map:
        return str(effort_map[raw]).strip().lower()
    if raw in DEFAULT_EFFORT_MAP:
        return DEFAULT_EFFORT_MAP[raw]
    if raw in ("false", "0"):
        return "none"
    return "low"


def serialize_messages_for_deepseek(
    messages: Sequence[LLMMessage],
    *,
    thinking_enabled: bool,
) -> list[dict[str, Any]]:
    """Serialize Surface messages preserving DeepSeek reasoning_content & KV-Cache prefixes.

    - When thinking is enabled (`effort != "none"`), ALL historical `assistant` turns
      on the active Surface echo back `reasoning_content` (even across prior user turns
      and turns without tool calls) to satisfy DeepSeek V4.1 wire validation AND preserve
      Disk KV-Cache prefix hits.
    - When thinking is disabled (`effort == "none"` / `"off"`), omit `reasoning_content`.
    """
    wire: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "assistant":
            item: dict[str, Any] = {"role": "assistant"}
            if thinking_enabled:
                item["reasoning_content"] = msg.reasoning_content if msg.reasoning_content is not None else ""
            if msg.content is not None:
                item["content"] = msg.content
            elif not msg.tool_calls:
                item["content"] = ""
            if msg.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            wire.append(item)
        elif msg.role == "tool":
            item = {
                "role": "tool",
                "tool_call_id": msg.tool_call_id or "",
                "content": (
                    msg.content
                    if isinstance(msg.content, str)
                    else json.dumps(msg.content or "", ensure_ascii=False)
                ),
            }
            if msg.name:
                item["name"] = msg.name
            wire.append(item)
        else:
            item = {
                "role": msg.role,
                "content": msg.content if msg.content is not None else "",
            }
            if msg.name:
                item["name"] = msg.name
            wire.append(item)
    return wire


def _extract_usage(raw_usage: dict[str, Any] | None) -> LLMUsage:
    if not isinstance(raw_usage, dict):
        return LLMUsage()
    prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
    completion_tokens = int(raw_usage.get("completion_tokens") or 0)

    cached_tokens = 0
    if raw_usage.get("prompt_cache_hit_tokens") is not None:
        cached_tokens = int(raw_usage.get("prompt_cache_hit_tokens") or 0)
    elif isinstance(raw_usage.get("prompt_tokens_details"), dict):
        cached_tokens = int(raw_usage["prompt_tokens_details"].get("cached_tokens") or 0)

    reasoning_tokens = 0
    if isinstance(raw_usage.get("completion_tokens_details"), dict):
        reasoning_tokens = int(raw_usage["completion_tokens_details"].get("reasoning_tokens") or 0)
    elif raw_usage.get("reasoning_tokens") is not None:
        reasoning_tokens = int(raw_usage.get("reasoning_tokens") or 0)

    return LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
    )


class _SSEAccumulator:
    """Stateful parser assembling OpenAI/DeepSeek SSE chunks into an LLMResponse."""

    def __init__(self, *, model: str, start_monotonic: float) -> None:
        self.model = model
        self.start_monotonic = start_monotonic
        self.first_token_monotonic: float | None = None
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.tool_calls_by_index: dict[int, dict[str, str]] = {}
        self.finish_reason: str = ""
        self.usage: LLMUsage = LLMUsage()

    def _mark_ttft(self) -> None:
        if self.first_token_monotonic is None:
            self.first_token_monotonic = time.monotonic()

    def feed_chunk(self, payload: dict[str, Any]) -> None:
        if payload.get("model"):
            self.model = str(payload["model"])
        if payload.get("usage"):
            self.usage = _extract_usage(payload["usage"])

        choices = payload.get("choices")
        if choices is None or choices == []:
            # Usage-only and provider metadata events can follow the final choice.
            return
        if not isinstance(choices, list) or not isinstance(choices[0], dict):
            raise LLMProviderError("Malformed SSE choice")
        choice = choices[0]
        delta = choice.get("delta")
        if delta is not None and not isinstance(delta, dict):
            raise LLMProviderError("Malformed SSE delta")
        if self.finish_reason and delta and any(
            delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")
        ):
            raise LLMProviderError("SSE output after finish_reason")
        if choice.get("finish_reason"):
            if not isinstance(choice["finish_reason"], str):
                raise LLMProviderError("Malformed SSE finish reason")
            if self.finish_reason and self.finish_reason != choice["finish_reason"]:
                raise LLMProviderError("Conflicting SSE finish reasons")
            self.finish_reason = choice["finish_reason"]

        if delta is None:
            return

        r_delta = delta.get("reasoning_content")
        if not (isinstance(r_delta, str) and r_delta):
            r_delta = delta.get("reasoning")
        if isinstance(r_delta, str) and r_delta:
            self._mark_ttft()
            self.reasoning_parts.append(r_delta)

        c_delta = delta.get("content")
        if isinstance(c_delta, str) and c_delta:
            self._mark_ttft()
            self.content_parts.append(c_delta)

        tc_deltas = delta.get("tool_calls")
        if tc_deltas is not None and not isinstance(tc_deltas, list):
            raise LLMProviderError("Malformed SSE tool calls")
        if isinstance(tc_deltas, list):
            for tc in tc_deltas:
                if not isinstance(tc, dict):
                    raise LLMProviderError("Malformed SSE tool call")
                self._mark_ttft()
                raw_index = tc.get("index", len(self.tool_calls_by_index))
                if isinstance(raw_index, bool) or not str(raw_index).isdecimal():
                    raise LLMProviderError("Invalid SSE tool call index")
                idx = int(raw_index)
                slot = self.tool_calls_by_index.setdefault(
                    idx,
                    {"id": "", "name": "", "arguments": ""},
                )
                if tc.get("id"):
                    if slot["id"] and slot["id"] != str(tc["id"]):
                        raise LLMProviderError("Conflicting SSE tool call IDs")
                    slot["id"] = str(tc["id"])
                fn = tc.get("function")
                if fn is not None and not isinstance(fn, dict):
                    raise LLMProviderError("Malformed SSE function")
                if isinstance(fn, dict):
                    for key in ("name", "arguments"):
                        value = fn.get(key)
                        if value is not None:
                            if not isinstance(value, str):
                                raise LLMProviderError("Malformed SSE function field")
                            slot[key] += value

    def finalize(self, *, saw_done: bool = False) -> LLMResponse:
        # Some gateways omit [DONE], others omit finish_reason. A clean TCP EOF
        # alone is never proof that a partial draft or tool batch is complete.
        reason = self.finish_reason.strip().lower()
        if not reason and (not saw_done or self.first_token_monotonic is None):
            raise LLMProviderError("Incomplete SSE response")
        if self.tool_calls_by_index and reason not in ("", "stop", "tool_calls", "function_call"):
            raise LLMProviderError("Incomplete SSE tool call batch")
        if reason == "tool_calls" and not self.tool_calls_by_index:
            raise LLMProviderError("Missing SSE tool calls")
        if any(not slot["name"].strip() for slot in self.tool_calls_by_index.values()):
            raise LLMProviderError("Missing SSE function name")
        end = time.monotonic()
        ttft_ms = (
            (self.first_token_monotonic - self.start_monotonic) * 1000.0
            if self.first_token_monotonic is not None
            else (end - self.start_monotonic) * 1000.0
        )
        total_ms = (end - self.start_monotonic) * 1000.0
        decode_ms = max(0.0, total_ms - ttft_ms)
        tool_calls = [
            LLMToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=slot["arguments"] or "{}",
            )
            for idx, slot in sorted(self.tool_calls_by_index.items())
        ]
        if len({tc.id for tc in tool_calls}) != len(tool_calls):
            raise LLMProviderError("Duplicate SSE tool call IDs")
        # A gateway can emit [DONE] after a truncated arguments fragment.
        # Validate the whole batch before even the first write can run.
        for call in tool_calls:
            try:
                arguments = json.loads(call.arguments)
            except (ValueError, RecursionError):
                raise LLMProviderError("Incomplete SSE tool arguments") from None
            if not isinstance(arguments, dict):
                raise LLMProviderError("Expected an SSE tool argument object")
        return LLMResponse(
            content="".join(self.content_parts),
            reasoning_content="".join(self.reasoning_parts),
            tool_calls=tool_calls,
            usage=self.usage,
            finish_reason=self.finish_reason,
            ttft_ms=round(ttft_ms, 2),
            total_ms=round(total_ms, 2),
            decode_ms=round(decode_ms, 2),
            model=self.model,
        )


def _parse_retry_after(header_val: str | None) -> float | None:
    if not header_val:
        return None
    try:
        val = float(header_val.strip())
        return val if val > 0 else None
    except ValueError:
        return None


class DeepSeekProvider:
    """Async streaming OpenAI/DeepSeek chat client routed through ProviderConcurrencyScheduler."""

    def __init__(
        self,
        endpoint: ProviderEndpointConfig,
        scheduler: ProviderConcurrencyScheduler,
        *,
        provider_key: str | None = None,
        first_chunk_timeout_s: float | None = None,
        high_effort_first_chunk_timeout_s: float | None = None,
        total_timeout_s: float = 360.0,
        max_retries: int = 3,
        max_transient_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
        telemetry: Any = None,
    ) -> None:
        self.endpoint = endpoint
        self.scheduler = scheduler
        self.provider_key = provider_key or scheduler.default_provider_key
        self.telemetry = telemetry
        self._effort_map: Mapping[str, str] = (
            endpoint.effort_map if isinstance(endpoint, ChatProviderConfig) else DEFAULT_EFFORT_MAP
        )
        self._send_reasoning_effort: bool = (
            endpoint.send_reasoning_effort if isinstance(endpoint, ChatProviderConfig) else True
        )
        ep_timeout = float(getattr(endpoint, "timeout_s", 0.0) or 0.0)
        base_idle = (
            (ep_timeout if ep_timeout > 0 else 240.0)
            if first_chunk_timeout_s is None
            else float(first_chunk_timeout_s)
        )
        self.first_chunk_timeout_s = max(45.0, base_idle)
        high_idle = (
            max(self.first_chunk_timeout_s, 300.0)
            if high_effort_first_chunk_timeout_s is None
            else float(high_effort_first_chunk_timeout_s)
        )
        self.high_effort_first_chunk_timeout_s = max(
            self.first_chunk_timeout_s,
            high_idle,
        )
        self.total_timeout_s = max(self.high_effort_first_chunk_timeout_s, float(total_timeout_s))
        self.max_retries = max_retries
        self.max_transient_retries = max(0, int(max_transient_retries))
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            trust_env=not endpoint.bypass_proxy,
            timeout=httpx.Timeout(
                connect=15.0,
                read=self.high_effort_first_chunk_timeout_s,
                write=30.0,
                pool=15.0,
            ),
        )

    def effective_idle_timeout_s(self, effort: ReasoningEffort = "low") -> float:
        """Return SSE idle timeout for the given effort (300s default for high/max, 240s default)."""
        norm = normalize_effort(effort, effort_map=self._effort_map)
        if norm in ("high", "max"):
            return max(self.first_chunk_timeout_s, self.high_effort_first_chunk_timeout_s)
        return self.first_chunk_timeout_s

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_request_body(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[LLMToolSpec] | None = None,
        effort: ReasoningEffort = "low",
        max_tokens: int = 4096,
        model: str | None = None,
        response_format: dict[str, Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_effort = normalize_effort(effort, effort_map=self._effort_map)
        thinking_enabled = norm_effort != "none"

        body: dict[str, Any] = {
            "model": model or self.endpoint.model,
            "messages": serialize_messages_for_deepseek(messages, thinking_enabled=thinking_enabled),
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": int(max_tokens),
        }
        if self._send_reasoning_effort:
            body["reasoning_effort"] = norm_effort
        if tools:
            body["tools"] = [t.to_openai_tool() for t in tools]
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        if response_format is not None:
            body["response_format"] = response_format
        return body

    async def chat(
        self,
        messages: Sequence[LLMMessage],
        *,
        tools: Sequence[LLMToolSpec] | None = None,
        effort: ReasoningEffort = "low",
        max_tokens: int = 4096,
        lane: PriorityLane = "foreground",
        model: str | None = None,
        response_format: dict[str, Any] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        cancel_event: asyncio.Event | None = None,
        on_delta: Callable[[str, str], Awaitable[None] | None] | None = None,
        session_key: str = "",
        trace_id: str = "",
        round_index: int = 1,
    ) -> LLMResponse:
        """Stream a chat completion with automatic scheduler gating & 429 backoff."""
        body = self.build_request_body(
            messages,
            tools=tools,
            effort=effort,
            max_tokens=max_tokens,
            model=model,
            response_format=response_format,
            tool_choice=tool_choice,
        )
        url = f"{self.endpoint.base_url.rstrip('/')}/chat/completions"
        idle_timeout_s = self.effective_idle_timeout_s(effort)
        call_t0 = time.perf_counter()
        sched_stats: dict[str, Any] = {"queue_wait_ms": 0.0, "retry_count": 0}

        async def _once() -> LLMResponse:
            return await self._stream_once(
                url=url,
                body=body,
                idle_timeout_s=idle_timeout_s,
                cancel_event=cancel_event,
                on_delta=on_delta,
            )

        def _check_429(exc: BaseException) -> float | None:
            if isinstance(exc, RateLimitError):
                return exc.retry_after if exc.retry_after is not None else 0.0
            return None

        def _check_transient(exc: BaseException) -> float | None:
            if isinstance(exc, _TransientProviderError):
                return random.uniform(0.5, 1.5)
            return None

        try:
            resp = await self.scheduler.run_with_retry(
                _once,
                lane=lane,
                provider_key=self.provider_key,
                max_retries=self.max_retries,
                is_rate_limit=_check_429,
                is_transient_error=_check_transient,
                max_transient_retries=self.max_transient_retries,
                cancel_event=cancel_event,
                stats_out=sched_stats,
            )
        except StreamCancelledError:
            elapsed_ms = round((time.perf_counter() - call_t0) * 1000.0, 2)
            logger.info(
                "LLM stream cancelled: provider=%s model=%s effort=%s lane=%s",
                self.provider_key,
                body.get("model", ""),
                body.get("reasoning_effort", ""),
                lane,
            )
            if self.telemetry is not None:
                self.telemetry.record_llm_call(
                    session_key=session_key,
                    trace_id=trace_id,
                    round_index=round_index,
                    lane=lane,
                    provider_key=self.provider_key,
                    model=str(body.get("model", "")),
                    queue_wait_ms=float(sched_stats.get("queue_wait_ms") or 0.0),
                    total_ms=elapsed_ms,
                    finish_reason="cancelled",
                    retry_count=int(sched_stats.get("retry_count") or 0),
                )
            raise
        except LLMProviderError as exc:
            elapsed_ms = round((time.perf_counter() - call_t0) * 1000.0, 2)
            logger.error(
                "LLM request failed: provider=%s model=%s effort=%s lane=%s error=%s",
                self.provider_key,
                body.get("model", ""),
                body.get("reasoning_effort", ""),
                lane,
                exc,
            )
            if self.telemetry is not None:
                self.telemetry.record_llm_call(
                    session_key=session_key,
                    trace_id=trace_id,
                    round_index=round_index,
                    lane=lane,
                    provider_key=self.provider_key,
                    model=str(body.get("model", "")),
                    queue_wait_ms=float(sched_stats.get("queue_wait_ms") or 0.0),
                    total_ms=elapsed_ms,
                    finish_reason="error",
                    retry_count=int(sched_stats.get("retry_count") or 0),
                    error=str(exc)[:300],
                )
            raise

        queue_wait_ms = round(float(sched_stats.get("queue_wait_ms") or 0.0), 2)
        retry_count = int(sched_stats.get("retry_count") or 0)
        decode_ms = round(max(0.0, float(resp.total_ms) - float(resp.ttft_ms)), 2)
        resp = resp.model_copy(
            update={
                "queue_wait_ms": queue_wait_ms,
                "decode_ms": decode_ms,
                "retry_count": retry_count,
            }
        )

        if self.telemetry is not None:
            self.telemetry.record_llm_call(
                session_key=session_key,
                trace_id=trace_id,
                round_index=round_index,
                lane=lane,
                provider_key=self.provider_key,
                model=resp.model or str(body.get("model", "")),
                queue_wait_ms=queue_wait_ms,
                ttft_ms=resp.ttft_ms,
                decode_ms=decode_ms,
                total_ms=resp.total_ms,
                prompt_tokens=resp.usage.prompt_tokens,
                cached_tokens=resp.usage.cached_tokens,
                completion_tokens=resp.usage.completion_tokens,
                reasoning_tokens=resp.usage.reasoning_tokens,
                finish_reason=resp.finish_reason,
                retry_count=retry_count,
            )

        logger.info(
            "LLM stream completed: provider=%s model=%s effort=%s lane=%s ttft_ms=%.1f total_ms=%.1f prompt=%d cached=%d completion=%d reasoning=%d tools=%d finish=%s",
            self.provider_key,
            resp.model,
            body.get("reasoning_effort", ""),
            lane,
            resp.ttft_ms,
            resp.total_ms,
            resp.usage.prompt_tokens,
            resp.usage.cached_tokens,
            resp.usage.completion_tokens,
            resp.usage.reasoning_tokens,
            len(resp.tool_calls),
            resp.finish_reason or "none",
        )
        return resp

    async def _enter_stream_interruptible(
        self,
        stream_cm: Any,
        cancel_event: asyncio.Event | None,
    ) -> httpx.Response:
        if cancel_event is None:
            return await stream_cm.__aenter__()
        if cancel_event.is_set():
            raise StreamCancelledError("Cancelled before HTTP request")

        enter_task = asyncio.create_task(stream_cm.__aenter__())
        cancel_task = asyncio.create_task(cancel_event.wait())
        entered_resp: httpx.Response | None = None
        try:
            done, _ = await asyncio.wait(
                {enter_task, cancel_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task in done and cancel_event.is_set():
                if enter_task.done() and not enter_task.cancelled() and enter_task.exception() is None:
                    entered_resp = enter_task.result()
                    await stream_cm.__aexit__(None, None, None)
                    entered_resp = None
                elif not enter_task.done():
                    enter_task.cancel()
                    await _await_cancelled_child(enter_task)
                raise StreamCancelledError("Stream preempted while awaiting HTTP headers")

            cancel_task.cancel()
            await _await_cancelled_child(cancel_task)
            entered_resp = enter_task.result()
            return entered_resp
        except BaseException:
            if not enter_task.done():
                enter_task.cancel()
                await _await_cancelled_child(enter_task)
            elif entered_resp is None and not enter_task.cancelled() and enter_task.exception() is None:
                try:
                    _ = enter_task.result()
                    await stream_cm.__aexit__(None, None, None)
                except BaseException:
                    pass
            if not cancel_task.done():
                cancel_task.cancel()
                await _await_cancelled_child(cancel_task)
            raise

    async def _stream_once(
        self,
        *,
        url: str,
        body: dict[str, Any],
        idle_timeout_s: float,
        cancel_event: asyncio.Event | None,
        on_delta: Callable[[str, str], Awaitable[None] | None] | None,
    ) -> LLMResponse:
        if cancel_event is not None and cancel_event.is_set():
            raise StreamCancelledError("Cancelled before HTTP request")

        api_key = self.endpoint.get_api_key()
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        start = time.monotonic()
        acc = _SSEAccumulator(model=str(body.get("model", "")), start_monotonic=start)
        eff_total_timeout_s = max(self.total_timeout_s, idle_timeout_s + 60.0)
        req_timeout = httpx.Timeout(connect=15.0, read=idle_timeout_s, write=30.0, pool=15.0)
        received_any_chunk = False
        saw_done = False
        pending_data: list[str] = []

        try:
            async with asyncio.timeout(eff_total_timeout_s):
                stream_cm = self._client.stream("POST", url, headers=headers, json=body, timeout=req_timeout)
                resp = await self._enter_stream_interruptible(stream_cm, cancel_event)
                try:
                    if resp.status_code == 429:
                        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                        raise RateLimitError("Provider returned HTTP 429", retry_after=retry_after)
                    if resp.status_code >= 400:
                        raw_err = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                        if resp.status_code in (502, 503, 504):
                            raise _TransientProviderError(
                                f"Provider HTTP {resp.status_code}: {raw_err}",
                                status_code=resp.status_code,
                            )
                        raise LLMProviderError(
                            f"Provider HTTP {resp.status_code}: {raw_err}",
                            status_code=resp.status_code,
                        )

                    line_iter = resp.aiter_lines().__aiter__()
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise StreamCancelledError("Stream preempted by live steering")

                        next_line_coro = line_iter.__anext__()
                        try:
                            if cancel_event is None:
                                line = await asyncio.wait_for(next_line_coro, timeout=idle_timeout_s)
                            else:
                                line_task = asyncio.create_task(next_line_coro)
                                cancel_task = asyncio.create_task(cancel_event.wait())
                                try:
                                    done, pending = await asyncio.wait(
                                        {line_task, cancel_task},
                                        timeout=idle_timeout_s,
                                        return_when=asyncio.FIRST_COMPLETED,
                                    )
                                    for p in pending:
                                        p.cancel()
                                        await _await_cancelled_child(p)
                                    if not done:
                                        raise asyncio.TimeoutError("SSE chunk idle timeout")
                                    if cancel_task in done and cancel_event.is_set():
                                        raise StreamCancelledError("Stream preempted by live steering")
                                    line = line_task.result()
                                finally:
                                    for t in (line_task, cancel_task):
                                        if not t.done():
                                            t.cancel()
                                            await _await_cancelled_child(t)
                        except StopAsyncIteration:
                            if not pending_data:
                                break
                            line = ""  # Flush a multiline event without a final blank line.
                        except asyncio.TimeoutError as exc:
                            raise LLMProviderError(
                                f"SSE idle timeout after {idle_timeout_s:.1f}s"
                            ) from exc

                        stripped = line.strip()
                        if not stripped and pending_data:
                            data_str = "\n".join(pending_data)
                            pending_data.clear()
                        elif stripped.startswith("data:"):
                            data_str = stripped[5:].strip()
                            if not data_str:
                                continue
                            received_any_chunk = True
                            if pending_data:
                                pending_data.append(data_str)
                                continue
                        else:
                            continue
                        if data_str == "[DONE]":
                            saw_done = True
                            break
                        try:
                            chunk = json.loads(data_str)
                        except (ValueError, RecursionError):
                            # Accept multiline data fields, but never drop a malformed
                            # event and accidentally join two unrelated token fragments.
                            if stripped:
                                pending_data.append(data_str)
                                continue
                            raise LLMProviderError("Malformed SSE JSON") from None
                        if not isinstance(chunk, dict):
                            raise LLMProviderError("Malformed SSE event")
                        if chunk.get("error"):
                            raise LLMProviderError("Stream error chunk")
                        prev_r = len(acc.reasoning_parts)
                        prev_c = len(acc.content_parts)
                        try:
                            acc.feed_chunk(chunk)
                        except (ValueError, TypeError, OverflowError):
                            raise LLMProviderError("Malformed SSE field") from None
                        if on_delta is not None:
                            if len(acc.reasoning_parts) > prev_r:
                                res = on_delta("reasoning", acc.reasoning_parts[-1])
                                if asyncio.iscoroutine(res):
                                    await res
                            if len(acc.content_parts) > prev_c:
                                res = on_delta("content", acc.content_parts[-1])
                                if asyncio.iscoroutine(res):
                                    await res
                except BaseException as exc:
                    await stream_cm.__aexit__(type(exc), exc, exc.__traceback__)
                    raise
                else:
                    await stream_cm.__aexit__(None, None, None)
        except asyncio.TimeoutError as exc:
            raise LLMProviderError(f"LLM total stream timeout after {eff_total_timeout_s:.1f}s") from exc
        except httpx.TimeoutException as exc:
            if not received_any_chunk and isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
                raise _TransientProviderError(f"HTTP connect/pool timeout: {type(exc).__name__}: {exc}") from exc
            raise LLMProviderError(f"HTTP stream timeout after {idle_timeout_s:.1f}s") from exc
        except httpx.HTTPError as exc:
            if not received_any_chunk and isinstance(
                exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)
            ):
                raise _TransientProviderError(f"HTTP transport error: {type(exc).__name__}: {exc}") from exc
            raise LLMProviderError(f"HTTP transport error: {type(exc).__name__}: {exc}") from exc

        return acc.finalize(saw_done=saw_done)

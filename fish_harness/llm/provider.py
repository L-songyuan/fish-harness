"""DeepSeek-V4.1 / OpenAI-compatible streaming wire client with reasoning_content & live cancellation."""

from __future__ import annotations

import asyncio
import json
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


class LLMProviderError(RuntimeError):
    """Non-retriable or exhausted LLM wire error (never contains raw credentials)."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RateLimitError(LLMProviderError):
    """HTTP 429 rate-limit response signaling permit-releasing jittered backoff."""

    def __init__(self, message: str = "Rate limit exceeded (429)", *, retry_after: float | None = None) -> None:
        super().__init__(message, status_code=429)
        self.retry_after = retry_after


class StreamCancelledError(asyncio.CancelledError):
    """Raised when an in-flight LLM stream is preempted by Codex live steering."""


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
        if not isinstance(choices, list) or not choices:
            return
        choice = choices[0]
        if not isinstance(choice, dict):
            return
        if choice.get("finish_reason"):
            self.finish_reason = str(choice["finish_reason"])

        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return

        r_delta = delta.get("reasoning_content")
        if isinstance(r_delta, str) and r_delta:
            self._mark_ttft()
            self.reasoning_parts.append(r_delta)

        c_delta = delta.get("content")
        if isinstance(c_delta, str) and c_delta:
            self._mark_ttft()
            self.content_parts.append(c_delta)

        tc_deltas = delta.get("tool_calls")
        if isinstance(tc_deltas, list):
            for tc in tc_deltas:
                if not isinstance(tc, dict):
                    continue
                self._mark_ttft()
                idx = int(tc.get("index", len(self.tool_calls_by_index)))
                slot = self.tool_calls_by_index.setdefault(
                    idx,
                    {"id": "", "name": "", "arguments": ""},
                )
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function")
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        slot["arguments"] += str(fn["arguments"])

    def finalize(self) -> LLMResponse:
        end = time.monotonic()
        ttft_ms = (
            (self.first_token_monotonic - self.start_monotonic) * 1000.0
            if self.first_token_monotonic is not None
            else (end - self.start_monotonic) * 1000.0
        )
        total_ms = (end - self.start_monotonic) * 1000.0
        tool_calls = [
            LLMToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments=slot["arguments"] or "{}",
            )
            for idx, slot in sorted(self.tool_calls_by_index.items())
            if slot["name"]
        ]
        return LLMResponse(
            content="".join(self.content_parts),
            reasoning_content="".join(self.reasoning_parts),
            tool_calls=tool_calls,
            usage=self.usage,
            finish_reason=self.finish_reason,
            ttft_ms=round(ttft_ms, 2),
            total_ms=round(total_ms, 2),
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
        first_chunk_timeout_s: float = 120.0,
        high_effort_first_chunk_timeout_s: float = 180.0,
        total_timeout_s: float = 300.0,
        max_retries: int = 3,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.scheduler = scheduler
        self.provider_key = provider_key or scheduler.default_provider_key
        self._effort_map: Mapping[str, str] = (
            endpoint.effort_map if isinstance(endpoint, ChatProviderConfig) else DEFAULT_EFFORT_MAP
        )
        self._send_reasoning_effort: bool = (
            endpoint.send_reasoning_effort if isinstance(endpoint, ChatProviderConfig) else True
        )
        self.first_chunk_timeout_s = max(45.0, float(first_chunk_timeout_s))
        self.high_effort_first_chunk_timeout_s = max(
            self.first_chunk_timeout_s,
            float(high_effort_first_chunk_timeout_s),
        )
        self.total_timeout_s = max(self.high_effort_first_chunk_timeout_s, float(total_timeout_s))
        self.max_retries = max_retries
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
        """Return SSE idle timeout for the given effort (180s for high/max, 120s default)."""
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

        return await self.scheduler.run_with_retry(
            _once,
            lane=lane,
            provider_key=self.provider_key,
            max_retries=self.max_retries,
            is_rate_limit=_check_429,
            cancel_event=cancel_event,
        )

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

        try:
            async with asyncio.timeout(eff_total_timeout_s):
                async with self._client.stream("POST", url, headers=headers, json=body, timeout=req_timeout) as resp:
                    if resp.status_code == 429:
                        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                        raise RateLimitError("Provider returned HTTP 429", retry_after=retry_after)
                    if resp.status_code >= 400:
                        raw_err = (await resp.aread()).decode("utf-8", errors="replace")[:500]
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
                                        try:
                                            await p
                                        except BaseException:
                                            pass
                                    if not done:
                                        raise asyncio.TimeoutError("SSE chunk idle timeout")
                                    if cancel_task in done and cancel_event.is_set():
                                        raise StreamCancelledError("Stream preempted by live steering")
                                    line = line_task.result()
                                finally:
                                    for t in (line_task, cancel_task):
                                        if not t.done():
                                            t.cancel()
                                            try:
                                                await t
                                            except BaseException:
                                                pass
                        except StopAsyncIteration:
                            break
                        except asyncio.TimeoutError as exc:
                            raise LLMProviderError(
                                f"SSE idle timeout after {idle_timeout_s:.1f}s"
                            ) from exc

                        stripped = line.strip()
                        if not stripped or stripped.startswith(":"):
                            continue
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if not data_str:
                            continue
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk, dict):
                            if chunk.get("error"):
                                err_obj = chunk["error"]
                                msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                                raise LLMProviderError(f"Stream error chunk: {msg}")
                            prev_r = len(acc.reasoning_parts)
                            prev_c = len(acc.content_parts)
                            acc.feed_chunk(chunk)
                            if on_delta is not None:
                                if len(acc.reasoning_parts) > prev_r:
                                    res = on_delta("reasoning", acc.reasoning_parts[-1])
                                    if asyncio.iscoroutine(res):
                                        await res
                                if len(acc.content_parts) > prev_c:
                                    res = on_delta("content", acc.content_parts[-1])
                                    if asyncio.iscoroutine(res):
                                        await res
        except asyncio.TimeoutError as exc:
            raise LLMProviderError(f"LLM total stream timeout after {eff_total_timeout_s:.1f}s") from exc
        except httpx.TimeoutException as exc:
            raise LLMProviderError(f"HTTP stream timeout after {idle_timeout_s:.1f}s") from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(f"HTTP transport error: {type(exc).__name__}: {exc}") from exc

        return acc.finalize()

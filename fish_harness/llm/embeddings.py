"""Batched OpenAI-compatible `/embeddings` client with scheduler gating & graceful fallback."""

from __future__ import annotations

import logging
import random
import time
from typing import Sequence

import httpx

from fish_harness.config import ProviderEndpointConfig
from fish_harness.llm.provider import (
    LLMProviderError,
    RateLimitError,
    _TransientProviderError,
    _parse_retry_after,
)
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.types import PriorityLane

logger = logging.getLogger("fish_harness.llm.embeddings")


class OpenAIEmbeddingClient:
    """Batched OpenAI-compatible embeddings client sharing the priority concurrency scheduler."""

    def __init__(
        self,
        endpoint: ProviderEndpointConfig,
        scheduler: ProviderConcurrencyScheduler,
        *,
        provider_key: str | None = None,
        expected_dim: int = 0,
        batch_size: int = 16,
        max_retries: int = 3,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.scheduler = scheduler
        self.provider_key = provider_key or scheduler.default_provider_key
        self.expected_dim = max(0, int(expected_dim))
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max_retries
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            trust_env=not endpoint.bypass_proxy,
            timeout=httpx.Timeout(
                connect=15.0,
                read=max(30.0, float(endpoint.timeout_s)),
                write=30.0,
                pool=15.0,
            ),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
        lane: PriorityLane = "background",
    ) -> list[list[float]]:
        """Embed a sequence of texts in chunks of `batch_size` under the specified lane."""
        if not texts:
            return []
        chunk_sz = max(1, int(batch_size or self.batch_size))
        results: list[list[float]] = []
        for start in range(0, len(texts), chunk_sz):
            chunk = [str(t) for t in texts[start : start + chunk_sz]]
            vecs = await self._embed_chunk(chunk, lane=lane)
            results.extend(vecs)
        return results

    async def embed_one(
        self,
        text: str,
        *,
        lane: PriorityLane = "background",
    ) -> list[float]:
        vecs = await self.embed_texts([text], batch_size=1, lane=lane)
        return vecs[0]

    async def _embed_chunk(
        self,
        chunk: list[str],
        *,
        lane: PriorityLane,
    ) -> list[list[float]]:
        url = f"{self.endpoint.base_url.rstrip('/')}/embeddings"
        api_key = self.endpoint.get_api_key()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.endpoint.model or "text-embedding-3-small",
            "input": chunk,
        }

        async def _once() -> list[list[float]]:
            t0 = time.monotonic()
            try:
                resp = await self._client.post(url, headers=headers, json=payload)
            except httpx.TimeoutException as exc:
                if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout)):
                    raise _TransientProviderError(
                        f"Embedding connect/pool timeout: {type(exc).__name__}: {exc}"
                    ) from exc
                raise LLMProviderError(f"Embedding HTTP timeout: {type(exc).__name__}: {exc}") from exc
            except httpx.HTTPError as exc:
                if isinstance(
                    exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError)
                ):
                    raise _TransientProviderError(
                        f"Embedding transport error: {type(exc).__name__}: {exc}"
                    ) from exc
                raise LLMProviderError(f"Embedding HTTP error: {type(exc).__name__}: {exc}") from exc

            if resp.status_code == 429:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                raise RateLimitError("Embedding provider returned HTTP 429", retry_after=retry_after)
            if resp.status_code >= 400:
                if resp.status_code in (502, 503, 504):
                    raise _TransientProviderError(
                        f"Embedding HTTP {resp.status_code}: {resp.text[:300]}",
                        status_code=resp.status_code,
                    )
                raise LLMProviderError(
                    f"Embedding HTTP {resp.status_code}: {resp.text[:300]}",
                    status_code=resp.status_code,
                )
            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMProviderError(f"Embedding invalid JSON response: {exc}") from exc
            if not isinstance(data, dict):
                raise LLMProviderError("Embedding response JSON root must be an object")
            items = data.get("data")
            if not isinstance(items, list) or len(items) != len(chunk):
                raise LLMProviderError(
                    f"Embedding response count mismatch: expected {len(chunk)}, "
                    f"got {len(items) if isinstance(items, list) else 'invalid'}"
                )
            ordered = sorted(items, key=lambda item: int(item.get("index", 0)))
            vectors: list[list[float]] = []
            for item in ordered:
                vec = item.get("embedding")
                if not isinstance(vec, list) or not vec:
                    raise LLMProviderError("Embedding item missing vector data")
                if self.expected_dim and len(vec) != self.expected_dim:
                    raise LLMProviderError(
                        f"Embedding dimension mismatch: expected {self.expected_dim}, got {len(vec)}"
                    )
                vectors.append([float(x) for x in vec])
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            logger.debug(
                "Embeddings batch ok: provider=%s model=%s count=%d dim=%d elapsed_ms=%.1f",
                self.provider_key,
                payload["model"],
                len(vectors),
                len(vectors[0]) if vectors else 0,
                elapsed_ms,
            )
            return vectors

        def _check_429(exc: BaseException) -> float | None:
            if isinstance(exc, RateLimitError):
                return exc.retry_after if exc.retry_after is not None else 0.0
            return None

        def _check_transient(exc: BaseException) -> float | None:
            if isinstance(exc, _TransientProviderError):
                return random.uniform(0.5, 1.5)
            return None

        try:
            return await self.scheduler.run_with_retry(
                _once,
                lane=lane,
                provider_key=self.provider_key,
                max_retries=self.max_retries,
                is_rate_limit=_check_429,
                is_transient_error=_check_transient,
            )
        except LLMProviderError as exc:
            logger.error(
                "Embeddings request failed: provider=%s model=%s count=%d error=%s",
                self.provider_key,
                payload["model"],
                len(chunk),
                exc,
            )
            raise


EmbeddingClient = OpenAIEmbeddingClient

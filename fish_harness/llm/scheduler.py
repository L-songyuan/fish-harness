"""Account-keyed priority concurrency scheduler with cancel-safe permit accounting."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Awaitable, Callable, TypeVar

from fish_harness.types import PriorityLane, SchedulerSnapshot

logger = logging.getLogger("fish_harness.llm.scheduler")

T = TypeVar("T")


def _normalize_max_concurrency(value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("max_concurrency must be an integer or None")
    iv = int(value)
    return iv if iv > 0 else None


@dataclass
class _ProviderBucket:
    provider_key: str
    max_concurrency: int | None = None
    active_fg: int = 0
    active_bg: int = 0
    fg_waiters: deque[asyncio.Future[bool]] = field(default_factory=deque)
    bg_waiters: deque[asyncio.Future[bool]] = field(default_factory=deque)
    total_429s: int = 0
    total_requests: int = 0
    cooldown_until: float = 0.0

    def _prune_waiters(self) -> None:
        while self.fg_waiters and self.fg_waiters[0].done():
            self.fg_waiters.popleft()
        while self.bg_waiters and self.bg_waiters[0].done():
            self.bg_waiters.popleft()

    @property
    def is_unlimited(self) -> bool:
        return self.max_concurrency is None

    @property
    def queued_fg(self) -> int:
        return sum(1 for f in self.fg_waiters if not f.done())

    @property
    def queued_bg(self) -> int:
        return sum(1 for f in self.bg_waiters if not f.done())

    def can_grant_fg(self) -> bool:
        if self.max_concurrency is None:
            return True
        return (self.active_fg + self.active_bg) < self.max_concurrency

    def can_grant_bg(self) -> bool:
        if self.max_concurrency is None:
            return True
        if (self.active_fg + self.active_bg) >= self.max_concurrency:
            return False
        if self.active_bg >= 1:
            return False
        q_fg = self.queued_fg
        if q_fg > 0:
            return False
        if self.max_concurrency <= 1:
            return self.active_fg == 0
        return self.active_fg < max(1, self.max_concurrency - 1)

    def snapshot(self) -> SchedulerSnapshot:
        now = time.monotonic()
        return SchedulerSnapshot(
            provider_key=self.provider_key,
            max_concurrency=self.max_concurrency,
            active_fg=self.active_fg,
            active_bg=self.active_bg,
            queued_fg=self.queued_fg,
            queued_bg=self.queued_bg,
            total_429s=self.total_429s,
            total_requests=self.total_requests,
            cooldown_remaining_s=max(0.0, self.cooldown_until - now),
        )


class ProviderConcurrencyScheduler:
    """Global account-keyed priority queue with optional client-side concurrency limits.

    Rules:
    - When ``max_concurrency`` is ``None`` (or ``<= 0``, default unlimited): ``acquire()``
      never blocks or queues while still tracking active foreground/background counters and
      providing HTTP 429 cooldown + jittered backoff retries.
    - When ``max_concurrency >= 1`` (capped mode):
      * Foreground lane may occupy up to ``max_concurrency`` slots.
      * Background lane is capped at 1 active slot and yields whenever ``active_fg >= 1``
        (when ``N == 1``) or ``active_fg >= max(1, N - 1)`` / ``queued_fg > 0`` (when ``N >= 2``).
    - Waiter cancellation cleans up without ever leaking a permit.
    - 429 retry helper releases the slot BEFORE sleeping with jitter (2.0-5.0s).
    """

    def __init__(
        self,
        max_concurrency: int | None = None,
        *,
        default_provider_key: str = "chat",
        jitter_range: tuple[float, float] = (2.0, 5.0),
    ) -> None:
        self._default_max_concurrency = _normalize_max_concurrency(max_concurrency)
        self.default_provider_key = default_provider_key
        self._jitter_range = jitter_range
        self._buckets: dict[str, _ProviderBucket] = {
            default_provider_key: _ProviderBucket(
                provider_key=default_provider_key,
                max_concurrency=self._default_max_concurrency,
            )
        }

    def _get_bucket(self, provider_key: str | None = None) -> _ProviderBucket:
        key = provider_key or self.default_provider_key
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _ProviderBucket(
                provider_key=key,
                max_concurrency=self._default_max_concurrency,
            )
            self._buckets[key] = bucket
        return bucket

    def set_max_concurrency(
        self,
        max_concurrency: int | None,
        *,
        provider_key: str | None = None,
    ) -> None:
        new_max = _normalize_max_concurrency(max_concurrency)
        if provider_key is None:
            self._default_max_concurrency = new_max
            for bucket in self._buckets.values():
                bucket.max_concurrency = new_max
                self._dispatch_waiters(bucket)
            return
        bucket = self._get_bucket(provider_key)
        bucket.max_concurrency = new_max
        self._dispatch_waiters(bucket)

    def _dispatch_waiters(self, bucket: _ProviderBucket) -> None:
        """Wake eligible waiters strictly prioritizing foreground over background."""
        bucket._prune_waiters()
        while bucket.fg_waiters and bucket.can_grant_fg():
            fut = bucket.fg_waiters.popleft()
            if fut.done():
                continue
            bucket.active_fg += 1
            bucket.total_requests += 1
            fut.set_result(True)

        bucket._prune_waiters()
        while bucket.bg_waiters and bucket.can_grant_bg():
            fut = bucket.bg_waiters.popleft()
            if fut.done():
                continue
            bucket.active_bg += 1
            bucket.total_requests += 1
            fut.set_result(True)

    def _release(self, bucket: _ProviderBucket, lane: PriorityLane) -> None:
        if lane == "foreground":
            bucket.active_fg = max(0, bucket.active_fg - 1)
        else:
            bucket.active_bg = max(0, bucket.active_bg - 1)
        self._dispatch_waiters(bucket)

    @asynccontextmanager
    async def acquire(
        self,
        lane: PriorityLane = "foreground",
        *,
        provider_key: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[None]:
        """Acquire a concurrency slot with cancel-safe waiter cleanup."""
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError("Request cancelled before slot acquisition")
        bucket = self._get_bucket(provider_key)
        bucket._prune_waiters()

        acquired = False
        if bucket.is_unlimited:
            if lane == "foreground":
                bucket.active_fg += 1
            else:
                bucket.active_bg += 1
            bucket.total_requests += 1
            acquired = True
        elif lane == "foreground":
            if not bucket.fg_waiters and bucket.can_grant_fg():
                bucket.active_fg += 1
                bucket.total_requests += 1
                acquired = True
        else:
            if not bucket.bg_waiters and bucket.can_grant_bg():
                bucket.active_bg += 1
                bucket.total_requests += 1
                acquired = True

        if not acquired:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[bool] = loop.create_future()
            queue = bucket.fg_waiters if lane == "foreground" else bucket.bg_waiters
            queue.append(fut)
            try:
                if cancel_event is None:
                    await fut
                else:
                    cancel_task = asyncio.create_task(cancel_event.wait())
                    try:
                        done, _ = await asyncio.wait({fut, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        cancel_task.cancel()
                        await asyncio.gather(cancel_task, return_exceptions=True)
                    # A grant and cancellation may occur in the same event-loop tick.
                    # The exception path below refunds an already granted permit.
                    if cancel_task in done or cancel_event.is_set():
                        raise asyncio.CancelledError("Request cancelled while waiting for a slot")
                    await fut
                acquired = True
            except BaseException:
                if fut.done() and not fut.cancelled():
                    self._release(bucket, lane)
                else:
                    fut.cancel()
                    try:
                        queue.remove(fut)
                    except ValueError:
                        pass
                    self._dispatch_waiters(bucket)
                raise

        try:
            yield
        finally:
            if acquired:
                self._release(bucket, lane)

    def record_429(
        self,
        *,
        provider_key: str | None = None,
        cooldown_s: float | None = None,
    ) -> float:
        """Record an HTTP 429 event and return the computed jittered backoff delay."""
        bucket = self._get_bucket(provider_key)
        bucket.total_429s += 1
        delay = (
            float(cooldown_s)
            if cooldown_s is not None and cooldown_s > 0
            else random.uniform(self._jitter_range[0], self._jitter_range[1])
        )
        now = time.monotonic()
        bucket.cooldown_until = max(bucket.cooldown_until, now + delay)
        logger.warning(
            "Provider 429 rate-limited: provider=%s cooldown=%.2fs total_429s=%d",
            bucket.provider_key,
            delay,
            bucket.total_429s,
        )
        return delay

    async def _sleep_interruptible(
        self,
        seconds: float,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        if seconds <= 0:
            return
        if cancel_event is None:
            await asyncio.sleep(seconds)
            return
        if cancel_event.is_set():
            raise asyncio.CancelledError("Cancelled before retry backoff")
        wait_task = asyncio.create_task(cancel_event.wait())
        try:
            done, _ = await asyncio.wait({wait_task}, timeout=seconds)
            if done and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled during retry backoff")
        finally:
            if not wait_task.done():
                wait_task.cancel()
                try:
                    await wait_task
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling():
                        raise

    async def run_with_retry(
        self,
        fn: Callable[[], Awaitable[T]],
        *,
        lane: PriorityLane = "foreground",
        provider_key: str | None = None,
        max_retries: int = 3,
        is_rate_limit: Callable[[BaseException], float | None] | None = None,
        is_transient_error: Callable[[BaseException], float | None] | None = None,
        max_transient_retries: int = 2,
        cancel_event: asyncio.Event | None = None,
        stats_out: dict[str, Any] | None = None,
    ) -> T:
        """Execute ``fn`` under a scheduler slot, releasing the permit before backoff."""
        bucket = self._get_bucket(provider_key)
        attempt = 0
        transient_attempt = 0
        total_queue_wait_ms = 0.0

        def _sync_stats() -> None:
            if stats_out is not None:
                stats_out["queue_wait_ms"] = round(total_queue_wait_ms, 2)
                stats_out["retry_count"] = attempt + transient_attempt

        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise asyncio.CancelledError("Request cancelled before slot acquisition")

                # Respect active provider cooldown BEFORE holding a permit.
                remaining = bucket.cooldown_until - time.monotonic()
                if remaining > 0:
                    cd_t0 = time.perf_counter()
                    await self._sleep_interruptible(remaining, cancel_event)
                    total_queue_wait_ms += (time.perf_counter() - cd_t0) * 1000.0
                    continue

                try:
                    acq_t0 = time.perf_counter()
                    async with self.acquire(lane=lane, provider_key=provider_key, cancel_event=cancel_event):
                        total_queue_wait_ms += (time.perf_counter() - acq_t0) * 1000.0
                        _sync_stats()
                        # A peer may have received a 429 while this request was queued.
                        # Release before sleeping, without spending a retry.
                        if bucket.cooldown_until > time.monotonic():
                            continue
                        return await fn()
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    retry_after: float | None = None
                    matched_429 = False
                    if is_rate_limit is not None:
                        res = is_rate_limit(exc)
                        if res is not None:
                            matched_429 = True
                            retry_after = res if res > 0 else None
                    elif getattr(exc, "status_code", None) == 429:
                        matched_429 = True
                        retry_after = getattr(exc, "retry_after", None)

                    if matched_429:
                        self.record_429(provider_key=provider_key, cooldown_s=retry_after)
                        if attempt >= max_retries:
                            raise
                        attempt += 1
                        continue

                    if is_transient_error is not None and transient_attempt < max_transient_retries:
                        t_delay = is_transient_error(exc)
                        if t_delay is not None:
                            transient_attempt += 1
                            delay = max(0.05, float(t_delay))
                            logger.warning(
                                "Transient provider error (permit released), retrying %d/%d in %.2fs: provider=%s err=%s",
                                transient_attempt,
                                max_transient_retries,
                                delay,
                                bucket.provider_key,
                                exc,
                            )
                            bo_t0 = time.perf_counter()
                            await self._sleep_interruptible(delay, cancel_event)
                            total_queue_wait_ms += (time.perf_counter() - bo_t0) * 1000.0
                            continue

                    raise
        finally:
            _sync_stats()

    def snapshot(self, provider_key: str | None = None) -> SchedulerSnapshot:
        return self._get_bucket(provider_key).snapshot()

    def all_snapshots(self) -> dict[str, SchedulerSnapshot]:
        return {k: b.snapshot() for k, b in self._buckets.items()}

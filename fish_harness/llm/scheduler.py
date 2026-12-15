"""Account-keyed priority concurrency scheduler with cancel-safe permit accounting."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import AsyncIterator, Awaitable, Callable, TypeVar

from fish_harness.types import PriorityLane, SchedulerSnapshot

logger = logging.getLogger("fish_harness.llm.scheduler")

T = TypeVar("T")


@dataclass
class _ProviderBucket:
    provider_key: str
    max_concurrency: int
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
    def queued_fg(self) -> int:
        return sum(1 for f in self.fg_waiters if not f.done())

    @property
    def queued_bg(self) -> int:
        return sum(1 for f in self.bg_waiters if not f.done())

    def can_grant_fg(self) -> bool:
        return (self.active_fg + self.active_bg) < self.max_concurrency

    def can_grant_bg(self) -> bool:
        if (self.active_fg + self.active_bg) >= self.max_concurrency:
            return False
        if self.active_bg >= 1:
            return False
        q_fg = self.queued_fg
        if self.max_concurrency <= 1:
            return self.active_fg == 0 and q_fg == 0
        if q_fg > 0:
            return False
        return (self.active_fg + q_fg) < 2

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
    """Global account-keyed priority queue protecting shared provider concurrency limits.

    Rules:
    - Foreground lane may occupy up to ``max_concurrency`` slots (default 3 live, 1 shadow).
    - Background lane is capped at 1 active slot and yields whenever ``>=2`` foreground
      requests are active/waiting (or ``>=1`` when ``max_concurrency == 1``).
    - Waiter cancellation cleans up without ever leaking a permit.
    - 429 retry helper releases the slot BEFORE sleeping with jitter (2.0-5.0s).
    """

    def __init__(
        self,
        max_concurrency: int = 3,
        *,
        default_provider_key: str = "chat",
        jitter_range: tuple[float, float] = (2.0, 5.0),
    ) -> None:
        self._default_max_concurrency = max(1, int(max_concurrency))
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
        max_concurrency: int,
        *,
        provider_key: str | None = None,
    ) -> None:
        new_max = max(1, int(max_concurrency))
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
    ) -> AsyncIterator[None]:
        """Acquire a concurrency slot with cancel-safe waiter cleanup."""
        bucket = self._get_bucket(provider_key)
        bucket._prune_waiters()

        acquired = False
        if lane == "foreground":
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
                await fut
                acquired = True
            except BaseException:
                if fut.done() and not fut.cancelled():
                    self._release(bucket, lane)
                else:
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
    ) -> T:
        """Execute ``fn`` under a scheduler slot, releasing the permit before backoff."""
        bucket = self._get_bucket(provider_key)
        attempt = 0
        transient_attempt = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError("Request cancelled before slot acquisition")

            # Respect active provider cooldown BEFORE holding a permit.
            remaining = bucket.cooldown_until - time.monotonic()
            if remaining > 0:
                await self._sleep_interruptible(remaining, cancel_event)

            try:
                async with self.acquire(lane=lane, provider_key=provider_key):
                    return await fn()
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
                    if attempt >= max_retries:
                        raise
                    # Permit is already released by exiting `async with self.acquire(...)`!
                    attempt += 1
                    delay = self.record_429(provider_key=provider_key, cooldown_s=retry_after)
                    await self._sleep_interruptible(delay, cancel_event)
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
                        await self._sleep_interruptible(delay, cancel_event)
                        continue

                raise

    def snapshot(self, provider_key: str | None = None) -> SchedulerSnapshot:
        return self._get_bucket(provider_key).snapshot()

    def all_snapshots(self) -> dict[str, SchedulerSnapshot]:
        return {k: b.snapshot() for k, b in self._buckets.items()}

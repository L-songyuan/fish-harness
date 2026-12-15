"""Codex-style SQ/EQ SessionActor, zero-LLM Pre-Gate, adaptive debounce & async EQ delivery."""

from __future__ import annotations

import asyncio
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal, Sequence

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop, TurnOutcome
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
    InboundEvent,
    SessionEvent,
    SessionKey,
)

BubbleSenderFn = Callable[
    [SessionKey, BubbleSpec, bool],
    Awaitable[DeliveryReceipt],
]


@dataclass(frozen=True)
class PreGateDecision:
    """Deterministic zero-LLM social pre-gate outcome."""

    action: Literal["ignore", "passive_buffer", "wake"]
    reason: str
    debounce_s: float = 0.0
    counts_towards_ambient_budget: bool = False


def evaluate_pre_gate(
    event: InboundEvent,
    config: HarnessConfig,
    *,
    ambient_turn_times: Sequence[float] = (),
    now_mono: float | None = None,
) -> PreGateDecision:
    """Deterministic zero-LLM inbound pre-gate enforcing peer-bot isolation & wake rules."""
    if event.sender_role == "self" or event.sender_id == config.bot_qq:
        return PreGateDecision(action="ignore", reason="self_message")

    group_id = event.session_key.chat_id if event.session_key.is_group else None

    if event.sender_role == "peer_bot" or config.is_peer_bot(event.sender_id, group_id):
        return PreGateDecision(action="passive_buffer", reason="peer_bot_passive")

    if event.session_key.is_private:
        delay = (
            config.debounce_bare_image_seconds
            if event.is_bare_visual
            else config.debounce_private_seconds
        )
        return PreGateDecision(action="wake", reason="private_chat", debounce_s=delay)

    if config.group_chat_paused:
        if event.sender_role == "owner" and event.mentions_bot:
            return PreGateDecision(
                action="wake",
                reason="owner_at_while_paused",
                debounce_s=config.debounce_at_bot_seconds,
            )
        return PreGateDecision(action="passive_buffer", reason="group_paused")

    if event.mentions_bot:
        delay = (
            config.debounce_bare_image_seconds
            if event.is_bare_visual
            else config.debounce_at_bot_seconds
        )
        return PreGateDecision(action="wake", reason="at_bot", debounce_s=delay)

    if event.quote is not None and (
        event.quote.sender_role == "self" or event.quote.sender_id == config.bot_qq
    ):
        delay = (
            config.debounce_bare_image_seconds
            if event.is_bare_visual
            else config.debounce_at_bot_seconds
        )
        return PreGateDecision(action="wake", reason="reply_to_bot", debounce_s=delay)

    if config.group_image_auto_analyze and event.has_photo:
        delay = (
            config.debounce_bare_image_seconds
            if event.is_bare_visual
            else config.debounce_group_seconds
        )
        return PreGateDecision(action="wake", reason="human_group_photo", debounce_s=delay)

    if event.is_sticker_only:
        return PreGateDecision(action="passive_buffer", reason="ambient_sticker_only")

    # Direct text alias mention (e.g. calling the bot's configured nickname in group).
    text_stripped = event.text.strip()
    if text_stripped and any(alias and alias in text_stripped for alias in config.alias_names):
        return PreGateDecision(
            action="wake",
            reason="name_mentioned",
            debounce_s=config.debounce_group_seconds,
        )

    if config.group_talk_value <= 0.0:
        return PreGateDecision(action="passive_buffer", reason="ambient_talk_disabled")

    now = now_mono if now_mono is not None else time.monotonic()
    window = max(1.0, config.ambient_rate_window_seconds)
    recent_count = sum(1 for ts in ambient_turn_times if (now - ts) <= window)
    effective_budget = max(1, int(round(config.ambient_rate_max_turns * min(1.0, config.group_talk_value))))
    if recent_count >= effective_budget:
        return PreGateDecision(action="passive_buffer", reason="ambient_rate_limited")

    return PreGateDecision(
        action="wake",
        reason="ambient_human_group",
        debounce_s=config.debounce_group_seconds,
        counts_towards_ambient_budget=True,
    )


async def _default_shadow_sender(
    session_key: SessionKey,
    bubble: BubbleSpec,
    outbound_enabled: bool,
) -> DeliveryReceipt:
    """Safe default sender when no OneBot gateway is attached (shadow / dry-run)."""
    del session_key
    return DeliveryReceipt(
        bubble_index=0,
        status="dry_run" if not outbound_enabled else "sent",
        msg_id=None,
        text_preview=bubble.text[:120],
        timestamp=time.time(),
    )


@dataclass
class DeliveryOutcome:
    """Exact committed result of an EQ outbound delivery job."""

    receipts: list[DeliveryReceipt]
    first_bubble_shipped: bool
    aborted: bool


class OutboundDeliveryWorker:
    """Async EQ bubble pacing & delivery worker decoupled from the AgentLoop."""

    def __init__(
        self,
        config: HarnessConfig,
        sender: BubbleSenderFn | None = None,
        *,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        pre_first_bubble_delay_s: float = 0.0,
    ) -> None:
        self.config = config
        self.sender: BubbleSenderFn = sender or _default_shadow_sender
        self._sleep_fn = sleep_fn or asyncio.sleep
        self.pre_first_bubble_delay_s = max(0.0, float(pre_first_bubble_delay_s))

    async def _interruptible_delay(
        self,
        delay_s: float,
        abort_event: asyncio.Event,
    ) -> bool:
        if abort_event.is_set():
            return True
        if delay_s <= 0:
            return abort_event.is_set()
        sleep_task = asyncio.create_task(self._sleep_fn(delay_s))
        abort_task = asyncio.create_task(abort_event.wait())
        try:
            _, pending = await asyncio.wait(
                {sleep_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
                try:
                    await p
                except BaseException:
                    pass
            return abort_event.is_set()
        finally:
            for t in (sleep_task, abort_task):
                if not t.done():
                    t.cancel()
                    try:
                        await t
                    except BaseException:
                        pass

    async def deliver(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        *,
        outbound_enabled: bool,
        abort_event: asyncio.Event,
        on_first_shipped: Callable[[], None] | None = None,
    ) -> DeliveryOutcome:
        """Deliver bubbles with natural human pacing, supporting pre/post-bubble-0 abort."""
        receipts: list[DeliveryReceipt] = []
        first_shipped = False
        aborted = False

        if not bubbles:
            return DeliveryOutcome(receipts=[], first_bubble_shipped=False, aborted=False)

        for idx, bubble in enumerate(bubbles):
            delay_s = (
                self.pre_first_bubble_delay_s
                if idx == 0
                else random.uniform(
                    min(self.config.bubble_delay_min_s, self.config.bubble_delay_max_s),
                    max(self.config.bubble_delay_min_s, self.config.bubble_delay_max_s),
                )
            )
            if await self._interruptible_delay(delay_s, abort_event):
                aborted = True
                for rem_idx in range(idx, len(bubbles)):
                    receipts.append(
                        DeliveryReceipt(
                            bubble_index=rem_idx,
                            status="aborted",
                            text_preview=bubbles[rem_idx].text[:120],
                            timestamp=time.time(),
                        )
                    )
                break

            if idx == 0 and on_first_shipped is not None:
                on_first_shipped()

            try:
                raw_receipt = await self.sender(session_key, bubble, outbound_enabled)
                receipt = raw_receipt.model_copy(
                    update={
                        "bubble_index": idx,
                        "text_preview": raw_receipt.text_preview or bubble.text[:120],
                        "timestamp": raw_receipt.timestamp or time.time(),
                    }
                )
            except Exception as exc:
                receipt = DeliveryReceipt(
                    bubble_index=idx,
                    status="failed",
                    text_preview=bubble.text[:120],
                    error=f"{type(exc).__name__}: {exc}",
                    timestamp=time.time(),
                )

            receipts.append(receipt)
            if idx == 0 and receipt.status in ("sent", "dry_run"):
                first_shipped = True

        return DeliveryOutcome(
            receipts=receipts,
            first_bubble_shipped=first_shipped,
            aborted=aborted,
        )


class SessionActor:
    """Codex-style per-session SQ/EQ actor with adaptive debounce, live steering & peer-bot isolation."""

    def __init__(
        self,
        session_key: SessionKey,
        config: HarnessConfig,
        agent_loop: AgentLoop,
        delivery_worker: OutboundDeliveryWorker | None = None,
        *,
        passive_buffer_maxlen: int = 24,
        on_turn_finished: Callable[[SessionKey, TurnOutcome, DeliveryOutcome | None], Awaitable[None] | None] | None = None,
        clock_fn: Callable[[], float] | None = None,
        check_stale_wall_clock: bool = True,
    ) -> None:
        self.session_key = session_key
        self.config = config
        self.agent_loop = agent_loop
        self.delivery_worker = delivery_worker or OutboundDeliveryWorker(config)
        self._on_turn_finished = on_turn_finished
        self._clock_fn = clock_fn or time.time
        self._check_stale_wall_clock = check_stale_wall_clock

        self._passive_buffer: deque[InboundEvent] = deque(maxlen=passive_buffer_maxlen)
        self._known_peer_bot_msg_ids: deque[str] = deque(maxlen=256)

        self._pending_burst: list[InboundEvent] = []
        self._pending_reasons: list[str] = []
        self._burst_started_mono: float | None = None
        self._debounce_handle: asyncio.TimerHandle | None = None

        self._ambient_turn_times: deque[float] = deque(maxlen=64)

        self._active_turn_task: asyncio.Task[None] | None = None
        self._active_cancel_event: asyncio.Event | None = None
        self._active_turn_batch: list[InboundEvent] = []
        self._active_turn_speakers: set[str] = set()
        self._active_delivery_task: asyncio.Task[None] | None = None
        self._active_delivery_abort: asyncio.Event | None = None
        self._first_bubble_shipped: bool = False
        self._last_activity_ts: float = time.time()
        self._closed: bool = False

    @property
    def last_activity_ts(self) -> float:
        return self._last_activity_ts

    @property
    def is_busy(self) -> bool:
        turn_running = self._active_turn_task is not None and not self._active_turn_task.done()
        eq_running = self._active_delivery_task is not None and not self._active_delivery_task.done()
        return turn_running or eq_running or bool(self._pending_burst)

    def _is_stale_event(self, event: InboundEvent, now_wall: float) -> bool:
        if not self._check_stale_wall_clock or event.timestamp <= 0:
            return False
        return (now_wall - event.timestamp) > self.config.stale_message_cutoff_seconds

    def enqueue(self, event: InboundEvent) -> PreGateDecision:
        """Accept an inbound event into SQ, run zero-LLM Pre-Gate, and handle debounce/steering."""
        if self._closed:
            return PreGateDecision(action="ignore", reason="actor_closed")

        now_wall = self._clock_fn()
        now_mono = time.monotonic()
        self._last_activity_ts = now_wall

        group_id = self.session_key.chat_id if self.session_key.is_group else None
        if event.sender_role == "peer_bot" or self.config.is_peer_bot(event.sender_id, group_id):
            self._known_peer_bot_msg_ids.append(event.msg_id)

        decision = evaluate_pre_gate(
            event,
            self.config,
            ambient_turn_times=self._ambient_turn_times,
            now_mono=now_mono,
        )

        if decision.action == "ignore":
            return decision

        if decision.action == "passive_buffer":
            self._passive_buffer.append(event)
            return decision

        if self._is_stale_event(event, now_wall):
            self._passive_buffer.append(event)
            return PreGateDecision(action="passive_buffer", reason="stale_event_buffered")

        if decision.counts_towards_ambient_budget:
            self._ambient_turn_times.append(now_mono)

        same_speaker_followup = (
            self.session_key.is_private
            or event.sender_id in self._active_turn_speakers
        )
        turn_running = self._active_turn_task is not None and not self._active_turn_task.done()
        eq_running = self._active_delivery_task is not None and not self._active_delivery_task.done()

        if turn_running and same_speaker_followup and self._active_cancel_event is not None:
            self._active_cancel_event.set()
            if self._active_turn_batch:
                existing_ids = {e.msg_id for e in self._pending_burst}
                merged = [e for e in self._active_turn_batch if e.msg_id not in existing_ids]
                self._pending_burst = [*merged, *self._pending_burst]
                self._active_turn_batch = []
        elif eq_running and same_speaker_followup and self._active_delivery_abort is not None:
            self._active_delivery_abort.set()
            if not self._first_bubble_shipped and self._active_turn_batch:
                existing_ids = {e.msg_id for e in self._pending_burst}
                merged = [e for e in self._active_turn_batch if e.msg_id not in existing_ids]
                self._pending_burst = [*merged, *self._pending_burst]
                self._active_turn_batch = []

        self._pending_burst.append(event)
        self._pending_reasons.append(decision.reason)
        if self._burst_started_mono is None:
            self._burst_started_mono = now_mono

        elapsed = now_mono - self._burst_started_mono
        remaining_cap = max(0.0, self.config.debounce_max_batch_seconds - elapsed)
        wait_s = min(decision.debounce_s, remaining_cap)
        self._schedule_debounce(wait_s)
        return decision

    def _schedule_debounce(self, wait_s: float) -> None:
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
            self._debounce_handle = None
        loop = asyncio.get_running_loop()
        self._debounce_handle = loop.call_later(max(0.0, wait_s), self._on_debounce_fired)

    def _on_debounce_fired(self) -> None:
        self._debounce_handle = None
        if self._closed or not self._pending_burst:
            return
        if (self._active_turn_task is not None and not self._active_turn_task.done()) or (
            self._active_delivery_task is not None and not self._active_delivery_task.done()
        ):
            self._schedule_debounce(0.05)
            return

        now_wall = time.time()
        passive_context = [
            ev
            for ev in self._passive_buffer
            if ev.timestamp <= 0 or (now_wall - ev.timestamp) <= 600.0
        ]
        self._passive_buffer.clear()

        burst = list(self._pending_burst)
        reasons = list(self._pending_reasons)
        self._pending_burst.clear()
        self._pending_reasons.clear()
        self._burst_started_mono = None

        seen: set[str] = set()
        combined: list[InboundEvent] = []
        for ev in sorted([*passive_context, *burst], key=lambda x: x.timestamp):
            if ev.msg_id and ev.msg_id in seen:
                continue
            if ev.msg_id:
                seen.add(ev.msg_id)
            combined.append(ev)

        trigger_reason = reasons[-1] if reasons else "inbound"
        self._active_turn_batch = list(burst)
        self._active_turn_speakers = {ev.sender_id for ev in burst if ev.sender_role != "peer_bot"}
        self._active_cancel_event = asyncio.Event()
        self._first_bubble_shipped = False
        self._active_turn_task = asyncio.create_task(
            self._run_turn_and_dispatch_eq(combined, trigger_reason, self._active_cancel_event)
        )

    async def _run_turn_and_dispatch_eq(
        self,
        batch: list[InboundEvent],
        trigger_reason: str,
        cancel_event: asyncio.Event,
    ) -> None:
        outcome: TurnOutcome | None = None
        try:
            outcome = await self.agent_loop.run_turn(
                self.session_key,
                batch,
                trigger_reason=trigger_reason,
                cancel_event=cancel_event,
                peer_bot_msg_ids=set(self._known_peer_bot_msg_ids),
            )
        except Exception:
            self._active_turn_batch = []
            self._active_turn_speakers.clear()
            return
        finally:
            self._active_turn_task = None

        if outcome.preempted:
            if self._pending_burst and self._debounce_handle is None:
                self._schedule_debounce(0.05)
            return

        if not outcome.bubbles:
            self._active_turn_batch = []
            self._active_turn_speakers.clear()
            if self._on_turn_finished is not None:
                res = self._on_turn_finished(self.session_key, outcome, None)
                if asyncio.iscoroutine(res):
                    await res
            if self._pending_burst and self._debounce_handle is None:
                self._schedule_debounce(0.05)
            return

        abort_ev = asyncio.Event()
        self._active_delivery_abort = abort_ev
        self._active_delivery_task = asyncio.create_task(
            self._run_eq_delivery(outcome, abort_ev)
        )

    async def _run_eq_delivery(
        self,
        outcome: TurnOutcome,
        abort_event: asyncio.Event,
    ) -> None:
        def _mark_first_shipped() -> None:
            self._first_bubble_shipped = True

        try:
            delivery = await self.delivery_worker.deliver(
                self.session_key,
                outcome.bubbles,
                outbound_enabled=self.config.outbound_enabled,
                abort_event=abort_event,
                on_first_shipped=_mark_first_shipped,
            )
        finally:
            self._active_delivery_task = None
            self._active_delivery_abort = None
            self._active_turn_batch = []
            self._active_turn_speakers.clear()

        outcome.trace.bubbles_delivered = [r.model_dump() for r in delivery.receipts]
        self.agent_loop.event_store.append(
            SessionEvent(
                session_key=self.session_key,
                kind="delivery_receipt",
                timestamp=time.time(),
                payload={
                    "trace_id": outcome.trace.trace_id,
                    "first_bubble_shipped": delivery.first_bubble_shipped,
                    "aborted": delivery.aborted,
                    "receipts": [r.model_dump() for r in delivery.receipts],
                },
                token_estimate=24,
            )
        )
        self.agent_loop.trace_bus.publish(
            "delivery_updated",
            {
                "trace_id": outcome.trace.trace_id,
                "session_key": self.session_key.canonical,
                "first_bubble_shipped": delivery.first_bubble_shipped,
                "aborted": delivery.aborted,
                "receipts": [r.model_dump() for r in delivery.receipts],
            },
        )
        if self._on_turn_finished is not None:
            res = self._on_turn_finished(self.session_key, outcome, delivery)
            if asyncio.iscoroutine(res):
                await res

        if self._pending_burst and self._debounce_handle is None:
            self._schedule_debounce(0.05)

    async def wait_idle(self, *, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (
                self._debounce_handle is None
                and not self._pending_burst
                and (self._active_turn_task is None or self._active_turn_task.done())
                and (self._active_delivery_task is None or self._active_delivery_task.done())
            ):
                return
            await asyncio.sleep(0.02)
        raise asyncio.TimeoutError(f"SessionActor {self.session_key} did not become idle within {timeout}s")

    async def close(self) -> None:
        self._closed = True
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
            self._debounce_handle = None
        if self._active_cancel_event is not None:
            self._active_cancel_event.set()
        if self._active_delivery_abort is not None:
            self._active_delivery_abort.set()
        for task in (self._active_turn_task, self._active_delivery_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except BaseException:
                    pass


class SessionManager:
    """Registry managing one Codex SQ/EQ SessionActor per canonical SessionKey."""

    def __init__(
        self,
        config: HarnessConfig,
        agent_loop: AgentLoop,
        delivery_worker: OutboundDeliveryWorker | None = None,
        *,
        on_turn_finished: Callable[[SessionKey, TurnOutcome, DeliveryOutcome | None], Awaitable[None] | None] | None = None,
    ) -> None:
        self.config = config
        self.agent_loop = agent_loop
        self.delivery_worker = delivery_worker or OutboundDeliveryWorker(config)
        self._on_turn_finished = on_turn_finished
        self._actors: dict[str, SessionActor] = {}

    def get_actor(self, session_key: SessionKey | str) -> SessionActor:
        sk = SessionKey.parse(session_key)
        actor = self._actors.get(sk.canonical)
        if actor is None:
            actor = SessionActor(
                session_key=sk,
                config=self.config,
                agent_loop=self.agent_loop,
                delivery_worker=self.delivery_worker,
                on_turn_finished=self._on_turn_finished,
            )
            self._actors[sk.canonical] = actor
        return actor

    def enqueue(self, event: InboundEvent) -> PreGateDecision:
        return self.get_actor(event.session_key).enqueue(event)

    def list_sessions(self) -> list[dict[str, Any]]:
        return [
            {
                "session_key": sk,
                "last_activity_ts": actor.last_activity_ts,
                "is_busy": actor.is_busy,
            }
            for sk, actor in sorted(self._actors.items())
        ]

    def active_session_keys(self) -> list[SessionKey]:
        return [SessionKey.parse(k) for k in self._actors]

    def last_activity_map(self) -> dict[str, float]:
        return {k: actor.last_activity_ts for k, actor in self._actors.items()}

    async def close_all(self) -> None:
        await asyncio.gather(*(actor.close() for actor in self._actors.values()), return_exceptions=True)

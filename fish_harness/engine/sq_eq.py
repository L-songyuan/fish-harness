"""Codex-style SQ/EQ SessionActor, zero-LLM Pre-Gate, adaptive debounce & async EQ delivery."""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Literal, Sequence

from fish_harness.config import HarnessConfig
from fish_harness.engine.conversation import (
    addressed_by_name,
    callback_note,
    question_recipient,
    separate_thread,
    visible_messages,
)
from fish_harness.engine.loop import AgentLoop, TurnOutcome
from fish_harness.engine.recall import RecallIndex
from fish_harness.engine.surface import (
    estimate_text_tokens,
    format_scheduled_task_trigger,
    format_turn_context,
)
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
    InboundEvent,
    SessionEvent,
    SessionKey,
    SurfaceCompaction,
    TurnTrace,
    strip_internal_tags,
)

if TYPE_CHECKING:
    from fish_harness.types import ScheduledTask

logger = logging.getLogger("fish_harness.engine.sq_eq")

_REASON_PRIORITY: dict[str, int] = {
    "owner_at_while_paused": 100,
    "private_chat": 95,
    "at_bot": 90,
    "reply_to_bot": 80,
    "name_mentioned": 70,
    "human_group_photo": 60,
    "answer_to_fish": 50,
    "ambient_human_group": 10,
}


def pick_highest_priority_reason(reasons: Sequence[str]) -> str:
    """Return the highest-priority trigger reason across a coalesced burst."""
    if not reasons:
        return "inbound"
    best = reasons[0]
    best_prio = _REASON_PRIORITY.get(best, 0)
    for reason in reasons[1:]:
        prio = _REASON_PRIORITY.get(reason, 0)
        if prio >= best_prio:
            best = reason
            best_prio = prio
    return best


def _supports_kwarg(fn: Any, kwarg: str) -> bool:
    """Check whether callable accepts keyword argument `kwarg` or `**kwargs`."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.name == kwarg or param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return False

BubbleSenderFn = Callable[
    [SessionKey, BubbleSpec, bool],
    Awaitable[DeliveryReceipt],
]

ForwardSenderFn = Callable[
    [SessionKey, Sequence[BubbleSpec], str | None, bool],
    Awaitable[DeliveryReceipt],
]


_CODE_FENCE_OPEN_RE = re.compile(r"```[A-Za-z0-9_+-]*\r?\n")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def contains_code_block_or_table(text: str) -> bool:
    """Return True if text contains a fenced code block or a Markdown table."""
    if not text or not isinstance(text, str):
        return False
    if text.count("```") >= 2 or _CODE_FENCE_OPEN_RE.search(text):
        return True
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if "|" in line and _MD_TABLE_SEP_RE.match(line):
            prev_has_pipe = idx > 0 and "|" in lines[idx - 1]
            next_has_pipe = idx + 1 < len(lines) and "|" in lines[idx + 1]
            if prev_has_pipe or next_has_pipe:
                return True
    return False


def _is_voice_bubble(bubble: BubbleSpec) -> bool:
    return bool(bubble.voice_bytes or bubble.voice_path)


def _is_valid_qq_uid(uid: Any) -> bool:
    s = str(uid or "").strip()
    return s.isascii() and s.isdecimal() and int(s) > 0


def _filter_group_mention_uids(
    session_key: SessionKey,
    raw_uids: Sequence[str],
    config: HarnessConfig,
) -> list[str]:
    """Filter mention UIDs for group chats, strictly excluding bot_qq and peer bots (Contract C2)."""
    if not session_key.is_group or not raw_uids:
        return []
    bot_qq = str(config.bot_qq or "").strip()
    peer_ids = config.peer_bot_ids_for_group(session_key.chat_id) | config.all_peer_bot_ids()
    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_uids:
        uid = str(raw or "").strip()
        if not _is_valid_qq_uid(uid) or uid in seen or uid == bot_qq or uid in peer_ids:
            continue
        seen.add(uid)
        result.append(uid)
    return result


def _enforce_scheduled_group_mentions(
    bubbles: list[BubbleSpec],
    required_uids: Sequence[str],
    *,
    session_key: SessionKey,
    config: HarnessConfig,
) -> list[BubbleSpec]:
    """Guarantee the first deliverable group reminder bubble carries all safe mention UIDs."""
    if not session_key.is_group or not bubbles:
        return bubbles
    safe_required = _filter_group_mention_uids(session_key, required_uids, config)
    if not safe_required:
        return bubbles

    bot_qq = str(config.bot_qq or "").strip()
    peer_ids = config.peer_bot_ids_for_group(session_key.chat_id) | config.all_peer_bot_ids()

    target_idx: int | None = None
    for idx, b in enumerate(bubbles):
        if not _is_voice_bubble(b) and (bool(b.text.strip()) or bool(b.image_path)):
            target_idx = idx
            break
    if target_idx is None:
        for idx, b in enumerate(bubbles):
            if not _is_voice_bubble(b):
                target_idx = idx
                break

    if target_idx is None:
        return [BubbleSpec(text="⏰ 定时提醒：", at_user_ids=list(safe_required)), *bubbles]

    target = bubbles[target_idx]
    merged: list[str] = list(safe_required)
    seen = set(merged)
    for raw in target.at_user_ids:
        uid = str(raw or "").strip()
        if not uid or uid in seen or uid == bot_qq or uid in peer_ids:
            continue
        if uid == "all" or _is_valid_qq_uid(uid):
            seen.add(uid)
            merged.append(uid)

    updated = list(bubbles)
    updated[target_idx] = target.model_copy(update={"at_user_ids": merged})
    return updated


def detect_forward_trigger_reason(
    bubbles: Sequence[BubbleSpec],
    config: HarnessConfig,
    *,
    allow_auto_forward: bool = True,
) -> str:
    """Return the trigger reason string if bubbles should be packed into ONE merged forward card, else ''."""
    if not getattr(config, "long_reply_forward_enabled", True):
        return ""

    eligible: list[tuple[BubbleSpec, str]] = []
    for bubble in bubbles:
        if _is_voice_bubble(bubble):
            continue
        cleaned = strip_internal_tags(bubble.text)
        if cleaned or bubble.image_path or bubble.emoji_id:
            eligible.append((bubble, cleaned))

    if not eligible:
        return ""

    if any(b.as_forward for b, _ in eligible):
        return "explicit"

    if not allow_auto_forward:
        return ""

    if getattr(config, "long_reply_forward_on_code_or_table", True):
        if any(contains_code_block_or_table(cleaned) for _, cleaned in eligible if cleaned):
            return "code_or_table"

    total_chars = sum(len(cleaned) for _, cleaned in eligible)
    text_bubble_count = sum(1 for _, cleaned in eligible if cleaned)
    total_lines = sum(
        len([ln for ln in cleaned.splitlines() if ln.strip()])
        for _, cleaned in eligible
        if cleaned
    )

    char_threshold = max(1, int(getattr(config, "long_reply_forward_char_threshold", 360)))
    bubble_threshold = max(1, int(getattr(config, "long_reply_forward_bubble_threshold", 5)))
    line_threshold = max(1, int(getattr(config, "long_reply_forward_line_threshold", 10)))

    if total_chars >= char_threshold:
        return "char_threshold"
    if text_bubble_count >= bubble_threshold:
        return "bubble_threshold"
    if total_lines >= line_threshold:
        return "line_threshold"
    return ""


def should_deliver_as_forward(
    bubbles: Sequence[BubbleSpec],
    config: HarnessConfig,
) -> bool:
    """Return True when bubbles should be packed into ONE merged QQ forward card."""
    return bool(detect_forward_trigger_reason(bubbles, config))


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
    last_ambient_reply_mono: float | None = None,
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

    # Rendered @-names, card titles, face labels and forwarded text aren't
    # calls to the bot. Only match the actual sender's own text segments.
    if event.raw_segments:
        authored = (
            str(data.get("text") or data.get("content") or "").strip()
            for seg in event.raw_segments if seg.get("type") in ("text", "markdown")
            if isinstance(data := seg.get("data"), dict)
        )
    else:
        authored = () if event.mentioned_ids or event.is_forward else (event.text.strip(),)
    if any(text and addressed_by_name(text, config.alias_names) for text in authored):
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

    cooldown_s = max(0.0, float(getattr(config, "ambient_post_reply_cooldown_s", 0.0) or 0.0))
    if (
        cooldown_s > 0.0
        and last_ambient_reply_mono is not None
        and (now - float(last_ambient_reply_mono)) < cooldown_s
    ):
        return PreGateDecision(action="passive_buffer", reason="ambient_post_reply_cooldown")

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


async def _default_shadow_forward_sender(
    session_key: SessionKey,
    bubbles: Sequence[BubbleSpec],
    title: str | None,
    outbound_enabled: bool,
) -> DeliveryReceipt:
    """Safe default merged-forward sender when no OneBot gateway is attached."""
    del session_key
    eff_title = title or next((b.forward_title for b in bubbles if b.forward_title), None) or "详细回复"
    return DeliveryReceipt(
        bubble_index=0,
        status="dry_run" if not outbound_enabled else "sent",
        msg_id=None,
        text_preview=f"[合并转发:{eff_title}]"[:120],
        timestamp=time.time(),
        mode="forward",
        node_count=len(bubbles),
    )


@dataclass
class DeliveryOutcome:
    """Exact committed result of an EQ outbound delivery job."""

    receipts: list[DeliveryReceipt]
    first_bubble_shipped: bool
    aborted: bool
    mode: str = "normal"
    forward_trigger_reason: str = ""
    fell_back_to_normal: bool = False
    duration_ms: float = 0.0
    error: str | None = None


class OutboundDeliveryWorker:
    """Async EQ bubble pacing & delivery worker decoupled from the AgentLoop."""

    def __init__(
        self,
        config: HarnessConfig,
        sender: BubbleSenderFn | None = None,
        *,
        forward_sender: ForwardSenderFn | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        pre_first_bubble_delay_s: float = 0.0,
    ) -> None:
        self.config = config
        self.sender: BubbleSenderFn = sender or _default_shadow_sender
        if forward_sender is not None:
            self.forward_sender: ForwardSenderFn | None = forward_sender
        elif sender is None:
            self.forward_sender = _default_shadow_forward_sender
        else:
            self.forward_sender = None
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

    def _inter_bubble_delay_s(self, bubble: BubbleSpec) -> float:
        # Short reactions arrive faster than substantial follow-ups. Never add a
        # first-token sleep or exceed the operator's configured pacing range.
        lo, hi = sorted((self.config.bubble_delay_min_s, self.config.bubble_delay_max_s))
        weight = min(len(bubble.text.strip()) / 60, 1.0)
        return lo + (hi - lo) * (0.75 * weight + random.uniform(0, 0.25))

    async def _deliver_bubbles_normally(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        *,
        outbound_enabled: bool,
        abort_event: asyncio.Event,
        on_first_shipped: Callable[[], None] | None = None,
        start_index: int = 0,
        skip_first_delay: bool = False,
        use_inter_bubble_delay_on_first: bool = False,
        is_current: Callable[[], bool] | None = None,
    ) -> tuple[list[DeliveryReceipt], bool, bool]:
        receipts: list[DeliveryReceipt] = []
        first_shipped = False
        aborted = False

        for offset, bubble in enumerate(bubbles):
            bubble_idx = start_index + offset
            if offset == 0:
                if skip_first_delay:
                    delay_s = 0.0
                elif use_inter_bubble_delay_on_first:
                    delay_s = self._inter_bubble_delay_s(bubble)
                else:
                    delay_s = self.pre_first_bubble_delay_s
            else:
                delay_s = self._inter_bubble_delay_s(bubble)

            if await self._interruptible_delay(delay_s, abort_event) or (is_current and not is_current()):
                aborted = True
                for rem_offset in range(offset, len(bubbles)):
                    receipts.append(
                        DeliveryReceipt(
                            bubble_index=start_index + rem_offset,
                            status="aborted",
                            text_preview=bubbles[rem_offset].text[:120],
                            timestamp=time.time(),
                        )
                    )
                break

            if offset == 0 and on_first_shipped is not None:
                on_first_shipped()

            try:
                raw_receipt = await self.sender(session_key, bubble, outbound_enabled)
                receipt = raw_receipt.model_copy(
                    update={
                        "bubble_index": bubble_idx,
                        "text_preview": raw_receipt.text_preview or bubble.text[:120],
                        "timestamp": raw_receipt.timestamp or time.time(),
                    }
                )
            except Exception as exc:
                receipt = DeliveryReceipt(
                    bubble_index=bubble_idx,
                    status="failed",
                    text_preview=bubble.text[:120],
                    error=f"{type(exc).__name__}: {exc}",
                    timestamp=time.time(),
                )

            receipts.append(receipt)
            if offset == 0 and receipt.status in ("sent", "dry_run"):
                first_shipped = True

        return receipts, first_shipped, aborted

    async def deliver(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        *,
        outbound_enabled: bool,
        abort_event: asyncio.Event,
        on_first_shipped: Callable[[], None] | None = None,
        allow_auto_forward: bool = True,
        is_current: Callable[[], bool] | None = None,
    ) -> DeliveryOutcome:
        """Deliver bubbles with natural human pacing or ONE merged forward card for long replies."""
        if not bubbles:
            return DeliveryOutcome(receipts=[], first_bubble_shipped=False, aborted=False)

        dlv_t0 = time.perf_counter()
        fwd_reason = (
            detect_forward_trigger_reason(
                bubbles,
                self.config,
                allow_auto_forward=allow_auto_forward,
            )
            if self.forward_sender is not None
            else ""
        )
        if self.forward_sender is not None and fwd_reason:
            eligible_bubbles = [b for b in bubbles if not _is_voice_bubble(b)]
            voice_bubbles = [b for b in bubbles if _is_voice_bubble(b)]

            if await self._interruptible_delay(self.pre_first_bubble_delay_s, abort_event) or (
                is_current and not is_current()
            ):
                aborted_receipts = [
                    DeliveryReceipt(
                        bubble_index=idx,
                        status="aborted",
                        text_preview=b.text[:120],
                        timestamp=time.time(),
                    )
                    for idx, b in enumerate(bubbles)
                ]
                return DeliveryOutcome(
                    receipts=aborted_receipts,
                    first_bubble_shipped=False,
                    aborted=True,
                    mode="forward",
                    forward_trigger_reason=fwd_reason,
                    duration_ms=round((time.perf_counter() - dlv_t0) * 1000.0, 2),
                )

            if on_first_shipped is not None:
                on_first_shipped()

            forward_title = next((b.forward_title for b in eligible_bubbles if b.forward_title), None)
            try:
                raw_fwd = await self.forward_sender(
                    session_key,
                    eligible_bubbles,
                    forward_title,
                    outbound_enabled,
                )
            except Exception as exc:
                raw_fwd = DeliveryReceipt(
                    bubble_index=0,
                    status="failed",
                    text_preview=(forward_title or (eligible_bubbles[0].text if eligible_bubbles else ""))[:120],
                    error=f"{type(exc).__name__}: {exc}",
                    timestamp=time.time(),
                    mode="forward",
                    node_count=0,
                )

            # Automatic graceful fallback if forward RPC failed — never drop the user's answer.
            if raw_fwd.status == "failed":
                logger.warning(
                    "Merged forward delivery failed for %s (%s); falling back to normal bubble delivery",
                    session_key.canonical,
                    raw_fwd.error or "unknown",
                )
                fb_receipts, fb_first_shipped, fb_aborted = await self._deliver_bubbles_normally(
                    session_key,
                    bubbles,
                    outbound_enabled=outbound_enabled,
                    abort_event=abort_event,
                    on_first_shipped=None,
                    is_current=is_current,
                    start_index=0,
                    skip_first_delay=True,
                )
                return DeliveryOutcome(
                    receipts=fb_receipts,
                    first_bubble_shipped=fb_first_shipped,
                    aborted=fb_aborted,
                    mode="normal",
                    forward_trigger_reason=fwd_reason,
                    fell_back_to_normal=True,
                    duration_ms=round((time.perf_counter() - dlv_t0) * 1000.0, 2),
                    error=raw_fwd.error,
                )

            fwd_receipt = raw_fwd.model_copy(
                update={
                    "bubble_index": 0,
                    "mode": "forward",
                    "timestamp": raw_fwd.timestamp or time.time(),
                }
            )
            receipts: list[DeliveryReceipt] = [fwd_receipt]
            first_shipped = fwd_receipt.status in ("sent", "dry_run")
            aborted = False

            # Hard safety blocks (peer-bot target, wrong-account lock, unapproved session) fail closed.
            if fwd_receipt.status == "blocked":
                return DeliveryOutcome(
                    receipts=receipts,
                    first_bubble_shipped=False,
                    aborted=False,
                    mode="forward",
                    forward_trigger_reason=fwd_reason,
                    duration_ms=round((time.perf_counter() - dlv_t0) * 1000.0, 2),
                    error=fwd_receipt.error,
                )

            if voice_bubbles:
                voice_receipts, voice_shipped, voice_aborted = await self._deliver_bubbles_normally(
                    session_key,
                    voice_bubbles,
                    outbound_enabled=outbound_enabled,
                    abort_event=abort_event,
                    on_first_shipped=None,
                    is_current=is_current,
                    start_index=len(receipts),
                    skip_first_delay=False,
                    use_inter_bubble_delay_on_first=True,
                )
                receipts.extend(voice_receipts)
                first_shipped = first_shipped or voice_shipped
                aborted = voice_aborted

            first_err = next((r.error for r in receipts if r.error), None)
            return DeliveryOutcome(
                receipts=receipts,
                first_bubble_shipped=first_shipped,
                aborted=aborted,
                mode="forward",
                forward_trigger_reason=fwd_reason,
                duration_ms=round((time.perf_counter() - dlv_t0) * 1000.0, 2),
                error=first_err,
            )

        receipts, first_shipped, aborted = await self._deliver_bubbles_normally(
            session_key,
            bubbles,
            outbound_enabled=outbound_enabled,
            abort_event=abort_event,
            on_first_shipped=on_first_shipped,
            is_current=is_current,
            start_index=0,
            skip_first_delay=False,
        )
        first_err = next((r.error for r in receipts if r.error), None)
        return DeliveryOutcome(
            receipts=receipts,
            first_bubble_shipped=first_shipped,
            aborted=aborted,
            mode="normal",
            duration_ms=round((time.perf_counter() - dlv_t0) * 1000.0, 2),
            error=first_err,
        )

    async def enqueue_and_deliver(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        *,
        outbound_enabled: bool,
        abort_event: asyncio.Event | None = None,
        on_first_shipped: Callable[[], None] | None = None,
        allow_auto_forward: bool = True,
        is_current: Callable[[], bool] | None = None,
    ) -> DeliveryOutcome:
        """Convenience wrapper around :meth:`deliver` for direct EQ delivery calls."""
        return await self.deliver(
            session_key,
            bubbles,
            outbound_enabled=outbound_enabled,
            abort_event=abort_event if abort_event is not None else asyncio.Event(),
            on_first_shipped=on_first_shipped,
            allow_auto_forward=allow_auto_forward,
            is_current=is_current,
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
        preempt_grace_window_s: float = 8.0,
        telemetry: Any = None,
    ) -> None:
        self.session_key = session_key
        self.config = config
        self.agent_loop = agent_loop
        self.delivery_worker = delivery_worker or OutboundDeliveryWorker(config)
        self._on_turn_finished = on_turn_finished
        self._clock_fn = clock_fn or time.time
        self._check_stale_wall_clock = check_stale_wall_clock
        self._preempt_grace_window_s = max(0.0, float(preempt_grace_window_s))
        self.telemetry = telemetry if telemetry is not None else getattr(agent_loop, "telemetry", None)

        self._passive_buffer: deque[InboundEvent] = deque(maxlen=passive_buffer_maxlen)
        self._known_peer_bot_msg_ids: deque[str] = deque(maxlen=256)

        self._pending_burst: list[InboundEvent] = []
        self._pending_reasons: list[str] = []
        self._burst_started_mono: float | None = None
        self._pending_fire_at_mono: float | None = None
        self._debounce_handle: asyncio.TimerHandle | None = None

        self._ambient_turn_times: deque[float] = deque(maxlen=64)
        self._last_ambient_reply_mono: float | None = None
        self._awaiting_uid: str | None = None
        self._give_space: dict[str, tuple[str, float]] = {}  # sender -> (request message, expiry)
        self._reconsidering: bool = False

        self._active_turn_task: asyncio.Task[None] | None = None
        self._active_cancel_event: asyncio.Event | None = None
        self._active_cancel_reason: str = ""
        self._active_turn_trigger_reason: str = ""
        self._active_turn_in_round1_llm: bool = False
        self._active_turn_burst: list[InboundEvent] = []
        self._active_turn_passive: list[InboundEvent] = []
        self._active_turn_reasons: list[str] = []
        self._active_turn_speakers: set[str] = set()
        self._active_turn_committed: bool = False
        self._resuming_read = False
        self._active_turn_started_mono: float | None = None
        self._active_turn_ambient_ts: float | None = None
        self._active_delivery_task: asyncio.Task[None] | None = None
        self._active_delivery_abort: asyncio.Event | None = None
        load_recalls = getattr(getattr(agent_loop, "event_store", None), "recall_marks", None)
        self._recalls = RecallIndex(load_recalls(session_key) if load_recalls else ())
        self._active_history: Sequence[SessionEvent] = ()
        self._active_spans: Sequence[SurfaceCompaction] = ()
        self._active_turn_id = ""
        self._active_quote_ids: set[str] = set()
        self._awaiting_question_id: str | None = None
        self._first_bubble_shipped: bool = False
        self._last_bot_reply_wall_ts: float | None = None
        self._last_bot_reply_trace_id: str = ""
        self._last_activity_ts: float = time.time()
        self._closed: bool = False
        self._pending_scheduled: deque[
            tuple[Any, bool | None, asyncio.Future[TurnOutcome], Callable[[], bool] | None]
        ] = deque()
        self._active_turn_is_scheduled: bool = False

    @property
    def last_activity_ts(self) -> float:
        return self._last_activity_ts

    @property
    def is_busy(self) -> bool:
        turn_running = self._active_turn_task is not None and not self._active_turn_task.done()
        eq_running = self._active_delivery_task is not None and not self._active_delivery_task.done()
        return turn_running or eq_running or bool(self._pending_burst) or bool(self._pending_scheduled)

    def _is_stale_event(self, event: InboundEvent, now_wall: float) -> bool:
        if not self._check_stale_wall_clock or event.timestamp <= 0:
            return False
        return (now_wall - event.timestamp) > self.config.stale_message_cutoff_seconds

    def _emit_gate_telemetry(
        self,
        event: InboundEvent,
        *,
        action: str,
        reason: str,
        debounce_s: float,
        now_mono: float,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.telemetry is None:
            return
        window = max(1.0, self.config.ambient_rate_window_seconds)
        recent_count = sum(1 for ts in self._ambient_turn_times if (now_mono - ts) <= window)
        eff_budget = (
            max(1, int(round(self.config.ambient_rate_max_turns * min(1.0, self.config.group_talk_value))))
            if self.config.group_talk_value > 0.0
            else 0
        )
        self.telemetry.record_gate(
            session_key=self.session_key.canonical,
            msg_id=event.msg_id,
            sender_role=event.sender_role,
            action=action,
            reason=reason,
            debounce_s=debounce_s,
            pending_count=len(self._pending_burst),
            ambient_recent_count=recent_count,
            ambient_budget=eff_budget,
            extra=extra,
        )

    def _check_user_correction_telemetry(self, event: InboundEvent, now_wall: float) -> None:
        if self.telemetry is None or event.sender_role not in ("human", "owner"):
            return
        reply_ts = self._last_bot_reply_wall_ts
        reply_tid = self._last_bot_reply_trace_id
        if reply_ts is None and hasattr(self.agent_loop, "get_last_bot_reply"):
            info = self.agent_loop.get_last_bot_reply(self.session_key)
            if info is not None:
                reply_ts, reply_tid = info
        if reply_ts is None:
            return
        replies_to_bot = bool(
            event.quote is not None
            and (event.quote.sender_role == "self" or event.quote.sender_id == self.config.bot_qq)
        )
        self.telemetry.check_and_record_user_correction(
            session_key=self.session_key.canonical,
            text=event.text,
            sender_role=event.sender_role,
            preceding_trace_id=reply_tid,
            msg_id=event.msg_id,
            seconds_since_bot_reply=max(0.0, now_wall - reply_ts),
            mentions_bot=event.mentions_bot,
            replies_to_bot=replies_to_bot,
            is_private=self.session_key.is_private,
        )

    def recall(self, msg_id: str, sender_id: str) -> None:
        """Apply a verified notice without waking the model or mutating old events."""
        if self._closed or not msg_id or not sender_id or self._recalls.withdrawn(msg_id, sender_id):
            return
        mark = SessionEvent(
            session_key=self.session_key, kind="system_note", timestamp=self._clock_fn(),
            payload={"recall": {
                "msg_id": msg_id, "sender_id": sender_id, "own": sender_id == self.config.bot_qq,
            }},
        )
        index = RecallIndex([mark])
        if self._give_space.get(sender_id, (None,))[0] == msg_id:
            self._give_space.pop(sender_id, None)
        if sender_id == self.config.bot_qq and self._awaiting_question_id == msg_id:
            self._awaiting_uid = self._awaiting_question_id = None

        def filter_burst(burst: list[InboundEvent], reasons: list[str]) -> bool:
            changed = False
            keep, why = [], []
            for ev, reason in zip(burst, reasons, strict=True):
                clean = index.filter_inbound(ev)
                if clean is not ev:
                    changed = True
                if clean is None:
                    continue
                if clean is not ev and reason == "reply_to_bot":
                    gate = evaluate_pre_gate(
                        clean, self.config, ambient_turn_times=self._ambient_turn_times,
                        last_ambient_reply_mono=self._last_ambient_reply_mono,
                    )
                    if gate.action != "wake":
                        self._passive_buffer.append(clean)
                        continue
                    reason = gate.reason
                keep.append(clean)
                why.append(reason)
            burst[:], reasons[:] = keep, why
            return changed

        self._passive_buffer = deque(
            (clean for ev in self._passive_buffer if (clean := index.filter_inbound(ev)) is not None),
            maxlen=self._passive_buffer.maxlen,
        )
        if filter_burst(self._pending_burst, self._pending_reasons) and not self._pending_burst:
            self._reset_debounce()

        affected = filter_burst(self._active_turn_burst, self._active_turn_reasons)
        if any(index.filter_inbound(ev) is not ev for ev in self._active_turn_passive):
            affected = True
            self._active_turn_passive = [
                clean for ev in self._active_turn_passive if (clean := index.filter_inbound(ev)) is not None
            ]
        if (
            affected or msg_id in self._active_quote_ids or index.affects(self._active_history)
            or any(msg_id in span.source_msg_ids for span in self._active_spans)
        ):
            if self._active_turn_id:
                mark.payload["recall"]["affected_turn_id"] = self._active_turn_id
            self._active_cancel_reason = "recalled"
            if self._active_cancel_event:
                self._active_cancel_event.set()
            if self._active_delivery_abort:
                self._active_delivery_abort.set()
        self._recalls.add(msg_id, sender_id, own=sender_id == self.config.bot_qq,
                          turn_id=mark.payload["recall"].get("affected_turn_id"))
        self.agent_loop.event_store.append(mark)

    def _remember_history(
        self, events: Sequence[SessionEvent], turn_id: str, spans: Sequence[SurfaceCompaction]
    ) -> None:
        self._active_spans = spans
        self._active_history = events
        self._active_turn_id = turn_id

    def enqueue(self, event: InboundEvent) -> PreGateDecision:
        """Accept an inbound event into SQ, run zero-LLM Pre-Gate, and handle debounce/steering."""
        if self._closed:
            return PreGateDecision(action="ignore", reason="actor_closed")

        live_event = self._recalls.filter_inbound(event)
        if live_event is None:
            return PreGateDecision(action="ignore", reason="recalled_message")
        event = live_event
        now_wall = self._clock_fn()
        now_mono = time.monotonic()
        self._last_activity_ts = now_wall

        group_id = self.session_key.chat_id if self.session_key.is_group else None
        if event.sender_role == "peer_bot" or self.config.is_peer_bot(event.sender_id, group_id):
            self._known_peer_bot_msg_ids.append(event.msg_id)

        self._check_user_correction_telemetry(event, now_wall)

        decision = evaluate_pre_gate(
            event,
            self.config,
            ambient_turn_times=self._ambient_turn_times,
            now_mono=now_mono,
            last_ambient_reply_mono=self._last_ambient_reply_mono,
        )

        if event.sender_id in self._give_space:
            _, until = self._give_space[event.sender_id]
            if now_mono >= until or (
                decision.reason in ("at_bot", "reply_to_bot", "name_mentioned", "owner_at_while_paused")
                and not self._is_stale_event(event, now_wall)
            ):
                self._give_space.pop(event.sender_id)
            elif decision.reason in ("ambient_human_group", "human_group_photo", "ambient_post_reply_cooldown"):
                decision = PreGateDecision(action="passive_buffer", reason="speaker_requested_space")

        # Never override a quota, a pause, a peer block, or an explicit reply to someone else.
        # A delivered question grants one wake opportunity, not a recurring exemption.
        continuing_answer = any(
            reason == "answer_to_fish" and pending.sender_id == event.sender_id
            for pending, reason in zip(self._pending_burst, self._pending_reasons)
        )
        if (
            (continuing_answer or (self._awaiting_uid and self._awaiting_uid == event.sender_id))
            and event.sender_role in ("owner", "human")
            and not self._is_stale_event(event, now_wall)
        ):
            if (
                decision.reason == "ambient_post_reply_cooldown"
                and not event.mentioned_ids and not event.quote and not event.is_forward
                and event.text.strip() and self.config.outbound_enabled
            ):
                decision = PreGateDecision(
                    action="wake", reason="answer_to_fish",
                    debounce_s=self.config.debounce_group_seconds,
                    counts_towards_ambient_budget=True,
                )
            # A side conversation with a different member doesn't answer us.
            if not (event.mentioned_ids or event.quote) or event.mentions_bot or decision.reason == "reply_to_bot":
                self._awaiting_uid = self._awaiting_question_id = None

        if decision.action == "ignore":
            self._emit_gate_telemetry(
                event,
                action=decision.action,
                reason=decision.reason,
                debounce_s=0.0,
                now_mono=now_mono,
            )
            return decision

        if decision.action == "passive_buffer":
            self._passive_buffer.append(event)
            self._emit_gate_telemetry(
                event,
                action=decision.action,
                reason=decision.reason,
                debounce_s=0.0,
                now_mono=now_mono,
            )
            return decision

        if self._is_stale_event(event, now_wall):
            self._passive_buffer.append(event)
            stale_dec = PreGateDecision(action="passive_buffer", reason="stale_event_buffered")
            self._emit_gate_telemetry(
                event,
                action=stale_dec.action,
                reason=stale_dec.reason,
                debounce_s=0.0,
                now_mono=now_mono,
            )
            return stale_dec

        # Codex Live Steering: preempt in-flight LLM stream or pre-bubble-0 EQ delivery.
        # [P0-2] When an uncommitted ambient_human_group turn is awaiting Round-1 SSE (and not
        # reconsidering), a new human message queuing into _pending_burst would cause loop.py to
        # discard its emit_reply as `superseded` anyway — cancel the SSE stream immediately even
        # past preempt_grace_window_s so we free the concurrency slot and merge messages cleanly!
        separate = self.session_key.is_group and separate_thread(event, self._active_turn_burst)
        same_speaker_followup = (
            self.session_key.is_private
            or (not separate and event.sender_id in self._active_turn_speakers)
        )
        turn_running = self._active_turn_task is not None and not self._active_turn_task.done()
        eq_running = self._active_delivery_task is not None and not self._active_delivery_task.done()
        is_direct_over_ambient_cancel = (
            self._active_turn_trigger_reason == "ambient_human_group"
            and decision.reason in ("at_bot", "reply_to_bot", "owner_at_while_paused")
            # A resumed read has persisted input, but its first model call
            # can still yield without running a write or requeuing that input.
            and (not self._active_turn_committed or self._resuming_read)
            and self._active_turn_in_round1_llm
        )
        is_ambient_supersede_cancel = (
            self._active_turn_trigger_reason == "ambient_human_group"
            and not self._reconsidering
            and not separate
            and not self._active_turn_committed
            and self._active_turn_in_round1_llm
            and event.sender_role in ("human", "owner")
        )

        if not self._active_turn_is_scheduled and self._active_cancel_reason != "recalled":
            if (
                turn_running and self._active_cancel_event is not None
                and self._active_cancel_reason != "direct_preempt_ambient"
            ):
                turn_elapsed = (
                    (now_mono - self._active_turn_started_mono)
                    if self._active_turn_started_mono is not None
                    else 0.0
                )
                if is_direct_over_ambient_cancel:
                    # A direct request wins over ordinary follow-ups, regardless
                    # of speaker or grace window. Recall still takes precedence.
                    self._active_cancel_reason = "direct_preempt_ambient"
                    self._active_cancel_event.set()
                elif same_speaker_followup:
                    can_preempt = not self._active_turn_committed and (
                        turn_elapsed <= self._preempt_grace_window_s or is_ambient_supersede_cancel
                    )
                    if can_preempt:
                        # Signal cooperative cancellation; _run_turn_and_dispatch_eq rolls back
                        # uncommitted burst + passive_buffer only if Round 1 did not commit.
                        if turn_elapsed <= self._preempt_grace_window_s:
                            self._active_cancel_reason = "same_speaker_preempt"
                        else:
                            self._active_cancel_reason = "ambient_supersede"
                        self._active_cancel_event.set()
                    else:
                        logger.info(
                            "Skipping preemption for %s follow-up (committed=%s elapsed=%.2fs grace=%.2fs)",
                            self.session_key.canonical,
                            self._active_turn_committed,
                            turn_elapsed,
                            self._preempt_grace_window_s,
                        )
                        self._emit_gate_telemetry(
                            event,
                            action="preempt_skipped",
                            reason="preempt_skipped",
                            debounce_s=0.0,
                            now_mono=now_mono,
                            extra={
                                "elapsed_s": round(turn_elapsed, 3),
                                "grace_s": self._preempt_grace_window_s,
                                "committed": self._active_turn_committed,
                                "same_speaker": True,
                            },
                        )
                elif is_ambient_supersede_cancel:
                    self._active_cancel_reason = "ambient_supersede"
                    self._active_cancel_event.set()
            elif eq_running and same_speaker_followup and self._active_delivery_abort is not None:
                # Abort unsent bubbles in EQ; Turn 1 already committed inbound_batch,
                # so never re-merge _active_turn_burst into _pending_burst.
                self._active_delivery_abort.set()

        self._pending_burst.append(event)
        self._pending_reasons.append(decision.reason)
        if self._burst_started_mono is None:
            self._burst_started_mono = now_mono

        elapsed = now_mono - self._burst_started_mono
        remaining_cap = max(0.0, self.config.debounce_max_batch_seconds - elapsed)
        wait_s = min(decision.debounce_s, remaining_cap)
        self._pending_fire_at_mono = now_mono + wait_s
        self._emit_gate_telemetry(
            event,
            action=decision.action,
            reason=decision.reason,
            debounce_s=wait_s,
            now_mono=now_mono,
        )
        self._schedule_debounce(wait_s)
        return decision

    def _pause_interjections(self, sender: str, source_id: str) -> None:
        """Respect the speaker without silencing anyone or cancelling their existing reminders."""
        now = time.monotonic()
        self._give_space = {uid: entry for uid, entry in self._give_space.items() if entry[1] > now}
        self._give_space[sender] = (source_id, now + 300)
        if self._awaiting_uid == sender:
            self._awaiting_uid = self._awaiting_question_id = None

        # The speaker can already have continued during inference. Preserve
        # chronological order and resume on a later explicit call in the same burst.
        keep, reasons = [], []
        for ev, reason in zip(self._pending_burst, self._pending_reasons, strict=True):
            if ev.sender_id == sender and sender in self._give_space:
                if reason in ("ambient_human_group", "human_group_photo", "answer_to_fish"):
                    self._passive_buffer.append(ev)
                    continue
                self._give_space.pop(sender)
            keep.append(ev)
            reasons.append(reason)
        self._pending_burst, self._pending_reasons = keep, reasons
        if not keep:
            self._reset_debounce()

    def _reset_debounce(self) -> None:
        if self._debounce_handle:
            self._debounce_handle.cancel()
            self._debounce_handle = None
        self._burst_started_mono = self._pending_fire_at_mono = None

    def _schedule_debounce(self, wait_s: float) -> None:
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
            self._debounce_handle = None
        loop = asyncio.get_running_loop()
        self._debounce_handle = loop.call_later(max(0.0, wait_s), self._on_debounce_fired)

    def _maybe_start_next_scheduled(self) -> bool:
        """Launch the next queued scheduled task if the actor is currently idle."""
        if self._closed or not self._pending_scheduled:
            return False
        if (self._active_turn_task is not None and not self._active_turn_task.done()) or (
            self._active_delivery_task is not None and not self._active_delivery_task.done()
        ):
            return False

        # Defer any waiting human debounce until after the scheduled task finishes.
        if self._debounce_handle is not None:
            self._debounce_handle.cancel()
            self._debounce_handle = None

        task, dry_run_override, fut, is_current = self._pending_scheduled.popleft()
        self._active_turn_is_scheduled = True
        self._active_turn_trigger_reason = "scheduled_task"
        self._active_cancel_reason = ""
        self._active_turn_in_round1_llm = False
        self._active_turn_speakers = set()
        self._active_turn_committed = False
        self._active_turn_started_mono = time.monotonic()
        self._active_turn_ambient_ts = None
        self._active_cancel_event = asyncio.Event()
        self._first_bubble_shipped = False
        self._active_turn_task = asyncio.create_task(
            self._run_scheduled_task_turn(task, dry_run_override, fut, is_current)
        )
        return True

    async def enqueue_scheduled_task(
        self,
        task: Any,
        *,
        dry_run_override: bool | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> TurnOutcome:
        """Serialize a due scheduled task cleanly through this session actor (never preempted)."""
        if self._closed:
            raise RuntimeError(f"SessionActor {self.session_key.canonical} is closed")
        self._last_activity_ts = self._clock_fn()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[TurnOutcome] = loop.create_future()
        self._pending_scheduled.append((task, dry_run_override, fut, is_current))
        self._maybe_start_next_scheduled()
        return await fut

    def _schedule_pending_flush(self) -> None:
        """Schedule pending scheduled tasks or human burst when active work finishes."""
        if self._closed:
            return
        if (self._active_turn_task is not None and not self._active_turn_task.done()) or (
            self._active_delivery_task is not None and not self._active_delivery_task.done()
        ):
            return
        if self._maybe_start_next_scheduled():
            return
        if not self._pending_burst or self._debounce_handle is not None:
            return
        now_mono = time.monotonic()
        wait_s = max(0.0, (self._pending_fire_at_mono or now_mono) - now_mono)
        self._schedule_debounce(wait_s)

    def _set_active_trigger(self, reason: str) -> None:
        """Keep the actor and its budget aligned with the surviving messages."""
        self._active_turn_trigger_reason = reason
        self._active_turn_speakers = {
            ev.sender_id for ev in self._active_turn_burst if ev.sender_role != "peer_bot"
        }
        if reason not in ("ambient_human_group", "answer_to_fish"):
            self._refund_ambient_ts()
        elif self._active_turn_ambient_ts is None:
            self._active_turn_ambient_ts = time.monotonic()
            self._ambient_turn_times.append(self._active_turn_ambient_ts)

    def _refund_ambient_ts(self) -> None:
        target = self._active_turn_ambient_ts
        self._active_turn_ambient_ts = None
        if target is None:
            return
        items = list(self._ambient_turn_times)
        for idx in range(len(items) - 1, -1, -1):
            if items[idx] == target:
                items.pop(idx)
                self._ambient_turn_times = deque(items, maxlen=self._ambient_turn_times.maxlen)
                break

    def _clear_turn_context(self) -> None:
        self._active_history = ()
        self._active_spans = ()
        self._active_turn_id = ""
        self._active_quote_ids.clear()
        self._active_turn_burst = []
        self._active_turn_passive = []
        self._active_turn_reasons = []
        self._active_turn_trigger_reason = ""
        self._active_cancel_reason = ""
        self._active_turn_in_round1_llm = False
        self._active_turn_committed = False
        self._resuming_read = False
        self._active_turn_started_mono = None
        self._active_turn_ambient_ts = None

    def _restore_uncommitted_batch(self) -> None:
        """Restore burst, reasons, and passive buffer when preempted before DB commit."""
        if self._active_turn_passive:
            passive_seen = {ev.msg_id for ev in self._passive_buffer if ev.msg_id}
            restored_passive = [
                ev
                for ev in self._active_turn_passive
                if not ev.msg_id or ev.msg_id not in passive_seen
            ]
            self._passive_buffer = deque(
                [*restored_passive, *self._passive_buffer],
                maxlen=self._passive_buffer.maxlen,
            )

        if self._active_turn_burst:
            existing_ids = {ev.msg_id for ev in self._pending_burst if ev.msg_id}
            merged_events: list[InboundEvent] = []
            merged_reasons: list[str] = []
            for idx, ev in enumerate(self._active_turn_burst):
                if ev.msg_id and ev.msg_id in existing_ids:
                    continue
                if ev.msg_id:
                    existing_ids.add(ev.msg_id)
                merged_events.append(ev)
                reason = (
                    self._active_turn_reasons[idx]
                    if idx < len(self._active_turn_reasons)
                    else "inbound"
                )
                merged_reasons.append(reason)
            self._pending_burst = [*merged_events, *self._pending_burst]
            self._pending_reasons = [*merged_reasons, *self._pending_reasons]

    def _on_debounce_fired(self) -> None:
        self._debounce_handle = None
        if self._closed or not self._pending_burst:
            return
        # If an earlier turn or delivery is still winding down, let completion call
        # _schedule_pending_flush() directly instead of busy-polling every 50ms.
        if (self._active_turn_task is not None and not self._active_turn_task.done()) or (
            self._active_delivery_task is not None and not self._active_delivery_task.done()
        ):
            return

        now_wall = time.time()
        # Keep passive history visible without carrying an earlier @bot into
        # this turn's tool authorization. An active redelivery takes priority.
        active_ids = {ev.msg_id for ev in self._pending_burst if ev.msg_id}
        passive_context = [
            ev.model_copy(update={"context_only": True})
            for ev in self._passive_buffer
            if ev.msg_id not in active_ids and (ev.timestamp <= 0 or (now_wall - ev.timestamp) <= 600.0)
        ]
        self._passive_buffer.clear()

        burst = list(self._pending_burst)
        reasons = list(self._pending_reasons)
        self._pending_burst.clear()
        self._pending_reasons.clear()
        self._burst_started_mono = None
        self._pending_fire_at_mono = None

        seen: set[str] = set()
        combined: list[InboundEvent] = []
        for ev in sorted([*passive_context, *burst], key=lambda x: x.timestamp):
            if ev.msg_id and ev.msg_id in seen:
                continue
            if ev.msg_id:
                seen.add(ev.msg_id)
            combined.append(ev)

        trigger_reason = pick_highest_priority_reason(reasons)
        now_mono = time.monotonic()
        self._active_turn_burst = burst
        self._active_turn_passive = passive_context
        self._active_turn_reasons = reasons
        self._set_active_trigger(trigger_reason)
        self._active_cancel_reason = ""
        self._active_turn_in_round1_llm = False
        self._active_turn_committed = False
        self._active_turn_started_mono = now_mono

        cancel_event = asyncio.Event()
        self._active_cancel_event = cancel_event
        self._first_bubble_shipped = False
        self._active_turn_task = asyncio.create_task(
            self._run_turn_and_dispatch_eq(combined, trigger_reason, cancel_event)
        )

    async def _run_turn_and_dispatch_eq(
        self,
        batch: list[InboundEvent],
        trigger_reason: str,
        cancel_event: asyncio.Event,
    ) -> None:
        outcome: TurnOutcome | None = None

        def _mark_committed() -> None:
            if self._active_cancel_event is cancel_event:
                self._active_turn_committed = True

        def _set_round1_llm(active: bool) -> None:
            if self._active_cancel_event is cancel_event:
                self._active_turn_in_round1_llm = bool(active)

        run_kwargs: dict[str, Any] = {
            "trigger_reason": trigger_reason,
            "cancel_event": cancel_event,
            "peer_bot_msg_ids": set(self._known_peer_bot_msg_ids),
        }
        if _supports_kwarg(self.agent_loop.run_turn, "on_history_loaded"):
            run_kwargs["on_history_loaded"] = self._remember_history
        if _supports_kwarg(self.agent_loop.run_turn, "recall_index"):
            run_kwargs["recall_index"] = self._recalls
        if _supports_kwarg(self.agent_loop.run_turn, "on_inbound_committed"):
            run_kwargs["on_inbound_committed"] = _mark_committed
        if _supports_kwarg(self.agent_loop.run_turn, "cancel_reason_getter"):
            run_kwargs["cancel_reason_getter"] = lambda: self._active_cancel_reason
        if _supports_kwarg(self.agent_loop.run_turn, "on_llm_call_state"):
            run_kwargs["on_llm_call_state"] = _set_round1_llm
        # Only yield an unsolicited turn to a burst which will already run.
        # Passive messages (including other bots) cannot force another model call.
        if not self._reconsidering and _supports_kwarg(self.agent_loop.run_turn, "has_pending_human"):
            run_kwargs["has_pending_human"] = lambda: trigger_reason == "ambient_human_group" and any(
                ev.sender_role in ("human", "owner") and not separate_thread(ev, self._active_turn_burst)
                for ev in self._pending_burst
            )

        try:
            outcome = await self.agent_loop.run_turn(
                self.session_key,
                batch,
                **run_kwargs,
            )
            if (
                outcome.preempted and self._active_cancel_reason == "recalled"
                and outcome.inbound_committed and not outcome.write_started and self._active_turn_burst
                and not self._closed and _supports_kwarg(self.agent_loop.run_turn, "record_inbound_event")
            ):
                # A completed read already committed the input. Resume once
                # against the revised history, without replaying writes or
                # appending the surviving human messages a second time.
                cancel_event = asyncio.Event()
                self._active_cancel_event = cancel_event
                self._active_cancel_reason = ""
                trigger_reason = pick_highest_priority_reason(self._active_turn_reasons)
                self._set_active_trigger(trigger_reason)
                self._resuming_read = True
                run_kwargs.update(cancel_event=cancel_event, record_inbound_event=False, trigger_reason=trigger_reason)
                # On a resume error the finally block must still flush queued input.
                outcome = None
                outcome = await self.agent_loop.run_turn(
                    self.session_key, list(self._active_turn_burst), **run_kwargs,
                )
        except Exception:
            logger.exception(
                "Unhandled error in turn execution for %s (trigger=%s)",
                self.session_key.canonical,
                trigger_reason,
            )
            self._reconsidering = False
            self._refund_ambient_ts()
            self._clear_turn_context()
            self._active_turn_speakers.clear()
            return
        finally:
            self._active_turn_task = None
            self._active_cancel_event = None
            if outcome is None:
                self._schedule_pending_flush()

        if outcome.preempted or self._active_cancel_reason == "recalled":
            cancel_reason = self._active_cancel_reason
            self._refund_ambient_ts()
            if not outcome.inbound_committed:
                self._restore_uncommitted_batch()
            self._clear_turn_context()
            self._active_turn_speakers.clear()
            if cancel_reason == "ambient_supersede":
                self._reconsidering = True
            elif cancel_reason == "direct_preempt_ambient":
                self._reconsidering = False
            self._schedule_pending_flush()
            return

        # Let the next completed decision stand even in a continuously busy group.
        self._reconsidering = outcome.action_taken == "superseded"
        if trigger_reason in ("ambient_human_group", "answer_to_fish") and outcome.action_taken in (
            "superseded",
            "stay_silent",
            "stay_silent_empty",
        ):
            self._refund_ambient_ts()

        if not outcome.bubbles:
            pause = (outcome.terminal_payload or {}).get("give_space")
            if (
                pause and outcome.action_taken == "stay_silent" and self.session_key.is_group
                and not outcome.trace.shadow_mode and self.config.outbound_enabled
            ):
                self._pause_interjections(*pause)
            self._clear_turn_context()
            self._active_turn_speakers.clear()
            if self._on_turn_finished is not None:
                try:
                    res = self._on_turn_finished(self.session_key, outcome, None)
                    if asyncio.iscoroutine(res):
                        await res
                except Exception:
                    logger.exception(
                        "on_turn_finished hook failed for %s",
                        self.session_key.canonical,
                    )
            self._schedule_pending_flush()
            return

        # Keep the source batch through EQ so a recall can stop unsent bubbles.
        self._active_turn_committed = True

        self._active_quote_ids = {b.quote_msg_id for b in outcome.bubbles if b.quote_msg_id}
        abort_ev = asyncio.Event()
        self._active_delivery_abort = abort_ev
        self._active_delivery_task = asyncio.create_task(
            self._run_eq_delivery(outcome, abort_ev)
        )

    async def _run_scheduled_task_turn(
        self,
        task: Any,
        dry_run_override: bool | None,
        fut: asyncio.Future[TurnOutcome],
        is_current: Callable[[], bool] | None = None,
    ) -> None:
        now_wall = self._clock_fn()
        task_id = str(getattr(task, "task_id", "") or f"sched_{uuid.uuid4().hex[:8]}")
        task_dry_run_only = bool(getattr(task, "dry_run_only", False))
        if task_dry_run_only or self.session_key.chat_id.startswith("sandbox_"):
            effective_dry_run = True
        elif dry_run_override is not None:
            effective_dry_run = bool(dry_run_override)
        else:
            effective_dry_run = False
        effective_outbound = (not effective_dry_run) and bool(self.config.outbound_enabled)

        safe_mention_uids = _filter_group_mention_uids(
            self.session_key,
            getattr(task, "mention_user_ids", ()) or (),
            self.config,
        )
        trigger_xml = format_scheduled_task_trigger(
            task,
            mention_uids=safe_mention_uids,
            fired_at=now_wall,
        )
        trigger_event = InboundEvent(
            event_id=f"sched_{task_id}_{int(now_wall)}",
            msg_id=f"sched_{task_id}_{uuid.uuid4().hex[:8]}",
            session_key=self.session_key,
            timestamp=now_wall,
            sender_id="scheduler",
            sender_name="定时任务调度器",
            sender_role="system",
            text=trigger_xml,
            mentions_bot=False,
            mentioned_ids=list(safe_mention_uids),
            context_only=False,
        )

        outcome: TurnOutcome | None = None
        turn_exc: Exception | None = None

        def ensure_current() -> None:
            if fut.cancelled() or (is_current is not None and not is_current()):
                if outcome and outcome.bubbles:
                    self.agent_loop.event_store.append(SessionEvent(
                        session_key=self.session_key, kind="system_note", timestamp=time.time(),
                        payload={"turn_id": outcome.turn_id, "text": "上述定时提醒已取消，未向会话发送。"},
                    ))
                raise RuntimeError("scheduled task cancelled")

        try:
            ensure_current()
            try:
                hooks = {}
                if _supports_kwarg(self.agent_loop.run_turn, "on_history_loaded"):
                    hooks["on_history_loaded"] = self._remember_history
                if _supports_kwarg(self.agent_loop.run_turn, "cancel_reason_getter"):
                    hooks["cancel_reason_getter"] = lambda: self._active_cancel_reason
                outcome = await self.agent_loop.run_turn(
                    self.session_key,
                    [trigger_event],
                    trigger_reason="scheduled_task",
                    cancel_event=self._active_cancel_event,
                    outbound_enabled=effective_outbound,
                    peer_bot_msg_ids=set(self._known_peer_bot_msg_ids),
                    dry_run=effective_dry_run,
                    **hooks,
                )
            except Exception as exc:
                turn_exc = exc
                logger.exception(
                    "Scheduled task %s AgentLoop.run_turn failed for %s",
                    task_id,
                    self.session_key.canonical,
                )

            ensure_current()
            sched_cfg = getattr(self.config, "scheduler", None)
            fallback_enabled = bool(getattr(sched_cfg, "fallback_on_llm_error", True))
            has_error = (turn_exc is not None) or (
                outcome is not None
                and (
                    bool(getattr(outcome, "error", None))
                    or bool(outcome.trace.error)
                    or outcome.action_taken == "error"
                )
            )
            missing_bubbles = (
                outcome is not None
                and not outcome.bubbles
                and outcome.action_taken != "stay_silent"
            )

            if self._closed:
                raise asyncio.CancelledError()
            if fallback_enabled and (has_error or missing_bubbles or self._active_cancel_reason == "recalled"):
                # Use only the independent scheduled content after a recall.
                self._active_history = ()
                self._active_spans = ()
                self._active_turn_id = ""
                self._active_cancel_event = asyncio.Event()
                reminder_body = str(
                    getattr(task, "reminder_text", "") or getattr(task, "title", "") or "时间到了"
                ).strip()
                fallback_text = f"⏰ 定时提醒：{reminder_body}"
                fallback_bubble = BubbleSpec(
                    text=fallback_text,
                    at_user_ids=list(safe_mention_uids),
                )

                if outcome is None:
                    now_end = time.time()
                    fb_trace = TurnTrace(
                        trace_id=f"tr_sched_{uuid.uuid4().hex[:10]}",
                        session_key=self.session_key.canonical,
                        started_at=now_wall,
                        ended_at=now_end,
                        trigger_reason="scheduled_task",
                        inbound_msg_ids=[trigger_event.msg_id],
                        inbound_summary=[
                            {
                                "msg_id": trigger_event.msg_id,
                                "sender_id": trigger_event.sender_id,
                                "sender_name": trigger_event.display_name,
                                "sender_role": trigger_event.sender_role,
                                "text": trigger_event.text[:200],
                                "attachments": 0,
                                "mentions_bot": False,
                                "context_only": False,
                            }
                        ],
                        model=self.config.active_chat_provider.model,
                        effort=self.config.main_reasoning_effort,
                        action_taken="scheduled_fallback",
                        bubbles_emitted=[fallback_bubble.to_trace_dict()],
                        shadow_mode=not effective_outbound,
                        error=f"{type(turn_exc).__name__}: {turn_exc}" if turn_exc is not None else None,
                    )
                    outcome = TurnOutcome(
                        trace=fb_trace,
                        bubbles=[fallback_bubble],
                        action_taken="scheduled_fallback",
                        preempted=False,
                        inbound_committed=False,
                    )
                else:
                    outcome.bubbles = [fallback_bubble]
                    outcome.action_taken = "scheduled_fallback"
                    outcome.trace.action_taken = "scheduled_fallback"
                    outcome.trace.bubbles_emitted = [fallback_bubble.to_trace_dict()]

                outcome.turn_id = f"sched_fb_{task_id}"
                # Persist trigger + assistant turn so future turns know the reminder was delivered.
                if not outcome.inbound_committed:
                    turn_ctx_text = format_turn_context(
                        session_key=self.session_key,
                        now_ts=now_wall,
                        trigger_reason="scheduled_task",
                    )
                    self.agent_loop.event_store.append(
                        SessionEvent(
                            session_key=self.session_key,
                            kind="inbound_batch",
                            timestamp=now_wall,
                            payload={
                                "turn_id": f"sched_fb_{task_id}",
                                "events": [trigger_event.model_dump()],
                                "turn_context": turn_ctx_text,
                            },
                            token_estimate=estimate_text_tokens(turn_ctx_text)
                            + estimate_text_tokens(trigger_event.text)
                            + 12,
                        )
                    )
                    outcome.inbound_committed = True

                self.agent_loop.event_store.append(
                    SessionEvent(
                        session_key=self.session_key,
                        kind="assistant_turn",
                        timestamp=time.time(),
                        payload={
                            "turn_id": f"sched_fb_{task_id}",
                            "round": 0,
                            "content": fallback_text,
                            "reasoning_content": "",
                            "tool_calls": [],
                            "fallback": True,
                            "scheduled_task_id": task_id,
                        },
                        token_estimate=max(16, estimate_text_tokens(fallback_text)),
                    )
                )
                self.agent_loop.trace_bus.record_trace(outcome.trace)
                on_persisted = getattr(self.agent_loop, "_on_trace_persisted", None)
                if callable(on_persisted):
                    try:
                        res_p = on_persisted(outcome.trace)
                        if asyncio.iscoroutine(res_p):
                            await res_p
                    except Exception:
                        pass
            elif turn_exc is not None:
                if not fut.done():
                    fut.set_exception(turn_exc)
                return

            assert outcome is not None

            if outcome.bubbles and self.session_key.is_group and safe_mention_uids:
                outcome.bubbles = _enforce_scheduled_group_mentions(
                    outcome.bubbles,
                    safe_mention_uids,
                    session_key=self.session_key,
                    config=self.config,
                )
                outcome.trace.bubbles_emitted = [b.to_trace_dict() for b in outcome.bubbles]

            delivery: DeliveryOutcome | None = None
            if outcome.bubbles:
                ensure_current()
                self._active_quote_ids = {b.quote_msg_id for b in outcome.bubbles if b.quote_msg_id}
                deliver_kwargs: dict[str, Any] = {
                    "outbound_enabled": effective_outbound and self.config.outbound_enabled and not outcome.trace.shadow_mode,
                    "abort_event": self._active_cancel_event,
                    "on_first_shipped": lambda: setattr(self, "_first_bubble_shipped", True),
                }
                if is_current and _supports_kwarg(self.delivery_worker.deliver, "is_current"):
                    deliver_kwargs["is_current"] = is_current
                if _supports_kwarg(self.delivery_worker.deliver, "allow_auto_forward"):
                    deliver_kwargs["allow_auto_forward"] = False
                delivery = await self.delivery_worker.deliver(
                    self.session_key,
                    outcome.bubbles,
                    **deliver_kwargs,
                )
                await self._finalize_delivery_outcome(outcome, delivery)
            elif self._on_turn_finished is not None:
                try:
                    res_done = self._on_turn_finished(self.session_key, outcome, None)
                    if asyncio.iscoroutine(res_done):
                        await res_done
                except Exception:
                    logger.exception(
                        "on_turn_finished hook failed after scheduled task for %s",
                        self.session_key.canonical,
                    )

            if not fut.done():
                fut.set_result(outcome)
        except BaseException as exc:
            if not fut.done():
                fut.set_exception(exc)
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self._active_turn_task = None
            self._active_cancel_event = None
            self._active_turn_is_scheduled = False
            self._clear_turn_context()
            self._active_turn_speakers.clear()
            self._schedule_pending_flush()

    async def _finalize_delivery_outcome(
        self,
        outcome: TurnOutcome,
        delivery: DeliveryOutcome,
    ) -> None:
        """Persist receipts, telemetry, trace bus updates, and invoke on_turn_finished."""
        outcome.trace.bubbles_delivered = [r.model_dump() for r in delivery.receipts]
        sent = [
            item for item in visible_messages(outcome.bubbles, delivery.receipts)
            if not self._recalls.own_withdrawn(item.get("msg_id") or "")
        ]
        if any(r.status in ("sent", "dry_run") for r in delivery.receipts):
            self._awaiting_uid = self._awaiting_question_id = None
            trigger = outcome.trace.trigger_reason
            if trigger in ("ambient_human_group", "answer_to_fish"):
                self._last_ambient_reply_mono = time.monotonic()
            # A directly addressed question can take over an earlier ambient
            # cooldown. Never chain exemptions off an answer_to_fish wake.
            if (
                self.session_key.is_group and sent
                and trigger in ("ambient_human_group", "at_bot", "name_mentioned", "reply_to_bot")
                and delivery.mode == "normal" and not delivery.aborted
                and delivery.receipts[-1].status == "sent" and not outcome.trace.shadow_mode
            ):
                self._awaiting_uid = question_recipient(
                    self._active_turn_burst, sent, (outcome.terminal_payload or {}).get("await_reply_to")
                )
                self._awaiting_question_id = sent[-1].get("msg_id")
        if sent:
            self._last_bot_reply_wall_ts = time.time()
            self._last_bot_reply_trace_id = outcome.trace.trace_id
            note_delivery = getattr(self.agent_loop, "note_delivery", None)
            if note_delivery:
                note_delivery(self.session_key, self._last_bot_reply_wall_ts, outcome.trace.trace_id)
        if self.telemetry is not None:
            sent_logical = sum(
                int(r.node_count or 1) if r.mode == "forward" else 1
                for r in delivery.receipts
                if r.status in ("sent", "dry_run")
            )
            aborted_cnt = sum(1 for r in delivery.receipts if r.status == "aborted")
            failed_cnt = sum(1 for r in delivery.receipts if r.status == "failed")
            blocked_cnt = sum(1 for r in delivery.receipts if r.status == "blocked")
            node_cnt = sum(int(r.node_count or 0) for r in delivery.receipts if r.mode == "forward")
            if failed_cnt > 0:
                agg_status = "failed"
            elif blocked_cnt > 0 and sent_logical == 0:
                agg_status = "blocked"
            elif delivery.aborted and sent_logical == 0:
                agg_status = "aborted"
            elif any(r.status == "sent" for r in delivery.receipts):
                agg_status = "sent"
            else:
                agg_status = "dry_run"
            self.telemetry.record_delivery(
                session_key=self.session_key.canonical,
                trace_id=outcome.trace.trace_id,
                mode=delivery.mode,
                status=agg_status,
                node_count=node_cnt,
                bubble_count=len(outcome.bubbles),
                forward_trigger_reason=delivery.forward_trigger_reason,
                fell_back_to_normal=delivery.fell_back_to_normal,
                aborted_pre_bubble0=bool(delivery.aborted and not delivery.first_bubble_shipped),
                duration_ms=delivery.duration_ms,
                error=delivery.error,
                extra={
                    "bubbles_emitted": len(outcome.bubbles),
                    "bubbles_sent_logical": sent_logical,
                    "bubbles_aborted": aborted_cnt,
                    "bubbles_failed": failed_cnt,
                    "aborted_after_bubble0": bool(delivery.aborted and delivery.first_bubble_shipped),
                },
            )
            if delivery.fell_back_to_normal:
                self.telemetry.record_quality_signal(
                    session_key=self.session_key.canonical,
                    trace_id=outcome.trace.trace_id,
                    signal_code="forward_fallback",
                    severity="warn",
                    category="delivery",
                    summary="Merged-forward delivery failed and fell back to normal bubble delivery",
                    duration_ms=delivery.duration_ms,
                    details={"error": str(delivery.error or "")[:200], "bubble_count": len(outcome.bubbles)},
                )
            if failed_cnt > 0:
                err_msg = delivery.error or next((r.error for r in delivery.receipts if r.status == "failed" and r.error), "delivery_failed")
                self.telemetry.record_quality_signal(
                    session_key=self.session_key.canonical,
                    trace_id=outcome.trace.trace_id,
                    signal_code="delivery_failed",
                    severity="error",
                    category="delivery",
                    summary=f"Outbound delivery failed ({str(err_msg)[:140]})",
                    duration_ms=delivery.duration_ms,
                    details={"failed_count": failed_cnt, "mode": delivery.mode, "error": str(err_msg)[:200]},
                )
        self.agent_loop.event_store.append(
            SessionEvent(
                session_key=self.session_key,
                kind="delivery_receipt",
                timestamp=time.time(),
                payload={
                    "trace_id": outcome.trace.trace_id,
                    "turn_id": outcome.turn_id,
                    "visible_messages": sent,
                    "first_bubble_shipped": delivery.first_bubble_shipped,
                    "aborted": delivery.aborted,
                    "receipts": [r.model_dump() for r in delivery.receipts],
                },
                token_estimate=24,
            )
        )
        if (
            self.session_key.is_group and self.config.engine.conversation_cues_enabled and sent
            and not outcome.trace.shadow_mode and outcome.trace.trigger_reason != "scheduled_task"
        ):
            cue = callback_note(sent, (outcome.terminal_payload or {}).get("remember_keyword", ""))
            if cue:
                self.agent_loop.event_store.append(SessionEvent(
                    session_key=self.session_key, kind="system_note", timestamp=time.time(),
                    payload={"turn_id": outcome.turn_id, "social_cue": cue},
                ))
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
            try:
                res = self._on_turn_finished(self.session_key, outcome, delivery)
                if asyncio.iscoroutine(res):
                    await res
            except Exception:
                logger.exception(
                    "on_turn_finished hook failed after EQ delivery for %s",
                    self.session_key.canonical,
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
                # A later switch to Live must not promote an in-flight Shadow draft.
                outbound_enabled=self.config.outbound_enabled and not outcome.trace.shadow_mode,
                abort_event=abort_event,
                on_first_shipped=_mark_first_shipped,
            )
            if not any(r.status in ("sent", "dry_run") for r in delivery.receipts):
                self._refund_ambient_ts()
            await self._finalize_delivery_outcome(outcome, delivery)
        finally:
            self._active_delivery_task = None
            self._active_delivery_abort = None
            self._clear_turn_context()
            self._active_turn_speakers.clear()
            self._schedule_pending_flush()

    async def wait_idle(self, *, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (
                self._debounce_handle is None
                and not self._pending_burst
                and not self._pending_scheduled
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
        while self._pending_scheduled:
            _, _, fut, _ = self._pending_scheduled.popleft()
            if not fut.done():
                fut.cancel()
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
        telemetry: Any = None,
    ) -> None:
        self.config = config
        self.agent_loop = agent_loop
        self.delivery_worker = delivery_worker or OutboundDeliveryWorker(config)
        self._on_turn_finished = on_turn_finished
        self.telemetry = telemetry if telemetry is not None else getattr(agent_loop, "telemetry", None)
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
                telemetry=self.telemetry,
            )
            self._actors[sk.canonical] = actor
        return actor

    def enqueue(self, event: InboundEvent) -> PreGateDecision:
        return self.get_actor(event.session_key).enqueue(event)

    async def run_scheduled_task(
        self,
        task: Any,
        *,
        dry_run_override: bool | None = None,
        is_current: Callable[[], bool] | None = None,
    ) -> TurnOutcome:
        """Serialize a scheduled task through its target SessionActor and await completion."""
        actor = self.get_actor(task.session_key)
        return await actor.enqueue_scheduled_task(task, dry_run_override=dry_run_override, is_current=is_current)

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

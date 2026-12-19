"""Small, session-local conversation decisions. No timers, I/O or model calls."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from fish_harness.onebot.outbound import sanitize_outbound_text
from fish_harness.types import BubbleSpec, DeliveryReceipt, InboundEvent, SessionEvent, contains_internal_markup

# A one-character nickname can occur inside common words ("摸鱼", "烤鱼").
# Keep a narrow set of unpunctuated vocatives, e.g. "鱼你怎么看".
_VOCATIVE = re.compile(r"^(?:你|您|在吗|在不在|帮我|帮忙|请问|觉得呢|怎么看|来一下|早安|晚安|早呀|早啊|你好)")
_BOUNDARY = " \t\r\n，,。.!！?？~～:：;；"


def addressed_by_name(text: str, aliases: Sequence[str]) -> bool:
    for alias in aliases:
        if not alias:
            continue
        if alias.isascii() and alias.isalnum():
            if re.search(r"(?<![a-z0-9_])" + re.escape(alias) + r"(?![a-z0-9_])", text, re.I | re.ASCII):
                return True
        elif len(alias) > 1:
            if alias in text:
                return True
        else:
            for match in re.finditer(re.escape(alias), text):
                before = text[match.start() - 1] if match.start() else ""
                after = text[match.end() :]
                if before and before not in _BOUNDARY and before != "@":
                    continue
                if not after or after[0] in _BOUNDARY or _VOCATIVE.match(after):
                    return True
    return False


def separate_thread(event: InboundEvent, active: Sequence[InboundEvent]) -> bool:
    """Yield on ambiguous interjections. Only protect *explicitly* separate threads."""
    if event.mentions_bot or (event.quote and event.quote.sender_role == "self"):
        return False
    if not active:
        return False
    participants = {ev.sender_id for ev in active}
    participants.update(uid for ev in active for uid in ev.mentioned_ids)
    participants.update(ev.quote.sender_id for ev in active if ev.quote)
    anchors = {ev.msg_id for ev in active}
    anchors.update(ev.quote.msg_id for ev in active if ev.quote)
    if event.quote and (event.quote.msg_id in anchors or event.quote.sender_id in participants):
        return False
    recipients = set(event.mentioned_ids)
    if event.quote and event.quote.sender_id:
        recipients.add(event.quote.sender_id)
    return bool(recipients and "all" not in recipients and recipients.isdisjoint(participants))


def visible_messages(
    bubbles: Sequence[BubbleSpec],
    receipts: Sequence[DeliveryReceipt],
) -> list[dict[str, Any]]:
    """Map delivery indices back to logical messages, never exposing binary data or paths.

    A successful merged forward is receipt zero, followed by independent voice
    receipts. When the RPC falls back, ordinary receipt indices apply instead.
    """
    forwarded = bool(receipts and receipts[0].mode == "forward")
    delivered = {r.bubble_index: r for r in receipts if r.status == "sent"}
    voices = [(i, b) for i, b in enumerate(bubbles) if b.voice_path or b.voice_bytes]
    if forwarded:
        order = [(0, i, b) for i, b in enumerate(bubbles) if not (b.voice_path or b.voice_bytes)]
        order.extend((j, i, b) for j, (i, b) in enumerate(voices, 1))
    else:
        order = [(i, i, b) for i, b in enumerate(bubbles)]
    messages = []
    for receipt_idx, bubble_idx, bubble in order:
        receipt = delivered.get(receipt_idx)
        if not receipt:
            continue
        voice = bool(bubble.voice_path or bubble.voice_bytes)
        kind = "voice" if voice else "image" if bubble.image_path else "emoji" if bubble.emoji_id else "text"
        text = sanitize_outbound_text(bubble.text)
        if not text and kind == "text":
            continue
        messages.append(
            {
                "kind": kind,
                "text": text,
                "msg_id": receipt.msg_id,
                "bubble_index": bubble_idx,
                # OneBot records and merged cards can't carry normal reply segments.
                "quote_msg_id": None if voice or forwarded else bubble.quote_msg_id,
                "at_user_ids": [] if voice else list(bubble.at_user_ids),
            }
        )
    return messages


def question_recipient(
    active: Sequence[InboundEvent],
    sent: Sequence[dict[str, Any]],
    requested_id: str | None,
) -> str | None:
    """Resolve a single open question against the actual batch, never a model-supplied user ID."""
    if not sent:
        return None
    last = sent[-1]
    text = str(last["text"]).strip()
    if not text or len(text) > 160 or "\n" in text or "```" in text:
        return None
    if not requested_id and not text.endswith(("？", "?")):
        return None
    people = [ev for ev in active if not ev.context_only and ev.sender_role in ("human", "owner")]
    target = last.get("quote_msg_id") or requested_id
    if target:
        people = [ev for ev in people if ev.msg_id == target]
    uids = {ev.sender_id for ev in people if not ev.is_forward}
    return next(iter(uids)) if len(uids) == 1 else None


def pending_topic(active: Sequence[InboundEvent], msg_id: str) -> dict[str, str] | None:
    """A human's own words, never an invented biography or an unsent draft."""
    for ev in active:
        if (
            msg_id
            and ev.msg_id == msg_id
            and not ev.is_forward
            and not ev.context_only
            and ev.sender_role in ("human", "owner")
            and 0 < len(ev.text.strip()) <= 120
            and not ev.mentioned_ids
            and not ev.quote
            and not contains_internal_markup(ev.text)
        ):
            return {"type": "pending", "speaker": ev.sender_id, "msg_id": msg_id, "text": ev.text.strip()}
    return None


def callback_note(sent: Sequence[dict[str, Any]], keyword: str) -> dict[str, str] | None:
    """Allow a short verbatim lookup key, never free-form memory supplied by a tool."""
    if not re.fullmatch(r"[\w-]{2,16}", keyword):
        return None
    for message in reversed(sent):
        text = message["text"]
        if keyword in text and len(text) <= 160 and "\n" not in text and not contains_internal_markup(text):
            return {"type": "self", "keyword": keyword, "msg_id": message.get("msg_id") or "", "text": text}
    return None


def select_cues(
    notes: Sequence[SessionEvent],
    active: Sequence[InboundEvent],
    now: float,
    *,
    bot_qq: str = "",
    source_ids: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Select at most two session-local cues. A pending topic may be resurfaced once."""
    humans = [
        ev for ev in active
        if ev.sender_role in ("human", "owner") and not ev.context_only and not ev.is_forward
    ]
    # Direct answers to us can resume a topic. An additional addressee
    # makes this a different thread, even if the bot was also tagged.
    speakers = {
        ev.sender_id for ev in humans
        if (not ev.mentioned_ids or (bot_qq and ev.mentions_bot and set(ev.mentioned_ids) == {bot_qq}))
        and (
            not ev.quote
            or (bot_qq and ev.quote.sender_role == "self" and ev.quote.sender_id == bot_qq)
        )
    }
    texts = [ev.text for ev in humans]
    result: list[str] = []
    consumed: list[str] = []
    seen: set[tuple[str, str]] = set()
    for note in notes:  # newest first
        cue = note.payload.get("social_cue")
        if not isinstance(cue, dict):
            continue
        age = now - note.timestamp
        if age < 0:
            continue
        speaker = str(cue.get("speaker", ""))
        keyword = str(cue.get("keyword", ""))
        if cue.get("type") == "self":
            if not keyword or age > 30 * 86400 or not any(keyword in text for text in texts):
                continue
            key = ("self", keyword)
            label = "你曾在本群说过（可能已过时）"
        else:
            if speaker not in speakers or age > 7 * 86400:
                continue
            key = ("pending", speaker)
            label = f"群友 {speaker} 此前提过（待确认）"
        if key in seen:
            continue
        seen.add(key)
        if key[0] == "pending":
            if cue.get("type") != "pending" or age < 1800:
                continue
            consumed.append(speaker)
        text = " ".join(str(cue.get("text") or "").split())[:160]
        if text:
            if source_ids is not None and cue.get("msg_id"):
                source_ids.append(str(cue["msg_id"]))
            minutes = int(age // 60)
            elapsed = f"{minutes} 分钟" if minutes < 60 else f"{minutes // 60} 小时"
            result.append(f"{label}，约 {elapsed}前「{text}」")
        if len(result) == 2:
            break
    return result, consumed

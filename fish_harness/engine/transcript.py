"""Read-only projection of what chat participants actually saw, for background memory."""

from __future__ import annotations

import json
from typing import Any, Iterator, Sequence

from pydantic import ValidationError

from fish_harness.types import InboundEvent, SessionEvent, contains_internal_markup


def _records(raw: Any) -> list[Any]:
    return raw if isinstance(raw, list) else []


def _inbound_messages(event: SessionEvent) -> Iterator[dict[str, Any]]:
    for raw in _records(event.payload.get("events")):
        try:
            item = InboundEvent.model_validate(raw)
        except ValidationError:
            continue
        # Ignore scheduler prompts and outbound echoes. Only the receipt proves delivery.
        if item.session_key != event.session_key or item.sender_role in ("system", "self"):
            continue
        text = item.text.strip()
        if not (text or item.attachments or item.is_forward or item.quote or item.mentioned_ids or item.mentions_bot):
            continue
        message: dict[str, Any] = {
            "role": item.sender_role,
            "uid": item.sender_id,
            "name": item.display_name,
            "msg_id": item.msg_id,
        }
        if item.mentioned_ids:
            message["at_user_ids"] = item.mentioned_ids
        if item.mentions_bot:
            message["at_bot"] = True
        if item.quote:
            q = item.quote
            message["quote"] = {
                "msg_id": q.msg_id,
                "uid": q.sender_id,
                "role": q.sender_role,
                "preview": (q.voice_transcript or q.text_preview)[:300],
            }
        if item.is_forward:
            message["forward_preview"] = item.forward_preview or "[合并转发]"
        if item.attachments:
            message["media"] = [att.kind for att in item.attachments]
            transcripts = [
                att.transcript
                for att in item.attachments
                if att.kind == "voice" and att.transcript and att.transcript not in item.text
            ]
            if transcripts:
                message["voice_transcripts"] = transcripts
        if text:
            message["text"] = text
        yield message


def _delivered_messages(event: SessionEvent, nickname: str) -> Iterator[dict[str, Any]]:
    # A present but empty snapshot explicitly means nothing was sent. Older logs have
    # no reliable join from trace_id to a tool call, only a sender-provided preview.
    payload = event.payload
    if payload.get("shadow_mode") or payload.get("dry_run"):
        return
    legacy = "visible_messages" not in payload
    rows = payload.get("receipts" if legacy else "visible_messages")
    for row in _records(rows):
        if not isinstance(row, dict):
            continue
        if (legacy or "status" in row) and row.get("status") != "sent":
            continue
        text = row.get("text_preview" if legacy else "text", "")
        if not isinstance(text, str) or contains_internal_markup(text):
            continue
        message: dict[str, Any] = {"role": "self", "name": nickname}
        if isinstance(row.get("msg_id"), str):
            message["msg_id"] = row["msg_id"]
        if legacy:
            if row.get("mode") == "forward":
                message["forward_preview"] = text or "[合并转发]"
            elif text in ("[image]", "[voice]"):
                message["media"] = [text[1:-1]]
            elif text.startswith("[emoji:") and text.endswith("]"):
                message["media"] = ["emoji"]
            elif text.strip():
                message["preview"] = text.strip()
            else:
                continue
        else:
            kind = row.get("kind", "text")
            if kind in ("voice", "emoji", "image"):
                message["media"] = [kind]
            elif kind != "text" or not text.strip():
                continue
            if isinstance(row.get("quote_msg_id"), str) and row["quote_msg_id"]:
                message["quote_msg_id"] = row["quote_msg_id"]
            ats = [uid for uid in _records(row.get("at_user_ids")) if isinstance(uid, str)]
            if ats:
                message["at_user_ids"] = ats
            if text.strip():
                message["text"] = text.strip()
        yield message


def _turns(events: Sequence[SessionEvent]) -> Iterator[Sequence[SessionEvent]]:
    """Keep each inbound batch, its tool round trips and its receipts indivisible."""
    start = 0
    for i, event in enumerate(events):
        if i and event.kind == "inbound_batch":
            yield events[start:i]
            start = i
    if start < len(events):
        yield events[start:]


def _render_turn(turn: Sequence[SessionEvent], nickname: str) -> str:
    lines: list[str] = []
    for event in turn:
        if event.kind == "inbound_batch":
            messages = _inbound_messages(event)
        elif event.kind == "delivery_receipt":
            messages = _delivered_messages(event, nickname)
        else:
            continue
        # JSON keeps quoted text and newlines inside a message, distinct from speakers.
        lines.extend(json.dumps(m, ensure_ascii=False, separators=(",", ":")) for m in messages)
    return "\n".join(lines)


def _shorten_turn(text: str, max_chars: int) -> str:
    """Keep speaker boundaries and mark omissions for a single oversized turn."""
    lines = text.split("\n")
    # Leave room for each sender's identity. Very large bursts keep both ends.
    half = max_chars // 256
    if not half:
        return "本轮超长，内容省略"[:max_chars]
    if len(lines) > 2 * half + 1:
        lines = lines[:half] + ['{"note":"中间消息省略"}'] + lines[-half:]
    # Short bubbles take only the space they need. Share the rest between
    # unusually long messages so a short reply does not halve a long question.
    allowance = max_chars // len(lines) - 1
    large = [i for i, line in enumerate(lines) if len(line) > allowance]
    remaining = max_chars - len(lines) - sum(len(line) for line in lines if len(line) <= allowance)
    for i in large:
        allowance = remaining // len(large)
        line = lines[i]
        if len(line) <= allowance:
            continue
        message = json.loads(line)
        preview = {key: message[key] for key in ("role", "uid", "msg_id") if key in message}
        body = message.get("text", "")
        size = min(len(body) // 2, allowance // 2)
        while True:
            preview["preview"] = body[:size] + "[超长消息，部分省略]" + (body[-size:] if size else "")
            encoded = json.dumps(preview, ensure_ascii=False, separators=(",", ":"))
            if len(encoded) <= allowance or not size:
                break
            size = max(0, size - (len(encoded) - allowance + 1) // 2)
        lines[i] = encoded if len(encoded) <= allowance else '{"note":"超长消息省略"}'
    return "\n".join(lines)


def transcript_batch(
    events: Sequence[SessionEvent], nickname: str, *, max_chars: int
) -> tuple[list[SessionEvent], str]:
    """Return the oldest covered prefix and its dialogue. Input is in log order."""
    if max_chars <= 0:
        raise ValueError("Transcript size must be positive")
    covered: list[SessionEvent] = []
    parts: list[str] = []
    remaining = max_chars
    for turn in _turns(events):
        text = _render_turn(turn, nickname)
        if text:
            if parts and len(text) + 1 > remaining:
                break
            if len(text) > max_chars:
                covered.extend(turn)
                return covered, _shorten_turn(text, max_chars)
            remaining -= len(text) + bool(parts)
            parts.append(text)
        covered.extend(turn)
    return covered, "\n".join(parts)


def transcript_ids(events: Sequence[SessionEvent]) -> list[str]:
    """Keep only provenance IDs so a later recall can retire the affected summary."""
    ids: set[str] = set()
    for event in events:
        if event.kind == "inbound_batch":
            for message in _inbound_messages(event):
                ids.add(message["msg_id"])
                if message.get("quote"):
                    ids.add(message["quote"]["msg_id"])
        elif event.kind == "delivery_receipt":
            for message in _delivered_messages(event, ""):
                ids.add(message.get("msg_id", ""))
                ids.add(message.get("quote_msg_id", ""))
    return sorted(ids - {""})

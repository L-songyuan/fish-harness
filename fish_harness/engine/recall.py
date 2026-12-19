"""Read-side handling of OneBot recalls. The append-only audit log stays intact."""

from __future__ import annotations

from collections.abc import Sequence

from fish_harness.types import InboundEvent, SessionEvent, SurfaceCompaction


class RecallIndex:
    """A session-local snapshot. A user may withdraw their own message, not its neighbours."""

    def __init__(self, marks: Sequence[SessionEvent]) -> None:
        self._authors: dict[str, set[str]] = {}
        self._own: set[str] = set()
        self._affected_turns: set[str] = set()
        for mark in marks:
            recall = mark.payload.get("recall")
            if not isinstance(recall, dict):
                continue
            mid, uid = recall.get("msg_id"), recall.get("sender_id")
            if not mid or not uid:
                continue
            self.add(str(mid), str(uid), own=bool(recall.get("own")), turn_id=recall.get("affected_turn_id"))

    def add(self, msg_id: str, sender_id: str, *, own: bool, turn_id: str | None = None) -> None:
        if turn_id:
            self._affected_turns.add(turn_id)
        self._authors.setdefault(msg_id, set()).add(sender_id)
        if own:
            self._own.add(msg_id)

    def affects(self, events: Sequence[SessionEvent]) -> bool:
        """A recall can arrive while the model is referring to a previous turn."""
        for event in events:
            if event.kind == "inbound_batch" and self._batch(event) is not event:
                return True
            if event.kind == "delivery_receipt" and self._receipt(event) is not event:
                return True
            if event.kind == "system_note" and not self.filter_notes([event]):
                return True
        return False

    def withdrawn(self, msg_id: str, sender_id: str = "") -> bool:
        authors = self._authors.get(str(msg_id))
        return bool(authors and (not sender_id or str(sender_id) in authors))

    def own_withdrawn(self, msg_id: str) -> bool:
        return msg_id in self._own

    def filter_inbound(self, event: InboundEvent) -> InboundEvent | None:
        if self.withdrawn(event.msg_id, event.sender_id):
            return None
        if event.quote and self.withdrawn(event.quote.msg_id, event.quote.sender_id):
            return event.model_copy(update={"quote": None})
        return event

    def _batch(self, event: SessionEvent) -> SessionEvent:
        items = []
        changed = any(self.withdrawn(mid) for mid in event.payload.get("cue_source_ids") or [])
        for raw in event.payload.get("events") or []:
            if isinstance(raw, InboundEvent):
                clean = self.filter_inbound(raw)
                changed |= clean is not raw
                if clean is not None:
                    items.append(clean)
            elif isinstance(raw, dict):
                if self.withdrawn(raw.get("msg_id", ""), raw.get("sender_id", "")):
                    changed = True
                    continue
                quote = raw.get("quote")
                if isinstance(quote, dict) and self.withdrawn(quote.get("msg_id", ""), quote.get("sender_id", "")):
                    changed = True
                    raw = {**raw, "quote": None}
                items.append(raw)
        if not changed:
            return event
        # The frozen tail may contain a profile or exact alias loaded solely
        # because of the withdrawn text. Never splice it onto another speaker.
        payload = {**event.payload, "events": items, "turn_context": None}
        if items:
            return event.model_copy(update={"payload": payload})
        return event.model_copy(update={"kind": "system_note", "payload": {}})

    def _receipt(self, event: SessionEvent) -> SessionEvent:
        payload = dict(event.payload)
        changed = False
        for field in ("receipts", "visible_messages"):
            if field not in payload:
                continue
            rows = []
            for row in payload[field] or []:
                if not isinstance(row, dict):
                    continue
                if self.own_withdrawn(str(row.get("msg_id") or "")):
                    changed = True
                    continue
                if self.withdrawn(row.get("quote_msg_id", "")):
                    changed = True
                    row = {**row, "quote_msg_id": None}
                rows.append(row)
            payload[field] = rows
        return event.model_copy(update={"payload": payload}) if changed else event

    def filter_notes(self, notes: Sequence[SessionEvent]) -> list[SessionEvent]:
        def visible(note: SessionEvent) -> bool:
            cue = note.payload.get("social_cue") or {}
            mid = cue.get("msg_id", "")
            if cue.get("type") == "self":
                return mid not in self._own
            return not self.withdrawn(mid, cue.get("speaker", ""))

        return [note for note in notes if visible(note)]

    def summaries(self, spans: list[SurfaceCompaction]) -> list[SurfaceCompaction]:
        """Suppress a whole summary rather than replaying its raw archived events."""
        if not self._authors:
            return spans
        return [
            span.model_copy(update={"summary_text": "此段包含已撤回消息，摘要已省略。"})
            if any(mid in self._authors for mid in span.source_msg_ids)
            else span
            for span in spans
        ]

    def project(self, events: list[SessionEvent]) -> list[SessionEvent]:
        """Keep seq and timestamps stable, including cursor positions for invisible events."""
        if not self._authors:
            return events

        affected = self._affected_turns.copy()
        projected = []
        for event in events:
            if event.kind == "inbound_batch":
                updated = self._batch(event)
            elif event.kind == "delivery_receipt":
                updated = self._receipt(event)
            else:
                updated = event
            turn_id = event.payload.get("turn_id")
            if updated is not event and turn_id:
                affected.add(turn_id)
            projected.append(updated)

        # A recalled reply can still live in serialized tool arguments or in a
        # hidden reasoning field. Drop both halves of the affected tool rounds.
        for i, event in enumerate(projected):
            if event.kind in ("assistant_turn", "tool_result") and event.payload.get("turn_id") in affected:
                projected[i] = event.model_copy(update={"kind": "system_note", "payload": {}})
        return projected

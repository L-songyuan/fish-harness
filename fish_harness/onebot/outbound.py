"""OneBot v11 outbound bubble encoder, structural tag sanitizer, and HARD peer-bot target guard.

Invariants enforced (Contracts C1, C2, C7, C8):
- **Structural outbound tag sanitizer**: strips ``<event>``, ``<sender>``, ``<message>``,
  ``<turn_context>``, ``<pinned_memory>``, ``<system_note>``, ``<quote>``, ``<media>``,
  ``<tool_context>``, ``<scheduled_task_trigger>`` (including truncated unclosed leading/trailing tag fragments).
  Fail-closed when nothing remains — NEVER emits placeholder filler text.
- **HARD Peer-Bot outbound target guard**: rejects ANY ``quote_msg_id`` belonging to a peer bot
  and ANY ``at_user_ids`` entry targeting a peer bot. Text-mention auto-conversion also excludes
  peer bots.
- **Exact-byte emoji & image encoding**: ``emoji`` sends ``sub_type=1, summary="[动画表情]"``,
  ``image`` sends ``sub_type=0``, ``voice`` sends ``record`` with ``base64://``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set
import base64
import logging
import re
import time

from fish_harness.types import BubbleSpec, DeliveryReceipt, QuoteInfo, SessionKey, strip_internal_tags
from fish_harness.onebot.actions import OneBotActions, OutboundBlockedError
from fish_harness.onebot.inbound import MAX_QUOTE_PREVIEW_CHARS, QuotePreviewCache
from fish_harness.onebot.qq_face_map import find_qq_face_id_by_name


logger = logging.getLogger("fish_harness.onebot.outbound")

_VALID_NUMERIC_ID_RE = re.compile(r"^-?[1-9][0-9]{0,19}$")
_UNCLOSED_TAG_FRAGMENT_RE = re.compile(
    r"</?(?:event|sender|message|turn_context|pinned_memory|system_note|quote|media|tool_context|scheduled_task_trigger)\b[^<>]*$",
    re.IGNORECASE,
)
_SLASH_FACE_RE = re.compile(r"/([\u4e00-\u9fffA-Za-z0-9_+!]{1,8})")
_RETCODE_RE = re.compile(r"\bretcode=(-?\d+)")


def _extract_retcode_from_error(error_text: str) -> Optional[int]:
    m = _RETCODE_RE.search(str(error_text or ""))
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


class PeerBotTargetError(ValueError):
    """Raised when an outbound bubble attempts to @mention or quote/reply to a peer bot."""


def sanitize_outbound_text(text: str) -> str:
    """Structurally strip all leaked internal metadata tags from outbound text.

    Fail-closed: returns ``""`` when no user-facing content remains.
    Never substitutes fallback filler text.
    Preserves paragraph breaks (``\\n\\n``) and fenced code block indentation.
    """
    if not text or not isinstance(text, str):
        return ""
    cleaned = strip_internal_tags(text)
    if cleaned:
        cleaned = _UNCLOSED_TAG_FRAGMENT_RE.sub("", cleaned)
        cleaned = strip_internal_tags(cleaned)
    return cleaned


def _is_valid_qq_message_id(msg_id: Optional[str]) -> bool:
    s = str(msg_id or "").strip()
    if not s or s == "0" or s.startswith(("qq-", "dryrun-", "evt-")):
        return False
    return bool(_VALID_NUMERIC_ID_RE.fullmatch(s))


def _is_valid_qq_user_id(user_id: Optional[str]) -> bool:
    s = str(user_id or "").strip()
    return bool(s and s[0] != "-" and _VALID_NUMERIC_ID_RE.fullmatch(s))


def build_member_aliases(
    members: Sequence[Mapping[str, Any]],
    *,
    exclude_user_ids: Optional[Set[str]] = None,
) -> Dict[str, str]:
    """Map unambiguous group card/nickname/QQ aliases -> user_id, excluding peer bots."""
    excluded = {str(uid).strip() for uid in (exclude_user_ids or set()) if str(uid).strip()}
    candidates: Dict[str, Set[str]] = {}
    for member in members:
        uid = str(member.get("user_id") or "").strip()
        if not _is_valid_qq_user_id(uid) or uid in excluded:
            continue
        for alias in (uid, member.get("card"), member.get("nickname")):
            if isinstance(alias, str) and alias.strip():
                candidates.setdefault(alias.strip(), set()).add(uid)
    return {name: next(iter(ids)) for name, ids in candidates.items() if len(ids) == 1}


def convert_text_mentions(
    segments: List[Dict[str, Any]],
    aliases: Mapping[str, str],
    *,
    forbidden_user_ids: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Convert unambiguous ``@name`` text spans into OneBot ``at`` segments, skipping peer bots."""
    forbidden = {str(uid).strip() for uid in (forbidden_user_ids or set()) if str(uid).strip()}
    safe_aliases = {
        name: uid
        for name, uid in aliases.items()
        if name and uid and str(uid).strip() not in forbidden
    }
    if not safe_aliases:
        return segments

    pattern = re.compile(
        r"@(" + "|".join(re.escape(name) for name in sorted(safe_aliases, key=len, reverse=True)) + r")(?!\w)"
    )
    result: List[Dict[str, Any]] = []
    for segment in segments:
        if segment.get("type") != "text":
            result.append(segment)
            continue
        value = str((segment.get("data") or {}).get("text") or "")
        cursor = 0
        for match in pattern.finditer(value):
            if match.start() > 0 and match.start() != cursor:
                previous = value[match.start() - 1]
                if previous.isalnum() or previous in "_@./\\":
                    continue
            if match.start() > cursor:
                result.append({"type": "text", "data": {"text": value[cursor : match.start()]}})
            result.append({"type": "at", "data": {"qq": safe_aliases[match.group(1)]}})
            cursor = match.end()
        if cursor < len(value) or cursor == 0:
            result.append({"type": "text", "data": {"text": value[cursor:]}})
    return result


def merge_adjacent_mentions(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate adjacent ``at`` segments for the same QQ target."""
    result: List[Dict[str, Any]] = []
    last_target = ""
    for segment in segments:
        seg_type = segment.get("type")
        if seg_type == "at":
            target = str((segment.get("data") or {}).get("qq") or "").strip()
            if target and target == last_target:
                while result and result[-1].get("type") == "text":
                    result.pop()
                continue
            last_target = target
        elif seg_type != "text" or str((segment.get("data") or {}).get("text") or "").strip(" \t"):
            last_target = ""
        result.append(segment)
    return result


def _split_text_and_slash_faces(text: str) -> List[Dict[str, Any]]:
    """Optionally split ``/表情名`` tokens into OneBot ``face`` segments when recognized."""
    segments: List[Dict[str, Any]] = []
    cursor = 0
    for match in _SLASH_FACE_RE.finditer(text):
        face_id = find_qq_face_id_by_name(match.group(1))
        if face_id is None:
            continue
        if match.start() > 0 and text[match.start() - 1] not in (" ", "\t", "\n", "，", "。", "！", "？"):
            continue
        if match.start() > cursor:
            segments.append({"type": "text", "data": {"text": text[cursor : match.start()]}})
        segments.append({"type": "face", "data": {"id": face_id}})
        cursor = match.end()
    if cursor < len(text) or not segments:
        tail = text[cursor:]
        if tail:
            segments.append({"type": "text", "data": {"text": tail}})
    return segments


def validate_outbound_targets(
    bubble: BubbleSpec,
    *,
    peer_bot_ids: Iterable[str] = (),
    peer_bot_msg_ids: Iterable[str] = (),
    session_key: Optional[SessionKey] = None,
    quote_cache: Optional[QuotePreviewCache] = None,
) -> None:
    """HARD Peer-Bot outbound target guard (Contract C2).

    Raises :class:`PeerBotTargetError` if ``bubble.at_user_ids`` targets any peer bot
    OR ``bubble.quote_msg_id`` references a message authored by a peer bot.
    """
    peer_bots = {str(uid).strip() for uid in peer_bot_ids if str(uid).strip()}
    peer_msgs = {str(mid).strip() for mid in peer_bot_msg_ids if str(mid).strip()}

    for uid in bubble.at_user_ids:
        cleaned_uid = str(uid or "").strip()
        if cleaned_uid and cleaned_uid in peer_bots:
            raise PeerBotTargetError(f"Outbound @mention targeting peer bot {cleaned_uid} is forbidden")

    quote_id = str(bubble.quote_msg_id or "").strip()
    if quote_id:
        if quote_id in peer_msgs:
            raise PeerBotTargetError(f"Outbound quote/reply targeting peer bot message {quote_id} is forbidden")
        if quote_cache is not None and session_key is not None:
            if quote_cache.is_peer_bot_message(session_key, quote_id):
                raise PeerBotTargetError(
                    f"Outbound quote/reply targeting cached peer bot message {quote_id} is forbidden"
                )


def _read_file_bytes(path: Path) -> Optional[bytes]:
    try:
        if path.is_file():
            data = path.read_bytes()
            return data if data else None
    except OSError:
        return None
    return None


def _load_emoji_bytes(
    emoji_id: str,
    resolver: Optional[Callable[[str], Optional[Path]]],
) -> Optional[bytes]:
    path: Optional[Path] = None
    if resolver is not None:
        path = resolver(emoji_id)
    if path is None:
        candidate = Path(emoji_id)
        if candidate.is_file():
            path = candidate
    if path is None:
        return None
    return _read_file_bytes(path)


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？；.!?;])\s*")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def _split_oversized_prose(prose: str, max_chars: int) -> List[str]:
    """Split a single oversized prose block on lines, then sentences, then hard slices."""
    lines = [ln for ln in prose.splitlines() if ln.strip()]
    if not lines:
        return []

    def _split_long_line(line: str) -> List[str]:
        if len(line) <= max_chars:
            return [line]
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
        if len(sentences) <= 1:
            return [line[i : i + max_chars] for i in range(0, len(line), max_chars)]
        packed: List[str] = []
        buf = ""
        for sent in sentences:
            if len(sent) > max_chars:
                if buf:
                    packed.append(buf)
                    buf = ""
                packed.extend(sent[i : i + max_chars] for i in range(0, len(sent), max_chars))
                continue
            if not buf:
                buf = sent
            elif len(buf) + len(sent) <= max_chars:
                buf += sent
            else:
                packed.append(buf)
                buf = sent
        if buf:
            packed.append(buf)
        return packed

    chunks: List[str] = []
    current_lines: List[str] = []
    current_len = 0

    for line in lines:
        if len(line) > max_chars:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            chunks.extend(_split_long_line(line))
            continue
        added = len(line) if not current_lines else (1 + len(line))
        if current_lines and current_len + added > max_chars:
            chunks.append("\n".join(current_lines))
            current_lines = [line]
            current_len = len(line)
        else:
            current_lines.append(line)
            current_len += added

    if current_lines:
        chunks.append("\n".join(current_lines))
    return chunks


def split_text_for_forward_nodes(text: str, *, node_max_chars: int = 500) -> List[str]:
    """Split long reply text into readable QQ forward nodes without breaking code blocks or Markdown tables."""
    cleaned = text.strip()
    if not cleaned:
        return []
    max_chars = max(80, int(node_max_chars))
    if len(cleaned) <= max_chars:
        return [cleaned]

    # Parse into atomic (is_atomic, block_text) blocks preserving fenced ``` code blocks
    # and Markdown table blocks intact inside a single forward node.
    blocks: List[tuple[bool, str]] = []
    prose_buf: List[str] = []
    code_buf: List[str] = []
    in_fence = False

    def _flush_prose() -> None:
        if prose_buf:
            block = "\n".join(prose_buf).strip()
            if block:
                blocks.append((False, block))
            prose_buf.clear()

    lines = cleaned.splitlines()
    n_lines = len(lines)
    idx = 0
    while idx < n_lines:
        line = lines[idx]
        is_fence_marker = line.lstrip().startswith("```")
        if in_fence:
            code_buf.append(line)
            if is_fence_marker:
                blocks.append((True, "\n".join(code_buf).strip()))
                code_buf.clear()
                in_fence = False
            idx += 1
            continue
        if is_fence_marker:
            _flush_prose()
            code_buf = [line]
            in_fence = True
            idx += 1
            continue

        # Detect Markdown table blocks (header + separator row, or separator + pipe row).
        is_table_start = False
        if idx + 1 < n_lines:
            next_line = lines[idx + 1]
            next_is_fence = next_line.lstrip().startswith("```")
            if not next_is_fence and "|" in line and _MD_TABLE_SEP_RE.match(next_line):
                is_table_start = True
            elif not next_is_fence and _MD_TABLE_SEP_RE.match(line) and "|" in next_line:
                is_table_start = True

        if is_table_start:
            _flush_prose()
            table_buf = [line, lines[idx + 1]]
            j = idx + 2
            while (
                j < n_lines
                and lines[j].strip()
                and "|" in lines[j]
                and not lines[j].lstrip().startswith("```")
            ):
                table_buf.append(lines[j])
                j += 1
            blocks.append((True, "\n".join(table_buf).strip()))
            idx = j
            continue

        if not line.strip():
            _flush_prose()
        else:
            prose_buf.append(line)
        idx += 1

    if in_fence and code_buf:
        blocks.append((True, "\n".join(code_buf).strip()))
    _flush_prose()

    chunks: List[str] = []
    current_parts: List[str] = []
    current_len = 0

    def _flush_current() -> None:
        nonlocal current_len
        if current_parts:
            chunks.append("\n\n".join(current_parts))
            current_parts.clear()
            current_len = 0

    for is_atomic, block in blocks:
        if not block:
            continue
        if is_atomic:
            if current_parts and (current_len + 2 + len(block) <= max_chars):
                current_parts.append(block)
                current_len += 2 + len(block)
            else:
                _flush_current()
                if len(block) >= max_chars:
                    # Keep large fenced code blocks and Markdown tables intact in their own node.
                    chunks.append(block)
                else:
                    current_parts.append(block)
                    current_len = len(block)
            continue

        # Prose block
        if len(block) <= max_chars:
            if current_parts and (current_len + 2 + len(block) <= max_chars):
                current_parts.append(block)
                current_len += 2 + len(block)
            else:
                _flush_current()
                current_parts.append(block)
                current_len = len(block)
        else:
            _flush_current()
            chunks.extend(_split_oversized_prose(block, max_chars))

    _flush_current()
    return [c for c in chunks if c.strip()]


def encode_forward_nodes(
    bubbles: Sequence[BubbleSpec],
    *,
    bot_qq: str,
    nickname: str = "FishBot",
    node_max_chars: int = 500,
    session_key: Optional[SessionKey] = None,
    peer_bot_ids: Iterable[str] = (),
    peer_bot_msg_ids: Iterable[str] = (),
    quote_cache: Optional[QuotePreviewCache] = None,
    member_aliases: Optional[Mapping[str, str]] = None,
    emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
    convert_face_slash: bool = False,
) -> List[Dict[str, Any]]:
    """Encode eligible bubbles into OneBot v11 ``node`` segments for merged forward delivery.

    Enforces:
    - Structural outbound tag sanitization (fail-closed if empty).
    - HARD peer-bot target guard (raises :class:`PeerBotTargetError` on peer-bot @ or quote).
    - Paragraph-aware splitting preserving fenced ```` ``` ```` code blocks intact.
    - Voice bubbles are skipped here (kept separate by the delivery worker).
    """
    peer_bot_set = {str(uid).strip() for uid in peer_bot_ids if str(uid).strip()}
    eff_bot_qq = str(bot_qq).strip()
    eff_nickname = str(nickname or "FishBot").strip() or "FishBot"
    nodes: List[Dict[str, Any]] = []

    def _make_node(content_segments: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "type": "node",
            "data": {
                "user_id": eff_bot_qq,
                "nickname": eff_nickname,
                "content": content_segments,
            },
        }

    for bubble in bubbles:
        validate_outbound_targets(
            bubble,
            peer_bot_ids=peer_bot_set,
            peer_bot_msg_ids=peer_bot_msg_ids,
            session_key=session_key,
            quote_cache=quote_cache,
        )

        # Voice bubbles cannot be mixed cleanly inside merged forward cards; skip them here.
        if bubble.voice_bytes or bubble.voice_path:
            continue

        at_segments: List[Dict[str, Any]] = []
        for uid in bubble.at_user_ids:
            cleaned_uid = str(uid or "").strip()
            if cleaned_uid == "all":
                at_segments.append({"type": "at", "data": {"qq": "all"}})
            elif _is_valid_qq_user_id(cleaned_uid):
                at_segments.append({"type": "at", "data": {"qq": cleaned_uid}})

        media_segments: List[Dict[str, Any]] = []
        if bubble.emoji_id:
            emoji_bytes = _load_emoji_bytes(bubble.emoji_id, emoji_path_resolver)
            if emoji_bytes is not None:
                b64_emoji = base64.b64encode(emoji_bytes).decode("ascii")
                media_segments.append(
                    {
                        "type": "image",
                        "data": {
                            "file": f"base64://{b64_emoji}",
                            "sub_type": 1,
                            "summary": "[动画表情]",
                        },
                    }
                )
        if bubble.image_path:
            img_bytes = _read_file_bytes(Path(bubble.image_path))
            if img_bytes is not None:
                b64_img = base64.b64encode(img_bytes).decode("ascii")
                media_segments.append(
                    {
                        "type": "image",
                        "data": {
                            "file": f"base64://{b64_img}",
                            "sub_type": 0,
                        },
                    }
                )

        sanitized_text = sanitize_outbound_text(bubble.text)
        text_chunks = (
            split_text_for_forward_nodes(sanitized_text, node_max_chars=node_max_chars)
            if sanitized_text
            else []
        )

        if not text_chunks and not media_segments:
            continue

        if not text_chunks:
            seg_list = [*at_segments, *media_segments]
            nodes.append(_make_node(seg_list))
            continue

        for chunk_idx, chunk in enumerate(text_chunks):
            segments: List[Dict[str, Any]] = []
            if chunk_idx == 0 and at_segments:
                segments.extend(dict(s) for s in at_segments)
                segments.append({"type": "text", "data": {"text": " "}})
            if convert_face_slash:
                segments.extend(_split_text_and_slash_faces(chunk))
            else:
                segments.append({"type": "text", "data": {"text": chunk}})
            if chunk_idx == len(text_chunks) - 1 and media_segments:
                segments.extend(dict(s) for s in media_segments)
            if member_aliases and segments:
                segments = convert_text_mentions(
                    segments,
                    member_aliases,
                    forbidden_user_ids=peer_bot_set,
                )
            segments = merge_adjacent_mentions(segments)
            has_payload = any(
                seg.get("type") in {"text", "image", "face"}
                and (seg.get("type") != "text" or bool(str((seg.get("data") or {}).get("text") or "").strip()))
                for seg in segments
            )
            if has_payload:
                nodes.append(_make_node(segments))

    return nodes


def _node_preview_line(node: Mapping[str, Any], nickname: str) -> str:
    data = node.get("data")
    content = data.get("content") if isinstance(data, Mapping) else []
    parts: List[str] = []
    if isinstance(content, list):
        for seg in content:
            if not isinstance(seg, Mapping):
                continue
            stype = seg.get("type")
            sdata = seg.get("data") if isinstance(seg.get("data"), Mapping) else {}
            if stype == "text":
                txt = str(sdata.get("text") or "").strip()
                if txt:
                    parts.append(txt)
            elif stype == "image":
                parts.append("[图片]")
            elif stype == "face":
                parts.append("[表情]")
    raw_line = re.sub(r"\s+", " ", " ".join(parts)).strip() or "[消息]"
    if len(raw_line) > 48:
        raw_line = raw_line[:47] + "…"
    return f"{nickname}: {raw_line}"


class OneBotOutboundCodec:
    """Encode :class:`BubbleSpec` into OneBot v11 segments and deliver via :class:`OneBotActions`."""

    def __init__(
        self,
        actions: OneBotActions,
        *,
        bot_qq: str = "",
        nickname: str = "FishBot",
        quote_cache: Optional[QuotePreviewCache] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
        convert_face_slash: bool = False,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self._actions = actions
        self._bot_qq = bot_qq
        self._nickname = nickname
        self._quote_cache = quote_cache
        self._emoji_path_resolver = emoji_path_resolver
        self._convert_face_slash = bool(convert_face_slash)
        self._logger = log or logger

    def encode_bubble(
        self,
        bubble: BubbleSpec,
        *,
        session_key: Optional[SessionKey] = None,
        peer_bot_ids: Iterable[str] = (),
        peer_bot_msg_ids: Iterable[str] = (),
        member_aliases: Optional[Mapping[str, str]] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
    ) -> List[Dict[str, Any]]:
        """Encode a ``BubbleSpec`` into validated OneBot v11 message segments."""
        peer_bot_set = {str(uid).strip() for uid in peer_bot_ids if str(uid).strip()}
        validate_outbound_targets(
            bubble,
            peer_bot_ids=peer_bot_set,
            peer_bot_msg_ids=peer_bot_msg_ids,
            session_key=session_key,
            quote_cache=self._quote_cache,
        )

        voice_bytes = self._load_voice_bytes(bubble)
        if voice_bytes is not None:
            b64_voice = base64.b64encode(voice_bytes).decode("ascii")
            return [{"type": "record", "data": {"file": f"base64://{b64_voice}"}}]

        segments: List[Dict[str, Any]] = []

        if _is_valid_qq_message_id(bubble.quote_msg_id) and not (
            self._quote_cache is not None and session_key is not None
            and self._quote_cache.is_recalled(session_key, str(bubble.quote_msg_id))
        ):
            segments.append({"type": "reply", "data": {"id": str(bubble.quote_msg_id).strip()}})

        for uid in bubble.at_user_ids:
            cleaned_uid = str(uid or "").strip()
            if cleaned_uid == "all":
                segments.append({"type": "at", "data": {"qq": "all"}})
            elif _is_valid_qq_user_id(cleaned_uid):
                segments.append({"type": "at", "data": {"qq": cleaned_uid}})

        sanitized_text = sanitize_outbound_text(bubble.text)
        if sanitized_text:
            if segments and segments[-1].get("type") == "at":
                segments.append({"type": "text", "data": {"text": " "}})
            if self._convert_face_slash:
                segments.extend(_split_text_and_slash_faces(sanitized_text))
            else:
                segments.append({"type": "text", "data": {"text": sanitized_text}})

        if bubble.emoji_id:
            resolver = emoji_path_resolver or self._emoji_path_resolver
            emoji_bytes = self._load_emoji_bytes(bubble.emoji_id, resolver)
            if emoji_bytes is not None:
                b64_emoji = base64.b64encode(emoji_bytes).decode("ascii")
                segments.append(
                    {
                        "type": "image",
                        "data": {
                            "file": f"base64://{b64_emoji}",
                            "sub_type": 1,
                            "summary": "[动画表情]",
                        },
                    }
                )

        if bubble.image_path:
            img_bytes = self._read_file_bytes(Path(bubble.image_path))
            if img_bytes is not None:
                b64_img = base64.b64encode(img_bytes).decode("ascii")
                segments.append(
                    {
                        "type": "image",
                        "data": {
                            "file": f"base64://{b64_img}",
                            "sub_type": 0,
                        },
                    }
                )

        if member_aliases and segments:
            segments = convert_text_mentions(
                segments,
                member_aliases,
                forbidden_user_ids=peer_bot_set,
            )

        segments = merge_adjacent_mentions(segments)

        has_payload_content = any(
            seg.get("type") in {"text", "image", "record", "face", "video", "file"}
            and (seg.get("type") != "text" or bool(str((seg.get("data") or {}).get("text") or "").strip()))
            for seg in segments
        )
        if not has_payload_content:
            return []

        return segments

    async def send_bubble(
        self,
        session_key: SessionKey,
        bubble: BubbleSpec,
        *,
        bubble_index: int = 0,
        peer_bot_ids: Iterable[str] = (),
        peer_bot_msg_ids: Iterable[str] = (),
        member_aliases: Optional[Mapping[str, str]] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
    ) -> DeliveryReceipt:
        """Encode and send a single bubble, returning a committed :class:`DeliveryReceipt`."""
        now = time.time()
        sanitized_preview = sanitize_outbound_text(bubble.text)[:120]
        if not sanitized_preview:
            if bubble.emoji_id:
                sanitized_preview = f"[emoji:{bubble.emoji_id}]"
            elif bubble.image_path:
                sanitized_preview = "[image]"
            elif bubble.voice_bytes or bubble.voice_path:
                sanitized_preview = "[voice]"

        try:
            segments = self.encode_bubble(
                bubble,
                session_key=session_key,
                peer_bot_ids=peer_bot_ids,
                peer_bot_msg_ids=peer_bot_msg_ids,
                member_aliases=member_aliases,
                emoji_path_resolver=emoji_path_resolver,
            )
        except PeerBotTargetError as exc:
            self._logger.warning("Blocked outbound bubble #%d: %s", bubble_index, exc)
            return DeliveryReceipt(
                bubble_index=bubble_index,
                status="blocked",
                text_preview=sanitized_preview,
                error=str(exc),
                timestamp=now,
            )

        if not segments:
            return DeliveryReceipt(
                bubble_index=bubble_index,
                status="aborted",
                text_preview="",
                error="empty_after_sanitization",
                timestamp=now,
            )

        try:
            if session_key.is_group:
                response = await self._actions.send_group_msg(session_key.chat_id, segments)
            else:
                response = await self._actions.send_private_msg(session_key.chat_id, segments)
        except OutboundBlockedError as exc:
            self._logger.warning(
                "OneBot outbound send blocked for %s bubble#%d: %s",
                session_key.canonical,
                bubble_index,
                exc,
            )
            return DeliveryReceipt(
                bubble_index=bubble_index,
                status="blocked",
                text_preview=sanitized_preview,
                error=str(exc),
                timestamp=time.time(),
            )
        except Exception as exc:
            err_str = str(exc)
            retcode = _extract_retcode_from_error(err_str)
            self._logger.warning(
                "OneBot outbound send failed for %s bubble#%d (retcode=%s): %s",
                session_key.canonical,
                bubble_index,
                retcode if retcode is not None else "unknown",
                err_str[:240],
            )
            return DeliveryReceipt(
                bubble_index=bubble_index,
                status="failed",
                text_preview=sanitized_preview,
                error=err_str,
                timestamp=time.time(),
            )

        retcode_val = response.get("retcode") if isinstance(response, Mapping) else None
        if retcode_val not in (None, 0):
            err_detail = str(response.get("wording") or response.get("message") or "nonzero_retcode")
            err_msg = f"OneBot send failed: retcode={retcode_val} detail={err_detail}"
            self._logger.warning(
                "OneBot outbound send returned non-zero retcode for %s bubble#%d (retcode=%s): %s",
                session_key.canonical,
                bubble_index,
                retcode_val,
                err_detail[:200],
            )
            return DeliveryReceipt(
                bubble_index=bubble_index,
                status="failed",
                text_preview=sanitized_preview,
                error=err_msg,
                timestamp=time.time(),
            )

        data = response.get("data") if isinstance(response.get("data"), Mapping) else {}
        sent_msg_id = str(data.get("message_id") or "").strip() or None
        status = "dry_run" if response.get("dry_run") is True else "sent"
        # Use actual wire segments: a record has no text and missing media may be omitted.
        if status == "sent" and self._quote_cache is not None and self._bot_qq and _is_valid_qq_message_id(sent_msg_id):
            kinds = {seg["type"] for seg in segments}
            labels = {"face": "[表情]", "image": "[图片]", "record": "[语音消息]"}
            preview = "".join(
                seg["data"]["text"] if seg["type"] == "text" else labels.get(seg["type"], "")
                for seg in segments
            ).strip()
            self._quote_cache.put(session_key, QuoteInfo(
                msg_id=sent_msg_id, sender_id=self._bot_qq, sender_name=self._nickname,
                sender_role="self", text_preview=preview[:MAX_QUOTE_PREVIEW_CHARS],
                has_image="image" in kinds, has_voice="record" in kinds,
            ))
        return DeliveryReceipt(
            bubble_index=bubble_index,
            status=status,
            msg_id=sent_msg_id,
            text_preview=sanitized_preview,
            timestamp=time.time(),
        )

    async def send_forward_bubbles(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        *,
        bot_qq: str,
        nickname: str = "FishBot",
        title: Optional[str] = None,
        node_max_chars: int = 500,
        peer_bot_ids: Iterable[str] = (),
        peer_bot_msg_ids: Iterable[str] = (),
        member_aliases: Optional[Mapping[str, str]] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
    ) -> DeliveryReceipt:
        """Encode bubbles into ONE merged forward card and send via OneBot forward RPC."""
        now = time.time()
        eff_nickname = str(nickname or "FishBot").strip() or "FishBot"
        raw_title = (
            title
            or next((b.forward_title for b in bubbles if b.forward_title), None)
            or f"{eff_nickname}的详细回复"
        )
        eff_title = sanitize_outbound_text(str(raw_title))[:40] or f"{eff_nickname}的详细回复"
        fallback_preview = f"[合并转发:{eff_title}]"[:120]

        try:
            nodes = encode_forward_nodes(
                bubbles,
                bot_qq=bot_qq,
                nickname=eff_nickname,
                node_max_chars=node_max_chars,
                session_key=session_key,
                peer_bot_ids=peer_bot_ids,
                peer_bot_msg_ids=peer_bot_msg_ids,
                quote_cache=self._quote_cache,
                member_aliases=member_aliases,
                emoji_path_resolver=emoji_path_resolver or self._emoji_path_resolver,
                convert_face_slash=self._convert_face_slash,
            )
        except PeerBotTargetError as exc:
            self._logger.warning("Blocked outbound forward card: %s", exc)
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                text_preview=fallback_preview,
                error=str(exc),
                timestamp=now,
                mode="forward",
                node_count=0,
            )

        if not nodes:
            return DeliveryReceipt(
                bubble_index=0,
                status="aborted",
                text_preview="",
                error="empty_after_sanitization",
                timestamp=now,
                mode="forward",
                node_count=0,
            )

        news = [{"text": _node_preview_line(node, eff_nickname)} for node in nodes[:4]]
        summary = f"共 {len(nodes)} 段内容 · 点击展开查看"
        prompt = f"[合并转发] {eff_title}"
        first_snippet = news[0]["text"] if news else ""
        text_preview = f"[合并转发:{eff_title}] {first_snippet}"[:120]

        try:
            if session_key.is_group:
                response = await self._actions.send_group_forward_msg(
                    session_key.chat_id,
                    nodes,
                    prompt=prompt,
                    summary=summary,
                    source=eff_title,
                    news=news,
                )
            else:
                response = await self._actions.send_private_forward_msg(
                    session_key.chat_id,
                    nodes,
                    prompt=prompt,
                    summary=summary,
                    source=eff_title,
                    news=news,
                )
        except OutboundBlockedError as exc:
            self._logger.warning(
                "OneBot outbound forward blocked for %s: %s",
                session_key.canonical,
                exc,
            )
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                text_preview=text_preview,
                error=str(exc),
                timestamp=time.time(),
                mode="forward",
                node_count=len(nodes),
            )
        except Exception as exc:
            err_str = str(exc)
            retcode = _extract_retcode_from_error(err_str)
            self._logger.warning(
                "OneBot outbound forward failed for %s (retcode=%s): %s",
                session_key.canonical,
                retcode if retcode is not None else "unknown",
                err_str[:240],
            )
            return DeliveryReceipt(
                bubble_index=0,
                status="failed",
                text_preview=text_preview,
                error=err_str,
                timestamp=time.time(),
                mode="forward",
                node_count=len(nodes),
            )

        retcode_val = response.get("retcode") if isinstance(response, Mapping) else None
        if retcode_val not in (None, 0):
            err_detail = str(response.get("wording") or response.get("message") or "nonzero_retcode")
            err_msg = f"OneBot forward send failed: retcode={retcode_val} detail={err_detail}"
            self._logger.warning(
                "OneBot outbound forward returned non-zero retcode for %s (retcode=%s): %s",
                session_key.canonical,
                retcode_val,
                err_detail[:200],
            )
            return DeliveryReceipt(
                bubble_index=0,
                status="failed",
                text_preview=text_preview,
                error=err_msg,
                timestamp=time.time(),
                mode="forward",
                node_count=len(nodes),
            )

        data = response.get("data") if isinstance(response.get("data"), Mapping) else {}
        sent_msg_id = str(data.get("message_id") or "").strip() or None
        status = "dry_run" if response.get("dry_run") is True else "sent"
        if status == "sent" and self._quote_cache is not None and bot_qq and _is_valid_qq_message_id(sent_msg_id):
            self._quote_cache.put(session_key, QuoteInfo(
                msg_id=sent_msg_id, sender_id=bot_qq, sender_name=eff_nickname,
                sender_role="self", text_preview=text_preview,
                has_image=any(seg["type"] == "image" for node in nodes for seg in node["data"]["content"]),
            ))
        return DeliveryReceipt(
            bubble_index=0,
            status=status,
            msg_id=sent_msg_id,
            text_preview=text_preview,
            timestamp=time.time(),
            mode="forward",
            node_count=len(nodes),
        )

    @staticmethod
    def _read_file_bytes(path: Path) -> Optional[bytes]:
        return _read_file_bytes(path)

    def _load_voice_bytes(self, bubble: BubbleSpec) -> Optional[bytes]:
        if bubble.voice_bytes:
            return bubble.voice_bytes
        if bubble.voice_path:
            return _read_file_bytes(Path(bubble.voice_path))
        return None

    def _load_emoji_bytes(
        self,
        emoji_id: str,
        resolver: Optional[Callable[[str], Optional[Path]]],
    ) -> Optional[bytes]:
        return _load_emoji_bytes(emoji_id, resolver)

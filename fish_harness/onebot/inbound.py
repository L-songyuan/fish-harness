"""OneBot v11 inbound message event decoder into canonical FishHarness InboundEvent.

Supports:
- ``text`` & ``markdown`` (deduplicating trailing compatibility text)
- ``at`` (group card/nickname resolution + first-level host-verified ``mentions_bot``)
- ``reply`` (skipping ``0``, strictly route-scoped preview cache, ``get_msg`` fallback,
  and off-event-loop voice-only quote ASR recovery — Contract C8)
- ``face`` (QQ face ID -> Chinese description via clean-room ``qq_face_map``)
- ``image`` (photo vs sticker classification, ``get_image`` fallback, MPO/GIF safe
  normalization & <=8-frame animated storyboard — Contract C6)
- ``mface`` (official QQ market/store stickers: ``data.url`` download + ``data.summary`` fallback)
- ``record`` (OneBot ``get_record(out_format="wav")`` -> configured OpenAI-compatible ASR)
- ``forward`` (bounded recursive ``get_forward_msg`` node extraction)
- ``json`` cards (announcements, miniapps, music/news shares, location cards)
- ``video`` / ``file`` attachments
- Deterministic ``sender_role`` tagging (``owner`` / ``peer_bot`` / ``human`` / ``self``)
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple
from uuid import uuid4
import asyncio
import base64
import hashlib
import json
import logging
import re
import time

from fish_harness.config import HarnessConfig
from fish_harness.types import (
    InboundEvent,
    MediaAttachment,
    MediaKind,
    QuoteInfo,
    SenderRole,
    SessionKey,
)
from fish_harness.onebot.actions import OneBotActions
from fish_harness.onebot.media import (
    MediaResolver,
    NormalizedImage,
    normalize_image_for_storage,
    slice_long_image,
)
from fish_harness.onebot.qq_face_map import describe_qq_face


logger = logging.getLogger("fish_harness.onebot.inbound")

MAX_FORWARD_DEPTH = 2
MAX_FORWARD_NODES = 25
MAX_FORWARD_PREVIEW_CHARS = 2400
MAX_QUOTE_PREVIEW_CHARS = 300
_AUDIO_FILE_SUFFIXES = (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".amr", ".silk", ".spx")
_MEMBER_CACHE_TTL_SEC = 600.0


class ASRProtocol(Protocol):
    @property
    def enabled(self) -> bool: ...

    async def safe_transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
    ) -> Optional[str]: ...


def _clean_text(value: Any) -> str:
    return str(value or "").strip()


def _truncate(text: str, limit: int) -> str:
    s = text.strip()
    if len(s) <= limit:
        return s
    return s[: max(1, limit - 1)].rstrip() + "…"


class QuotePreviewCache:
    """Bounded LRU cache for resolved message previews, strictly scoped by ``(session_key, msg_id)``.

    Prevents colliding numeric ``msg_id`` values from leaking across different QQ groups or DMs
    (Contract C8) and preserves resolved previews + voice transcripts after the original scrolls
    out of the LLM context window.
    """

    def __init__(self, max_entries: int = 2000) -> None:
        self._max_entries = max(16, int(max_entries))
        self._entries: OrderedDict[Tuple[str, str], QuoteInfo] = OrderedDict()
        self._recalled: OrderedDict[tuple[str, str], str] = OrderedDict()

    def _key(self, session_key: SessionKey | str, msg_id: str) -> Tuple[str, str]:
        sk = session_key.canonical if isinstance(session_key, SessionKey) else str(session_key).strip()
        return (sk, str(msg_id).strip())

    def get(
        self,
        session_key: SessionKey | str,
        msg_id: str,
        *,
        expected_sender_id: Optional[str] = None,
    ) -> Optional[QuoteInfo]:
        key = self._key(session_key, msg_id)
        item = self._entries.get(key)
        if item is None:
            return None
        if expected_sender_id and item.sender_id and item.sender_id != str(expected_sender_id).strip():
            return None
        self._entries.move_to_end(key)
        return item

    def put(self, session_key: SessionKey | str, info: QuoteInfo) -> None:
        if not info.msg_id or info.msg_id == "0":
            return
        key = self._key(session_key, info.msg_id)
        if key in self._recalled:
            return
        self._entries[key] = info
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def recall(self, session_key: SessionKey, msg_id: str, sender_id: str) -> bool:
        """Forget a preview and prevent a late decode or get_msg from restoring it."""
        key = self._key(session_key, msg_id)
        item = self._entries.get(key)
        if key in self._recalled or (item and item.sender_id and item.sender_id != sender_id):
            return False
        self._entries.pop(key, None)
        self._recalled[key] = sender_id
        if len(self._recalled) > self._max_entries:
            self._recalled.popitem(last=False)
        return True

    def is_recalled(self, session_key: SessionKey | str, msg_id: str, sender_id: str = "") -> bool:
        author = self._recalled.get(self._key(session_key, msg_id))
        return author is not None and (not sender_id or author == sender_id)

    def get_sender_role(self, session_key: SessionKey | str, msg_id: str) -> Optional[SenderRole]:
        item = self.get(session_key, msg_id)
        return item.sender_role if item is not None else None

    def is_peer_bot_message(self, session_key: SessionKey | str, msg_id: str) -> bool:
        item = self.get(session_key, msg_id)
        return bool(item is not None and item.sender_role == "peer_bot")

    def __len__(self) -> int:
        return len(self._entries)


def _is_sticker_image_segment(data: Mapping[str, Any]) -> bool:
    """Classify an OneBot image segment as a sticker/emoji vs a regular photo."""
    sub_type = data.get("sub_type")
    if sub_type is None:
        sub_type = data.get("subType")
    try:
        sub_type_int = int(sub_type) if sub_type is not None and str(sub_type).strip() != "" else 0
    except (TypeError, ValueError):
        sub_type_int = 0

    summary = _clean_text(data.get("summary"))
    if sub_type_int not in {0, 4, 9}:
        return True
    if summary and summary != "[图片]":
        return True
    return False


def _is_audio_segment(segment: Mapping[str, Any]) -> bool:
    seg_type = str(segment.get("type") or "").strip().lower()
    if seg_type in {"record", "voice"}:
        return True
    if seg_type != "file":
        return False
    data = segment.get("data")
    if not isinstance(data, Mapping):
        return False
    mime = _clean_text(data.get("mime_type") or data.get("mimeType")).lower()
    name = _clean_text(
        data.get("name") or data.get("file_name") or data.get("filename") or data.get("file")
    ).lower()
    return mime.startswith("audio/") or name.endswith(_AUDIO_FILE_SUFFIXES)


def _parse_json_card_text(raw_json_str: str) -> str:
    """Best-effort compact readable summary of a QQ OneBot ``json`` card segment."""
    cleaned = _clean_text(raw_json_str)
    if not cleaned:
        return "[卡片]"
    try:
        parsed = json.loads(cleaned)
    except (ValueError, TypeError):
        return "[卡片]"
    if not isinstance(parsed, Mapping):
        return "[卡片]"

    app_name = _clean_text(parsed.get("app"))
    meta = parsed.get("meta")
    if not isinstance(meta, Mapping):
        meta = {}

    if app_name == "com.tencent.mannounce":
        ann = meta.get("mannounce") if isinstance(meta.get("mannounce"), Mapping) else {}
        title = _clean_text(ann.get("title"))
        text = _clean_text(ann.get("text"))
        if ann.get("encode") == 1:
            try:
                title = base64.b64decode(title).decode("utf-8", errors="replace") if title else ""
                text = base64.b64decode(text).decode("utf-8", errors="replace") if text else ""
            except Exception:
                pass
        body = " - ".join(part for part in (title, text) if part)
        return f"[群公告] {_truncate(body, 220)}" if body else "[群公告]"

    if app_name == "com.tencent.miniapp_01":
        detail = meta.get("detail_1") if isinstance(meta.get("detail_1"), Mapping) else {}
        tag = _clean_text(detail.get("title")) or "小程序"
        desc = _clean_text(detail.get("desc"))
        url = _clean_text(detail.get("qqdocurl") or detail.get("url"))
        parts = [f"[{tag}]"]
        if desc:
            parts.append(_truncate(desc, 160))
        if url:
            parts.append(url)
        return " ".join(parts)

    if app_name in {"com.tencent.music.lua", "com.tencent.structmsg"}:
        music = meta.get("music") if isinstance(meta.get("music"), Mapping) else {}
        news = meta.get("news") if isinstance(meta.get("news"), Mapping) else {}
        block = music or news
        tag = _clean_text(block.get("tag")) or ("音乐分享" if music else "分享")
        title = _clean_text(block.get("title"))
        desc = _clean_text(block.get("desc"))
        jump = _clean_text(block.get("jumpUrl") or block.get("musicUrl"))
        pieces = [f"[{tag}]"]
        if title:
            pieces.append(title)
        if desc:
            pieces.append(f"- {_truncate(desc, 120)}")
        if jump:
            pieces.append(jump)
        if len(pieces) > 1:
            return " ".join(pieces)

    if app_name == "com.tencent.map":
        loc = meta.get("Location.Search") if isinstance(meta.get("Location.Search"), Mapping) else {}
        name = _clean_text(loc.get("name"))
        addr = _clean_text(loc.get("address"))
        body = " ".join(p for p in (name, addr) if p)
        return f"[位置] {body}" if body else "[位置]"

    for nested_key in ("news", "feed", "miniapp", "detail_1"):
        block = meta.get(nested_key)
        if isinstance(block, Mapping):
            title = _clean_text(block.get("title"))
            desc = _clean_text(block.get("desc"))
            url = _clean_text(block.get("jumpUrl") or block.get("qqdocurl") or block.get("url"))
            if title or desc:
                summary = " - ".join(p for p in (title, _truncate(desc, 120)) if p)
                return f"[卡片] {summary}" + (f" {url}" if url else "")

    prompt = _clean_text(parsed.get("prompt") or meta.get("prompt"))
    if prompt:
        return f"[卡片] {_truncate(prompt, 160)}"
    return f"[卡片:{app_name}]" if app_name else "[卡片]"


class OneBotInboundCodec:
    """Decode OneBot v11 ``message`` payloads into canonical :class:`InboundEvent` objects."""

    def __init__(
        self,
        config: HarnessConfig,
        actions: OneBotActions,
        *,
        media_resolver: Optional[MediaResolver] = None,
        asr: Optional[ASRProtocol] = None,
        quote_cache: Optional[QuotePreviewCache] = None,
        media_cache_dir: Optional[Path] = None,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self._config = config
        self._actions = actions
        self._media_resolver = media_resolver or MediaResolver(get_image_fn=actions.get_image)
        self._asr = asr
        self._quote_cache = quote_cache if quote_cache is not None else QuotePreviewCache()
        self._media_cache_dir = media_cache_dir or config.media_cache_dir
        self._logger = log or logger
        self._member_name_cache: Dict[Tuple[str, str], Tuple[float, str]] = {}

    @property
    def quote_cache(self) -> QuotePreviewCache:
        return self._quote_cache

    def classify_sender_role(self, user_id: str, group_id: Optional[str] = None) -> SenderRole:
        """Deterministically tag sender role from host configuration (never model-guessable)."""
        uid = str(user_id or "").strip()
        if not uid:
            return "human"
        if uid == self._config.bot_qq:
            return "self"
        if uid == self._config.owner_qq:
            return "owner"
        if self._config.is_peer_bot(uid, group_id):
            return "peer_bot"
        return "human"

    def raw_payload_mentions_bot(self, payload: Mapping[str, Any]) -> bool:
        """Fast zero-RPC check for a genuine first-level OneBot ``at`` segment targeting ``bot_qq``."""
        message = payload.get("message")
        if not isinstance(message, list):
            return False
        bot_qq = str(self._config.bot_qq or "").strip()
        if not bot_qq:
            return False
        for seg in message:
            if not isinstance(seg, Mapping):
                continue
            if str(seg.get("type") or "").strip().lower() != "at":
                continue
            data = seg.get("data")
            if isinstance(data, Mapping) and _clean_text(data.get("qq")) == bot_qq:
                return True
        return False

    def is_allowed_session(
        self,
        session_key: SessionKey,
        sender_id: Optional[str] = None,
        *,
        mentions_bot: bool = False,
        for_outbound: bool = False,
    ) -> bool:
        """Check configured allowlists for private & group chats.

        - Private chats: restricted to ``owner_qq`` and ``allowed_private_user_ids``.
        - Group chats: restricted to ``allowed_group_ids``.
        - When ``group_chat_paused=True`` on inbound traffic, ONLY ``owner_qq`` messages with
          a real first-level QQ ``@bot`` pass through to ``sq_eq.py``'s pause bypass (D3).
        """
        owner_qq = str(self._config.owner_qq or "").strip()
        if session_key.is_private:
            if not self._config.is_allowed_private_user(session_key.chat_id):
                return False
            if sender_id is not None and not self._config.is_allowed_private_user(str(sender_id).strip()):
                return False
            return True

        if session_key.chat_id not in self._config.allowed_group_ids:
            return False

        if for_outbound:
            return True

        if self._config.group_chat_paused:
            is_owner = bool(owner_qq) and sender_id is not None and str(sender_id).strip() == owner_qq
            return bool(is_owner and mentions_bot)

        return True

    def is_allowed_raw_payload(self, payload: Mapping[str, Any]) -> bool:
        """Zero-RPC pre-decode allowlist gate for raw OneBot v11 ``message`` payloads (D1 & D3)."""
        if str(payload.get("post_type") or "").strip() != "message":
            return False

        message_type = str(payload.get("message_type") or "").strip().lower()
        if message_type not in {"private", "group"}:
            return False

        sender_raw = payload.get("sender")
        sender = sender_raw if isinstance(sender_raw, Mapping) else {}
        sender_id = _clean_text(payload.get("user_id") or sender.get("user_id"))
        if not sender_id:
            return False

        if message_type == "group":
            group_id = _clean_text(payload.get("group_id"))
            if not group_id:
                return False
            session_key = SessionKey(chat_type="group", chat_id=group_id)
        else:
            session_key = SessionKey(chat_type="private", chat_id=sender_id)

        return self.is_allowed_session(
            session_key,
            sender_id,
            mentions_bot=self.raw_payload_mentions_bot(payload),
            for_outbound=False,
        )

    async def decode_message_event(self, payload: Mapping[str, Any]) -> Optional[InboundEvent]:
        """Decode an OneBot v11 ``post_type == 'message'`` payload into an ``InboundEvent``."""
        if str(payload.get("post_type") or "").strip() != "message":
            return None

        message_type = str(payload.get("message_type") or "").strip().lower()
        if message_type not in {"private", "group"}:
            return None

        sender_raw = payload.get("sender")
        sender = sender_raw if isinstance(sender_raw, Mapping) else {}
        sender_id = _clean_text(payload.get("user_id") or sender.get("user_id"))
        if not sender_id:
            return None

        if message_type == "group":
            group_id = _clean_text(payload.get("group_id"))
            if not group_id:
                return None
            session_key = SessionKey(chat_type="group", chat_id=group_id)
        else:
            group_id = None
            session_key = SessionKey(chat_type="private", chat_id=sender_id)

        msg_id = _clean_text(payload.get("message_id")) or f"evt-{uuid4().hex[:12]}"
        raw_time = payload.get("time")
        try:
            timestamp = float(raw_time) if raw_time is not None else time.time()
        except (TypeError, ValueError):
            timestamp = time.time()

        sender_name = _clean_text(sender.get("nickname"))
        group_card = _clean_text(sender.get("card")) or None
        sender_role = self.classify_sender_role(sender_id, group_id)

        best_name = group_card or sender_name
        if best_name:
            self._cache_member_name(group_id or "", sender_id, best_name)

        segments = self._normalize_segments(payload.get("message"), payload.get("raw_message"))
        text_parts: List[str] = []
        attachments: List[MediaAttachment] = []
        mentioned_ids: List[str] = []
        mentions_bot = False
        quote_info: Optional[QuoteInfo] = None
        is_forward = False
        forward_previews: List[str] = []
        saw_markdown = False

        for idx, segment in enumerate(segments):
            seg_type = str(segment.get("type") or "").strip().lower()
            seg_data = segment.get("data")
            if not isinstance(seg_data, Mapping):
                seg_data = {}

            if seg_type == "markdown":
                md_text = _clean_text(seg_data.get("content") or seg_data.get("text"))
                if md_text:
                    text_parts.append(md_text)
                    saw_markdown = True
                continue

            if seg_type == "text":
                raw_text = str(seg_data.get("text") or "")
                if saw_markdown and raw_text.strip() in {"", "[markdown]", "[该消息不支持查看]"}:
                    continue
                if raw_text:
                    text_parts.append(raw_text)
                continue

            if seg_type == "at":
                target_qq = _clean_text(seg_data.get("qq"))
                if not target_qq:
                    continue
                if target_qq.lower() == "all":
                    if "all" not in mentioned_ids:
                        mentioned_ids.append("all")
                    text_parts.append("@全体成员 ")
                else:
                    if target_qq not in mentioned_ids:
                        mentioned_ids.append(target_qq)
                    if target_qq == self._config.bot_qq:
                        mentions_bot = True
                    target_name = await self._resolve_display_name(
                        group_id,
                        target_qq,
                        fallback_name=_clean_text(seg_data.get("name")),
                    )
                    text_parts.append(f"@{target_name} ")
                continue

            if seg_type == "reply":
                reply_id = _clean_text(seg_data.get("id"))
                if reply_id and reply_id != "0" and quote_info is None:
                    quote_info = await self._resolve_quote(session_key, reply_id)
                continue

            if seg_type == "face":
                face_id = _clean_text(seg_data.get("id"))
                text_parts.append(describe_qq_face(face_id))
                continue

            if seg_type == "image":
                atts, fallback_label = await self._decode_image_segment(
                    seg_data,
                    msg_id=msg_id,
                    seg_index=idx,
                )
                if atts:
                    attachments.extend(atts)
                elif fallback_label:
                    text_parts.append(fallback_label)
                continue

            if seg_type == "mface":
                att, fallback_label = await self._decode_mface_segment(
                    seg_data,
                    msg_id=msg_id,
                    seg_index=idx,
                )
                if att is not None:
                    attachments.append(att)
                if fallback_label and att is None:
                    text_parts.append(fallback_label)
                continue

            if seg_type == "record":
                att, voice_text = await self._decode_record_segment(
                    seg_data,
                    msg_id=msg_id,
                    seg_index=idx,
                )
                if att is not None:
                    attachments.append(att)
                if voice_text:
                    text_parts.append(voice_text)
                continue

            if seg_type == "forward":
                is_forward = True
                fwd_id = _clean_text(seg_data.get("id") or seg_data.get("res_id"))
                preview = await self._resolve_forward_preview(
                    forward_id=fwd_id or None,
                    message_id=msg_id if not fwd_id else None,
                    depth=0,
                )
                if preview:
                    forward_previews.append(preview)
                else:
                    forward_previews.append("[合并转发消息]")
                continue

            if seg_type == "json":
                card_text = _parse_json_card_text(str(seg_data.get("data") or ""))
                if card_text:
                    text_parts.append(card_text)
                continue

            if seg_type == "xml":
                text_parts.append("[XML卡片]")
                continue

            if seg_type == "share":
                title = _clean_text(seg_data.get("title"))
                url = _clean_text(seg_data.get("url"))
                summary = " ".join(p for p in (title, url) if p)
                text_parts.append(f"[链接分享] {summary}" if summary else "[链接分享]")
                continue

            if seg_type == "video":
                file_name = _clean_text(seg_data.get("file") or seg_data.get("name"))
                attachments.append(
                    MediaAttachment(
                        media_id=f"{msg_id}_video_{idx}",
                        kind="video",
                        mime_type="video/mp4",
                        caption=file_name or "[视频]",
                        url=_clean_text(seg_data.get("url")) or None,
                    )
                )
                text_parts.append("[视频]")
                continue

            if seg_type == "file":
                file_name = _clean_text(
                    seg_data.get("name") or seg_data.get("file_name") or seg_data.get("file")
                )
                attachments.append(
                    MediaAttachment(
                        media_id=f"{msg_id}_file_{idx}",
                        kind="file",
                        mime_type=_clean_text(seg_data.get("mime_type")) or "application/octet-stream",
                        caption=file_name or "[文件]",
                        url=_clean_text(seg_data.get("url")) or None,
                    )
                )
                text_parts.append(f"[文件: {file_name}]" if file_name else "[文件]")
                continue

        combined_text = "".join(text_parts).strip()
        combined_text = re.sub(r"[ \t]{2,}", " ", combined_text).strip()
        forward_preview = "\n".join(forward_previews).strip() if forward_previews else None

        # A later slow segment may have yielded to a recall of the quote or this message.
        if self._quote_cache.is_recalled(session_key, msg_id, sender_id):
            return None
        if quote_info and self._quote_cache.is_recalled(session_key, quote_info.msg_id):
            quote_info = None
        event = InboundEvent(
            event_id=f"ob_{session_key.canonical}_{msg_id}_{uuid4().hex[:8]}",
            msg_id=msg_id,
            session_key=session_key,
            timestamp=timestamp,
            sender_id=sender_id,
            sender_name=sender_name,
            group_card=group_card,
            sender_role=sender_role,
            text=combined_text,
            raw_segments=segments,
            attachments=attachments,
            mentions_bot=mentions_bot,
            mentioned_ids=mentioned_ids,
            quote=quote_info,
            is_forward=is_forward,
            forward_preview=forward_preview,
        )

        self._cache_event_as_quote(event)
        return event

    def _cache_event_as_quote(self, event: InboundEvent) -> None:
        voice_att = next((a for a in event.attachments if a.kind == "voice"), None)
        has_image = any(a.is_visual for a in event.attachments)
        has_voice = voice_att is not None
        voice_transcript = voice_att.transcript if voice_att is not None else None
        preview = event.text
        if not preview:
            if voice_transcript:
                preview = f"[语音] {voice_transcript}"
            elif has_voice:
                preview = "[语音消息]"
            elif has_image:
                preview = "[图片]"
            elif event.is_forward and event.forward_preview:
                preview = f"[合并转发] {event.forward_preview}"

        self._quote_cache.put(
            event.session_key,
            QuoteInfo(
                msg_id=event.msg_id,
                sender_id=event.sender_id,
                sender_name=event.display_name,
                sender_role=event.sender_role,
                text_preview=_truncate(preview, MAX_QUOTE_PREVIEW_CHARS),
                has_image=has_image,
                has_voice=has_voice,
                voice_transcript=voice_transcript,
            ),
        )

    @staticmethod
    def _normalize_segments(message: Any, raw_message: Any) -> List[Dict[str, Any]]:
        if isinstance(message, list):
            return [dict(seg) for seg in message if isinstance(seg, Mapping)]
        if isinstance(message, str) and message:
            return [{"type": "text", "data": {"text": message}}]
        if isinstance(raw_message, str) and raw_message:
            return [{"type": "text", "data": {"text": raw_message}}]
        return []

    def _cache_member_name(self, group_id: str, user_id: str, name: str) -> None:
        if not user_id or not name:
            return
        self._member_name_cache[(group_id, user_id)] = (time.monotonic() + _MEMBER_CACHE_TTL_SEC, name)

    async def _resolve_display_name(
        self,
        group_id: Optional[str],
        user_id: str,
        *,
        fallback_name: str = "",
    ) -> str:
        uid = str(user_id).strip()
        if not uid:
            return fallback_name
        if uid == self._config.bot_qq:
            return self._config.nickname

        cache_key = (group_id or "", uid)
        cached = self._member_name_cache.get(cache_key)
        if cached and cached[0] > time.monotonic():
            return cached[1]

        resolved = ""
        if group_id:
            info = await self._actions.get_group_member_info(group_id, uid, no_cache=False)
            if isinstance(info, Mapping):
                resolved = _clean_text(info.get("card")) or _clean_text(info.get("nickname"))
        if not resolved:
            stranger = await self._actions.get_stranger_info(uid, no_cache=False)
            if isinstance(stranger, Mapping):
                resolved = _clean_text(stranger.get("nickname") or stranger.get("nick"))

        final_name = resolved or fallback_name or uid
        if resolved:
            self._cache_member_name(group_id or "", uid, resolved)
        return final_name

    async def _decode_image_segment(
        self,
        data: Mapping[str, Any],
        *,
        msg_id: str,
        seg_index: int,
    ) -> Tuple[List[MediaAttachment], str]:
        is_sticker = _is_sticker_image_segment(data)
        summary = _clean_text(data.get("summary"))
        url = _clean_text(data.get("url")) or None
        raw_bytes = await self._media_resolver.resolve_image_bytes(data)

        if raw_bytes is None:
            fallback = summary or ("[动画表情]" if is_sticker else "[图片]")
            return [], fallback

        try:
            norm: NormalizedImage = await asyncio.to_thread(
                normalize_image_for_storage,
                raw_bytes,
                build_storyboard=True,
            )
        except ValueError as exc:
            self._logger.warning("Failed to normalize inbound image msg=%s: %s", msg_id, exc)
            return [], summary or "[图片]"

        kind: MediaKind
        if norm.animated and norm.storyboard is not None:
            kind = "gif_storyboard"
        elif is_sticker:
            kind = "sticker"
        else:
            kind = "image"

        base_media_id = f"{msg_id}_img_{seg_index}_{norm.sha256[:8]}"
        storage_local_path = await self._maybe_cache_media(norm.storage_bytes, norm.sha256, norm.mime_type)

        # Smart auto-overlap tiling for static long vertical / wide horizontal images.
        if kind == "image" and not norm.animated:
            try:
                slice_result = await asyncio.to_thread(slice_long_image, norm.storage_bytes)
            except ValueError as exc:
                self._logger.warning("Failed to slice long image msg=%s: %s", msg_id, exc)
                slice_result = None

            if slice_result is not None and len(slice_result.tiles) >= 2:
                tile_attachments: List[MediaAttachment] = []
                axis_label = "y" if slice_result.orientation == "vertical" else "x"
                omitted_desc = ", ".join(
                    f"{axis_label}={lo}..{hi}" for lo, hi in slice_result.omitted_ranges
                )
                for tile_pos, tile in enumerate(slice_result.tiles):
                    tile_local_path = await self._maybe_cache_media(
                        tile.vision_bytes,
                        f"{norm.sha256}_tile_{tile.index}_vision",
                        tile.mime_type,
                    )
                    tile_b64 = base64.b64encode(tile.vision_bytes).decode("ascii")
                    tile_sha256 = hashlib.sha256(tile.vision_bytes).hexdigest()
                    tile_media_id = f"{base_media_id}_tile_{tile.index}"
                    box_desc = (
                        f"y={tile.box[1]}..{tile.box[3]}"
                        if slice_result.orientation == "vertical"
                        else f"x={tile.box[0]}..{tile.box[2]}"
                    )
                    tile_caption = (
                        f"长图切片 {tile.index}/{slice_result.total_tiles} "
                        f"(原图 media_id={base_media_id}, {slice_result.orig_width}x{slice_result.orig_height}, "
                        f"区域 {box_desc})"
                    )
                    if tile_pos == len(slice_result.tiles) - 1 and omitted_desc:
                        tile_caption += (
                            f"；中间省略区域 {omitted_desc} 未自动展示，"
                            f'如需查看请调用 crop_zoom(media_id="{base_media_id}", ...) 读取无损原图'
                        )

                    tile_extra: Dict[str, Any] = {
                        "source": "image",
                        "source_format": norm.source_format,
                        "is_sticker": False,
                        "storage_mime_type": norm.mime_type,
                        "source_media_id": base_media_id,
                        "source_sha256": norm.sha256,
                        "orig_width": slice_result.orig_width,
                        "orig_height": slice_result.orig_height,
                        "tile_index": tile.index,
                        "tile_total": slice_result.total_tiles,
                        "tile_box": list(tile.box),
                        "is_long_image_tile": True,
                        "long_image_orientation": slice_result.orientation,
                        "tile_max_overlap_ratio": slice_result.tile_max_overlap_ratio,
                    }
                    if storage_local_path:
                        tile_extra["storage_path"] = str(storage_local_path)
                    if slice_result.omitted_ranges:
                        tile_extra["omitted_ranges"] = [list(r) for r in slice_result.omitted_ranges]

                    tile_attachments.append(
                        MediaAttachment(
                            media_id=tile_media_id,
                            kind="image",
                            mime_type=tile.mime_type,
                            local_path=tile_local_path,
                            data_b64=tile_b64,
                            animated=False,
                            frame_count=1,
                            caption=tile_caption,
                            width=tile.width,
                            height=tile.height,
                            sha256=tile_sha256,
                            url=url,
                            extra=tile_extra,
                        )
                    )
                return tile_attachments, ""

        if norm.vision_bytes == norm.storage_bytes and norm.vision_mime_type == norm.mime_type:
            vision_local_path = storage_local_path
        else:
            vision_local_path = await self._maybe_cache_media(
                norm.vision_bytes,
                f"{norm.sha256}_vision",
                norm.vision_mime_type,
            )
        vision_b64 = base64.b64encode(norm.vision_bytes).decode("ascii")

        caption = summary if (summary and summary != "[图片]") else None
        extra: Dict[str, Any] = {
            "source": "image",
            "source_format": norm.source_format,
            "is_sticker": is_sticker,
            "storage_mime_type": norm.mime_type,
            "orig_width": norm.width,
            "orig_height": norm.height,
        }
        if storage_local_path:
            extra["storage_path"] = storage_local_path
        if norm.storyboard is not None:
            extra["storyboard_frames"] = list(norm.storyboard.frame_indices)
            extra["storyboard_timestamps_ms"] = list(norm.storyboard.timestamps_ms)
            extra["duration_ms"] = norm.storyboard.duration_ms

        return (
            [
                MediaAttachment(
                    media_id=base_media_id,
                    kind=kind,
                    mime_type=norm.vision_mime_type,
                    local_path=vision_local_path,
                    data_b64=vision_b64,
                    animated=norm.animated,
                    frame_count=norm.frame_count,
                    caption=caption,
                    width=norm.vision_width or norm.width,
                    height=norm.vision_height or norm.height,
                    sha256=norm.sha256,
                    url=url,
                    extra=extra,
                )
            ],
            "",
        )

    async def _decode_mface_segment(
        self,
        data: Mapping[str, Any],
        *,
        msg_id: str,
        seg_index: int,
    ) -> Tuple[Optional[MediaAttachment], str]:
        """Decode QQ official market/store sticker (``mface``)."""
        summary = _clean_text(data.get("summary"))
        url = _clean_text(data.get("url"))
        emoji_id = _clean_text(data.get("emoji_id"))
        package_id = _clean_text(data.get("emoji_package_id"))
        fallback_label = summary if summary else (f"[商城表情:{emoji_id}]" if emoji_id else "[商城表情]")

        raw_bytes: Optional[bytes] = None
        if url:
            raw_bytes = await self._media_resolver.resolve_url_bytes(url)

        if raw_bytes is None:
            return None, fallback_label

        try:
            norm = await asyncio.to_thread(
                normalize_image_for_storage,
                raw_bytes,
                build_storyboard=True,
            )
        except ValueError as exc:
            self._logger.warning("Failed to normalize inbound mface msg=%s: %s", msg_id, exc)
            return None, fallback_label

        kind: MediaKind = "gif_storyboard" if (norm.animated and norm.storyboard is not None) else "sticker"
        storage_local_path = await self._maybe_cache_media(norm.storage_bytes, norm.sha256, norm.mime_type)
        if norm.vision_bytes == norm.storage_bytes and norm.vision_mime_type == norm.mime_type:
            vision_local_path = storage_local_path
        else:
            vision_local_path = await self._maybe_cache_media(
                norm.vision_bytes,
                f"{norm.sha256}_vision",
                norm.vision_mime_type,
            )
        vision_b64 = base64.b64encode(norm.vision_bytes).decode("ascii")

        mface_extra: Dict[str, Any] = {
            "source": "mface",
            "emoji_id": emoji_id,
            "emoji_package_id": package_id,
            "source_format": norm.source_format,
            "is_sticker": True,
        }
        if storage_local_path and storage_local_path != vision_local_path:
            mface_extra["storage_path"] = storage_local_path

        return (
            MediaAttachment(
                media_id=f"{msg_id}_mface_{seg_index}_{norm.sha256[:8]}",
                kind=kind,
                mime_type=norm.vision_mime_type,
                local_path=vision_local_path,
                data_b64=vision_b64,
                animated=norm.animated,
                frame_count=norm.frame_count,
                caption=summary or fallback_label,
                width=norm.vision_width or norm.width,
                height=norm.vision_height or norm.height,
                sha256=norm.sha256,
                url=url or None,
                extra=mface_extra,
            ),
            fallback_label,
        )

    async def _decode_record_segment(
        self,
        data: Mapping[str, Any],
        *,
        msg_id: str,
        seg_index: int,
    ) -> Tuple[Optional[MediaAttachment], str]:
        wav_bytes = await self._fetch_record_wav_bytes(data)
        transcript: Optional[str] = None
        sha256: Optional[str] = None
        asr_ms = 0.0

        if wav_bytes:
            sha256 = hashlib.sha256(wav_bytes).hexdigest()
            if self._asr is not None and self._asr.enabled:
                asr_t0 = time.perf_counter()
                transcript = await self._asr.safe_transcribe_bytes(
                    wav_bytes,
                    filename="voice.wav",
                    mime_type="audio/wav",
                )
                asr_ms = round((time.perf_counter() - asr_t0) * 1000.0, 2)

        att = MediaAttachment(
            media_id=f"{msg_id}_voice_{seg_index}",
            kind="voice",
            mime_type="audio/wav",
            transcript=transcript,
            sha256=sha256,
            extra={
                "file": _clean_text(data.get("file")),
                "file_id": _clean_text(data.get("file_id")),
                "asr_ms": asr_ms,
            },
        )
        voice_text = f"[语音] {transcript}" if transcript else "[语音消息]"
        return att, voice_text

    async def _fetch_record_wav_bytes(self, data: Mapping[str, Any]) -> Optional[bytes]:
        file_id = _clean_text(data.get("file_id"))
        file_name = _clean_text(data.get("file"))

        if file_id or file_name:
            record_detail = await self._actions.get_record(
                file_name=file_name or None,
                file_id=file_id or None,
                out_format="wav",
            )
            if isinstance(record_detail, Mapping):
                resolved = await self._media_resolver.resolve_image_bytes(record_detail)
                if resolved:
                    return resolved

        return await self._media_resolver.resolve_image_bytes(data)

    async def _resolve_quote(self, session_key: SessionKey, reply_id: str) -> Optional[QuoteInfo]:
        """Resolve quoted message strictly within ``session_key``, recovering voice-only transcripts."""
        if self._quote_cache.is_recalled(session_key, reply_id):
            return None
        cached = self._quote_cache.get(session_key, reply_id)
        if cached is not None:
            if (
                cached.sender_role != "self" and cached.has_voice and not cached.voice_transcript
                and self._asr and self._asr.enabled
            ):
                recovered = await self._recover_quote_via_get_msg(session_key, reply_id)
                if recovered is not None:
                    self._quote_cache.put(session_key, recovered)
                    return recovered
            return cached

        resolved = await self._recover_quote_via_get_msg(session_key, reply_id)
        if resolved is not None:
            self._quote_cache.put(session_key, resolved)
            return resolved

        return QuoteInfo(msg_id=reply_id)

    async def _recover_quote_via_get_msg(
        self,
        session_key: SessionKey,
        reply_id: str,
    ) -> Optional[QuoteInfo]:
        detail = await self._actions.get_msg(reply_id)
        if not isinstance(detail, Mapping):
            return None
        if _clean_text(detail.get("message_id")) not in {"", reply_id}:
            return None

        detail_type = _clean_text(detail.get("message_type")).lower()
        if session_key.is_group:
            if detail_type and detail_type != "group":
                return None
            detail_group = _clean_text(detail.get("group_id"))
            if detail_group != session_key.chat_id:
                return None
        else:
            if detail_type and detail_type != "private":
                return None
            if _clean_text(detail.get("group_id")) not in {"", "0"}:
                return None
            raw_sender = detail.get("sender")
            sender_check = _clean_text(
                detail.get("user_id")
                or (raw_sender.get("user_id") if isinstance(raw_sender, Mapping) else "")
            )
            if sender_check == self._config.bot_qq:
                if _clean_text(detail.get("target_id")) != session_key.chat_id:
                    return None
            elif sender_check != session_key.chat_id:
                return None

        sender_raw = detail.get("sender")
        sender = sender_raw if isinstance(sender_raw, Mapping) else {}
        sender_id = _clean_text(detail.get("user_id") or sender.get("user_id"))
        sender_name = _clean_text(sender.get("card")) or _clean_text(sender.get("nickname")) or sender_id
        group_id = session_key.chat_id if session_key.is_group else None
        sender_role = self.classify_sender_role(sender_id, group_id)

        segments = self._normalize_segments(detail.get("message"), detail.get("raw_message"))
        preview_parts: List[str] = []
        has_image = False
        has_voice = False
        voice_transcript: Optional[str] = None
        first_audio_seg: Optional[Mapping[str, Any]] = None

        for seg in segments:
            stype = str(seg.get("type") or "").strip().lower()
            sdata = seg.get("data") if isinstance(seg.get("data"), Mapping) else {}
            if stype == "text":
                t = str(sdata.get("text") or "")
                if t:
                    preview_parts.append(t)
            elif stype == "face":
                preview_parts.append(describe_qq_face(sdata.get("id") or ""))
            elif stype == "at":
                qq = _clean_text(sdata.get("qq"))
                if qq:
                    preview_parts.append("@全体成员" if qq == "all" else f"@{qq}")
            elif stype in {"image", "mface"}:
                has_image = True
                summary = _clean_text(sdata.get("summary"))
                preview_parts.append(summary or ("[商城表情]" if stype == "mface" else "[图片]"))
            elif _is_audio_segment(seg):
                has_voice = True
                if first_audio_seg is None:
                    first_audio_seg = seg
            elif stype == "json":
                preview_parts.append(_parse_json_card_text(str(sdata.get("data") or "")))
            elif stype == "forward":
                preview_parts.append("[合并转发]")

        text_preview = "".join(preview_parts).strip()

        if has_voice and not text_preview and first_audio_seg is not None:
            audio_data = first_audio_seg.get("data")
            if isinstance(audio_data, Mapping):
                wav_bytes = await self._fetch_record_wav_bytes(audio_data)
                if wav_bytes and self._asr is not None and self._asr.enabled:
                    voice_transcript = await self._asr.safe_transcribe_bytes(
                        wav_bytes,
                        filename="quote_voice.wav",
                        mime_type="audio/wav",
                    )
            if voice_transcript:
                text_preview = f"[语音] {voice_transcript}"
            else:
                text_preview = "[语音消息]"

        return QuoteInfo(
            msg_id=reply_id,
            sender_id=sender_id,
            sender_name=sender_name,
            sender_role=sender_role,
            text_preview=_truncate(text_preview, MAX_QUOTE_PREVIEW_CHARS),
            has_image=has_image,
            has_voice=has_voice,
            voice_transcript=voice_transcript,
        )

    async def _resolve_forward_preview(
        self,
        *,
        forward_id: Optional[str],
        message_id: Optional[str],
        depth: int,
    ) -> str:
        if depth > MAX_FORWARD_DEPTH:
            return "[嵌套合并转发已截断]"
        if not forward_id and not message_id:
            return ""

        payload = await self._actions.get_forward_msg(message_id=message_id, forward_id=forward_id)
        if not isinstance(payload, Mapping):
            return ""
        nodes = payload.get("messages")
        if not isinstance(nodes, list) or not nodes:
            return ""

        lines: List[str] = []
        total_chars = 0
        for node in nodes[:MAX_FORWARD_NODES]:
            if not isinstance(node, Mapping):
                continue
            node_data = node.get("data") if isinstance(node.get("data"), Mapping) else node
            sender = node_data.get("sender") if isinstance(node_data.get("sender"), Mapping) else {}
            author = (
                _clean_text(node_data.get("nickname"))
                or _clean_text(sender.get("card"))
                or _clean_text(sender.get("nickname"))
                or _clean_text(node_data.get("user_id") or sender.get("user_id"))
                or "成员"
            )
            content_raw = node_data.get("content")
            if content_raw is None:
                content_raw = node_data.get("message")
            segs = self._normalize_segments(content_raw, node_data.get("raw_message"))
            parts: List[str] = []
            for seg in segs:
                stype = str(seg.get("type") or "").strip().lower()
                sdata = seg.get("data") if isinstance(seg.get("data"), Mapping) else {}
                if stype == "text":
                    parts.append(str(sdata.get("text") or ""))
                elif stype == "face":
                    parts.append(describe_qq_face(sdata.get("id") or ""))
                elif stype in {"image", "mface"}:
                    parts.append(_clean_text(sdata.get("summary")) or "[图片]")
                elif stype == "record":
                    parts.append("[语音]")
                elif stype == "json":
                    parts.append(_parse_json_card_text(str(sdata.get("data") or "")))
                elif stype == "forward":
                    nested_id = _clean_text(sdata.get("id") or sdata.get("res_id"))
                    nested = await self._resolve_forward_preview(
                        forward_id=nested_id or None,
                        message_id=None,
                        depth=depth + 1,
                    )
                    parts.append(nested or "[合并转发]")
            body = "".join(parts).strip()
            if not body:
                continue
            line = f"{author}: {_truncate(body, 200)}"
            if total_chars + len(line) > MAX_FORWARD_PREVIEW_CHARS:
                lines.append("…(转发内容过长已截断)")
                break
            lines.append(line)
            total_chars += len(line) + 1

        return "\n".join(lines)

    async def _maybe_cache_media(self, data: bytes, sha256: str, mime_type: str) -> Optional[str]:
        if self._media_cache_dir is None:
            return None
        ext_map = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }
        ext = ext_map.get(mime_type, ".bin")
        target = Path(self._media_cache_dir) / f"{sha256}{ext}"

        def _write() -> str:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                tmp = target.with_name(f".tmp_{uuid4().hex[:8]}_{target.name}")
                tmp.write_bytes(data)
                tmp.replace(target)
            return str(target)

        try:
            return await asyncio.to_thread(_write)
        except OSError as exc:
            self._logger.warning("Failed to cache media file: %s", type(exc).__name__)
            return None

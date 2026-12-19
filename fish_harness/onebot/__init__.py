"""OneBot v11 Gateway & Media/ASR Layer for FishHarness."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, Mapping, Optional, Sequence
from urllib.parse import urlsplit
import asyncio
import logging
import time

from fish_harness.config import HarnessConfig
from fish_harness.types import BubbleSpec, DeliveryReceipt, InboundEvent, SessionKey

from fish_harness.onebot.actions import (
    MUTATING_OUTBOUND_ACTIONS,
    DryRunReceipt,
    OneBotActionError,
    OneBotActions,
    OutboundBlockedError,
)
from fish_harness.onebot.asr import (
    ASRClient,
    ASRError,
    ASRPolicyError,
    DEFAULT_ASR_BASE_URL,
    DEFAULT_ASR_MODEL,
    OpenAIASRClient,
    validate_asr_policy,
)
from fish_harness.onebot.inbound import OneBotInboundCodec, QuotePreviewCache
from fish_harness.onebot.media import (
    AnimationStoryboard,
    LongImageSliceResult,
    LongImageTile,
    MAX_SOURCE_PIXELS,
    MAX_STATIC_SOURCE_PIXELS,
    MediaResolver,
    NormalizedImage,
    build_animation_storyboard,
    detect_image_mime,
    has_animation_provenance,
    normalize_image_for_storage,
    slice_long_image,
    track_media_download_stats,
)
from fish_harness.onebot.outbound import (
    OneBotOutboundCodec,
    PeerBotTargetError,
    _is_valid_qq_message_id,
    _is_valid_qq_user_id,
    build_member_aliases,
    convert_text_mentions,
    encode_forward_nodes,
    merge_adjacent_mentions,
    sanitize_outbound_text,
    split_text_for_forward_nodes,
    validate_outbound_targets,
)
from fish_harness.onebot.qq_face_map import (
    QQ_FACE_DESCRIPTIONS,
    describe_qq_face,
    find_qq_face_id_by_name,
)
from fish_harness.onebot.transport import (
    OneBotConnectionConfig,
    QQHeartbeatMonitor,
    QQTransportClient,
)


logger = logging.getLogger("fish_harness.onebot.gateway")


def connection_config_from_harness(config: HarnessConfig) -> OneBotConnectionConfig:
    """Build :class:`OneBotConnectionConfig` cleanly from :class:`HarnessConfig`."""
    parsed = urlsplit(config.onebot.ws_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 3001
    return OneBotConnectionConfig(
        host=host,
        port=port,
        token=config.get_onebot_token(),
        bot_qq=config.bot_qq,
        action_timeout_sec=config.onebot.action_timeout_s,
        reconnect_delay_sec=config.onebot.reconnect_delay_s,
        heartbeat_interval_sec=config.onebot.heartbeat_interval_s,
    )


class OneBotGateway:
    """High-level OneBot v11 facade wiring transport, actions, ASR, media, inbound & outbound."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        on_inbound_event: Optional[Callable[[InboundEvent], Awaitable[None]]] = None,
        on_recall: Callable[[SessionKey, str, str], Awaitable[None]] | None = None,
        on_identity_mismatch: Optional[Callable[[str, str, str], Awaitable[None]]] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
        ws_connector: Optional[Callable[[str, Dict[str, str], Optional[float]], Any]] = None,
        telemetry: Any = None,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self._config = config
        self._logger = log or logger
        self._on_inbound_event = on_inbound_event
        self._on_recall = on_recall
        self._telemetry = telemetry

        conn_cfg = connection_config_from_harness(config)
        self.transport = QQTransportClient(
            conn_cfg,
            on_payload=self._handle_raw_payload,
            on_identity_mismatch=on_identity_mismatch,
            ws_connector=ws_connector,
            telemetry=telemetry,
            log=self._logger,
        )
        self.actions = OneBotActions(
            self.transport,
            outbound_enabled=config.outbound_enabled,
            log=self._logger,
        )
        self.media_resolver = MediaResolver(
            get_image_fn=self.actions.get_image,
            log=self._logger,
        )

        # Configure optional OpenAI-compatible ASR when active in config.
        self.asr: Optional[OpenAIASRClient] = None
        if config.asr.is_active:
            try:
                self.asr = OpenAIASRClient(
                    api_key=config.asr.get_api_key(),
                    model=config.asr.model or DEFAULT_ASR_MODEL,
                    base_url=config.asr.base_url or DEFAULT_ASR_BASE_URL,
                    allowed_models=config.asr.allowed_models or None,
                    allowed_base_urls=config.asr.allowed_base_urls or None,
                    timeout_sec=config.asr.timeout_s,
                    enabled=True,
                    bypass_proxy=config.asr.bypass_proxy,
                    log=self._logger,
                )
            except ASRPolicyError as exc:
                self._logger.error("Disabling ASR due to policy violation: %s", exc)
                self.asr = None

        self.quote_cache = QuotePreviewCache()
        self.inbound = OneBotInboundCodec(
            config,
            self.actions,
            media_resolver=self.media_resolver,
            asr=self.asr,
            quote_cache=self.quote_cache,
            media_cache_dir=config.media_cache_dir,
            log=self._logger,
        )
        self.outbound = OneBotOutboundCodec(
            self.actions,
            bot_qq=config.bot_qq,
            nickname=config.nickname,
            quote_cache=self.quote_cache,
            emoji_path_resolver=emoji_path_resolver,
            log=self._logger,
        )
        # Serialize inbound decoding per session_key so fast text never overtakes slow image downloads.
        self._session_decode_locks: Dict[str, asyncio.Lock] = {}
        self._recent_messages: OrderedDict[tuple[str, str, str], float] = OrderedDict()

    @property
    def outbound_enabled(self) -> bool:
        return self.actions.outbound_enabled

    @outbound_enabled.setter
    def outbound_enabled(self, value: bool) -> None:
        self.actions.outbound_enabled = bool(value)

    async def start(self) -> None:
        await self.transport.start()

    async def stop(self) -> None:
        await self.transport.stop()

    def status_snapshot(self) -> Dict[str, Any]:
        snap = self.transport.status_snapshot()
        snap["outbound_enabled"] = self.actions.outbound_enabled
        snap["dry_run_count"] = len(self.actions.dry_run_log)
        snap["quote_cache_size"] = len(self.quote_cache)
        snap["asr_enabled"] = bool(self.asr and self.asr.enabled)
        return snap

    def is_allowed_outbound_session(self, session_key: SessionKey) -> bool:
        """Defense-in-depth allowlist check for outbound delivery targets (D2)."""
        return self.inbound.is_allowed_session(session_key, for_outbound=True)

    async def send_bubble(
        self,
        session_key: SessionKey,
        bubble: BubbleSpec,
        *,
        bubble_index: int = 0,
        peer_bot_ids: Optional[Iterable[str]] = None,
        peer_bot_msg_ids: Iterable[str] = (),
        member_aliases: Optional[Mapping[str, str]] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
    ) -> DeliveryReceipt:
        if not self.is_allowed_outbound_session(session_key):
            self._logger.warning(
                "Blocked outbound bubble to unapproved session %s",
                session_key.canonical,
            )
            return DeliveryReceipt(
                bubble_index=bubble_index,
                status="blocked",
                text_preview=sanitize_outbound_text(bubble.text)[:120],
                error="session_not_allowed",
                timestamp=time.time(),
            )
        effective_peer_bots = (
            set(peer_bot_ids)
            if peer_bot_ids is not None
            else (
                self._config.peer_bot_ids_for_group(session_key.chat_id)
                if session_key.is_group
                else self._config.all_peer_bot_ids()
            )
        )
        return await self.outbound.send_bubble(
            session_key,
            bubble,
            bubble_index=bubble_index,
            peer_bot_ids=effective_peer_bots,
            peer_bot_msg_ids=peer_bot_msg_ids,
            member_aliases=member_aliases,
            emoji_path_resolver=emoji_path_resolver,
        )

    async def deliver_bubble(
        self,
        session_key: SessionKey,
        bubble: BubbleSpec,
        outbound_enabled: bool,
    ) -> DeliveryReceipt:
        """BubbleSenderFn-compatible adapter for ``engine.sq_eq.OutboundDeliveryWorker``."""
        if not self.is_allowed_outbound_session(session_key):
            self._logger.warning(
                "Blocked outbound deliver_bubble to unapproved session %s",
                session_key.canonical,
            )
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                text_preview=sanitize_outbound_text(bubble.text)[:120],
                error="session_not_allowed",
                timestamp=time.time(),
            )
        if not outbound_enabled and self.actions.outbound_enabled:
            dry_actions = OneBotActions(self.transport, outbound_enabled=False, log=self._logger)
            dry_outbound = OneBotOutboundCodec(
                dry_actions,
                quote_cache=self.quote_cache,
                emoji_path_resolver=self.outbound._emoji_path_resolver,
                log=self._logger,
            )
            effective_peer_bots = (
                self._config.peer_bot_ids_for_group(session_key.chat_id)
                if session_key.is_group
                else self._config.all_peer_bot_ids()
            )
            return await dry_outbound.send_bubble(
                session_key,
                bubble,
                peer_bot_ids=effective_peer_bots,
            )
        return await self.send_bubble(session_key, bubble)

    async def deliver_forward_bubbles(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        *,
        title: Optional[str] = None,
        outbound_enabled: Optional[bool] = None,
        peer_bot_ids: Optional[Iterable[str]] = None,
        peer_bot_msg_ids: Iterable[str] = (),
        member_aliases: Optional[Mapping[str, str]] = None,
        emoji_path_resolver: Optional[Callable[[str], Optional[Path]]] = None,
    ) -> DeliveryReceipt:
        """Deliver eligible bubbles as ONE merged QQ forward card with triple safety gates."""
        if not self.is_allowed_outbound_session(session_key):
            self._logger.warning(
                "Blocked outbound forward message to unapproved session %s",
                session_key.canonical,
            )
            raw_preview = title or (bubbles[0].text if bubbles else "")
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                text_preview=sanitize_outbound_text(raw_preview)[:120],
                error="session_not_allowed",
                timestamp=time.time(),
                mode="forward",
                node_count=0,
            )

        effective_peer_bots = (
            set(peer_bot_ids)
            if peer_bot_ids is not None
            else (
                self._config.peer_bot_ids_for_group(session_key.chat_id)
                if session_key.is_group
                else self._config.all_peer_bot_ids()
            )
        )

        # Dual shadow/live gate: caller can force dry-run even while gateway is live,
        # while a shadow-mode gateway ALWAYS intercepts inside self.actions.
        codec = self.outbound
        if outbound_enabled is False and self.actions.outbound_enabled:
            dry_actions = OneBotActions(self.transport, outbound_enabled=False, log=self._logger)
            codec = OneBotOutboundCodec(
                dry_actions,
                quote_cache=self.quote_cache,
                emoji_path_resolver=emoji_path_resolver or self.outbound._emoji_path_resolver,
                log=self._logger,
            )

        return await codec.send_forward_bubbles(
            session_key,
            bubbles,
            bot_qq=self._config.bot_qq,
            nickname=self._config.nickname,
            title=title,
            node_max_chars=self._config.long_reply_forward_node_max_chars,
            peer_bot_ids=effective_peer_bots,
            peer_bot_msg_ids=peer_bot_msg_ids,
            member_aliases=member_aliases,
            emoji_path_resolver=emoji_path_resolver,
        )

    @staticmethod
    def _raw_payload_session_key(payload: Mapping[str, Any]) -> Optional[str]:
        msg_type = str(payload.get("message_type") or "").strip().lower()
        if msg_type == "group":
            gid = str(payload.get("group_id") or "").strip()
            return f"group:{gid}" if gid else None
        if msg_type == "private":
            sender = payload.get("sender")
            sender_uid = sender.get("user_id") if isinstance(sender, Mapping) else None
            uid = str(payload.get("user_id") or sender_uid or "").strip()
            return f"private:{uid}" if uid else None
        return None

    async def _handle_recall(self, payload: Mapping[str, Any]) -> None:
        """Apply notices outside decode locks, including while a group is paused."""
        kind = payload.get("notice_type")
        sender = str(payload.get("user_id") or "").strip()
        mid = str(payload.get("message_id") or "").strip()
        gid = str(payload.get("group_id") or "").strip()
        if not _is_valid_qq_message_id(mid) or not _is_valid_qq_user_id(sender):
            return
        if kind == "group_recall" and _is_valid_qq_user_id(gid):
            sk = SessionKey(chat_type="group", chat_id=gid)
        elif kind == "friend_recall" and gid in ("", "0") and sender != self._config.bot_qq:
            sk = SessionKey(chat_type="private", chat_id=sender)
        else:
            return
        if not self.is_allowed_outbound_session(sk) or not self.quote_cache.recall(sk, mid, sender):
            return
        if self._on_recall is not None:
            await self._on_recall(sk, mid, sender)

    async def _handle_raw_payload(self, payload: Dict[str, Any]) -> None:
        account = str(payload.get("self_id") or "").strip()
        verified = getattr(self.transport, "verified_bot_qq", "")
        if "self_id" in payload and (not account or account != self._config.bot_qq):
            return
        if verified and verified != self._config.bot_qq:
            return
        if payload.get("post_type") == "notice":
            if account or (verified and self.transport.identity_verified):
                await self._handle_recall(payload)
            return
        if payload.get("post_type") != "message":
            return
        sk_key = self._raw_payload_session_key(payload)
        raw_msg_id = str(payload.get("message_id") or "").strip()
        if not self.inbound.is_allowed_raw_payload(payload):
            if self._telemetry is not None:
                self._telemetry.record_ingress(
                    session_key=sk_key or "",
                    msg_id=raw_msg_id,
                    sender_role="",
                    allowed=False,
                    decode_ms=0.0,
                )
            return

        raw_sender = payload.get("sender")
        nested_uid = raw_sender.get("user_id") if isinstance(raw_sender, Mapping) else None
        sender = str(payload.get("user_id") or nested_uid or "").strip()
        if not sk_key or sender == self._config.bot_qq:
            return
        async with self._session_decode_locks.setdefault(sk_key, asyncio.Lock()):
            # Serialize check + dispatch. Failed decodes/callbacks leave the ID retryable.
            key = (sk_key, sender, raw_msg_id)
            stable_id = _is_valid_qq_message_id(raw_msg_id)
            if stable_id and (
                self.quote_cache.is_recalled(sk_key, raw_msg_id, sender)
                or self._recent_messages.get(key, 0) > time.monotonic()
            ):
                return
            # Unusable IDs (including string "0") must not collapse unrelated messages.
            if not stable_id:
                payload = {**payload, "message_id": None}
            t0 = time.perf_counter()
            with track_media_download_stats() as dl_stats:
                try:
                    event = await self.inbound.decode_message_event(payload)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    decode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if self._telemetry is not None:
                        self._telemetry.record_ingress(
                            session_key=sk_key or "",
                            msg_id=raw_msg_id,
                            allowed=True,
                            decode_ms=decode_ms,
                            media_download_ms=float(dl_stats.get("download_ms") or 0.0),
                            media_download_error=dl_stats.get("download_error"),
                            error=f"{type(exc).__name__}: {str(exc)[:200]}",
                        )
                    raise
            decode_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if event is None:
                return
            allowed = self.inbound.is_allowed_session(
                event.session_key,
                event.sender_id,
                mentions_bot=event.mentions_bot,
                for_outbound=False,
            )
            if self._telemetry is not None:
                long_tiles = sum(1 for a in event.attachments if a.extra.get("is_long_image_tile"))
                gif_boards = sum(1 for a in event.attachments if a.kind == "gif_storyboard")
                asr_ms = sum(float(a.extra.get("asr_ms") or 0.0) for a in event.attachments)
                max_overlap = max(
                    (float(a.extra.get("tile_max_overlap_ratio") or 0.0) for a in event.attachments),
                    default=0.0,
                )
                first_visual = next((a for a in event.attachments if a.is_visual), None)
                orig_w = int(first_visual.extra.get("orig_width") or first_visual.width or 0) if first_visual else 0
                orig_h = int(first_visual.extra.get("orig_height") or first_visual.height or 0) if first_visual else 0
                vision_w = int(first_visual.width or 0) if first_visual else 0
                vision_h = int(first_visual.height or 0) if first_visual else 0
                self._telemetry.record_ingress(
                    session_key=event.session_key.canonical,
                    msg_id=event.msg_id,
                    sender_role=event.sender_role,
                    allowed=allowed,
                    decode_ms=decode_ms,
                    media_count=len(event.attachments),
                    long_image_tiles=long_tiles,
                    gif_storyboards=gif_boards,
                    asr_ms=asr_ms,
                    tile_max_overlap_ratio=max_overlap,
                    media_download_ms=float(dl_stats.get("download_ms") or 0.0),
                    media_download_error=dl_stats.get("download_error"),
                    orig_w=orig_w,
                    orig_h=orig_h,
                    vision_w=vision_w,
                    vision_h=vision_h,
                )
            if not allowed:
                return
            if self._on_inbound_event is not None:
                await self._on_inbound_event(event)
            if stable_id:
                self._recent_messages[key] = time.monotonic() + max(600, self._config.stale_message_cutoff_seconds)
                self._recent_messages.move_to_end(key)
                if len(self._recent_messages) > 4096:
                    self._recent_messages.popitem(last=False)


__all__ = [
    "ASRClient",
    "ASRError",
    "ASRPolicyError",
    "AnimationStoryboard",
    "DEFAULT_ASR_BASE_URL",
    "DEFAULT_ASR_MODEL",
    "DryRunReceipt",
    "LongImageSliceResult",
    "LongImageTile",
    "MAX_SOURCE_PIXELS",
    "MAX_STATIC_SOURCE_PIXELS",
    "MUTATING_OUTBOUND_ACTIONS",
    "MediaResolver",
    "NormalizedImage",
    "OneBotActionError",
    "OneBotActions",
    "OneBotConnectionConfig",
    "OneBotGateway",
    "OneBotInboundCodec",
    "OneBotOutboundCodec",
    "OpenAIASRClient",
    "OutboundBlockedError",
    "PeerBotTargetError",
    "QQHeartbeatMonitor",
    "QQTransportClient",
    "QQ_FACE_DESCRIPTIONS",
    "QuotePreviewCache",
    "build_animation_storyboard",
    "build_member_aliases",
    "connection_config_from_harness",
    "convert_text_mentions",
    "describe_qq_face",
    "detect_image_mime",
    "encode_forward_nodes",
    "find_qq_face_id_by_name",
    "has_animation_provenance",
    "merge_adjacent_mentions",
    "normalize_image_for_storage",
    "sanitize_outbound_text",
    "slice_long_image",
    "split_text_for_forward_nodes",
    "validate_asr_policy",
    "validate_outbound_targets",
]

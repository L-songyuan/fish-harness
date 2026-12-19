"""Terminal action tools: emit_reply, stay_silent, send_emoji, and send_voice (OpenAI & MiMo TTS)."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import struct
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from fish_harness.config import HarnessConfig
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.types import (
    BubbleSpec,
    LLMToolSpec,
    ToolContext,
    ToolExecutionResult,
    strip_internal_tags,
)

from .registry import ToolRegistry


# OpenAI-compatible TTS defaults
OPENAI_TTS_BASE_URL = "https://api.openai.com/v1"
OPENAI_TTS_MODEL = "gpt-4o-mini-tts"
OPENAI_TTS_DEFAULT_VOICE = "alloy"

# MiMo v2.5 TTS protocol constants
MIMO_ENDPOINT = "https://api.xiaomimimo.com/v1/chat/completions"
MIMO_MODEL = "mimo-v2.5-tts"
MIMO_MODEL_DESIGN = "mimo-v2.5-tts-voicedesign"
MIMO_DEFAULT_VOICE = "冰糖"
MIMO_PRESET_VOICES = frozenset(
    ("冰糖", "茉莉", "苏打", "白桦", "Mia", "Chloe", "Milo", "Dean", "mimo_default")
)
MIMO_DEFAULT_STYLE = "自然口语，清晰友好。"
MIMO_JAPANESE_SINGING_GUIDANCE = (
    "日语歌词请用自然日语演唱，把每行作为完整乐句，元音适当延长，保留换气和乐句间停顿，"
    "旋律有清晰起伏；优先保持连贯歌唱，不把轻快处理成机械速读或平调念词。"
    "只演唱原文，不翻译、不补写歌词，不读出这些演唱说明。"
)

TTS_MAX_TEXT_CHARS = 180
TTS_MAX_TEXT_BYTES = 720
TTS_MAX_AUDIO_BYTES = 2 * 1024 * 1024
TTS_MAX_AUDIO_SECONDS = 40
TTS_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
TTS_TIMEOUT_SECONDS = 30.0
TTS_SUPPORTED_SAMPLE_RATES = frozenset((16000, 22050, 24000, 32000, 44100, 48000))
_HEX_EMOJI_ID_RE = re.compile(r"^[0-9a-fA-F]{8,64}$")


class VoiceSynthesisError(ValueError):
    """Safe static error code raised on TTS validation or provider failure."""


VoiceSynthesizerFn = Callable[..., Awaitable[bytes]]


def validate_tts_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise VoiceSynthesisError("invalid_text")
    cleaned = text.strip()
    if len(cleaned) > TTS_MAX_TEXT_CHARS or len(cleaned.encode("utf-8")) > TTS_MAX_TEXT_BYTES:
        raise VoiceSynthesisError("text_too_long")
    if any(token in cleaned for token in ("<|", "|>", "[", "]", "http://", "https://")):
        raise VoiceSynthesisError("unsupported_text")
    if any(ord(ch) < 32 and ch not in "\n\t" for ch in cleaned):
        raise VoiceSynthesisError("unsupported_text")
    return cleaned


def validate_pcm_wav(
    audio: bytes,
    *,
    max_bytes: int = TTS_MAX_AUDIO_BYTES,
    max_seconds: int = TTS_MAX_AUDIO_SECONDS,
) -> None:
    """Validate complete uncompressed PCM WAV framing, sample rate, alignment, and duration."""
    try:
        if not audio or len(audio) > max_bytes or len(audio) < 44:
            raise ValueError
        if audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
            raise ValueError
        if struct.unpack_from("<I", audio, 4)[0] != len(audio) - 8:
            raise ValueError
        pos = 12
        pcm_fmt = None
        data_size = None
        while pos < len(audio):
            if pos + 8 > len(audio):
                raise ValueError
            tag = audio[pos : pos + 4]
            size = struct.unpack_from("<I", audio, pos + 4)[0]
            start = pos + 8
            end = start + size
            padded = end + (size % 2)
            if padded > len(audio):
                raise ValueError
            if tag == b"fmt ":
                if pcm_fmt is not None or size not in (16, 18, 40):
                    raise ValueError
                pcm_fmt = struct.unpack_from("<HHIIHH", audio, start)
                fmt_tag, channels, rate, byte_rate, block_align, bits = pcm_fmt
                if fmt_tag == 1:
                    if size not in (16, 18) or (size == 18 and audio[start + 16 : end] != b"\x00\x00"):
                        raise ValueError
                elif fmt_tag == 0xFFFE:
                    pcm_guid = bytes.fromhex("0100000000001000800000aa00389b71")
                    if (
                        size != 40
                        or struct.unpack_from("<H", audio, start + 16)[0] != 22
                        or struct.unpack_from("<H", audio, start + 18)[0] != bits
                        or audio[start + 24 : end] != pcm_guid
                    ):
                        raise ValueError
                else:
                    raise ValueError
                if (
                    channels not in (1, 2)
                    or rate not in TTS_SUPPORTED_SAMPLE_RATES
                    or bits not in (8, 16, 24, 32)
                    or block_align != channels * (bits // 8)
                    or byte_rate != rate * block_align
                ):
                    raise ValueError
            elif tag == b"data":
                if pcm_fmt is None or data_size is not None:
                    raise ValueError
                data_size = size
            pos = padded
        if pcm_fmt is None or data_size is None:
            raise ValueError
        _, _, rate, _, block_align, _ = pcm_fmt
        if (
            data_size < block_align
            or data_size % block_align
            or data_size > max_seconds * rate * block_align
        ):
            raise ValueError
    except Exception:
        raise VoiceSynthesisError("invalid_audio") from None


async def synthesize_openai_speech(
    text: str,
    *,
    api_key: str,
    base_url: str = OPENAI_TTS_BASE_URL,
    model: str = OPENAI_TTS_MODEL,
    voice: str = OPENAI_TTS_DEFAULT_VOICE,
    style: str = "",
    timeout_s: float = TTS_TIMEOUT_SECONDS,
    bypass_proxy: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> bytes:
    """Bounded OpenAI-compatible ``/audio/speech`` request returning validated PCM WAV bytes."""
    clean_text = validate_tts_text(text)
    if not api_key or any(ord(c) < 32 or ord(c) > 126 for c in api_key):
        raise VoiceSynthesisError("credentials_unavailable")
    clean_base = str(base_url or OPENAI_TTS_BASE_URL).strip().rstrip("/")
    if not clean_base.lower().startswith(("http://", "https://")):
        raise VoiceSynthesisError("invalid_tts_endpoint")
    endpoint = clean_base if clean_base.endswith("/audio/speech") else f"{clean_base}/audio/speech"

    payload: dict[str, Any] = {
        "model": str(model or OPENAI_TTS_MODEL).strip(),
        "input": clean_text,
        "voice": str(voice or OPENAI_TTS_DEFAULT_VOICE).strip(),
        "response_format": "wav",
    }
    if style.strip():
        payload["instructions"] = style.strip()[:1024]

    try:
        async with asyncio.timeout(max(1.0, float(timeout_s))):
            async with httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(max(5.0, float(timeout_s)), connect=8.0),
                follow_redirects=False,
                trust_env=not bypass_proxy,
            ) as client:
                async with client.stream(
                    "POST",
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "Accept-Encoding": "identity",
                    },
                    json=payload,
                ) as resp:
                    if resp.status_code in (401, 403):
                        raise VoiceSynthesisError("tts_credentials_rejected")
                    if resp.status_code == 402:
                        raise VoiceSynthesisError("tts_insufficient_balance")
                    if resp.status_code == 429:
                        raise VoiceSynthesisError("tts_rate_limited")
                    if resp.status_code != 200:
                        raise VoiceSynthesisError("tts_provider_rejected")
                    body = bytearray()
                    async for chunk in resp.aiter_bytes(chunk_size=16384):
                        if len(body) + len(chunk) > TTS_MAX_AUDIO_BYTES:
                            raise VoiceSynthesisError("audio_too_large")
                        body.extend(chunk)
        audio = bytes(body)
        await asyncio.to_thread(validate_pcm_wav, audio)
        return audio
    except VoiceSynthesisError:
        raise
    except (TimeoutError, httpx.TimeoutException):
        raise VoiceSynthesisError("synthesis_timeout") from None
    except Exception:
        raise VoiceSynthesisError("synthesis_failed") from None


def _decode_mimo_wav(body: bytes) -> bytes:
    try:
        data = json.loads(body)
        if not isinstance(data, dict) or data.get("error") is not None:
            raise ValueError
        encoded = data["choices"][0]["message"]["audio"]["data"]
        if not isinstance(encoded, str) or not encoded:
            raise ValueError
    except Exception:
        raise VoiceSynthesisError("mimo_provider_rejected") from None
    if len(encoded) > 4 * ((TTS_MAX_AUDIO_BYTES + 2) // 3):
        raise VoiceSynthesisError("audio_too_large")
    try:
        audio = base64.b64decode(encoded, validate=True)
    except Exception:
        raise VoiceSynthesisError("invalid_audio") from None
    validate_pcm_wav(audio)
    return audio


async def synthesize_mimo_wav(
    text: str,
    *,
    api_key: str,
    base_url: str = MIMO_ENDPOINT,
    model: str = MIMO_MODEL,
    voice: str = MIMO_DEFAULT_VOICE,
    style: str = MIMO_DEFAULT_STYLE,
    voice_mode: str = "preset",
    voice_description: str = "",
    performance: str = "speech",
    timeout_s: float = TTS_TIMEOUT_SECONDS,
    bypass_proxy: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> bytes:
    """Bounded MiMo v2.5 TTS request returning validated PCM WAV bytes (never logs secrets)."""
    clean_text = validate_tts_text(text)
    if not api_key or any(ord(c) < 32 or ord(c) > 126 for c in api_key):
        raise VoiceSynthesisError("credentials_unavailable")
    if performance not in ("speech", "sing"):
        raise VoiceSynthesisError("invalid_performance")
    if voice_mode not in ("preset", "design"):
        raise VoiceSynthesisError("invalid_voice_mode")
    if performance == "sing" and voice_mode != "preset":
        raise VoiceSynthesisError("singing_requires_preset")
    if voice_mode == "preset" and voice not in MIMO_PRESET_VOICES:
        raise VoiceSynthesisError("invalid_voice")

    eff_style = (style or MIMO_DEFAULT_STYLE).strip()
    eff_desc = (voice_description or "").strip()
    instruction = eff_style
    if voice_mode == "design" and eff_desc:
        instruction = f"{eff_desc}\n发声风格：{eff_style}"
    if len(instruction.encode("utf-8")) > 2048:
        raise VoiceSynthesisError("invalid_voice_config")

    spoken = clean_text
    if performance == "sing":
        lyrics = re.sub(r"\A(?:[（(](?:唱歌|sing|singing)[）)]\s*)+", "", spoken, flags=re.IGNORECASE)
        if not lyrics:
            raise VoiceSynthesisError("invalid_text")
        spoken = "(唱歌)" + lyrics
        if re.search(r"[\u3041-\u3096\u30a1-\u30fa]", lyrics):
            instruction += "\n" + MIMO_JAPANESE_SINGING_GUIDANCE
            if len(instruction.encode("utf-8")) > 2048:
                raise VoiceSynthesisError("invalid_voice_config")

    endpoint = str(base_url or MIMO_ENDPOINT).strip().rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    effective_model = (model or MIMO_MODEL) if voice_mode == "preset" else MIMO_MODEL_DESIGN
    payload: dict[str, Any] = {
        "model": effective_model,
        "messages": [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": spoken},
        ],
        "audio": (
            {"format": "wav", "voice": voice}
            if voice_mode == "preset"
            else {"format": "wav", "optimize_text_preview": False}
        ),
        "stream": False,
    }

    try:
        async with asyncio.timeout(max(1.0, float(timeout_s))):
            async with httpx.AsyncClient(
                transport=transport,
                timeout=httpx.Timeout(max(5.0, float(timeout_s)), connect=8.0),
                follow_redirects=False,
                trust_env=not bypass_proxy,
            ) as client:
                async with client.stream(
                    "POST",
                    endpoint,
                    headers={"api-key": api_key, "Accept-Encoding": "identity"},
                    json=payload,
                ) as resp:
                    if resp.status_code in (401, 403):
                        raise VoiceSynthesisError("mimo_credentials_rejected")
                    if resp.status_code == 402:
                        raise VoiceSynthesisError("mimo_insufficient_balance")
                    if resp.status_code == 429:
                        raise VoiceSynthesisError("mimo_rate_limited")
                    if resp.status_code != 200:
                        raise VoiceSynthesisError("mimo_provider_rejected")
                    ct = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                    if ct != "application/json":
                        raise VoiceSynthesisError("mimo_provider_rejected")
                    body = bytearray()
                    async for chunk in resp.aiter_bytes(chunk_size=16384):
                        if len(body) + len(chunk) > TTS_MAX_RESPONSE_BYTES:
                            raise VoiceSynthesisError("audio_too_large")
                        body.extend(chunk)
        return await asyncio.to_thread(_decode_mimo_wav, bytes(body))
    except VoiceSynthesisError:
        raise
    except (TimeoutError, httpx.TimeoutException):
        raise VoiceSynthesisError("synthesis_timeout") from None
    except Exception:
        raise VoiceSynthesisError("synthesis_failed") from None


def _err(name: str, error: str, message: str) -> ToolExecutionResult:
    return ToolExecutionResult(
        tool_call_id="",
        name=name,
        output=json.dumps({"ok": False, "error": error, "message": message}, ensure_ascii=False),
        is_error=True,
        is_terminal=False,
    )


def register_action_tools(
    registry: ToolRegistry,
    *,
    config: HarnessConfig,
    emoji_store: EmojiStore | None = None,
    voice_synthesizer: VoiceSynthesizerFn | None = None,
    media_cache_dir: Path | None = None,
    telemetry: Any = None,
) -> None:
    """Register the 4 terminal action tools: emit_reply, stay_silent, send_emoji, send_voice."""
    cache_dir = Path(media_cache_dir or config.media_cache_dir)

    # 1. emit_reply
    async def handle_emit_reply(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        raw_bubbles = args.get("bubbles")
        if raw_bubbles is None and isinstance(args.get("text"), str):
            raw_bubbles = [{"text": args["text"]}]
        if not isinstance(raw_bubbles, list) or not raw_bubbles:
            return _err("emit_reply", "invalid_bubbles", "bubbles must be a non-empty list of bubble objects")
        top_as_forward = bool(args.get("as_forward", False))
        top_forward_title = strip_internal_tags(str(args.get("forward_title") or "")).strip()[:60] or None
        max_bubbles_allowed = 12 if (top_as_forward or config.long_reply_forward_enabled) else 6
        if len(raw_bubbles) > max_bubbles_allowed:
            return _err(
                "emit_reply",
                "too_many_bubbles",
                f"emit_reply supports at most {max_bubbles_allowed} bubbles per turn",
            )

        known_msg_ids: set[str] = {
            str(ev.msg_id).strip()
            for ev in ctx.inbound_batch
            if str(ev.msg_id or "").strip()
        }
        for ev in ctx.inbound_batch:
            if ev.quote and str(ev.quote.msg_id or "").strip():
                known_msg_ids.add(str(ev.quote.msg_id).strip())
        extra_recent = ctx.extra.get("recent_msg_ids")
        if extra_recent:
            for mid in extra_recent:
                s_mid = str(mid or "").strip()
                if s_mid:
                    known_msg_ids.add(s_mid)
        eff_telemetry = telemetry or ctx.extra.get("telemetry")

        trigger_reason = str(ctx.extra.get("trigger_reason") or "").strip()
        suppress_ambient_at = ctx.session_key.is_group and trigger_reason in (
            "ambient_human_group",
            "answer_to_fish",
            "human_group_photo",
        )
        seen_turn_at_uids: set[str] = set()
        suppressed_ambient_at_uids: list[str] = []
        deduped_at_uids: list[str] = []

        validated: list[BubbleSpec] = []
        deduped_delivered_image = False
        dropped_quote_msg_ids: list[str] = []
        for idx, item in enumerate(raw_bubbles):
            if isinstance(item, str):
                item = {"text": item}
            if not isinstance(item, dict):
                return _err("emit_reply", "invalid_bubble_item", f"bubble[{idx}] must be an object")

            quote_id = str(item.get("quote_msg_id") or "").strip() or None
            if quote_id and ctx.is_peer_bot_msg(quote_id):
                return _err(
                    "emit_reply",
                    "peer_bot_target_forbidden",
                    f"bubble[{idx}] cannot quote peer-bot message {quote_id}; quote the human speaker or omit quote_msg_id.",
                )
            if quote_id and known_msg_ids and quote_id not in known_msg_ids:
                dropped_quote_msg_ids.append(quote_id)
                if eff_telemetry is not None:
                    eff_telemetry.record_quality_signal(
                        session_key=ctx.session_key.canonical,
                        trace_id=ctx.trace_id,
                        signal_code="quote_msg_id_dropped",
                        severity="warn",
                        category="quality",
                        summary=f"Dropped unknown quote_msg_id={quote_id} on bubble[{idx}]",
                        details={"quote_msg_id": quote_id, "bubble_index": idx},
                    )
                quote_id = None

            raw_ats = item.get("at_user_ids") or []
            if not isinstance(raw_ats, list):
                return _err("emit_reply", "invalid_at_user_ids", f"bubble[{idx}].at_user_ids must be a list")
            at_ids: list[str] = []
            for uid in raw_ats:
                suid = str(uid).strip()
                if not suid:
                    continue
                if ctx.is_peer_bot_user(suid):
                    return _err(
                        "emit_reply",
                        "peer_bot_target_forbidden",
                        f"bubble[{idx}] cannot @mention confirmed peer bot {suid}.",
                    )
                if suid == ctx.bot_qq:
                    continue
                if ctx.session_key.is_private:
                    continue
                if suppress_ambient_at:
                    if suid not in suppressed_ambient_at_uids:
                        suppressed_ambient_at_uids.append(suid)
                    continue
                if suid in seen_turn_at_uids:
                    if suid not in deduped_at_uids:
                        deduped_at_uids.append(suid)
                    continue
                if suid not in at_ids:
                    at_ids.append(suid)

            raw_text = str(item.get("text") or "")
            clean_text = strip_internal_tags(raw_text)

            emoji_id = str(item.get("emoji_id") or "").strip() or None
            if emoji_id and emoji_store is not None:
                found = emoji_store.get(emoji_id)
                if found is None or found["is_banned"]:
                    return _err(
                        "emit_reply",
                        "invalid_emoji_id",
                        f"bubble[{idx}] references unknown or banned emoji_id {emoji_id}.",
                    )
                emoji_id = found["emoji_id"]

            image_path = str(item.get("image_path") or "").strip() or None
            if image_path:
                raw_delivered = ctx.extra.get("delivered_image_paths") or ()
                delivered_norm: set[str] = set()
                for dp in raw_delivered:
                    s_dp = str(dp).strip()
                    if s_dp:
                        delivered_norm.add(s_dp)
                        try:
                            delivered_norm.add(str(Path(s_dp).resolve()))
                        except OSError:
                            pass
                cand_norm = {image_path}
                try:
                    cand_norm.add(str(Path(image_path).resolve()))
                except OSError:
                    pass
                if cand_norm & delivered_norm:
                    image_path = None
                    deduped_delivered_image = True

            if not clean_text and not emoji_id and not image_path:
                continue

            seen_turn_at_uids.update(at_ids)

            b_as_forward = bool(item.get("as_forward", False)) or top_as_forward
            raw_b_title = strip_internal_tags(str(item.get("forward_title") or "")).strip()[:60] or None
            b_forward_title = raw_b_title or top_forward_title

            validated.append(
                BubbleSpec(
                    text=clean_text,
                    quote_msg_id=quote_id,
                    at_user_ids=at_ids,
                    emoji_id=emoji_id,
                    image_path=image_path,
                    as_forward=b_as_forward,
                    forward_title=b_forward_title,
                )
            )

        if not validated:
            if deduped_delivered_image:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="emit_reply",
                    output=json.dumps(
                        {
                            "ok": True,
                            "queued_bubbles": 0,
                            "deduped_already_delivered_image": True,
                            "outbound_enabled": ctx.outbound_enabled,
                            "dry_run": not ctx.outbound_enabled,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=False,
                    is_terminal=True,
                    terminal_action="stay_silent",
                    payload={
                        "reason": "image_already_delivered",
                        "bubbles": [],
                        "outbound_enabled": ctx.outbound_enabled,
                        "dry_run": not ctx.outbound_enabled,
                    },
                )
            return _err(
                "emit_reply",
                "empty_bubbles_after_sanitization",
                "All bubbles were empty after stripping internal tags. Provide natural text or call stay_silent.",
            )

        any_forward = any(b.as_forward for b in validated)
        eff_title = top_forward_title or next((b.forward_title for b in validated if b.forward_title), None)
        out_dict: dict[str, Any] = {
            "ok": True,
            "queued_bubbles": len(validated),
            "as_forward": any_forward,
            "forward_title": eff_title,
            "outbound_enabled": ctx.outbound_enabled,
            "dry_run": not ctx.outbound_enabled,
        }
        if dropped_quote_msg_ids:
            out_dict["dropped_quote_msg_ids"] = dropped_quote_msg_ids
        if suppressed_ambient_at_uids:
            out_dict["suppressed_ambient_at_user_ids"] = suppressed_ambient_at_uids
            out_dict["at_note"] = "日常群聊旁听插话无需@人，已自动省略 at_user_ids；仅定时提醒或确需强提醒时才使用。"
        if deduped_at_uids:
            out_dict["deduped_at_user_ids"] = deduped_at_uids
        return ToolExecutionResult(
            tool_call_id="",
            name="emit_reply",
            output=json.dumps(out_dict, ensure_ascii=False),
            is_error=False,
            is_terminal=True,
            terminal_action="emit_reply",
            payload={
                "bubbles": [b.model_dump() for b in validated],
                "remember_keyword": str(args.get("remember_keyword") or "").strip(),
                "await_reply_to": str(args.get("await_reply_to") or "").strip() or None,
                "as_forward": any_forward,
                "forward_title": eff_title,
                "outbound_enabled": ctx.outbound_enabled,
                "dry_run": not ctx.outbound_enabled,
            },
        )

    registry.register(
        LLMToolSpec(
            name="emit_reply",
            description=(
                "终结动作：发送1到3条自然简短的QQ聊天气泡（禁止包含内部XML标签，禁止@或引用其他机器人）；"
                "较长的教程、代码或清单可传 as_forward=true 打包为单条QQ合并转发卡片防刷屏。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "remember_keyword": {
                        "type": "string",
                        "description": "可省略。本群新梗或你认真表达的偏好，填本次气泡原文中 2–16 字的关键词供以后同词回看。不记敏感内容。",
                    },
                    "await_reply_to": {
                        "type": "string",
                        "description": "仅在主动向一位群友提问并等待其回答时，填对方本轮的消息 ID。不会 @ 或定时追问。",
                    },
                    "bubbles": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "properties": {
                                "text": {"type": "string", "description": "气泡文本内容"},
                                "quote_msg_id": {"type": "string", "description": "可选：引用的真人消息msg_id"},
                                "at_user_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "可选：仅在定时提醒、跨话题点名或确需强提醒时填写需要@的真人QQ号列表；日常群聊接话默认留空（优先直接称呼或用 quote_msg_id 引用），私聊自动忽略，同轮多气泡中同一账号最多只在首次出现时保留@",
                                },
                                "emoji_id": {"type": "string", "description": "可选：附带发送的表情包ID"},
                                "image_path": {
                                    "type": "string",
                                    "description": "可选：附带发送的本地图片路径（若 generate_image 已返回 delivered=true 请勿重复传入）",
                                },
                            },
                            "required": ["text"],
                        },
                    },
                    "as_forward": {
                        "type": "boolean",
                        "description": "可选：设为 true 时将本轮回复打包为单条QQ合并转发卡片（适合长说明、代码、分步教程防刷屏）",
                    },
                    "forward_title": {
                        "type": "string",
                        "description": "可选：合并转发卡片标题（如“Python异步用法说明”，不填则自动生成）",
                    },
                },
                "required": ["bubbles"],
            },
            read_only=False,
            is_terminal=True,
        ),
        handle_emit_reply,
    )

    # 2. stay_silent
    async def handle_stay_silent(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        # A temporary pause can only refer to the author of a current,
        # first-hand group message. Never accept a user ID or a quoted author.
        source_id = str(args.get("give_space_to_msg_id") or "").strip()
        pause = None
        if source_id and ctx.session_key.is_group:
            for ev in ctx.inbound_batch:
                if (
                    ev.session_key == ctx.session_key and ev.msg_id == source_id
                    and ev.sender_role in ("human", "owner") and ev.sender_id != ctx.bot_qq
                    and not ctx.is_peer_bot_user(ev.sender_id) and not ev.context_only
                    and ev.text.strip() and not ev.is_forward
                ):
                    pause = (ev.sender_id, ev.msg_id)
                    break
        reason = str(args.get("reason") or "no_reply_needed").strip()[:300]
        return ToolExecutionResult(
            tool_call_id="",
            name="stay_silent",
            output=json.dumps({"ok": True, "action": "stay_silent", "reason": reason}, ensure_ascii=False),
            is_error=False,
            is_terminal=True,
            terminal_action="stay_silent",
            payload={
                "reason": reason,
                "revisit_msg_id": "" if pause else str(args.get("revisit_msg_id") or "").strip(),
                "give_space": pause,
            },
        )

    registry.register(
        LLMToolSpec(
            name="stay_silent",
            description="终结动作：本轮保持安静不发言（例如群友闲聊无需插话、对方话题已结束）。",
            parameters={
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "保持安静的简短原因"},
                    "give_space_to_msg_id": {
                        "type": "string",
                        "description": "仅在群友本人明确请你暂时不要插话时，填写该人本轮原消息 ID。仅暂停你对该人的主动接话，最多五分钟。普通沉默时省略。",
                    },
                    "revisit_msg_id": {
                        "type": "string",
                        "description": "可省略。群友提到有待后续的普通近况时，填本轮群友原消息 ID。仅作下次接话背景，勿标记隐私或转述。",
                    },
                },
                "required": ["reason"],
            },
            read_only=False,
            is_terminal=True,
        ),
        handle_stay_silent,
    )

    # 3. send_emoji
    async def handle_send_emoji(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        if emoji_store is None:
            return _err("send_emoji", "emoji_store_unavailable", "Emoji store is not configured.")
        raw_id = str(args.get("emoji_id") or "").strip()
        if not raw_id:
            return _err("send_emoji", "missing_emoji_id", "emoji_id is required.")
        quote_id = str(args.get("quote_msg_id") or "").strip() or None
        if quote_id and ctx.is_peer_bot_msg(quote_id):
            return _err(
                "send_emoji",
                "peer_bot_target_forbidden",
                f"Cannot quote peer-bot message {quote_id}.",
            )
        if not _HEX_EMOJI_ID_RE.fullmatch(raw_id):
            listing = emoji_store.list_emojis(
                query=raw_id,
                registered_only=False,
                include_banned=False,
                page=1,
                page_size=5,
            )
            cand_items = listing.get("items") or []
            if not cand_items:
                cjk_tokens = re.findall(r"[\u4e00-\u9fff]{2}|[A-Za-z0-9]+", raw_id)
                if len(cjk_tokens) > 1:
                    listing = emoji_store.list_emojis(
                        query=" ".join(cjk_tokens[:8]),
                        registered_only=False,
                        include_banned=False,
                        page=1,
                        page_size=5,
                    )
                    cand_items = listing.get("items") or []
            if not cand_items:
                listing = emoji_store.list_emojis(
                    query="",
                    registered_only=False,
                    include_banned=False,
                    page=1,
                    page_size=5,
                )
                cand_items = listing.get("items") or []
            suggested_candidates = [
                {
                    "emoji_id": str(cand["emoji_id"])[:8],
                    "description": str(cand.get("description") or ""),
                }
                for cand in cand_items[:5]
                if cand.get("emoji_id")
            ]
            return ToolExecutionResult(
                tool_call_id="",
                name="send_emoji",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "invalid_emoji_id_format",
                        "message": (
                            f"Invalid emoji_id '{raw_id}': must be an 8-64 character hex ID from show_emoji_list "
                            "(never pass Chinese descriptions or invented words). "
                            "Call show_emoji_list or pick one of suggested_candidates."
                        ),
                        "suggested_candidates": suggested_candidates,
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
                is_terminal=False,
            )

        item = emoji_store.get(raw_id) or emoji_store.get(raw_id.lower())
        raw_shown = ctx.extra.get("shown_emoji_ids")
        if raw_shown:
            shown_norm = {str(eid).strip().lower() for eid in raw_shown if str(eid).strip()}
            valid_ids = sorted({eid[:8] for eid in shown_norm if len(eid) >= 8})[:12]
            if item is None:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="send_emoji",
                    output=json.dumps(
                        {
                            "ok": False,
                            "error": "emoji_id_not_in_shown_list",
                            "message": (
                                f"Emoji {raw_id} was not shown by show_emoji_list in this session. "
                                "Pick strictly from valid_emoji_ids or call show_emoji_list again."
                            ),
                            "valid_emoji_ids": valid_ids,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=True,
                    is_terminal=False,
                )
            resolved_full = str(item["emoji_id"]).strip().lower()
            resolved_short = resolved_full[:8]
            if resolved_full not in shown_norm and resolved_short not in shown_norm:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="send_emoji",
                    output=json.dumps(
                        {
                            "ok": False,
                            "error": "emoji_id_not_in_shown_list",
                            "message": (
                                f"Emoji {raw_id} ({resolved_short}) was not shown by show_emoji_list in this session. "
                                "Pick strictly from valid_emoji_ids or call show_emoji_list again."
                            ),
                            "valid_emoji_ids": valid_ids,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=True,
                    is_terminal=False,
                )

        if item is None:
            return _err(
                "send_emoji",
                "emoji_not_found",
                (
                    f"Emoji {raw_id} was not found. "
                    "Call show_emoji_list(query='') or use a single short keyword first, "
                    "then pass one of the returned valid_emoji_ids (not descriptive words)."
                ),
            )
        if item["is_banned"]:
            return _err("send_emoji", "emoji_banned", f"Emoji {raw_id} is banned and cannot be sent.")
        fpath = Path(item["file_path"])
        if not fpath.is_file():
            return _err("send_emoji", "emoji_file_missing", f"Emoji file for {raw_id} is missing.")

        if ctx.outbound_enabled:
            emoji_store.record_usage(item["emoji_id"])

        return ToolExecutionResult(
            tool_call_id="",
            name="send_emoji",
            output=json.dumps(
                {
                    "ok": True,
                    "emoji_id": item["emoji_id"],
                    "description": item["description"],
                    "outbound_enabled": ctx.outbound_enabled,
                    "dry_run": not ctx.outbound_enabled,
                },
                ensure_ascii=False,
            ),
            is_error=False,
            is_terminal=True,
            terminal_action="send_emoji",
            payload={
                "emoji_id": item["emoji_id"],
                "file_path": str(fpath),
                "quote_msg_id": quote_id,
                "outbound_enabled": ctx.outbound_enabled,
                "dry_run": not ctx.outbound_enabled,
            },
        )

    registry.register(
        LLMToolSpec(
            name="send_emoji",
            description="终结动作：发送一张表情包库的表情（必须先调用 show_emoji_list，并传入返回 items 中的精确 emoji_id 哈希值，不可传中文描述词）。",
            parameters={
                "type": "object",
                "properties": {
                    "emoji_id": {
                        "type": "string",
                        "description": "必须使用 show_emoji_list 返回的 8 位十六进制 ID（禁止传入中文描述或自行编造 ID）",
                    },
                    "quote_msg_id": {"type": "string", "description": "可选：引用的真人消息msg_id"},
                },
                "required": ["emoji_id"],
            },
            read_only=False,
            is_terminal=True,
        ),
        handle_send_emoji,
    )

    # 4. send_voice (OpenAI /audio/speech OR MiMo TTS)
    async def handle_send_voice(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        tts_cfg = config.tts
        provider_kind = (tts_cfg.provider or "openai").strip().lower()
        default_voice = tts_cfg.voice or (MIMO_DEFAULT_VOICE if provider_kind == "mimo" else OPENAI_TTS_DEFAULT_VOICE)
        default_style = tts_cfg.style or (MIMO_DEFAULT_STYLE if provider_kind == "mimo" else "")

        raw_text = str(args.get("text") or "")
        style = str(args.get("style") or default_style).strip()
        voice = str(args.get("voice") or default_voice).strip()
        voice_mode = str(args.get("voice_mode") or "preset").strip().lower()
        voice_description = str(args.get("voice_description") or "").strip()
        performance = str(args.get("performance") or "speech").strip().lower()
        ref_id = str(args.get("reference_msg_id") or "").strip() or None

        if ref_id and ctx.is_peer_bot_msg(ref_id):
            return _err(
                "send_voice",
                "peer_bot_target_forbidden",
                f"Cannot reference peer-bot message {ref_id}.",
            )

        try:
            clean_text = validate_tts_text(strip_internal_tags(raw_text))
            if performance not in ("speech", "sing"):
                raise VoiceSynthesisError("invalid_performance")
            if voice_mode not in ("preset", "design"):
                raise VoiceSynthesisError("invalid_voice_mode")
            if provider_kind == "mimo":
                if performance == "sing" and voice_mode != "preset":
                    raise VoiceSynthesisError("singing_requires_preset")
                if voice_mode == "preset" and voice not in MIMO_PRESET_VOICES:
                    raise VoiceSynthesisError("invalid_voice")
        except VoiceSynthesisError as exc:
            return _err("send_voice", str(exc), f"Voice synthesis parameter rejected: {exc}")

        if not ctx.outbound_enabled:
            text_preview = clean_text[:120]
            return ToolExecutionResult(
                tool_call_id="",
                name="send_voice",
                output=json.dumps(
                    {
                        "ok": True,
                        "dry_run": True,
                        "outbound_enabled": False,
                        "provider": provider_kind,
                        "text": clean_text,
                        "text_preview": text_preview,
                        "voice": voice,
                        "voice_mode": voice_mode,
                        "performance": performance,
                    },
                    ensure_ascii=False,
                ),
                is_error=False,
                is_terminal=True,
                terminal_action="send_voice",
                payload={
                    "text": clean_text,
                    "text_preview": text_preview,
                    "voice_bytes": None,
                    "voice_path": None,
                    "quote_msg_id": ref_id,
                    "reference_msg_id": ref_id,
                    "outbound_enabled": False,
                    "dry_run": True,
                },
            )

        try:
            if voice_synthesizer is not None:
                wav_bytes = await voice_synthesizer(
                    text=clean_text,
                    voice=voice,
                    style=style,
                    voice_mode=voice_mode,
                    voice_description=voice_description,
                    performance=performance,
                )
                validate_pcm_wav(wav_bytes)
            else:
                if not tts_cfg.enabled:
                    raise VoiceSynthesisError("tts_disabled")
                if provider_kind == "mimo":
                    wav_bytes = await synthesize_mimo_wav(
                        clean_text,
                        api_key=tts_cfg.get_api_key(),
                        base_url=tts_cfg.base_url or MIMO_ENDPOINT,
                        model=tts_cfg.model or MIMO_MODEL,
                        voice=voice,
                        style=style,
                        voice_mode=voice_mode,
                        voice_description=voice_description,
                        performance=performance,
                        timeout_s=tts_cfg.timeout_s,
                        bypass_proxy=tts_cfg.bypass_proxy,
                    )
                else:
                    wav_bytes = await synthesize_openai_speech(
                        clean_text,
                        api_key=tts_cfg.get_api_key(),
                        base_url=tts_cfg.base_url or OPENAI_TTS_BASE_URL,
                        model=tts_cfg.model or OPENAI_TTS_MODEL,
                        voice=voice,
                        style=style,
                        timeout_s=tts_cfg.timeout_s,
                        bypass_proxy=tts_cfg.bypass_proxy,
                    )
        except VoiceSynthesisError as exc:
            return _err("send_voice", str(exc), f"TTS synthesis failed ({exc}). Consider replying with text.")

        cache_dir.mkdir(parents=True, exist_ok=True)
        wav_path = (cache_dir / f"tts_{uuid.uuid4().hex[:12]}.wav").resolve()
        wav_path.write_bytes(wav_bytes)

        return ToolExecutionResult(
            tool_call_id="",
            name="send_voice",
            output=json.dumps(
                {
                    "ok": True,
                    "dry_run": False,
                    "outbound_enabled": True,
                    "provider": provider_kind,
                    "text": clean_text,
                    "voice_bytes_len": len(wav_bytes),
                    "voice_path": str(wav_path),
                },
                ensure_ascii=False,
            ),
            is_error=False,
            is_terminal=True,
            terminal_action="send_voice",
            payload={
                "text": clean_text,
                "voice_bytes": wav_bytes,
                "voice_path": str(wav_path),
                "quote_msg_id": ref_id,
                "reference_msg_id": ref_id,
                "outbound_enabled": True,
                "dry_run": False,
            },
        )

    registry.register(
        LLMToolSpec(
            name="send_voice",
            description=(
                "终结动作：使用配置的 TTS 引擎（OpenAI 兼容 /audio/speech 或 MiMo TTS）合成语音气泡发送"
                "（文本<=180字；注意：QQ 语音消息不支持附带原生引用气泡）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "要朗读或演唱的台词（<=180字，不含URL/方括号）"},
                    "style": {"type": "string", "description": "可选：情绪与语调风格描述"},
                    "voice": {"type": "string", "description": "可选：预设音色名称"},
                    "voice_mode": {"type": "string", "enum": ["preset", "design"], "description": "音色模式（MiMo 支持）"},
                    "voice_description": {"type": "string", "description": "仅 voice_mode=design 时的音色设计描述"},
                    "performance": {"type": "string", "enum": ["speech", "sing"], "description": "朗读或唱歌"},
                    "reference_msg_id": {
                        "type": "string",
                        "description": "可选：触发此语音请求的真人消息msg_id（仅用于追踪审计；QQ语音消息不支持原生引用回复）",
                    },
                },
                "required": ["text"],
            },
            read_only=False,
            is_terminal=True,
        ),
        handle_send_voice,
    )

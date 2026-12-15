"""OpenAI-compatible ASR client over ``/audio/transcriptions`` with optional allowlist policy.

Supports any OpenAI-compatible audio transcription endpoint (OpenAI Whisper,
SiliconFlow, Groq, local Whisper servers, etc.) with optional host-enforced
``allowed_models`` and ``allowed_base_urls`` policy checks so operators can
lock ASR to specific endpoints or zero-cost models without credential leakage.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence
import base64
import binascii
import logging

import httpx


logger = logging.getLogger("fish_harness.onebot.asr")

DEFAULT_ASR_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ASR_MODEL = "whisper-1"
DEFAULT_ASR_TIMEOUT_SEC = 20.0
MAX_ASR_AUDIO_BYTES = 16 * 1024 * 1024


class ASRError(RuntimeError):
    """Safe ASR runtime error (never embeds credentials or raw HTTP auth headers)."""


class ASRPolicyError(ASRError):
    """Raised when a configured ASR model or base URL violates the operator allowlist policy."""


def validate_asr_policy(
    model: str,
    base_url: str = DEFAULT_ASR_BASE_URL,
    *,
    allowed_models: Optional[Sequence[str]] = None,
    allowed_base_urls: Optional[Sequence[str]] = None,
) -> tuple[str, str]:
    """Validate ASR model and base URL against optional operator allowlists."""
    normalized_url = str(base_url or "").strip().rstrip("/")
    if not normalized_url or not normalized_url.lower().startswith(("http://", "https://")):
        raise ASRPolicyError("ASR base_url must be a valid http(s) URL")

    if allowed_base_urls:
        allowed_url_set = {str(u or "").strip().rstrip("/") for u in allowed_base_urls if str(u or "").strip()}
        if allowed_url_set and normalized_url not in allowed_url_set:
            raise ASRPolicyError(
                f"ASR base_url '{normalized_url}' is not in the configured allowed_base_urls allowlist"
            )

    normalized_model = str(model or "").strip()
    if not normalized_model:
        raise ASRPolicyError("ASR model must be non-empty")

    if allowed_models:
        allowed_model_set = {str(m or "").strip() for m in allowed_models if str(m or "").strip()}
        if allowed_model_set and normalized_model not in allowed_model_set:
            raise ASRPolicyError(
                f"ASR model '{normalized_model}' is not in the configured allowed_models allowlist"
            )

    return normalized_model, normalized_url


class OpenAIASRClient:
    """Async OpenAI-compatible ASR client over ``{base_url}/audio/transcriptions``."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: str = DEFAULT_ASR_MODEL,
        base_url: str = DEFAULT_ASR_BASE_URL,
        allowed_models: Optional[Sequence[str]] = None,
        allowed_base_urls: Optional[Sequence[str]] = None,
        timeout_sec: float = DEFAULT_ASR_TIMEOUT_SEC,
        enabled: bool = True,
        bypass_proxy: bool = False,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        log: Optional[logging.Logger] = None,
    ) -> None:
        validated_model, validated_url = validate_asr_policy(
            model,
            base_url,
            allowed_models=allowed_models,
            allowed_base_urls=allowed_base_urls,
        )
        self._model = validated_model
        self._base_url = validated_url
        self._api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else ""
        self._timeout_sec = max(1.0, float(timeout_sec))
        self._enabled = bool(enabled)
        self._bypass_proxy = bool(bypass_proxy)
        self._transport = transport
        self._logger = log or logger

    @property
    def model(self) -> str:
        return self._model

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
    ) -> str:
        """Transcribe bounded audio bytes via ``/audio/transcriptions``."""
        if not self._enabled:
            raise ASRError("asr_disabled")
        if not isinstance(audio_bytes, bytes) or not audio_bytes:
            raise ASRError("empty_audio_input")
        if len(audio_bytes) > MAX_ASR_AUDIO_BYTES:
            raise ASRError("audio_too_large")
        if not self._api_key:
            raise ASRError("asr_api_key_missing")

        url = f"{self._base_url}/audio/transcriptions"
        client_kwargs: dict[str, Any] = {
            "timeout": httpx.Timeout(self._timeout_sec),
            "trust_env": not self._bypass_proxy,
        }
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                response = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                    data={"model": self._model},
                    files={"file": (filename, audio_bytes, mime_type)},
                )
        except httpx.TimeoutException as exc:
            raise ASRError("asr_timeout") from exc
        except httpx.HTTPError as exc:
            raise ASRError(f"asr_network_error:{type(exc).__name__}") from exc

        if response.status_code in (401, 403):
            raise ASRError("asr_auth_rejected")
        if response.status_code == 429:
            raise ASRError("asr_rate_limited")
        if response.status_code != 200:
            raise ASRError(f"asr_http_{response.status_code}")

        try:
            payload = response.json()
        except ValueError as exc:
            text_body = response.text.strip()
            if text_body:
                return text_body
            raise ASRError("asr_invalid_response") from exc

        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            return payload["text"].strip()
        if isinstance(payload, str):
            return payload.strip()
        raise ASRError("asr_missing_text")

    async def transcribe_base64(
        self,
        audio_b64: str,
        *,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
    ) -> str:
        """Decode base64 audio and transcribe it."""
        if not isinstance(audio_b64, str) or not audio_b64.strip():
            raise ASRError("empty_audio_input")
        try:
            raw = base64.b64decode(audio_b64.strip(), validate=False)
        except (ValueError, binascii.Error) as exc:
            raise ASRError("invalid_audio_base64") from exc
        return await self.transcribe_bytes(raw, filename=filename, mime_type=mime_type)

    async def safe_transcribe_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
    ) -> Optional[str]:
        """Best-effort transcription returning ``None`` instead of raising on transient failures."""
        if not self._enabled:
            return None
        try:
            text = await self.transcribe_bytes(audio_bytes, filename=filename, mime_type=mime_type)
            return text or None
        except ASRError as exc:
            self._logger.warning("ASR transcription skipped/failed: %s", exc)
            return None


ASRClient = OpenAIASRClient


__all__ = [
    "ASRClient",
    "ASRError",
    "ASRPolicyError",
    "DEFAULT_ASR_BASE_URL",
    "DEFAULT_ASR_MODEL",
    "DEFAULT_ASR_TIMEOUT_SEC",
    "MAX_ASR_AUDIO_BYTES",
    "OpenAIASRClient",
    "validate_asr_policy",
]

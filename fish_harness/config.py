"""Standalone TOML + environment configuration loader for FishHarness.

Loads configuration from ``--config`` / ``FISH_HARNESS_CONFIG`` / ``./config.toml``
and overlays secrets from ``.env`` and ``os.environ`` without ever printing, logging,
or exposing raw credentials in serialized config views.
"""

from __future__ import annotations

import hashlib
import os
import re
import tomllib
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import PrivateAttr, BaseModel, Field, SecretStr, field_validator, model_validator

from fish_harness.types import PeerBotInfo, ReasoningEffort

DEFAULT_PERSONA_CORE = (
    "你叫FishBot，是一位友好、好奇、自然随和的AI聊天伙伴。"
    "你喜欢和大家轻松讨论技术、日常趣事、游戏、音乐和美食；"
    "聊天风格简洁自然、真诚有主见，会认真倾听并给出清晰有用的回答，不使用冗长的AI套话。"
)

DEFAULT_EFFORT_MAP: dict[str, str] = {
    "off": "none",
    "none": "none",
    "disabled": "none",
    "minimal": "low",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
}

_PATCH_BLOCK_START_RE = re.compile(r"\n\s*\[[^\]]+\]")


def extract_clean_persona(raw_text: str | None, *, max_chars: int = 8192) -> str:
    """Extract the configured persona, discarding legacy `[...]` patch blocks."""
    if not raw_text:
        return DEFAULT_PERSONA_CORE
    text = raw_text.strip()
    match = _PATCH_BLOCK_START_RE.search(text)
    if match:
        text = text[: match.start()].strip()
    if "[" in text and "[/" in text:
        text = text.split("[", 1)[0].strip()
    if len(text) < 20:
        return DEFAULT_PERSONA_CORE
    if len(text) > max_chars:
        text = text[:max_chars].rstrip("，,；; ") + "。"
    return text


def _read_toml_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return data if isinstance(data, dict) else {}


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without mutating os.environ."""
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].strip()
        out[key] = value
    return out


def _env_lookup(key: str, dotenv_values: dict[str, str]) -> str:
    val = os.environ.get(key)
    if val is not None and val.strip():
        return val.strip()
    fallback = dotenv_values.get(key)
    if fallback is not None and fallback.strip():
        return fallback.strip()
    return ""


def _should_bypass_proxy(base_url: str, direct_no_proxy: bool, no_proxy_hosts: list[str]) -> bool:
    if direct_no_proxy:
        return True
    if not no_proxy_hosts:
        return False
    host = (urlsplit(base_url).hostname or "").strip().lower()
    if not host:
        return False
    for entry in no_proxy_hosts:
        pat = str(entry or "").strip().lower()
        if not pat:
            continue
        if pat == "*" or host == pat or (pat.startswith(".") and host.endswith(pat)) or host.endswith(f".{pat}"):
            return True
    return False


def _normalize_origin(url: str) -> str:
    """Return canonical ``scheme://host[:port]`` origin with default ports omitted."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").rstrip(".").lower()
    if not scheme or not host:
        return ""
    default_port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    try:
        port = parts.port
    except ValueError:
        return ""
    host_part = f"[{host}]" if ":" in host else host
    if port is not None and port != default_port:
        host_part = f"{host_part}:{port}"
    return f"{scheme}://{host_part}"


class ProviderEndpointConfig(BaseModel):
    """Isolated endpoint + masked credential pair for a single HTTP API provider."""

    name: str = "Primary-LLM"
    base_url: str = "https://api.deepseek.com/v1"
    api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    model: str = ""
    timeout_s: float = 240.0
    direct_no_proxy: bool = False
    no_proxy_hosts: list[str] = Field(default_factory=list)

    @property
    def has_key(self) -> bool:
        return bool(self.api_key.get_secret_value().strip())

    def get_api_key(self) -> str:
        return self.api_key.get_secret_value().strip()

    @property
    def bypass_proxy(self) -> bool:
        return _should_bypass_proxy(self.base_url, self.direct_no_proxy, self.no_proxy_hosts)

    def scheduler_bucket_key(self, fallback: str = "", *, endpoint_url: str | None = None) -> str:
        """Compute a secret-safe concurrency bucket key from normalized origin + hashed API key.

        Endpoints targeting the same upstream origin (``scheme://host[:port]``) with the same API
        key automatically share one scheduler bucket, preventing concurrent chat/embedding/image_gen
        calls from exceeding a shared relay quota. Never includes raw credentials.
        """
        origin = _normalize_origin(endpoint_url or self.base_url)
        key = self.get_api_key()
        if not origin or not key:
            return (fallback or self.name or "default").strip().lower().replace(" ", "_")
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
        return f"origin:{origin}#{digest}"

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_url": self.base_url,
            "model": self.model,
            "has_api_key": self.has_key,
            "timeout_s": self.timeout_s,
            "direct_no_proxy": self.direct_no_proxy,
            "no_proxy_hosts": list(self.no_proxy_hosts),
        }


class ChatProviderConfig(ProviderEndpointConfig):
    """Primary chat/vision LLM configuration (DeepSeek official or OpenAI-compatible)."""

    name: str = "DeepSeek"
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-chat"
    timeout_s: float = 240.0
    max_concurrency: int | None = None
    shadow_max_concurrency: int | None = None
    effort_map: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_EFFORT_MAP))

    @field_validator("max_concurrency", "shadow_max_concurrency", mode="before")
    @classmethod
    def _normalize_optional_concurrency(cls, value: Any) -> int | None:
        if value is None or value == "":
            return None
        if isinstance(value, bool):
            raise ValueError("Concurrency limit must be an integer or None")
        iv = int(value)
        return iv if iv > 0 else None
    send_reasoning_effort: bool = True
    main_reasoning_effort: ReasoningEffort = "low"
    subagent_reasoning_effort: ReasoningEffort = "high"
    utility_reasoning_effort: ReasoningEffort = "none"
    max_tokens_main: int = 4096
    max_tokens_subagent: int = 8192
    max_tokens_utility: int = 4096
    first_chunk_timeout_s: float = 240.0
    high_effort_first_chunk_timeout_s: float = 300.0
    total_timeout_s: float = 360.0

    def to_safe_dict(self) -> dict[str, Any]:
        base = super().to_safe_dict()
        base.update(
            {
                "max_concurrency": self.max_concurrency,
                "shadow_max_concurrency": self.shadow_max_concurrency,
                "effort_map": dict(self.effort_map),
                "send_reasoning_effort": self.send_reasoning_effort,
                "main_reasoning_effort": self.main_reasoning_effort,
                "subagent_reasoning_effort": self.subagent_reasoning_effort,
                "utility_reasoning_effort": self.utility_reasoning_effort,
                "max_tokens_main": self.max_tokens_main,
                "max_tokens_subagent": self.max_tokens_subagent,
                "max_tokens_utility": self.max_tokens_utility,
                "first_chunk_timeout_s": self.first_chunk_timeout_s,
                "high_effort_first_chunk_timeout_s": self.high_effort_first_chunk_timeout_s,
                "total_timeout_s": self.total_timeout_s,
            }
        )
        return base


class EmbeddingProviderConfig(ProviderEndpointConfig):
    """Optional batched OpenAI-compatible /embeddings provider (defaults off -> FTS5-only)."""

    enabled: bool = False
    name: str = "Embedding"
    base_url: str = "https://api.openai.com/v1"
    model: str = "text-embedding-3-small"
    dimension: int = 1536
    batch_size: int = 16
    timeout_s: float = 60.0

    @property
    def is_active(self) -> bool:
        return bool(self.enabled and self.has_key and self.base_url.strip())

    def to_safe_dict(self) -> dict[str, Any]:
        base = super().to_safe_dict()
        base.update(
            {
                "enabled": self.enabled,
                "active": self.is_active,
                "dimension": self.dimension,
                "batch_size": self.batch_size,
            }
        )
        return base


class ImageGenProviderConfig(ProviderEndpointConfig):
    """Optional OpenAI-compatible /images/generations provider."""

    enabled: bool = False
    name: str = "ImageGen"
    base_url: str = "https://api.openai.com/v1"
    endpoint_path: str = "/images/generations"
    model: str = "gpt-image-1"
    size: str = "1024x1024"
    response_format: str = ""
    max_prompt_chars: int = 1000
    timeout_s: float = 90.0
    allow_group_humans: bool = False

    def scheduler_bucket_key(self, fallback: str = "image_gen", *, endpoint_url: str | None = None) -> str:
        target = endpoint_url
        if target is None:
            ep = str(self.endpoint_path or "").strip()
            target = ep if ep.lower().startswith(("http://", "https://")) else self.base_url
        return super().scheduler_bucket_key(fallback or "image_gen", endpoint_url=target)

    @property
    def is_active(self) -> bool:
        return bool(self.enabled and self.has_key and self.base_url.strip())

    def to_safe_dict(self) -> dict[str, Any]:
        base = super().to_safe_dict()
        base.update(
            {
                "enabled": self.enabled,
                "active": self.is_active,
                "endpoint_path": self.endpoint_path,
                "size": self.size,
                "response_format": self.response_format,
                "max_prompt_chars": self.max_prompt_chars,
                "allow_group_humans": self.allow_group_humans,
            }
        )
        return base


class TTSProviderConfig(ProviderEndpointConfig):
    """Optional TTS provider supporting OpenAI `/audio/speech` or MiMo TTS."""

    enabled: bool = False
    provider: Literal["openai", "mimo"] = "openai"
    name: str = "TTS"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini-tts"
    voice: str = "alloy"
    style: str = ""
    timeout_s: float = 30.0

    @property
    def is_active(self) -> bool:
        return bool(self.enabled and self.has_key and self.base_url.strip())

    def to_safe_dict(self) -> dict[str, Any]:
        base = super().to_safe_dict()
        base.update(
            {
                "enabled": self.enabled,
                "active": self.is_active,
                "provider": self.provider,
                "voice": self.voice,
                "style": self.style,
            }
        )
        return base


class ASRProviderConfig(ProviderEndpointConfig):
    """Optional OpenAI-compatible `/audio/transcriptions` provider."""

    enabled: bool = False
    name: str = "ASR"
    base_url: str = "https://api.openai.com/v1"
    model: str = "whisper-1"
    allowed_models: list[str] = Field(default_factory=list)
    allowed_base_urls: list[str] = Field(default_factory=list)
    timeout_s: float = 20.0

    @property
    def is_active(self) -> bool:
        return bool(self.enabled and self.has_key and self.base_url.strip())

    def to_safe_dict(self) -> dict[str, Any]:
        base = super().to_safe_dict()
        base.update(
            {
                "enabled": self.enabled,
                "active": self.is_active,
                "allowed_models": list(self.allowed_models),
                "allowed_base_urls": list(self.allowed_base_urls),
            }
        )
        return base


class WebSearchConfig(BaseModel):
    """Standalone web search & SSRF-safe web fetch settings."""

    enabled: bool = True
    provider: Literal["auto", "edge", "tavily", "exa", "searxng", "yahoo", "so360", "duckduckgo"] = "auto"
    tavily_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    exa_api_key: SecretStr = Field(default_factory=lambda: SecretStr(""))
    searxng_url: str = ""
    proxy: str = ""
    timeout_s: float = 15.0
    max_per_host: int = 2
    browser_enabled: bool = False
    browser_executable: str = ""
    browser_idle_shutdown_s: float = 180.0
    browser_max_tabs: int = 2

    def get_tavily_api_key(self) -> str:
        return self.tavily_api_key.get_secret_value().strip()

    def get_exa_api_key(self) -> str:
        return self.exa_api_key.get_secret_value().strip()

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "has_tavily_api_key": bool(self.get_tavily_api_key()),
            "has_exa_api_key": bool(self.get_exa_api_key()),
            "searxng_url": self.searxng_url,
            "has_proxy": bool(self.proxy.strip()),
            "timeout_s": self.timeout_s,
            "max_per_host": self.max_per_host,
            "browser_enabled": self.browser_enabled,
            "has_browser_executable": bool(self.browser_executable.strip()),
            "browser_idle_shutdown_s": self.browser_idle_shutdown_s,
        }


class BotConfig(BaseModel):
    """Bot identity, routing allowlists, peer-bot registry, and core persona."""

    bot_qq: str = "100001"
    owner_qq: str = "200001"
    nickname: str = "FishBot"
    alias_names: list[str] = Field(default_factory=lambda: ["FishBot"])
    allowed_group_ids: list[str] = Field(default_factory=lambda: ["300001"])
    allowed_private_user_ids: list[str] = Field(default_factory=list)
    peer_bots: list[PeerBotInfo] = Field(default_factory=list)
    persona_core: str = DEFAULT_PERSONA_CORE

    @field_validator("bot_qq", "owner_qq", mode="before")
    @classmethod
    def _coerce_qq(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("allowed_group_ids", "allowed_private_user_ids", "alias_names", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(v).strip() for v in value if str(v).strip()]
        s = str(value).strip()
        return [s] if s else []

    def model_post_init(self, __context: Any) -> None:
        self.persona_core = extract_clean_persona(self.persona_core)
        if self.nickname and self.nickname not in self.alias_names:
            self.alias_names.insert(0, self.nickname)


class OneBotConfig(BaseModel):
    """OneBot v11 forward WebSocket & outbound safety configuration."""

    ws_url: str = "ws://127.0.0.1:3001"
    http_url: str = "http://127.0.0.1:3000"
    access_token: SecretStr = Field(default_factory=lambda: SecretStr(""))
    outbound_enabled: bool = False  # Safe shadow default!
    action_timeout_s: float = 20.0
    reconnect_delay_s: float = 3.0
    heartbeat_interval_s: float = 30.0

    def get_access_token(self) -> str:
        return self.access_token.get_secret_value().strip()

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "ws_url": self.ws_url,
            "http_url": self.http_url,
            "has_access_token": bool(self.get_access_token()),
            "outbound_enabled": self.outbound_enabled,
            "action_timeout_s": self.action_timeout_s,
            "reconnect_delay_s": self.reconnect_delay_s,
            "heartbeat_interval_s": self.heartbeat_interval_s,
        }


class StorageConfig(BaseModel):
    """Local data directory and SQLite/media/emoji paths."""

    data_dir: Path = Field(default_factory=lambda: Path("./data"))
    db_path: Path | None = None
    media_cache_dir: Path | None = None
    emoji_dir: Path | None = None

    def model_post_init(self, __context: Any) -> None:
        base = Path(self.data_dir)
        self.data_dir = base
        if self.db_path is None:
            self.db_path = base / "harness.db"
        else:
            self.db_path = Path(self.db_path)
        if self.media_cache_dir is None:
            self.media_cache_dir = base / "media"
        else:
            self.media_cache_dir = Path(self.media_cache_dir)
        if self.emoji_dir is None:
            self.emoji_dir = base / "emoji"
        else:
            self.emoji_dir = Path(self.emoji_dir)


class GuiConfig(BaseModel):
    """Local Web GUI server bind address."""

    host: str = "127.0.0.1"
    port: int = 18002


class SchedulerConfig(BaseModel):
    """Fail-closed scheduled tasks / proactive reminders configuration."""

    enabled: bool = True
    timezone_offset_hours: float = 8.0
    allow_owner_private: bool = True
    allow_owner_group: bool = False
    allow_human_private: bool = False
    allow_human_group: bool = False
    allowed_user_ids: list[str] = Field(default_factory=list)
    max_active_tasks_per_session: int = 20
    max_active_tasks_total: int = 100
    min_delay_seconds: float = 10.0
    max_horizon_days: int = 365
    poll_interval_seconds: float = 5.0
    misfire_grace_seconds: float = 3600.0
    fallback_on_llm_error: bool = True

    @field_validator("allowed_user_ids", mode="before")
    @classmethod
    def _coerce_allowed_user_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            out: list[str] = []
            seen: set[str] = set()
            for v in value:
                s = str(v).strip()
                if s and s not in seen:
                    seen.add(s)
                    out.append(s)
            return out
        s = str(value).strip()
        return [s] if s else []

    def to_safe_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "timezone_offset_hours": self.timezone_offset_hours,
            "allow_owner_private": self.allow_owner_private,
            "allow_owner_group": self.allow_owner_group,
            "allow_human_private": self.allow_human_private,
            "allow_human_group": self.allow_human_group,
            "allowed_user_ids": list(self.allowed_user_ids),
            "max_active_tasks_per_session": self.max_active_tasks_per_session,
            "max_active_tasks_total": self.max_active_tasks_total,
            "min_delay_seconds": self.min_delay_seconds,
            "max_horizon_days": self.max_horizon_days,
            "poll_interval_seconds": self.poll_interval_seconds,
            "misfire_grace_seconds": self.misfire_grace_seconds,
            "fallback_on_llm_error": self.fallback_on_llm_error,
        }


class EngineConfig(BaseModel):
    """Context compaction, social pre-gate, debounce, and Sleep-Time settings."""

    compaction_trigger_tokens: int = 48000
    compaction_keep_tokens: int = 16000
    max_tool_rounds: int = 8
    recent_image_turns_keep: int = 6
    plain_text_fallback: Literal["off", "private", "all"] = "private"

    conversation_cues_enabled: bool = True
    group_talk_value: float = 0.7
    group_image_auto_analyze: bool = True
    group_chat_paused: bool = False
    debounce_group_seconds: float = 1.2
    debounce_private_seconds: float = 1.8
    debounce_bare_image_seconds: float = 3.5
    debounce_at_bot_seconds: float = 0.8
    debounce_max_batch_seconds: float = 7.0
    stale_message_cutoff_seconds: float = 60.0
    ambient_rate_window_seconds: float = 60.0
    ambient_rate_max_turns: int = 6
    ambient_post_reply_cooldown_s: float = 12.0
    telemetry_enabled: bool = True
    telemetry_retention_days: int = 30
    telemetry_max_rows: int = 200_000
    bubble_delay_min_s: float = 0.6
    bubble_delay_max_s: float = 2.2
    sleep_time_idle_seconds: float = 300.0
    long_reply_forward_enabled: bool = True
    long_reply_forward_on_code_or_table: bool = True
    long_reply_forward_char_threshold: int = 360
    long_reply_forward_bubble_threshold: int = 5
    long_reply_forward_line_threshold: int = 10
    long_reply_forward_node_max_chars: int = 500
    update_check_enabled: bool = True
    update_check_interval_hours: float = 12.0
    update_check_repo: str = "bianwuqiong/fish-harness"


# Mapping of legacy/convenience flat constructor kwargs -> (section_name, field_name)
_FLAT_FIELD_MAP: dict[str, tuple[str, str]] = {
    # Bot
    "bot_qq": ("bot", "bot_qq"),
    "owner_qq": ("bot", "owner_qq"),
    "nickname": ("bot", "nickname"),
    "alias_names": ("bot", "alias_names"),
    "allowed_group_ids": ("bot", "allowed_group_ids"),
    "allowed_private_user_ids": ("bot", "allowed_private_user_ids"),
    "peer_bots": ("bot", "peer_bots"),
    "group_peer_bots": ("bot", "peer_bots"),
    "persona_core": ("bot", "persona_core"),
    # OneBot
    "ws_url": ("onebot", "ws_url"),
    "onebot_ws_url": ("onebot", "ws_url"),
    "onebot_http_url": ("onebot", "http_url"),
    "onebot_token": ("onebot", "access_token"),
    "outbound_enabled": ("onebot", "outbound_enabled"),
    # Storage
    "data_dir": ("storage", "data_dir"),
    "runtime_dir": ("storage", "data_dir"),
    "db_path": ("storage", "db_path"),
    "media_cache_dir": ("storage", "media_cache_dir"),
    "emoji_dir": ("storage", "emoji_dir"),
    # GUI
    "gui_host": ("gui", "host"),
    "gui_port": ("gui", "port"),
    # Chat
    "max_concurrency": ("chat", "max_concurrency"),
    "shadow_max_concurrency": ("chat", "shadow_max_concurrency"),
    "main_reasoning_effort": ("chat", "main_reasoning_effort"),
    "subagent_reasoning_effort": ("chat", "subagent_reasoning_effort"),
    "utility_reasoning_effort": ("chat", "utility_reasoning_effort"),
    "max_tokens_main": ("chat", "max_tokens_main"),
    "max_tokens_subagent": ("chat", "max_tokens_subagent"),
    "max_tokens_utility": ("chat", "max_tokens_utility"),
    "llm_first_chunk_timeout_s": ("chat", "first_chunk_timeout_s"),
    "llm_high_effort_first_chunk_timeout_s": ("chat", "high_effort_first_chunk_timeout_s"),
    "llm_total_timeout_s": ("chat", "total_timeout_s"),
    # Engine
    "compaction_trigger_tokens": ("engine", "compaction_trigger_tokens"),
    "compaction_keep_tokens": ("engine", "compaction_keep_tokens"),
    "max_tool_rounds": ("engine", "max_tool_rounds"),
    "recent_image_turns_keep": ("engine", "recent_image_turns_keep"),
    "plain_text_fallback": ("engine", "plain_text_fallback"),
    "conversation_cues_enabled": ("engine", "conversation_cues_enabled"),
    "group_talk_value": ("engine", "group_talk_value"),
    "group_image_auto_analyze": ("engine", "group_image_auto_analyze"),
    "group_chat_paused": ("engine", "group_chat_paused"),
    "debounce_group_seconds": ("engine", "debounce_group_seconds"),
    "debounce_private_seconds": ("engine", "debounce_private_seconds"),
    "debounce_bare_image_seconds": ("engine", "debounce_bare_image_seconds"),
    "debounce_at_bot_seconds": ("engine", "debounce_at_bot_seconds"),
    "debounce_max_batch_seconds": ("engine", "debounce_max_batch_seconds"),
    "stale_message_cutoff_seconds": ("engine", "stale_message_cutoff_seconds"),
    "ambient_rate_window_seconds": ("engine", "ambient_rate_window_seconds"),
    "ambient_rate_max_turns": ("engine", "ambient_rate_max_turns"),
    "ambient_post_reply_cooldown_s": ("engine", "ambient_post_reply_cooldown_s"),
    "telemetry_enabled": ("engine", "telemetry_enabled"),
    "telemetry_retention_days": ("engine", "telemetry_retention_days"),
    "telemetry_max_rows": ("engine", "telemetry_max_rows"),
    "bubble_delay_min_s": ("engine", "bubble_delay_min_s"),
    "bubble_delay_max_s": ("engine", "bubble_delay_max_s"),
    "sleep_time_idle_seconds": ("engine", "sleep_time_idle_seconds"),
    "long_reply_forward_enabled": ("engine", "long_reply_forward_enabled"),
    "long_reply_forward_on_code_or_table": ("engine", "long_reply_forward_on_code_or_table"),
    "long_reply_forward_char_threshold": ("engine", "long_reply_forward_char_threshold"),
    "long_reply_forward_bubble_threshold": ("engine", "long_reply_forward_bubble_threshold"),
    "long_reply_forward_line_threshold": ("engine", "long_reply_forward_line_threshold"),
    "long_reply_forward_node_max_chars": ("engine", "long_reply_forward_node_max_chars"),
    "update_check_enabled": ("engine", "update_check_enabled"),
    "update_check_interval_hours": ("engine", "update_check_interval_hours"),
    "update_check_repo": ("engine", "update_check_repo"),
    # ASR shortcut
    "asr_enabled": ("asr", "enabled"),
    "asr_model": ("asr", "model"),
}


def _merge_flat_kwargs(values: dict[str, Any]) -> dict[str, Any]:
    """Fold top-level convenience fields into their canonical nested config tables."""
    if not isinstance(values, dict):
        return values
    out = dict(values)
    for flat_key, (section, target_field) in _FLAT_FIELD_MAP.items():
        if flat_key not in out:
            continue
        val = out.pop(flat_key)
        existing = out.get(section)
        if existing is None:
            out[section] = {target_field: val}
        elif isinstance(existing, dict):
            sec = dict(existing)
            sec.setdefault(target_field, val)
            out[section] = sec
        elif isinstance(existing, BaseModel):
            out[section] = existing.model_copy(update={target_field: val})
    return out


class HarnessConfig(BaseModel):
    """Top-level standalone FishHarness configuration with safe shadow defaults."""

    _source_path: Path | None = PrivateAttr(default=None)
    bot: BotConfig = Field(default_factory=BotConfig)
    onebot: OneBotConfig = Field(default_factory=OneBotConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    gui: GuiConfig = Field(default_factory=GuiConfig)
    chat: ChatProviderConfig = Field(default_factory=ChatProviderConfig)
    embedding: EmbeddingProviderConfig = Field(default_factory=EmbeddingProviderConfig)
    image_gen: ImageGenProviderConfig = Field(default_factory=ImageGenProviderConfig)
    tts: TTSProviderConfig = Field(default_factory=TTSProviderConfig)
    asr: ASRProviderConfig = Field(default_factory=ASRProviderConfig)
    web_search: WebSearchConfig = Field(default_factory=WebSearchConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            return _merge_flat_kwargs(data)
        return data

    def with_overrides(self, **updates: Any) -> HarnessConfig:
        """Return a shallow-validated copy applying flat or nested overrides cleanly."""
        merged = self.model_dump()
        for k, v in updates.items():
            if k in _FLAT_FIELD_MAP:
                section, field = _FLAT_FIELD_MAP[k]
                merged.setdefault(section, {})
                merged[section][field] = v
            elif k in merged and isinstance(v, dict) and isinstance(merged[k], dict):
                merged[k] = {**merged[k], **v}
            else:
                merged[k] = v
        # Preserve raw SecretStr values across model_dump
        merged["onebot"]["access_token"] = (
            updates.get("onebot_token")
            if "onebot_token" in updates
            else self.onebot.access_token
        )
        merged["chat"]["api_key"] = (
            updates["chat"].api_key
            if isinstance(updates.get("chat"), BaseModel)
            else self.chat.api_key
        )
        merged["embedding"]["api_key"] = (
            updates["embedding"].api_key
            if isinstance(updates.get("embedding"), BaseModel)
            else self.embedding.api_key
        )
        merged["image_gen"]["api_key"] = (
            updates["image_gen"].api_key
            if isinstance(updates.get("image_gen"), BaseModel)
            else self.image_gen.api_key
        )
        merged["tts"]["api_key"] = (
            updates["tts"].api_key
            if isinstance(updates.get("tts"), BaseModel)
            else self.tts.api_key
        )
        merged["asr"]["api_key"] = (
            updates["asr"].api_key
            if isinstance(updates.get("asr"), BaseModel)
            else self.asr.api_key
        )
        merged["web_search"]["tavily_api_key"] = self.web_search.tavily_api_key
        merged["web_search"]["exa_api_key"] = self.web_search.exa_api_key
        return HarnessConfig.model_validate(merged)

    # ------------------------------------------------------------------
    # Ergonomic flat accessors for internal modules
    # ------------------------------------------------------------------

    @property
    def data_dir(self) -> Path:
        return self.storage.data_dir

    @property
    def runtime_dir(self) -> Path:
        return self.storage.data_dir

    @property
    def db_path(self) -> Path:
        assert self.storage.db_path is not None
        return self.storage.db_path

    @property
    def media_cache_dir(self) -> Path:
        assert self.storage.media_cache_dir is not None
        return self.storage.media_cache_dir

    @property
    def emoji_dir(self) -> Path:
        assert self.storage.emoji_dir is not None
        return self.storage.emoji_dir

    @property
    def bot_qq(self) -> str:
        return self.bot.bot_qq

    @property
    def owner_qq(self) -> str:
        return self.bot.owner_qq

    @property
    def nickname(self) -> str:
        return self.bot.nickname

    @property
    def alias_names(self) -> list[str]:
        return self.bot.alias_names

    @property
    def allowed_group_ids(self) -> list[str]:
        return self.bot.allowed_group_ids

    @property
    def allowed_private_user_ids(self) -> list[str]:
        return self.bot.allowed_private_user_ids

    @property
    def group_peer_bots(self) -> list[PeerBotInfo]:
        return self.bot.peer_bots

    @property
    def persona_core(self) -> str:
        return self.bot.persona_core

    @property
    def outbound_enabled(self) -> bool:
        return self.onebot.outbound_enabled

    @outbound_enabled.setter
    def outbound_enabled(self, value: bool) -> None:
        self.onebot.outbound_enabled = bool(value)

    @property
    def onebot_ws_url(self) -> str:
        return self.onebot.ws_url

    @property
    def onebot_http_url(self) -> str:
        return self.onebot.http_url

    @property
    def gui_host(self) -> str:
        return self.gui.host

    @property
    def gui_port(self) -> int:
        return self.gui.port

    @property
    def active_chat_provider(self) -> ChatProviderConfig:
        return self.chat

    @property
    def chat_provider_key(self) -> str:
        return (self.chat.name or "chat").strip().lower().replace(" ", "_")

    @property
    def chat_scheduler_key(self) -> str:
        return self.chat.scheduler_bucket_key(self.chat_provider_key)

    @property
    def embedding_scheduler_key(self) -> str:
        return self.embedding.scheduler_bucket_key("embedding")

    @property
    def image_gen_scheduler_key(self) -> str:
        return self.image_gen.scheduler_bucket_key("image_gen")

    @property
    def effective_max_concurrency(self) -> int | None:
        if self.onebot.outbound_enabled:
            return self.chat.max_concurrency
        if self.chat.shadow_max_concurrency is not None:
            return self.chat.shadow_max_concurrency
        if self.chat.max_concurrency is not None:
            return min(1, self.chat.max_concurrency)
        return None

    @property
    def main_reasoning_effort(self) -> ReasoningEffort:
        return self.chat.main_reasoning_effort

    @property
    def subagent_reasoning_effort(self) -> ReasoningEffort:
        return self.chat.subagent_reasoning_effort

    @property
    def utility_reasoning_effort(self) -> ReasoningEffort:
        return self.chat.utility_reasoning_effort

    @property
    def max_tokens_main(self) -> int:
        return self.chat.max_tokens_main

    @property
    def max_tokens_subagent(self) -> int:
        return self.chat.max_tokens_subagent

    @property
    def max_tokens_utility(self) -> int:
        return self.chat.max_tokens_utility

    @property
    def llm_first_chunk_timeout_s(self) -> float:
        return self.chat.first_chunk_timeout_s

    @property
    def llm_high_effort_first_chunk_timeout_s(self) -> float:
        return self.chat.high_effort_first_chunk_timeout_s

    @property
    def llm_total_timeout_s(self) -> float:
        return self.chat.total_timeout_s

    @property
    def compaction_trigger_tokens(self) -> int:
        return self.engine.compaction_trigger_tokens

    @property
    def compaction_keep_tokens(self) -> int:
        return self.engine.compaction_keep_tokens

    @property
    def max_tool_rounds(self) -> int:
        return self.engine.max_tool_rounds

    @property
    def recent_image_turns_keep(self) -> int:
        return self.engine.recent_image_turns_keep

    @property
    def plain_text_fallback(self) -> Literal["off", "private", "all"]:
        return self.engine.plain_text_fallback

    @property
    def conversation_cues_enabled(self) -> bool:
        return self.engine.conversation_cues_enabled

    @property
    def group_talk_value(self) -> float:
        return self.engine.group_talk_value

    @property
    def group_image_auto_analyze(self) -> bool:
        return self.engine.group_image_auto_analyze

    @property
    def group_chat_paused(self) -> bool:
        return self.engine.group_chat_paused

    @group_chat_paused.setter
    def group_chat_paused(self, value: bool) -> None:
        self.engine.group_chat_paused = bool(value)

    @property
    def debounce_group_seconds(self) -> float:
        return self.engine.debounce_group_seconds

    @property
    def debounce_private_seconds(self) -> float:
        return self.engine.debounce_private_seconds

    @property
    def debounce_bare_image_seconds(self) -> float:
        return self.engine.debounce_bare_image_seconds

    @property
    def debounce_at_bot_seconds(self) -> float:
        return self.engine.debounce_at_bot_seconds

    @property
    def debounce_max_batch_seconds(self) -> float:
        return self.engine.debounce_max_batch_seconds

    @property
    def stale_message_cutoff_seconds(self) -> float:
        return self.engine.stale_message_cutoff_seconds

    @property
    def ambient_rate_window_seconds(self) -> float:
        return self.engine.ambient_rate_window_seconds

    @property
    def ambient_rate_max_turns(self) -> int:
        return self.engine.ambient_rate_max_turns

    @property
    def ambient_post_reply_cooldown_s(self) -> float:
        return self.engine.ambient_post_reply_cooldown_s

    @property
    def telemetry_enabled(self) -> bool:
        return self.engine.telemetry_enabled

    @property
    def telemetry_retention_days(self) -> int:
        return self.engine.telemetry_retention_days

    @property
    def telemetry_max_rows(self) -> int:
        return self.engine.telemetry_max_rows

    @property
    def bubble_delay_min_s(self) -> float:
        return self.engine.bubble_delay_min_s

    @property
    def bubble_delay_max_s(self) -> float:
        return self.engine.bubble_delay_max_s

    @property
    def sleep_time_idle_seconds(self) -> float:
        return self.engine.sleep_time_idle_seconds

    @property
    def long_reply_forward_enabled(self) -> bool:
        return self.engine.long_reply_forward_enabled

    @property
    def long_reply_forward_on_code_or_table(self) -> bool:
        return self.engine.long_reply_forward_on_code_or_table

    @property
    def long_reply_forward_char_threshold(self) -> int:
        return self.engine.long_reply_forward_char_threshold

    @property
    def long_reply_forward_bubble_threshold(self) -> int:
        return self.engine.long_reply_forward_bubble_threshold

    @property
    def long_reply_forward_line_threshold(self) -> int:
        return self.engine.long_reply_forward_line_threshold

    @property
    def long_reply_forward_node_max_chars(self) -> int:
        return self.engine.long_reply_forward_node_max_chars

    @property
    def update_check_enabled(self) -> bool:
        return self.engine.update_check_enabled

    @property
    def update_check_interval_hours(self) -> float:
        return self.engine.update_check_interval_hours

    @property
    def update_check_repo(self) -> str:
        return self.engine.update_check_repo

    def get_onebot_token(self) -> str:
        return self.onebot.get_access_token()

    def is_allowed_private_user(self, user_id: str) -> bool:
        uid = str(user_id or "").strip()
        if not uid:
            return False
        if self.bot.owner_qq and uid == self.bot.owner_qq:
            return True
        return uid in set(self.bot.allowed_private_user_ids)

    def peer_bot_ids_for_group(self, group_id: str) -> set[str]:
        gid = str(group_id).strip()
        return {pb.qq for pb in self.bot.peer_bots if pb.group_id == gid}

    def all_peer_bot_ids(self) -> set[str]:
        return {pb.qq for pb in self.bot.peer_bots}

    def is_peer_bot(self, user_id: str, group_id: str | None = None) -> bool:
        uid = str(user_id).strip()
        if not uid:
            return False
        if group_id is not None:
            return uid in self.peer_bot_ids_for_group(group_id)
        return uid in self.all_peer_bot_ids()

    def ensure_runtime_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.media_cache_dir.mkdir(parents=True, exist_ok=True)
        self.emoji_dir.mkdir(parents=True, exist_ok=True)

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a fully secret-redacted configuration dict safe for logs and GUI `/api/config`."""
        return {
            "bot": {
                "bot_qq": self.bot.bot_qq,
                "owner_qq": self.bot.owner_qq,
                "nickname": self.bot.nickname,
                "alias_names": list(self.bot.alias_names),
                "allowed_group_ids": list(self.bot.allowed_group_ids),
                "allowed_private_user_ids": list(self.bot.allowed_private_user_ids),
                "peer_bots": [pb.model_dump() for pb in self.bot.peer_bots],
                "persona_core": self.bot.persona_core,
            },
            "onebot": self.onebot.to_safe_dict(),
            "storage": {
                "data_dir": str(self.storage.data_dir),
                "db_path": str(self.db_path),
                "media_cache_dir": str(self.media_cache_dir),
                "emoji_dir": str(self.emoji_dir),
            },
            "gui": {
                "host": self.gui.host,
                "port": self.gui.port,
            },
            "providers": {
                "chat": self.chat.to_safe_dict(),
                "embedding": self.embedding.to_safe_dict(),
                "image_gen": self.image_gen.to_safe_dict(),
                "tts": self.tts.to_safe_dict(),
                "asr": self.asr.to_safe_dict(),
            },
            "web_search": self.web_search.to_safe_dict(),
            "engine": self.engine.model_dump(),
            "scheduler": self.scheduler.to_safe_dict(),
            "effective_max_concurrency": self.effective_max_concurrency,
        }

    @classmethod
    def load(
        cls,
        config_path: str | Path | None = None,
        *,
        outbound_enabled: bool | None = None,
        env_file: str | Path | None = None,
        **overrides: Any,
    ) -> HarnessConfig:
        """Load standalone configuration from TOML + `.env` + `os.environ`.

        Resolution order for config file:
        1. Explicit ``config_path`` argument (if provided; raises FileNotFoundError if missing)
        2. ``FISH_HARNESS_CONFIG`` environment variable (if set)
        3. ``./config.toml`` in the current working directory (if it exists)
        4. Pure built-in defaults (shadow mode, safe placeholders)

        Environment variables overlay blank credentials cleanly:
        - ``DEEPSEEK_API_KEY`` / ``OPENAI_API_KEY`` -> ``chat.api_key``
        - ``EMBEDDING_API_KEY`` -> ``embedding.api_key``
        - ``ONEBOT_ACCESS_TOKEN`` -> ``onebot.access_token``
        - ``IMAGE_GEN_API_KEY`` -> ``image_gen.api_key``
        - ``TTS_API_KEY`` -> ``tts.api_key``
        - ``ASR_API_KEY`` -> ``asr.api_key``
        - ``TAVILY_API_KEY`` -> ``web_search.tavily_api_key``
        - ``EXA_API_KEY`` -> ``web_search.exa_api_key``
        - ``SEARXNG_URL`` -> ``web_search.searxng_url``
        """
        resolved_cfg_path: Path | None = None
        if config_path is not None:
            resolved_cfg_path = Path(config_path)
            if not resolved_cfg_path.is_file():
                raise FileNotFoundError(f"Configuration file not found: {resolved_cfg_path}")
        else:
            env_cfg = os.environ.get("FISH_HARNESS_CONFIG", "").strip()
            if env_cfg:
                cand = Path(env_cfg)
                if cand.is_file():
                    resolved_cfg_path = cand
            else:
                local_cand = Path.cwd() / "config.toml"
                if local_cand.is_file():
                    resolved_cfg_path = local_cand

        dotenv_values: dict[str, str] = {}
        if env_file is not None:
            dotenv_values.update(_parse_dotenv_file(Path(env_file)))
        else:
            if resolved_cfg_path is not None:
                dotenv_values.update(_parse_dotenv_file(resolved_cfg_path.parent / ".env"))
            cwd_env = Path.cwd() / ".env"
            if resolved_cfg_path is None or cwd_env.resolve() != (resolved_cfg_path.parent / ".env").resolve():
                for k, v in _parse_dotenv_file(cwd_env).items():
                    dotenv_values.setdefault(k, v)

        raw_data = _read_toml_if_exists(resolved_cfg_path) if resolved_cfg_path is not None else {}

        # Deep-copy nested dicts so we can safely overlay env vars without mutating parsed raw tables
        data: dict[str, Any] = {}
        for k, v in raw_data.items():
            data[k] = dict(v) if isinstance(v, dict) else v

        chat_tbl = dict(data.get("chat") or {})
        if not str(chat_tbl.get("api_key") or "").strip():
            chat_key = _env_lookup("DEEPSEEK_API_KEY", dotenv_values) or _env_lookup("OPENAI_API_KEY", dotenv_values)
            if chat_key:
                chat_tbl["api_key"] = chat_key
        if "first_chunk_timeout_s" not in chat_tbl and "timeout_s" in chat_tbl:
            try:
                ep_timeout = float(chat_tbl["timeout_s"])
            except (TypeError, ValueError):
                ep_timeout = 0.0
            if ep_timeout > 0:
                chat_tbl["first_chunk_timeout_s"] = max(45.0, ep_timeout)
        data["chat"] = chat_tbl

        emb_tbl = dict(data.get("embedding") or {})
        if not str(emb_tbl.get("api_key") or "").strip():
            emb_key = _env_lookup("EMBEDDING_API_KEY", dotenv_values)
            if emb_key:
                emb_tbl["api_key"] = emb_key
                emb_tbl.setdefault("enabled", True)
        data["embedding"] = emb_tbl

        img_tbl = dict(data.get("image_gen") or {})
        if not str(img_tbl.get("api_key") or "").strip():
            img_key = _env_lookup("IMAGE_GEN_API_KEY", dotenv_values)
            if img_key:
                img_tbl["api_key"] = img_key
        data["image_gen"] = img_tbl

        tts_tbl = dict(data.get("tts") or {})
        if not str(tts_tbl.get("api_key") or "").strip():
            tts_key = _env_lookup("TTS_API_KEY", dotenv_values)
            if tts_key:
                tts_tbl["api_key"] = tts_key
        data["tts"] = tts_tbl

        asr_tbl = dict(data.get("asr") or {})
        if not str(asr_tbl.get("api_key") or "").strip():
            asr_key = _env_lookup("ASR_API_KEY", dotenv_values)
            if asr_key:
                asr_tbl["api_key"] = asr_key
        data["asr"] = asr_tbl

        ob_tbl = dict(data.get("onebot") or {})
        if not str(ob_tbl.get("access_token") or "").strip():
            ob_tok = _env_lookup("ONEBOT_ACCESS_TOKEN", dotenv_values)
            if ob_tok:
                ob_tbl["access_token"] = ob_tok
        if outbound_enabled is not None:
            ob_tbl["outbound_enabled"] = bool(outbound_enabled)
        data["onebot"] = ob_tbl

        ws_tbl = dict(data.get("web_search") or {})
        if not str(ws_tbl.get("tavily_api_key") or "").strip():
            tavily_key = _env_lookup("TAVILY_API_KEY", dotenv_values)
            if tavily_key:
                ws_tbl["tavily_api_key"] = tavily_key
        if not str(ws_tbl.get("exa_api_key") or "").strip():
            exa_key = _env_lookup("EXA_API_KEY", dotenv_values)
            if exa_key:
                ws_tbl["exa_api_key"] = exa_key
        if not str(ws_tbl.get("searxng_url") or "").strip():
            searxng_url = _env_lookup("SEARXNG_URL", dotenv_values)
            if searxng_url:
                ws_tbl["searxng_url"] = searxng_url
        data["web_search"] = ws_tbl

        # Resolve relative storage.data_dir relative to config file parent when a config file was loaded
        storage_tbl = dict(data.get("storage") or {})
        if resolved_cfg_path is not None and "data_dir" in storage_tbl:
            raw_dd = Path(str(storage_tbl["data_dir"]))
            if not raw_dd.is_absolute():
                storage_tbl["data_dir"] = str((resolved_cfg_path.parent / raw_dd).resolve())
        if storage_tbl:
            data["storage"] = storage_tbl

        sched_tbl = dict(data.get("scheduler") or {})
        if sched_tbl:
            data["scheduler"] = sched_tbl

        cfg = cls.model_validate(data)
        if overrides:
            cfg = cfg.with_overrides(**overrides)
        if resolved_cfg_path:
            cfg._source_path = resolved_cfg_path.resolve()
        return cfg

    @staticmethod
    def render_starter_toml() -> str:
        """Return a clean, annotated starter `config.toml` compatible with `HarnessConfig.load`."""
        return """# FishHarness Configuration
# Secrets can be placed in a sibling `.env` file or environment variables:
#   DEEPSEEK_API_KEY, OPENAI_API_KEY, EMBEDDING_API_KEY, ONEBOT_ACCESS_TOKEN,
#   IMAGE_GEN_API_KEY, TTS_API_KEY, ASR_API_KEY, TAVILY_API_KEY, EXA_API_KEY, SEARXNG_URL

[bot]
bot_qq = "100001"
owner_qq = "200001"
nickname = "FishBot"
alias_names = ["FishBot"]
allowed_group_ids = ["300001"]
allowed_private_user_ids = []
persona_core = "你叫FishBot，是一位友好、好奇、自然随和的AI聊天伙伴。你喜欢和大家轻松讨论技术、日常趣事、游戏、音乐和美食；聊天风格简洁自然、真诚有主见，会认真倾听并给出清晰有用的回答，不使用冗长的AI套话。"

# Optional: register confirmed peer bots in shared groups so FishHarness never talks to them.
# [[bot.peer_bots]]
# group_id = "300001"
# qq = "400001"
# nickname = "PeerBot"

[onebot]
ws_url = "ws://127.0.0.1:3001"
http_url = "http://127.0.0.1:3000"
# access_token = ""  # Recommended: set ONEBOT_ACCESS_TOKEN in .env
outbound_enabled = false  # Shadow Mode by default; switch to true or use `--live` when ready
action_timeout_s = 20.0
reconnect_delay_s = 3.0
heartbeat_interval_s = 30.0

[storage]
data_dir = "./data"

[gui]
host = "127.0.0.1"
port = 18002

[chat]
name = "DeepSeek"
base_url = "https://api.deepseek.com/v1"
# api_key = ""  # Recommended: set DEEPSEEK_API_KEY or OPENAI_API_KEY in .env
model = "deepseek-chat"
timeout_s = 240.0
# Optional client-side concurrency limit:
#   0 or omitted = unlimited (recommended for official APIs / OpenRouter / vLLM)
#   positive integer N (e.g. 3) = cap in-flight requests for concurrency-capped plans/relays;
#   endpoints sharing the same origin + api_key (Chat/Embedding/ImageGen) automatically share one pool
max_concurrency = 0
# Optional shadow-mode concurrency override:
#   0 or omitted = follows max_concurrency (unlimited if uncapped, or 1-slot safe default when max_concurrency > 0);
#   set to 1 explicitly if sharing a concurrency-capped account with another running bot
shadow_max_concurrency = 0
direct_no_proxy = false
no_proxy_hosts = []
send_reasoning_effort = true
main_reasoning_effort = "low"
subagent_reasoning_effort = "high"
utility_reasoning_effort = "none"
max_tokens_main = 4096
max_tokens_subagent = 8192
max_tokens_utility = 4096
first_chunk_timeout_s = 240.0
high_effort_first_chunk_timeout_s = 300.0
total_timeout_s = 360.0

[chat.effort_map]
off = "none"
none = "none"
minimal = "low"
low = "low"
medium = "high"
high = "high"
xhigh = "max"
max = "max"

[embedding]
enabled = false  # When false or no key is set, memory gracefully falls back to SQLite FTS5-only
name = "Embedding"
base_url = "https://api.openai.com/v1"
# api_key = ""  # Recommended: set EMBEDDING_API_KEY in .env
model = "text-embedding-3-small"
dimension = 1536
batch_size = 16
timeout_s = 60.0

[image_gen]
enabled = false
name = "ImageGen"
base_url = "https://api.openai.com/v1"
endpoint_path = "/images/generations"
# api_key = ""  # Recommended: set IMAGE_GEN_API_KEY in .env
model = "gpt-image-1"
size = "1024x1024"
# response_format = ""  # Optional (e.g. "url" or "b64_json") for providers that require it
max_prompt_chars = 1000
timeout_s = 90.0
allow_group_humans = false

[tts]
enabled = false
provider = "openai"  # "openai" | "mimo"
name = "TTS"
base_url = "https://api.openai.com/v1"
# api_key = ""  # Recommended: set TTS_API_KEY in .env
model = "gpt-4o-mini-tts"
voice = "alloy"
style = ""
timeout_s = 30.0

[asr]
enabled = false
name = "ASR"
base_url = "https://api.openai.com/v1"
# api_key = ""  # Recommended: set ASR_API_KEY in .env
model = "whisper-1"
allowed_models = []
timeout_s = 20.0

[web_search]
enabled = true
provider = "auto"  # "auto" | "edge" | "tavily" | "exa" | "searxng" | "yahoo" | "so360" | "duckduckgo"
# tavily_api_key = ""  # Set TAVILY_API_KEY in .env
# exa_api_key = ""     # Set EXA_API_KEY in .env
searxng_url = ""       # Or set SEARXNG_URL in .env
proxy = ""
timeout_s = 15.0
max_per_host = 2
browser_enabled = false
browser_executable = ""
browser_idle_shutdown_s = 180.0
browser_max_tabs = 2

[engine]
compaction_trigger_tokens = 48000
compaction_keep_tokens = 16000
max_tool_rounds = 8
recent_image_turns_keep = 6
plain_text_fallback = "private"  # "off" | "private" | "all" (includes groups)
conversation_cues_enabled = true  # Session-local, optional callbacks. Never schedules a new turn.
group_talk_value = 0.7
group_image_auto_analyze = true
group_chat_paused = false
debounce_group_seconds = 1.2
debounce_private_seconds = 1.8
debounce_bare_image_seconds = 3.5
debounce_at_bot_seconds = 0.8
debounce_max_batch_seconds = 7.0
stale_message_cutoff_seconds = 60.0
ambient_rate_window_seconds = 60.0
ambient_rate_max_turns = 6
ambient_post_reply_cooldown_s = 12.0
telemetry_enabled = true
telemetry_retention_days = 30
telemetry_max_rows = 200000
bubble_delay_min_s = 0.6
bubble_delay_max_s = 2.2
sleep_time_idle_seconds = 300.0
long_reply_forward_enabled = true
long_reply_forward_on_code_or_table = true
long_reply_forward_char_threshold = 360
long_reply_forward_bubble_threshold = 5
long_reply_forward_line_threshold = 10
long_reply_forward_node_max_chars = 500
# Non-intrusive GitHub Releases update check (pull-only, zero telemetry, never sends QQ messages)
update_check_enabled = true
update_check_interval_hours = 12.0
update_check_repo = "bianwuqiong/fish-harness"

[scheduler]
# Persistent single-brain scheduled tasks & proactive reminders (fail-closed by default).
# Scope ACL flags: by default only the configured owner's private chat can manage reminders.
enabled = true
timezone_offset_hours = 8.0
allow_owner_private = true
allow_owner_group = false
allow_human_private = false
allow_human_group = false
# Optional extra QQ allowlist (empty = allow any user permitted by the 4 scope flags above;
# non-empty = further restrict scheduled task creation/management to these exact QQ IDs).
allowed_user_ids = []
max_active_tasks_per_session = 20
max_active_tasks_total = 100
min_delay_seconds = 10.0
max_horizon_days = 365
poll_interval_seconds = 5.0
misfire_grace_seconds = 3600.0
fallback_on_llm_error = true
"""

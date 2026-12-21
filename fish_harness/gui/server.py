"""FastAPI Local Web GUI server for FishHarness (default 127.0.0.1:18002).

Provides real-time SSE trace streaming, shadow/live outbound kill-switch,
provider concurrency telemetry, memory & profile inspection/editing,
emoji gallery management, interactive dry-run chat sandbox, sanitized
configuration inspection, and static voluntary project support assets.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from fish_harness import __version__ as FISH_HARNESS_VERSION
from fish_harness.config import HarnessConfig
from fish_harness.diagnostics import (
    DiagnosticsReport,
    HarnessDiagnosticsAnalyzer,
    mine_regression_cases,
)
from fish_harness.replay import ReplayDataset
from fish_harness.store.scheduler import (
    ScheduledTaskStore,
    check_scheduler_permission,
    parse_schedule_spec,
)
from fish_harness.store.telemetry import TelemetryStore
from fish_harness.types import (
    InboundEvent,
    MediaAttachment,
    QuoteInfo,
    ScheduledTask,
    SenderRole,
    SessionKey,
    TurnTrace,
)
from fish_harness.update_checker import UpdateChecker, UpdateStatus


class UTF8JSONResponse(JSONResponse):
    """JSONResponse with explicit UTF-8 charset for Windows and strict HTTP clients."""

    media_type = "application/json; charset=utf-8"

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML_PATH = STATIC_DIR / "index.html"
SUPPORT_ASSETS_DIR = STATIC_DIR / "support"
ALLOWED_SUPPORT_ASSETS = frozenset({"alipay.jpg", "wechat-pay.png"})
LOCAL_TZ = timezone(timedelta(hours=8))

_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "apikey",
    "secret",
    "token",
    "password",
    "passwd",
    "authorization",
    "credential",
    "private_key",
    "access_key",
    "cookie",
)
_SAFE_BOOLEAN_KEY_PREFIXES = ("has_", "is_", "use_", "enable_", "require_")
_SAFE_TOKEN_METRIC_KEYS = frozenset(
    {
        "tokens",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "total_tokens",
        "max_tokens",
        "token_estimate",
    }
)


def collect_config_secrets(config: HarnessConfig | None) -> list[str]:
    """Collect non-empty secret strings from HarnessConfig for output scrubbing."""
    if config is None:
        return []
    candidates = [
        config.get_onebot_token(),
        config.chat.get_api_key(),
        config.embedding.get_api_key(),
        config.image_gen.get_api_key(),
        config.tts.get_api_key(),
        config.asr.get_api_key(),
        config.web_search.get_tavily_api_key(),
        config.web_search.get_exa_api_key(),
    ]
    unique = {s.strip() for s in candidates if isinstance(s, str) and len(s.strip()) >= 6}
    return sorted(unique, key=len, reverse=True)


def _is_sensitive_key(key: str) -> bool:
    low = key.lower().strip()
    if any(low.startswith(prefix) for prefix in _SAFE_BOOLEAN_KEY_PREFIXES):
        return False
    if low in _SAFE_TOKEN_METRIC_KEYS:
        return False
    if low.endswith("_tokens") or low.startswith("max_tokens") or low.startswith("compaction_"):
        return False
    return any(tok in low for tok in _SENSITIVE_KEY_TOKENS)


def sanitize_secrets(obj: Any, *, secret_values: list[str] | None = None) -> Any:
    """Recursively redact sensitive keys and scrub any known raw secret strings."""
    secrets = secret_values or []
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                cleaned[key_str] = "***REDACTED***" if v else ""
            else:
                cleaned[key_str] = sanitize_secrets(v, secret_values=secrets)
        return cleaned
    if isinstance(obj, (list, tuple)):
        return [sanitize_secrets(item, secret_values=secrets) for item in obj]
    if isinstance(obj, str):
        text = obj
        for secret in secrets:
            if secret in text:
                text = text.replace(secret, "***REDACTED***")
        return text
    return obj


def _to_iso(ts: Any) -> str | None:
    if ts is None or ts == "" or ts == 0:
        return None
    if isinstance(ts, str):
        return ts
    try:
        val = float(ts)
        if val <= 0:
            return None
        return datetime.fromtimestamp(val, tz=LOCAL_TZ).isoformat(timespec="seconds")
    except Exception:
        return str(ts)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return round(ordered[idx], 2)


class TraceEventBus:
    """In-process async fan-out bus pushing live TurnTrace and status updates to SSE clients."""

    def __init__(self, *, history_size: int = 120, subscriber_queue_size: int = 64) -> None:
        self._history: deque[dict[str, Any]] = deque(maxlen=max(10, history_size))
        self._subscribers: set[asyncio.Queue[tuple[str, dict[str, Any]]]] = set()
        self._queue_size = max(8, subscriber_queue_size)

    def recent_traces(self, *, session_key: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._history)
        if session_key:
            items = [x for x in items if str(x.get("session_key", "")) == session_key]
        return items[: max(1, min(500, int(limit)))]

    def publish_trace(
        self,
        trace: TurnTrace | dict[str, Any],
        *,
        secret_values: list[str] | None = None,
    ) -> dict[str, Any]:
        serialized = serialize_trace(trace, secret_values=secret_values)
        tid = serialized.get("trace_id")
        if tid:
            kept = [item for item in self._history if item.get("trace_id") != tid]
            maxlen = self._history.maxlen
            merged = [serialized, *kept]
            if maxlen is not None:
                merged = merged[:maxlen]
            self._history = deque(merged, maxlen=maxlen)
        else:
            self._history.appendleft(serialized)
        self._broadcast("trace", serialized)
        return serialized

    def publish_status(self, payload: dict[str, Any]) -> None:
        self._broadcast("status", payload)

    def _broadcast(self, event_name: str, payload: dict[str, Any]) -> None:
        dead: list[asyncio.Queue[tuple[str, dict[str, Any]]]] = []
        for q in list(self._subscribers):
            try:
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                q.put_nowait((event_name, payload))
            except Exception:
                dead.append(q)
        for q in dead:
            self._subscribers.discard(q)

    def subscribe(self) -> asyncio.Queue[tuple[str, dict[str, Any]]]:
        q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[tuple[str, dict[str, Any]]]) -> None:
        self._subscribers.discard(q)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


def serialize_trace(
    trace: TurnTrace | dict[str, Any],
    *,
    secret_values: list[str] | None = None,
) -> dict[str, Any]:
    """Normalize a TurnTrace or dict into the GUI JSON schema with secret scrubbing."""
    if hasattr(trace, "model_dump"):
        raw = trace.model_dump()
    elif isinstance(trace, dict):
        raw = dict(trace)
    else:
        raw = {"error": f"Unsupported trace object: {type(trace).__name__}"}

    prompt_tokens = int(raw.get("prompt_tokens") or 0)
    cached_tokens = int(raw.get("cached_tokens") or 0)
    kv_rate = round(min(1.0, max(0.0, cached_tokens / prompt_tokens)), 4) if prompt_tokens > 0 else 0.0

    bubbles_emitted = raw.get("bubbles_emitted")
    if not isinstance(bubbles_emitted, list):
        bubbles_emitted = []

    raw_delivered = raw.get("bubbles_delivered")
    if isinstance(raw_delivered, list):
        delivered_count = sum(
            1 for item in raw_delivered if isinstance(item, dict) and item.get("status") == "sent"
        )
        delivery_receipts = raw_delivered
    else:
        delivered_count = int(raw_delivered or 0)
        delivery_receipts = []

    raw_inbound = raw.get("inbound_messages") or raw.get("inbound_summary") or []
    inbound_messages: list[dict[str, Any]] = []
    if isinstance(raw_inbound, list):
        for m in raw_inbound:
            if not isinstance(m, dict):
                continue
            item = dict(m)
            att = item.get("attachments")
            if isinstance(att, int):
                item["attachment_count"] = att
                item["attachments"] = []
            elif isinstance(att, list):
                item["attachment_count"] = len(att)
            else:
                item["attachment_count"] = 0
                item["attachments"] = []
            inbound_messages.append(item)

    raw_tools = raw.get("tool_calls_log") or []
    tool_calls_log: list[dict[str, Any]] = []
    if isinstance(raw_tools, list):
        for tc in raw_tools:
            if not isinstance(tc, dict):
                continue
            item = dict(tc)
            if "output" not in item and "output_preview" in item:
                item["output"] = item["output_preview"]
            tool_calls_log.append(item)

    started_raw = raw.get("started_at")
    ended_raw = raw.get("ended_at")
    started_ts = (
        float(started_raw)
        if isinstance(started_raw, (int, float))
        else float(raw.get("started_at_ts") or 0.0)
    )
    ended_ts = (
        float(ended_raw)
        if isinstance(ended_raw, (int, float))
        else float(raw.get("ended_at_ts") or 0.0)
    )
    normalized = {
        "trace_id": str(raw.get("trace_id") or ""),
        "session_key": str(raw.get("session_key") or ""),
        "started_at": _to_iso(started_raw),
        "ended_at": _to_iso(ended_raw),
        "started_at_ts": started_ts,
        "ended_at_ts": ended_ts,
        "trigger_reason": str(raw.get("trigger_reason") or ""),
        "inbound_msg_ids": list(raw.get("inbound_msg_ids") or []),
        "inbound_messages": inbound_messages,
        "model": str(raw.get("model") or ""),
        "effort": str(raw.get("effort") or ""),
        "rounds": int(raw.get("rounds") or 0),
        "llm_calls": int(raw.get("llm_calls") or 0),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "kv_cache_hit_rate": kv_rate,
        "completion_tokens": int(raw.get("completion_tokens") or 0),
        "reasoning_tokens": int(raw.get("reasoning_tokens") or 0),
        "ttft_ms": round(float(raw.get("ttft_ms") or 0.0), 2),
        "total_ms": round(float(raw.get("total_ms") or 0.0), 2),
        "reasoning_steps": list(raw.get("reasoning_steps") or []),
        "tool_calls_log": tool_calls_log,
        "action_taken": str(raw.get("action_taken") or ""),
        "preemption_reason": str(raw.get("preemption_reason") or ""),
        "fallback_block_reason": raw.get("fallback_block_reason"),
        "conversation_cue_count": int(raw.get("conversation_cue_count") or 0),
        "bubbles_emitted": bubbles_emitted,
        "bubbles_delivered": delivered_count,
        "delivery_receipts": delivery_receipts,
        "shadow_mode": bool(raw.get("shadow_mode", True)),
        "error": raw.get("error"),
    }
    return sanitize_secrets(normalized, secret_values=secret_values)


class HarnessRuntimeProtocol(Protocol):
    """Duck-typed runtime surface consumed by the FastAPI GUI server."""

    config: HarnessConfig


class PinnedFactCreateRequest(BaseModel):
    scope_key: str = Field(default="global")
    key: str = Field(default="")
    content: str = Field(min_length=1)


class EmojiToggleRequest(BaseModel):
    action: str = Field(description="register | unregister | ban | unban")


class OutboundControlRequest(BaseModel):
    outbound_enabled: bool
    confirm: bool = False


class SleepTimeRunRequest(BaseModel):
    session_key: str | None = None


class ExportRegressionsRequest(BaseModel):
    hours: float = Field(default=168.0, ge=0.05, le=2160.0)
    limit: int = Field(default=30, ge=1, le=200)
    redact: bool = Field(default=True)
    session_key: str | None = None
    categories: list[str] | None = None


class UpdateDismissRequest(BaseModel):
    version: str = Field(default="")


class ScheduledTaskCreateRequest(BaseModel):
    session_key: str
    title: str = Field(default="")
    reminder_text: str = Field(min_length=1)
    schedule_kind: str = Field(default="once")
    trigger_at: str | None = None
    delay_seconds: float | None = None
    weekdays: list[int] | None = None
    interval_seconds: float | None = None
    mention_user_ids: list[str] = Field(default_factory=list)
    creator_user_id: str = Field(default="")
    creator_name: str = Field(default="")
    creator_role: SenderRole = Field(default="owner")
    max_fires: int | None = None
    dry_run_only: bool = Field(default=False)


class ScheduledTaskTriggerRequest(BaseModel):
    dry_run: bool | None = None


class SandboxSendRequest(BaseModel):
    chat_type: str = Field(default="private")
    chat_id: str = Field(default="")
    sender_role: SenderRole = Field(default="owner")
    sender_id: str = Field(default="")
    sender_name: str = Field(default="主人")
    text: str = Field(default="")
    mentions_bot: bool = Field(default=True)
    quote_text: str | None = None
    quote_sender_name: str | None = None
    image_b64: str | None = None
    image_mime: str | None = None
    reset_session: bool = False


def create_gui_app(
    runtime: Any,
    *,
    event_bus: TraceEventBus | None = None,
    telemetry: TelemetryStore | None = None,
    update_checker: UpdateChecker | None = None,
    sse_keepalive_sec: float = 15.0,
) -> FastAPI:
    """Create the FastAPI application bound to a FishHarness runtime instance."""

    app = FastAPI(
        title="FishHarness Local Web GUI",
        version=FISH_HARNESS_VERSION,
        docs_url=None,
        redoc_url=None,
        default_response_class=UTF8JSONResponse,
    )

    @app.middleware("http")
    async def _ensure_json_utf8_charset(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        ct = response.headers.get("content-type", "")
        if ct.lower().split(";", 1)[0].strip() == "application/json" and "charset=" not in ct.lower():
            response.headers["content-type"] = "application/json; charset=utf-8"
        return response

    bus = event_bus or getattr(runtime, "trace_bus", None) or TraceEventBus()
    app.state.runtime = runtime
    app.state.trace_bus = bus
    started_monotonic = getattr(runtime, "started_monotonic", None) or time.monotonic()
    started_epoch = getattr(runtime, "started_at", None) or time.time()

    def _cfg() -> HarnessConfig:
        cfg = getattr(runtime, "config", None)
        if cfg is None:
            return HarnessConfig()
        return cfg

    from fish_harness.gui.settings import register_settings
    register_settings(app, _cfg())

    def _secrets() -> list[str]:
        return collect_config_secrets(_cfg())

    def _db() -> Any:
        return getattr(runtime, "db", None)

    resolved_telemetry: TelemetryStore | None = telemetry or getattr(runtime, "telemetry", None)
    if resolved_telemetry is None and _db() is not None:
        cfg_obj = _cfg()
        eng_cfg = getattr(cfg_obj, "engine", None)
        resolved_telemetry = TelemetryStore(
            _db(),
            enabled=bool(getattr(eng_cfg, "telemetry_enabled", True)),
            retention_days=int(getattr(eng_cfg, "telemetry_retention_days", 30)),
            max_rows=int(getattr(eng_cfg, "telemetry_max_rows", 200_000)),
        )
    app.state.telemetry = resolved_telemetry

    def _telemetry() -> TelemetryStore | None:
        nonlocal resolved_telemetry
        if resolved_telemetry is not None:
            return resolved_telemetry
        rt_tel = getattr(runtime, "telemetry", None)
        if rt_tel is not None:
            resolved_telemetry = rt_tel
            app.state.telemetry = rt_tel
            return rt_tel
        db_obj = _db()
        if db_obj is not None:
            resolved_telemetry = TelemetryStore(db_obj)
            app.state.telemetry = resolved_telemetry
            return resolved_telemetry
        return None

    def _memory() -> Any:
        return getattr(runtime, "memory_engine", None) or getattr(runtime, "memory", None)

    def _emojis() -> Any:
        return getattr(runtime, "emoji_store", None)

    def _scheduler() -> Any:
        return getattr(runtime, "scheduler", None)

    def _sleep_daemon() -> Any:
        return getattr(runtime, "sleep_time_daemon", None) or getattr(runtime, "sleep_daemon", None)

    resolved_scheduled_store: ScheduledTaskStore | None = getattr(runtime, "scheduler_store", None)

    def _scheduled_store() -> ScheduledTaskStore | None:
        nonlocal resolved_scheduled_store
        if resolved_scheduled_store is not None:
            return resolved_scheduled_store
        rt_store = getattr(runtime, "scheduler_store", None)
        if rt_store is not None:
            resolved_scheduled_store = rt_store
            return rt_store
        db_obj = _db()
        if db_obj is not None:
            try:
                resolved_scheduled_store = ScheduledTaskStore(db_obj)
                return resolved_scheduled_store
            except Exception:
                return None
        return None

    def _scheduled_daemon() -> Any:
        return getattr(runtime, "scheduler_daemon", None)

    def _scheduler_acl_summary() -> dict[str, Any]:
        cfg = _cfg()
        scfg = getattr(cfg, "scheduler", None)
        if scfg is None:
            return {
                "enabled": False,
                "allow_owner_private": True,
                "allow_owner_group": False,
                "allow_human_private": False,
                "allow_human_group": False,
                "allowed_user_ids": [],
                "timezone_offset_hours": 8.0,
                "max_active_tasks_per_session": 20,
                "max_active_tasks_total": 100,
            }
        return {
            "enabled": bool(scfg.enabled),
            "allow_owner_private": bool(scfg.allow_owner_private),
            "allow_owner_group": bool(scfg.allow_owner_group),
            "allow_human_private": bool(scfg.allow_human_private),
            "allow_human_group": bool(scfg.allow_human_group),
            "allowed_user_ids": list(scfg.allowed_user_ids),
            "timezone_offset_hours": float(scfg.timezone_offset_hours),
            "max_active_tasks_per_session": int(scfg.max_active_tasks_per_session),
            "max_active_tasks_total": int(scfg.max_active_tasks_total),
        }

    def _serialize_scheduled_task(task: Any) -> dict[str, Any]:
        if isinstance(task, ScheduledTask) and hasattr(task, "to_api_dict"):
            raw = dict(task.to_api_dict())
        elif hasattr(task, "model_dump"):
            raw = dict(task.model_dump(mode="json"))
            sk = getattr(task, "session_key", "")
            raw["session_key"] = sk.canonical if isinstance(sk, SessionKey) else str(sk)
            due_fn = getattr(task, "due_at_local_str", None)
            raw["due_at_local"] = due_fn() if callable(due_fn) else (_to_iso(raw.get("due_at")) or "")
        elif isinstance(task, dict):
            raw = dict(task)
            if "due_at_local" not in raw:
                raw["due_at_local"] = _to_iso(raw.get("due_at")) or ""
        else:
            raw = {"task_id": str(task), "due_at_local": ""}
        raw["last_fired_at_iso"] = _to_iso(raw.get("last_fired_at"))
        raw["created_at_iso"] = _to_iso(raw.get("created_at"))
        raw["updated_at_iso"] = _to_iso(raw.get("updated_at"))
        return sanitize_secrets(raw, secret_values=_secrets())

    def _scheduled_tasks_status() -> dict[str, Any]:
        daemon = _scheduled_daemon()
        store = _scheduled_store()
        acl = _scheduler_acl_summary()
        stats: dict[str, Any] = {}
        if store is not None:
            try:
                stats = dict(store.stats())
            except Exception:
                stats = {}
        if daemon is not None and hasattr(daemon, "status") and callable(daemon.status):
            raw = dict(daemon.status())
            raw.setdefault("acl", acl)
            raw.setdefault("stats", stats)
            raw["next_due_at_iso"] = _to_iso(raw.get("next_due_at"))
            raw["last_tick_at_iso"] = _to_iso(raw.get("last_tick_at"))
            return sanitize_secrets(raw, secret_values=_secrets())
        return sanitize_secrets(
            {
                "enabled": bool(acl.get("enabled", False)),
                "running": False,
                "next_due_at": None,
                "next_due_at_iso": None,
                "last_tick_at": None,
                "last_tick_at_iso": None,
                "ticks_completed": 0,
                "fires_succeeded": 0,
                "fires_failed": 0,
                "fires_revoked": 0,
                "last_error": None,
                "stats": stats,
                "acl": acl,
            },
            secret_values=_secrets(),
        )

    resolved_update_checker: UpdateChecker | None = update_checker or getattr(runtime, "update_checker", None)
    app.state.update_checker = resolved_update_checker

    def _update_checker() -> Any:
        nonlocal resolved_update_checker
        if resolved_update_checker is not None:
            return resolved_update_checker
        rt_uc = getattr(runtime, "update_checker", None)
        if rt_uc is not None:
            resolved_update_checker = rt_uc
            app.state.update_checker = rt_uc
            return rt_uc
        return None

    def _update_summary() -> dict[str, Any] | None:
        checker = _update_checker()
        if checker is None:
            return None
        try:
            st = checker.get_status()
            if hasattr(st, "to_summary_dict"):
                return sanitize_secrets(st.to_summary_dict(), secret_values=_secrets())
            if isinstance(st, dict):
                return sanitize_secrets(st, secret_values=_secrets())
        except Exception:
            return None
        return None

    def _update_full_dict(status_obj: Any | None = None) -> dict[str, Any]:
        if status_obj is not None:
            raw = status_obj.to_api_dict() if hasattr(status_obj, "to_api_dict") else dict(status_obj)
            return sanitize_secrets(raw, secret_values=_secrets())
        checker = _update_checker()
        if checker is not None:
            st = checker.get_status()
            raw = st.to_api_dict() if hasattr(st, "to_api_dict") else dict(st)
            return sanitize_secrets(raw, secret_values=_secrets())
        cfg = _cfg()
        fallback = UpdateStatus(
            enabled=bool(cfg.update_check_enabled),
            repo=str(cfg.update_check_repo),
            current_version=FISH_HARNESS_VERSION,
        )
        return sanitize_secrets(fallback.to_api_dict(), secret_values=_secrets())

    def _onebot_status() -> dict[str, Any]:
        cfg = _cfg()
        fn = getattr(runtime, "get_onebot_status", None)
        if callable(fn):
            raw = fn()
            if isinstance(raw, dict):
                normalized = dict(raw)
                if "last_heartbeat_at" in normalized:
                    normalized["last_heartbeat_at"] = _to_iso(normalized.get("last_heartbeat_at"))
                return sanitize_secrets(normalized, secret_values=_secrets())

        transport = getattr(runtime, "onebot_transport", None)
        if transport is None:
            gateway = getattr(runtime, "onebot_gateway", None)
            transport = getattr(gateway, "transport", None) if gateway is not None else None

        enabled = bool(getattr(runtime, "onebot_enabled", transport is not None))
        if transport is None:
            return {
                "enabled": enabled,
                "connected": False,
                "login_verified": False,
                "verified_qq": "",
                "ws_url": cfg.onebot_ws_url,
                "last_heartbeat_at": None,
                "reconnect_count": 0,
                "wrong_account_locked": False,
                "lock_reason": "disabled" if not enabled else "not_initialized",
            }

        snap = transport.status_snapshot() if hasattr(transport, "status_snapshot") else {}
        lock_reason = str(snap.get("outbound_lock_reason") or getattr(transport, "outbound_lock_reason", ""))
        wrong_locked = bool(
            snap.get("outbound_locked", False)
            and ("mismatch" in lock_reason or "rejected" in lock_reason or "empty_user_id" in lock_reason)
        )
        hb_mon = getattr(transport, "heartbeat_monitor", None)
        hb_last = None
        if hb_mon is not None and getattr(hb_mon, "last_heartbeat_at", 0.0) > 0:
            age = max(0.0, time.monotonic() - float(hb_mon.last_heartbeat_at))
            hb_last = _to_iso(time.time() - age)

        return sanitize_secrets(
            {
                "enabled": enabled,
                "connected": bool(snap.get("connected", getattr(transport, "connected", False))),
                "login_verified": bool(snap.get("identity_verified", getattr(transport, "identity_verified", False))),
                "verified_qq": str(snap.get("verified_bot_qq") or ""),
                "ws_url": str(snap.get("ws_url") or cfg.onebot_ws_url),
                "last_heartbeat_at": hb_last,
                "reconnect_count": int(snap.get("reconnect_count") or 0),
                "wrong_account_locked": wrong_locked,
                "outbound_locked": bool(snap.get("outbound_locked", False)),
                "lock_reason": lock_reason,
            },
            secret_values=_secrets(),
        )

    def _scheduler_status() -> dict[str, Any]:
        cfg = _cfg()
        sched = _scheduler()
        if sched is None:
            eff_max = cfg.effective_max_concurrency
            return {
                "provider": cfg.chat.name or cfg.chat_provider_key,
                "max_concurrency": eff_max,
                "limit_enabled": eff_max is not None and eff_max > 0,
                "configured_max_concurrency": cfg.chat.max_concurrency,
                "active_fg": 0,
                "active_bg": 0,
                "queued_fg": 0,
                "queued_bg": 0,
                "total_429": 0,
                "total_requests": 0,
                "cooldown_remaining_s": 0.0,
            }
        snap = sched.snapshot()
        return {
            "provider": cfg.chat.name or snap.provider_key,
            "bucket": snap.provider_key,
            "max_concurrency": snap.max_concurrency,
            "limit_enabled": snap.limit_enabled,
            "configured_max_concurrency": cfg.chat.max_concurrency,
            "active_fg": snap.active_fg,
            "active_bg": snap.active_bg,
            "queued_fg": snap.queued_fg,
            "queued_bg": snap.queued_bg,
            "total_429": snap.total_429s,
            "total_requests": snap.total_requests,
            "cooldown_remaining_s": round(float(snap.cooldown_remaining_s), 2),
        }

    def _sleep_status() -> dict[str, Any]:
        cfg = _cfg()
        daemon = _sleep_daemon()
        if daemon is None:
            return {
                "running": False,
                "idle_threshold_sec": cfg.sleep_time_idle_seconds,
                "last_run_at": None,
                "last_result": None,
                "runs_completed": 0,
                "sessions_consolidated": 0,
                "compactions_created": 0,
                "last_error": None,
                "bg_tokens": {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0},
            }
        raw: dict[str, Any] = {}
        if hasattr(daemon, "status") and callable(daemon.status):
            maybe = daemon.status()
            if isinstance(maybe, dict):
                raw = maybe
        elif hasattr(daemon, "status_snapshot") and callable(daemon.status_snapshot):
            maybe = daemon.status_snapshot()
            if isinstance(maybe, dict):
                raw = maybe
        if raw:
            return sanitize_secrets(
                {
                    "running": bool(raw.get("running", False)),
                    "idle_threshold_sec": float(
                        raw.get("idle_threshold_sec", raw.get("idle_threshold_s", cfg.sleep_time_idle_seconds))
                    ),
                    "last_run_at": _to_iso(raw.get("last_run_at")),
                    "last_result": raw.get("last_result", getattr(runtime, "last_sleep_result", None)),
                    "runs_completed": int(raw.get("runs_completed", 0)),
                    "sessions_consolidated": int(raw.get("sessions_consolidated", 0)),
                    "compactions_created": int(raw.get("compactions_created", 0)),
                    "last_error": raw.get("last_error"),
                    "bg_tokens": raw.get("bg_tokens") or {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0},
                },
                secret_values=_secrets(),
            )
        return {
            "running": bool(getattr(daemon, "running", False)),
            "idle_threshold_sec": float(getattr(daemon, "idle_seconds", cfg.sleep_time_idle_seconds)),
            "last_run_at": _to_iso(getattr(daemon, "last_run_at", None)),
            "last_result": sanitize_secrets(
                getattr(daemon, "last_result", getattr(runtime, "last_sleep_result", None)),
                secret_values=_secrets(),
            ),
            "runs_completed": int(getattr(daemon, "runs_completed", 0)),
            "sessions_consolidated": 0,
            "compactions_created": 0,
            "last_error": None,
            "bg_tokens": getattr(daemon, "bg_tokens", None) or {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0},
        }

    def _counts() -> dict[str, int]:
        db = _db()
        pending_sched = 0
        sched_store = _scheduled_store()
        if sched_store is not None:
            try:
                pending_sched = int(sched_store.stats().get("pending", 0))
            except Exception:
                pending_sched = 0
        if db is None:
            return {
                "sessions": 0,
                "traces": len(bus.recent_traces(limit=500)),
                "pinned_facts": 0,
                "memory_entries": 0,
                "person_profiles": 0,
                "episodes": 0,
                "emojis_total": 0,
                "emojis_registered": 0,
                "emojis_banned": 0,
                "scheduled_tasks_pending": pending_sched,
            }
        c = db.get_counts()
        conn = db.connect()
        banned_row = conn.execute("SELECT COUNT(*) AS c FROM emoji_items WHERE is_banned = 1").fetchone()
        banned_cnt = int(banned_row["c"]) if banned_row else 0
        sessions = db.list_sessions(limit=500)
        return {
            "sessions": len(sessions),
            "traces": int(c.get("turn_traces", 0)),
            "pinned_facts": int(c.get("active_pinned_facts", c.get("pinned_facts", 0))),
            "memory_entries": int(c.get("active_memory_entries", c.get("memory_entries", 0))),
            "person_profiles": int(c.get("person_profiles", 0)),
            "episodes": int(c.get("episodes", 0)),
            "emojis_total": int(c.get("emoji_items", 0)),
            "emojis_registered": int(c.get("registered_emojis", 0)),
            "emojis_banned": banned_cnt,
            "scheduled_tasks_pending": pending_sched,
        }

    def _session_label(session_key: str) -> tuple[str, str, str]:
        cfg = _cfg()
        chat_type, chat_id = session_key.split(":", 1) if ":" in session_key else ("unknown", session_key)
        if chat_id.startswith("sandbox_"):
            return chat_type, chat_id, f"沙盒 · {chat_type} ({chat_id})"
        if chat_type == "private":
            if chat_id == cfg.owner_qq:
                return chat_type, chat_id, f"私聊 · 主人 ({chat_id})"
            return chat_type, chat_id, f"私聊 · {chat_id}"
        if chat_type == "group":
            return chat_type, chat_id, f"群聊 · {chat_id}"
        return chat_type, chat_id, session_key

    # ------------------------------------------------------------------
    # Pages, Support Assets & Health
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not INDEX_HTML_PATH.is_file():
            raise HTTPException(status_code=500, detail="Web GUI index.html not found")
        html = INDEX_HTML_PATH.read_text(encoding="utf-8")
        if getattr(app.state, "settings_enabled", False):
            html = html.replace('id="chat-edit" hidden', 'id="chat-edit"', 1)
        return HTMLResponse(html, headers={"Cache-Control": "no-store"})

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/support-assets/{filename}", include_in_schema=False)
    async def support_asset(filename: str) -> FileResponse:
        if filename not in ALLOWED_SUPPORT_ASSETS:
            raise HTTPException(status_code=404, detail="Support asset not found")
        target = (SUPPORT_ASSETS_DIR / filename).resolve()
        root = SUPPORT_ASSETS_DIR.resolve()
        if not target.is_relative_to(root) or not target.is_file():
            raise HTTPException(status_code=404, detail="Support asset not found")
        mime = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        return FileResponse(path=str(target), media_type=mime)

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        cfg = _cfg()
        return {
            "status": "ok",
            "service": "fish-harness",
            "uptime_seconds": round(max(0.0, time.monotonic() - started_monotonic), 2),
            "outbound_enabled": bool(cfg.outbound_enabled),
            "mode": "live" if cfg.outbound_enabled else "shadow",
        }

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        cfg = _cfg()
        return {
            "status": "ok",
            "uptime_seconds": round(max(0.0, time.monotonic() - started_monotonic), 2),
            "started_at": _to_iso(started_epoch),
            "bot_qq": cfg.bot_qq,
            "nickname": cfg.nickname,
            "owner_qq": cfg.owner_qq,
            "allowed_group_ids": list(cfg.allowed_group_ids),
            "peer_bots": [
                {"qq": pb.qq, "name": pb.nickname, "nickname": pb.nickname, "group_id": pb.group_id}
                for pb in cfg.group_peer_bots
            ],
            "chat_provider_name": cfg.chat.name or "Primary LLM",
            "chat_model": cfg.chat.model,
            "chat_max_concurrency": cfg.chat.max_concurrency,
            "gui_host": cfg.gui_host,
            "gui_port": cfg.gui_port,
            "mode": "live" if cfg.outbound_enabled else "shadow",
            "outbound_enabled": bool(cfg.outbound_enabled),
            "onebot": _onebot_status(),
            "scheduler": _scheduler_status(),
            "scheduled_tasks": _scheduled_tasks_status(),
            "counts": _counts(),
            "sleep_time": _sleep_status(),
            "version": FISH_HARNESS_VERSION,
            "update": _update_summary(),
        }

    # ------------------------------------------------------------------
    # Pull-Based GitHub Releases Update Checker (Non-Intrusive, Zero QQ)
    # ------------------------------------------------------------------

    @app.get("/api/update")
    async def api_update_status() -> dict[str, Any]:
        return _update_full_dict()

    @app.post("/api/update/check")
    async def api_update_check() -> dict[str, Any]:
        checker = _update_checker()
        if checker is None:
            raise HTTPException(status_code=503, detail="Update checker is not configured on runtime")
        st = await checker.check_now(force=True)
        payload = _update_full_dict(st)
        bus.publish_status({"event": "update_checked", "update": _update_summary()})
        return payload

    @app.post("/api/update/dismiss")
    async def api_update_dismiss(body: UpdateDismissRequest | None = None) -> dict[str, Any]:
        checker = _update_checker()
        if checker is None:
            raise HTTPException(status_code=503, detail="Update checker is not configured on runtime")
        req_ver = body.version.strip() if (body and body.version) else ""
        st = checker.dismiss_version(req_ver or None)
        payload = _update_full_dict(st)
        bus.publish_status({"event": "update_dismissed", "update": _update_summary()})
        return payload

    # ------------------------------------------------------------------
    # Metrics & Traces
    # ------------------------------------------------------------------

    @app.get("/api/metrics")
    async def api_metrics(window: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        db = _db()
        traces: list[dict[str, Any]] = []
        if db is not None:
            traces = [serialize_trace(t, secret_values=_secrets()) for t in db.list_turn_traces(limit=window)]
        if not traces:
            traces = bus.recent_traces(limit=window)

        n = len(traces)
        fg_prompt = sum(int(t["prompt_tokens"]) for t in traces)
        fg_cached = sum(int(t["cached_tokens"]) for t in traces)
        fg_completion = sum(int(t["completion_tokens"]) for t in traces)
        fg_reasoning = sum(int(t["reasoning_tokens"]) for t in traces)
        total_calls = sum(int(t["llm_calls"]) for t in traces)
        ttfts = [float(t["ttft_ms"]) for t in traces if float(t["ttft_ms"]) > 0]
        totals = [float(t["total_ms"]) for t in traces if float(t["total_ms"]) > 0]

        actions: dict[str, int] = {}
        for t in traces:
            act = t.get("action_taken") or "unknown"
            actions[act] = actions.get(act, 0) + 1

        sleep_st = _sleep_status()
        bg_tok = sleep_st.get("bg_tokens") or {}

        replay_summary = getattr(runtime, "shadow_replay_summary", None)
        if replay_summary is None:
            cfg = _cfg()
            if cfg.runtime_dir is not None:
                replay_file = Path(cfg.runtime_dir) / "replay_summary.json"
                if replay_file.is_file():
                    try:
                        replay_summary = json.loads(replay_file.read_text(encoding="utf-8"))
                    except Exception:
                        replay_summary = None

        recent_points = [
            {
                "ts": t["started_at"],
                "kv_hit": t["kv_cache_hit_rate"],
                "ttft_ms": t["ttft_ms"],
                "total_ms": t["total_ms"],
                "llm_calls": t["llm_calls"],
            }
            for t in reversed(traces[:25])
        ]

        return sanitize_secrets(
            {
                "window_turns": window,
                "total_turns": n,
                "kv_cache_hit_rate": round(fg_cached / fg_prompt, 4) if fg_prompt > 0 else 0.0,
                "avg_llm_calls_per_turn": round(total_calls / n, 3) if n > 0 else 0.0,
                "ttft_p50_ms": _percentile(ttfts, 0.50),
                "ttft_p95_ms": _percentile(ttfts, 0.95),
                "total_p50_ms": _percentile(totals, 0.50),
                "total_p95_ms": _percentile(totals, 0.95),
                "tokens": {
                    "fg_prompt": fg_prompt,
                    "fg_cached": fg_cached,
                    "fg_completion": fg_completion,
                    "fg_reasoning": fg_reasoning,
                    "bg_prompt": int(bg_tok.get("prompt", 0)),
                    "bg_cached": int(bg_tok.get("cached", 0)),
                    "bg_completion": int(bg_tok.get("completion", 0)),
                    "bg_reasoning": int(bg_tok.get("reasoning", 0)),
                },
                "actions_breakdown": actions,
                "shadow_replay": {
                    "available": replay_summary is not None,
                    "summary": replay_summary,
                },
                "recent_points": recent_points,
            },
            secret_values=_secrets(),
        )

    @app.get("/api/sessions")
    async def api_sessions(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        db = _db()
        raw_sessions = db.list_sessions(limit=limit) if db is not None else []
        out = []
        for s in raw_sessions:
            sk = str(s["session_key"])
            chat_type, chat_id, label = _session_label(sk)
            out.append(
                {
                    "session_key": sk,
                    "chat_type": chat_type,
                    "chat_id": chat_id,
                    "label": label,
                    "event_count": int(s.get("event_count", 0)),
                    "trace_count": int(s.get("trace_count", 0)),
                    "pinned_count": int(s.get("pinned_count", 0)),
                    "last_activity": _to_iso(s.get("last_active_at")),
                }
            )
        return {"sessions": out}

    @app.get("/api/traces")
    async def api_traces(
        session_key: str | None = Query(default=None),
        trace_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> dict[str, Any]:
        db = _db()
        sk = session_key.strip() if (session_key and session_key.strip()) else None
        tid = trace_id.strip() if (trace_id and trace_id.strip()) else None
        if tid:
            traces: list[dict[str, Any]] = []
            if db is not None:
                row = db.connect().execute(
                    "SELECT trace_json FROM turn_traces WHERE trace_id = ? LIMIT 1",
                    (tid,),
                ).fetchone()
                if row is not None:
                    try:
                        parsed = json.loads(row["trace_json"])
                        if isinstance(parsed, dict):
                            traces.append(serialize_trace(parsed, secret_values=_secrets()))
                    except Exception:
                        pass
            if not traces:
                for item in bus.recent_traces(limit=200):
                    if item.get("trace_id") == tid:
                        traces.append(sanitize_secrets(item, secret_values=_secrets()))
                        break
            return {"traces": traces}

        if db is not None:
            raw = db.list_turn_traces(session_key=sk, limit=limit)
            traces = [serialize_trace(item, secret_values=_secrets()) for item in raw]
            seen_ids = {t["trace_id"] for t in traces if t.get("trace_id")}
            for item in bus.recent_traces(session_key=sk, limit=limit):
                item_tid = item.get("trace_id")
                if not item_tid or item_tid not in seen_ids:
                    traces.append(sanitize_secrets(item, secret_values=_secrets()))
                    if item_tid:
                        seen_ids.add(item_tid)
            traces.sort(
                key=lambda t: (float(t.get("started_at_ts") or 0.0), float(t.get("ended_at_ts") or 0.0)),
                reverse=True,
            )
            traces = traces[:limit]
        else:
            traces = bus.recent_traces(session_key=sk, limit=limit)
        return {"traces": traces}

    @app.get("/api/traces/stream")
    async def api_traces_stream(
        request: Request,
        once: bool = Query(default=False, description="Close after initial connected event (for smoke checks)"),
        max_events: int | None = Query(default=None, ge=1, le=1000, description="Optional cap on streamed events"),
    ) -> StreamingResponse:
        queue = bus.subscribe()

        async def _event_gen() -> AsyncIterator[str]:
            try:
                cfg = _cfg()
                hello = json.dumps(
                    {
                        "ts": _to_iso(time.time()),
                        "mode": "live" if cfg.outbound_enabled else "shadow",
                        "outbound_enabled": bool(cfg.outbound_enabled),
                    },
                    ensure_ascii=False,
                )
                yield f"event: connected\ndata: {hello}\n\n"
                if once:
                    return

                emitted = 0
                while True:
                    if max_events is not None and emitted >= max_events:
                        break
                    if await request.is_disconnected():
                        break
                    try:
                        event_name, payload = await asyncio.wait_for(queue.get(), timeout=sse_keepalive_sec)
                        safe_payload = sanitize_secrets(payload, secret_values=_secrets())
                        data_str = json.dumps(safe_payload, ensure_ascii=False, default=str)
                        yield f"event: {event_name}\ndata: {data_str}\n\n"
                        emitted += 1
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            except asyncio.CancelledError:
                return
            finally:
                bus.unsubscribe(queue)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Memory & Profiles
    # ------------------------------------------------------------------

    @app.get("/api/memory/pinned")
    async def api_memory_pinned(scope_key: str | None = Query(default=None)) -> dict[str, Any]:
        db = _db()
        if db is None:
            return {"items": []}
        conn = db.connect()
        if scope_key:
            rows = conn.execute(
                """
                SELECT id, session_key, alias, content, authority, created_by, source_msg_id, created_at, updated_at, is_active
                FROM pinned_facts
                WHERE is_active = 1 AND session_key = ?
                ORDER BY updated_at DESC
                """,
                (scope_key.strip(),),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, session_key, alias, content, authority, created_by, source_msg_id, created_at, updated_at, is_active
                FROM pinned_facts
                WHERE is_active = 1
                ORDER BY updated_at DESC
                """
            ).fetchall()

        items = [
            {
                "id": str(r["id"]),
                "scope_key": str(r["session_key"]),
                "key": str(r["alias"] or ""),
                "content": str(r["content"]),
                "authority": str(r["authority"] or "owner_pinned"),
                "created_by": str(r["created_by"] or ""),
                "source_msg_id": str(r["source_msg_id"] or ""),
                "created_at": _to_iso(r["created_at"]),
                "updated_at": _to_iso(r["updated_at"]),
                "active": bool(r["is_active"]),
            }
            for r in rows
        ]
        return {"items": sanitize_secrets(items, secret_values=_secrets())}

    @app.post("/api/memory/pinned")
    async def api_memory_pinned_create(body: PinnedFactCreateRequest) -> dict[str, Any]:
        db = _db()
        if db is None:
            raise HTTPException(status_code=503, detail="Database not initialized")

        scope = body.scope_key.strip() or "global"
        key = body.key.strip()
        content = body.content.strip()
        if not content:
            raise HTTPException(status_code=400, detail="content must not be empty")

        now = time.time()
        cfg = _cfg()
        mem = _memory()
        if mem is not None and hasattr(mem, "add_pinned_fact"):
            fact = mem.add_pinned_fact(
                scope,
                content,
                alias=key,
                created_by=cfg.owner_qq,
                source_msg_id="gui_admin",
                authority="owner_pinned",
            )
            fact_id = fact.fact_id
            created_ts = fact.created_at
            updated_ts = fact.updated_at
        else:
            fact_id = f"pin_{uuid.uuid4().hex[:12]}"
            created_ts = now
            updated_ts = now
            with db.transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO pinned_facts (
                        id, session_key, alias, content, authority, created_by,
                        source_msg_id, created_at, updated_at, is_active
                    ) VALUES (?, ?, ?, ?, 'owner_pinned', ?, 'gui_admin', ?, ?, 1)
                    """,
                    (fact_id, scope, key, content, cfg.owner_qq, now, now),
                )

        bus.publish_status({"event": "pinned_updated", "scope_key": scope})
        return {
            "item": {
                "id": fact_id,
                "scope_key": scope,
                "key": key,
                "content": content,
                "authority": "owner_pinned",
                "created_at": _to_iso(created_ts),
                "updated_at": _to_iso(updated_ts),
                "active": True,
            }
        }

    @app.delete("/api/memory/pinned/{fact_id}")
    async def api_memory_pinned_delete(fact_id: str) -> dict[str, Any]:
        db = _db()
        if db is None:
            raise HTTPException(status_code=503, detail="Database not initialized")

        mem = _memory()
        if mem is not None and hasattr(mem, "retract_pinned_fact"):
            ok = mem.retract_pinned_fact(fact_id, reason="retracted_via_gui")
            if not ok:
                raise HTTPException(status_code=404, detail="Pinned fact not found")
        else:
            now = time.time()
            with db.transaction() as conn:
                row = conn.execute(
                    "SELECT id FROM pinned_facts WHERE id = ? AND is_active = 1",
                    (fact_id,),
                ).fetchone()
                if row is None:
                    raise HTTPException(status_code=404, detail="Pinned fact not found")
                conn.execute(
                    "UPDATE pinned_facts SET is_active = 0, updated_at = ? WHERE id = ?",
                    (now, fact_id),
                )

        bus.publish_status({"event": "pinned_retracted", "id": fact_id})
        return {"ok": True, "id": fact_id}

    @app.get("/api/memory/search")
    async def api_memory_search(
        q: str = Query(default=""),
        scope_key: str = Query(default=""),
        limit: int = Query(default=30, ge=1, le=200),
    ) -> dict[str, Any]:
        db = _db()
        if db is None:
            return {"entries": [], "episodes": [], "pinned": []}

        query_text = q.strip()
        scope = scope_key.strip()
        conn = db.connect()

        entries: list[dict[str, Any]] = []
        mem = _memory()
        if query_text and mem is not None and hasattr(mem, "search"):
            try:
                res = mem.search(query_text, session_key=scope or None, limit=limit)
                if asyncio.iscoroutine(res):
                    res = await res
                if isinstance(res, dict):
                    raw_entries = res.get("entries") or res.get("results") or []
                elif isinstance(res, list):
                    raw_entries = res
                else:
                    raw_entries = []
                for item in raw_entries:
                    if isinstance(item, dict):
                        entries.append(
                            {
                                "entry_id": str(item.get("entry_id") or item.get("id") or ""),
                                "entry_type": str(item.get("entry_type") or "fact"),
                                "scope_key": str(item.get("session_key") or item.get("scope_key") or ""),
                                "fact_key": str(item.get("fact_key") or ""),
                                "content": str(item.get("content") or ""),
                                "authority": str(item.get("authority") or "summary_derived"),
                                "confidence": float(item.get("confidence", 1.0)),
                                "valid_from": _to_iso(item.get("valid_from")),
                                "valid_to": _to_iso(item.get("valid_to")),
                                "updated_at": _to_iso(item.get("updated_at")),
                                "score": float(item.get("score", 1.0)),
                            }
                        )
            except Exception:
                entries = []

        if not entries:
            clauses = ["is_retracted = 0"]
            params: list[Any] = []
            if scope:
                clauses.append("(session_key = ? OR scope_id = ?)")
                params.extend([scope, scope])
            if query_text:
                like = f"%{query_text}%"
                clauses.append("(content LIKE ? OR fact_key LIKE ? OR normalized_content LIKE ?)")
                params.extend([like, like, like])
            where_sql = " AND ".join(clauses)
            rows = conn.execute(
                f"""
                SELECT entry_id, entry_type, session_key, fact_key, content, authority,
                       confidence, valid_from, valid_to, updated_at
                FROM memory_entries
                WHERE {where_sql}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                params + [limit],
            ).fetchall()
            entries = [
                {
                    "entry_id": str(r["entry_id"]),
                    "entry_type": str(r["entry_type"]),
                    "scope_key": str(r["session_key"]),
                    "fact_key": str(r["fact_key"]),
                    "content": str(r["content"]),
                    "authority": str(r["authority"]),
                    "confidence": float(r["confidence"]),
                    "valid_from": _to_iso(r["valid_from"]),
                    "valid_to": _to_iso(r["valid_to"]),
                    "updated_at": _to_iso(r["updated_at"]),
                }
                for r in rows
            ]

        ep_clauses: list[str] = []
        ep_params: list[Any] = []
        if scope:
            ep_clauses.append("session_key = ?")
            ep_params.append(scope)
        if query_text:
            like = f"%{query_text}%"
            ep_clauses.append("(title LIKE ? OR summary LIKE ? OR keywords_json LIKE ?)")
            ep_params.extend([like, like, like])
        ep_where = ("WHERE " + " AND ".join(ep_clauses)) if ep_clauses else ""
        ep_rows = conn.execute(
            f"""
            SELECT episode_id, session_key, title, summary, event_time_start, event_time_end,
                   participants_json, keywords_json, created_at
            FROM episodes
            {ep_where}
            ORDER BY COALESCE(event_time_start, created_at) DESC
            LIMIT ?
            """,
            ep_params + [limit],
        ).fetchall()
        episodes = []
        for r in ep_rows:
            try:
                participants = json.loads(r["participants_json"] or "[]")
            except Exception:
                participants = []
            try:
                keywords = json.loads(r["keywords_json"] or "[]")
            except Exception:
                keywords = []
            episodes.append(
                {
                    "episode_id": str(r["episode_id"]),
                    "session_key": str(r["session_key"]),
                    "title": str(r["title"]),
                    "summary": str(r["summary"]),
                    "event_time_start": _to_iso(r["event_time_start"]),
                    "event_time_end": _to_iso(r["event_time_end"]),
                    "participants": participants if isinstance(participants, list) else [],
                    "keywords": keywords if isinstance(keywords, list) else [],
                    "created_at": _to_iso(r["created_at"]),
                }
            )

        pin_clauses = ["is_active = 1"]
        pin_params: list[Any] = []
        if scope:
            pin_clauses.append("session_key = ?")
            pin_params.append(scope)
        if query_text:
            like = f"%{query_text}%"
            pin_clauses.append("(alias LIKE ? OR content LIKE ?)")
            pin_params.extend([like, like])
        pin_rows = conn.execute(
            f"""
            SELECT id, session_key, alias, content, authority, updated_at
            FROM pinned_facts
            WHERE {' AND '.join(pin_clauses)}
            ORDER BY updated_at DESC
            LIMIT 20
            """,
            pin_params,
        ).fetchall()
        pinned = [
            {
                "id": str(r["id"]),
                "scope_key": str(r["session_key"]),
                "key": str(r["alias"]),
                "content": str(r["content"]),
                "authority": str(r["authority"]),
                "updated_at": _to_iso(r["updated_at"]),
            }
            for r in pin_rows
        ]

        return sanitize_secrets(
            {"entries": entries, "episodes": episodes, "pinned": pinned},
            secret_values=_secrets(),
        )

    @app.get("/api/memory/profiles")
    async def api_memory_profiles() -> dict[str, Any]:
        db = _db()
        if db is None:
            return {"profiles": []}

        cfg = _cfg()
        peer_bot_ids = cfg.all_peer_bot_ids()
        conn = db.connect()

        alias_rows = conn.execute(
            "SELECT person_id, alias FROM person_aliases ORDER BY last_seen DESC"
        ).fetchall()
        aliases_by_person: dict[str, list[str]] = {}
        for ar in alias_rows:
            pid = str(ar["person_id"])
            al = str(ar["alias"]).strip()
            if al:
                bucket = aliases_by_person.setdefault(pid, [])
                if al not in bucket:
                    bucket.append(al)

        rows = conn.execute(
            """
            SELECT person_id, platform, user_id, canonical_name, group_cards_json,
                   profile_text, manual_override, profile_version, updated_at, expires_at, stale
            FROM latest_person_profiles
            ORDER BY updated_at DESC
            """
        ).fetchall()

        now = time.time()
        profiles = []
        for r in rows:
            pid = str(r["person_id"])
            uid = str(r["user_id"] or "")
            updated_at = float(r["updated_at"] or 0.0)
            expires_at = float(r["expires_at"]) if r["expires_at"] is not None else None
            stale = bool(r["stale"]) or (expires_at is not None and expires_at < now)
            override = str(r["manual_override"] or "").strip()
            text = override if override else str(r["profile_text"] or "")
            profiles.append(
                {
                    "person_id": pid,
                    "platform": str(r["platform"] or "qq"),
                    "user_id": uid,
                    "canonical_name": str(r["canonical_name"] or uid or pid[:10]),
                    "aliases": aliases_by_person.get(pid, []),
                    "profile_text": text,
                    "has_manual_override": bool(override),
                    "profile_version": int(r["profile_version"] or 1),
                    "updated_at": _to_iso(updated_at),
                    "freshness_sec": round(max(0.0, now - updated_at), 1) if updated_at > 0 else None,
                    "stale": stale,
                    "is_owner": bool(uid and uid == cfg.owner_qq),
                    "is_peer_bot": bool(uid and uid in peer_bot_ids),
                }
            )
        return {"profiles": sanitize_secrets(profiles, secret_values=_secrets())}

    # ------------------------------------------------------------------
    # Emoji Gallery
    # ------------------------------------------------------------------

    @app.get("/api/emojis")
    async def api_emojis(
        filter: str = Query(default="all"),
        q: str = Query(default=""),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=200, ge=1, le=500),
    ) -> dict[str, Any]:
        db = _db()
        if db is None:
            return {"items": [], "total": 0}

        conn = db.connect()
        clauses: list[str] = []
        params: list[Any] = []
        flt = filter.strip().lower()
        if flt == "registered":
            clauses.append("is_registered = 1 AND is_banned = 0")
        elif flt == "unregistered":
            clauses.append("is_registered = 0 AND is_banned = 0")
        elif flt == "banned":
            clauses.append("is_banned = 1")

        query_text = q.strip()
        if query_text:
            like = f"%{query_text}%"
            clauses.append("(description LIKE ? OR tags_json LIKE ? OR emoji_id LIKE ? OR raw_sha256 LIKE ?)")
            params.extend([like, like, like, like])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        total_row = conn.execute(f"SELECT COUNT(*) AS c FROM emoji_items {where_sql}", params).fetchone()
        total = int(total_row["c"]) if total_row else 0
        offset = (page - 1) * page_size
        rows = conn.execute(
            f"""
            SELECT emoji_id, content_fingerprint, raw_sha256, mime_type, is_animated,
                   width, height, description, is_registered, is_banned, usage_count,
                   created_at, updated_at, last_used_at
            FROM emoji_items
            {where_sql}
            ORDER BY is_banned ASC, is_registered DESC, usage_count DESC, created_at DESC
            LIMIT ? OFFSET ?
            """,
            params + [page_size, offset],
        ).fetchall()

        items = [
            {
                "emoji_hash": str(r["emoji_id"]),
                "emoji_id": str(r["emoji_id"]),
                "content_fingerprint": str(r["content_fingerprint"]),
                "raw_sha256": str(r["raw_sha256"]),
                "mime_type": str(r["mime_type"]),
                "animated": bool(r["is_animated"]),
                "width": int(r["width"]),
                "height": int(r["height"]),
                "description": str(r["description"]),
                "is_registered": bool(r["is_registered"]),
                "is_banned": bool(r["is_banned"]),
                "usage_count": int(r["usage_count"]),
                "created_at": _to_iso(r["created_at"]),
                "updated_at": _to_iso(r["updated_at"]),
                "last_used_at": _to_iso(r["last_used_at"]),
                "file_url": f"/api/emojis/{r['emoji_id']}/file",
            }
            for r in rows
        ]
        return {"items": items, "total": total, "page": page, "page_size": page_size}

    @app.get("/api/emojis/{emoji_hash}/file")
    async def api_emoji_file(emoji_hash: str) -> FileResponse:
        if "/" in emoji_hash or "\\" in emoji_hash or ".." in emoji_hash:
            raise HTTPException(status_code=400, detail="Invalid emoji identifier")

        store = _emojis()
        item: dict[str, Any] | None = None
        file_path: Path | None = None

        if store is not None:
            item = store.get(emoji_hash)
            file_path = store.get_file_path(emoji_hash)
        elif _db() is not None:
            row = _db().connect().execute(
                "SELECT emoji_id, file_path, mime_type FROM emoji_items WHERE emoji_id = ? OR raw_sha256 = ? LIMIT 1",
                (emoji_hash, emoji_hash),
            ).fetchone()
            if row is not None:
                item = {"mime_type": str(row["mime_type"]), "file_path": str(row["file_path"])}
                cand = Path(str(row["file_path"]))
                if cand.is_file():
                    file_path = cand

        if file_path is None or not file_path.is_file():
            raise HTTPException(status_code=404, detail="Emoji file not found")

        resolved = file_path.resolve()
        cfg = _cfg()
        allowed_roots = [
            p.resolve()
            for p in (
                getattr(store, "emoji_dir", None),
                cfg.emoji_dir,
                cfg.runtime_dir,
            )
            if p is not None
        ]
        if allowed_roots and not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise HTTPException(status_code=403, detail="Emoji path outside allowed store root")

        mime = (item or {}).get("mime_type") or mimetypes.guess_type(str(resolved))[0] or "application/octet-stream"
        return FileResponse(path=str(resolved), media_type=mime)

    @app.post("/api/emojis/{emoji_hash}/toggle")
    async def api_emoji_toggle(emoji_hash: str, body: EmojiToggleRequest) -> dict[str, Any]:
        action = body.action.strip().lower()
        if action not in {"register", "unregister", "ban", "unban"}:
            raise HTTPException(status_code=400, detail=f"Unsupported action: {body.action!r}")

        store = _emojis()
        updated: dict[str, Any] | None = None
        if store is not None:
            if action == "register":
                updated = store.toggle_register(emoji_hash, registered=True)
            elif action == "unregister":
                updated = store.toggle_register(emoji_hash, registered=False)
            elif action == "ban":
                updated = store.toggle_ban(emoji_hash, banned=True)
            elif action == "unban":
                updated = store.toggle_ban(emoji_hash, banned=False)
        elif _db() is not None:
            db = _db()
            with db.transaction() as conn:
                row = conn.execute(
                    "SELECT * FROM emoji_items WHERE emoji_id = ? OR raw_sha256 = ? LIMIT 1",
                    (emoji_hash, emoji_hash),
                ).fetchone()
                if row is not None:
                    eid = str(row["emoji_id"])
                    is_reg = bool(row["is_registered"])
                    is_ban = bool(row["is_banned"])
                    if action == "register" and not is_ban:
                        is_reg = True
                    elif action == "unregister":
                        is_reg = False
                    elif action == "ban":
                        is_ban = True
                        is_reg = False
                    elif action == "unban":
                        is_ban = False
                    conn.execute(
                        "UPDATE emoji_items SET is_registered = ?, is_banned = ?, updated_at = ? WHERE emoji_id = ?",
                        (1 if is_reg else 0, 1 if is_ban else 0, time.time(), eid),
                    )
                    updated = {
                        "emoji_id": eid,
                        "is_registered": is_reg,
                        "is_banned": is_ban,
                    }

        if updated is None:
            raise HTTPException(status_code=404, detail="Emoji not found")

        bus.publish_status({"event": "emoji_updated", "emoji_hash": updated.get("emoji_id", emoji_hash)})
        return {"ok": True, "item": updated}

    # ------------------------------------------------------------------
    # Interactive Chat Sandbox (ALWAYS dry-run, NEVER touches QQ!)
    # ------------------------------------------------------------------

    @app.post("/api/sandbox/send")
    async def api_sandbox_send(body: SandboxSendRequest) -> dict[str, Any]:
        cfg = _cfg()
        chat_type = "group" if body.chat_type == "group" else "private"
        default_sender = cfg.owner_qq or "200001"
        effective_sender = str(body.sender_id or default_sender).strip()
        default_group = cfg.allowed_group_ids[0] if cfg.allowed_group_ids else "300001"
        raw_chat_id = (body.chat_id or "").strip() or (
            f"sandbox_group_{default_group}" if chat_type == "group" else f"sandbox_private_{effective_sender}"
        )
        chat_id = raw_chat_id if raw_chat_id.startswith("sandbox_") else f"sandbox_{raw_chat_id}"
        session_key = SessionKey(chat_type=chat_type, chat_id=chat_id)

        attachments: list[MediaAttachment] = []
        if body.image_b64:
            attachments.append(
                MediaAttachment(
                    media_id=f"sbx_img_{uuid.uuid4().hex[:8]}",
                    kind="image",
                    mime_type=body.image_mime or "image/png",
                    data_b64=body.image_b64,
                )
            )

        quote: QuoteInfo | None = None
        if body.quote_text and body.quote_text.strip():
            quote = QuoteInfo(
                msg_id=f"sbx_q_{uuid.uuid4().hex[:6]}",
                sender_id="0",
                sender_name=(body.quote_sender_name or "历史消息").strip(),
                sender_role="human",
                text_preview=body.quote_text.strip()[:300],
            )

        now = time.time()
        msg_id = f"sbx_{uuid.uuid4().hex[:10]}"
        event = InboundEvent(
            event_id=f"ev_{msg_id}",
            msg_id=msg_id,
            session_key=session_key,
            timestamp=now,
            sender_id=effective_sender,
            sender_name=str(body.sender_name or "测试用户").strip(),
            sender_role=body.sender_role,
            text=body.text or "",
            attachments=attachments,
            mentions_bot=bool(body.mentions_bot),
            mentioned_ids=[cfg.bot_qq] if body.mentions_bot else [],
            quote=quote,
        )

        runner = getattr(runtime, "run_sandbox_turn", None)
        if not callable(runner):
            raise HTTPException(status_code=503, detail="Sandbox runner is not configured on runtime")

        result = runner(event, reset_session=bool(body.reset_session))
        if asyncio.iscoroutine(result):
            result = await result

        if isinstance(result, TurnTrace):
            result = result.model_copy(update={"shadow_mode": True})
        elif isinstance(result, dict):
            result = {**result, "shadow_mode": True}

        serialized = bus.publish_trace(result, secret_values=_secrets())
        return {"ok": True, "trace": serialized}

    # ------------------------------------------------------------------
    # Runtime Controls (Shadow/Live Outbound Kill-Switch & Sleep-Time)
    # ------------------------------------------------------------------

    @app.post("/api/control/outbound")
    async def api_control_outbound(body: OutboundControlRequest) -> dict[str, Any]:
        cfg = _cfg()
        target = bool(body.outbound_enabled)

        if target:
            if not body.confirm:
                raise HTTPException(
                    status_code=400,
                    detail="Enabling live OneBot outbound requires explicit confirm=true",
                )
            ob = _onebot_status()
            if ob.get("wrong_account_locked"):
                raise HTTPException(
                    status_code=409,
                    detail="Cannot enable live outbound while OneBot login account mismatches bot_qq",
                )

        setter = getattr(runtime, "set_outbound_enabled", None)
        if callable(setter):
            res = setter(target)
            if asyncio.iscoroutine(res):
                await res
        else:
            cfg.outbound_enabled = target
            actions = getattr(runtime, "onebot_actions", None)
            if actions is not None and hasattr(actions, "outbound_enabled"):
                actions.outbound_enabled = target
            sched = _scheduler()
            if sched is not None and hasattr(sched, "set_max_concurrency"):
                sched.set_max_concurrency(cfg.effective_max_concurrency)

        mode = "live" if cfg.outbound_enabled else "shadow"
        payload = {
            "ok": True,
            "outbound_enabled": bool(cfg.outbound_enabled),
            "mode": mode,
            "max_concurrency": cfg.effective_max_concurrency,
        }
        bus.publish_status({"event": "outbound_toggled", **payload})
        return payload

    @app.post("/api/control/sleep-time/run")
    async def api_control_sleep_time_run(body: SleepTimeRunRequest | None = None) -> dict[str, Any]:
        req_sk = body.session_key.strip() if (body and body.session_key) else None

        runner = getattr(runtime, "run_sleep_time_now", None)
        if callable(runner):
            res = runner(session_key=req_sk)
            if asyncio.iscoroutine(res):
                res = await res
            safe = sanitize_secrets(res, secret_values=_secrets())
            bus.publish_status({"event": "sleep_time_completed", "result": safe})
            return {"ok": True, "result": safe}

        daemon = _sleep_daemon()
        if daemon is None:
            raise HTTPException(status_code=503, detail="Sleep-Time daemon is not configured")

        if req_sk is not None and hasattr(daemon, "consolidate_session") and callable(daemon.consolidate_session):
            res = await daemon.consolidate_session(req_sk)
            safe = sanitize_secrets(res, secret_values=_secrets())
            bus.publish_status({"event": "sleep_time_completed", "result": safe})
            return {"ok": True, "result": safe}

        if req_sk is None and hasattr(daemon, "run_idle_sweep") and callable(daemon.run_idle_sweep):
            res = await daemon.run_idle_sweep(force=True)
            safe = sanitize_secrets(res, secret_values=_secrets())
            bus.publish_status({"event": "sleep_time_completed", "result": safe})
            return {"ok": True, "result": safe}

        for method_name in ("run_once", "consolidate_now", "trigger_now", "run_pass"):
            fn = getattr(daemon, method_name, None)
            if callable(fn):
                try:
                    res = fn(session_key=req_sk) if req_sk is not None else fn()
                except TypeError:
                    res = fn()
                if asyncio.iscoroutine(res):
                    res = await res
                safe = sanitize_secrets(res, secret_values=_secrets())
                bus.publish_status({"event": "sleep_time_completed", "result": safe})
                return {"ok": True, "result": safe}

        raise HTTPException(status_code=501, detail="Sleep-Time daemon exposes no manual trigger method")

    # ------------------------------------------------------------------
    # Scheduled Tasks / Reminders Management API
    # ------------------------------------------------------------------

    @app.get("/api/scheduled-tasks")
    async def api_scheduled_tasks_list(
        session_key: str | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        store = _scheduled_store()
        daemon_info = _scheduled_tasks_status()
        acl_info = _scheduler_acl_summary()
        if store is None:
            return sanitize_secrets(
                {
                    "ok": True,
                    "daemon": daemon_info,
                    "acl": acl_info,
                    "stats": {},
                    "tasks": [],
                },
                secret_values=_secrets(),
            )
        sk = session_key.strip() if (session_key and session_key.strip()) else None
        st = status.strip().lower() if (status and status.strip()) else None
        tasks = store.list_tasks(session_key=sk, status=st, limit=limit)
        stats = store.stats()
        return sanitize_secrets(
            {
                "ok": True,
                "daemon": daemon_info,
                "acl": acl_info,
                "stats": stats,
                "tasks": [_serialize_scheduled_task(t) for t in tasks],
            },
            secret_values=_secrets(),
        )

    @app.post("/api/scheduled-tasks")
    async def api_scheduled_tasks_create(body: ScheduledTaskCreateRequest) -> dict[str, Any]:
        cfg = _cfg()
        store = _scheduled_store()
        if store is None:
            raise HTTPException(status_code=503, detail="Scheduled task store is not initialized")
        if not cfg.scheduler.enabled:
            raise HTTPException(
                status_code=403,
                detail="scheduler_permission_denied:scheduler_disabled",
            )

        try:
            sk = SessionKey.parse(body.session_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid session_key: {exc}") from exc

        bot_qq = str(cfg.bot_qq or "").strip()
        if sk.is_private:
            target_uid = str(sk.chat_id or "").strip()
            if (bot_qq and target_uid == bot_qq) or cfg.is_peer_bot(target_uid):
                raise HTTPException(
                    status_code=403,
                    detail="scheduler_permission_denied:peer_bot_forbidden",
                )

        creator_uid = body.creator_user_id.strip() or (
            cfg.owner_qq if body.creator_role == "owner" else (sk.chat_id if sk.is_private else "")
        ) or "200001"
        allowed, deny_reason = check_scheduler_permission(
            cfg,
            session_key=sk,
            sender_id=creator_uid,
            sender_role=body.creator_role,
            is_context_only=False,
            is_scheduled_trigger=False,
        )
        if not allowed:
            raise HTTPException(
                status_code=403,
                detail=f"scheduler_permission_denied:{deny_reason}",
            )

        reminder_text = body.reminder_text.strip()
        if not reminder_text:
            raise HTTPException(status_code=400, detail="reminder_text must not be empty")
        title = body.title.strip() or reminder_text[:40]

        peer_ids = (
            cfg.peer_bot_ids_for_group(sk.chat_id) | cfg.all_peer_bot_ids()
            if sk.is_group
            else cfg.all_peer_bot_ids()
        )
        mention_uids: list[str] = []
        if sk.is_group:
            seen_u: set[str] = set()
            for raw_uid in body.mention_user_ids:
                uid = str(raw_uid or "").strip()
                if not uid:
                    continue
                if not (uid.isascii() and uid.isdecimal() and int(uid) > 0):
                    raise HTTPException(status_code=400, detail=f"Invalid mention_user_id: {uid!r}")
                if uid == bot_qq or uid in peer_ids:
                    raise HTTPException(
                        status_code=400,
                        detail=f"mention_user_id {uid!r} targets bot or peer_bot (forbidden)",
                    )
                if uid not in seen_u:
                    seen_u.add(uid)
                    mention_uids.append(uid)

        now = time.time()
        try:
            due_at, recurrence_rule = parse_schedule_spec(
                now_ts=now,
                timezone_offset_hours=float(cfg.scheduler.timezone_offset_hours),
                schedule_kind=body.schedule_kind,
                trigger_at=body.trigger_at,
                delay_seconds=body.delay_seconds,
                weekdays=body.weekdays,
                interval_seconds=body.interval_seconds,
                min_delay_seconds=float(cfg.scheduler.min_delay_seconds),
                max_horizon_days=int(cfg.scheduler.max_horizon_days),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        creator_name = body.creator_name.strip() or ("主人" if body.creator_role == "owner" else creator_uid)
        dry_run_only = bool(body.dry_run_only or sk.chat_id.startswith("sandbox_"))

        try:
            created = store.create_task(
                session_key=sk,
                creator_user_id=creator_uid,
                creator_name=creator_name,
                creator_role=body.creator_role,
                title=title,
                reminder_text=reminder_text,
                mention_user_ids=mention_uids,
                schedule_kind=body.schedule_kind,  # type: ignore[arg-type]
                due_at=due_at,
                timezone_offset_hours=float(cfg.scheduler.timezone_offset_hours),
                recurrence_rule=recurrence_rule,
                max_fires=body.max_fires,
                dry_run_only=dry_run_only,
                max_active_per_session=int(cfg.scheduler.max_active_tasks_per_session),
                max_active_total=int(cfg.scheduler.max_active_tasks_total),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        daemon = _scheduled_daemon()
        if daemon is not None and hasattr(daemon, "wake"):
            daemon.wake()
        bus.publish_status({"event": "scheduled_tasks_updated", "task_id": created.task_id})
        return {"ok": True, "task": _serialize_scheduled_task(created)}

    @app.post("/api/scheduled-tasks/{task_id}/cancel")
    async def api_scheduled_tasks_cancel(task_id: str) -> dict[str, Any]:
        store = _scheduled_store()
        if store is None:
            raise HTTPException(status_code=503, detail="Scheduled task store is not initialized")

        cancelled = store.cancel_task(task_id)
        if not cancelled:
            raise HTTPException(status_code=404, detail="Scheduled task not found or no longer cancellable")

        daemon = _scheduled_daemon()
        if daemon is not None and hasattr(daemon, "wake"):
            daemon.wake()
        updated = store.get_task(task_id)
        bus.publish_status({"event": "scheduled_tasks_updated", "task_id": task_id})
        return {
            "ok": True,
            "task_id": task_id,
            "task": _serialize_scheduled_task(updated) if updated is not None else None,
        }

    @app.post("/api/scheduled-tasks/{task_id}/trigger-now")
    async def api_scheduled_tasks_trigger_now(
        task_id: str,
        dry_run: bool | None = Query(default=None),
        body: ScheduledTaskTriggerRequest | None = None,
    ) -> dict[str, Any]:
        cfg = _cfg()
        store = _scheduled_store()
        daemon = _scheduled_daemon()
        if store is None or daemon is None:
            raise HTTPException(status_code=503, detail="Scheduler daemon is not configured on runtime")

        existing = store.get_task(task_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="Scheduled task not found")
        if existing.status != "pending":
            raise HTTPException(
                status_code=409,
                detail=f"Scheduled task is not pending (status={existing.status})",
            )

        requested_dry = dry_run if dry_run is not None else (body.dry_run if body is not None else None)
        force_dry = bool(
            existing.dry_run_only
            or requested_dry is True
            or not cfg.outbound_enabled
            or existing.session_key.chat_id.startswith("sandbox_")
        )
        eff_dry_run = True if force_dry else (False if requested_dry is False else None)

        raw_res = await daemon.trigger_task_now(task_id, dry_run_override=eff_dry_run)
        res_out = dict(raw_res)
        if "task" in res_out and res_out["task"] is not None:
            res_out["task"] = _serialize_scheduled_task(res_out["task"])
        if "trace" in res_out and res_out["trace"] is not None:
            res_out["trace"] = serialize_trace(res_out["trace"], secret_values=_secrets())

        if not force_dry:
            bus.publish_status({"event": "scheduled_tasks_updated", "task_id": task_id})
        return sanitize_secrets(
            {
                "ok": bool(res_out.get("ok", False)),
                "dry_run": bool(res_out.get("dry_run", force_dry)),
                "result": res_out,
                "task": res_out.get("task"),
            },
            secret_values=_secrets(),
        )

    # ------------------------------------------------------------------
    # Sanitized Config & Static Tool Registry
    # ------------------------------------------------------------------

    @app.get("/api/config")
    async def api_config() -> dict[str, Any]:
        cfg = _cfg()
        safe_cfg = sanitize_secrets(cfg.to_safe_dict(), secret_values=_secrets())

        tools_out: list[dict[str, Any]] = []
        registry = getattr(runtime, "tool_registry", None)
        if registry is not None:
            specs: list[Any] = []
            if hasattr(registry, "list_specs") and callable(registry.list_specs):
                specs = list(registry.list_specs())
            elif hasattr(registry, "specs"):
                raw_specs = registry.specs() if callable(registry.specs) else registry.specs
                specs = list(raw_specs.values() if isinstance(raw_specs, dict) else raw_specs)
            elif hasattr(registry, "all_specs") and callable(registry.all_specs):
                specs = list(registry.all_specs())

            for spec in specs:
                if hasattr(spec, "model_dump"):
                    d = spec.model_dump()
                elif isinstance(spec, dict):
                    d = dict(spec)
                else:
                    d = {
                        "name": getattr(spec, "name", ""),
                        "description": getattr(spec, "description", ""),
                        "read_only": getattr(spec, "read_only", False),
                        "is_terminal": getattr(spec, "is_terminal", False),
                        "parameters": getattr(spec, "parameters", {}),
                    }
                tools_out.append(
                    {
                        "name": str(d.get("name", "")),
                        "description": str(d.get("description", "")),
                        "read_only": bool(d.get("read_only", False)),
                        "is_terminal": bool(d.get("is_terminal", False)),
                        "parameters": d.get("parameters", {}),
                    }
                )

        return sanitize_secrets(
            {
                "config": safe_cfg,
                "tools": tools_out,
            },
            secret_values=_secrets(),
        )

    # ------------------------------------------------------------------
    # Diagnostics, Telemetry Events & Failure-to-Regression Export
    # ------------------------------------------------------------------

    def _diag_db() -> Any:
        tel = _telemetry()
        if tel is not None and getattr(tel, "db", None) is not None:
            return tel.db
        return _db()

    @app.get("/api/diagnostics/report")
    async def api_diagnostics_report(
        hours: float = Query(default=24.0, ge=0.05, le=2160.0),
        session_key: str | None = Query(default=None),
    ) -> dict[str, Any]:
        db = _diag_db()
        sk = session_key.strip() if (session_key and session_key.strip()) else None
        if db is None:
            now = time.time()
            report = DiagnosticsReport(
                generated_at=now,
                window_hours=float(hours),
                since_ts=now - float(hours) * 3600.0,
                until_ts=now,
                session_key=sk,
            )
        else:
            analyzer = HarnessDiagnosticsAnalyzer(db)
            report = analyzer.analyze(hours=float(hours), session_key=sk)
        payload = report.to_dict()
        payload["markdown"] = report.to_markdown()
        payload["generated_at_iso"] = _to_iso(report.generated_at)
        return sanitize_secrets(payload, secret_values=_secrets())

    @app.get("/api/diagnostics/events")
    async def api_diagnostics_events(
        event_type: str | None = Query(default=None),
        severity: str | None = Query(default=None),
        category: str | None = Query(default=None),
        session_key: str | None = Query(default=None),
        trace_id: str | None = Query(default=None),
        hours: float | None = Query(default=None, ge=0.05, le=2160.0),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> dict[str, Any]:
        db = _diag_db()
        if db is None:
            return {"events": [], "total": 0}
        et = event_type.strip() if (event_type and event_type.strip()) else None
        sev = severity.strip().lower() if (severity and severity.strip()) else None
        cat = category.strip() if (category and category.strip()) else None
        sk = session_key.strip() if (session_key and session_key.strip()) else None
        tid = trace_id.strip() if (trace_id and trace_id.strip()) else None
        since_ts = (time.time() - float(hours) * 3600.0) if hours is not None else None

        raw_events = db.list_telemetry_events(
            event_type=et,
            session_key=sk,
            trace_id=tid,
            severity=sev,
            category=cat,
            since_ts=since_ts,
            limit=limit,
        )
        events = [
            {
                **ev,
                "ts_iso": _to_iso(ev.get("ts")),
            }
            for ev in raw_events
        ]
        return sanitize_secrets(
            {"events": events, "total": len(events)},
            secret_values=_secrets(),
        )

    @app.post("/api/diagnostics/export-regressions")
    async def api_diagnostics_export_regressions(
        body: ExportRegressionsRequest | None = None,
    ) -> dict[str, Any]:
        req = body or ExportRegressionsRequest()
        sk = req.session_key.strip() if (req.session_key and req.session_key.strip()) else None
        db = _diag_db()
        if db is None:
            now = time.time()
            empty_ds = ReplayDataset(
                isolate_scenarios=True,
                exported_at=now,
                source_db="harness.db" if req.redact else "memory",
                total_source_messages=0,
                category_counts={},
                scenarios=[],
            ).model_dump(mode="json")
            empty_ds["mined_summary"] = {
                "total_mined": 0,
                "skipped_missing_trigger": 0,
                "skipped_recalled_trigger": 0,
                "scanned_traces": 0,
                "window_hours": float(req.hours),
                "redacted": bool(req.redact),
                "anomaly_code_counts": {},
                "anomaly_category_counts": {},
                "replay_category_counts": {},
            }
            return sanitize_secrets(empty_ds, secret_values=_secrets())

        dataset = mine_regression_cases(
            db,
            hours=float(req.hours),
            limit=int(req.limit),
            redact=bool(req.redact),
            categories=req.categories,
            session_key=sk,
        )
        return sanitize_secrets(dataset, secret_values=_secrets())

    return app

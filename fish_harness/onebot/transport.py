"""OneBot v11 forward WebSocket transport, heartbeat monitor, and login identity guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Coroutine, Dict, Mapping, Optional, Set, cast
from urllib.parse import urlencode
from uuid import uuid4

import asyncio
import contextlib
import json
import logging
import time

try:
    from aiohttp import ClientSession, ClientTimeout, WSMsgType

    AIOHTTP_AVAILABLE = True
except ImportError:  # pragma: no cover - optional runtime guard
    ClientSession = cast(Any, None)
    ClientTimeout = cast(Any, None)
    WSMsgType = cast(Any, None)
    AIOHTTP_AVAILABLE = False


logger = logging.getLogger("fish_harness.onebot.transport")


@dataclass(frozen=True)
class OneBotConnectionConfig:
    """Connection parameters for a NapCat / OneBot v11 forward WebSocket server."""

    host: str = "127.0.0.1"
    port: int = 3001
    token: str = ""
    bot_qq: str = ""
    action_timeout_sec: float = 20.0
    reconnect_delay_sec: float = 3.0
    heartbeat_interval_sec: float = 30.0
    identity_timeout_sec: float = 10.0

    def build_ws_url(self) -> str:
        """Return the base WebSocket URL without credentials."""
        return f"ws://{self.host}:{self.port}"

    def build_display_url(self) -> str:
        """Return a log-safe WebSocket URL with any access token redacted."""
        base_url = self.build_ws_url()
        if not self.token:
            return base_url
        return f"{base_url}?access_token=***"


class QQHeartbeatMonitor:
    """Monitor OneBot v11 ``meta_event`` lifecycle and heartbeat frames."""

    def __init__(
        self,
        on_timeout: Callable[[str], Awaitable[None]],
        *,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self._logger = log or logging.getLogger("fish_harness.onebot.heartbeat")
        self._on_timeout = on_timeout
        self._last_heartbeat_at: float = 0.0
        self._interval_sec: float = 30.0
        self._self_id: str = ""
        self._check_task: Optional[asyncio.Task[None]] = None
        self._timeout_reported: bool = False

    @property
    def last_heartbeat_at(self) -> float:
        return self._last_heartbeat_at

    @property
    def interval_sec(self) -> float:
        return self._interval_sec

    async def start(self, self_id: str, default_interval_sec: float = 30.0) -> None:
        normalized_self_id = str(self_id or "").strip()
        if normalized_self_id:
            self._self_id = normalized_self_id
        self._interval_sec = max(float(default_interval_sec or 30.0), 1.0)
        self._touch()
        if self._check_task is None or self._check_task.done():
            self._check_task = asyncio.create_task(
                self._check_loop(),
                name="fish_harness.onebot.heartbeat",
            )

    async def stop(self) -> None:
        check_task = self._check_task
        self._check_task = None
        self._timeout_reported = False
        self._last_heartbeat_at = 0.0
        if check_task is not None:
            check_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await check_task

    async def observe_meta_event(
        self,
        payload: Mapping[str, Any],
        default_interval_sec: float = 30.0,
    ) -> None:
        meta_event_type = str(payload.get("meta_event_type") or "").strip()
        if meta_event_type == "lifecycle":
            if str(payload.get("sub_type") or "").strip() == "connect":
                await self.start(str(payload.get("self_id") or "").strip(), default_interval_sec)
            return

        if meta_event_type != "heartbeat":
            return

        self_id = str(payload.get("self_id") or "").strip()
        interval_sec = self._resolve_interval_sec(payload, default_interval_sec)
        status = payload.get("status", {})
        if not isinstance(status, Mapping):
            status = {}

        is_online = bool(status.get("online", False))
        is_good = bool(status.get("good", False))

        await self.start(self_id, interval_sec)
        self._interval_sec = interval_sec

        if is_online and is_good:
            self._touch()
            return

        if not is_online:
            self._logger.error("OneBot heartbeat reports bot %s is offline", self._self_id or self_id or "unknown")
        elif not is_good:
            self._logger.warning("OneBot heartbeat reports bot %s status degraded", self._self_id or self_id or "unknown")

    @staticmethod
    def _resolve_interval_sec(payload: Mapping[str, Any], default_interval_sec: float) -> float:
        interval_ms = payload.get("interval")
        if isinstance(interval_ms, (int, float)) and interval_ms > 0:
            return max(float(interval_ms) / 1000.0, 1.0)
        return max(float(default_interval_sec or 30.0), 1.0)

    def _touch(self) -> None:
        self._last_heartbeat_at = time.monotonic()
        self._timeout_reported = False

    async def _check_loop(self) -> None:
        while True:
            await asyncio.sleep(max(self._interval_sec, 1.0))
            if self._last_heartbeat_at <= 0:
                continue

            elapsed_sec = time.monotonic() - self._last_heartbeat_at
            if elapsed_sec <= self._interval_sec * 2:
                continue

            if self._timeout_reported:
                continue

            self._timeout_reported = True
            self._logger.error(
                "OneBot heartbeat timed out for bot %s after %.1fs",
                self._self_id or "unknown",
                elapsed_sec,
            )
            try:
                await self._on_timeout(self._self_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._logger.warning("Heartbeat timeout callback failed: %s", type(exc).__name__)


class QQTransportClient:
    """OneBot v11 forward WebSocket client with mandatory ``get_login_info`` identity guard."""

    def __init__(
        self,
        config: OneBotConnectionConfig,
        *,
        on_payload: Optional[Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]] = None,
        on_connection_opened: Optional[Callable[[], Coroutine[Any, Any, None]]] = None,
        on_connection_closed: Optional[Callable[[], Coroutine[Any, Any, None]]] = None,
        on_identity_mismatch: Optional[Callable[[str, str, str], Coroutine[Any, Any, None]]] = None,
        log: Optional[logging.Logger] = None,
        ws_connector: Optional[Callable[[str, Dict[str, str], Optional[float]], Any]] = None,
        telemetry: Any = None,
    ) -> None:
        self._config = config
        self._logger = log or logger
        self._on_payload = on_payload
        self._on_connection_opened = on_connection_opened
        self._on_connection_closed = on_connection_closed
        self._on_identity_mismatch = on_identity_mismatch
        self._ws_connector = ws_connector
        self._telemetry = telemetry

        self._connection_task: Optional[asyncio.Task[None]] = None
        self._pending_actions: Dict[str, asyncio.Future[Dict[str, Any]]] = {}
        self._background_tasks: Set[asyncio.Task[Any]] = set()
        self._send_lock = asyncio.Lock()
        self._ws: Any = None
        self._stop_requested: bool = False
        self._connection_active: bool = False

        # Mandatory identity-guard state: locked until get_login_info verifies bot_qq.
        self._identity_verified: bool = False
        self._verified_bot_qq: str = ""
        self._verified_bot_nickname: str = ""
        self._outbound_locked: bool = True
        self._outbound_lock_reason: str = "identity_unverified"
        self._last_connected_at: float = 0.0
        self._reconnect_count: int = 0

        self._heartbeat_monitor = QQHeartbeatMonitor(self._handle_heartbeat_timeout, log=self._logger)

    @classmethod
    def is_available(cls) -> bool:
        return AIOHTTP_AVAILABLE

    @property
    def config(self) -> OneBotConnectionConfig:
        return self._config

    @property
    def connected(self) -> bool:
        return self._ws is not None and not getattr(self._ws, "closed", False)

    @property
    def identity_verified(self) -> bool:
        return self._identity_verified

    @property
    def verified_bot_qq(self) -> str:
        return self._verified_bot_qq

    @property
    def verified_bot_nickname(self) -> str:
        return self._verified_bot_nickname

    @property
    def outbound_locked(self) -> bool:
        return self._outbound_locked

    @property
    def outbound_lock_reason(self) -> str:
        return self._outbound_lock_reason

    @property
    def heartbeat_monitor(self) -> QQHeartbeatMonitor:
        return self._heartbeat_monitor

    def status_snapshot(self) -> Dict[str, Any]:
        """Return a secret-free transport status dictionary for GUI/telemetry."""
        return {
            "connected": self.connected,
            "ws_url": self._config.build_display_url(),
            "expected_bot_qq": self._config.bot_qq,
            "verified_bot_qq": self._verified_bot_qq,
            "verified_bot_nickname": self._verified_bot_nickname,
            "identity_verified": self._identity_verified,
            "outbound_locked": self._outbound_locked,
            "outbound_lock_reason": self._outbound_lock_reason,
            "reconnect_count": self._reconnect_count,
            "last_connected_at": self._last_connected_at,
        }

    def _build_connect_url(self) -> str:
        """Build the handshake URL with ``access_token`` query auth (never log!)."""
        base_url = self._config.build_ws_url()
        if not self._config.token:
            return base_url
        return f"{base_url}?{urlencode({'access_token': self._config.token})}"

    def _build_headers(self) -> Dict[str, str]:
        """Build dual-channel ``Authorization: Bearer`` header (never log!)."""
        if not self._config.token:
            return {}
        return {"Authorization": f"Bearer {self._config.token}"}

    async def start(self) -> None:
        if self._ws_connector is None and not self.is_available():
            raise RuntimeError("aiohttp is required for QQTransportClient")
        if self._connection_task is not None and not self._connection_task.done():
            return

        self._stop_requested = False
        self._connection_task = asyncio.create_task(
            self._connection_loop(),
            name="fish_harness.onebot.connection",
        )

    async def stop(self) -> None:
        self._stop_requested = True
        connection_task = self._connection_task
        self._connection_task = None

        await self._heartbeat_monitor.stop()

        ws = self._ws
        if ws is not None and not getattr(ws, "closed", False):
            with contextlib.suppress(Exception):
                await ws.close()
        self._ws = None

        if connection_task is not None:
            connection_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await connection_task

        await self._cancel_background_tasks()
        self._lock_outbound("disconnected")
        await self._notify_connection_closed()
        self._fail_pending_actions("OneBot WebSocket connection closed")

    async def call_action(
        self,
        action_name: str,
        params: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Send an echo-correlated OneBot v11 action frame and await its response."""
        ws = self._ws
        if ws is None or getattr(ws, "closed", False):
            raise RuntimeError("OneBot WebSocket is not connected")

        echo_id = uuid4().hex
        loop = asyncio.get_running_loop()
        response_future: asyncio.Future[Dict[str, Any]] = loop.create_future()
        self._pending_actions[echo_id] = response_future

        request_payload = {
            "action": str(action_name),
            "params": dict(params),
            "echo": echo_id,
        }
        effective_timeout = self._config.action_timeout_sec if timeout is None else float(timeout)
        try:
            async with self._send_lock:
                await ws.send_str(json.dumps(request_payload, ensure_ascii=False))
            return await asyncio.wait_for(response_future, timeout=effective_timeout)
        finally:
            self._pending_actions.pop(echo_id, None)

    async def verify_login_identity(self) -> bool:
        """Verify active OneBot login QQ against ``config.bot_qq`` via ``get_login_info``.

        Locks outbound immediately on mismatch or RPC failure.
        """
        expected_qq = str(self._config.bot_qq or "").strip()
        try:
            response = await self.call_action(
                "get_login_info",
                {},
                timeout=self._config.identity_timeout_sec,
            )
        except Exception as exc:
            reason = f"get_login_info_failed:{type(exc).__name__}"
            self._lock_outbound(reason)
            self._logger.error("OneBot identity verification failed (%s); outbound locked", reason)
            await self._notify_identity_mismatch(expected_qq, "", reason)
            return False

        status = str(response.get("status") or "").lower()
        retcode = response.get("retcode", 0)
        data = response.get("data")
        if status != "ok" or retcode != 0 or not isinstance(data, Mapping):
            reason = f"get_login_info_rejected:status={status},retcode={retcode}"
            self._lock_outbound(reason)
            self._logger.error("OneBot get_login_info rejected (%s); outbound locked", reason)
            await self._notify_identity_mismatch(expected_qq, "", reason)
            return False

        actual_qq = str(data.get("user_id") or "").strip()
        nickname = str(data.get("nickname") or "").strip()
        if not actual_qq:
            reason = "get_login_info_empty_user_id"
            self._lock_outbound(reason)
            self._logger.error("OneBot get_login_info returned empty user_id; outbound locked")
            await self._notify_identity_mismatch(expected_qq, "", reason)
            return False

        if expected_qq and actual_qq != expected_qq:
            reason = f"bot_qq_mismatch:expected={expected_qq},actual={actual_qq}"
            self._lock_outbound(reason)
            self._verified_bot_qq = actual_qq
            self._verified_bot_nickname = nickname
            self._logger.critical(
                "CRITICAL: Connected OneBot account %s does NOT match configured bot_qq %s; outbound HARD-LOCKED!",
                actual_qq,
                expected_qq,
            )
            await self._notify_identity_mismatch(expected_qq, actual_qq, reason)
            return False

        self._identity_verified = True
        self._verified_bot_qq = actual_qq
        self._verified_bot_nickname = nickname
        self._outbound_locked = False
        self._outbound_lock_reason = ""
        self._logger.info("OneBot login identity verified: bot_qq=%s", actual_qq)
        return True

    def _lock_outbound(self, reason: str) -> None:
        self._identity_verified = False
        self._outbound_locked = True
        self._outbound_lock_reason = reason

    async def _connection_loop(self) -> None:
        first_attempt = True
        while not self._stop_requested:
            if not first_attempt:
                self._reconnect_count += 1
            first_attempt = False

            display_url = self._config.build_display_url()
            ws_url = self._build_connect_url()
            headers = self._build_headers()
            heartbeat = self._config.heartbeat_interval_sec or None
            self._logger.info("Connecting to OneBot WebSocket: %s", display_url)

            try:
                if self._ws_connector is not None:
                    async with self._ws_connector(ws_url, headers, heartbeat) as ws:
                        await self._run_connected_session(ws, display_url)
                else:
                    assert ClientSession is not None and ClientTimeout is not None
                    timeout = ClientTimeout(total=None, connect=10)
                    async with ClientSession(headers=headers, timeout=timeout) as session:
                        async with session.ws_connect(
                            ws_url,
                            heartbeat=heartbeat,
                            max_msg_size=50 * 1024 * 1024,
                        ) as ws:
                            await self._run_connected_session(ws, display_url)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._logger.warning(
                    "OneBot WebSocket connection failed for %s (%s); retrying in %gs",
                    display_url,
                    type(exc).__name__,
                    self._config.reconnect_delay_sec,
                )
                self._emit_ws_telemetry(
                    "reconnect_failed",
                    error=f"{type(exc).__name__}: {str(exc)[:180]}",
                )
            finally:
                self._ws = None
                await self._heartbeat_monitor.stop()
                self._lock_outbound("disconnected")
                await self._notify_connection_closed()
                self._fail_pending_actions("OneBot WebSocket disconnected")

            if self._stop_requested:
                break
            await asyncio.sleep(self._config.reconnect_delay_sec)

    async def _run_connected_session(self, ws: Any, display_url: str) -> None:
        self._ws = ws
        self._last_connected_at = time.time()
        self._lock_outbound("identity_unverified")
        self._logger.info("OneBot WebSocket connected: %s", display_url)
        self._emit_ws_telemetry("connected")
        reason = await self._receive_loop(ws)
        self._logger.warning("OneBot WebSocket closed for %s: %s", display_url, reason)
        self._emit_ws_telemetry("closed", extra={"reason": reason})

    def _emit_ws_telemetry(
        self,
        event_kind: str,
        *,
        error: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._telemetry is None:
            return
        try:
            self._telemetry.record_onebot_ws(
                event_kind=event_kind,
                reconnect_count=self._reconnect_count,
                error=error,
                extra=extra,
            )
        except Exception:
            pass

    async def _receive_loop(self, ws: Any) -> str:
        disconnect_reason = "WebSocket stream ended"
        bootstrap_task = self._create_background_task(
            self._bootstrap_connection(),
            "fish_harness.onebot.bootstrap",
        )
        try:
            async for ws_message in ws:
                msg_type = getattr(ws_message, "type", None)
                text_type = getattr(WSMsgType, "TEXT", 1) if WSMsgType is not None else 1
                close_type = getattr(WSMsgType, "CLOSE", 8) if WSMsgType is not None else 8
                closed_type = getattr(WSMsgType, "CLOSED", 257) if WSMsgType is not None else 257
                error_type = getattr(WSMsgType, "ERROR", 258) if WSMsgType is not None else 258

                if msg_type != text_type:
                    if msg_type in (close_type, closed_type, error_type):
                        disconnect_reason = f"terminal frame type={msg_type} close_code={getattr(ws, 'close_code', None)}"
                        break
                    continue

                payload = self._parse_json_message(ws_message.data)
                if payload is None:
                    continue

                echo_id = str(payload.get("echo") or "").strip()
                if echo_id:
                    self._resolve_pending_action(echo_id, payload)
                    continue

                if payload.get("post_type") == "meta_event":
                    self._create_background_task(
                        self._heartbeat_monitor.observe_meta_event(
                            payload,
                            self._config.heartbeat_interval_sec,
                        ),
                        "fish_harness.onebot.meta_event",
                    )

                if self._on_payload is not None:
                    self._create_background_task(
                        self._on_payload(payload),
                        "fish_harness.onebot.payload",
                    )
        finally:
            if not bootstrap_task.done():
                bootstrap_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await bootstrap_task

        return disconnect_reason

    async def _bootstrap_connection(self) -> None:
        """Verify login identity before notifying upper layers that transport is ready."""
        await self.verify_login_identity()
        await self._notify_connection_opened()

    async def _handle_heartbeat_timeout(self, self_id: str) -> None:
        self._logger.error(
            "Closing OneBot WebSocket for bot %s due to heartbeat timeout to trigger reconnect",
            self_id or "unknown",
        )
        self._emit_ws_telemetry("heartbeat_timeout", error="heartbeat_timeout")
        ws = self._ws
        if ws is not None and not getattr(ws, "closed", False):
            with contextlib.suppress(Exception):
                await ws.close()

    def _create_background_task(self, coro: Coroutine[Any, Any, Any], name: str) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro, name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._on_background_task_done)
        return task

    def _on_background_task_done(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            self._logger.error("OneBot background task %s failed: %s", task.get_name(), exc, exc_info=exc)

    async def _cancel_background_tasks(self) -> None:
        tasks = list(self._background_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(Exception):
                await asyncio.gather(*tasks, return_exceptions=True)
        self._background_tasks.clear()

    async def _notify_connection_opened(self) -> None:
        if self._connection_active:
            return
        self._connection_active = True
        if self._on_connection_opened is not None:
            try:
                await self._on_connection_opened()
            except Exception as exc:
                self._logger.warning("on_connection_opened callback failed: %s", exc)

    async def _notify_connection_closed(self) -> None:
        if not self._connection_active:
            return
        self._connection_active = False
        if self._on_connection_closed is not None:
            try:
                await self._on_connection_closed()
            except Exception as exc:
                self._logger.warning("on_connection_closed callback failed: %s", exc)

    async def _notify_identity_mismatch(self, expected_qq: str, actual_qq: str, reason: str) -> None:
        if self._on_identity_mismatch is not None:
            try:
                await self._on_identity_mismatch(expected_qq, actual_qq, reason)
            except Exception as exc:
                self._logger.warning("on_identity_mismatch callback failed: %s", exc)

    def _resolve_pending_action(self, echo_id: str, payload: Dict[str, Any]) -> None:
        future = self._pending_actions.get(echo_id)
        if future is not None and not future.done():
            future.set_result(payload)

    def _fail_pending_actions(self, message: str) -> None:
        for future in list(self._pending_actions.values()):
            if not future.done():
                future.set_exception(RuntimeError(message))
        self._pending_actions.clear()

    def _parse_json_message(self, data: Any) -> Optional[Dict[str, Any]]:
        try:
            parsed = json.loads(str(data))
        except Exception as exc:
            self._logger.warning("Failed to parse OneBot JSON payload: %s", type(exc).__name__)
            return None
        return parsed if isinstance(parsed, dict) else None

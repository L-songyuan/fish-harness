"""Typed OneBot v11 actions with hard Shadow-Mode & wrong-account outbound safety gates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Mapping, Optional, Protocol, Sequence
import asyncio
import logging
import time


logger = logging.getLogger("fish_harness.onebot.actions")


MUTATING_OUTBOUND_ACTIONS = frozenset({
    "send_group_msg",
    "send_private_msg",
    "send_msg",
    "send_group_forward_msg",
    "send_private_forward_msg",
    "send_forward_msg",
    "delete_msg",
    "send_poke",
    "send_group_ai_record",
    "set_msg_emoji_like",
    "set_group_ban",
    "set_group_whole_ban",
    "set_group_kick",
    "set_group_kick_members",
    "set_group_name",
    "set_qq_profile",
    "upload_group_file",
    "upload_private_file",
})


class OneBotActionError(RuntimeError):
    """Raised when an OneBot v11 action fails."""


class OutboundBlockedError(OneBotActionError):
    """Raised when an outbound mutation is refused by the identity safety lock."""


class OneBotTransportProtocol(Protocol):
    """Minimal transport surface needed by :class:`OneBotActions`."""

    @property
    def outbound_locked(self) -> bool: ...

    @property
    def outbound_lock_reason(self) -> str: ...

    async def call_action(
        self,
        action_name: str,
        params: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]: ...


@dataclass(frozen=True)
class DryRunReceipt:
    """Recorded shadow-mode dry-run outbound action."""

    seq: int
    timestamp: float
    action: str
    params: Dict[str, Any]
    synthetic_message_id: str


def _coerce_int_id(value: int | str, field_name: str) -> int:
    text = str(value).strip()
    if not text or not text.removeprefix("-").isdigit():
        raise ValueError(f"{field_name} must be an integer-compatible ID")
    return int(text)


class OneBotActions:
    """Typed OneBot v11 action client with hard outbound safety gates.

    Safety guarantees:
    1. **Shadow Mode (`outbound_enabled=False`)**: ALL mutating outbound actions
       (send, recall, poke, emoji-like, group AI voice, moderation) are intercepted
       locally and returned as synthetic dry-run receipts — NEVER transmitted over WS.
    2. **Wrong-Account Identity Lock (`transport.outbound_locked=True`)**: Even when
       `outbound_enabled=True`, ALL mutating outbound actions raise
       :class:`OutboundBlockedError` and are NEVER transmitted over WS.
    3. **Read-Only Queries**: `get_login_info`, `get_msg`, `get_forward_msg`,
       `get_image`, `get_record`, `get_group_member_info`, `get_stranger_info`, etc.
       remain usable in Shadow Mode.
    """

    def __init__(
        self,
        transport: OneBotTransportProtocol,
        *,
        outbound_enabled: bool = False,
        dry_run_history_size: int = 200,
        log: Optional[logging.Logger] = None,
    ) -> None:
        self._transport = transport
        self._outbound_enabled = bool(outbound_enabled)
        self._logger = log or logger
        self._dry_run_seq = 0
        self._dry_run_log: Deque[DryRunReceipt] = deque(maxlen=max(1, dry_run_history_size))

    @property
    def outbound_enabled(self) -> bool:
        return self._outbound_enabled

    @outbound_enabled.setter
    def outbound_enabled(self, value: bool) -> None:
        self._outbound_enabled = bool(value)

    @property
    def dry_run_log(self) -> List[DryRunReceipt]:
        return list(self._dry_run_log)

    async def call_action(
        self,
        action_name: str,
        params: Mapping[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Invoke an OneBot v11 action, applying hard outbound safety gates to mutations."""
        normalized_action = str(action_name).strip()
        normalized_params = {str(k): v for k, v in params.items()}

        if normalized_action in MUTATING_OUTBOUND_ACTIONS:
            return await self._call_mutating_action(normalized_action, normalized_params, timeout=timeout)

        return await self._execute_rpc(normalized_action, normalized_params, timeout=timeout)

    async def _call_mutating_action(
        self,
        action_name: str,
        params: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        if not self._outbound_enabled:
            self._dry_run_seq += 1
            synthetic_id = f"dryrun-{self._dry_run_seq}"
            receipt = DryRunReceipt(
                seq=self._dry_run_seq,
                timestamp=time.time(),
                action=action_name,
                params=dict(params),
                synthetic_message_id=synthetic_id,
            )
            self._dry_run_log.append(receipt)
            self._logger.info(
                "[SHADOW DRY-RUN] Intercepted outbound OneBot action=%s synthetic_id=%s",
                action_name,
                synthetic_id,
            )
            return {
                "status": "ok",
                "retcode": 0,
                "dry_run": True,
                "action": action_name,
                "data": {"message_id": synthetic_id},
            }

        if self._transport.outbound_locked:
            reason = self._transport.outbound_lock_reason or "identity_unverified"
            self._logger.critical(
                "Blocked outbound OneBot action=%s because transport outbound is locked (%s)",
                action_name,
                reason,
            )
            raise OutboundBlockedError(f"Outbound action '{action_name}' blocked: {reason}")

        return await self._execute_rpc(action_name, params, timeout=timeout)

    async def _execute_rpc(
        self,
        action_name: str,
        params: Dict[str, Any],
        *,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        try:
            response = await self._transport.call_action(action_name, params, timeout=timeout)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise OneBotActionError(f"OneBot action '{action_name}' transport error: {exc}") from exc

        if not isinstance(response, dict):
            raise OneBotActionError(f"OneBot action '{action_name}' returned non-dict response")

        status = str(response.get("status") or "").lower()
        retcode = response.get("retcode", 0)
        if status != "ok" or retcode != 0:
            detail = str(response.get("wording") or response.get("message") or "unknown")
            raise OneBotActionError(
                f"OneBot action '{action_name}' failed: status={status} retcode={retcode} detail={detail}"
            )
        return response

    async def _safe_query_data(self, action_name: str, params: Mapping[str, Any]) -> Any:
        try:
            response = await self.call_action(action_name, params)
            return response.get("data")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._logger.warning("OneBot query '%s' failed: %s", action_name, exc)
            return None

    # ------------------------------------------------------------------
    # Outbound mutating actions (gated by Shadow Mode & identity lock)
    # ------------------------------------------------------------------

    async def send_group_msg(
        self,
        group_id: int | str,
        message: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        gid = _coerce_int_id(group_id, "group_id")
        return await self.call_action(
            "send_group_msg",
            {"group_id": gid, "message": [dict(seg) for seg in message]},
        )

    async def send_private_msg(
        self,
        user_id: int | str,
        message: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        uid = _coerce_int_id(user_id, "user_id")
        return await self.call_action(
            "send_private_msg",
            {"user_id": uid, "message": [dict(seg) for seg in message]},
        )

    async def send_group_forward_msg(
        self,
        group_id: int | str,
        messages: Sequence[Mapping[str, Any]],
        *,
        prompt: Optional[str] = None,
        summary: Optional[str] = None,
        source: Optional[str] = None,
        news: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        gid = _coerce_int_id(group_id, "group_id")
        params: Dict[str, Any] = {
            "group_id": gid,
            "messages": [dict(node) for node in messages],
        }
        if prompt is not None:
            params["prompt"] = str(prompt)
        if summary is not None:
            params["summary"] = str(summary)
        if source is not None:
            params["source"] = str(source)
        if news is not None:
            params["news"] = [dict(item) for item in news]
        return await self._call_mutating_action("send_group_forward_msg", params)

    async def send_private_forward_msg(
        self,
        user_id: int | str,
        messages: Sequence[Mapping[str, Any]],
        *,
        prompt: Optional[str] = None,
        summary: Optional[str] = None,
        source: Optional[str] = None,
        news: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        uid = _coerce_int_id(user_id, "user_id")
        params: Dict[str, Any] = {
            "user_id": uid,
            "messages": [dict(node) for node in messages],
        }
        if prompt is not None:
            params["prompt"] = str(prompt)
        if summary is not None:
            params["summary"] = str(summary)
        if source is not None:
            params["source"] = str(source)
        if news is not None:
            params["news"] = [dict(item) for item in news]
        return await self._call_mutating_action("send_private_forward_msg", params)

    async def delete_msg(self, message_id: int | str) -> Dict[str, Any]:
        mid = _coerce_int_id(message_id, "message_id")
        return await self.call_action("delete_msg", {"message_id": mid})

    async def send_group_ai_record(
        self,
        group_id: int | str,
        character: str,
        text: str,
    ) -> Dict[str, Any]:
        gid = _coerce_int_id(group_id, "group_id")
        response = await self.call_action(
            "send_group_ai_record",
            {"group_id": gid, "character": str(character), "text": str(text)},
        )
        data = response.get("data")
        if isinstance(data, dict) and str(data.get("message_id") or "").strip() == "0":
            response = dict(response)
            response["accepted_sentinel"] = True
        return response

    async def set_msg_emoji_like(
        self,
        message_id: int | str,
        emoji_id: int | str,
        *,
        set_like: bool = True,
    ) -> Dict[str, Any]:
        mid = _coerce_int_id(message_id, "message_id")
        eid = _coerce_int_id(emoji_id, "emoji_id")
        return await self.call_action(
            "set_msg_emoji_like",
            {"message_id": mid, "emoji_id": eid, "set": bool(set_like)},
        )

    async def send_poke(
        self,
        user_id: int | str,
        *,
        group_id: Optional[int | str] = None,
        target_id: Optional[int | str] = None,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"user_id": _coerce_int_id(user_id, "user_id")}
        if group_id is not None:
            params["group_id"] = _coerce_int_id(group_id, "group_id")
        if target_id is not None:
            params["target_id"] = _coerce_int_id(target_id, "target_id")
        return await self.call_action("send_poke", params)

    # ------------------------------------------------------------------
    # Read-only query actions (allowed in Shadow Mode)
    # ------------------------------------------------------------------

    async def get_login_info(self) -> Optional[Dict[str, Any]]:
        data = await self._safe_query_data("get_login_info", {})
        return dict(data) if isinstance(data, Mapping) else None

    async def get_msg(self, message_id: int | str) -> Optional[Dict[str, Any]]:
        mid_text = str(message_id).strip()
        if not mid_text:
            return None
        param_id: int | str = int(mid_text) if mid_text.removeprefix("-").isdigit() else mid_text
        data = await self._safe_query_data("get_msg", {"message_id": param_id})
        return dict(data) if isinstance(data, Mapping) else None

    async def get_forward_msg(
        self,
        *,
        message_id: Optional[str] = None,
        forward_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        params: Dict[str, Any] = {}
        if message_id:
            params["message_id"] = str(message_id)
        if forward_id:
            params["id"] = str(forward_id)
        if not params:
            raise ValueError("Either message_id or forward_id must be provided")
        data = await self._safe_query_data("get_forward_msg", params)
        return self._normalize_forward_payload(data)

    async def get_image(self, file_identifier: str) -> Optional[Dict[str, Any]]:
        if not str(file_identifier or "").strip():
            return None
        data = await self._safe_query_data("get_image", {"file": str(file_identifier)})
        return dict(data) if isinstance(data, Mapping) else None

    async def get_record(
        self,
        *,
        file_name: Optional[str] = None,
        file_id: Optional[str] = None,
        out_format: str = "wav",
    ) -> Optional[Dict[str, Any]]:
        params: Dict[str, Any] = {}
        if file_name:
            params["file"] = str(file_name)
        if file_id:
            params["file_id"] = str(file_id)
        if out_format:
            params["out_format"] = str(out_format)
        if not params.get("file") and not params.get("file_id"):
            raise ValueError("Either file_name or file_id must be provided")
        data = await self._safe_query_data("get_record", params)
        return dict(data) if isinstance(data, Mapping) else None

    async def get_group_info(self, group_id: int | str, *, no_cache: bool = False) -> Optional[Dict[str, Any]]:
        data = await self._safe_query_data(
            "get_group_info",
            {"group_id": str(group_id), "no_cache": bool(no_cache)},
        )
        return dict(data) if isinstance(data, Mapping) else None

    async def get_group_member_info(
        self,
        group_id: int | str,
        user_id: int | str,
        *,
        no_cache: bool = False,
    ) -> Optional[Dict[str, Any]]:
        data = await self._safe_query_data(
            "get_group_member_info",
            {"group_id": str(group_id), "user_id": str(user_id), "no_cache": bool(no_cache)},
        )
        return dict(data) if isinstance(data, Mapping) else None

    async def get_group_member_list(
        self,
        group_id: int | str,
        *,
        no_cache: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        data = await self._safe_query_data(
            "get_group_member_list",
            {"group_id": str(group_id), "no_cache": bool(no_cache)},
        )
        return self._normalize_list_payload(data)

    async def get_stranger_info(
        self,
        user_id: int | str,
        *,
        no_cache: bool = False,
    ) -> Optional[Dict[str, Any]]:
        data = await self._safe_query_data(
            "get_stranger_info",
            {"user_id": str(user_id), "no_cache": bool(no_cache)},
        )
        return dict(data) if isinstance(data, Mapping) else None

    @staticmethod
    def _normalize_list_payload(data: Any) -> Optional[List[Dict[str, Any]]]:
        if isinstance(data, list):
            return [dict(item) for item in data if isinstance(item, Mapping)]
        if not isinstance(data, Mapping):
            return None
        for key in ("members", "member_list", "list", "items", "data"):
            val = data.get(key)
            if isinstance(val, list):
                return [dict(item) for item in val if isinstance(item, Mapping)]
        return None

    @staticmethod
    def _normalize_forward_payload(data: Any) -> Optional[Dict[str, Any]]:
        if isinstance(data, list):
            return {"messages": [dict(item) for item in data if isinstance(item, Mapping)]}
        if not isinstance(data, Mapping):
            return None
        for key in ("messages", "content"):
            val = data.get(key)
            if isinstance(val, list):
                return {"messages": [dict(item) for item in val if isinstance(item, Mapping)]}
        nested = data.get("data")
        if isinstance(nested, Mapping):
            for key in ("messages", "content"):
                val = nested.get(key)
                if isinstance(val, list):
                    return {"messages": [dict(item) for item in val if isinstance(item, Mapping)]}
        return None

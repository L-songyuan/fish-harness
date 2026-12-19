"""Scheduled-task tools: schedule_task_create, schedule_task_list, schedule_task_update, schedule_task_cancel."""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from fish_harness.config import HarnessConfig
from fish_harness.store.scheduler import (
    ScheduledTaskStore,
    check_scheduler_permission,
    parse_schedule_spec,
)
from fish_harness.types import (
    LLMToolSpec,
    SenderRole,
    ToolContext,
    ToolExecutionResult,
    format_local_timestamp,
)

from .registry import ToolRegistry

_MAX_MENTION_TARGETS = 10


def _is_valid_numeric_qq(user_id: str) -> bool:
    s = str(user_id or "").strip()
    return s.isascii() and s.isdecimal() and int(s) > 0


def _is_verified_owner(ctx: ToolContext, config: HarnessConfig) -> bool:
    owner_qq = str(config.owner_qq or "").strip()
    sender_id = str(ctx.sender_id or "").strip()
    return ctx.sender_role == "owner" and bool(owner_qq) and sender_id == owner_qq


def _validate_mention_user_ids(
    raw_mentions: Any,
    ctx: ToolContext,
    config: HarnessConfig,
    *,
    default_to_sender: bool,
) -> tuple[list[str], str | None]:
    """Validate and sanitize group @-mention target QQ IDs (Contract C2 peer-bot safe)."""
    if ctx.session_key.is_private:
        return [], None

    is_owner = _is_verified_owner(ctx, config)
    sender_id = str(ctx.sender_id or "").strip()

    if raw_mentions is None:
        if default_to_sender:
            if (
                _is_valid_numeric_qq(sender_id)
                and sender_id != str(config.bot_qq or "").strip()
                and sender_id != str(ctx.bot_qq or "").strip()
                and not ctx.is_peer_bot_user(sender_id)
                and not config.is_peer_bot(sender_id, ctx.session_key.chat_id)
                and not config.is_peer_bot(sender_id)
            ):
                return [sender_id], None
        return [], None

    items = [raw_mentions] if isinstance(raw_mentions, (str, int)) else list(raw_mentions) if isinstance(raw_mentions, (list, tuple, set)) else None
    if items is None:
        return [], "invalid_mention_user_ids"

    cleaned: list[str] = []
    seen: set[str] = set()
    bot_qqs = {str(config.bot_qq or "").strip(), str(ctx.bot_qq or "").strip()} - {""}
    group_id = ctx.session_key.chat_id

    for item in items:
        if isinstance(item, bool):
            return [], "invalid_mention_user_id"
        uid = str(item or "").strip()
        if not uid:
            continue
        if not _is_valid_numeric_qq(uid):
            return [], f"invalid_mention_user_id:{uid}"
        if uid in bot_qqs:
            return [], "bot_self_mention_forbidden"
        if ctx.is_peer_bot_user(uid) or config.is_peer_bot(uid, group_id) or config.is_peer_bot(uid):
            return [], "peer_bot_mention_forbidden"
        if not is_owner and uid != sender_id:
            return [], "third_party_mention_forbidden"
        if uid not in seen:
            seen.add(uid)
            cleaned.append(uid)
            if len(cleaned) >= _MAX_MENTION_TARGETS:
                break

    if not cleaned and default_to_sender and raw_mentions is None:
        if (
            _is_valid_numeric_qq(sender_id)
            and sender_id not in bot_qqs
            and not ctx.is_peer_bot_user(sender_id)
            and not config.is_peer_bot(sender_id, group_id)
            and not config.is_peer_bot(sender_id)
        ):
            return [sender_id], None
    return cleaned, None


def register_scheduler_tools(
    registry: ToolRegistry,
    *,
    config: HarnessConfig,
    scheduler_store: ScheduledTaskStore | None = None,
    on_tasks_changed: Callable[[], None] | None = None,
) -> None:
    """Register the 4 static scheduled-task tools on the frozen ToolRegistry."""

    def _notify_changed() -> None:
        if on_tasks_changed is not None:
            try:
                on_tasks_changed()
            except Exception:
                pass

    def _guard(tool_name: str, ctx: ToolContext) -> ToolExecutionResult | None:
        if scheduler_store is None:
            return ToolExecutionResult(
                tool_call_id="",
                name=tool_name,
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "scheduler_unavailable",
                        "message": "定时任务存储尚未初始化",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        is_context_only = bool(ctx.extra.get("is_context_only")) or (
            bool(ctx.inbound_batch) and all(ev.context_only for ev in ctx.inbound_batch)
        )
        is_scheduled_trigger = bool(ctx.extra.get("is_scheduled_trigger"))
        allowed, reason = check_scheduler_permission(
            config,
            session_key=ctx.session_key,
            sender_id=ctx.sender_id,
            sender_role=ctx.sender_role,
            is_context_only=is_context_only,
            is_scheduled_trigger=is_scheduled_trigger,
        )
        if not allowed:
            return ToolExecutionResult(
                tool_call_id="",
                name=tool_name,
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "scheduler_permission_denied",
                        "reason": reason,
                        "message": "当前会话或账号未开放定时任务权限",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )
        return None

    # 1. schedule_task_create (read_only=False, is_terminal=False)
    async def handle_schedule_task_create(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        denied = _guard("schedule_task_create", ctx)
        if denied is not None:
            return denied
        assert scheduler_store is not None

        title = str(args.get("title") or "").strip()
        reminder_text = str(args.get("reminder_text") or "").strip()
        if not title or not reminder_text:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_create",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "missing_required_fields",
                        "message": "title 和 reminder_text 均不能为空",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        mentions, mention_err = _validate_mention_user_ids(
            args.get("mention_user_ids"),
            ctx,
            config,
            default_to_sender=True,
        )
        if mention_err is not None:
            err_msg = (
                "群聊中普通成员仅可@自己，不可代@其他群成员"
                if mention_err == "third_party_mention_forbidden"
                else "mention_user_ids 包含非法QQ号或禁止@的机器人账号"
            )
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_create",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": mention_err,
                        "message": err_msg,
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        sched_cfg = config.scheduler
        schedule_kind = str(args.get("schedule_kind") or "once").strip().lower()
        now_ts = time.time()
        try:
            due_at, recurrence_rule = parse_schedule_spec(
                now_ts=now_ts,
                timezone_offset_hours=sched_cfg.timezone_offset_hours,
                schedule_kind=schedule_kind,
                trigger_at=args.get("trigger_at"),
                delay_seconds=args.get("delay_seconds"),
                weekdays=args.get("weekdays"),
                interval_seconds=args.get("interval_seconds"),
                min_delay_seconds=sched_cfg.min_delay_seconds,
                max_horizon_days=sched_cfg.max_horizon_days,
            )
        except ValueError as exc:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_create",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "invalid_schedule",
                        "message": str(exc),
                        "now_local": format_local_timestamp(now_ts, sched_cfg.timezone_offset_hours),
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        raw_max_fires = args.get("max_fires")
        max_fires: int | None = None
        if raw_max_fires is not None:
            if isinstance(raw_max_fires, bool):
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_create",
                    output=json.dumps(
                        {"ok": False, "error": "invalid_max_fires", "message": "max_fires 必须为正整数"},
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )
            try:
                max_fires = int(raw_max_fires)
                if max_fires < 1:
                    raise ValueError
            except (TypeError, ValueError):
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_create",
                    output=json.dumps(
                        {"ok": False, "error": "invalid_max_fires", "message": "max_fires 必须为正整数"},
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )

        creator_role: SenderRole = "owner" if ctx.sender_role == "owner" else "human"
        dry_run_only = bool(
            ctx.dry_run
            or ctx.extra.get("dry_run")
            or ctx.session_key.chat_id.startswith("sandbox_")
        )
        try:
            task = scheduler_store.create_task(
                session_key=ctx.session_key,
                creator_user_id=ctx.sender_id,
                creator_name=ctx.sender_name or ctx.sender_id,
                creator_role=creator_role,
                title=title,
                reminder_text=reminder_text,
                due_at=due_at,
                schedule_kind=schedule_kind,  # type: ignore[arg-type]
                timezone_offset_hours=sched_cfg.timezone_offset_hours,
                recurrence_rule=recurrence_rule,
                mention_user_ids=mentions,
                max_fires=max_fires,
                dry_run_only=dry_run_only,
                max_active_per_session=sched_cfg.max_active_tasks_per_session,
                max_active_total=sched_cfg.max_active_tasks_total,
                now_ts=now_ts,
            )
        except ValueError as exc:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_create",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_limit_exceeded",
                        "message": str(exc),
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        _notify_changed()
        payload = {
            "ok": True,
            "task_id": task.task_id,
            "due_at": task.due_at,
            "due_at_local": task.due_at_local_str(),
            "schedule_kind": task.schedule_kind,
            "mention_user_ids": list(task.mention_user_ids),
            "dry_run_only": task.dry_run_only,
            "task": task.to_api_dict(),
        }
        return ToolExecutionResult(
            tool_call_id="",
            name="schedule_task_create",
            output=json.dumps(payload, ensure_ascii=False),
            is_error=False,
            payload=payload,
        )

    registry.register(
        LLMToolSpec(
            name="schedule_task_create",
            description=(
                "为当前会话创建一条持久化定时提醒/定时任务（支持 once/daily/weekly/interval）。"
                "时间必须锚定当前 <turn_context> 的本地时间与星期；创建后落盘 SQLite，到点自动唤醒回复。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "简短任务标题（如“早间喝水提醒”）"},
                    "reminder_text": {"type": "string", "description": "到点时需要提醒的具体内容"},
                    "schedule_kind": {
                        "type": "string",
                        "enum": ["once", "daily", "weekly", "interval"],
                        "description": "调度类型：once=单次（默认），daily=每日，weekly=每周指定星期，interval=固定间隔",
                    },
                    "trigger_at": {
                        "type": "string",
                        "description": "目标触发时间，如 '2026-12-20 08:00'、'2026-12-20T08:00:00+08:00'，或 daily/weekly 的 '08:00'",
                    },
                    "delay_seconds": {
                        "type": "number",
                        "description": "可选：相对当前时间的延迟秒数（如 300 表示5分钟后；适用于 once 或 interval 首次触发）",
                    },
                    "weekdays": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 7},
                        "description": "仅 weekly 使用：每周触发的星期列表（1=周一 … 7=周日）",
                    },
                    "interval_seconds": {
                        "type": "number",
                        "description": "仅 interval 使用：循环间隔秒数（至少60秒）",
                    },
                    "mention_user_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：群聊到点时需 @ 的真人 QQ 号列表（群聊省略时默认 @ 发起人；严禁填写机器人QQ；私聊自动为空）",
                    },
                    "max_fires": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "可选：重复任务的最大触发次数上限",
                    },
                },
                "required": ["title", "reminder_text"],
            },
            read_only=False,
            is_terminal=False,
        ),
        handle_schedule_task_create,
    )

    # 2. schedule_task_list (read_only=True, is_terminal=False)
    async def handle_schedule_task_list(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        denied = _guard("schedule_task_list", ctx)
        if denied is not None:
            return denied
        assert scheduler_store is not None

        raw_status = str(args.get("status") or "pending").strip().lower()
        limit = max(1, min(50, int(args.get("limit") or 20)))
        if raw_status == "pending":
            tasks = scheduler_store.list_tasks(
                session_key=ctx.session_key,
                statuses=["pending", "firing"],
                limit=limit,
            )
        elif raw_status == "all":
            tasks = scheduler_store.list_tasks(
                session_key=ctx.session_key,
                limit=limit,
            )
        else:
            tasks = scheduler_store.list_tasks(
                session_key=ctx.session_key,
                status=raw_status,
                limit=limit,
            )

        now_local = format_local_timestamp(time.time(), config.scheduler.timezone_offset_hours)
        payload = {
            "ok": True,
            "session_key": ctx.session_key.canonical,
            "status_filter": raw_status,
            "now_local": now_local,
            "count": len(tasks),
            "tasks": [t.to_api_dict() for t in tasks],
        }
        return ToolExecutionResult(
            tool_call_id="",
            name="schedule_task_list",
            output=json.dumps(payload, ensure_ascii=False),
            is_error=False,
            payload=payload,
        )

    registry.register(
        LLMToolSpec(
            name="schedule_task_list",
            description="查询当前会话已创建的定时任务与提醒列表（严格隔离，仅可见本会话任务）。",
            parameters={
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["pending", "all", "completed", "cancelled", "expired", "failed"],
                        "description": "过滤状态：默认 pending（待执行），all=全部历史",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "description": "最多返回条数（默认20）",
                    },
                },
            },
            read_only=True,
            is_terminal=False,
        ),
        handle_schedule_task_list,
    )

    # 3. schedule_task_update (read_only=False, is_terminal=False)
    async def handle_schedule_task_update(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        denied = _guard("schedule_task_update", ctx)
        if denied is not None:
            return denied
        assert scheduler_store is not None

        task_id = str(args.get("task_id") or "").strip()
        if not task_id:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps({"ok": False, "error": "missing_task_id"}, ensure_ascii=False),
                is_error=True,
            )

        existing = scheduler_store.get_task(task_id)
        if existing is None or existing.session_key.canonical != ctx.session_key.canonical:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_not_found",
                        "task_id": task_id,
                        "message": "当前会话中未找到该定时任务",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )
        if not _is_verified_owner(ctx, config) and existing.creator_user_id != str(ctx.sender_id or "").strip():
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_owner_mismatch",
                        "task_id": task_id,
                        "message": "只能修改或取消自己创建的定时任务（群内主人可管理全部任务）",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )
        if existing.status != "pending":
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_not_editable",
                        "task_id": task_id,
                        "status": existing.status,
                        "message": f"状态为 {existing.status} 的任务无法修改",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        update_kwargs: dict[str, Any] = {}
        if args.get("title") is not None:
            t_val = str(args["title"]).strip()
            if not t_val:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_update",
                    output=json.dumps({"ok": False, "error": "empty_title"}, ensure_ascii=False),
                    is_error=True,
                )
            update_kwargs["title"] = t_val
        if args.get("reminder_text") is not None:
            r_val = str(args["reminder_text"]).strip()
            if not r_val:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_update",
                    output=json.dumps({"ok": False, "error": "empty_reminder_text"}, ensure_ascii=False),
                    is_error=True,
                )
            update_kwargs["reminder_text"] = r_val

        if "mention_user_ids" in args and args["mention_user_ids"] is not None:
            mentions, mention_err = _validate_mention_user_ids(
                args["mention_user_ids"],
                ctx,
                config,
                default_to_sender=True,
            )
            if mention_err is not None:
                err_msg = (
                    "群聊中普通成员仅可@自己，不可代@其他群成员"
                    if mention_err == "third_party_mention_forbidden"
                    else "mention_user_ids 包含非法QQ号或禁止@的机器人账号"
                )
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_update",
                    output=json.dumps(
                        {
                            "ok": False,
                            "error": mention_err,
                            "message": err_msg,
                        },
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )
            update_kwargs["mention_user_ids"] = mentions

        if "max_fires" in args:
            raw_mf = args["max_fires"]
            if raw_mf is None:
                update_kwargs["max_fires"] = None
            elif isinstance(raw_mf, bool):
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_update",
                    output=json.dumps({"ok": False, "error": "invalid_max_fires"}, ensure_ascii=False),
                    is_error=True,
                )
            else:
                try:
                    mf = int(raw_mf)
                    if mf < 1:
                        raise ValueError
                except (TypeError, ValueError):
                    return ToolExecutionResult(
                        tool_call_id="",
                        name="schedule_task_update",
                        output=json.dumps({"ok": False, "error": "invalid_max_fires"}, ensure_ascii=False),
                        is_error=True,
                    )
                update_kwargs["max_fires"] = mf

        has_sched_change = any(
            args.get(k) is not None
            for k in ("schedule_kind", "trigger_at", "delay_seconds", "weekdays", "interval_seconds")
        )
        if has_sched_change:
            sched_cfg = config.scheduler
            new_kind = str(args.get("schedule_kind") or existing.schedule_kind).strip().lower()
            eff_weekdays = (
                args.get("weekdays")
                if args.get("weekdays") is not None
                else existing.recurrence_rule.get("weekdays")
            )
            eff_interval = (
                args.get("interval_seconds")
                if args.get("interval_seconds") is not None
                else existing.recurrence_rule.get("interval_seconds")
            )
            eff_trigger_at = args.get("trigger_at")
            if (
                eff_trigger_at is None
                and args.get("delay_seconds") is None
                and new_kind in ("daily", "weekly")
                and "hour" in existing.recurrence_rule
                and "minute" in existing.recurrence_rule
            ):
                sec = int(existing.recurrence_rule.get("second", 0))
                eff_trigger_at = (
                    f"{int(existing.recurrence_rule['hour']):02d}:{int(existing.recurrence_rule['minute']):02d}"
                    + (f":{sec:02d}" if sec else "")
                )
            now_ts = time.time()
            try:
                due_at, recurrence_rule = parse_schedule_spec(
                    now_ts=now_ts,
                    timezone_offset_hours=sched_cfg.timezone_offset_hours,
                    schedule_kind=new_kind,
                    trigger_at=eff_trigger_at,
                    delay_seconds=args.get("delay_seconds"),
                    weekdays=eff_weekdays,
                    interval_seconds=eff_interval,
                    min_delay_seconds=sched_cfg.min_delay_seconds,
                    max_horizon_days=sched_cfg.max_horizon_days,
                )
            except ValueError as exc:
                return ToolExecutionResult(
                    tool_call_id="",
                    name="schedule_task_update",
                    output=json.dumps(
                        {
                            "ok": False,
                            "error": "invalid_schedule",
                            "message": str(exc),
                            "now_local": format_local_timestamp(now_ts, sched_cfg.timezone_offset_hours),
                        },
                        ensure_ascii=False,
                    ),
                    is_error=True,
                )
            update_kwargs["schedule_kind"] = new_kind
            update_kwargs["due_at"] = due_at
            update_kwargs["recurrence_rule"] = recurrence_rule
            update_kwargs["timezone_offset_hours"] = sched_cfg.timezone_offset_hours

        if not update_kwargs:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps(
                    {"ok": False, "error": "no_fields_to_update", "message": "未提供需要修改的字段"},
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        try:
            updated = scheduler_store.update_task(
                task_id,
                session_key=ctx.session_key,
                **update_kwargs,
            )
        except ValueError as exc:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps({"ok": False, "error": "update_failed", "message": str(exc)}, ensure_ascii=False),
                is_error=True,
            )

        if updated is None:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_update",
                output=json.dumps({"ok": False, "error": "task_not_found", "task_id": task_id}, ensure_ascii=False),
                is_error=True,
            )

        _notify_changed()
        payload = {
            "ok": True,
            "task_id": updated.task_id,
            "due_at": updated.due_at,
            "due_at_local": updated.due_at_local_str(),
            "task": updated.to_api_dict(),
        }
        return ToolExecutionResult(
            tool_call_id="",
            name="schedule_task_update",
            output=json.dumps(payload, ensure_ascii=False),
            is_error=False,
            payload=payload,
        )

    registry.register(
        LLMToolSpec(
            name="schedule_task_update",
            description="修改当前会话中一条待执行（pending）定时任务的标题、内容、触发时间、重复规则或群聊@目标。",
            parameters={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "要修改的任务 ID"},
                    "title": {"type": "string", "description": "可选：新的任务标题"},
                    "reminder_text": {"type": "string", "description": "可选：新的提醒内容"},
                    "schedule_kind": {
                        "type": "string",
                        "enum": ["once", "daily", "weekly", "interval"],
                        "description": "可选：新的调度类型",
                    },
                    "trigger_at": {"type": "string", "description": "可选：新的触发时间"},
                    "delay_seconds": {"type": "number", "description": "可选：新的相对延迟秒数"},
                    "weekdays": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 1, "maximum": 7},
                        "description": "可选：新的每周触发星期（1..7）",
                    },
                    "interval_seconds": {"type": "number", "description": "可选：新的间隔秒数（>=60）"},
                    "mention_user_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：群聊新的 @ 真人 QQ 号列表（私聊自动为空）",
                    },
                    "max_fires": {"type": "integer", "minimum": 1, "description": "可选：新的最大触发次数"},
                },
                "required": ["task_id"],
            },
            read_only=False,
            is_terminal=False,
        ),
        handle_schedule_task_update,
    )

    # 4. schedule_task_cancel (read_only=False, is_terminal=False)
    async def handle_schedule_task_cancel(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
        denied = _guard("schedule_task_cancel", ctx)
        if denied is not None:
            return denied
        assert scheduler_store is not None

        task_id = str(args.get("task_id") or "").strip()
        reason = str(args.get("reason") or "cancelled_by_user").strip()
        if not task_id:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_cancel",
                output=json.dumps({"ok": False, "error": "missing_task_id"}, ensure_ascii=False),
                is_error=True,
            )

        existing = scheduler_store.get_task(task_id)
        if existing is None or existing.session_key.canonical != ctx.session_key.canonical:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_cancel",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_not_found",
                        "task_id": task_id,
                        "message": "当前会话中未找到该定时任务",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )
        if not _is_verified_owner(ctx, config) and existing.creator_user_id != str(ctx.sender_id or "").strip():
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_cancel",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_owner_mismatch",
                        "task_id": task_id,
                        "message": "只能修改或取消自己创建的定时任务（群内主人可管理全部任务）",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        cancelled = scheduler_store.cancel_task(
            task_id,
            session_key=ctx.session_key,
            reason=reason,
        )
        if cancelled is None:
            return ToolExecutionResult(
                tool_call_id="",
                name="schedule_task_cancel",
                output=json.dumps(
                    {
                        "ok": False,
                        "error": "task_not_cancellable",
                        "task_id": task_id,
                        "status": existing.status,
                        "message": f"状态为 {existing.status} 的任务无需或无法取消",
                    },
                    ensure_ascii=False,
                ),
                is_error=True,
            )

        _notify_changed()
        payload = {
            "ok": True,
            "task_id": cancelled.task_id,
            "status": cancelled.status,
            "task": cancelled.to_api_dict(),
        }
        return ToolExecutionResult(
            tool_call_id="",
            name="schedule_task_cancel",
            output=json.dumps(payload, ensure_ascii=False),
            is_error=False,
            payload=payload,
        )

    registry.register(
        LLMToolSpec(
            name="schedule_task_cancel",
            description="取消当前会话中一条待执行的定时提醒或定时任务。",
            parameters={
                "type": "object",
                "properties": {
                    "task_id": {"type": "string", "description": "要取消的任务 ID（可先通过 schedule_task_list 查询）"},
                    "reason": {"type": "string", "description": "可选：取消原因"},
                },
                "required": ["task_id"],
            },
            read_only=False,
            is_terminal=False,
        ),
        handle_schedule_task_cancel,
    )


__all__ = ["register_scheduler_tools"]

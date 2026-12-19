"""Persistent SQLite scheduled-task store, fail-closed ACL guards, and schedule parser."""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from fish_harness.config import HarnessConfig
from fish_harness.store.db import HarnessDB
from fish_harness.types import (
    ScheduleKind,
    ScheduledTask,
    ScheduledTaskStatus,
    SenderRole,
    SessionKey,
    format_local_timestamp,
)

_TIME_ONLY_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_VALID_SCHEDULE_KINDS = frozenset({"once", "daily", "weekly", "interval"})
_UNSET: Any = object()


def check_scheduler_permission(
    config: HarnessConfig,
    *,
    session_key: SessionKey | str,
    sender_id: str,
    sender_role: str,
    is_context_only: bool = False,
    is_scheduled_trigger: bool = False,
) -> tuple[bool, str]:
    """Fail-closed ACL check for creating, listing, editing, cancelling, or delivering scheduled tasks."""
    sched_cfg = config.scheduler
    if not sched_cfg.enabled:
        return False, "scheduler_disabled"
    if is_scheduled_trigger:
        return False, "nested_schedule_forbidden"
    if is_context_only:
        return False, "context_only_forbidden"

    try:
        sk = SessionKey.parse(session_key)
    except ValueError:
        return False, "invalid_session_key"

    uid = str(sender_id or "").strip()
    role = str(sender_role or "").strip().lower()
    group_id = sk.chat_id if sk.is_group else None

    if (
        role in ("peer_bot", "self", "system")
        or (uid and config.bot_qq and uid == str(config.bot_qq).strip())
        or (uid and (config.is_peer_bot(uid, group_id) or config.is_peer_bot(uid)))
    ):
        return False, "peer_bot_forbidden"

    if sk.is_private:
        target_uid = str(sk.chat_id or "").strip()
        if (config.bot_qq and target_uid == str(config.bot_qq).strip()) or config.is_peer_bot(target_uid):
            return False, "peer_bot_forbidden"

    if not uid:
        return False, "missing_sender_id"
    if role not in ("owner", "human"):
        return False, "invalid_sender_role"

    allowed_uids = {str(x).strip() for x in sched_cfg.allowed_user_ids if str(x).strip()}
    if allowed_uids and uid not in allowed_uids:
        return False, "user_not_in_allowlist"

    owner_qq = str(config.owner_qq or "").strip()
    is_verified_owner = bool(owner_qq) and role == "owner" and uid == owner_qq
    if sk.is_private:
        is_verified_owner = is_verified_owner and (
            sk.chat_id == owner_qq or sk.chat_id.startswith("sandbox_")
        )

    if sk.is_private:
        if is_verified_owner:
            scope = "owner_private"
            allowed = bool(sched_cfg.allow_owner_private)
        else:
            scope = "human_private"
            allowed = bool(sched_cfg.allow_human_private)
    else:
        if is_verified_owner:
            scope = "owner_group"
            allowed = bool(sched_cfg.allow_owner_group)
        else:
            scope = "human_group"
            allowed = bool(sched_cfg.allow_human_group)

    if not allowed:
        return False, f"scope_not_allowed:{scope}"
    return True, "allowed"


def is_task_delivery_authorized(
    task: ScheduledTask,
    config: HarnessConfig,
) -> tuple[bool, str]:
    """Re-validate config ACL before firing a persisted scheduled task."""
    if task.session_key.is_private:
        target_uid = str(task.session_key.chat_id or "").strip()
        if (config.bot_qq and target_uid == str(config.bot_qq).strip()) or config.is_peer_bot(target_uid):
            return False, "peer_bot_forbidden"
    return check_scheduler_permission(
        config,
        session_key=task.session_key,
        sender_id=task.creator_user_id,
        sender_role=task.creator_role,
        is_context_only=False,
        is_scheduled_trigger=False,
    )


def _validate_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not boolean")
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a valid number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{name} must be a finite number")
    return num


def _parse_datetime_str(raw: str, tz: timezone) -> datetime:
    text = str(raw or "").strip().replace("：", ":")
    if not text:
        raise ValueError("trigger_at cannot be empty")
    if _DATE_ONLY_RE.fullmatch(text):
        raise ValueError("trigger_at must include a time (e.g. 'YYYY-MM-DD HH:MM' or ISO-8601)")
    iso_candidate = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(
            f"Invalid trigger_at format {raw!r}; expected ISO-8601 like '2026-12-20T08:00:00+08:00' or '2026-12-20 08:00'"
        ) from exc
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _parse_time_of_day(raw: str, tz: timezone) -> tuple[int, int, int, datetime | None]:
    text = str(raw or "").strip().replace("：", ":")
    if not text:
        raise ValueError("trigger_at time is required for recurring schedule")
    match = _TIME_ONLY_RE.fullmatch(text)
    if match:
        hour = int(match.group(1))
        minute = int(match.group(2))
        second = int(match.group(3) or 0)
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
            raise ValueError(f"Time of day out of range: {raw!r}")
        return hour, minute, second, None
    dt = _parse_datetime_str(text, tz)
    return dt.hour, dt.minute, dt.second, dt


def parse_schedule_spec(
    *,
    now_ts: float,
    timezone_offset_hours: float = 8.0,
    schedule_kind: str = "once",
    trigger_at: str | None = None,
    delay_seconds: float | None = None,
    weekdays: Sequence[int] | None = None,
    interval_seconds: float | None = None,
    min_delay_seconds: float = 10.0,
    max_horizon_days: int = 365,
) -> tuple[float, dict[str, Any]]:
    """Parse and validate schedule arguments into ``(due_at, recurrence_rule)``."""
    now = _validate_finite_number(now_ts, "now_ts")
    offset_hours = _validate_finite_number(timezone_offset_hours, "timezone_offset_hours")
    min_delay = max(0.0, _validate_finite_number(min_delay_seconds, "min_delay_seconds"))
    max_days = max(1, int(max_horizon_days))
    max_ts = now + float(max_days) * 86400.0
    tz = timezone(timedelta(hours=offset_hours))
    now_dt = datetime.fromtimestamp(now, tz=tz)
    now_local = format_local_timestamp(now, offset_hours)

    kind = str(schedule_kind or "once").strip().lower()
    if kind not in _VALID_SCHEDULE_KINDS:
        raise ValueError(
            f"Unsupported schedule_kind {schedule_kind!r}; expected one of once, daily, weekly, interval"
        )

    trig_str = str(trigger_at or "").strip() if trigger_at is not None else ""

    if kind == "once":
        if not trig_str and delay_seconds is None:
            raise ValueError("One-time schedule requires either trigger_at or delay_seconds")
        if trig_str and delay_seconds is not None:
            raise ValueError("Provide either trigger_at or delay_seconds for a one-time schedule, not both")

        if delay_seconds is not None:
            delay = _validate_finite_number(delay_seconds, "delay_seconds")
            if delay <= 0:
                raise ValueError(
                    f"delay_seconds ({delay}s) must be positive; current local time is {now_local}"
                )
            if delay < min_delay:
                raise ValueError(
                    f"delay_seconds ({delay}s) is below min_delay_seconds ({min_delay}s); current local time is {now_local}"
                )
            due_at = now + delay
        else:
            dt = _parse_datetime_str(trig_str, tz)
            due_at = dt.timestamp()
            if due_at <= now:
                raise ValueError(
                    f"trigger_at ({format_local_timestamp(due_at, offset_hours)}) is in the past; "
                    f"current local time is {now_local}"
                )
            if due_at < now + min_delay:
                raise ValueError(
                    f"trigger_at ({format_local_timestamp(due_at, offset_hours)}) must be at least "
                    f"{min_delay:.0f}s in the future; current local time is {now_local}"
                )

        if due_at > max_ts:
            raise ValueError(
                f"trigger_at ({format_local_timestamp(due_at, offset_hours)}) exceeds max_horizon_days "
                f"({max_days} days); current local time is {now_local}"
            )
        return float(due_at), {}

    if kind == "daily":
        if not trig_str:
            raise ValueError("Daily schedule requires trigger_at (e.g. '08:00' or ISO datetime)")
        hour, minute, second, full_dt = _parse_time_of_day(trig_str, tz)
        rule: dict[str, Any] = {"hour": hour, "minute": minute}
        if second:
            rule["second"] = second

        if full_dt is not None and full_dt.timestamp() >= now + min_delay:
            due_at = full_dt.timestamp()
        else:
            due_at = None
            for day_offset in range(0, 3):
                d = now_dt.date() + timedelta(days=day_offset)
                cand = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=tz)
                if cand.timestamp() >= now + min_delay:
                    due_at = cand.timestamp()
                    break
            assert due_at is not None

        if due_at > max_ts:
            raise ValueError(
                f"trigger_at ({format_local_timestamp(due_at, offset_hours)}) exceeds max_horizon_days "
                f"({max_days} days); current local time is {now_local}"
            )
        return float(due_at), rule

    if kind == "weekly":
        if not weekdays:
            raise ValueError("Weekly schedule requires non-empty weekdays list (1=Mon .. 7=Sun)")
        norm_days: list[int] = []
        for raw_d in weekdays:
            if isinstance(raw_d, bool) or isinstance(raw_d, float):
                raise ValueError(f"Invalid weekday {raw_d!r}; expected integer 1..7 (Mon=1..Sun=7)")
            try:
                day_int = int(raw_d)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid weekday {raw_d!r}; expected integer 1..7") from exc
            if not (1 <= day_int <= 7):
                raise ValueError(f"Weekday {day_int} out of range; expected 1..7 (Mon=1..Sun=7)")
            if day_int not in norm_days:
                norm_days.append(day_int)
        norm_days.sort()

        if not trig_str:
            raise ValueError("Weekly schedule requires trigger_at (e.g. '09:00' or ISO datetime)")
        hour, minute, second, full_dt = _parse_time_of_day(trig_str, tz)
        rule = {"weekdays": norm_days, "hour": hour, "minute": minute}
        if second:
            rule["second"] = second

        if (
            full_dt is not None
            and full_dt.isoweekday() in norm_days
            and full_dt.timestamp() >= now + min_delay
        ):
            due_at = full_dt.timestamp()
        else:
            start_date = (
                full_dt.date()
                if (full_dt is not None and full_dt.timestamp() >= now + min_delay)
                else now_dt.date()
            )
            due_at = None
            for day_offset in range(0, 9):
                d = start_date + timedelta(days=day_offset)
                if d.isoweekday() not in norm_days:
                    continue
                cand = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=tz)
                if cand.timestamp() >= now + min_delay:
                    due_at = cand.timestamp()
                    break
            assert due_at is not None

        if due_at > max_ts:
            raise ValueError(
                f"trigger_at ({format_local_timestamp(due_at, offset_hours)}) exceeds max_horizon_days "
                f"({max_days} days); current local time is {now_local}"
            )
        return float(due_at), rule

    # kind == "interval"
    if interval_seconds is None:
        raise ValueError("Interval schedule requires interval_seconds")
    iv = _validate_finite_number(interval_seconds, "interval_seconds")
    min_iv = max(60.0, min_delay)
    if iv < min_iv:
        raise ValueError(f"interval_seconds ({iv}s) must be at least {min_iv:.0f}s")
    if iv > float(max_days) * 86400.0:
        raise ValueError(f"interval_seconds ({iv}s) exceeds max_horizon_days ({max_days} days)")
    rule = {"interval_seconds": float(iv)}

    if trig_str and delay_seconds is not None:
        raise ValueError("Provide either trigger_at or delay_seconds for interval first fire, not both")
    if trig_str:
        dt = _parse_datetime_str(trig_str, tz)
        due_at = dt.timestamp()
        if due_at <= now:
            raise ValueError(
                f"trigger_at ({format_local_timestamp(due_at, offset_hours)}) is in the past; "
                f"current local time is {now_local}"
            )
        if due_at < now + min_delay:
            raise ValueError(
                f"trigger_at must be at least {min_delay:.0f}s in the future; current local time is {now_local}"
            )
    elif delay_seconds is not None:
        delay = _validate_finite_number(delay_seconds, "delay_seconds")
        if delay < min_delay:
            raise ValueError(
                f"delay_seconds ({delay}s) is below min_delay_seconds ({min_delay}s); current local time is {now_local}"
            )
        due_at = now + delay
    else:
        due_at = now + iv

    if due_at > max_ts:
        raise ValueError(
            f"First trigger ({format_local_timestamp(due_at, offset_hours)}) exceeds max_horizon_days "
            f"({max_days} days); current local time is {now_local}"
        )
    return float(due_at), rule


def compute_next_due_at(task: ScheduledTask, *, after_ts: float) -> float | None:
    """Compute the next strictly future due timestamp for a recurring task, or ``None``."""
    if task.schedule_kind == "once":
        return None
    if task.max_fires is not None and task.fire_count >= task.max_fires:
        return None

    after = float(after_ts)
    tz = timezone(timedelta(hours=float(task.timezone_offset_hours)))
    rule = task.recurrence_rule or {}
    fallback_dt = datetime.fromtimestamp(float(task.due_at), tz=tz)

    if task.schedule_kind == "daily":
        hour = int(rule.get("hour", fallback_dt.hour))
        minute = int(rule.get("minute", fallback_dt.minute))
        second = int(rule.get("second", fallback_dt.second if "hour" not in rule else 0))
        base_dt = datetime.fromtimestamp(after, tz=tz)
        for day_offset in range(0, 3):
            d = base_dt.date() + timedelta(days=day_offset)
            cand = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=tz)
            if cand.timestamp() > after:
                return float(cand.timestamp())
        return None

    if task.schedule_kind == "weekly":
        raw_days = rule.get("weekdays") or [fallback_dt.isoweekday()]
        norm_days = sorted({int(d) for d in raw_days if 1 <= int(d) <= 7})
        if not norm_days:
            norm_days = [fallback_dt.isoweekday()]
        hour = int(rule.get("hour", fallback_dt.hour))
        minute = int(rule.get("minute", fallback_dt.minute))
        second = int(rule.get("second", fallback_dt.second if "hour" not in rule else 0))
        base_dt = datetime.fromtimestamp(after, tz=tz)
        for day_offset in range(0, 9):
            d = base_dt.date() + timedelta(days=day_offset)
            if d.isoweekday() not in norm_days:
                continue
            cand = datetime(d.year, d.month, d.day, hour, minute, second, tzinfo=tz)
            if cand.timestamp() > after:
                return float(cand.timestamp())
        return None

    if task.schedule_kind == "interval":
        try:
            iv = float(rule.get("interval_seconds") or 0.0)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(iv) or iv <= 0.0:
            return None
        anchor = float(task.due_at)
        if anchor <= after:
            steps = int((after - anchor) // iv) + 1
            next_ts = anchor + steps * iv
        else:
            next_ts = anchor
        while next_ts <= after:
            next_ts += iv
        return float(next_ts)

    return None


def _row_to_task(row: sqlite3.Row) -> ScheduledTask:
    try:
        mentions = json.loads(row["mention_user_ids_json"] or "[]")
        if not isinstance(mentions, list):
            mentions = []
    except Exception:
        mentions = []
    try:
        rule = json.loads(row["recurrence_rule_json"] or "{}")
        if not isinstance(rule, dict):
            rule = {}
    except Exception:
        rule = {}
    return ScheduledTask(
        task_id=str(row["task_id"]),
        session_key=SessionKey.parse(str(row["session_key"])),
        creator_user_id=str(row["creator_user_id"]),
        creator_name=str(row["creator_name"] or ""),
        creator_role=str(row["creator_role"] or "owner"),  # type: ignore[arg-type]
        title=str(row["title"]),
        reminder_text=str(row["reminder_text"]),
        mention_user_ids=[str(u).strip() for u in mentions if str(u).strip()],
        schedule_kind=str(row["schedule_kind"] or "once"),  # type: ignore[arg-type]
        due_at=float(row["due_at"]),
        timezone_offset_hours=float(row["timezone_offset_hours"]),
        recurrence_rule=rule,
        status=str(row["status"] or "pending"),  # type: ignore[arg-type]
        fire_count=int(row["fire_count"] or 0),
        max_fires=int(row["max_fires"]) if row["max_fires"] is not None else None,
        last_fired_at=float(row["last_fired_at"]) if row["last_fired_at"] is not None else None,
        last_trace_id=str(row["last_trace_id"] or ""),
        last_error=str(row["last_error"] or ""),
        dry_run_only=bool(row["dry_run_only"]),
        created_at=float(row["created_at"]),
        updated_at=float(row["updated_at"]),
    )


def _clean_mentions_for_session(
    session_key: SessionKey,
    mention_user_ids: Sequence[str] | None,
) -> list[str]:
    if session_key.is_private or not mention_user_ids:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for raw in mention_user_ids:
        s = str(raw or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


class ScheduledTaskStore:
    """Thread-safe SQLite store backing persistent scheduled tasks and atomic claiming."""

    def __init__(self, db: HarnessDB) -> None:
        self.db = db

    def create_task(
        self,
        *,
        session_key: SessionKey | str,
        creator_user_id: str,
        creator_name: str = "",
        creator_role: SenderRole = "owner",
        title: str,
        reminder_text: str,
        due_at: float,
        schedule_kind: ScheduleKind = "once",
        timezone_offset_hours: float = 8.0,
        recurrence_rule: dict[str, Any] | None = None,
        mention_user_ids: Sequence[str] | None = None,
        max_fires: int | None = None,
        dry_run_only: bool = False,
        max_active_per_session: int | None = None,
        max_active_total: int | None = None,
        task_id: str | None = None,
        now_ts: float | None = None,
    ) -> ScheduledTask:
        """Persist a new pending scheduled task atomically with optional active quota enforcement."""
        sk = SessionKey.parse(session_key)
        clean_title = str(title or "").strip()[:120]
        clean_text = str(reminder_text or "").strip()[:2000]
        if not clean_title:
            raise ValueError("title must be non-empty")
        if not clean_text:
            raise ValueError("reminder_text must be non-empty")
        uid = str(creator_user_id or "").strip()
        if not uid:
            raise ValueError("creator_user_id must be non-empty")
        if max_fires is not None and int(max_fires) < 1:
            raise ValueError("max_fires must be >= 1")

        mentions = _clean_mentions_for_session(sk, mention_user_ids)
        rule = dict(recurrence_rule or {})
        now = float(time.time() if now_ts is None else now_ts)
        tid = str(task_id or f"tsk_{uuid.uuid4().hex[:12]}").strip()

        with self.db.transaction() as conn:
            if max_active_per_session is not None and int(max_active_per_session) > 0:
                row = conn.execute(
                    """
                    SELECT COUNT(*) AS c
                    FROM scheduled_tasks
                    WHERE session_key = ? AND status IN ('pending', 'firing')
                    """,
                    (sk.canonical,),
                ).fetchone()
                sess_cnt = int(row["c"]) if row else 0
                if sess_cnt >= int(max_active_per_session):
                    raise ValueError(
                        f"session_active_task_limit_reached:{sess_cnt}/{int(max_active_per_session)}"
                    )
            if max_active_total is not None and int(max_active_total) > 0:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM scheduled_tasks WHERE status IN ('pending', 'firing')"
                ).fetchone()
                tot_cnt = int(row["c"]) if row else 0
                if tot_cnt >= int(max_active_total):
                    raise ValueError(
                        f"total_active_task_limit_reached:{tot_cnt}/{int(max_active_total)}"
                    )

            conn.execute(
                """
                INSERT INTO scheduled_tasks (
                    task_id, session_key, creator_user_id, creator_name, creator_role,
                    title, reminder_text, mention_user_ids_json, schedule_kind, due_at,
                    timezone_offset_hours, recurrence_rule_json, status, fire_count,
                    max_fires, last_fired_at, last_trace_id, last_error, dry_run_only,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, ?, NULL, '', '', ?, ?, ?)
                """,
                (
                    tid,
                    sk.canonical,
                    uid,
                    str(creator_name or "").strip()[:120],
                    str(creator_role or "owner"),
                    clean_title,
                    clean_text,
                    json.dumps(mentions, ensure_ascii=False),
                    str(schedule_kind),
                    float(due_at),
                    float(timezone_offset_hours),
                    json.dumps(rule, ensure_ascii=False),
                    int(max_fires) if max_fires is not None else None,
                    1 if dry_run_only else 0,
                    now,
                    now,
                ),
            )
            created_row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
        assert created_row is not None
        return _row_to_task(created_row)

    def get_task(self, task_id: str) -> ScheduledTask | None:
        tid = str(task_id or "").strip()
        if not tid:
            return None
        row = self.db.connect().execute(
            "SELECT * FROM scheduled_tasks WHERE task_id = ?",
            (tid,),
        ).fetchone()
        return _row_to_task(row) if row is not None else None

    def list_tasks(
        self,
        *,
        session_key: SessionKey | str | None = None,
        status: str | None = None,
        statuses: Sequence[str] | None = None,
        include_dry_run: bool = True,
        limit: int = 100,
    ) -> list[ScheduledTask]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_key is not None:
            clauses.append("session_key = ?")
            params.append(SessionKey.parse(session_key).canonical)
        effective_statuses: list[str] = []
        if statuses:
            effective_statuses = [str(s).strip() for s in statuses if str(s).strip()]
        elif status and str(status).strip().lower() != "all":
            effective_statuses = [str(status).strip()]
        if effective_statuses:
            placeholders = ", ".join("?" for _ in effective_statuses)
            clauses.append(f"status IN ({placeholders})")
            params.extend(effective_statuses)
        if not include_dry_run:
            clauses.append("dry_run_only = 0")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        safe_limit = max(1, min(500, int(limit)))
        params.append(safe_limit)

        rows = self.db.connect().execute(
            f"""
            SELECT * FROM scheduled_tasks
            {where_sql}
            ORDER BY
                CASE status
                    WHEN 'pending' THEN 0
                    WHEN 'firing' THEN 1
                    ELSE 2
                END ASC,
                CASE WHEN status IN ('pending', 'firing') THEN due_at ELSE -updated_at END ASC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()
        return [_row_to_task(r) for r in rows]

    def update_task(
        self,
        task_id: str,
        *,
        session_key: SessionKey | str | None = None,
        title: str | None = None,
        reminder_text: str | None = None,
        due_at: float | None = None,
        schedule_kind: ScheduleKind | None = None,
        timezone_offset_hours: float | None = None,
        recurrence_rule: dict[str, Any] | None = None,
        mention_user_ids: Sequence[str] | None = None,
        max_fires: int | None = _UNSET,
        now_ts: float | None = None,
    ) -> ScheduledTask | None:
        """Update editable fields on a pending task (optionally scoped to ``session_key``)."""
        tid = str(task_id or "").strip()
        if not tid:
            return None
        scope_sk = SessionKey.parse(session_key).canonical if session_key is not None else None
        now = float(time.time() if now_ts is None else now_ts)

        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
            if row is None:
                return None
            existing = _row_to_task(row)
            if scope_sk is not None and existing.session_key.canonical != scope_sk:
                return None
            if existing.status != "pending":
                raise ValueError(f"cannot_update_task_in_status:{existing.status}")

            new_title = existing.title
            if title is not None:
                cleaned = str(title).strip()[:120]
                if not cleaned:
                    raise ValueError("title must be non-empty")
                new_title = cleaned

            new_text = existing.reminder_text
            if reminder_text is not None:
                cleaned = str(reminder_text).strip()[:2000]
                if not cleaned:
                    raise ValueError("reminder_text must be non-empty")
                new_text = cleaned

            new_due_at = float(due_at) if due_at is not None else existing.due_at
            new_kind = schedule_kind if schedule_kind is not None else existing.schedule_kind
            new_tz = (
                float(timezone_offset_hours)
                if timezone_offset_hours is not None
                else existing.timezone_offset_hours
            )
            new_rule = dict(recurrence_rule) if recurrence_rule is not None else dict(existing.recurrence_rule)
            new_mentions = (
                _clean_mentions_for_session(existing.session_key, mention_user_ids)
                if mention_user_ids is not None
                else list(existing.mention_user_ids)
            )
            if max_fires is _UNSET:
                new_max_fires = existing.max_fires
            elif max_fires is None:
                new_max_fires = None
            else:
                if int(max_fires) < 1:
                    raise ValueError("max_fires must be >= 1")
                new_max_fires = int(max_fires)

            conn.execute(
                """
                UPDATE scheduled_tasks
                SET title = ?,
                    reminder_text = ?,
                    mention_user_ids_json = ?,
                    schedule_kind = ?,
                    due_at = ?,
                    timezone_offset_hours = ?,
                    recurrence_rule_json = ?,
                    max_fires = ?,
                    updated_at = ?
                WHERE task_id = ? AND status = 'pending'
                """,
                (
                    new_title,
                    new_text,
                    json.dumps(new_mentions, ensure_ascii=False),
                    str(new_kind),
                    new_due_at,
                    new_tz,
                    json.dumps(new_rule, ensure_ascii=False),
                    new_max_fires,
                    now,
                    tid,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
        return _row_to_task(updated_row) if updated_row is not None else None

    def cancel_task(
        self,
        task_id: str,
        *,
        session_key: SessionKey | str | None = None,
        reason: str = "",
        now_ts: float | None = None,
    ) -> ScheduledTask | None:
        """Cancel a pending or firing task (optionally scoped to ``session_key``)."""
        tid = str(task_id or "").strip()
        if not tid:
            return None
        scope_sk = SessionKey.parse(session_key).canonical if session_key is not None else None
        now = float(time.time() if now_ts is None else now_ts)
        reason_str = str(reason or "").strip()[:500]

        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
            if row is None:
                return None
            existing = _row_to_task(row)
            if scope_sk is not None and existing.session_key.canonical != scope_sk:
                return None
            if existing.status not in ("pending", "firing"):
                return None
            conn.execute(
                """
                UPDATE scheduled_tasks
                SET status = 'cancelled',
                    last_error = CASE WHEN ? != '' THEN ? ELSE last_error END,
                    updated_at = ?
                WHERE task_id = ? AND status IN ('pending', 'firing')
                """,
                (reason_str, reason_str, now, tid),
            )
            updated_row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
        return _row_to_task(updated_row) if updated_row is not None else None

    def delete_task(
        self,
        task_id: str,
        *,
        session_key: SessionKey | str | None = None,
    ) -> bool:
        tid = str(task_id or "").strip()
        if not tid:
            return False
        with self.db.transaction() as conn:
            if session_key is not None:
                cur = conn.execute(
                    "DELETE FROM scheduled_tasks WHERE task_id = ? AND session_key = ?",
                    (tid, SessionKey.parse(session_key).canonical),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM scheduled_tasks WHERE task_id = ?",
                    (tid,),
                )
            return int(cur.rowcount or 0) > 0

    def next_pending_due_at(self, *, include_dry_run: bool = False) -> float | None:
        sql = "SELECT MIN(due_at) AS next_due FROM scheduled_tasks WHERE status = 'pending'"
        if not include_dry_run:
            sql += " AND dry_run_only = 0"
        row = self.db.connect().execute(sql).fetchone()
        if row is None or row["next_due"] is None:
            return None
        return float(row["next_due"])

    def recover_stuck_firing(
        self,
        *,
        now_ts: float | None = None,
        misfire_grace_s: float = 3600.0,
    ) -> dict[str, int]:
        """Recover rows stuck in ``firing`` after an unclean process shutdown."""
        now = float(time.time() if now_ts is None else now_ts)
        grace = max(0.0, float(misfire_grace_s))
        counts = {"requeued": 0, "advanced": 0, "expired": 0, "completed": 0}

        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE status = 'firing' ORDER BY due_at ASC"
            ).fetchall()
            for row in rows:
                task = _row_to_task(row)
                overdue_s = now - task.due_at
                if overdue_s > grace:
                    if task.schedule_kind == "once":
                        conn.execute(
                            """
                            UPDATE scheduled_tasks
                            SET status = 'expired',
                                last_error = 'expired_during_recovery',
                                updated_at = ?
                            WHERE task_id = ? AND status = 'firing'
                            """,
                            (now, task.task_id),
                        )
                        counts["expired"] += 1
                    else:
                        next_due = compute_next_due_at(task, after_ts=now)
                        if next_due is not None:
                            conn.execute(
                                """
                                UPDATE scheduled_tasks
                                SET status = 'pending',
                                    due_at = ?,
                                    updated_at = ?
                                WHERE task_id = ? AND status = 'firing'
                                """,
                                (next_due, now, task.task_id),
                            )
                            counts["advanced"] += 1
                        else:
                            conn.execute(
                                """
                                UPDATE scheduled_tasks
                                SET status = 'completed',
                                    updated_at = ?
                                WHERE task_id = ? AND status = 'firing'
                                """,
                                (now, task.task_id),
                            )
                            counts["completed"] += 1
                else:
                    conn.execute(
                        """
                        UPDATE scheduled_tasks
                        SET status = 'pending',
                            updated_at = ?
                        WHERE task_id = ? AND status = 'firing'
                        """,
                        (now, task.task_id),
                    )
                    counts["requeued"] += 1
        return counts

    def claim_due_tasks(
        self,
        *,
        now_ts: float | None = None,
        misfire_grace_s: float = 3600.0,
        limit: int = 10,
        include_dry_run: bool = False,
    ) -> list[ScheduledTask]:
        """Atomically expire/advance stale tasks and claim due tasks into ``status='firing'``."""
        now = float(time.time() if now_ts is None else now_ts)
        grace = max(0.0, float(misfire_grace_s))
        safe_limit = max(1, min(100, int(limit)))
        claimed: list[ScheduledTask] = []

        with self.db.transaction() as conn:
            sql = "SELECT * FROM scheduled_tasks WHERE status = 'pending' AND due_at <= ?"
            if not include_dry_run:
                sql += " AND dry_run_only = 0"
            sql += " ORDER BY due_at ASC"
            rows = conn.execute(sql, (now,)).fetchall()

            for row in rows:
                task = _row_to_task(row)
                overdue_s = now - task.due_at
                if overdue_s > grace:
                    if task.schedule_kind == "once":
                        conn.execute(
                            """
                            UPDATE scheduled_tasks
                            SET status = 'expired',
                                last_error = 'misfire_grace_exceeded',
                                updated_at = ?
                            WHERE task_id = ? AND status = 'pending'
                            """,
                            (now, task.task_id),
                        )
                    else:
                        next_due = compute_next_due_at(task, after_ts=now)
                        if next_due is not None:
                            conn.execute(
                                """
                                UPDATE scheduled_tasks
                                SET due_at = ?,
                                    updated_at = ?
                                WHERE task_id = ? AND status = 'pending'
                                """,
                                (next_due, now, task.task_id),
                            )
                        else:
                            conn.execute(
                                """
                                UPDATE scheduled_tasks
                                SET status = 'completed',
                                    updated_at = ?
                                WHERE task_id = ? AND status = 'pending'
                                """,
                                (now, task.task_id),
                            )
                    continue

                if len(claimed) >= safe_limit:
                    continue

                cur = conn.execute(
                    """
                    UPDATE scheduled_tasks
                    SET status = 'firing', updated_at = ?
                    WHERE task_id = ? AND status = 'pending'
                    """,
                    (now, task.task_id),
                )
                if int(cur.rowcount or 0) == 1:
                    claimed.append(task.model_copy(update={"status": "firing", "updated_at": now}))

        return claimed

    def claim_task_now(
        self,
        task_id: str,
        *,
        now_ts: float | None = None,
        allow_dry_run: bool = True,
    ) -> ScheduledTask | None:
        """Atomically claim a single pending task for immediate manual/dry-run execution."""
        tid = str(task_id or "").strip()
        if not tid:
            return None
        now = float(time.time() if now_ts is None else now_ts)
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
            if row is None:
                return None
            task = _row_to_task(row)
            if task.status != "pending":
                return None
            if task.dry_run_only and not allow_dry_run:
                return None
            cur = conn.execute(
                """
                UPDATE scheduled_tasks
                SET status = 'firing', updated_at = ?
                WHERE task_id = ? AND status = 'pending'
                """,
                (now, tid),
            )
            if int(cur.rowcount or 0) != 1:
                return None
            return task.model_copy(update={"status": "firing", "updated_at": now})

    def mark_fire_succeeded(
        self,
        task_id: str,
        *,
        trace_id: str = "",
        fired_at: float | None = None,
    ) -> ScheduledTask | None:
        """Record a successful fire, advancing recurring tasks or completing one-shot tasks."""
        tid = str(task_id or "").strip()
        if not tid:
            return None
        now = float(time.time() if fired_at is None else fired_at)
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
            if row is None:
                return None
            task = _row_to_task(row)
            # BEGIN IMMEDIATE holds the write lock through the update. A
            # cancellation while queued or in flight must remain terminal.
            if task.status != "firing":
                return task
            new_fire_count = task.fire_count + 1
            probe = task.model_copy(update={"fire_count": new_fire_count})
            next_due = compute_next_due_at(probe, after_ts=now)
            if next_due is not None:
                new_status: ScheduledTaskStatus = "pending"
                new_due_at = next_due
            else:
                new_status = "completed"
                new_due_at = task.due_at

            conn.execute(
                """
                UPDATE scheduled_tasks
                SET status = ?,
                    due_at = ?,
                    fire_count = ?,
                    last_fired_at = ?,
                    last_trace_id = ?,
                    last_error = '',
                    updated_at = ?
                WHERE task_id = ?
                """,
                (
                    new_status,
                    float(new_due_at),
                    new_fire_count,
                    now,
                    str(trace_id or ""),
                    now,
                    tid,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
        return _row_to_task(updated_row) if updated_row is not None else None

    def mark_fire_failed(
        self,
        task_id: str,
        *,
        error: str,
        trace_id: str = "",
        failed_at: float | None = None,
        reschedule_recurring: bool = True,
    ) -> ScheduledTask | None:
        """Record a failed fire; recurring tasks optionally advance to their next future slot."""
        tid = str(task_id or "").strip()
        if not tid:
            return None
        now = float(time.time() if failed_at is None else failed_at)
        err_str = str(error or "unknown_error").strip()[:500]
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
            if row is None:
                return None
            task = _row_to_task(row)
            # BEGIN IMMEDIATE holds the write lock through the update. A
            # cancellation while queued or in flight must remain terminal.
            if task.status != "firing":
                return task
            new_status: ScheduledTaskStatus = "failed"
            new_due_at = task.due_at
            if reschedule_recurring and task.schedule_kind != "once":
                next_due = compute_next_due_at(task, after_ts=now)
                if next_due is not None:
                    new_status = "pending"
                    new_due_at = next_due

            conn.execute(
                """
                UPDATE scheduled_tasks
                SET status = ?,
                    due_at = ?,
                    last_trace_id = ?,
                    last_error = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (
                    new_status,
                    float(new_due_at),
                    str(trace_id or ""),
                    err_str,
                    now,
                    tid,
                ),
            )
            updated_row = conn.execute(
                "SELECT * FROM scheduled_tasks WHERE task_id = ?",
                (tid,),
            ).fetchone()
        return _row_to_task(updated_row) if updated_row is not None else None

    def stats(self) -> dict[str, Any]:
        conn = self.db.connect()
        rows = conn.execute(
            "SELECT status, COUNT(*) AS c FROM scheduled_tasks GROUP BY status"
        ).fetchall()
        by_status = {str(r["status"]): int(r["c"]) for r in rows}
        total = sum(by_status.values())
        live_row = conn.execute(
            "SELECT COUNT(*) AS c FROM scheduled_tasks WHERE status = 'pending' AND dry_run_only = 0"
        ).fetchone()
        dry_row = conn.execute(
            "SELECT COUNT(*) AS c FROM scheduled_tasks WHERE status = 'pending' AND dry_run_only = 1"
        ).fetchone()
        next_due = self.next_pending_due_at(include_dry_run=False)
        return {
            "total": total,
            "pending": by_status.get("pending", 0),
            "firing": by_status.get("firing", 0),
            "completed": by_status.get("completed", 0),
            "cancelled": by_status.get("cancelled", 0),
            "expired": by_status.get("expired", 0),
            "failed": by_status.get("failed", 0),
            "live_pending": int(live_row["c"]) if live_row else 0,
            "dry_run_pending": int(dry_row["c"]) if dry_row else 0,
            "next_due_at": next_due,
        }


__all__ = [
    "ScheduledTaskStore",
    "check_scheduler_permission",
    "compute_next_due_at",
    "is_task_delivery_authorized",
    "parse_schedule_spec",
]

"""Event-driven background scheduler daemon for timed reminders & recurring tasks."""

from __future__ import annotations

import asyncio
import logging
import time
from copy import copy
from typing import Any, Callable

from fish_harness.config import HarnessConfig
from fish_harness.engine.sq_eq import SessionManager
from fish_harness.store.scheduler import (
    ScheduledTaskStore,
    is_task_delivery_authorized,
)
from fish_harness.types import ScheduledTask

logger = logging.getLogger("fish_harness.engine.scheduler")


class SchedulerDaemon:
    """Event-driven asyncio daemon dispatching due scheduled tasks through SessionManager."""

    def __init__(
        self,
        config: HarnessConfig,
        store: ScheduledTaskStore,
        session_manager: SessionManager,
        *,
        telemetry: Any = None,
        clock_fn: Callable[[], float] | None = None,
        on_task_event: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.session_manager = session_manager
        self.telemetry = telemetry
        self._clock_fn = clock_fn or time.time
        self._on_task_event = on_task_event

        self._task: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._running: bool = False

        self._started_at: float | None = None
        self._last_tick_at: float | None = None
        self._ticks_completed: int = 0
        self._fires_succeeded: int = 0
        self._fires_failed: int = 0
        self._fires_revoked: int = 0
        self._last_error: str | None = None

    def _emit_task_event(self, event_name: str, payload: dict[str, Any]) -> None:
        if self._on_task_event is None:
            return
        try:
            self._on_task_event(event_name, payload)
        except Exception:
            pass

    def _record_telemetry(
        self,
        task: ScheduledTask,
        *,
        status: str,
        duration_ms: float,
        trace_id: str = "",
        code: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.telemetry is None or not hasattr(self.telemetry, "record"):
            return
        severity = "error" if status in ("failed", "delivery_failed") else ("warn" if status == "revoked" else "info")
        payload: dict[str, Any] = {
            "task_id": task.task_id,
            "title": task.title,
            "schedule_kind": task.schedule_kind,
            "creator_user_id": task.creator_user_id,
            "creator_role": task.creator_role,
            "dry_run_only": bool(task.dry_run_only),
            "status": status,
            "fire_count": int(task.fire_count),
        }
        if extra:
            payload.update(extra)
        try:
            self.telemetry.record(
                "scheduler.outcome",
                session_key=task.session_key.canonical,
                trace_id=trace_id,
                severity=severity,
                category="scheduler.outcome",
                duration_ms=round(float(duration_ms), 2),
                code=code or status,
                payload=payload,
            )
        except Exception:
            pass

    def acl_summary(self) -> dict[str, Any]:
        scfg = self.config.scheduler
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

    def status(self) -> dict[str, Any]:
        scfg = self.config.scheduler
        try:
            store_stats = self.store.stats()
        except Exception:
            store_stats = {}
        try:
            next_due = self.store.next_pending_due_at(include_dry_run=False)
        except TypeError:
            next_due = self.store.next_pending_due_at()
        except Exception:
            next_due = None

        return {
            "enabled": bool(scfg.enabled),
            "running": bool(self._running),
            "poll_interval_seconds": float(scfg.poll_interval_seconds),
            "misfire_grace_seconds": float(scfg.misfire_grace_seconds),
            "timezone_offset_hours": float(scfg.timezone_offset_hours),
            "fallback_on_llm_error": bool(scfg.fallback_on_llm_error),
            "started_at": self._started_at,
            "next_due_at": next_due,
            "last_tick_at": self._last_tick_at,
            "ticks_completed": self._ticks_completed,
            "fires_succeeded": self._fires_succeeded,
            "fires_failed": self._fires_failed,
            "fires_revoked": self._fires_revoked,
            "last_error": self._last_error,
            "stats": store_stats,
            "acl": self.acl_summary(),
        }

    def wake(self) -> None:
        """Immediately wake the scheduler loop after task create/update/cancel."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if self._loop is not None and running_loop is not self._loop and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._wake_event.set)
                return
            except RuntimeError:
                pass
        self._wake_event.set()

    def start(self) -> None:
        """Recover stuck firing tasks and start the event-driven scheduler loop."""
        if self._task is not None and not self._task.done():
            return
        try:
            recovered = self.store.recover_stuck_firing(
                misfire_grace_s=float(self.config.scheduler.misfire_grace_seconds),
            )
            if isinstance(recovered, dict) and any(recovered.values()):
                logger.info("Recovered stuck firing scheduled task(s) on startup: %s", recovered)
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to recover stuck firing tasks on startup: %s", self._last_error)

        self._stop_event.clear()
        self._wake_event.clear()
        self._running = True
        self._started_at = self._clock_fn()
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        self._task = asyncio.create_task(self._run_loop(), name="fish_harness.scheduler_daemon")

    async def stop(self) -> None:
        """Gracefully stop the background scheduler loop."""
        self._running = False
        self._stop_event.set()
        self._wake_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except BaseException:
                pass
        self._task = None
        self._loop = None

    async def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            # Clear wake_event BEFORE inspecting next_pending_due_at so no wakeup is lost.
            self._wake_event.clear()

            scfg = self.config.scheduler
            poll_cap = max(0.1, float(scfg.poll_interval_seconds))
            if not scfg.enabled:
                wait_s = poll_cap
            else:
                now = self._clock_fn()
                try:
                    next_due = self.store.next_pending_due_at(include_dry_run=False)
                except TypeError:
                    next_due = self.store.next_pending_due_at()
                except Exception as exc:
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    logger.warning("Failed to query next_pending_due_at: %s", self._last_error)
                    next_due = None

                if next_due is None:
                    wait_s = poll_cap
                elif next_due <= now:
                    wait_s = 0.0
                else:
                    wait_s = min(poll_cap, max(0.05, next_due - now))

            if wait_s > 0.0:
                stop_task = asyncio.create_task(self._stop_event.wait())
                wake_task = asyncio.create_task(self._wake_event.wait())
                try:
                    await asyncio.wait(
                        {stop_task, wake_task},
                        timeout=wait_s,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                finally:
                    for t in (stop_task, wake_task):
                        if not t.done():
                            t.cancel()
                            try:
                                await t
                            except BaseException:
                                pass
                if self._stop_event.is_set():
                    break

            if self._stop_event.is_set():
                break

            if not self.config.scheduler.enabled:
                continue

            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning("Scheduler tick failed: %s", self._last_error, exc_info=True)
                await asyncio.sleep(min(1.0, poll_cap))

    async def run_once(
        self,
        *,
        now_ts: float | None = None,
        include_dry_run: bool = False,
    ) -> dict[str, Any]:
        """Claim and execute all currently due scheduled tasks."""
        if not self.config.scheduler.enabled:
            return {
                "claimed": 0,
                "succeeded": 0,
                "failed": 0,
                "revoked": 0,
                "cancelled": 0,
                "skipped": "scheduler_disabled",
                "results": [],
            }

        now = float(now_ts) if now_ts is not None else self._clock_fn()
        claimed = self.store.claim_due_tasks(
            now_ts=now,
            misfire_grace_s=float(self.config.scheduler.misfire_grace_seconds),
            include_dry_run=bool(include_dry_run),
        )

        results: list[dict[str, Any]] = []
        succeeded = 0
        failed = 0
        revoked = 0
        cancelled = 0
        for task in claimed:
            eff_dry_run = True if task.dry_run_only else None
            res = await self._execute_claimed_task(task, dry_run_override=eff_dry_run)
            results.append(res)
            st = res.get("status")
            if st == "succeeded":
                succeeded += 1
            elif st == "cancelled":
                cancelled += 1
            elif st == "revoked":
                revoked += 1
            else:
                failed += 1

        self._last_tick_at = self._clock_fn()
        self._ticks_completed += 1
        return {
            "claimed": len(claimed),
            "succeeded": succeeded,
            "failed": failed,
            "revoked": revoked,
            "cancelled": cancelled,
            "ran_at": self._last_tick_at,
            "results": results,
        }

    async def _preview_task(self, task: ScheduledTask) -> dict[str, Any]:
        """Run an isolated text preview without claiming the task or touching live history."""
        from fish_harness.engine.loop import AgentLoop
        from fish_harness.tools.builtin_actions import register_action_tools
        from fish_harness.tools.registry import ToolRegistry

        allowed, reason = is_task_delivery_authorized(task, self.config)
        if not allowed:
            return {
                "ok": False, "status": "revoked", "reason": reason,
                "task_id": task.task_id, "task": task, "dry_run": True,
            }

        cfg = self.config.with_overrides(
            outbound_enabled=False, bubble_delay_min_s=0.0, bubble_delay_max_s=0.0,
        )
        source = self.session_manager.agent_loop
        actions = ToolRegistry()
        register_action_tools(actions, config=cfg)
        registry = ToolRegistry()
        for name in ("emit_reply", "stay_silent"):
            action = actions.get(name)
            if action and source.tool_registry.has_tool(name):
                registry.register(action.spec, action.handler)
        # Share the provider's HTTP pool and concurrency limits, not its trace sink.
        provider = source.provider
        if getattr(provider, "telemetry", None) is not None:
            provider = copy(provider)
            provider.telemetry = None
        preview = SessionManager(cfg, AgentLoop(cfg, provider, registry.freeze()))
        try:
            outcome = await preview.run_scheduled_task(task, dry_run_override=True)
        except Exception:
            # Provider exceptions can contain credentials or request payloads.
            return {
                "ok": False, "status": "preview_failed", "error": "preview_execution_failed",
                "task_id": task.task_id, "task": task, "dry_run": True,
            }
        finally:
            await preview.close_all()
        trace = outcome.trace
        ok = any(r.get("status") == "dry_run" for r in trace.bubbles_delivered)
        return {
            "ok": ok,
            "status": "preview" if ok else "preview_failed",
            "task_id": task.task_id,
            "task": task,
            "dry_run": True,
            "trace_id": trace.trace_id,
            "trace": trace,
            "action_taken": outcome.action_taken,
            "fallback_used": outcome.action_taken == "scheduled_fallback",
            "bubbles_emitted": trace.bubbles_emitted,
            "bubbles_delivered": trace.bubbles_delivered,
            "error": None if ok else trace.error or outcome.action_taken,
        }

    async def trigger_task_now(
        self,
        task_id: str,
        *,
        dry_run_override: bool | None = None,
    ) -> dict[str, Any]:
        """Preview without side effects on explicit dry run, otherwise claim and execute."""
        if dry_run_override is True:
            pending = self.store.get_task(task_id)
            if pending is not None and pending.status == "pending":
                return await self._preview_task(pending)
            return {"ok": False, "status": "not_found", "error": "task_not_found_or_not_pending", "task_id": task_id}
        now = self._clock_fn()
        task = self.store.claim_task_now(task_id, now_ts=now)
        if task is None:
            return {
                "ok": False,
                "status": "not_found",
                "error": "task_not_found_or_not_pending",
                "task_id": task_id,
            }

        eff_dry_run: bool | None
        if task.dry_run_only or task.session_key.chat_id.startswith("sandbox_"):
            eff_dry_run = True
        else:
            eff_dry_run = dry_run_override

        result = await self._execute_claimed_task(task, dry_run_override=eff_dry_run)
        self.wake()
        return result

    async def _execute_claimed_task(
        self,
        task: ScheduledTask,
        *,
        dry_run_override: bool | None = None,
    ) -> dict[str, Any]:
        def is_current() -> bool:
            current = self.store.get_task(task.task_id)
            return current is not None and current.status == "firing"

        def cancelled() -> dict[str, Any]:
            return {
                "ok": False, "status": "cancelled", "task_id": task.task_id,
                "task": self.store.get_task(task.task_id),
            }

        if not is_current():
            return cancelled()
        t0 = time.perf_counter()
        allowed, auth_reason = is_task_delivery_authorized(task, self.config)
        if not allowed:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            try:
                self.store.cancel_task(task.task_id, reason=f"delivery_revoked:{auth_reason}")
            except TypeError:
                self.store.cancel_task(task.task_id)
            except Exception as exc:
                logger.warning("Failed to cancel revoked task %s: %s", task.task_id, exc)
            self._fires_revoked += 1
            self._record_telemetry(
                task,
                status="revoked",
                duration_ms=duration_ms,
                code=f"revoked:{auth_reason}",
                extra={"reason": auth_reason},
            )
            self._emit_task_event(
                "scheduler_task_revoked",
                {
                    "task_id": task.task_id,
                    "session_key": task.session_key.canonical,
                    "reason": auth_reason,
                },
            )
            return {
                "ok": False,
                "status": "revoked",
                "task_id": task.task_id,
                "reason": auth_reason,
                "task": self.store.get_task(task.task_id),
            }

        try:
            outcome = await self.session_manager.run_scheduled_task(
                task,
                dry_run_override=dry_run_override,
                is_current=is_current,
            )
        except Exception as exc:
            if not is_current():
                return cancelled()
            duration_ms = (time.perf_counter() - t0) * 1000.0
            err_msg = f"{type(exc).__name__}: {exc}"
            updated = self.store.mark_fire_failed(
                task.task_id,
                error=err_msg,
                failed_at=self._clock_fn(),
            )
            if updated is None or updated.status == "cancelled":
                return cancelled()
            self._last_error = err_msg
            self._fires_failed += 1
            self._record_telemetry(
                task,
                status="failed",
                duration_ms=duration_ms,
                code=type(exc).__name__,
                extra={"error": err_msg[:300]},
            )
            self._emit_task_event(
                "scheduler_task_failed",
                {
                    "task_id": task.task_id,
                    "session_key": task.session_key.canonical,
                    "error": err_msg[:200],
                },
            )
            return {
                "ok": False,
                "status": "failed",
                "task_id": task.task_id,
                "error": err_msg,
                "task": updated,
            }

        duration_ms = (time.perf_counter() - t0) * 1000.0
        if not is_current():
            return cancelled()
        receipts = list(outcome.trace.bubbles_delivered or [])
        delivered_ok = any(
            isinstance(r, dict) and r.get("status") in ("sent", "dry_run")
            for r in receipts
        )

        if outcome.action_taken == "error" and not outcome.bubbles:
            err_msg = str(outcome.trace.error or "turn_error")
            updated = self.store.mark_fire_failed(
                task.task_id,
                error=err_msg,
                trace_id=outcome.trace.trace_id,
                failed_at=self._clock_fn(),
            )
            if updated is None or updated.status == "cancelled":
                return cancelled()
            self._last_error = err_msg
            self._fires_failed += 1
            self._record_telemetry(
                task,
                status="failed",
                duration_ms=duration_ms,
                trace_id=outcome.trace.trace_id,
                code="turn_error",
                extra={"error": err_msg[:300], "action_taken": outcome.action_taken},
            )
            self._emit_task_event(
                "scheduler_task_failed",
                {
                    "task_id": task.task_id,
                    "session_key": task.session_key.canonical,
                    "trace_id": outcome.trace.trace_id,
                    "error": err_msg[:200],
                },
            )
            return {
                "ok": False,
                "status": "failed",
                "task_id": task.task_id,
                "trace_id": outcome.trace.trace_id,
                "action_taken": outcome.action_taken,
                "dry_run": bool(outcome.trace.shadow_mode),
                "error": err_msg,
                "task": updated,
                "trace": outcome.trace,
            }

        if not delivered_ok:
            first_err = next(
                (str(r.get("error") or r.get("status")) for r in receipts if isinstance(r, dict)),
                "no_delivery_receipt:" + (outcome.action_taken or "unknown"),
            )
            updated = self.store.mark_fire_failed(
                task.task_id,
                error=first_err,
                trace_id=outcome.trace.trace_id,
                failed_at=self._clock_fn(),
            )
            if updated is None or updated.status == "cancelled":
                return cancelled()
            self._last_error = first_err
            self._fires_failed += 1
            self._record_telemetry(
                task,
                status="delivery_failed",
                duration_ms=duration_ms,
                trace_id=outcome.trace.trace_id,
                code="delivery_failed",
                extra={"error": first_err[:300], "receipts": receipts},
            )
            self._emit_task_event(
                "scheduler_task_failed",
                {
                    "task_id": task.task_id,
                    "session_key": task.session_key.canonical,
                    "trace_id": outcome.trace.trace_id,
                    "error": first_err[:200],
                },
            )
            return {
                "ok": False,
                "status": "delivery_failed",
                "task_id": task.task_id,
                "trace_id": outcome.trace.trace_id,
                "action_taken": outcome.action_taken,
                "dry_run": bool(outcome.trace.shadow_mode),
                "error": first_err,
                "task": updated,
                "trace": outcome.trace,
            }

        fallback_used = outcome.action_taken == "scheduled_fallback"
        updated = self.store.mark_fire_succeeded(
            task.task_id,
            trace_id=outcome.trace.trace_id,
            fired_at=self._clock_fn(),
        )
        if updated is None or updated.status == "cancelled":
            return cancelled()
        self._fires_succeeded += 1
        self._record_telemetry(
            task,
            status="succeeded",
            duration_ms=duration_ms,
            trace_id=outcome.trace.trace_id,
            code="fallback_delivered" if fallback_used else "delivered",
            extra={
                "action_taken": outcome.action_taken,
                "fallback_used": fallback_used,
                "dry_run": bool(outcome.trace.shadow_mode),
                "bubbles_emitted": len(outcome.bubbles),
                "bubbles_delivered": len(receipts),
                "llm_error": str(outcome.trace.error or "")[:200] if outcome.trace.error else "",
            },
        )
        self._emit_task_event(
            "scheduler_task_fired",
            {
                "task_id": task.task_id,
                "session_key": task.session_key.canonical,
                "trace_id": outcome.trace.trace_id,
                "action_taken": outcome.action_taken,
                "fallback_used": fallback_used,
                "dry_run": bool(outcome.trace.shadow_mode),
            },
        )
        return {
            "ok": True,
            "status": "succeeded",
            "task_id": task.task_id,
            "trace_id": outcome.trace.trace_id,
            "action_taken": outcome.action_taken,
            "fallback_used": fallback_used,
            "dry_run": bool(outcome.trace.shadow_mode),
            "bubbles_emitted": list(outcome.trace.bubbles_emitted),
            "bubbles_delivered": receipts,
            "task": updated,
            "trace": outcome.trace,
        }

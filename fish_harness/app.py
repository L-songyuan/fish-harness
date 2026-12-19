"""Top-level FishHarness application wiring and lifecycle orchestration."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import uvicorn

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop, TurnOutcome
from fish_harness.engine.scheduler import SchedulerDaemon
from fish_harness.engine.sleep_time import ConsolidationPayload, SleepTimeDaemon
from fish_harness.engine.sq_eq import (
    DeliveryOutcome,
    OutboundDeliveryWorker,
    SessionManager,
    evaluate_pre_gate,
)
from fish_harness.engine.surface import CompactionManager, SurfaceBuilder
from fish_harness.gui.server import (
    TraceEventBus,
    collect_config_secrets,
    create_gui_app,
)
from fish_harness.importers.maibot import MigrationReport, migrate_from_maibot
from fish_harness.llm.embeddings import OpenAIEmbeddingClient
from fish_harness.llm.provider import DeepSeekProvider
from fish_harness.llm.scheduler import ProviderConcurrencyScheduler
from fish_harness.onebot import OneBotGateway, PeerBotTargetError, encode_forward_nodes
from fish_harness.store.db import HarnessDB
from fish_harness.store.emoji_store import EmojiStore
from fish_harness.store.events import SessionEventStore
from fish_harness.store.memory import MemoryEngine
from fish_harness.store.scheduler import ScheduledTaskStore
from fish_harness.store.telemetry import TelemetryStore
from fish_harness.store.tool_results import ToolResultStore
from fish_harness.tools import LocalBrowserBridge, ToolRegistry, build_default_tool_registry
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
    InboundEvent,
    SessionEvent,
    SessionKey,
    ToolContext,
    TurnTrace,
)
from fish_harness.update_checker import UpdateChecker

logger = logging.getLogger("fish_harness.app")

_PLACEHOLDER_TOKENS = frozenset(
    {
        "",
        "user_uid",
        "uid",
        "user_id",
        "unknown",
        "none",
        "null",
        "n/a",
        "na",
        "无",
        "暂无",
        "未知",
        "待补充",
    }
)
_OWNERSHIP_CLAIM_RE = re.compile(r"(?:是.{0,12}的?主人|主人是|owner\s+of\b)", re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•·]+|\d+[.)、])\s*")


def _is_trivial_claim(fact_key: str, value_text: str) -> bool:
    """Filter empty, placeholder, or subjectless junk claims from Sleep-Time extraction."""
    val = str(value_text or "").strip()
    key = str(fact_key or "").strip()
    if not val:
        return True
    if val.lower() in _PLACEHOLDER_TOKENS or key.lower() in ("user_uid", "placeholder"):
        return True
    core = re.sub(r"[\s\W_]+", "", val)
    if len(core) < 4:
        return True
    # Bare single ASCII token without spaces or CJK (e.g. "lyria4") is a subjectless fragment.
    if val.isascii() and " " not in val and len(val) < 16:
        return True
    return False


def _strip_non_owner_ownership_claims(text: str) -> str:
    """Strip prompt-injected ownership claims from non-owner person profile updates."""
    kept: list[str] = []
    for line in str(text or "").splitlines():
        if _OWNERSHIP_CLAIM_RE.search(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def _merge_profile_summary(
    existing: str,
    delta: str,
    *,
    max_chars: int = 1600,
    max_bullets: int = 12,
) -> tuple[str, bool]:
    """Deduplicate and roll over person profile bullets cleanly without freezing at a hard prefix slice.

    Returns ``(merged_text, was_truncated)`` where ``was_truncated`` indicates whether older
    bullets had to be rolled off or clipped to stay within ``max_bullets`` / ``max_chars``.
    """
    raw_lines: list[str] = []
    for block in (existing or "", delta or ""):
        for line in str(block).splitlines():
            cleaned = line.strip()
            if not cleaned or cleaned.startswith("#"):
                continue
            item = _BULLET_PREFIX_RE.sub("", cleaned).strip()
            if len(item) < 2:
                continue
            raw_lines.append(item)

    if not raw_lines:
        return "", False

    # Deduplicate keeping the latest phrasing/position.
    deduped: list[str] = []
    norm_to_idx: dict[str, int] = {}
    for item in raw_lines:
        norm = re.sub(r"\s+", " ", item).strip().lower()
        if norm in norm_to_idx:
            deduped[norm_to_idx[norm]] = ""
        norm_to_idx[norm] = len(deduped)
        deduped.append(item)
    bullets = [b for b in deduped if b]

    truncated = False
    cap_bullets = max(1, int(max_bullets))
    cap_chars = max(64, int(max_chars))

    if len(bullets) > cap_bullets:
        bullets = bullets[-cap_bullets:]
        truncated = True

    def _render(items: list[str]) -> str:
        return "\n".join(f"- {b}" for b in items)

    rendered = _render(bullets)
    while len(rendered) > cap_chars and len(bullets) > 1:
        bullets.pop(0)
        truncated = True
        rendered = _render(bullets)

    if len(rendered) > cap_chars:
        rendered = rendered[:cap_chars].rstrip()
        truncated = True

    return rendered, truncated


class FishHarnessApp:
    """Top-level coordinator wiring storage, LLM, tools, agent engine, OneBot, Sleep-Time, and Web GUI."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        enable_onebot: bool = True,
        enable_sleep_time: bool = True,
        enable_scheduler: bool = True,
        enable_update_check: bool | None = None,
        provider: DeepSeekProvider | None = None,
        embedding_client: OpenAIEmbeddingClient | None = None,
        tool_registry: ToolRegistry | None = None,
        update_checker: UpdateChecker | None = None,
        ws_connector: Optional[Callable[[str, Dict[str, str], Optional[float]], Any]] = None,
    ) -> None:
        self.config = config
        self.config.ensure_runtime_dirs()
        self.onebot_enabled = bool(enable_onebot)
        self.sleep_time_enabled = bool(enable_sleep_time)
        self.scheduler_enabled = bool(enable_scheduler)
        self.started_monotonic = time.monotonic()
        self.started_at = time.time()
        self.last_sleep_result: dict[str, Any] | None = None
        self.shadow_replay_summary: dict[str, Any] | None = None

        # 1. Persistent SQLite stores & Dual-Layer Telemetry
        self.db = HarnessDB(self.config.db_path)
        self.telemetry = TelemetryStore(
            self.db,
            enabled=self.config.telemetry_enabled,
            retention_days=self.config.telemetry_retention_days,
            max_rows=self.config.telemetry_max_rows,
        )
        self.event_store = SessionEventStore(self.db)
        self.emoji_store = EmojiStore(self.db, self.config.emoji_dir)
        self.tool_result_store = ToolResultStore(self.db)
        self.scheduler_store = ScheduledTaskStore(self.db)
        self.scheduler_daemon: SchedulerDaemon | None = None

        # 2. Global provider-keyed concurrency scheduler & LLM/embedding clients
        chat_key = self.config.chat_scheduler_key
        self.scheduler = ProviderConcurrencyScheduler(
            max_concurrency=self.config.effective_max_concurrency,
            default_provider_key=chat_key,
        )
        self._owns_provider = provider is None
        if provider is not None:
            self.provider: DeepSeekProvider = provider
        else:
            provider_kwargs: dict[str, Any] = {
                "provider_key": chat_key,
                "first_chunk_timeout_s": self.config.llm_first_chunk_timeout_s,
                "total_timeout_s": self.config.llm_total_timeout_s,
            }
            prov_params = inspect.signature(DeepSeekProvider).parameters
            if "high_effort_first_chunk_timeout_s" in prov_params:
                provider_kwargs["high_effort_first_chunk_timeout_s"] = getattr(
                    self.config,
                    "llm_high_effort_first_chunk_timeout_s",
                    self.config.llm_first_chunk_timeout_s,
                )
            if "telemetry" in prov_params:
                provider_kwargs["telemetry"] = self.telemetry
            self.provider = DeepSeekProvider(
                self.config.chat,
                self.scheduler,
                **provider_kwargs,
            )

        # Embedding client is optional: defaults off (graceful SQLite FTS5-only fallback)
        self._owns_embedding_client = False
        self.embedding_client: OpenAIEmbeddingClient | None = None
        if embedding_client is not None:
            self.embedding_client = embedding_client
        elif self.config.embedding.is_active:
            self._owns_embedding_client = True
            self.embedding_client = OpenAIEmbeddingClient(
                self.config.embedding,
                self.scheduler,
                provider_key=self.config.embedding_scheduler_key,
                expected_dim=self.config.embedding.dimension,
                batch_size=self.config.embedding.batch_size,
            )

        # 3. 3-Layer Memory Engine
        self.memory_engine = MemoryEngine(
            self.db,
            embedding_client=self.embedding_client,
            embedding_model=self.config.embedding.model or "embedding",
        )

        # 4. Real-time GUI SSE bus
        self.trace_bus = TraceEventBus()

        # 5. OneBot v11 Gateway (only started when enable_onebot=True)
        self.onebot_gateway: OneBotGateway | None = None
        if self.onebot_enabled:
            self.onebot_gateway = OneBotGateway(
                self.config,
                on_inbound_event=self._handle_onebot_inbound,
                on_recall=self._handle_onebot_recall,
                on_identity_mismatch=self._handle_identity_mismatch,
                emoji_path_resolver=self.emoji_store.get_file_path,
                ws_connector=ws_connector,
                telemetry=self.telemetry,
            )

        # 6. Frozen Static ToolRegistry
        self.browser_bridge: LocalBrowserBridge | None = None
        if tool_registry is None and self.config.web_search.browser_enabled:
            self.browser_bridge = LocalBrowserBridge(
                profile_dir=self.config.data_dir / "browser-search-profile",
                proxy=self.config.web_search.proxy,
                executable_path=self.config.web_search.browser_executable,
                idle_shutdown_s=self.config.web_search.browser_idle_shutdown_s,
                max_tabs=self.config.web_search.browser_max_tabs,
            )

        if tool_registry is not None:
            self.tool_registry: ToolRegistry = tool_registry
        else:
            registry_kwargs: dict[str, Any] = {
                "config": self.config,
                "db": self.db,
                "memory_engine": self.memory_engine,
                "emoji_store": self.emoji_store,
                "tool_result_store": self.tool_result_store,
                "provider": self.provider,
                "send_image_fn": self._send_generated_image,
                "media_cache_dir": self.config.media_cache_dir,
                "allow_group_humans_draw": self.config.image_gen.allow_group_humans,
                "freeze": True,
            }
            reg_params = inspect.signature(build_default_tool_registry).parameters
            if "scheduler" in reg_params:
                registry_kwargs["scheduler"] = self.scheduler
            if "scheduler_provider_key" in reg_params:
                registry_kwargs["scheduler_provider_key"] = self.config.image_gen_scheduler_key
            if "browser_bridge" in reg_params and self.browser_bridge is not None:
                registry_kwargs["browser_bridge"] = self.browser_bridge
            if "telemetry" in reg_params:
                registry_kwargs["telemetry"] = self.telemetry
            if "scheduler_store" in reg_params:
                registry_kwargs["scheduler_store"] = self.scheduler_store
            if "on_tasks_changed" in reg_params:
                registry_kwargs["on_tasks_changed"] = self._on_scheduled_tasks_changed
            self.tool_registry = build_default_tool_registry(**registry_kwargs)

        # 7. Unified Single-Brain AgentLoop & SQ/EQ SessionManager
        self.surface_builder = SurfaceBuilder(self.config)
        self.compaction_manager = CompactionManager(self.config, self.surface_builder)
        self.agent_loop = AgentLoop(
            self.config,
            self.provider,
            self.tool_registry,
            self.event_store,
            surface_builder=self.surface_builder,
            pinned_facts_loader=self._load_pinned_facts,
            profile_loader=self._load_speaker_profiles,
            alias_hit_loader=self._load_alias_hits,
            on_trace_persisted=self._on_trace_persisted,
            trace_bus=self.trace_bus,
            telemetry=self.telemetry,
        )
        self.delivery_worker = OutboundDeliveryWorker(
            self.config,
            sender=self._deliver_bubble,
            forward_sender=self._deliver_forward_bubbles,
        )
        self.session_manager = SessionManager(
            self.config,
            self.agent_loop,
            self.delivery_worker,
            on_turn_finished=self._on_turn_finished,
            telemetry=self.telemetry,
        )

        # 7b. Event-Driven Scheduled Tasks / Reminders Daemon
        self.scheduler_daemon = SchedulerDaemon(
            self.config,
            self.scheduler_store,
            self.session_manager,
            telemetry=self.telemetry,
            on_task_event=self._on_scheduler_task_event,
        )

        # 8. Idle Sleep-Time Background Consolidation Daemon
        self.sleep_time_daemon = SleepTimeDaemon(
            self.config,
            self.provider,
            self.event_store,
            compaction_manager=self.compaction_manager,
            surface_builder=self.surface_builder,
            session_activity_provider=self._session_activity_map,
            on_save_consolidation=self._save_consolidation,
            on_save_compaction=self.event_store.add_compaction,
            telemetry=self.telemetry,
        )

        # 8b. Non-intrusive pull-based GitHub Releases update checker (zero QQ / zero telemetry)
        self.update_checker: UpdateChecker = update_checker or UpdateChecker(
            data_dir=self.config.data_dir,
            enabled=(
                bool(enable_update_check)
                if enable_update_check is not None
                else bool(self.config.update_check_enabled)
            ),
            interval_hours=float(self.config.update_check_interval_hours),
            repo=str(self.config.update_check_repo),
            proxy=str(self.config.web_search.proxy or ""),
        )

        # 9. Local FastAPI Web GUI (bound to config.gui.host / port)
        gui_kwargs: dict[str, Any] = {"event_bus": self.trace_bus}
        gui_params = inspect.signature(create_gui_app).parameters
        if "telemetry" in gui_params:
            gui_kwargs["telemetry"] = self.telemetry
        if "update_checker" in gui_params:
            gui_kwargs["update_checker"] = self.update_checker
        self.gui_app = create_gui_app(self, **gui_kwargs)

        self._started = False
        self._stopped = False
        self._uvicorn_server: uvicorn.Server | None = None

    # ------------------------------------------------------------------
    # Properties & Telemetry Bridges
    # ------------------------------------------------------------------

    @property
    def onebot_transport(self) -> Any:
        return self.onebot_gateway.transport if self.onebot_gateway is not None else None

    @property
    def onebot_actions(self) -> Any:
        return self.onebot_gateway.actions if self.onebot_gateway is not None else None

    def _on_scheduled_tasks_changed(self) -> None:
        if self.scheduler_daemon is not None:
            self.scheduler_daemon.wake()
        with contextlib.suppress(Exception):
            self.trace_bus.publish_status({"event": "scheduled_tasks_updated"})

    def _on_scheduler_task_event(self, event_name: str, payload: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            self.trace_bus.publish_status({"event": event_name, **payload})

    def status(self) -> dict[str, Any]:
        """Return a structured runtime status snapshot including scheduler daemon & ACL summary."""
        return {
            "mode": "live" if self.config.outbound_enabled else "shadow",
            "outbound_enabled": bool(self.config.outbound_enabled),
            "started": bool(self._started),
            "uptime_seconds": round(max(0.0, time.monotonic() - self.started_monotonic), 2),
            "onebot": self.get_onebot_status(),
            "sleep_time": self.sleep_time_daemon.status(),
            "scheduler": self.scheduler_daemon.status() if self.scheduler_daemon is not None else {},
            "concurrency": self.scheduler.snapshot().model_dump(),
        }

    def get_onebot_status(self) -> dict[str, Any]:
        if self.onebot_gateway is None:
            return {
                "enabled": False,
                "connected": False,
                "login_verified": False,
                "verified_qq": "",
                "ws_url": self.config.onebot_ws_url,
                "last_heartbeat_at": None,
                "reconnect_count": 0,
                "wrong_account_locked": False,
                "outbound_locked": False,
                "lock_reason": "disabled",
            }
        snap = self.onebot_gateway.status_snapshot()
        lock_reason = str(snap.get("outbound_lock_reason") or "")
        wrong_locked = bool(
            snap.get("outbound_locked", False)
            and ("mismatch" in lock_reason or "rejected" in lock_reason or "empty_user_id" in lock_reason)
        )
        hb_mon = self.onebot_gateway.transport.heartbeat_monitor
        hb_ts: float | None = None
        if hb_mon.last_heartbeat_at > 0:
            hb_ts = time.time() - max(0.0, time.monotonic() - hb_mon.last_heartbeat_at)
        return {
            "enabled": True,
            "connected": bool(snap.get("connected", False)),
            "login_verified": bool(snap.get("identity_verified", False)),
            "verified_qq": str(snap.get("verified_bot_qq") or ""),
            "ws_url": str(snap.get("ws_url") or self.config.onebot_ws_url),
            "last_heartbeat_at": hb_ts,
            "reconnect_count": int(snap.get("reconnect_count", 0)),
            "wrong_account_locked": wrong_locked,
            "outbound_locked": bool(snap.get("outbound_locked", False)),
            "lock_reason": lock_reason,
            "dry_run_count": int(snap.get("dry_run_count", 0)),
            "asr_enabled": bool(snap.get("asr_enabled", False)),
        }

    # ------------------------------------------------------------------
    # Enrichment & Persistence Callbacks
    # ------------------------------------------------------------------

    def _load_pinned_facts(self, session_key: SessionKey) -> list[Any]:
        facts = self.memory_engine.list_pinned_facts(session_key, active_only=True)
        if session_key.canonical != "global":
            global_facts = self.memory_engine.list_pinned_facts("global", active_only=True)
            seen = {f.fact_id for f in facts}
            for gf in global_facts:
                if gf.fact_id not in seen:
                    facts.append(gf)
        return facts

    def _load_speaker_profiles(self, session_key: SessionKey, speaker_ids: list[str]) -> list[Any]:
        return self.memory_engine.get_speaker_profiles_fast(session_key, speaker_ids)

    def _load_alias_hits(self, session_key: SessionKey, inbound_batch: list[InboundEvent]) -> list[str]:
        return self.memory_engine.match_exact_aliases(session_key, inbound_batch)

    def _on_trace_persisted(self, trace: TurnTrace) -> None:
        try:
            self.db.save_turn_trace(trace)
        except Exception as exc:
            logger.warning("Failed to persist TurnTrace %s: %s", trace.trace_id, exc)
        self.trace_bus.publish_trace(trace, secret_values=collect_config_secrets(self.config))

    def _on_turn_finished(
        self,
        session_key: SessionKey,
        outcome: TurnOutcome,
        delivery: DeliveryOutcome | None,
    ) -> None:
        if delivery is not None:
            try:
                self.db.save_turn_trace(outcome.trace)
            except Exception as exc:
                logger.warning("Failed to update TurnTrace delivery receipts %s: %s", outcome.trace.trace_id, exc)
            self.trace_bus.publish_trace(outcome.trace, secret_values=collect_config_secrets(self.config))

    # ------------------------------------------------------------------
    # OneBot Inbound & Outbound Bridges
    # ------------------------------------------------------------------

    async def _handle_onebot_inbound(self, event: InboundEvent) -> None:
        self.session_manager.enqueue(event)

    async def _handle_onebot_recall(self, session_key: SessionKey, msg_id: str, sender_id: str) -> None:
        self.session_manager.get_actor(session_key).recall(msg_id, sender_id)

    async def _handle_identity_mismatch(self, expected_qq: str, actual_qq: str, reason: str) -> None:
        logger.critical(
            "OneBot login identity mismatch (expected=%s actual=%s reason=%s); forcing Shadow Mode!",
            expected_qq,
            actual_qq,
            reason,
        )
        self.set_outbound_enabled(False)
        self.trace_bus.publish_status(
            {
                "event": "identity_mismatch",
                "expected_qq": expected_qq,
                "actual_qq": actual_qq,
                "reason": reason,
            }
        )

    def _is_allowed_outbound_session(self, session_key: SessionKey) -> bool:
        """Defense-in-depth outbound allowlist check matching HarnessConfig (Seam D2)."""
        if session_key.chat_id.startswith("sandbox_"):
            return False
        if session_key.is_private:
            return self.config.is_allowed_private_user(session_key.chat_id)
        if session_key.is_group:
            return session_key.chat_id in set(self.config.allowed_group_ids)
        return False

    async def _deliver_bubble(
        self,
        session_key: SessionKey,
        bubble: BubbleSpec,
        outbound_enabled: bool,
    ) -> DeliveryReceipt:
        effective = bool(outbound_enabled and self.config.outbound_enabled)
        if effective and not self._is_allowed_outbound_session(session_key):
            logger.warning("Blocked live outbound bubble to unapproved session %s", session_key.canonical)
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                msg_id=None,
                text_preview=bubble.text[:120],
                error="session_not_allowed",
                timestamp=time.time(),
            )
        if self.onebot_gateway is not None:
            return await self.onebot_gateway.deliver_bubble(session_key, bubble, effective)
        return DeliveryReceipt(
            bubble_index=0,
            status="dry_run" if not effective else "sent",
            msg_id=f"local-dryrun-{uuid.uuid4().hex[:8]}",
            text_preview=bubble.text[:120],
            timestamp=time.time(),
        )

    async def _deliver_forward_bubbles(
        self,
        session_key: SessionKey,
        bubbles: Sequence[BubbleSpec],
        title: str | None,
        outbound_enabled: bool,
    ) -> DeliveryReceipt:
        effective = bool(outbound_enabled and self.config.outbound_enabled)
        if effective and not self._is_allowed_outbound_session(session_key):
            logger.warning("Blocked live outbound forward message to unapproved session %s", session_key.canonical)
            preview = title or (bubbles[0].text if bubbles else "")
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                msg_id=None,
                text_preview=preview[:120],
                error="session_not_allowed",
                timestamp=time.time(),
                mode="forward",
                node_count=0,
            )
        if self.onebot_gateway is not None:
            return await self.onebot_gateway.deliver_forward_bubbles(
                session_key,
                bubbles,
                title=title,
                outbound_enabled=effective,
            )
        peer_bot_ids = (
            self.config.peer_bot_ids_for_group(session_key.chat_id)
            if session_key.is_group
            else self.config.all_peer_bot_ids()
        )
        try:
            nodes = encode_forward_nodes(
                bubbles,
                bot_qq=self.config.bot_qq,
                nickname=self.config.nickname,
                node_max_chars=self.config.long_reply_forward_node_max_chars,
                session_key=session_key,
                peer_bot_ids=peer_bot_ids,
                emoji_path_resolver=self.emoji_store.get_file_path,
            )
        except PeerBotTargetError as exc:
            return DeliveryReceipt(
                bubble_index=0,
                status="blocked",
                msg_id=None,
                text_preview=(title or (bubbles[0].text if bubbles else ""))[:120],
                error=str(exc),
                timestamp=time.time(),
                mode="forward",
                node_count=0,
            )
        if not nodes:
            return DeliveryReceipt(
                bubble_index=0,
                status="aborted",
                msg_id=None,
                text_preview="",
                error="empty_after_sanitization",
                timestamp=time.time(),
                mode="forward",
                node_count=0,
            )
        eff_title = (
            title
            or next((b.forward_title for b in bubbles if b.forward_title), None)
            or f"{self.config.nickname}的详细回复"
        )
        return DeliveryReceipt(
            bubble_index=0,
            status="dry_run" if not effective else "sent",
            msg_id=f"local-fwd-{uuid.uuid4().hex[:8]}",
            text_preview=f"[合并转发:{eff_title}]"[:120],
            timestamp=time.time(),
            mode="forward",
            node_count=len(nodes),
        )

    async def _send_generated_image(
        self,
        ctx: ToolContext,
        image_path: Path,
        reference_msg_id: str | None,
    ) -> dict[str, Any]:
        bubble = BubbleSpec(
            text="",
            image_path=str(image_path),
            quote_msg_id=reference_msg_id,
        )
        effective = bool(ctx.outbound_enabled and self.config.outbound_enabled)
        if effective and not self._is_allowed_outbound_session(ctx.session_key):
            logger.warning("Blocked live generated image send to unapproved session %s", ctx.session_key.canonical)
            return {
                "bubble_index": 0,
                "status": "blocked",
                "msg_id": None,
                "message_id": None,
                "error": "session_not_allowed",
                "path": str(image_path),
            }
        if not effective or self.onebot_gateway is None:
            syn_id = f"dryrun-img-{uuid.uuid4().hex[:8]}"
            return {
                "bubble_index": 0,
                "status": "dry_run",
                "msg_id": syn_id,
                "message_id": syn_id,
                "path": str(image_path),
            }
        receipt = await self.onebot_gateway.deliver_bubble(ctx.session_key, bubble, True)
        data = receipt.model_dump()
        data["message_id"] = receipt.msg_id
        data["path"] = str(image_path)
        return data

    # ------------------------------------------------------------------
    # Sleep-Time Consolidation Callbacks
    # ------------------------------------------------------------------

    def _session_activity_map(self) -> dict[str, float]:
        merged: dict[str, float] = {}
        try:
            for s in self.db.list_sessions(limit=200):
                sk = str(s["session_key"])
                if not sk.split(":", 1)[-1].startswith("sandbox_"):
                    merged[sk] = float(s.get("last_active_at") or 0.0)
        except Exception:
            pass
        for sk, ts in self.session_manager.last_activity_map().items():
            if not sk.split(":", 1)[-1].startswith("sandbox_"):
                merged[sk] = max(merged.get(sk, 0.0), float(ts))
        return merged

    async def _save_consolidation(
        self,
        session_key: SessionKey,
        payload: ConsolidationPayload,
        events: list[SessionEvent],
        *,
        is_current: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        sk = session_key.canonical
        ts_start = min((e.timestamp for e in events), default=time.time())
        ts_end = max((e.timestamp for e in events), default=time.time())

        peer_ids = (
            self.config.peer_bot_ids_for_group(session_key.chat_id)
            if session_key.is_group
            else self.config.all_peer_bot_ids()
        )
        excluded_bot_uids = {uid for uid in (*peer_ids, self.config.bot_qq) if uid}

        # Finish network I/O before publishing even the first profile. A recall
        # while embedding the last claim invalidates the entire extraction.
        def ensure_current() -> None:
            if is_current is not None and not is_current():
                raise ValueError("History changed during consolidation (recall)")

        ensure_current()
        prepared = []
        client = self.memory_engine.embedding_client
        for claim in payload.claims:
            val_text = claim.value_text.strip()
            fact_key = claim.fact_key.strip()
            raw_uid = (claim.subject_uid or "").strip()
            if _is_trivial_claim(fact_key, val_text) or raw_uid in excluded_bot_uids:
                continue
            if raw_uid.lower() in _PLACEHOLDER_TOKENS:
                raw_uid = ""
            vector = None
            if client is not None:
                with contextlib.suppress(Exception):  # Retain the text-only fallback.
                    vector = await client.embed_one(val_text, lane="background")
                ensure_current()
            prepared.append((claim, val_text, fact_key, raw_uid, vector))

        # Process profile updates FIRST (excluding peer_bot/self) so canonical person_ids exist
        # before fact claims are linked!
        profiles_updated_count = 0
        max_profile_chars = 0
        profile_truncated_count = 0
        for prof in payload.profile_updates:
            uid = str(prof.user_id or "").strip()
            if not uid or uid.lower() in _PLACEHOLDER_TOKENS or uid in excluded_bot_uids:
                continue
            pid = self.memory_engine.person_id_for_user(uid) or f"qq_{uid}"
            existing = self.memory_engine.get_session_profile_by_id(session_key, pid)
            existing_text = existing["profile_text"] if existing else ""
            raw_delta = str(prof.summary_delta or "").strip()
            if uid != self.config.owner_qq:
                raw_delta = _strip_non_owner_ownership_claims(raw_delta)
                existing_text = _strip_non_owner_ownership_claims(existing_text)
            merged_text, was_truncated = _merge_profile_summary(
                existing_text,
                raw_delta,
                max_chars=1600,
                max_bullets=12,
            )
            self.memory_engine.upsert_person_profile(
                person_id=pid,
                session_key=session_key,
                user_id=uid,
                canonical_name=prof.canonical_name.strip() or (existing["canonical_name"] if existing else uid),
                profile_text=merged_text,
                aliases=list(prof.add_aliases),
                source_note="sleep_time",
            )
            profiles_updated_count += 1
            max_profile_chars = max(max_profile_chars, len(merged_text))
            if was_truncated:
                profile_truncated_count += 1

        claims_added = 0
        claims_embedded_count = 0
        claims_unmapped_person_id_count = 0
        for claim, val_text, fact_key, raw_uid, vector in prepared:
            canonical_pid = ""
            if raw_uid:
                canonical_pid = self.memory_engine.person_id_for_user(raw_uid) or ""
                if not canonical_pid:
                    claims_unmapped_person_id_count += 1

            res = await self.memory_engine.upsert_fact_async(
                content=val_text,
                session_key=sk,
                person_id=canonical_pid,
                scope_type=claim.scope_type or "chat",
                scope_id=canonical_pid or sk,
                fact_key=fact_key,
                authority=claim.authority if claim.authority in ("direct_user", "summary_derived", "unverified_chatter") else "summary_derived",
                confidence=float(claim.confidence),
                valid_from=claim.valid_from or ts_start,
                source="sleep_time",
                # embed=False keeps this coroutine synchronous, including on lookup failure.
                embed=False,
                vector=vector,
            )
            claims_added += 1
            entry_id = str(res.get("entry_id") or "")
            if entry_id and self.memory_engine.embedding_client is not None:
                try:
                    vec_row = self.db.connect().execute(
                        "SELECT 1 FROM memory_vectors WHERE entry_id = ? LIMIT 1",
                        (entry_id,),
                    ).fetchone()
                    if vec_row is not None:
                        claims_embedded_count += 1
                except Exception:
                    pass

        # The episode is the recovery checkpoint if sleep_time_state.json is
        # missing. Only publish it once all profile and claim writes succeeded.
        episodes_added = 0
        if payload.episode_title.strip() or payload.episode_summary.strip():
            self.memory_engine.add_episode(
                title=payload.episode_title.strip() or f"{sk} 对话摘要",
                summary=payload.episode_summary.strip() or payload.episode_title.strip(),
                session_key=sk,
                event_time_start=ts_start,
                event_time_end=ts_end,
                keywords=list(payload.keywords),
                evidence_ids=[f"session_event:{e.seq}" for e in events],
                source="sleep_time",
            )
            episodes_added += 1

        return {
            "claims_added": claims_added,
            "claims_embedded_count": claims_embedded_count,
            "claims_unmapped_person_id_count": claims_unmapped_person_id_count,
            "profiles_updated_count": profiles_updated_count,
            "max_profile_chars": max_profile_chars,
            "profile_truncated_count": profile_truncated_count,
            "episodes_added": episodes_added,
        }

    # ------------------------------------------------------------------
    # GUI Control & Sandbox Hooks
    # ------------------------------------------------------------------

    def set_outbound_enabled(self, enabled: bool) -> None:
        target = bool(enabled)
        self.config.outbound_enabled = target
        if self.onebot_gateway is not None:
            self.onebot_gateway.outbound_enabled = target
        self.scheduler.set_max_concurrency(self.config.effective_max_concurrency)
        eff_conc = self.config.effective_max_concurrency
        logger.info(
            "Outbound mode switched -> %s (max_concurrency=%s)",
            "LIVE" if target else "SHADOW",
            "unlimited" if eff_conc is None else eff_conc,
        )

    async def run_sleep_time_now(self, *, session_key: str | None = None) -> dict[str, Any]:
        if session_key:
            res = await self.sleep_time_daemon.consolidate_session(session_key)
        else:
            res = await self.sleep_time_daemon.run_idle_sweep(force=True)
        self.last_sleep_result = res
        return res

    async def run_sandbox_turn(
        self,
        event: InboundEvent,
        *,
        reset_session: bool = False,
    ) -> TurnTrace:
        """Execute a guaranteed dry-run turn directly through AgentLoop (NEVER touches QQ)."""
        sk = event.session_key
        if reset_session and sk.chat_id.startswith("sandbox_"):
            with self.db.transaction() as conn:
                conn.execute("DELETE FROM session_events WHERE session_key = ?", (sk.canonical,))
                conn.execute("DELETE FROM surface_compactions WHERE session_key = ?", (sk.canonical,))

        if event.sender_role == "peer_bot":
            decision = evaluate_pre_gate(event, self.config)
            now = time.time()
            trace = TurnTrace(
                trace_id=f"tr_sbx_{uuid.uuid4().hex[:10]}",
                session_key=sk.canonical,
                started_at=now,
                ended_at=now,
                trigger_reason=decision.reason,
                inbound_msg_ids=[event.msg_id],
                inbound_summary=[
                    {
                        "msg_id": event.msg_id,
                        "sender_id": event.sender_id,
                        "sender_name": event.display_name,
                        "sender_role": event.sender_role,
                        "text": event.text[:200],
                        "attachments": len(event.attachments),
                        "mentions_bot": event.mentions_bot,
                    }
                ],
                model=self.config.chat.model,
                effort=self.config.main_reasoning_effort,
                rounds=0,
                llm_calls=0,
                action_taken="stay_silent",
                bubbles_emitted=[],
                bubbles_delivered=[],
                shadow_mode=True,
            )
            self._on_trace_persisted(trace)
            return trace

        outcome = await self.agent_loop.run_turn(
            sk,
            [event],
            trigger_reason="sandbox",
            outbound_enabled=False,
            dry_run=True,
        )
        return outcome.trace

    # ------------------------------------------------------------------
    # Optional Migration & Lifecycle Management
    # ------------------------------------------------------------------

    def run_migration(
        self,
        *,
        maibot_dir: str | Path | None = None,
        db_path: str | Path | None = None,
        memorix_dir: str | Path | None = None,
        copy_emojis: bool = True,
    ) -> MigrationReport:
        report = migrate_from_maibot(
            self.db,
            self.emoji_store,
            maibot_dir=maibot_dir,
            db_path=db_path,
            memorix_dir=memorix_dir,
            copy_emojis=copy_emojis,
        )
        self.memory_engine.invalidate_vector_cache()
        return report

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stopped = False
        if self.sleep_time_enabled:
            self.sleep_time_daemon.start()
        if self.scheduler_enabled and self.scheduler_daemon is not None:
            self.scheduler_daemon.start()
        self.update_checker.start()
        if self.onebot_gateway is not None:
            await self.onebot_gateway.start()
        logger.info(
            "FishHarnessApp started (mode=%s, onebot=%s, sleep_time=%s, scheduler=%s)",
            "live" if self.config.outbound_enabled else "shadow",
            self.onebot_enabled,
            self.sleep_time_enabled,
            self.scheduler_enabled,
        )

    async def serve_forever(self, *, stop_event: asyncio.Event | None = None) -> None:
        """Start subsystems and serve the Local Web GUI via Uvicorn until stop_event triggers."""
        await self.start()
        uvi_cfg = uvicorn.Config(
            self.gui_app,
            host=self.config.gui_host,
            port=int(self.config.gui_port),
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(uvi_cfg)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._uvicorn_server = server

        watch_task: asyncio.Task[None] | None = None
        if stop_event is not None:
            async def _watch_stop() -> None:
                await stop_event.wait()
                server.should_exit = True

            watch_task = asyncio.create_task(_watch_stop(), name="fish_harness.stop_watcher")

        try:
            await server.serve()
        finally:
            if watch_task is not None and not watch_task.done():
                watch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watch_task
            self._uvicorn_server = None

    async def stop(self) -> None:
        """Gracefully tear down Uvicorn, OneBot WS, SessionActors, SleepTime, HTTP clients, and DB."""
        if self._stopped:
            return
        self._stopped = True
        self._started = False

        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True

        if self.onebot_gateway is not None:
            with contextlib.suppress(Exception):
                await self.onebot_gateway.stop()

        if self.scheduler_daemon is not None:
            with contextlib.suppress(Exception):
                await self.scheduler_daemon.stop()

        with contextlib.suppress(Exception):
            await self.session_manager.close_all()

        with contextlib.suppress(Exception):
            await self.sleep_time_daemon.stop()

        with contextlib.suppress(Exception):
            await self.update_checker.stop()

        if self._owns_provider and hasattr(self.provider, "aclose"):
            with contextlib.suppress(Exception):
                await self.provider.aclose()

        if self._owns_embedding_client and self.embedding_client is not None and hasattr(self.embedding_client, "aclose"):
            with contextlib.suppress(Exception):
                await self.embedding_client.aclose()

        if self.browser_bridge is not None:
            with contextlib.suppress(Exception):
                await self.browser_bridge.close()

        with contextlib.suppress(Exception):
            self.db.close()

        logger.info("FishHarnessApp stopped cleanly.")

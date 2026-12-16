"""Top-level FishHarness application wiring and lifecycle orchestration."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import uvicorn

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop, TurnOutcome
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

logger = logging.getLogger("fish_harness.app")


class FishHarnessApp:
    """Top-level coordinator wiring storage, LLM, tools, agent engine, OneBot, Sleep-Time, and Web GUI."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        enable_onebot: bool = True,
        enable_sleep_time: bool = True,
        provider: DeepSeekProvider | None = None,
        embedding_client: OpenAIEmbeddingClient | None = None,
        tool_registry: ToolRegistry | None = None,
        ws_connector: Optional[Callable[[str, Dict[str, str], Optional[float]], Any]] = None,
    ) -> None:
        self.config = config
        self.config.ensure_runtime_dirs()
        self.onebot_enabled = bool(enable_onebot)
        self.sleep_time_enabled = bool(enable_sleep_time)
        self.started_monotonic = time.monotonic()
        self.started_at = time.time()
        self.last_sleep_result: dict[str, Any] | None = None
        self.shadow_replay_summary: dict[str, Any] | None = None

        # 1. Persistent SQLite stores
        self.db = HarnessDB(self.config.db_path)
        self.event_store = SessionEventStore(self.db)
        self.emoji_store = EmojiStore(self.db, self.config.emoji_dir)
        self.tool_result_store = ToolResultStore(self.db)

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
            if "high_effort_first_chunk_timeout_s" in inspect.signature(DeepSeekProvider).parameters:
                provider_kwargs["high_effort_first_chunk_timeout_s"] = getattr(
                    self.config,
                    "llm_high_effort_first_chunk_timeout_s",
                    self.config.llm_first_chunk_timeout_s,
                )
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
                on_identity_mismatch=self._handle_identity_mismatch,
                emoji_path_resolver=self.emoji_store.get_file_path,
                ws_connector=ws_connector,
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
        )

        # 9. Local FastAPI Web GUI (bound to config.gui.host / port)
        self.gui_app = create_gui_app(self, event_bus=self.trace_bus)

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

    def _save_consolidation(
        self,
        session_key: SessionKey,
        payload: ConsolidationPayload,
        events: list[SessionEvent],
    ) -> None:
        sk = session_key.canonical
        ts_start = min((e.timestamp for e in events), default=time.time())
        ts_end = max((e.timestamp for e in events), default=time.time())

        if payload.episode_title.strip() or payload.episode_summary.strip():
            self.memory_engine.add_episode(
                title=payload.episode_title.strip() or f"{sk} 对话摘要",
                summary=payload.episode_summary.strip() or payload.episode_title.strip(),
                session_key=sk,
                event_time_start=ts_start,
                event_time_end=ts_end,
                keywords=list(payload.keywords),
                source="sleep_time",
            )

        for claim in payload.claims:
            if not claim.value_text.strip():
                continue
            self.memory_engine.upsert_fact(
                content=claim.value_text.strip(),
                session_key=sk,
                person_id=claim.subject_uid or "",
                scope_type=claim.scope_type or "chat",
                scope_id=claim.subject_uid or sk,
                fact_key=claim.fact_key.strip(),
                authority=claim.authority if claim.authority in ("direct_user", "summary_derived", "unverified_chatter") else "summary_derived",
                confidence=float(claim.confidence),
                valid_from=claim.valid_from or ts_start,
                source="sleep_time",
            )

        for prof in payload.profile_updates:
            uid = str(prof.user_id or "").strip()
            if not uid:
                continue
            existing = self.memory_engine.get_person_profile(uid)
            pid = existing["person_id"] if existing else f"qq_{uid}"
            merged_text = existing["profile_text"] if existing else ""
            if prof.summary_delta.strip():
                merged_text = (
                    f"{merged_text}\n{prof.summary_delta.strip()}".strip()
                    if merged_text
                    else prof.summary_delta.strip()
                )
            self.memory_engine.upsert_person_profile(
                person_id=pid,
                user_id=uid,
                canonical_name=prof.canonical_name.strip() or (existing["canonical_name"] if existing else uid),
                profile_text=merged_text[:2000],
                aliases=list(prof.add_aliases),
                source_note="sleep_time",
            )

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
        if self.onebot_gateway is not None:
            await self.onebot_gateway.start()
        logger.info(
            "FishHarnessApp started (mode=%s, onebot=%s, sleep_time=%s)",
            "live" if self.config.outbound_enabled else "shadow",
            self.onebot_enabled,
            self.sleep_time_enabled,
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

        with contextlib.suppress(Exception):
            await self.session_manager.close_all()

        with contextlib.suppress(Exception):
            await self.sleep_time_daemon.stop()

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

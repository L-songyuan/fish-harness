"""Comprehensive tests for Dual-Layer Telemetry Store, Diagnostics Engine, and Regression Miner."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Sequence

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.diagnostics import (
    DiagnosticsReport,
    HarnessDiagnosticsAnalyzer,
    PIIRedactor,
    build_llm_review_prompt,
    mine_regression_cases,
    mine_regression_dataset,
    run_llm_review,
)
from fish_harness.replay import ReplayDataset, ShadowReplayRunner
from fish_harness.store import (
    CANONICAL_EVENT_TYPES,
    EVENT_DELIVERY_OUTCOME,
    EVENT_GATE_DECISION,
    EVENT_INGRESS_DECODED,
    EVENT_QUALITY_SIGNAL,
    EVENT_SLEEP_CONSOLIDATION,
    EVENT_TOOL_OUTCOME,
    EVENT_TURN_WATERFALL,
    HarnessDB,
    SessionEventStore,
    TelemetryStore,
    classify_cache_cliff_reason,
    detect_turn_quality_signals,
    detect_user_correction_hint,
    extract_tool_error_code,
)
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolSpec,
    LLMUsage,
    MediaAttachment,
    QuoteInfo,
    SessionEvent,
    SessionKey,
    SurfaceCompaction,
    TurnTrace,
)

BOT_QQ = "100001001"
OWNER_QQ = "200002002"
GROUP_ID = "300003003"
HUMAN_A = "500005005"
HUMAN_B = "500005006"
PEER_BOT = "400004004"


def _make_inbound(
    *,
    session_key: str,
    msg_id: str,
    sender_id: str = HUMAN_A,
    sender_name: str = "Alice",
    sender_role: str = "human",
    text: str = "hello",
    ts: float = 1_700_000_000.0,
    mentions_bot: bool = False,
    quote: QuoteInfo | None = None,
    attachments: list[MediaAttachment] | None = None,
) -> InboundEvent:
    return InboundEvent(
        event_id=f"ev_{msg_id}",
        msg_id=msg_id,
        session_key=SessionKey.parse(session_key),
        timestamp=ts,
        sender_id=sender_id,
        sender_name=sender_name,
        sender_role=sender_role,  # type: ignore[arg-type]
        text=text,
        mentions_bot=mentions_bot,
        quote=quote,
        attachments=attachments or [],
    )


def _append_inbound(
    event_store: SessionEventStore,
    events: Sequence[InboundEvent],
    *,
    ts: float | None = None,
) -> SessionEvent:
    sk = events[-1].session_key
    eff_ts = ts if ts is not None else events[-1].timestamp
    return event_store.append(
        SessionEvent(
            session_key=sk,
            kind="inbound_batch",
            timestamp=eff_ts,
            payload={"events": [ev.model_dump(mode="json") for ev in events]},
            token_estimate=32,
        )
    )


# ----------------------------------------------------------------------
# 1. Schema Migration, Backward Compatibility & Retention Pruning
# ----------------------------------------------------------------------


def test_backward_compatible_migration_preserves_legacy_db(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_harness.db"

    # Simulate an existing pre-telemetry harness.db containing only the original tables.
    raw_conn = sqlite3.connect(str(db_path))
    raw_conn.executescript(
        """
        CREATE TABLE session_events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            event_uid TEXT UNIQUE,
            session_key TEXT NOT NULL,
            kind TEXT NOT NULL,
            timestamp REAL NOT NULL,
            payload_json TEXT NOT NULL,
            token_estimate INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE turn_traces (
            trace_id TEXT PRIMARY KEY,
            session_key TEXT NOT NULL,
            started_at REAL NOT NULL,
            ended_at REAL NOT NULL,
            trigger_reason TEXT NOT NULL DEFAULT '',
            inbound_msg_ids_json TEXT NOT NULL DEFAULT '[]',
            model TEXT NOT NULL DEFAULT '',
            effort TEXT NOT NULL DEFAULT '',
            rounds INTEGER NOT NULL DEFAULT 0,
            llm_calls INTEGER NOT NULL DEFAULT 0,
            prompt_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0,
            completion_tokens INTEGER NOT NULL DEFAULT 0,
            reasoning_tokens INTEGER NOT NULL DEFAULT 0,
            ttft_ms REAL NOT NULL DEFAULT 0.0,
            total_ms REAL NOT NULL DEFAULT 0.0,
            action_taken TEXT NOT NULL DEFAULT '',
            bubbles_emitted INTEGER NOT NULL DEFAULT 0,
            bubbles_delivered INTEGER NOT NULL DEFAULT 0,
            shadow_mode INTEGER NOT NULL DEFAULT 1,
            error TEXT,
            trace_json TEXT NOT NULL
        );
        INSERT INTO turn_traces (trace_id, session_key, started_at, ended_at, trace_json)
        VALUES ('tr_legacy_1', 'group:300003003', 1700000000.0, 1700000001.0,
                '{"trace_id":"tr_legacy_1","session_key":"group:300003003","started_at":1700000000.0}');
        """
    )
    raw_conn.commit()
    raw_conn.close()

    with HarnessDB(db_path) as db:
        tables = {
            r[0]
            for r in db.connect().execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        indexes = {
            r[0]
            for r in db.connect().execute("SELECT name FROM sqlite_master WHERE type='index'")
        }
        assert "telemetry_events" in tables
        expected_indexes = {
            "idx_telemetry_events_ts",
            "idx_telemetry_events_type_ts",
            "idx_telemetry_events_session_ts",
            "idx_telemetry_events_trace",
            "idx_telemetry_events_cat_sev_ts",
        }
        assert expected_indexes.issubset(indexes)

        # Pre-existing turn trace is completely preserved.
        traces = db.list_turn_traces()
        assert len(traces) == 1
        assert traces[0]["trace_id"] == "tr_legacy_1"
        assert db.get_counts()["telemetry_events"] == 0


def test_telemetry_retention_pruning_by_age_and_max_rows(tmp_path: Path) -> None:
    now = 1_700_100_000.0
    with HarnessDB(tmp_path / "prune.db") as db:
        # 5 old events (> 30 days ago)
        for i in range(5):
            db.insert_telemetry_event(
                EVENT_GATE_DECISION,
                ts=now - (35 * 86400.0) + i,
                session_key=f"group:{GROUP_ID}",
                code="old_event",
                payload={"idx": i},
            )
        # 12 recent events
        for i in range(12):
            db.insert_telemetry_event(
                EVENT_GATE_DECISION,
                ts=now - 100.0 + i,
                session_key=f"group:{GROUP_ID}",
                code=f"recent_{i}",
                payload={"idx": i},
            )

        deleted = db.prune_telemetry_events(older_than_days=30, max_rows=8, now_ts=now)
        assert deleted == 9  # 5 expired + 4 overflow

        remaining = db.list_telemetry_events(limit=50, ascending=True)
        assert len(remaining) == 8
        assert [r["code"] for r in remaining] == [f"recent_{i}" for i in range(4, 12)]


# ----------------------------------------------------------------------
# 2. TelemetryStore Typed Recorders, Safety & Aggregations
# ----------------------------------------------------------------------


def test_telemetry_store_typed_recorders_and_safety(tmp_path: Path) -> None:
    now = 1_700_000_500.0
    with HarnessDB(tmp_path / "telemetry.db") as db:
        store = TelemetryStore(db, retention_days=30, max_rows=500, prune_every_n_writes=100)

        id1 = store.record_ingress(
            session_key=f"group:{GROUP_ID}",
            msg_id="m_1",
            sender_role="human",
            allowed=True,
            decode_ms=14.5,
            media_count=2,
            long_image_tiles=3,
            gif_storyboards=1,
            asr_ms=0.0,
            ts=now,
        )
        id2 = store.record_ingress(
            session_key="group:999999999",
            msg_id="m_drop",
            sender_role="human",
            allowed=False,
            decode_ms=1.2,
            ts=now + 1,
        )
        id3 = store.record_gate(
            session_key=f"group:{GROUP_ID}",
            msg_id="m_1",
            sender_role="human",
            action="wake",
            reason="at_bot",
            debounce_s=0.4,
            pending_count=2,
            ambient_recent_count=1,
            ambient_budget=5,
            ts=now + 2,
        )
        id4 = store.record_waterfall(
            session_key=f"group:{GROUP_ID}",
            trace_id="tr_1",
            trigger_reason="at_bot",
            action_taken="emit_reply",
            rounds=1,
            llm_calls=1,
            enrichment_ms=25.0,
            surface_build_ms=8.0,
            queue_wait_ms=12.0,
            llm_ttft_ms=850.0,
            llm_decode_ms=420.0,
            tool_exec_ms=15.0,
            delivery_ms=65.0,
            total_ms=1395.0,
            prompt_tokens=4000,
            cached_tokens=3600,
            completion_tokens=80,
            reasoning_tokens=120,
            parallel_tool_batches=1,
            max_batch_tools=2,
            image_count=1,
            shadow_mode=False,
            ts=now + 3,
        )
        id5 = store.record_tool(
            session_key=f"group:{GROUP_ID}",
            trace_id="tr_1",
            round_index=1,
            tool_name="web_search",
            read_only=True,
            is_terminal=False,
            parallel_group_size=2,
            duration_ms=340.0,
            is_error=False,
            output_chars=1800,
            spooled=False,
            ts=now + 4,
        )
        id6 = store.record_delivery(
            session_key=f"group:{GROUP_ID}",
            trace_id="tr_1",
            mode="forward",
            status="sent",
            node_count=3,
            bubble_count=2,
            forward_trigger_reason="code_or_table",
            fell_back_to_normal=False,
            aborted_pre_bubble0=False,
            duration_ms=65.0,
            ts=now + 5,
        )
        id7 = store.record_quality_signal(
            session_key=f"group:{GROUP_ID}",
            trace_id="tr_1",
            signal_code="high_ttft",
            severity="warn",
            category="latency",
            summary="Slow TTFT",
            details={"ttft_ms": 11200},
            duration_ms=11200.0,
            ts=now + 6,
        )
        id8 = store.record_sleep(
            session_key=f"group:{GROUP_ID}",
            duration_ms=1200.0,
            prompt_tokens=2200,
            completion_tokens=240,
            events_processed=18,
            claims_added=2,
            episodes_added=1,
            compacted=True,
            ts=now + 7,
        )

        assert all(isinstance(x, int) and x > 0 for x in (id1, id2, id3, id4, id5, id6, id7, id8))
        counts = store.get_event_counts()
        assert set(counts.keys()) == set(CANONICAL_EVENT_TYPES)
        assert counts[EVENT_INGRESS_DECODED] == 2

        wf_rows = store.list_events(event_type=EVENT_TURN_WATERFALL, trace_id="tr_1")
        assert len(wf_rows) == 1
        assert wf_rows[0]["payload"]["cache_hit_ratio"] == pytest.approx(0.9, abs=1e-4)

        funnel = store.get_gate_funnel()
        assert funnel["wake"] == 1
        assert funnel["unapproved_drop"] == 1

        sig_counts = store.get_signal_counts()
        assert len(sig_counts) == 1
        assert sig_counts[0]["code"] == "high_ttft"

        # Disabled telemetry store is a clean no-op.
        disabled_store = TelemetryStore(db, enabled=False)
        assert disabled_store.record_gate(session_key=f"group:{GROUP_ID}", action="wake") is None

    # After DB is closed, TelemetryStore MUST NOT raise (exception-safe emission).
    assert store.record_gate(session_key=f"group:{GROUP_ID}", action="wake", reason="at_bot") is None
    assert store.error_count >= 1
    assert store.list_events() == []
    assert store.get_event_counts() == {}
    assert store.maybe_prune(force=True) == 0


# ----------------------------------------------------------------------
# 3. Automatic Quality Signal Detectors & User Correction Hints
# ----------------------------------------------------------------------


def test_detect_turn_quality_signals_covers_all_canonical_anomalies() -> None:
    base_ts = 1_700_000_000.0
    prev_trace = TurnTrace(
        trace_id="tr_prev",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts,
        ended_at=base_ts + 1.0,
        prompt_tokens=3000,
        cached_tokens=2700,
        action_taken="emit_reply",
    )

    # Cache cliff classification variants
    assert (
        classify_cache_cliff_reason(
            prompt_tokens=3000,
            cached_tokens=600,
            started_at=base_ts + 4000,
            previous_started_at=base_ts,
        )
        == "cold_idle"
    )
    assert (
        classify_cache_cliff_reason(
            prompt_tokens=3000,
            cached_tokens=600,
            started_at=base_ts + 60,
            previous_started_at=base_ts,
            compacted_since_prev=True,
        )
        == "post_compaction"
    )
    assert (
        classify_cache_cliff_reason(
            prompt_tokens=3000,
            cached_tokens=600,
            started_at=base_ts + 60,
            previous_started_at=base_ts,
            restarted_since_prev=True,
        )
        == "post_restart"
    )
    assert (
        classify_cache_cliff_reason(
            prompt_tokens=3000,
            cached_tokens=600,
            started_at=base_ts + 60,
            previous_started_at=base_ts,
        )
        == "prefix_shift"
    )
    assert (
        classify_cache_cliff_reason(
            prompt_tokens=1500,
            cached_tokens=0,
            started_at=base_ts + 60,
            previous_started_at=base_ts,
        )
        == ""
    )

    # Rich anomalous trace hitting cache_cliff, latency stages, tool_error, emoji_hallucination,
    # overthinking_casual, forward_fallback, delivery_failed.
    tr_bad = TurnTrace(
        trace_id="tr_bad",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 30.0,
        ended_at=base_ts + 48.0,
        rounds=1,
        llm_calls=1,
        prompt_tokens=5000,
        cached_tokens=1000,
        completion_tokens=950,
        reasoning_tokens=900,
        ttft_ms=12_500.0,
        total_ms=18_000.0,
        action_taken="emit_reply",
        bubbles_emitted=[{"text": "好呀"}],
        bubbles_delivered=[{"bubble_index": 0, "status": "failed", "error": "timeout"}],
        tool_calls_log=[
            {
                "round": 1,
                "name": "send_emoji",
                "is_error": True,
                "output_preview": json.dumps({"ok": False, "error": "invalid_emoji_id_format"}),
                "duration_ms": 12.0,
            },
            {
                "round": 1,
                "name": "web_search",
                "is_error": True,
                "output_preview": json.dumps({"ok": False, "error": "search_timeout"}),
                "duration_ms": 2100.0,
            },
        ],
    )
    signals = detect_turn_quality_signals(
        tr_bad,
        waterfall={"enrichment_ms": 680.0, "queue_wait_ms": 4200.0},
        previous_trace=prev_trace,
        delivery={"fell_back_to_normal": True, "status": "failed", "error": "rpc_timeout"},
    )
    codes = {s.signal_code for s in signals}
    assert {
        "cache_cliff",
        "high_ttft",
        "slow_enrichment",
        "high_queue_wait",
        "emoji_hallucination",
        "tool_error",
        "overthinking_casual",
        "forward_fallback",
        "delivery_failed",
    }.issubset(codes)
    cliff = next(s for s in signals if s.signal_code == "cache_cliff")
    assert cliff.details["cache_cliff_reason"] == "prefix_shift"
    assert cliff.severity == "error"

    # Draft fallback blocked (internal_markup -> error)
    tr_block = TurnTrace(
        trace_id="tr_block",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 60,
        action_taken="stay_silent_fallback_blocked",
        fallback_block_reason="internal_markup",
    )
    s_block = detect_turn_quality_signals(tr_block)
    assert len(s_block) == 1
    assert s_block[0].signal_code == "draft_fallback_blocked"
    assert s_block[0].severity == "error"

    # Empty silent anomaly
    tr_empty = TurnTrace(
        trace_id="tr_empty",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 70,
        llm_calls=1,
        action_taken="stay_silent_empty",
    )
    assert [s.signal_code for s in detect_turn_quality_signals(tr_empty)] == ["empty_silent_anomaly"]

    # Preempt waste vs fast preemption
    tr_preempt_slow = TurnTrace(
        trace_id="tr_ps",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 80,
        action_taken="preempted",
        total_ms=3200.0,
    )
    tr_preempt_fast = TurnTrace(
        trace_id="tr_pf",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 85,
        action_taken="preempted",
        total_ms=400.0,
    )
    assert [s.signal_code for s in detect_turn_quality_signals(tr_preempt_slow)] == ["preempt_waste"]
    assert detect_turn_quality_signals(tr_preempt_fast) == []

    # Superseded, max_rounds_stopped, provider_error
    assert [
        s.signal_code
        for s in detect_turn_quality_signals(
            TurnTrace(trace_id="tr_sup", session_key=f"group:{GROUP_ID}", started_at=base_ts, action_taken="superseded")
        )
    ] == ["superseded_yield"]
    assert [
        s.signal_code
        for s in detect_turn_quality_signals(
            TurnTrace(
                trace_id="tr_max",
                session_key=f"group:{GROUP_ID}",
                started_at=base_ts,
                rounds=8,
                action_taken="max_rounds_stopped",
            )
        )
    ] == ["max_rounds_stopped"]
    assert [
        s.signal_code
        for s in detect_turn_quality_signals(
            TurnTrace(
                trace_id="tr_err",
                session_key=f"group:{GROUP_ID}",
                started_at=base_ts,
                action_taken="error",
                error="RateLimitError: 429",
            )
        )
    ] == ["provider_error"]

    # Helper check
    assert extract_tool_error_code('{"ok": false, "error": "emoji_not_found"}') == "emoji_not_found"


def test_user_correction_hint_detector_precision_and_recall(tmp_path: Path) -> None:
    positives = [
        ("你答非所问啊", "off_topic"),
        ("看错图了吧", "wrong_image"),
        ("不是这个意思", "misunderstood"),
        ("别刷屏了", "spamming"),
        ("太慢了", "too_slow"),
        ("别复读", "repeating"),
        ("你记错了", "memory_error"),
        ("胡说！", "hallucination"),
        ("wrong image dude", "wrong_image"),
        ("totally off-topic", "off_topic"),
    ]
    for text, expected_tag in positives:
        m = detect_user_correction_hint(
            text,
            sender_role="human",
            seconds_since_bot_reply=12.0,
            is_private=False,
        )
        assert m is not None, f"Expected match for {text!r}"
        assert m.reason_tag == expected_tag

    # Conservative false-positive guards
    negatives = [
        ("我记错了哈哈", "human", 10.0, False),
        ("是我看错了", "human", 10.0, False),
        ("你没记错，对的", "human", 10.0, False),
        ("公司网络太慢了", "human", 10.0, False),
        ("今天外卖太慢了", "human", 10.0, False),
        ("哈哈今天天气真好", "human", 10.0, True),
        ("记错了", "peer_bot", 5.0, False),
        ("记错了", "self", 5.0, False),
        ("答非所问", "human", 300.0, True),  # Outside 180s window
    ]
    for text, role, delta, is_priv in negatives:
        assert (
            detect_user_correction_hint(
                text,
                sender_role=role,
                seconds_since_bot_reply=delta,
                is_private=is_priv,
            )
            is None
        ), f"Expected NO match for {text!r} ({role}, delta={delta})"

    # Persisted signal recording via TelemetryStore
    with HarnessDB(tmp_path / "corr.db") as db:
        tstore = TelemetryStore(db)
        matched = tstore.check_and_record_user_correction(
            session_key=f"private:{OWNER_QQ}",
            text="不是这个意思，你看错图了",
            sender_role="owner",
            preceding_trace_id="tr_bot_1",
            msg_id="m_corr_1",
            seconds_since_bot_reply=8.5,
            is_private=True,
        )
        assert matched is not None
        evs = tstore.list_events(event_type=EVENT_QUALITY_SIGNAL, code="user_correction_hint")
        assert len(evs) == 1
        assert evs[0]["trace_id"] == "tr_bot_1"


# ----------------------------------------------------------------------
# 4. Diagnostics Analyzer: Day-1 Retroactive + Telemetry-Enriched + LLM Review
# ----------------------------------------------------------------------


def test_diagnostics_analyzer_day1_retroactive_without_telemetry(tmp_path: Path) -> None:
    now = 1_700_050_000.0
    sk = f"group:{GROUP_ID}"
    with HarnessDB(tmp_path / "retro.db") as db:
        ev_store = SessionEventStore(db)

        # Turn 1: cold turn (first in session), high hit irrelevant since cold
        _append_inbound(
            ev_store,
            [_make_inbound(session_key=sk, msg_id="m1", text="查下天气和新闻", ts=now - 5000)],
        )
        db.save_turn_trace(
            TurnTrace(
                trace_id="tr_1",
                session_key=sk,
                started_at=now - 5000,
                ended_at=now - 4997,
                trigger_reason="at_bot",
                inbound_msg_ids=["m1"],
                rounds=2,
                llm_calls=2,
                prompt_tokens=3000,
                cached_tokens=0,
                completion_tokens=120,
                reasoning_tokens=100,
                ttft_ms=1100.0,
                total_ms=3000.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "查好啦，晴天 22 度！"}],
                bubbles_delivered=[{"bubble_index": 0, "status": "sent", "mode": "normal"}],
                tool_calls_log=[
                    {"round": 1, "name": "web_search", "is_error": False, "duration_ms": 400.0},
                    {"round": 1, "name": "memory_search", "is_error": False, "duration_ms": 30.0},
                    {"round": 2, "name": "emit_reply", "is_error": False, "is_terminal": True, "duration_ms": 5.0},
                ],
                shadow_mode=False,
            )
        )

        # Surface compaction happens before Turn 2 -> Turn 2 cache cliff should attribute post_compaction!
        ev_store.add_compaction(
            SurfaceCompaction(
                compaction_id="cmp_1",
                session_key=SessionKey.parse(sk),
                start_seq=1,
                end_seq=1,
                summary_text="Earlier chat summary",
                created_at=now - 4800,
                token_estimate=60,
            )
        )

        # Turn 2: post-compaction cache drop + forward delivery
        _append_inbound(
            ev_store,
            [_make_inbound(session_key=sk, msg_id="m2", text="写个完整教程", ts=now - 4700)],
        )
        db.save_turn_trace(
            TurnTrace(
                trace_id="tr_2",
                session_key=sk,
                started_at=now - 4700,
                ended_at=now - 4695,
                trigger_reason="at_bot",
                inbound_msg_ids=["m2"],
                rounds=1,
                llm_calls=1,
                prompt_tokens=4000,
                cached_tokens=800,
                completion_tokens=400,
                reasoning_tokens=150,
                ttft_ms=1500.0,
                total_ms=5000.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "```python\nprint('hello')\n```" * 10}],
                bubbles_delivered=[{"bubble_index": 0, "status": "sent", "mode": "forward", "node_count": 3}],
                shadow_mode=False,
            )
        )

        # Turn 3: warm turn shortly after Turn 2 with severe prefix_shift + emoji hallucination + user correction right after!
        _append_inbound(
            ev_store,
            [_make_inbound(session_key=sk, msg_id="m3", text="这张图里写的啥", ts=now - 4600)],
        )
        db.save_turn_trace(
            TurnTrace(
                trace_id="tr_3",
                session_key=sk,
                started_at=now - 4600,
                ended_at=now - 4588,
                trigger_reason="human_group_photo",
                inbound_msg_ids=["m3", "m3b"],  # 1 debounce merge
                rounds=2,
                llm_calls=2,
                prompt_tokens=4500,
                cached_tokens=500,
                completion_tokens=150,
                reasoning_tokens=180,
                ttft_ms=11_500.0,
                total_ms=12_000.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "我觉得是猫"}],
                bubbles_delivered=[{"bubble_index": 0, "status": "failed", "mode": "normal", "error": "ws_closed"}],
                tool_calls_log=[
                    {
                        "round": 1,
                        "name": "send_emoji",
                        "is_error": True,
                        "output_preview": json.dumps({"ok": False, "error": "emoji_not_found"}),
                        "duration_ms": 8.0,
                    },
                    {
                        "round": 2,
                        "name": "emit_reply",
                        "is_error": False,
                        "is_terminal": True,
                        "duration_ms": 4.0,
                    },
                ],
                shadow_mode=False,
            )
        )
        # Human complains right after Turn 3!
        _append_inbound(
            ev_store,
            [_make_inbound(session_key=sk, msg_id="m4", text="看错图了，答非所问", ts=now - 4570)],
        )

        # Confirm zero telemetry_events rows exist.
        assert db.get_counts()["telemetry_events"] == 0

        analyzer = HarnessDiagnosticsAnalyzer(db)
        report = analyzer.analyze(hours=24.0, now_ts=now)

        assert isinstance(report, DiagnosticsReport)
        assert report.overview.total_turns == 3
        assert report.overview.replied_turns == 3
        assert report.overview.health_score < 100
        assert report.latency_waterfall.has_telemetry_waterfall is False
        assert report.latency_waterfall.llm_ttft_ms.count == 3
        assert report.latency_waterfall.llm_ttft_ms.p95_ms >= 11_500.0
        assert report.gate_funnel.source == "retroactive_traces"
        assert report.gate_funnel.debounce_merged == 1

        # Cache cliff attribution: cold_idle (tr_1), post_compaction (tr_2), prefix_shift (tr_3)
        assert report.cache_analysis.cliff_by_reason.get("cold_idle") == 1
        assert report.cache_analysis.cliff_by_reason.get("post_compaction") == 1
        assert report.cache_analysis.cliff_by_reason.get("prefix_shift") == 1
        assert report.cache_analysis.sample_cliffs[0].reason == "prefix_shift"
        assert report.cache_analysis.sample_cliffs[0].trace_id == "tr_3"

        # Tool health & parallel batch adoption
        assert report.tool_health.total_calls == 5
        assert report.tool_health.parallel_batches == 1
        assert report.tool_health.parallel_batch_adoption_rate == pytest.approx(1.0)

        # Delivery health
        assert report.delivery_health.normal_deliveries == 2
        assert report.delivery_health.forward_deliveries == 1
        assert report.delivery_health.failed_count == 1
        assert report.delivery_health.avg_nodes_per_forward == pytest.approx(3.0)

        # tr_3 failed to send; the last visible reply is tr_2.
        assert len(report.user_feedback_hints) == 1
        assert report.user_feedback_hints[0].preceding_trace_id == "tr_2"

        # Deterministic recommendations generated (P0 delivery failure + P0 warm cache / P1 TTFT)
        rec_codes = {r.code for r in report.recommendations}
        assert "outbound_delivery_failures" in rec_codes
        assert "kv_cache_prefix_instability" in rec_codes
        assert "high_ttft_latency" in rec_codes

        # Export formats work cleanly
        as_dict = report.to_dict()
        assert as_dict["overview"]["total_turns"] == 3
        md = report.to_markdown()
        assert "# FishHarness Diagnostics Report" in md
        assert "## 2. Latency Waterfall (ms)" in md
        assert "outbound_delivery_failures" in md


def test_diagnostics_analyzer_enriched_telemetry_and_llm_review(tmp_path: Path) -> None:
    now = 1_700_060_000.0
    sk_group = f"group:{GROUP_ID}"
    sk_priv = f"private:{OWNER_QQ}"

    with HarnessDB(tmp_path / "enriched.db") as db:
        tstore = TelemetryStore(db)

        # Save 2 traces + full telemetry events
        t1 = TurnTrace(
            trace_id="tr_e1",
            session_key=sk_group,
            started_at=now - 600,
            ended_at=now - 596,
            trigger_reason="at_bot",
            rounds=1,
            llm_calls=1,
            prompt_tokens=4000,
            cached_tokens=3600,
            completion_tokens=900,
            reasoning_tokens=850,
            ttft_ms=1800.0,
            total_ms=3600.0,
            action_taken="emit_reply",
            bubbles_emitted=[{"text": "好滴"}],
            shadow_mode=False,
        )
        t2 = TurnTrace(
            trace_id="tr_e2",
            session_key=sk_priv,
            started_at=now - 300,
            ended_at=now - 295,
            trigger_reason="private_chat",
            rounds=1,
            llm_calls=1,
            prompt_tokens=3000,
            cached_tokens=2700,
            completion_tokens=100,
            reasoning_tokens=100,
            ttft_ms=900.0,
            total_ms=1400.0,
            action_taken="error",
            error="LLMProviderError: sk-secretkey1234567890 failed for user alice@example.com 13812345678",
            shadow_mode=False,
        )
        db.save_turn_trace(t1)
        db.save_turn_trace(t2)

        tstore.record_ingress(session_key="group:777777777", allowed=False, decode_ms=2.0, ts=now - 700)
        tstore.record_gate(session_key=sk_group, action="wake", reason="at_bot", pending_count=2, ts=now - 601)
        tstore.record_gate(session_key=sk_group, action="passive_buffer", reason="ambient_rate_limited", ts=now - 550)
        tstore.record_gate(session_key=sk_group, action="passive_buffer", reason="ambient_sticker_only", ts=now - 540)
        tstore.record_gate(session_key=sk_group, action="passive_buffer", reason="peer_bot_passive", ts=now - 530)

        tstore.record_waterfall(
            session_key=sk_group,
            trace_id="tr_e1",
            trigger_reason="at_bot",
            action_taken="emit_reply",
            rounds=1,
            llm_calls=1,
            enrichment_ms=620.0,
            surface_build_ms=18.0,
            queue_wait_ms=3500.0,
            llm_ttft_ms=1800.0,
            llm_decode_ms=900.0,
            tool_exec_ms=120.0,
            delivery_ms=250.0,
            total_ms=7208.0,
            prompt_tokens=4000,
            cached_tokens=3600,
            completion_tokens=900,
            reasoning_tokens=850,
            shadow_mode=False,
            ts=now - 596,
        )
        tstore.record_delivery(
            session_key=sk_group,
            trace_id="tr_e1",
            mode="normal",
            status="sent",
            bubble_count=2,
            fell_back_to_normal=True,
            duration_ms=250.0,
            error="forward_rpc_unsupported",
            ts=now - 595,
        )
        tstore.emit_turn_quality_signals(
            t1,
            waterfall={"enrichment_ms": 620.0, "queue_wait_ms": 3500.0},
            delivery={"fell_back_to_normal": True, "status": "sent"},
            ts=now - 595,
        )
        tstore.emit_turn_quality_signals(t2, ts=now - 295)
        tstore.record_sleep(
            session_key=sk_group,
            duration_ms=900.0,
            prompt_tokens=1500,
            completion_tokens=200,
            events_processed=10,
            claims_added=3,
            episodes_added=1,
            compacted=True,
            ts=now - 100,
        )

        analyzer = HarnessDiagnosticsAnalyzer(db)
        report = analyzer.analyze(hours=24.0, now_ts=now)

        assert report.latency_waterfall.has_telemetry_waterfall is True
        assert report.latency_waterfall.enrichment_ms.p95_ms == pytest.approx(620.0)
        assert report.latency_waterfall.queue_wait_ms.p95_ms == pytest.approx(3500.0)
        assert report.latency_waterfall.surface_build_ms.p50_ms == pytest.approx(18.0)
        assert report.latency_waterfall.delivery_ms.p50_ms == pytest.approx(250.0)

        assert report.gate_funnel.wake == 1
        assert report.gate_funnel.ambient_rate_limited == 1
        assert report.gate_funnel.ambient_sticker_only == 1
        assert report.gate_funnel.peer_bot_passive == 1
        assert report.gate_funnel.unapproved_drop == 1
        assert report.gate_funnel.debounce_merged == 1

        assert report.delivery_health.forward_fallback_count == 1
        assert report.delivery_health.forward_fallback_rate == pytest.approx(1.0)
        assert report.overview.total_tokens.background_total == 1700
        assert report.sleep_health.claims_added == 3

        # Zero duplicate counting of signals between persisted quality.signal & retroactive scan!
        sig_map = {g.code: g.count for g in report.quality_signals.grouped}
        assert sig_map["overthinking_casual"] == 1
        assert sig_map["provider_error"] == 1
        assert sig_map["forward_fallback"] == 1

        # Session-scoped filter works
        scoped = analyzer.analyze(hours=24.0, session_key=sk_group, now_ts=now)
        assert scoped.overview.total_turns == 1
        assert scoped.overview.error_turns == 0

        # Privacy-redacted LLM review prompt scrubs raw IDs, secrets, emails, phones!
        prompt = build_llm_review_prompt(report, redact=True)
        assert OWNER_QQ not in prompt
        assert GROUP_ID not in prompt
        assert "sk-secretkey1234567890" not in prompt
        assert "alice@example.com" not in prompt
        assert "13812345678" not in prompt
        assert "[REDACTED_KEY]" in prompt
        assert "[REDACTED_EMAIL]" in prompt
        assert "[REDACTED_PHONE]" in prompt

        # Async run_llm_review uses background lane and returns review text
        captured: list[dict[str, Any]] = []

        class _FakeProvider:
            async def chat(
                self,
                messages: Sequence[LLMMessage],
                *,
                tools: Sequence[LLMToolSpec] | None = None,
                effort: str = "low",
                max_tokens: int = 1200,
                lane: str = "foreground",
                model: str | None = None,
            ) -> LLMResponse:
                captured.append({"messages": list(messages), "tools": tools, "lane": lane, "effort": effort})
                return LLMResponse(
                    content="1. Fix forward fallback.\n2. Reduce queue wait.",
                    usage=LLMUsage(prompt_tokens=300, completion_tokens=40),
                )

        review = asyncio.run(run_llm_review(report, _FakeProvider()))
        assert "Fix forward fallback" in review
        assert captured[0]["lane"] == "background"
        assert captured[0]["tools"] is None


# ----------------------------------------------------------------------
# 5. PII Redactor, Failure-to-Regression Miner & ShadowReplayRunner Integration
# ----------------------------------------------------------------------


def test_pii_redactor_determinism_and_scrubbing() -> None:
    redactor = PIIRedactor()
    assert redactor.map_user_id(OWNER_QQ, role="owner") == "owner_1"
    assert redactor.map_user_id(OWNER_QQ, role="owner") == "owner_1"
    assert redactor.map_user_id(HUMAN_A, role="human") == "user_1"
    assert redactor.map_user_id(PEER_BOT, role="peer_bot") == "peer_bot_1"
    assert redactor.map_group_id(GROUP_ID) == "group_1"
    redactor.register_name("张三同学", "user_1")

    dirty = (
        f"找张三同学({HUMAN_A})，群{GROUP_ID}，邮箱 test.user@example.org，"
        "手机 13987654321，key=sk-live9876543210abcdef，"
        "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig，"
        "https://cdn.example.com/file.png?token=supersecretvalue123&size=2，"
        r"本地路径 C:\Users\Someone\Documents\secret.txt 和 /home/alice/secrets.env"
    )
    clean = redactor.redact_text(dirty)
    for forbidden in (
        HUMAN_A,
        GROUP_ID,
        "张三同学",
        "test.user@example.org",
        "13987654321",
        "sk-live9876543210abcdef",
        "eyJhbGciOiJIUzI1NiJ9",
        "supersecretvalue123",
        r"C:\Users\Someone",
        "/home/alice/secrets.env",
    ):
        assert forbidden not in clean, f"Leaked sensitive token {forbidden!r} in {clean!r}"
    assert "user_1" in clean
    assert "group_1" in clean
    assert "[REDACTED_EMAIL]" in clean
    assert "[REDACTED_PHONE]" in clean
    assert "[REDACTED_KEY]" in clean
    assert "[REDACTED_PATH]" in clean


def test_mine_regression_cases_redacted_and_executable_in_shadow_replay(tmp_path: Path) -> None:
    now = 1_700_070_000.0
    sk_group = f"group:{GROUP_ID}"
    sk_priv = f"private:{OWNER_QQ}"

    with HarnessDB(tmp_path / "mine.db") as db:
        ev_store = SessionEventStore(db)
        tstore = TelemetryStore(db)

        # Context + anomalous group turn (tool_error + emoji_hallucination)
        ctx_ev = _make_inbound(
            session_key=sk_group,
            msg_id="m_ctx_1",
            sender_id=HUMAN_B,
            sender_name="Bob真实昵称",
            text=f"联系我 bob@corp.com 或 13800138000",
            ts=now - 200,
        )
        trig_ev = _make_inbound(
            session_key=sk_group,
            msg_id="m_trig_1",
            sender_id=HUMAN_A,
            sender_name="Alice真实昵称",
            text="帮我查下今天的天气并发表情 sk-mysecretkey12345678",
            ts=now - 180,
            mentions_bot=True,
            quote=QuoteInfo(
                msg_id="m_ctx_1",
                sender_id=HUMAN_B,
                sender_name="Bob真实昵称",
                sender_role="human",
                text_preview="联系我 bob@corp.com",
            ),
        )
        _append_inbound(ev_store, [ctx_ev])
        _append_inbound(ev_store, [trig_ev])

        tr_tool = TurnTrace(
            trace_id="tr_mine_tool",
            session_key=sk_group,
            started_at=now - 180,
            ended_at=now - 176,
            trigger_reason="at_bot",
            inbound_msg_ids=["m_trig_1"],
            rounds=2,
            llm_calls=2,
            prompt_tokens=3200,
            cached_tokens=2900,
            completion_tokens=90,
            ttft_ms=950.0,
            total_ms=3500.0,
            action_taken="emit_reply",
            bubbles_emitted=[{"text": f"好的 Alice真实昵称，已查到"}],
            tool_calls_log=[
                {
                    "round": 1,
                    "name": "web_search",
                    "is_error": True,
                    "output_preview": json.dumps({"ok": False, "error": "search_backend_down"}),
                    "duration_ms": 1200.0,
                },
                {
                    "round": 1,
                    "name": "send_emoji",
                    "is_error": True,
                    "output_preview": json.dumps({"ok": False, "error": "invalid_emoji_id_format"}),
                    "duration_ms": 10.0,
                },
            ],
            shadow_mode=False,
        )
        db.save_turn_trace(tr_tool)
        tstore.emit_turn_quality_signals(tr_tool, ts=now - 176)

        # Anomalous private owner turn (overthinking_casual + user_correction_hint)
        owner_ev = _make_inbound(
            session_key=sk_priv,
            msg_id="m_priv_1",
            sender_id=OWNER_QQ,
            sender_name="主人真名",
            sender_role="owner",
            text=r"看下 C:\Users\Owner\Desktop\report.png",
            ts=now - 120,
            attachments=[
                MediaAttachment(
                    media_id="img_raw_1",
                    kind="image",
                    mime_type="image/png",
                    local_path=r"C:\Users\Owner\Desktop\report.png",
                    url="https://example.com/p.png?rkey=secret99999999999999999999",
                )
            ],
        )
        _append_inbound(ev_store, [owner_ev])
        tr_owner = TurnTrace(
            trace_id="tr_mine_owner",
            session_key=sk_priv,
            started_at=now - 120,
            ended_at=now - 115,
            trigger_reason="private_chat",
            inbound_msg_ids=["m_priv_1"],
            rounds=1,
            llm_calls=1,
            prompt_tokens=2500,
            cached_tokens=2100,
            completion_tokens=950,
            reasoning_tokens=920,
            ttft_ms=1100.0,
            total_ms=4200.0,
            action_taken="emit_reply",
            bubbles_emitted=[{"text": "看到了"}],
            shadow_mode=False,
        )
        db.save_turn_trace(tr_owner)
        _append_inbound(
            ev_store,
            [
                _make_inbound(
                    session_key=sk_priv,
                    msg_id="m_priv_2",
                    sender_id=OWNER_QQ,
                    sender_name="主人真名",
                    sender_role="owner",
                    text="你看错图了！",
                    ts=now - 100,
                )
            ],
        )

        # Preempted turn without committed inbound_batch (reconstructed from inbound_summary)
        tr_preempt = TurnTrace(
            trace_id="tr_mine_preempt",
            session_key=sk_group,
            started_at=now - 60,
            ended_at=now - 56,
            trigger_reason="ambient_human_group",
            inbound_msg_ids=["m_preempt_1"],
            inbound_summary=[
                {
                    "msg_id": "m_preempt_1",
                    "sender_id": HUMAN_A,
                    "sender_name": "Alice真实昵称",
                    "sender_role": "human",
                    "text": "等一下我补充一句",
                    "mentions_bot": False,
                }
            ],
            total_ms=4000.0,
            action_taken="preempted",
            shadow_mode=False,
        )
        db.save_turn_trace(tr_preempt)

        # Mine all anomalies with default redaction
        bundle = mine_regression_cases(db, hours=24.0, limit=10, redact=True, now_ts=now)
        assert bundle["mined_summary"]["total_mined"] == 3
        serialized = json.dumps(bundle, ensure_ascii=False)

        # Zero raw PII, secrets, or local paths in mined regression dataset!
        for secret in (
            OWNER_QQ,
            GROUP_ID,
            HUMAN_A,
            HUMAN_B,
            "Alice真实昵称",
            "Bob真实昵称",
            "主人真名",
            "bob@corp.com",
            "13800138000",
            "sk-mysecretkey12345678",
            r"C:\Users\Owner",
            "secret99999999999999999999",
        ):
            assert secret not in serialized, f"PII leaked into mined dataset: {secret!r}"

        # Validates 100% against ReplayDataset schema!
        dataset = ReplayDataset.model_validate(bundle)
        assert len(dataset.scenarios) == 3

        # Category filtering works cleanly (both by signal code and by anomaly category)
        tool_only = mine_regression_dataset(
            db, hours=24.0, categories=["tool_error"], redact=True, now_ts=now
        )
        assert len(tool_only.scenarios) == 1
        assert "tool_error" in tool_only.scenarios[0].metadata["anomaly_codes"]

        # Quote referential integrity preserved under deterministic redaction!
        tool_sc = tool_only.scenarios[0]
        assert len(tool_sc.context_events) == 1
        assert tool_sc.trigger_batch[0].quote is not None
        assert tool_sc.trigger_batch[0].quote.msg_id == tool_sc.context_events[0].msg_id
        assert tool_sc.trigger_batch[0].quote.sender_id == tool_sc.context_events[0].sender_id

        # End-to-end execution through ShadowReplayRunner(mode="mock")!
        cfg = HarnessConfig(
            bot_qq=BOT_QQ,
            owner_qq="owner_1",
            allowed_group_ids=["group_1"],
            outbound_enabled=False,
        )
        runner = ShadowReplayRunner(cfg, mode="mock")
        scorecard = asyncio.run(runner.run(dataset))
        assert scorecard.total_scenarios == 3
        assert scorecard.total_invariant_violations == 0
        assert scorecard.error_turns == 0


def test_empty_db_diagnostics_and_regression_mining(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "empty.db") as db:
        report = HarnessDiagnosticsAnalyzer(db).analyze(hours=24.0)
        assert report.overview.total_turns == 0
        assert report.overview.health_score == 100
        assert report.overview.health_grade == "A"
        assert report.recommendations == []
        assert report.to_dict()["overview"]["health_score"] == 100
        assert "No critical anomalies detected" in report.to_markdown()

        mined = mine_regression_cases(db, hours=168.0, redact=True)
        assert mined["mined_summary"]["total_mined"] == 0
        ds = ReplayDataset.model_validate(mined)
        assert ds.scenarios == []


def test_telemetry_store_auto_prune_and_multithread_safety(tmp_path: Path) -> None:
    import threading

    with HarnessDB(tmp_path / "mt.db") as db:
        # 1. Multithreaded write safety
        tstore = TelemetryStore(db, retention_days=30, max_rows=5000, prune_every_n_writes=1000)
        errors: list[Exception] = []

        def _worker(tid: int) -> None:
            try:
                for i in range(25):
                    tstore.record_gate(
                        session_key=f"group:{GROUP_ID}",
                        msg_id=f"mt_{tid}_{i}",
                        action="wake",
                        reason="ambient_human_group",
                    )
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(idx,)) for idx in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert errors == []
        assert tstore.error_count == 0
        assert db.get_counts()["telemetry_events"] == 200

        # 2. Automatic periodic pruning triggered on write count threshold
        capped_store = TelemetryStore(db, retention_days=30, max_rows=100, prune_every_n_writes=10)
        for i in range(12):
            capped_store.record_gate(
                session_key=f"group:{GROUP_ID}",
                msg_id=f"cap_{i}",
                action="passive_buffer",
                reason="ambient_rate_limited",
            )
        # After 10th write, auto-prune capped table to 100 rows; +2 more writes -> 102 rows.
        assert db.get_counts()["telemetry_events"] <= 105
        assert capped_store.maybe_prune(force=True) >= 0
        assert db.get_counts()["telemetry_events"] == 100


def test_live_blindspot_signals_image_cutoff_and_delivery_missing(tmp_path: Path) -> None:
    base_ts = 1_700_080_000.0
    prev = TurnTrace(
        trace_id="tr_b0",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts,
        ended_at=base_ts + 2.0,
        prompt_tokens=6000,
        cached_tokens=5700,
        action_taken="emit_reply",
        shadow_mode=False,
    )
    # Image cutoff pruning mid-prefix causes severe cliff -> attributed to image_cutoff_pruned
    cur = TurnTrace(
        trace_id="tr_b1",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 20.0,
        ended_at=base_ts + 25.0,
        rounds=1,
        llm_calls=1,
        prompt_tokens=6200,
        cached_tokens=400,
        action_taken="emit_reply",
        bubbles_emitted=[{"text": "hi"}],
        bubbles_delivered=[],
        shadow_mode=False,
    )
    sigs = detect_turn_quality_signals(
        cur,
        waterfall={"image_cutoff_seq_before": 10, "image_cutoff_seq_after": 15, "pruned_image_events": 2},
        previous_trace=prev,
        check_delivery_missing=True,
    )
    sig_map = {s.signal_code: s for s in sigs}
    assert "cache_cliff" in sig_map
    assert sig_map["cache_cliff"].details["cache_cliff_reason"] == "image_cutoff_pruned"
    assert sig_map["cache_cliff"].severity == "error"
    assert "delivery_missing" in sig_map
    assert sig_map["delivery_missing"].severity == "error"

    # High-latency superseded turn escalates superseded_yield to warn
    sup_slow = TurnTrace(
        trace_id="tr_b2",
        session_key=f"group:{GROUP_ID}",
        started_at=base_ts + 40.0,
        action_taken="superseded",
        total_ms=35_000.0,
    )
    sup_sigs = detect_turn_quality_signals(sup_slow)
    assert len(sup_sigs) == 1
    assert sup_sigs[0].signal_code == "superseded_yield"
    assert sup_sigs[0].severity == "warn"

    # record_llm_call & record_onebot_ws helper smoke test
    with HarnessDB(tmp_path / "extra_ev.db") as db:
        tstore = TelemetryStore(db)
        assert tstore.record_llm_call(
            session_key=f"group:{GROUP_ID}",
            trace_id="tr_b1",
            round_index=1,
            lane="foreground",
            ttft_ms=1200.0,
            total_ms=3100.0,
            prompt_tokens=6200,
            cached_tokens=400,
        )
        assert tstore.record_onebot_ws(event_kind="reconnect_failed", reconnect_count=3, error="timeout")
        counts = tstore.get_event_counts()
        assert counts["llm.call"] == 1
        assert counts["onebot.ws_event"] == 1


def test_p1_2_save_turn_trace_bubbles_delivered_accounting(tmp_path: Path) -> None:
    now = 1_700_090_000.0
    sk = f"group:{GROUP_ID}"
    with HarnessDB(tmp_path / "p1_2.db") as db:
        # 1. Mixed normal receipts: aborted/failed/blocked MUST NOT be counted as delivered.
        db.save_turn_trace(
            TurnTrace(
                trace_id="tr_p12_normal",
                session_key=sk,
                started_at=now,
                ended_at=now + 1.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "a"}, {"text": "b"}, {"text": "c"}, {"text": "d"}],
                bubbles_delivered=[
                    {"bubble_index": 0, "status": "sent", "mode": "normal"},
                    {"bubble_index": 1, "status": "aborted", "mode": "normal"},
                    {"bubble_index": 2, "status": "failed", "mode": "normal", "error": "retcode=1200"},
                    {"bubble_index": 3, "status": "blocked", "mode": "normal", "error": "peer_bot"},
                ],
                shadow_mode=False,
            )
        )
        # 2. Multi-node merged forward: mode="forward", status="sent", node_count=8 -> counts 8!
        db.save_turn_trace(
            TurnTrace(
                trace_id="tr_p12_fwd8",
                session_key=sk,
                started_at=now + 10.0,
                ended_at=now + 12.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "long content", "as_forward": True}],
                bubbles_delivered=[
                    {"bubble_index": 0, "status": "sent", "mode": "forward", "node_count": 8},
                ],
                shadow_mode=False,
            )
        )
        # 3. Failed forward + dry_run forward + normal sent combo
        db.save_turn_trace(
            TurnTrace(
                trace_id="tr_p12_combo",
                session_key=sk,
                started_at=now + 20.0,
                ended_at=now + 22.0,
                action_taken="emit_reply",
                bubbles_emitted=[{"text": "long"}, {"text": "voice"}],
                bubbles_delivered=[
                    {"bubble_index": 0, "status": "failed", "mode": "forward", "node_count": 8},
                    {"bubble_index": 1, "status": "dry_run", "mode": "forward", "node_count": 5},
                    {"bubble_index": 2, "status": "sent", "mode": "normal"},
                ],
                shadow_mode=True,
            )
        )

        rows = {
            r["trace_id"]: int(r["bubbles_delivered"])
            for r in db.connect().execute("SELECT trace_id, bubbles_delivered FROM turn_traces").fetchall()
        }
        assert rows["tr_p12_normal"] == 1
        assert rows["tr_p12_fwd8"] == 8
        assert rows["tr_p12_combo"] == 6


def test_section_c_extended_telemetry_fields_and_analyzer_surfacing(tmp_path: Path) -> None:
    now = 1_700_095_000.0
    sk = f"group:{GROUP_ID}"
    with HarnessDB(tmp_path / "section_c.db") as db:
        tstore = TelemetryStore(db)

        # Gate preempt_skipped
        tstore.record_gate(
            session_key=sk,
            msg_id="m_skip_1",
            action="passive_buffer",
            reason="preempt_skipped",
            ts=now - 200,
            extra={"elapsed_s": 14.2, "grace_s": 8.0, "committed": False},
        )
        tstore.record_gate(
            session_key=sk,
            msg_id="m_skip_2",
            action="passive_buffer",
            reason="preempt_skipped",
            ts=now - 180,
            extra={"elapsed_s": 22.0, "grace_s": 8.0, "committed": False},
        )

        # Ingress tile_max_overlap_ratio & media_download_error
        tstore.record_ingress(
            session_key=sk,
            msg_id="m_img_1",
            sender_role="human",
            allowed=True,
            decode_ms=42.0,
            media_count=1,
            long_image_tiles=4,
            tile_max_overlap_ratio=0.88,
            orig_w=1080,
            orig_h=4600,
            vision_w=1080,
            vision_h=1400,
            ts=now - 150,
        )
        tstore.record_ingress(
            session_key=sk,
            msg_id="m_img_2",
            sender_role="human",
            allowed=True,
            decode_ms=5020.0,
            media_count=1,
            media_download_ms=5000.0,
            media_download_error="TimeoutError: download timed out",
            ts=now - 140,
        )

        # Sleep consolidation extended integrity metrics
        tstore.record_sleep(
            session_key=sk,
            duration_ms=1500.0,
            prompt_tokens=2000,
            completion_tokens=300,
            events_processed=25,
            claims_added=4,
            claims_embedded_count=3,
            claims_unmapped_person_id_count=1,
            profiles_updated_count=2,
            max_profile_chars=2000,
            profile_truncated_count=1,
            episodes_added=1,
            compacted=False,
            ts=now - 100,
        )

        # Quality signal quote_msg_id_dropped
        tstore.record_quality_signal(
            session_key=sk,
            trace_id="tr_q1",
            signal_code="quote_msg_id_dropped",
            severity="warn",
            category="tool",
            summary="Dropped unknown quote_msg_id=893095034",
            details={"quote_msg_id": "893095034"},
            ts=now - 80,
        )

        funnel = tstore.get_gate_funnel()
        assert funnel["preempt_skipped"] == 2

        report = HarnessDiagnosticsAnalyzer(db).analyze(hours=24.0, now_ts=now)
        assert report.gate_funnel.preempt_skipped == 2
        assert report.ingress_health.total_decoded == 2
        assert report.ingress_health.max_tile_overlap_ratio == pytest.approx(0.88)
        assert report.ingress_health.high_overlap_tiles_count == 1
        assert report.ingress_health.media_download_errors == 1

        assert report.sleep_health.claims_embedded_count == 3
        assert report.sleep_health.claims_unmapped_person_id_count == 1
        assert report.sleep_health.profiles_updated_count == 2
        assert report.sleep_health.max_profile_chars == 2000
        assert report.sleep_health.profile_truncated_count == 1

        sig_codes = {g.code for g in report.quality_signals.grouped}
        assert "quote_msg_id_dropped" in sig_codes

        rec_codes = {r.code for r in report.recommendations}
        assert {
            "sleep_unmapped_person_ids",
            "person_profile_truncation",
            "long_image_tile_overlap_high",
            "ingress_media_download_errors",
            "hallucinated_quote_msg_id",
            "frequent_preempt_skipped",
        }.issubset(rec_codes)




"""Zero-LLM-cost Harness Diagnostics Engine & optional privacy-redacted LLM reviewer.

Analyzes both newly recorded ``telemetry_events`` AND historical ``turn_traces`` /
``session_events`` / ``surface_compactions`` / ``episodes`` so operators get full
quantitative diagnostics immediately on Day 1 and enriched waterfall/gate-funnel
visibility as structured telemetry accumulates.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field

from fish_harness.store.db import HarnessDB
from fish_harness.store.telemetry import (
    EVENT_DELIVERY_OUTCOME,
    EVENT_GATE_DECISION,
    EVENT_INGRESS_DECODED,
    EVENT_QUALITY_SIGNAL,
    EVENT_SLEEP_CONSOLIDATION,
    EVENT_TOOL_OUTCOME,
    EVENT_TURN_WATERFALL,
    QualitySignal,
    classify_cache_cliff_reason,
    detect_turn_quality_signals,
    detect_user_correction_hint,
    extract_tool_error_code,
)
from fish_harness.types import InboundEvent, LLMMessage, ReasoningEffort

from .regression_miner import PIIRedactor


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(len(ordered) * pct)) - 1))
    return round(ordered[idx], 2)


def _stage_stats(values: Sequence[float]) -> "StageLatencyStats":
    cleaned = [float(v) for v in values if v is not None and float(v) >= 0.0]
    if not cleaned:
        return StageLatencyStats()
    return StageLatencyStats(
        count=len(cleaned),
        p50_ms=_percentile(cleaned, 0.50),
        p90_ms=_percentile(cleaned, 0.90),
        p95_ms=_percentile(cleaned, 0.95),
        max_ms=round(max(cleaned), 2),
        avg_ms=round(sum(cleaned) / len(cleaned), 2),
    )


def _fmt_ts(ts: float) -> str:
    if not ts or ts <= 0:
        return "-"
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return str(ts)


# ----------------------------------------------------------------------
# Pydantic Diagnostics Report Models
# ----------------------------------------------------------------------


class TokenBreakdown(BaseModel):
    """Foreground vs background token accounting."""

    foreground_prompt: int = 0
    foreground_cached: int = 0
    foreground_completion: int = 0
    foreground_reasoning: int = 0
    foreground_total: int = 0
    background_prompt: int = 0
    background_completion: int = 0
    background_total: int = 0
    grand_total: int = 0


class OverviewMetrics(BaseModel):
    """Top-level health scorecard and turn outcome distribution."""

    health_score: int = 100
    health_grade: Literal["A", "B", "C", "D", "F"] = "A"
    total_turns: int = 0
    replied_turns: int = 0
    silent_turns: int = 0
    unresolved_turns: int = 0
    cued_turns: int = 0
    error_turns: int = 0
    preempted_turns: int = 0
    superseded_turns: int = 0
    reply_rate: float = 0.0
    silent_rate: float = 0.0
    error_rate: float = 0.0
    preempt_rate: float = 0.0
    avg_llm_calls_per_turn: float = 0.0
    avg_rounds_per_turn: float = 0.0
    weighted_cache_hit_ratio: float = 0.0
    total_tokens: TokenBreakdown = Field(default_factory=TokenBreakdown)
    by_action: dict[str, int] = Field(default_factory=dict)
    by_trigger_reason: dict[str, int] = Field(default_factory=dict)
    active_sessions: int = 0


class StageLatencyStats(BaseModel):
    """Percentile latency distribution for one turn pipeline stage."""

    count: int = 0
    p50_ms: float = 0.0
    p90_ms: float = 0.0
    p95_ms: float = 0.0
    max_ms: float = 0.0
    avg_ms: float = 0.0


class LatencyWaterfallReport(BaseModel):
    """End-to-end turn latency breakdown across every pipeline stage."""

    enrichment_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    surface_build_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    queue_wait_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    llm_ttft_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    llm_decode_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    tool_exec_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    delivery_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    total_ms: StageLatencyStats = Field(default_factory=StageLatencyStats)
    has_telemetry_waterfall: bool = False


class GateFunnelReport(BaseModel):
    """Pre-Gate ingress/wake/drop funnel breakdown."""

    source: Literal["telemetry", "retroactive_traces", "hybrid"] = "retroactive_traces"
    total_decisions: int = 0
    wake: int = 0
    passive_buffer: int = 0
    ignore: int = 0
    ambient_rate_limited: int = 0
    ambient_sticker_only: int = 0
    peer_bot_passive: int = 0
    unapproved_drop: int = 0
    debounce_merged: int = 0
    preempt_skipped: int = 0
    by_action: dict[str, int] = Field(default_factory=dict)
    by_reason: dict[str, int] = Field(default_factory=dict)


class IngressHealthReport(BaseModel):
    """Multimodal ingress decoding, tiling overlap, and media download health."""

    total_decoded: int = 0
    allowed_count: int = 0
    unapproved_drops: int = 0
    decode_errors: int = 0
    media_count: int = 0
    long_image_tiles_total: int = 0
    gif_storyboards_total: int = 0
    max_tile_overlap_ratio: float = 0.0
    high_overlap_tiles_count: int = 0
    media_download_errors: int = 0
    sample_download_errors: list[str] = Field(default_factory=list)
    decode_p50_ms: float = 0.0
    decode_p95_ms: float = 0.0
    asr_p50_ms: float = 0.0
    asr_p95_ms: float = 0.0


class CacheCliffItem(BaseModel):
    """Single observed KV-cache hit cliff for targeted trace inspection."""

    trace_id: str
    session_key: str
    timestamp: float
    prompt_tokens: int
    cached_tokens: int
    cache_hit_ratio: float
    reason: str


class CacheAnalysisReport(BaseModel):
    """KV-cache stability, cold vs warm hit ratio, and cache cliff attribution."""

    weighted_hit_ratio: float = 0.0
    cold_hit_ratio: float = 0.0
    warm_hit_ratio: float = 0.0
    cold_prompt_tokens: int = 0
    warm_prompt_tokens: int = 0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    eligible_turns: int = 0
    cliff_count: int = 0
    cliff_by_reason: dict[str, int] = Field(default_factory=dict)
    sample_cliffs: list[CacheCliffItem] = Field(default_factory=list)


class ToolHealthEntry(BaseModel):
    """Per-tool reliability and latency metrics."""

    tool_name: str
    calls: int = 0
    errors: int = 0
    error_rate: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    max_ms: float = 0.0
    spooled_count: int = 0
    top_error_codes: dict[str, int] = Field(default_factory=dict)


class ToolHealthReport(BaseModel):
    """Aggregate tool reliability, latency, and parallel batching adoption."""

    total_calls: int = 0
    total_errors: int = 0
    overall_error_rate: float = 0.0
    parallel_batches: int = 0
    multi_tool_turns: int = 0
    total_tool_rounds: int = 0
    parallel_batch_adoption_rate: float = 0.0
    tools: list[ToolHealthEntry] = Field(default_factory=list)
    top_error_codes: dict[str, int] = Field(default_factory=dict)


class DeliveryHealthReport(BaseModel):
    """Normal bubble vs merged-forward delivery health and failure breakdown."""

    total_deliveries: int = 0
    normal_deliveries: int = 0
    forward_deliveries: int = 0
    forward_ratio: float = 0.0
    forward_fallback_count: int = 0
    forward_fallback_rate: float = 0.0
    failed_count: int = 0
    blocked_count: int = 0
    aborted_count: int = 0
    dry_run_count: int = 0
    sent_count: int = 0
    avg_nodes_per_forward: float = 0.0
    avg_bubbles_per_normal: float = 0.0
    by_forward_trigger: dict[str, int] = Field(default_factory=dict)


class QualitySignalGroup(BaseModel):
    """Grouped anomaly counts by (severity, code, category)."""

    severity: str
    code: str
    category: str
    count: int
    last_ts: float = 0.0


class AnomalyItem(BaseModel):
    """Actionable diagnostic anomaly record."""

    timestamp: float
    severity: str
    code: str
    category: str
    trace_id: str = ""
    session_key: str = ""
    summary: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class QualitySignalsReport(BaseModel):
    """Grouped quality signals and latest actionable anomaly feed."""

    total_signals: int = 0
    by_severity: dict[str, int] = Field(default_factory=dict)
    grouped: list[QualitySignalGroup] = Field(default_factory=list)
    latest_anomalies: list[AnomalyItem] = Field(default_factory=list)


class UserFeedbackHint(BaseModel):
    """Detected implicit user correction/complaint paired with the preceding bot trace."""

    timestamp: float
    session_key: str
    preceding_trace_id: str = ""
    msg_id: str = ""
    sender_role: str = "human"
    reason_tag: str
    matched_text: str = ""
    confidence: float = 0.8
    user_excerpt: str = ""
    bot_reply_preview: str = ""
    seconds_since_bot_reply: float | None = None


class SleepHealthReport(BaseModel):
    """Background sleep-time consolidation and surface compaction summary."""

    runs: int = 0
    compactions_created: int = 0
    events_processed: int = 0
    claims_added: int = 0
    claims_embedded_count: int = 0
    claims_unmapped_person_id_count: int = 0
    profiles_updated_count: int = 0
    max_profile_chars: int = 0
    profile_truncated_count: int = 0
    episodes_added: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0
    avg_duration_ms: float = 0.0


class DiagnosticRecommendation(BaseModel):
    """Deterministic engineering recommendation backed by concrete telemetry evidence."""

    priority: Literal["P0", "P1", "P2"]
    code: str
    category: str
    title: str
    evidence: str
    suggested_action: str


class DiagnosticsReport(BaseModel):
    """Complete structured FishHarness diagnostics report (JSON + Markdown exportable)."""

    generated_at: float = Field(default_factory=time.time)
    window_hours: float = 24.0
    since_ts: float = 0.0
    until_ts: float = 0.0
    session_key: str | None = None
    data_sources: dict[str, int] = Field(default_factory=dict)
    overview: OverviewMetrics = Field(default_factory=OverviewMetrics)
    latency_waterfall: LatencyWaterfallReport = Field(default_factory=LatencyWaterfallReport)
    gate_funnel: GateFunnelReport = Field(default_factory=GateFunnelReport)
    ingress_health: IngressHealthReport = Field(default_factory=IngressHealthReport)
    cache_analysis: CacheAnalysisReport = Field(default_factory=CacheAnalysisReport)
    tool_health: ToolHealthReport = Field(default_factory=ToolHealthReport)
    delivery_health: DeliveryHealthReport = Field(default_factory=DeliveryHealthReport)
    quality_signals: QualitySignalsReport = Field(default_factory=QualitySignalsReport)
    user_feedback_hints: list[UserFeedbackHint] = Field(default_factory=list)
    sleep_health: SleepHealthReport = Field(default_factory=SleepHealthReport)
    recommendations: list[DiagnosticRecommendation] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_markdown(self) -> str:
        ov = self.overview
        wf = self.latency_waterfall
        gf = self.gate_funnel
        ca = self.cache_analysis
        th = self.tool_health
        dh = self.delivery_health
        qs = self.quality_signals

        scope = self.session_key or "all sessions"
        lines: list[str] = [
            f"# FishHarness Diagnostics Report ({self.window_hours:g}h window | {scope})",
            f"_Generated at {_fmt_ts(self.generated_at)}_",
            "",
            "## 1. Overview Scorecard",
            f"- **Health Score**: **{ov.health_score}/100** (Grade `{ov.health_grade}`)",
            f"- **Turns**: `{ov.total_turns}` across `{ov.active_sessions}` active sessions "
            f"(reply `{ov.reply_rate * 100:.1f}%`, silent `{ov.silent_rate * 100:.1f}%`, "
            f"error `{ov.error_rate * 100:.1f}%`, preempt `{ov.preempt_rate * 100:.1f}%`)",
            f"- **Conversation** · explicit silence `{ov.silent_turns}`, unresolved `{ov.unresolved_turns}`, "
            f"follow-up wakes `{ov.by_trigger_reason.get('answer_to_fish', 0)}`, with cues `{ov.cued_turns}`",
            f"- **LLM Efficiency**: `{ov.avg_llm_calls_per_turn:.2f}` calls/turn, "
            f"`{ov.avg_rounds_per_turn:.2f}` rounds/turn, "
            f"weighted KV-cache hit **`{ov.weighted_cache_hit_ratio * 100:.1f}%`**",
            f"- **Tokens**: foreground `{ov.total_tokens.foreground_total:,}` "
            f"(prompt `{ov.total_tokens.foreground_prompt:,}`, cached `{ov.total_tokens.foreground_cached:,}`, "
            f"completion `{ov.total_tokens.foreground_completion:,}`, reasoning `{ov.total_tokens.foreground_reasoning:,}`) | "
            f"background `{ov.total_tokens.background_total:,}`",
            "",
            "## 2. Latency Waterfall (ms)",
            "| Stage | Samples | p50 | p90 | p95 | max |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, stat in (
            ("enrichment_ms", wf.enrichment_ms),
            ("surface_build_ms", wf.surface_build_ms),
            ("queue_wait_ms", wf.queue_wait_ms),
            ("llm_ttft_ms", wf.llm_ttft_ms),
            ("llm_decode_ms", wf.llm_decode_ms),
            ("tool_exec_ms", wf.tool_exec_ms),
            ("delivery_ms", wf.delivery_ms),
            ("total_ms", wf.total_ms),
        ):
            lines.append(
                f"| `{label}` | {stat.count} | {stat.p50_ms:.0f} | {stat.p90_ms:.0f} | {stat.p95_ms:.0f} | {stat.max_ms:.0f} |"
            )

        lines.extend(
            [
                "",
                "## 3. Pre-Gate Funnel",
                f"- Source: `{gf.source}` | Total decisions: `{gf.total_decisions}`",
                f"- `wake={gf.wake}`, `passive_buffer={gf.passive_buffer}`, `ignore={gf.ignore}`, "
                f"`debounce_merged={gf.debounce_merged}`, `unapproved_drop={gf.unapproved_drop}`, "
                f"`preempt_skipped={gf.preempt_skipped}`",
                f"- Filtered reasons: `ambient_rate_limited={gf.ambient_rate_limited}`, "
                f"`ambient_sticker_only={gf.ambient_sticker_only}`, `peer_bot_passive={gf.peer_bot_passive}`",
                "",
                "## 4. KV-Cache Stability",
                f"- Weighted hit: **`{ca.weighted_hit_ratio * 100:.1f}%`** "
                f"(cold `{ca.cold_hit_ratio * 100:.1f}%` vs warm **`{ca.warm_hit_ratio * 100:.1f}%`**)",
                f"- Cache cliffs (`prompt >= 2000 & hit < 70%`): `{ca.cliff_count}` / `{ca.eligible_turns}` eligible turns "
                f"({ca.cliff_by_reason or 'none'})",
            ]
        )
        if ca.sample_cliffs:
            lines.append("- Sample cliffs:")
            for c in ca.sample_cliffs[:5]:
                lines.append(
                    f"  - `{c.trace_id}` ({c.session_key}): hit `{c.cache_hit_ratio * 100:.1f}%` "
                    f"({c.cached_tokens}/{c.prompt_tokens}) reason=`{c.reason}`"
                )

        lines.extend(
            [
                "",
                "## 5. Tool Health",
                f"- Total calls: `{th.total_calls}`, errors: `{th.total_errors}` (`{th.overall_error_rate * 100:.1f}%`), "
                f"parallel batches: `{th.parallel_batches}` (adoption `{th.parallel_batch_adoption_rate * 100:.1f}%`)",
            ]
        )
        if th.tools:
            lines.extend(
                [
                    "| Tool | Calls | Errors | Error Rate | p50 (ms) | p95 (ms) | Top Errors |",
                    "|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for t in th.tools[:15]:
                top_err = ", ".join(f"{k}:{v}" for k, v in list(t.top_error_codes.items())[:3]) or "-"
                lines.append(
                    f"| `{t.tool_name}` | {t.calls} | {t.errors} | {t.error_rate * 100:.1f}% | "
                    f"{t.p50_ms:.0f} | {t.p95_ms:.0f} | {top_err} |"
                )

        lines.extend(
            [
                "",
                "## 6. Delivery Health",
                f"- Total deliveries: `{dh.total_deliveries}` (normal=`{dh.normal_deliveries}`, "
                f"forward=`{dh.forward_deliveries}`, forward_ratio=`{dh.forward_ratio * 100:.1f}%`)",
                f"- Forward fallbacks: `{dh.forward_fallback_count}` (`{dh.forward_fallback_rate * 100:.1f}%`) | "
                f"failed=`{dh.failed_count}`, blocked=`{dh.blocked_count}`, aborted=`{dh.aborted_count}`",
                "",
                "## 7. Quality Signals & Anomalies",
                f"- Total signals: `{qs.total_signals}` ({qs.by_severity or 'none'})",
            ]
        )
        if qs.grouped:
            for g in qs.grouped[:10]:
                lines.append(f"  - `[{g.severity.upper()}]` `{g.code}` ({g.category}): **{g.count}**")

        if self.user_feedback_hints:
            lines.extend(["", "## 8. Implicit User Feedback Hints"])
            for hint in self.user_feedback_hints[:8]:
                lines.append(
                    f"- `{hint.reason_tag}` after `{hint.preceding_trace_id or 'unknown'}` "
                    f"({hint.session_key}): \"{hint.user_excerpt[:80]}\""
                )

        lines.extend(["", "## 9. Prioritized Recommendations"])
        if not self.recommendations:
            lines.append("- No critical anomalies detected in the selected window.")
        else:
            for rec in self.recommendations:
                lines.append(
                    f"- **[{rec.priority}] {rec.title}** (`{rec.code}` / `{rec.category}`)\n"
                    f"  - Evidence: {rec.evidence}\n"
                    f"  - Action: {rec.suggested_action}"
                )

        return "\n".join(lines)


# ----------------------------------------------------------------------
# Zero-LLM Diagnostics Analyzer Engine
# ----------------------------------------------------------------------


class HarnessDiagnosticsAnalyzer:
    """Zero-LLM SQL/Python diagnostics analyzer operating on live or historical HarnessDB."""

    def __init__(self, db: HarnessDB, *, cold_idle_threshold_s: float = 3600.0) -> None:
        self.db = db
        self.cold_idle_threshold_s = max(60.0, float(cold_idle_threshold_s))

    def analyze(
        self,
        hours: float = 24.0,
        session_key: str | None = None,
        *,
        now_ts: float | None = None,
    ) -> DiagnosticsReport:
        """Produce a comprehensive DiagnosticsReport over the trailing ``hours`` window."""
        now = float(time.time() if now_ts is None else now_ts)
        window_hours = max(0.01, float(hours))
        since_ts = now - window_hours * 3600.0
        sk_filter = str(session_key).strip() if session_key else None

        traces = self.db.query_turn_traces(
            session_key=sk_filter,
            since_ts=since_ts,
            until_ts=now,
            limit=20_000,
            ascending=True,
        )
        telemetry_events = self.db.list_telemetry_events(
            session_key=sk_filter,
            since_ts=since_ts,
            until_ts=now,
            limit=50_000,
            ascending=True,
        )

        # Partition telemetry events by type.
        ingress_evs: list[dict[str, Any]] = []
        gate_evs: list[dict[str, Any]] = []
        waterfall_evs: list[dict[str, Any]] = []
        tool_evs: list[dict[str, Any]] = []
        delivery_evs: list[dict[str, Any]] = []
        signal_evs: list[dict[str, Any]] = []
        sleep_evs: list[dict[str, Any]] = []

        for ev in telemetry_events:
            et = ev["event_type"]
            if et == EVENT_INGRESS_DECODED:
                ingress_evs.append(ev)
            elif et == EVENT_GATE_DECISION:
                gate_evs.append(ev)
            elif et == EVENT_TURN_WATERFALL:
                waterfall_evs.append(ev)
            elif et == EVENT_TOOL_OUTCOME:
                tool_evs.append(ev)
            elif et == EVENT_DELIVERY_OUTCOME:
                delivery_evs.append(ev)
            elif et == EVENT_QUALITY_SIGNAL:
                signal_evs.append(ev)
            elif et == EVENT_SLEEP_CONSOLIDATION:
                sleep_evs.append(ev)

        compaction_times = self._load_compaction_times(sk_filter, since_ts=since_ts - 3600.0, until_ts=now)
        inbound_batches_by_session = self._load_inbound_batches(sk_filter, since_ts=since_ts, until_ts=now + 180.0)

        waterfall_by_trace = {ev["trace_id"]: ev["payload"] for ev in waterfall_evs if ev["trace_id"]}
        delivery_by_trace: dict[str, list[dict[str, Any]]] = {}
        for ev in delivery_evs:
            if ev["trace_id"]:
                delivery_by_trace.setdefault(ev["trace_id"], []).append(ev["payload"])

        # 1. Analyze Sleep Health (needed for background token accounting in Overview)
        sleep_health = self._compute_sleep_health(sleep_evs, sk_filter, since_ts, now)

        # 1b. Multimodal Ingress Health
        ingress_health = self._compute_ingress_health(ingress_evs)

        # 2. Latency Waterfall
        latency_waterfall = self._compute_latency_waterfall(traces, waterfall_evs, delivery_evs)

        # 3. Pre-Gate Funnel
        gate_funnel = self._compute_gate_funnel(traces, gate_evs, ingress_evs)

        # 4. KV-Cache Analysis (with cold vs warm split & cliff attribution)
        cache_analysis, cliff_causes_by_trace = self._compute_cache_analysis(
            traces, waterfall_by_trace, compaction_times
        )

        # 5. Tool Health
        tool_health = self._compute_tool_health(traces, tool_evs, waterfall_by_trace)

        # 6. Delivery Health
        delivery_health = self._compute_delivery_health(traces, delivery_evs)

        # 7. User Feedback Hints (persisted + retroactive session_events scan)
        user_feedback_hints = self._compute_user_feedback_hints(
            traces, signal_evs, inbound_batches_by_session
        )

        # 8. Quality Signals (persisted + retroactive detection, deduplicated)
        quality_signals = self._compute_quality_signals(
            traces,
            signal_evs,
            waterfall_by_trace,
            delivery_by_trace,
            compaction_times,
            user_feedback_hints,
            now=now,
        )

        # 9. Overview Scorecard & Health Score
        overview = self._compute_overview(
            traces=traces,
            cache_analysis=cache_analysis,
            latency_waterfall=latency_waterfall,
            tool_health=tool_health,
            delivery_health=delivery_health,
            quality_signals=quality_signals,
            user_feedback_hints=user_feedback_hints,
            sleep_health=sleep_health,
        )

        # 10. Deterministic Prioritized Recommendations
        recommendations = self._build_recommendations(
            overview=overview,
            latency_waterfall=latency_waterfall,
            gate_funnel=gate_funnel,
            ingress_health=ingress_health,
            cache_analysis=cache_analysis,
            tool_health=tool_health,
            delivery_health=delivery_health,
            quality_signals=quality_signals,
            user_feedback_hints=user_feedback_hints,
            sleep_health=sleep_health,
        )

        return DiagnosticsReport(
            generated_at=now,
            window_hours=window_hours,
            since_ts=since_ts,
            until_ts=now,
            session_key=sk_filter,
            data_sources={
                "turn_traces": len(traces),
                "telemetry_events": len(telemetry_events),
                "inbound_batches": sum(len(v) for v in inbound_batches_by_session.values()),
                "compactions": sum(len(v) for v in compaction_times.values()),
            },
            overview=overview,
            latency_waterfall=latency_waterfall,
            gate_funnel=gate_funnel,
            ingress_health=ingress_health,
            cache_analysis=cache_analysis,
            tool_health=tool_health,
            delivery_health=delivery_health,
            quality_signals=quality_signals,
            user_feedback_hints=user_feedback_hints,
            sleep_health=sleep_health,
            recommendations=recommendations,
        )

    # ------------------------------------------------------------------
    # Internal Data Loaders
    # ------------------------------------------------------------------

    def _load_compaction_times(
        self,
        session_key: str | None,
        *,
        since_ts: float,
        until_ts: float,
    ) -> dict[str, list[float]]:
        conn = self.db.connect()
        if session_key:
            rows = conn.execute(
                """
                SELECT session_key, created_at
                FROM surface_compactions
                WHERE session_key = ? AND created_at >= ? AND created_at <= ?
                ORDER BY created_at ASC
                """,
                (session_key, since_ts, until_ts),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT session_key, created_at
                FROM surface_compactions
                WHERE created_at >= ? AND created_at <= ?
                ORDER BY created_at ASC
                """,
                (since_ts, until_ts),
            ).fetchall()
        out: dict[str, list[float]] = {}
        for row in rows:
            out.setdefault(str(row["session_key"]), []).append(float(row["created_at"] or 0.0))
        return out

    def _load_inbound_batches(
        self,
        session_key: str | None,
        *,
        since_ts: float,
        until_ts: float,
    ) -> dict[str, list[tuple[float, list[dict[str, Any]]]]]:
        conn = self.db.connect()
        if session_key:
            rows = conn.execute(
                """
                SELECT session_key, timestamp, payload_json
                FROM session_events
                WHERE session_key = ? AND kind = 'inbound_batch'
                  AND timestamp >= ? AND timestamp <= ?
                ORDER BY seq ASC
                """,
                (session_key, since_ts, until_ts),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT session_key, timestamp, payload_json
                FROM session_events
                WHERE kind = 'inbound_batch'
                  AND timestamp >= ? AND timestamp <= ?
                ORDER BY seq ASC
                """,
                (since_ts, until_ts),
            ).fetchall()
        out: dict[str, list[tuple[float, list[dict[str, Any]]]]] = {}
        for row in rows:
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except Exception:
                continue
            raw_evs = payload.get("events") if isinstance(payload, dict) else None
            if isinstance(raw_evs, list) and raw_evs:
                cleaned = [e for e in raw_evs if isinstance(e, dict)]
                if cleaned:
                    out.setdefault(str(row["session_key"]), []).append(
                        (float(row["timestamp"] or 0.0), cleaned)
                    )
        return out

    # ------------------------------------------------------------------
    # Section Calculators
    # ------------------------------------------------------------------

    def _compute_sleep_health(
        self,
        sleep_evs: list[dict[str, Any]],
        session_key: str | None,
        since_ts: float,
        until_ts: float,
    ) -> SleepHealthReport:
        if sleep_evs:
            durations: list[float] = []
            prompt_toks = 0
            comp_toks = 0
            events_proc = 0
            claims = 0
            claims_embedded = 0
            claims_unmapped = 0
            profiles_updated = 0
            max_profile_chars = 0
            profile_truncated = 0
            episodes = 0
            compacted = 0
            errors = 0
            for ev in sleep_evs:
                p = ev["payload"]
                dur = float(p.get("duration_ms", ev["duration_ms"]) or 0.0)
                if dur > 0:
                    durations.append(dur)
                prompt_toks += int(p.get("prompt_tokens") or 0)
                comp_toks += int(p.get("completion_tokens") or 0)
                events_proc += int(p.get("events_processed") or 0)
                claims += int(p.get("claims_added") or 0)
                claims_embedded += int(p.get("claims_embedded_count") or 0)
                claims_unmapped += int(p.get("claims_unmapped_person_id_count") or 0)
                profiles_updated += int(p.get("profiles_updated_count") or 0)
                max_profile_chars = max(max_profile_chars, int(p.get("max_profile_chars") or 0))
                profile_truncated += int(p.get("profile_truncated_count") or 0)
                episodes += int(p.get("episodes_added") or 0)
                if p.get("compacted"):
                    compacted += 1
                if p.get("error") or ev["severity"] == "error":
                    errors += 1
            return SleepHealthReport(
                runs=len(sleep_evs),
                compactions_created=compacted,
                events_processed=events_proc,
                claims_added=claims,
                claims_embedded_count=claims_embedded,
                claims_unmapped_person_id_count=claims_unmapped,
                profiles_updated_count=profiles_updated,
                max_profile_chars=max_profile_chars,
                profile_truncated_count=profile_truncated,
                episodes_added=episodes,
                prompt_tokens=prompt_toks,
                completion_tokens=comp_toks,
                errors=errors,
                avg_duration_ms=round(sum(durations) / len(durations), 2) if durations else 0.0,
            )

        # Retroactive fallback from episodes, surface_compactions, memory_entries & person_profiles.
        conn = self.db.connect()
        params_sk = (session_key, since_ts, until_ts) if session_key else (since_ts, until_ts)
        sk_clause = "session_key = ? AND " if session_key else ""
        ep_row = conn.execute(
            f"SELECT COUNT(*) AS c FROM episodes WHERE {sk_clause}source = 'sleep_time' AND created_at >= ? AND created_at <= ?",
            params_sk,
        ).fetchone()
        cmp_row = conn.execute(
            f"SELECT COUNT(*) AS c FROM surface_compactions WHERE {sk_clause}created_at >= ? AND created_at <= ?",
            params_sk,
        ).fetchone()
        mem_row = conn.execute(
            f"SELECT COUNT(*) AS c FROM memory_entries WHERE {sk_clause}source = 'sleep_time' AND created_at >= ? AND created_at <= ?",
            params_sk,
        ).fetchone()
        emb_row = conn.execute(
            f"""
            SELECT COUNT(*) AS c
            FROM memory_entries m
            INNER JOIN memory_vectors v ON v.entry_id = m.entry_id
            WHERE {'m.session_key = ? AND ' if session_key else ''}m.source = 'sleep_time'
              AND m.created_at >= ? AND m.created_at <= ?
            """,
            params_sk,
        ).fetchone()
        unmapped_row = conn.execute(
            f"""
            SELECT COUNT(*) AS c
            FROM memory_entries m
            WHERE {'m.session_key = ? AND ' if session_key else ''}m.source = 'sleep_time'
              AND m.person_id != ''
              AND NOT EXISTS (SELECT 1 FROM person_profiles p WHERE p.person_id = m.person_id)
              AND m.created_at >= ? AND m.created_at <= ?
            """,
            params_sk,
        ).fetchone()
        prof_row = conn.execute(
            f"""
            SELECT COUNT(*) AS updated_cnt,
                   COALESCE(MAX(LENGTH(profile_text)), 0) AS max_chars,
                   COALESCE(SUM(CASE WHEN LENGTH(profile_text) >= 1950 THEN 1 ELSE 0 END), 0) AS trunc_cnt
            FROM {"session_person_profiles" if session_key else "latest_person_profiles"}
            WHERE {sk_clause}source_note = 'sleep_time' AND updated_at >= ? AND updated_at <= ?
            """,
            params_sk,
        ).fetchone()
        ep_cnt = int(ep_row["c"]) if ep_row else 0
        cmp_cnt = int(cmp_row["c"]) if cmp_row else 0
        mem_cnt = int(mem_row["c"]) if mem_row else 0
        return SleepHealthReport(
            runs=max(ep_cnt, cmp_cnt),
            compactions_created=cmp_cnt,
            claims_added=mem_cnt,
            claims_embedded_count=int(emb_row["c"]) if emb_row else 0,
            claims_unmapped_person_id_count=int(unmapped_row["c"]) if unmapped_row else 0,
            profiles_updated_count=int(prof_row["updated_cnt"]) if prof_row else 0,
            max_profile_chars=int(prof_row["max_chars"]) if prof_row else 0,
            profile_truncated_count=int(prof_row["trunc_cnt"]) if prof_row else 0,
            episodes_added=ep_cnt,
        )

    def _compute_ingress_health(
        self,
        ingress_evs: list[dict[str, Any]],
    ) -> IngressHealthReport:
        if not ingress_evs:
            return IngressHealthReport()
        allowed_cnt = 0
        drops = 0
        decode_errs = 0
        media_total = 0
        tiles_total = 0
        gifs_total = 0
        max_overlap = 0.0
        high_overlap_cnt = 0
        dl_errs = 0
        sample_dl_errs: list[str] = []
        decode_ms_vals: list[float] = []
        asr_ms_vals: list[float] = []

        for ev in ingress_evs:
            p = ev["payload"]
            if p.get("allowed") is False or ev["code"] == "unapproved_drop":
                drops += 1
            else:
                allowed_cnt += 1
            if p.get("error"):
                decode_errs += 1
            media_total += int(p.get("media_count") or 0)
            tiles_total += int(p.get("long_image_tiles") or 0)
            gifs_total += int(p.get("gif_storyboards") or 0)
            overlap = float(p.get("tile_max_overlap_ratio") or 0.0)
            if overlap > max_overlap:
                max_overlap = overlap
            if overlap > 0.50:
                high_overlap_cnt += 1
            dl_err = p.get("media_download_error")
            if dl_err:
                dl_errs += 1
                if len(sample_dl_errs) < 5:
                    sample_dl_errs.append(str(dl_err)[:160])
            dec_ms = float(p.get("decode_ms", ev["duration_ms"]) or 0.0)
            if dec_ms > 0:
                decode_ms_vals.append(dec_ms)
            asr_ms = float(p.get("asr_ms") or 0.0)
            if asr_ms > 0:
                asr_ms_vals.append(asr_ms)

        return IngressHealthReport(
            total_decoded=len(ingress_evs),
            allowed_count=allowed_cnt,
            unapproved_drops=drops,
            decode_errors=decode_errs,
            media_count=media_total,
            long_image_tiles_total=tiles_total,
            gif_storyboards_total=gifs_total,
            max_tile_overlap_ratio=round(max_overlap, 4),
            high_overlap_tiles_count=high_overlap_cnt,
            media_download_errors=dl_errs,
            sample_download_errors=sample_dl_errs,
            decode_p50_ms=_percentile(decode_ms_vals, 0.50),
            decode_p95_ms=_percentile(decode_ms_vals, 0.95),
            asr_p50_ms=_percentile(asr_ms_vals, 0.50),
            asr_p95_ms=_percentile(asr_ms_vals, 0.95),
        )

    def _compute_latency_waterfall(
        self,
        traces: list[dict[str, Any]],
        waterfall_evs: list[dict[str, Any]],
        delivery_evs: list[dict[str, Any]],
    ) -> LatencyWaterfallReport:
        enrichment_vals: list[float] = []
        surface_vals: list[float] = []
        queue_vals: list[float] = []
        ttft_vals: list[float] = []
        decode_vals: list[float] = []
        tool_vals: list[float] = []
        delivery_vals: list[float] = []
        total_vals: list[float] = []

        wf_by_trace: dict[str, dict[str, Any]] = {}
        for ev in waterfall_evs:
            tid = ev["trace_id"]
            p = ev["payload"]
            if tid:
                wf_by_trace[tid] = p
            enrichment_vals.append(float(p.get("enrichment_ms") or 0.0))
            surface_vals.append(float(p.get("surface_build_ms") or 0.0))
            queue_vals.append(float(p.get("queue_wait_ms") or 0.0))
            if float(p.get("llm_ttft_ms") or 0.0) > 0:
                ttft_vals.append(float(p["llm_ttft_ms"]))
            if float(p.get("llm_decode_ms") or 0.0) >= 0 and (
                float(p.get("llm_decode_ms") or 0.0) > 0 or int(p.get("llm_calls") or 0) > 0
            ):
                decode_vals.append(float(p.get("llm_decode_ms") or 0.0))
            if float(p.get("tool_exec_ms") or 0.0) > 0:
                tool_vals.append(float(p["tool_exec_ms"]))
            if float(p.get("delivery_ms") or 0.0) > 0:
                delivery_vals.append(float(p["delivery_ms"]))
            if float(p.get("total_ms") or 0.0) > 0:
                total_vals.append(float(p["total_ms"]))

        # Add delivery_ms from delivery.outcome events whose trace had no delivery_ms in waterfall.
        wf_with_delivery = {
            tid for tid, p in wf_by_trace.items() if float(p.get("delivery_ms") or 0.0) > 0
        }
        for ev in delivery_evs:
            dur = float(ev["payload"].get("duration_ms", ev["duration_ms"]) or 0.0)
            if dur > 0 and (not ev["trace_id"] or ev["trace_id"] not in wf_with_delivery):
                delivery_vals.append(dur)

        # Retroactively fill latency metrics from turn_traces lacking a turn.waterfall event.
        for t in traces:
            tid = str(t.get("trace_id") or "")
            if tid and tid in wf_by_trace:
                continue
            ttft = float(t.get("ttft_ms") or 0.0)
            total = float(t.get("total_ms") or 0.0)
            tool_sum = sum(
                float(tc.get("duration_ms") or 0.0)
                for tc in (t.get("tool_calls_log") or [])
                if isinstance(tc, Mapping)
            )
            if ttft > 0:
                ttft_vals.append(ttft)
            if tool_sum > 0:
                tool_vals.append(tool_sum)
            if total > 0:
                total_vals.append(total)
                if int(t.get("llm_calls") or 0) > 0 and ttft > 0:
                    est_decode = max(0.0, total - ttft - tool_sum)
                    decode_vals.append(est_decode)

        return LatencyWaterfallReport(
            enrichment_ms=_stage_stats(enrichment_vals),
            surface_build_ms=_stage_stats(surface_vals),
            queue_wait_ms=_stage_stats(queue_vals),
            llm_ttft_ms=_stage_stats(ttft_vals),
            llm_decode_ms=_stage_stats(decode_vals),
            tool_exec_ms=_stage_stats(tool_vals),
            delivery_ms=_stage_stats(delivery_vals),
            total_ms=_stage_stats(total_vals),
            has_telemetry_waterfall=bool(waterfall_evs),
        )

    def _compute_gate_funnel(
        self,
        traces: list[dict[str, Any]],
        gate_evs: list[dict[str, Any]],
        ingress_evs: list[dict[str, Any]],
    ) -> GateFunnelReport:
        by_action: Counter[str] = Counter()
        by_reason: Counter[str] = Counter()
        debounce_merged = 0
        unapproved_drop = 0

        for ev in ingress_evs:
            p = ev["payload"]
            if p.get("allowed") is False or ev["code"] == "unapproved_drop":
                unapproved_drop += 1
                by_reason["unapproved_drop"] += 1

        if gate_evs:
            for ev in gate_evs:
                p = ev["payload"]
                action = str(p.get("action") or "unknown")
                reason = str(p.get("reason") or ev["code"] or action)
                by_action[action] += 1
                by_reason[reason] += 1
                if reason == "debounce_merged" or (
                    action == "wake" and int(p.get("pending_count") or 0) >= 2
                ):
                    debounce_merged += 1
            if debounce_merged == 0:
                debounce_merged = sum(
                    max(0, len(t.get("inbound_msg_ids") or []) - 1) for t in traces
                )
            source: Literal["telemetry", "retroactive_traces", "hybrid"] = (
                "hybrid" if (traces and not ingress_evs) else "telemetry"
            )
            return GateFunnelReport(
                source=source,
                total_decisions=len(gate_evs) + unapproved_drop,
                wake=by_action.get("wake", 0),
                passive_buffer=by_action.get("passive_buffer", 0),
                ignore=by_action.get("ignore", 0),
                ambient_rate_limited=by_reason.get("ambient_rate_limited", 0),
                ambient_sticker_only=by_reason.get("ambient_sticker_only", 0),
                peer_bot_passive=by_reason.get("peer_bot_passive", 0),
                unapproved_drop=unapproved_drop,
                debounce_merged=debounce_merged,
                preempt_skipped=by_reason.get("preempt_skipped", 0),
                by_action=dict(by_action),
                by_reason=dict(by_reason),
            )

        # Retroactive fallback from turn_traces.trigger_reason.
        for t in traces:
            reason = str(t.get("trigger_reason") or "inbound")
            by_action["wake"] += 1
            by_reason[reason] += 1
            debounce_merged += max(0, len(t.get("inbound_msg_ids") or []) - 1)
        if debounce_merged > 0:
            by_reason["debounce_merged"] = debounce_merged

        return GateFunnelReport(
            source="retroactive_traces",
            total_decisions=len(traces) + unapproved_drop,
            wake=by_action.get("wake", 0),
            passive_buffer=0,
            ignore=0,
            ambient_rate_limited=by_reason.get("ambient_rate_limited", 0),
            ambient_sticker_only=by_reason.get("ambient_sticker_only", 0),
            peer_bot_passive=by_reason.get("peer_bot_passive", 0),
            unapproved_drop=unapproved_drop,
            debounce_merged=debounce_merged,
            by_action=dict(by_action),
            by_reason=dict(by_reason),
        )

    def _compute_cache_analysis(
        self,
        traces: list[dict[str, Any]],
        waterfall_by_trace: dict[str, dict[str, Any]],
        compaction_times: dict[str, list[float]],
    ) -> tuple[CacheAnalysisReport, dict[str, str]]:
        total_prompt = 0
        total_cached = 0
        cold_prompt = 0
        cold_cached = 0
        warm_prompt = 0
        warm_cached = 0
        eligible_turns = 0
        cliff_by_reason: Counter[str] = Counter()
        cliffs: list[CacheCliffItem] = []
        cliff_causes_by_trace: dict[str, str] = {}

        prev_ts_by_session: dict[str, float] = {}
        for t in traces:
            tid = str(t.get("trace_id") or "")
            sk = str(t.get("session_key") or "")
            started_at = float(t.get("started_at") or 0.0)
            wf = waterfall_by_trace.get(tid, {})
            p_tok = int(wf.get("prompt_tokens", t.get("prompt_tokens", 0)) or 0)
            c_tok = int(wf.get("cached_tokens", t.get("cached_tokens", 0)) or 0)
            explicit_reason = str(wf.get("cache_cliff_reason") or "")

            if p_tok <= 0:
                prev_ts_by_session[sk] = started_at
                continue

            total_prompt += p_tok
            total_cached += c_tok

            prev_ts = prev_ts_by_session.get(sk)
            compacted = (
                any(prev_ts < ct <= started_at for ct in compaction_times.get(sk, ()))
                if prev_ts is not None
                else False
            )
            is_cold = (
                prev_ts is None
                or (started_at - prev_ts) >= self.cold_idle_threshold_s
                or compacted
                or explicit_reason in ("cold_idle", "post_compaction", "post_restart")
            )
            if is_cold:
                cold_prompt += p_tok
                cold_cached += c_tok
            else:
                warm_prompt += p_tok
                warm_cached += c_tok

            if p_tok >= 2000:
                eligible_turns += 1
                ratio = min(1.0, max(0.0, c_tok / p_tok))
                if ratio < 0.70:
                    cutoff_before = int(wf.get("image_cutoff_seq_before") or 0)
                    cutoff_after = int(wf.get("image_cutoff_seq_after") or 0)
                    pruned_imgs = int(wf.get("pruned_image_events") or 0)
                    img_pruned = bool(pruned_imgs > 0 or (cutoff_after > cutoff_before and cutoff_after > 0))
                    reason = classify_cache_cliff_reason(
                        prompt_tokens=p_tok,
                        cached_tokens=c_tok,
                        started_at=started_at,
                        previous_started_at=prev_ts,
                        compacted_since_prev=compacted,
                        explicit_reason=explicit_reason,
                        cold_idle_threshold_s=self.cold_idle_threshold_s,
                        image_cutoff_pruned=img_pruned,
                    )
                    cliff_by_reason[reason] += 1
                    cliff_causes_by_trace[tid] = reason
                    cliffs.append(
                        CacheCliffItem(
                            trace_id=tid,
                            session_key=sk,
                            timestamp=started_at,
                            prompt_tokens=p_tok,
                            cached_tokens=c_tok,
                            cache_hit_ratio=round(ratio, 4),
                            reason=reason,
                        )
                    )

            prev_ts_by_session[sk] = started_at

        # Prioritize prefix_shift and image_cutoff_pruned cliffs first, then lowest hit ratio / most recent.
        cliffs.sort(
            key=lambda c: (
                0 if c.reason in ("prefix_shift", "image_cutoff_pruned") else 1,
                c.cache_hit_ratio,
                -c.timestamp,
            )
        )
        return (
            CacheAnalysisReport(
                weighted_hit_ratio=round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
                cold_hit_ratio=round(cold_cached / cold_prompt, 4) if cold_prompt > 0 else 0.0,
                warm_hit_ratio=round(warm_cached / warm_prompt, 4) if warm_prompt > 0 else 0.0,
                cold_prompt_tokens=cold_prompt,
                warm_prompt_tokens=warm_prompt,
                total_prompt_tokens=total_prompt,
                total_cached_tokens=total_cached,
                eligible_turns=eligible_turns,
                cliff_count=len(cliffs),
                cliff_by_reason=dict(cliff_by_reason),
                sample_cliffs=cliffs[:15],
            ),
            cliff_causes_by_trace,
        )

    def _compute_tool_health(
        self,
        traces: list[dict[str, Any]],
        tool_evs: list[dict[str, Any]],
        waterfall_by_trace: dict[str, dict[str, Any]],
    ) -> ToolHealthReport:
        by_tool: dict[str, dict[str, Any]] = {}
        global_errors: Counter[str] = Counter()
        traces_with_tool_telemetry: set[str] = set()

        # Track rounds & multi-tool turns for parallel batch adoption.
        round_groups: dict[tuple[str, int], dict[str, Any]] = {}
        non_terminal_calls_by_trace: Counter[str] = Counter()
        parallel_traces: set[str] = set()

        def _acc_tool(
            *,
            trace_id: str,
            round_idx: int,
            name: str,
            duration_ms: float,
            is_error: bool,
            error_code: str,
            is_terminal: bool,
            spooled: bool,
            parallel_group_size: int,
        ) -> None:
            slot = by_tool.setdefault(
                name,
                {
                    "calls": 0,
                    "errors": 0,
                    "durations": [],
                    "spooled": 0,
                    "err_codes": Counter(),
                },
            )
            slot["calls"] += 1
            if duration_ms >= 0:
                slot["durations"].append(duration_ms)
            if spooled:
                slot["spooled"] += 1
            if is_error:
                slot["errors"] += 1
                code = error_code or "tool_error"
                slot["err_codes"][code] += 1
                global_errors[code] += 1

            rkey = (trace_id, round_idx)
            rslot = round_groups.setdefault(rkey, {"count": 0, "max_group": 1})
            rslot["count"] += 1
            rslot["max_group"] = max(rslot["max_group"], parallel_group_size)
            if not is_terminal and trace_id:
                non_terminal_calls_by_trace[trace_id] += 1
            if (parallel_group_size >= 2 or rslot["count"] >= 2) and trace_id:
                parallel_traces.add(trace_id)

        for ev in tool_evs:
            p = ev["payload"]
            tid = ev["trace_id"]
            if tid:
                traces_with_tool_telemetry.add(tid)
            tname = str(p.get("tool_name") or "unknown")
            _acc_tool(
                trace_id=tid,
                round_idx=int(p.get("round_index") or 1),
                name=tname,
                duration_ms=float(p.get("duration_ms", ev["duration_ms"]) or 0.0),
                is_error=bool(p.get("is_error")),
                error_code=str(p.get("error_code") or ev["code"] or ""),
                is_terminal=bool(p.get("is_terminal")),
                spooled=bool(p.get("spooled")),
                parallel_group_size=max(1, int(p.get("parallel_group_size") or 1)),
            )

        # Retroactive fallback from turn_traces.tool_calls_log for traces without tool.outcome events.
        for t in traces:
            tid = str(t.get("trace_id") or "")
            if tid and tid in traces_with_tool_telemetry:
                continue
            logs = t.get("tool_calls_log") or []
            if not isinstance(logs, list) or not logs:
                continue
            per_round_counts = Counter(
                int(tc.get("round") or 1) for tc in logs if isinstance(tc, Mapping)
            )
            for tc in logs:
                if not isinstance(tc, Mapping):
                    continue
                tname = str(tc.get("name") or "unknown")
                r_idx = int(tc.get("round") or 1)
                is_err = bool(tc.get("is_error"))
                out_prev = tc.get("output_preview") if "output_preview" in tc else tc.get("output")
                err_code = (
                    str(tc.get("error_code") or extract_tool_error_code(out_prev)) if is_err else ""
                )
                is_term = bool(
                    tc.get("is_terminal")
                    or tname in ("emit_reply", "stay_silent", "send_emoji", "send_voice")
                )
                _acc_tool(
                    trace_id=tid,
                    round_idx=r_idx,
                    name=tname,
                    duration_ms=float(tc.get("duration_ms") or 0.0),
                    is_error=is_err,
                    error_code=err_code,
                    is_terminal=is_term,
                    spooled=bool(tc.get("spooled")),
                    parallel_group_size=per_round_counts[r_idx],
                )

        # Also incorporate explicit waterfall parallel_tool_batches for traces with no per-tool logs.
        wf_parallel_batches = sum(
            int(wf.get("parallel_tool_batches") or 0)
            for tid, wf in waterfall_by_trace.items()
            if tid not in traces_with_tool_telemetry and not any(k[0] == tid for k in round_groups)
        )

        parallel_batches = (
            sum(1 for g in round_groups.values() if g["count"] >= 2 or g["max_group"] >= 2)
            + wf_parallel_batches
        )
        total_tool_rounds = len(round_groups)
        multi_tool_turns = sum(1 for cnt in non_terminal_calls_by_trace.values() if cnt >= 2)
        if multi_tool_turns > 0:
            parallel_multi = sum(
                1
                for tid, cnt in non_terminal_calls_by_trace.items()
                if cnt >= 2 and tid in parallel_traces
            )
            adoption_rate = round(parallel_multi / multi_tool_turns, 4)
        elif total_tool_rounds > 0:
            adoption_rate = round(min(1.0, parallel_batches / total_tool_rounds), 4)
        else:
            adoption_rate = 0.0

        entries: list[ToolHealthEntry] = []
        total_calls = 0
        total_errors = 0
        for name, slot in sorted(by_tool.items(), key=lambda kv: (-kv[1]["calls"], kv[0])):
            calls = int(slot["calls"])
            errs = int(slot["errors"])
            durs = slot["durations"]
            total_calls += calls
            total_errors += errs
            entries.append(
                ToolHealthEntry(
                    tool_name=name,
                    calls=calls,
                    errors=errs,
                    error_rate=round(errs / calls, 4) if calls > 0 else 0.0,
                    p50_ms=_percentile(durs, 0.50),
                    p95_ms=_percentile(durs, 0.95),
                    max_ms=round(max(durs), 2) if durs else 0.0,
                    spooled_count=int(slot["spooled"]),
                    top_error_codes=dict(slot["err_codes"].most_common(5)),
                )
            )

        return ToolHealthReport(
            total_calls=total_calls,
            total_errors=total_errors,
            overall_error_rate=round(total_errors / total_calls, 4) if total_calls > 0 else 0.0,
            parallel_batches=parallel_batches,
            multi_tool_turns=multi_tool_turns,
            total_tool_rounds=total_tool_rounds,
            parallel_batch_adoption_rate=adoption_rate,
            tools=entries,
            top_error_codes=dict(global_errors.most_common(10)),
        )

    def _compute_delivery_health(
        self,
        traces: list[dict[str, Any]],
        delivery_evs: list[dict[str, Any]],
    ) -> DeliveryHealthReport:
        normal_cnt = 0
        forward_cnt = 0
        fallback_cnt = 0
        failed_cnt = 0
        blocked_cnt = 0
        aborted_cnt = 0
        dry_run_cnt = 0
        sent_cnt = 0
        forward_nodes: list[int] = []
        normal_bubbles: list[int] = []
        by_trigger: Counter[str] = Counter()

        traces_with_delivery_tel: set[str] = set()

        for ev in delivery_evs:
            p = ev["payload"]
            if ev["trace_id"]:
                traces_with_delivery_tel.add(ev["trace_id"])
            mode = str(p.get("mode") or "normal")
            status = str(p.get("status") or "sent")
            fell_back = bool(p.get("fell_back_to_normal"))
            nodes = int(p.get("node_count") or 0)
            bubbles = int(p.get("bubble_count") or 0)
            fwd_reason = str(p.get("forward_trigger_reason") or "").strip()

            if fell_back:
                fallback_cnt += 1
            if mode == "forward" and not fell_back:
                forward_cnt += 1
                if nodes > 0:
                    forward_nodes.append(nodes)
                if fwd_reason:
                    by_trigger[fwd_reason] += 1
            else:
                normal_cnt += 1
                if bubbles > 0:
                    normal_bubbles.append(bubbles)

            if status == "failed":
                failed_cnt += 1
            elif status == "blocked":
                blocked_cnt += 1
            elif status == "aborted":
                aborted_cnt += 1
            elif status == "dry_run":
                dry_run_cnt += 1
            elif status == "sent":
                sent_cnt += 1

        # Retroactive fallback from turn_traces.bubbles_delivered.
        for t in traces:
            tid = str(t.get("trace_id") or "")
            if tid and tid in traces_with_delivery_tel:
                continue
            receipts = t.get("bubbles_delivered") or []
            if not isinstance(receipts, list) or not receipts:
                continue
            has_forward = any(
                isinstance(r, Mapping) and str(r.get("mode") or "normal") == "forward"
                for r in receipts
            )
            if has_forward:
                forward_cnt += 1
                nodes = sum(
                    int(r.get("node_count") or 0)
                    for r in receipts
                    if isinstance(r, Mapping) and str(r.get("mode") or "") == "forward"
                )
                if nodes > 0:
                    forward_nodes.append(nodes)
            else:
                normal_cnt += 1
                normal_bubbles.append(len(receipts))

            statuses = {
                str(r.get("status") or "") for r in receipts if isinstance(r, Mapping)
            }
            if "failed" in statuses:
                failed_cnt += 1
            elif "blocked" in statuses:
                blocked_cnt += 1
            elif "aborted" in statuses and not (statuses & {"sent", "dry_run"}):
                aborted_cnt += 1
            elif "sent" in statuses:
                sent_cnt += 1
            elif "dry_run" in statuses:
                dry_run_cnt += 1

        total = normal_cnt + forward_cnt
        forward_attempts = forward_cnt + fallback_cnt
        return DeliveryHealthReport(
            total_deliveries=total,
            normal_deliveries=normal_cnt,
            forward_deliveries=forward_cnt,
            forward_ratio=round(forward_cnt / total, 4) if total > 0 else 0.0,
            forward_fallback_count=fallback_cnt,
            forward_fallback_rate=(
                round(fallback_cnt / forward_attempts, 4) if forward_attempts > 0 else 0.0
            ),
            failed_count=failed_cnt,
            blocked_count=blocked_cnt,
            aborted_count=aborted_cnt,
            dry_run_count=dry_run_cnt,
            sent_count=sent_cnt,
            avg_nodes_per_forward=(
                round(sum(forward_nodes) / len(forward_nodes), 2) if forward_nodes else 0.0
            ),
            avg_bubbles_per_normal=(
                round(sum(normal_bubbles) / len(normal_bubbles), 2) if normal_bubbles else 0.0
            ),
            by_forward_trigger=dict(by_trigger),
        )

    def _compute_user_feedback_hints(
        self,
        traces: list[dict[str, Any]],
        signal_evs: list[dict[str, Any]],
        inbound_batches_by_session: dict[str, list[tuple[float, list[dict[str, Any]]]]],
    ) -> list[UserFeedbackHint]:
        traces_by_id = {str(t.get("trace_id") or ""): t for t in traces if t.get("trace_id")}
        hints: list[UserFeedbackHint] = []
        seen_keys: set[tuple[str, str]] = set()
        seen_trace_reasons: set[tuple[str, str]] = set()

        def _bot_preview(tid: str) -> str:
            t = traces_by_id.get(tid)
            if not t:
                return ""
            bubbles = t.get("bubbles_emitted") or []
            if not isinstance(bubbles, list):
                return ""
            return " / ".join(
                str(b.get("text") or "").strip()[:80]
                for b in bubbles[:2]
                if isinstance(b, Mapping) and str(b.get("text") or "").strip()
            )[:160]

        # 1. Read persisted user_correction_hint signals first.
        for ev in signal_evs:
            p = ev["payload"]
            code = str(p.get("signal_code") or ev["code"] or "")
            if code != "user_correction_hint":
                continue
            details = p.get("details") if isinstance(p.get("details"), dict) else {}
            sk = ev["session_key"]
            msg_id = str(details.get("msg_id") or "")
            reason_tag = str(details.get("reason_tag") or "correction")
            dedup = (sk, msg_id or f"ts_{int(ev['ts'])}")
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            tid = ev["trace_id"]
            if tid:
                seen_trace_reasons.add((tid, reason_tag))
            hints.append(
                UserFeedbackHint(
                    timestamp=ev["ts"],
                    session_key=sk,
                    preceding_trace_id=tid,
                    msg_id=msg_id,
                    sender_role=str(details.get("sender_role") or "human"),
                    reason_tag=reason_tag,
                    matched_text=str(details.get("matched_text") or ""),
                    confidence=float(details.get("confidence") or 0.8),
                    user_excerpt=str(details.get("excerpt") or p.get("summary") or "")[:160],
                    bot_reply_preview=_bot_preview(tid),
                    seconds_since_bot_reply=(
                        float(details["seconds_since_bot_reply"])
                        if details.get("seconds_since_bot_reply") is not None
                        else None
                    ),
                )
            )

        # 2. Retroactively scan inbound_batch events arriving within 180s after replied bot turns.
        replied_traces_by_session: dict[str, list[dict[str, Any]]] = {}
        for t in traces:
            receipts = t.get("bubbles_delivered") or []
            if t.get("shadow_mode") or (
                isinstance(receipts, list) and receipts and not any(r.get("status") == "sent" for r in receipts)
            ):
                continue
            if t.get("bubbles_emitted"):
                replied_traces_by_session.setdefault(str(t.get("session_key") or ""), []).append(t)

        for sk, batches in inbound_batches_by_session.items():
            bot_turns = replied_traces_by_session.get(sk, [])
            if not bot_turns:
                continue
            is_private = sk.startswith("private:")
            turn_idx = 0
            for batch_ts, raw_evs in batches:
                while (
                    turn_idx + 1 < len(bot_turns)
                    and float(bot_turns[turn_idx + 1].get("ended_at") or bot_turns[turn_idx + 1].get("started_at") or 0.0)
                    <= batch_ts
                ):
                    turn_idx += 1
                prev_turn = bot_turns[turn_idx]
                bot_end = float(prev_turn.get("ended_at") or prev_turn.get("started_at") or 0.0)
                if bot_end <= 0 or batch_ts < bot_end:
                    continue
                delta_s = batch_ts - bot_end
                if delta_s > 180.0:
                    continue
                tid = str(prev_turn.get("trace_id") or "")
                for ev_dict in raw_evs:
                    role = str(ev_dict.get("sender_role") or "human")
                    text = str(ev_dict.get("text") or "")
                    msg_id = str(ev_dict.get("msg_id") or "")
                    quote = ev_dict.get("quote") if isinstance(ev_dict.get("quote"), Mapping) else None
                    replies_to_bot = bool(quote and str(quote.get("sender_role") or "") == "self")
                    match = detect_user_correction_hint(
                        text,
                        sender_role=role,
                        seconds_since_bot_reply=delta_s,
                        mentions_bot=bool(ev_dict.get("mentions_bot", False)),
                        replies_to_bot=replies_to_bot,
                        is_private=is_private,
                    )
                    if match is None:
                        continue
                    dedup = (sk, msg_id or f"ts_{int(batch_ts)}")
                    if dedup in seen_keys or (tid and (tid, match.reason_tag) in seen_trace_reasons):
                        continue
                    seen_keys.add(dedup)
                    if tid:
                        seen_trace_reasons.add((tid, match.reason_tag))
                    hints.append(
                        UserFeedbackHint(
                            timestamp=float(ev_dict.get("timestamp") or batch_ts),
                            session_key=sk,
                            preceding_trace_id=tid,
                            msg_id=msg_id,
                            sender_role=role,
                            reason_tag=match.reason_tag,
                            matched_text=match.matched_text,
                            confidence=match.confidence,
                            user_excerpt=match.excerpt,
                            bot_reply_preview=_bot_preview(tid),
                            seconds_since_bot_reply=round(delta_s, 2),
                        )
                    )

        hints.sort(key=lambda h: h.timestamp, reverse=True)
        return hints[:50]

    def _compute_quality_signals(
        self,
        traces: list[dict[str, Any]],
        signal_evs: list[dict[str, Any]],
        waterfall_by_trace: dict[str, dict[str, Any]],
        delivery_by_trace: dict[str, list[dict[str, Any]]],
        compaction_times: dict[str, list[float]],
        user_feedback_hints: list[UserFeedbackHint],
        *,
        now: float,
    ) -> QualitySignalsReport:
        anomalies: list[AnomalyItem] = []
        seen_keys: set[tuple[str, str, str]] = set()

        # 1. Ingest persisted quality.signal rows.
        for ev in signal_evs:
            p = ev["payload"]
            code = str(p.get("signal_code") or ev["code"] or "")
            if not code:
                continue
            details = p.get("details") if isinstance(p.get("details"), dict) else {}
            dedup = (
                ev["trace_id"],
                code,
                str(details.get("quote_msg_id") or details.get("tool_name") or details.get("msg_id") or ""),
            )
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            anomalies.append(
                AnomalyItem(
                    timestamp=ev["ts"],
                    severity=str(p.get("severity") or ev["severity"] or "warn"),
                    code=code,
                    category=str(p.get("category") or ev["category"] or "quality"),
                    trace_id=ev["trace_id"],
                    session_key=ev["session_key"],
                    summary=str(p.get("summary") or code),
                    details=details,
                )
            )

        # 2. Retroactively detect signals on historical traces (deduplicated against persisted signals).
        prev_by_session: dict[str, dict[str, Any]] = {}
        for t in traces:
            tid = str(t.get("trace_id") or "")
            sk = str(t.get("session_key") or "")
            started_at = float(t.get("started_at") or 0.0)
            prev = prev_by_session.get(sk)
            prev_ts = float(prev.get("started_at") or 0.0) if prev else 0.0
            compacted = (
                any(prev_ts < ct <= started_at for ct in compaction_times.get(sk, ()))
                if prev
                else False
            )
            dlv_list = delivery_by_trace.get(tid) or []
            dlv_summary = dlv_list[-1] if dlv_list else None
            ended_at = float(t.get("ended_at") or started_at or 0.0)
            detected = detect_turn_quality_signals(
                t,
                waterfall=waterfall_by_trace.get(tid),
                previous_trace=prev,
                compacted_since_prev=compacted,
                delivery=dlv_summary,
                cold_idle_threshold_s=self.cold_idle_threshold_s,
                check_delivery_missing=(ended_at > 0 and (now - ended_at) >= 60.0),
            )
            for sig in detected:
                dedup = (tid, sig.signal_code, str(sig.details.get("tool_name") or ""))
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                anomalies.append(
                    AnomalyItem(
                        timestamp=float(t.get("ended_at") or started_at or 0.0),
                        severity=sig.severity,
                        code=sig.signal_code,
                        category=sig.category,
                        trace_id=tid,
                        session_key=sk,
                        summary=sig.summary,
                        details=sig.details,
                    )
                )
            prev_by_session[sk] = t

        # 3. Ensure retroactively discovered user_feedback_hints also appear as signals.
        for hint in user_feedback_hints:
            dedup = (hint.preceding_trace_id, "user_correction_hint", hint.msg_id)
            if dedup in seen_keys:
                continue
            seen_keys.add(dedup)
            anomalies.append(
                AnomalyItem(
                    timestamp=hint.timestamp,
                    severity="warn",
                    code="user_correction_hint",
                    category="quality",
                    trace_id=hint.preceding_trace_id,
                    session_key=hint.session_key,
                    summary=f"Implicit user correction ({hint.reason_tag}): {hint.user_excerpt[:80]}",
                    details={
                        "reason_tag": hint.reason_tag,
                        "matched_text": hint.matched_text,
                        "msg_id": hint.msg_id,
                    },
                )
            )

        # Group by (severity, code, category).
        group_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        sev_counts: Counter[str] = Counter()
        for item in anomalies:
            sev_counts[item.severity] += 1
            gkey = (item.severity, item.code, item.category)
            slot = group_map.setdefault(gkey, {"count": 0, "last_ts": 0.0})
            slot["count"] += 1
            slot["last_ts"] = max(slot["last_ts"], item.timestamp)

        sev_order = {"error": 0, "warn": 1, "info": 2}
        grouped = [
            QualitySignalGroup(
                severity=k[0],
                code=k[1],
                category=k[2],
                count=int(v["count"]),
                last_ts=float(v["last_ts"]),
            )
            for k, v in sorted(
                group_map.items(),
                key=lambda kv: (sev_order.get(kv[0][0], 3), -kv[1]["count"], kv[0][1]),
            )
        ]

        # Latest 25 actionable anomalies (newest first).
        anomalies.sort(key=lambda a: (a.timestamp, -sev_order.get(a.severity, 3)), reverse=True)
        return QualitySignalsReport(
            total_signals=len(anomalies),
            by_severity=dict(sev_counts),
            grouped=grouped,
            latest_anomalies=anomalies[:25],
        )

    def _compute_overview(
        self,
        *,
        traces: list[dict[str, Any]],
        cache_analysis: CacheAnalysisReport,
        latency_waterfall: LatencyWaterfallReport,
        tool_health: ToolHealthReport,
        delivery_health: DeliveryHealthReport,
        quality_signals: QualitySignalsReport,
        user_feedback_hints: list[UserFeedbackHint],
        sleep_health: SleepHealthReport,
    ) -> OverviewMetrics:
        total = len(traces)
        by_action: Counter[str] = Counter()
        by_trigger: Counter[str] = Counter()
        sessions: set[str] = set()

        replied = 0
        silent = 0
        unresolved = 0
        errors = 0
        preempted = 0
        superseded = 0
        llm_calls_sum = 0
        rounds_sum = 0
        fg_prompt = 0
        fg_cached = 0
        fg_comp = 0
        fg_reas = 0

        for t in traces:
            sk = str(t.get("session_key") or "")
            if sk:
                sessions.add(sk)
            act = str(t.get("action_taken") or ("error" if t.get("error") else "unknown"))
            by_action[act] += 1
            by_trigger[str(t.get("trigger_reason") or "inbound")] += 1

            if act == "error" or t.get("error"):
                errors += 1
            elif act == "preempted":
                preempted += 1
            elif act == "superseded":
                superseded += 1
            elif t.get("bubbles_emitted"):
                replied += 1
            elif act == "stay_silent":
                silent += 1
            else:
                unresolved += 1

            llm_calls_sum += int(t.get("llm_calls") or 0)
            rounds_sum += int(t.get("rounds") or 0)
            fg_prompt += int(t.get("prompt_tokens") or 0)
            fg_cached += int(t.get("cached_tokens") or 0)
            fg_comp += int(t.get("completion_tokens") or 0)
            fg_reas += int(t.get("reasoning_tokens") or 0)

        fg_total = fg_prompt + fg_comp
        bg_total = sleep_health.prompt_tokens + sleep_health.completion_tokens
        tokens = TokenBreakdown(
            foreground_prompt=fg_prompt,
            foreground_cached=fg_cached,
            foreground_completion=fg_comp,
            foreground_reasoning=fg_reas,
            foreground_total=fg_total,
            background_prompt=sleep_health.prompt_tokens,
            background_completion=sleep_health.completion_tokens,
            background_total=bg_total,
            grand_total=fg_total + bg_total,
        )

        reply_rate = round(replied / total, 4) if total > 0 else 0.0
        silent_rate = round(silent / total, 4) if total > 0 else 0.0
        error_rate = round(errors / total, 4) if total > 0 else 0.0
        preempt_rate = round(preempted / total, 4) if total > 0 else 0.0

        # Deterministic 0-100 health score.
        sig_by_code = {g.code: g.count for g in quality_signals.grouped}
        if total == 0:
            score_int = 100
        else:
            score = 100.0
            score -= min(30.0, error_rate * 150.0)
            score -= min(20.0, delivery_health.failed_count * 8.0)
            if cache_analysis.warm_prompt_tokens >= 2000 and cache_analysis.warm_hit_ratio < 0.80:
                score -= min(15.0, (0.80 - cache_analysis.warm_hit_ratio) * 35.0)
            score -= min(
                12.0,
                (
                    cache_analysis.cliff_by_reason.get("prefix_shift", 0)
                    + cache_analysis.cliff_by_reason.get("image_cutoff_pruned", 0)
                )
                * 4.0,
            )
            if tool_health.total_calls >= 3:
                score -= min(15.0, tool_health.overall_error_rate * 40.0)
            if latency_waterfall.llm_ttft_ms.p95_ms > 10_000.0:
                score -= min(10.0, ((latency_waterfall.llm_ttft_ms.p95_ms - 10_000.0) / 20_000.0) * 10.0)
            score -= min(
                10.0,
                (sig_by_code.get("draft_fallback_blocked", 0) + sig_by_code.get("max_rounds_stopped", 0)) * 3.0,
            )
            score -= min(10.0, len(user_feedback_hints) * 3.0)
            score -= min(
                8.0,
                (sig_by_code.get("overthinking_casual", 0) + sig_by_code.get("preempt_waste", 0)) * 1.5,
            )
            score_int = int(round(max(0.0, min(100.0, score))))

        if score_int >= 90:
            grade: Literal["A", "B", "C", "D", "F"] = "A"
        elif score_int >= 75:
            grade = "B"
        elif score_int >= 60:
            grade = "C"
        elif score_int >= 40:
            grade = "D"
        else:
            grade = "F"

        return OverviewMetrics(
            health_score=score_int,
            health_grade=grade,
            total_turns=total,
            replied_turns=replied,
            silent_turns=silent,
            unresolved_turns=unresolved,
            cued_turns=sum(1 for t in traces if t.get("conversation_cue_count")),
            error_turns=errors,
            preempted_turns=preempted,
            superseded_turns=superseded,
            reply_rate=reply_rate,
            silent_rate=silent_rate,
            error_rate=error_rate,
            preempt_rate=preempt_rate,
            avg_llm_calls_per_turn=round(llm_calls_sum / total, 3) if total > 0 else 0.0,
            avg_rounds_per_turn=round(rounds_sum / total, 3) if total > 0 else 0.0,
            weighted_cache_hit_ratio=cache_analysis.weighted_hit_ratio,
            total_tokens=tokens,
            by_action=dict(by_action),
            by_trigger_reason=dict(by_trigger),
            active_sessions=len(sessions),
        )

    def _build_recommendations(
        self,
        *,
        overview: OverviewMetrics,
        latency_waterfall: LatencyWaterfallReport,
        gate_funnel: GateFunnelReport,
        ingress_health: IngressHealthReport,
        cache_analysis: CacheAnalysisReport,
        tool_health: ToolHealthReport,
        delivery_health: DeliveryHealthReport,
        quality_signals: QualitySignalsReport,
        user_feedback_hints: list[UserFeedbackHint],
        sleep_health: SleepHealthReport,
    ) -> list[DiagnosticRecommendation]:
        recs: list[DiagnosticRecommendation] = []
        sig_by_code: Counter[str] = Counter()
        for g in quality_signals.grouped:
            sig_by_code[g.code] += g.count

        # --- P0 Critical ---
        if overview.total_turns > 0 and (overview.error_rate >= 0.10 or overview.error_turns >= 3):
            recs.append(
                DiagnosticRecommendation(
                    priority="P0",
                    code="high_turn_error_rate",
                    category="quality",
                    title="Elevated turn error rate impacting conversation reliability",
                    evidence=(
                        f"{overview.error_turns}/{overview.total_turns} turns failed "
                        f"({overview.error_rate * 100:.1f}% error rate)."
                    ),
                    suggested_action=(
                        "Inspect provider_error anomalies for timeout/429/auth errors; verify "
                        "llm_first_chunk_timeout_s, provider endpoint health, and concurrency limits."
                    ),
                )
            )

        if delivery_health.failed_count > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P0",
                    code="outbound_delivery_failures",
                    category="delivery",
                    title="Outbound message deliveries failed",
                    evidence=f"{delivery_health.failed_count} failed delivery attempt(s) out of {delivery_health.total_deliveries}.",
                    suggested_action=(
                        "Verify OneBot WebSocket connection stability, login identity verification, "
                        "and payload size limits in onebot/outbound.py."
                    ),
                )
            )

        internal_markup_blocks = sum(
            1
            for a in quality_signals.latest_anomalies
            if a.code == "draft_fallback_blocked"
            and a.details.get("fallback_block_reason") == "internal_markup"
        )
        if internal_markup_blocks > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P0",
                    code="internal_markup_leak_blocked",
                    category="quality",
                    title="Model emitted internal XML markup in draft text",
                    evidence=f"{internal_markup_blocks} turn(s) blocked by internal_markup guard.",
                    suggested_action=(
                        "Reinforce terminal tool calling (emit_reply/stay_silent) in system instructions "
                        "and add mined regression cases for these traces."
                    ),
                )
            )

        prefix_shifts = (
            cache_analysis.cliff_by_reason.get("prefix_shift", 0)
            + cache_analysis.cliff_by_reason.get("image_cutoff_pruned", 0)
        )
        if prefix_shifts >= 2 or (
            cache_analysis.warm_prompt_tokens >= 2000
            and cache_analysis.warm_hit_ratio < 0.55
        ):
            img_pruned_cnt = cache_analysis.cliff_by_reason.get("image_cutoff_pruned", 0)
            recs.append(
                DiagnosticRecommendation(
                    priority="P0",
                    code="kv_cache_prefix_instability",
                    category="cache",
                    title="Warm KV-cache prefix shifts detected",
                    evidence=(
                        f"{prefix_shifts} mid-prefix cliff(s) (image_cutoff_pruned={img_pruned_cnt}); "
                        f"warm cache hit ratio is {cache_analysis.warm_hit_ratio * 100:.1f}%."
                    ),
                    suggested_action=(
                        "Audit SurfaceBuilder prefix stability (hysteresis/compaction-aligned "
                        "image_cutoff_seq, pinned_facts ordering, and static tool schema freezing) "
                        "on sample cliff trace_ids."
                    ),
                )
            )

        # --- P1 High Impact ---
        if latency_waterfall.llm_ttft_ms.p95_ms >= 10_000.0 or sig_by_code["high_ttft"] >= 3:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="high_ttft_latency",
                    category="latency",
                    title="High LLM time-to-first-token latency",
                    evidence=(
                        f"TTFT p50={latency_waterfall.llm_ttft_ms.p50_ms:.0f}ms, "
                        f"p95={latency_waterfall.llm_ttft_ms.p95_ms:.0f}ms "
                        f"({sig_by_code['high_ttft']} high_ttft signal(s))."
                    ),
                    suggested_action=(
                        "Check KV-cache hit rate, trim oversized active surfaces via compaction, "
                        "or verify direct_no_proxy routing to the LLM endpoint."
                    ),
                )
            )

        if latency_waterfall.queue_wait_ms.p95_ms >= 3_000.0 or sig_by_code["high_queue_wait"] >= 2:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="scheduler_queue_congestion",
                    category="latency",
                    title="Provider concurrency scheduler queue wait elevated",
                    evidence=(
                        f"queue_wait p95={latency_waterfall.queue_wait_ms.p95_ms:.0f}ms "
                        f"({sig_by_code['high_queue_wait']} high_queue_wait signal(s))."
                    ),
                    suggested_action=(
                        "Review max_concurrency in config.toml and ensure background sleep-time "
                        "jobs yield strictly to the foreground lane."
                    ),
                )
            )

        unreliable_tools = [
            t for t in tool_health.tools if t.calls >= 3 and t.error_rate >= 0.20
        ]
        if unreliable_tools:
            worst = max(unreliable_tools, key=lambda t: (t.error_rate, t.errors))
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="tool_error_rate_high",
                    category="tool",
                    title=f"Tool `{worst.tool_name}` has high failure rate",
                    evidence=(
                        f"{worst.tool_name}: {worst.errors}/{worst.calls} errors "
                        f"({worst.error_rate * 100:.1f}%, top={worst.top_error_codes})."
                    ),
                    suggested_action=(
                        f"Inspect error payloads for `{worst.tool_name}`, tighten tool schema guidance, "
                        "or verify external backend credentials/network connectivity."
                    ),
                )
            )

        if sig_by_code["emoji_hallucination"] >= 2:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="emoji_id_hallucination",
                    category="tool",
                    title="Model repeatedly hallucinated invalid emoji IDs",
                    evidence=f"{sig_by_code['emoji_hallucination']} emoji_hallucination signal(s) detected.",
                    suggested_action=(
                        "Ensure show_emoji_list is called before send_emoji and verify emoji_store "
                        "has enough registered descriptive tags for common reactions."
                    ),
                )
            )

        if delivery_health.forward_fallback_count >= 1:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="forward_delivery_fallback",
                    category="delivery",
                    title="Merged-forward delivery fell back to normal bubbles",
                    evidence=(
                        f"{delivery_health.forward_fallback_count} fallback(s) "
                        f"({delivery_health.forward_fallback_rate * 100:.1f}% fallback rate)."
                    ),
                    suggested_action=(
                        "Check OneBot send_group_forward_msg / send_private_forward_msg RPC compatibility "
                        "and tune long_reply_forward_node_max_chars."
                    ),
                )
            )

        if len(user_feedback_hints) >= 2:
            top_tags = Counter(h.reason_tag for h in user_feedback_hints).most_common(3)
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="implicit_user_corrections",
                    category="quality",
                    title="Recurring implicit user corrections after bot replies",
                    evidence=(
                        f"{len(user_feedback_hints)} correction hint(s) detected "
                        f"(top reasons: {', '.join(f'{k}={v}' for k, v in top_tags)})."
                    ),
                    suggested_action=(
                        "Run mine_regression_cases(categories=['user_correction_hint']) to inspect "
                        "paired turns and add anonymized golden replay tests."
                    ),
                )
            )

        if sig_by_code["max_rounds_stopped"] >= 1:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="max_rounds_exhaustion",
                    category="quality",
                    title="Turns hit max_tool_rounds without emitting a terminal action",
                    evidence=f"{sig_by_code['max_rounds_stopped']} turn(s) stopped at max_tool_rounds.",
                    suggested_action=(
                        "Inspect looping tool calls on affected trace_ids and verify tool error messages "
                        "clearly guide recovery instead of infinite retries."
                    ),
                )
            )

        # --- P2 Tuning & Efficiency ---
        if sig_by_code["overthinking_casual"] >= 2:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="casual_overthinking",
                    category="quality",
                    title="Excessive reasoning tokens on short single-round replies",
                    evidence=(
                        f"{sig_by_code['overthinking_casual']} casual turn(s) spent >=800 reasoning tokens "
                        "to emit <60 characters."
                    ),
                    suggested_action=(
                        "Lower main_reasoning_effort (e.g. 'low') or trim prompt complexity to reduce "
                        "thinking latency and completion token spend on casual banter."
                    ),
                )
            )

        if sig_by_code["preempt_waste"] >= 2:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="preempt_latency_waste",
                    category="gate",
                    title="Preempted turns discarding substantial in-flight work",
                    evidence=f"{sig_by_code['preempt_waste']} preempted turn(s) spent >=2.5s before cancellation.",
                    suggested_action=(
                        "Slightly increase debounce_group_seconds / debounce_private_seconds to coalesce "
                        "rapid multi-message bursts before launching round 1."
                    ),
                )
            )

        if latency_waterfall.enrichment_ms.p95_ms >= 500.0 or sig_by_code["slow_enrichment"] >= 2:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="slow_preturn_enrichment",
                    category="latency",
                    title="Pre-turn memory/profile enrichment latency elevated",
                    evidence=f"enrichment_ms p95={latency_waterfall.enrichment_ms.p95_ms:.0f}ms.",
                    suggested_action=(
                        "Check SQLite WAL checkpoint contention, alias-matching query plans, and "
                        "pinned_facts / person_profiles table sizes."
                    ),
                )
            )

        if tool_health.multi_tool_turns >= 3 and tool_health.parallel_batch_adoption_rate < 0.30:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="low_parallel_tool_adoption",
                    category="tool",
                    title="Low parallel read-only tool batching across multi-tool turns",
                    evidence=(
                        f"Only {tool_health.parallel_batch_adoption_rate * 100:.1f}% of "
                        f"{tool_health.multi_tool_turns} multi-tool turns batched calls in parallel."
                    ),
                    suggested_action=(
                        "Encourage emitting independent read-only tool calls (web_search, memory_search, "
                        "person_profile_get) in the same round to cut extra LLM round-trips."
                    ),
                )
            )

        if sleep_health.errors > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="sleep_consolidation_errors",
                    category="memory",
                    title="Background sleep-time consolidation encountered errors",
                    evidence=f"{sleep_health.errors} error(s) across {sleep_health.runs} sleep-time run(s).",
                    suggested_action=(
                        "Inspect sleep.consolidation error payloads and verify background JSON-mode "
                        "provider compatibility and token limits."
                    ),
                )
            )

        if sleep_health.claims_unmapped_person_id_count > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="sleep_unmapped_person_ids",
                    category="memory",
                    title="Sleep-time memory claims saved with unmapped person_id values",
                    evidence=(
                        f"{sleep_health.claims_unmapped_person_id_count} claim(s) referenced a person_id "
                        "not present in person_profiles."
                    ),
                    suggested_action=(
                        "Resolve canonical person_id via memory_engine.get_person_profile(uid) before "
                        "calling upsert_fact_async during sleep-time consolidation."
                    ),
                )
            )

        if sleep_health.profile_truncated_count > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="person_profile_truncation",
                    category="memory",
                    title="Person profile summaries hit length cap and truncated",
                    evidence=(
                        f"{sleep_health.profile_truncated_count} profile(s) truncated "
                        f"(max_profile_chars={sleep_health.max_profile_chars})."
                    ),
                    suggested_action=(
                        "Use bounded rolling bullet compaction when merging sleep-time profile deltas "
                        "instead of raw append+slice."
                    ),
                )
            )

        if ingress_health.high_overlap_tiles_count > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="long_image_tile_overlap_high",
                    category="latency",
                    title="Long-image slicing produced excessive tile overlap",
                    evidence=(
                        f"{ingress_health.high_overlap_tiles_count} image(s) exceeded 50% tile overlap "
                        f"(max={ingress_health.max_tile_overlap_ratio * 100:.1f}%)."
                    ),
                    suggested_action=(
                        "Distribute long-image tile windows with uniform stride across [0, total_len] "
                        "in onebot/media.py."
                    ),
                )
            )

        if ingress_health.media_download_errors > 0:
            recs.append(
                DiagnosticRecommendation(
                    priority="P1",
                    code="ingress_media_download_errors",
                    category="delivery",
                    title="Inbound media downloads failed during ingress decoding",
                    evidence=f"{ingress_health.media_download_errors} media download error(s) in window.",
                    suggested_action=(
                        "Check NapCat/OneBot media URL reachability, download timeouts, and proxy settings."
                    ),
                )
            )

        if sig_by_code["quote_msg_id_dropped"] >= 1:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="hallucinated_quote_msg_id",
                    category="tool",
                    title="Model emitted unknown/hallucinated quote_msg_id values",
                    evidence=f"{sig_by_code['quote_msg_id_dropped']} unknown quote_msg_id(s) dropped safely.",
                    suggested_action=(
                        "Keep host-side quote_msg_id validation active and remind the model to copy "
                        "exact msg_id strings from recent context."
                    ),
                )
            )

        if gate_funnel.preempt_skipped >= 2:
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="frequent_preempt_skipped",
                    category="gate",
                    title="Live-steering preemption repeatedly skipped past grace window",
                    evidence=f"{gate_funnel.preempt_skipped} preempt_skipped decision(s) recorded.",
                    suggested_action=(
                        "Allow immediate cancellation of uncommitted ambient turns when a newer human "
                        "burst arrives instead of letting them finish into superseded waste."
                    ),
                )
            )

        if (
            gate_funnel.total_decisions >= 10
            and gate_funnel.ambient_rate_limited / max(1, gate_funnel.total_decisions) >= 0.35
        ):
            recs.append(
                DiagnosticRecommendation(
                    priority="P2",
                    code="heavy_ambient_rate_limiting",
                    category="gate",
                    title="High share of group messages throttled by ambient rate limit",
                    evidence=(
                        f"{gate_funnel.ambient_rate_limited}/{gate_funnel.total_decisions} gate decisions "
                        "were ambient_rate_limited."
                    ),
                    suggested_action=(
                        "Confirm this throttling matches desired group quietness; adjust group_talk_value "
                        "or ambient_rate_max_turns if the bot feels too quiet."
                    ),
                )
            )

        prio_order = {"P0": 0, "P1": 1, "P2": 2}
        recs.sort(key=lambda r: (prio_order[r.priority], r.code))
        return recs


# ----------------------------------------------------------------------
# Optional Privacy-Redacted LLM Review Synthesis
# ----------------------------------------------------------------------


def build_llm_review_prompt(report: DiagnosticsReport, *, redact: bool = True) -> str:
    """Build a compact, privacy-redacted diagnostics summary prompt for optional LLM review.

    Guaranteed to contain ZERO raw QQ IDs, emails, phone numbers, API keys, URL tokens,
    or local filesystem paths when ``redact=True`` (the default).
    """
    redactor = PIIRedactor() if redact else None

    def _clean(text: str) -> str:
        return redactor.redact_text(text) if redactor is not None else text

    def _clean_sk(sk: str) -> str:
        return redactor.redact_session_key_str(sk) if redactor is not None else sk

    ov = report.overview
    wf = report.latency_waterfall
    ca = report.cache_analysis
    th = report.tool_health
    dh = report.delivery_health
    gf = report.gate_funnel
    qs = report.quality_signals

    compact_payload: dict[str, Any] = {
        "window_hours": report.window_hours,
        "scope": _clean_sk(report.session_key) if report.session_key else "all_sessions",
        "overview": {
            "health_score": ov.health_score,
            "health_grade": ov.health_grade,
            "total_turns": ov.total_turns,
            "active_sessions": ov.active_sessions,
            "reply_rate": ov.reply_rate,
            "silent_rate": ov.silent_rate,
            "error_rate": ov.error_rate,
            "preempt_rate": ov.preempt_rate,
            "avg_llm_calls_per_turn": ov.avg_llm_calls_per_turn,
            "avg_rounds_per_turn": ov.avg_rounds_per_turn,
            "weighted_cache_hit_ratio": ov.weighted_cache_hit_ratio,
            "tokens": ov.total_tokens.model_dump(),
            "by_action": ov.by_action,
            "by_trigger_reason": ov.by_trigger_reason,
        },
        "latency_waterfall_p50_p95_ms": {
            "enrichment": [wf.enrichment_ms.p50_ms, wf.enrichment_ms.p95_ms],
            "surface_build": [wf.surface_build_ms.p50_ms, wf.surface_build_ms.p95_ms],
            "queue_wait": [wf.queue_wait_ms.p50_ms, wf.queue_wait_ms.p95_ms],
            "llm_ttft": [wf.llm_ttft_ms.p50_ms, wf.llm_ttft_ms.p95_ms],
            "llm_decode": [wf.llm_decode_ms.p50_ms, wf.llm_decode_ms.p95_ms],
            "tool_exec": [wf.tool_exec_ms.p50_ms, wf.tool_exec_ms.p95_ms],
            "delivery": [wf.delivery_ms.p50_ms, wf.delivery_ms.p95_ms],
            "total": [wf.total_ms.p50_ms, wf.total_ms.p95_ms],
        },
        "gate_funnel": {
            "source": gf.source,
            "total_decisions": gf.total_decisions,
            "wake": gf.wake,
            "passive_buffer": gf.passive_buffer,
            "ambient_rate_limited": gf.ambient_rate_limited,
            "ambient_sticker_only": gf.ambient_sticker_only,
            "peer_bot_passive": gf.peer_bot_passive,
            "unapproved_drop": gf.unapproved_drop,
            "debounce_merged": gf.debounce_merged,
            "preempt_skipped": gf.preempt_skipped,
        },
        "ingress_health": {
            "total_decoded": report.ingress_health.total_decoded,
            "media_download_errors": report.ingress_health.media_download_errors,
            "max_tile_overlap_ratio": report.ingress_health.max_tile_overlap_ratio,
            "high_overlap_tiles_count": report.ingress_health.high_overlap_tiles_count,
        },
        "sleep_health": {
            "runs": report.sleep_health.runs,
            "claims_added": report.sleep_health.claims_added,
            "claims_embedded_count": report.sleep_health.claims_embedded_count,
            "claims_unmapped_person_id_count": report.sleep_health.claims_unmapped_person_id_count,
            "profile_truncated_count": report.sleep_health.profile_truncated_count,
            "max_profile_chars": report.sleep_health.max_profile_chars,
        },
        "cache_analysis": {
            "weighted_hit_ratio": ca.weighted_hit_ratio,
            "cold_hit_ratio": ca.cold_hit_ratio,
            "warm_hit_ratio": ca.warm_hit_ratio,
            "cliff_count": ca.cliff_count,
            "cliff_by_reason": ca.cliff_by_reason,
        },
        "tool_health": {
            "total_calls": th.total_calls,
            "overall_error_rate": th.overall_error_rate,
            "parallel_batch_adoption_rate": th.parallel_batch_adoption_rate,
            "top_tools": [
                {
                    "tool": t.tool_name,
                    "calls": t.calls,
                    "error_rate": t.error_rate,
                    "p95_ms": t.p95_ms,
                    "top_errors": t.top_error_codes,
                }
                for t in th.tools[:8]
            ],
        },
        "delivery_health": {
            "total": dh.total_deliveries,
            "forward_ratio": dh.forward_ratio,
            "forward_fallback_count": dh.forward_fallback_count,
            "failed_count": dh.failed_count,
            "blocked_count": dh.blocked_count,
        },
        "top_quality_signals": [
            {"severity": g.severity, "code": g.code, "category": g.category, "count": g.count}
            for g in qs.grouped[:12]
        ],
        "sample_anomalies": [
            {
                "severity": a.severity,
                "code": a.code,
                "session": _clean_sk(a.session_key),
                "summary": _clean(a.summary)[:140],
            }
            for a in qs.latest_anomalies[:8]
        ],
        "user_feedback_samples": [
            {
                "reason": h.reason_tag,
                "session": _clean_sk(h.session_key),
                "excerpt": _clean(h.user_excerpt)[:100],
            }
            for h in report.user_feedback_hints[:6]
        ],
        "deterministic_recommendations": [
            {"priority": r.priority, "code": r.code, "evidence": _clean(r.evidence)}
            for r in report.recommendations[:8]
        ],
    }

    encoded = json.dumps(compact_payload, ensure_ascii=False, indent=2)
    return (
        "You are a senior AI agent runtime & systems reliability engineer reviewing telemetry "
        "from FishHarness (an event-sourced single-brain chat agent runtime).\n"
        "Analyze the anonymized telemetry summary below and provide:\n"
        "1. Root-cause synthesis of the top 2-3 bottlenecks or reliability risks.\n"
        "2. Concrete configuration or harness engineering changes ranked by impact vs effort.\n"
        "3. Specific regression tests to prioritize.\n"
        "Be concise, quantitative, and cite the exact metrics provided.\n\n"
        f"```json\n{encoded}\n```"
    )


async def run_llm_review(
    report: DiagnosticsReport,
    provider: Any,
    *,
    effort: ReasoningEffort = "low",
    max_tokens: int = 1200,
    model: str | None = None,
    redact: bool = True,
) -> str:
    """Invoke an async provider (DeepSeekProvider-compatible) for architectural review synthesis."""
    prompt = build_llm_review_prompt(report, redact=redact)
    messages = [
        LLMMessage(
            role="system",
            content=(
                "You are a concise, deeply technical AI runtime reliability engineer. "
                "Base every finding strictly on the provided anonymized telemetry JSON."
            ),
        ),
        LLMMessage(role="user", content=prompt),
    ]
    resp = await provider.chat(
        messages,
        tools=None,
        effort=effort,
        max_tokens=max_tokens,
        lane="background",
        model=model,
    )
    return str(getattr(resp, "content", "") or "").strip()

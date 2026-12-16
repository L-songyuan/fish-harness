"""Structured telemetry recorder, typed lifecycle emitters, and automatic quality-signal detectors.

Designed for 24/7 production operation:
- Exception-safe emission: telemetry storage failures NEVER disrupt foreground chat.
- Bounded footprint: periodic retention pruning by age (days) and max row count.
- Dual-layer diagnostics: records structured lifecycle events across ingress, pre-gate,
  turn latency waterfall, tool outcomes, delivery outcomes, quality signals, and sleep
  consolidation, while keeping every payload JSON-serializable and index-queryable.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field

from .db import HarnessDB

logger = logging.getLogger("fish_harness.store.telemetry")

# Canonical dotted event types across the 7 FishHarness lifecycle stages.
EVENT_INGRESS_DECODED = "ingress.decoded"
EVENT_GATE_DECISION = "gate.decision"
EVENT_TURN_WATERFALL = "turn.waterfall"
EVENT_TOOL_OUTCOME = "tool.outcome"
EVENT_DELIVERY_OUTCOME = "delivery.outcome"
EVENT_QUALITY_SIGNAL = "quality.signal"
EVENT_SLEEP_CONSOLIDATION = "sleep.consolidation"
EVENT_LLM_CALL = "llm.call"
EVENT_ONEBOT_WS = "onebot.ws_event"

CANONICAL_EVENT_TYPES: tuple[str, ...] = (
    EVENT_INGRESS_DECODED,
    EVENT_GATE_DECISION,
    EVENT_TURN_WATERFALL,
    EVENT_TOOL_OUTCOME,
    EVENT_DELIVERY_OUTCOME,
    EVENT_QUALITY_SIGNAL,
    EVENT_SLEEP_CONSOLIDATION,
)

TelemetrySeverity = Literal["info", "warn", "error"]
QualityCategory = Literal[
    "latency",
    "cache",
    "tool",
    "gate",
    "quality",
    "delivery",
    "memory",
]

# Emoji hallucination error codes emitted by builtin_actions.py::send_emoji.
_EMOJI_HALLUCINATION_CODES = frozenset(
    {
        "invalid_emoji_id_format",
        "emoji_id_not_in_shown_list",
        "emoji_not_found",
    }
)

# Conservative bilingual user-correction / dissatisfaction patterns.
# Tuples of (reason_tag, compiled_regex, requires_direct_or_clean_context)
_USER_CORRECTION_PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("off_topic", re.compile(r"答非所问|问东答西|\boff[\s-]?topic\b", re.IGNORECASE), False),
    (
        "wrong_image",
        re.compile(
            r"(?:看错图|看错了图|没看清图|看错图片|图看错|发错图|发错表情|\bwrong\s+(?:image|pic|picture|photo)\b)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "misunderstood",
        re.compile(
            r"(?:不是这个意思|不是这意思|你理解错了|理解错了|不是我说的|\bnot\s+what\s+i\s+(?:meant|asked)\b|\byou\s+misread\b)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "spamming",
        re.compile(r"(?:别刷屏|不要刷屏|别一直刷屏|刷屏了|\bstop\s+spamming\b)", re.IGNORECASE),
        False,
    ),
    (
        "repeating",
        re.compile(
            r"(?:别复读|不要复读|怎么老复读|又在复读|别重复了|\bstop\s+repeating\b)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "memory_error",
        re.compile(
            r"(?:你记错了|记错了|记混了|你记混了|\byou\s+remembered\s+wrong\b)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "hallucination",
        re.compile(
            r"(?:胡说八道|别胡说|你在胡说|胡说|别瞎编|瞎编的吧|\bhallucinat(?:ing|ed|ion)\b|\bmaking\s+stuff\s+up\b)",
            re.IGNORECASE,
        ),
        False,
    ),
    (
        "unwanted_reply",
        re.compile(r"(?:不是问你|没问你|没叫你|别乱回|\bdidn'?t\s+ask\s+you\b)", re.IGNORECASE),
        False,
    ),
    (
        "too_slow",
        re.compile(
            r"(?:回复太慢|回得太慢|反应好慢|太慢了|好慢啊|\btoo\s+slow\b)",
            re.IGNORECASE,
        ),
        True,
    ),
)

# Phrases indicating the human is correcting themselves or negating a complaint.
_SELF_CORRECTION_OR_NEGATION_RE = re.compile(
    r"(?:"
    r"我(?:自己)?(?:记错|看错|理解错|说错|发错|打错|胡说)|"
    r"是我(?:记错|看错|理解错|说错|发错|胡说)|"
    r"没(?:有)?(?:记错|看错|胡说|刷屏|复读|答非所问)|"
    r"不是(?:太慢|胡说|在说你)|"
    r"\bi\s+(?:misremembered|misread|typed\s+wrong)\b|"
    r"\bnot\s+(?:too\s+slow|off[\s-]?topic|hallucinating)\b"
    r")",
    re.IGNORECASE,
)

# Non-bot subjects that often precede "太慢了" / "好慢啊" in ambient group chat.
_NON_BOT_SLOW_SUBJECT_RE = re.compile(
    r"(?:网|网络|wifi|宽带|电脑|手机|下载|上传|加载|编译|构建|打包|快递|外卖|地铁|公交|车|走路|游戏|匹配|更新|服务器|梯子|代理|系统|软件|进度|网站|网页|物流|排队)\s*(?:太慢了|好慢啊|太慢)",
    re.IGNORECASE,
)


class QualitySignal(BaseModel):
    """Structured diagnostic anomaly or operational signal emitted for a turn or event."""

    signal_code: str
    severity: TelemetrySeverity = "warn"
    category: QualityCategory = "quality"
    summary: str
    session_key: str = ""
    trace_id: str = ""
    duration_ms: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)


class UserCorrectionMatch(BaseModel):
    """Conservative detection match for implicit user dissatisfaction/correction."""

    reason_tag: str
    matched_text: str
    confidence: float = 0.8
    excerpt: str = ""


def _coerce_trace_dict(trace: Any) -> dict[str, Any]:
    if trace is None:
        return {}
    if isinstance(trace, Mapping):
        return dict(trace)
    if hasattr(trace, "model_dump"):
        return dict(trace.model_dump())
    if hasattr(trace, "__dataclass_fields__"):
        from dataclasses import asdict

        return dict(asdict(trace))
    return {}


def extract_tool_error_code(output: Any) -> str:
    """Extract a stable short error code from a tool output JSON string or plain error text."""
    if output is None:
        return "unknown_error"
    if isinstance(output, Mapping):
        code = output.get("error") or output.get("error_code") or output.get("code")
        return str(code or "unknown_error")[:80]
    raw = str(output).strip()
    if not raw:
        return "empty_error"
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                code = parsed.get("error") or parsed.get("error_code") or parsed.get("code")
                if code:
                    return str(code).strip()[:80]
        except Exception:
            pass
    # Handle "Error: ..." or "TypeError: ..." style strings
    if ":" in raw[:64]:
        head = raw.split(":", 1)[0].strip()
        if head and len(head) <= 48 and " " not in head:
            return head
    return raw[:64].replace("\n", " ").strip() or "unknown_error"


def classify_cache_cliff_reason(
    *,
    prompt_tokens: int,
    cached_tokens: int,
    started_at: float,
    previous_started_at: float | None = None,
    compacted_since_prev: bool = False,
    restarted_since_prev: bool = False,
    explicit_reason: str = "",
    cold_idle_threshold_s: float = 3600.0,
    image_cutoff_pruned: bool = False,
    pinned_facts_changed: bool = False,
    system_prompt_changed: bool = False,
) -> str:
    """Classify the probable root cause of a KV-cache hit-ratio drop.

    Returns one of: ``""`` (no cliff), ``"post_restart"``, ``"post_compaction"``,
    ``"image_cutoff_pruned"``, ``"pinned_changed"``, ``"system_prompt_changed"``,
    ``"cold_idle"``, or ``"prefix_shift"``.
    """
    if prompt_tokens < 2000:
        return ""
    ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
    if ratio >= 0.70:
        return ""
    cleaned_explicit = str(explicit_reason or "").strip()
    if cleaned_explicit:
        return cleaned_explicit
    if restarted_since_prev:
        return "post_restart"
    if compacted_since_prev:
        return "post_compaction"
    if image_cutoff_pruned:
        return "image_cutoff_pruned"
    if pinned_facts_changed:
        return "pinned_changed"
    if system_prompt_changed:
        return "system_prompt_changed"
    if previous_started_at is None or previous_started_at <= 0:
        return "cold_idle"
    gap_s = max(0.0, float(started_at) - float(previous_started_at))
    if gap_s >= float(cold_idle_threshold_s):
        return "cold_idle"
    return "prefix_shift"


def detect_user_correction_hint(
    text: str,
    *,
    sender_role: str = "human",
    seconds_since_bot_reply: float | None = None,
    max_window_s: float = 180.0,
    mentions_bot: bool = False,
    replies_to_bot: bool = False,
    is_private: bool = False,
) -> UserCorrectionMatch | None:
    """Conservatively detect implicit user correction/complaint right after a bot reply.

    Returns a :class:`UserCorrectionMatch` or ``None``. Deliberately favors precision over
    recall to keep false-positive noise minimal in active group chats.
    """
    if sender_role not in ("human", "owner"):
        return None
    cleaned = str(text or "").strip()
    if not cleaned:
        return None
    if seconds_since_bot_reply is not None:
        if seconds_since_bot_reply < 0.0 or seconds_since_bot_reply > float(max_window_s):
            return None

    direct_context = bool(is_private or mentions_bot or replies_to_bot)
    # Long pasted paragraphs in unaddressed group chatter are almost never direct corrections.
    if len(cleaned) > 160 and not direct_context:
        return None

    if _SELF_CORRECTION_OR_NEGATION_RE.search(cleaned):
        return None

    for reason_tag, pattern, needs_clean_ctx in _USER_CORRECTION_PATTERNS:
        m = pattern.search(cleaned)
        if not m:
            continue
        if needs_clean_ctx and not direct_context:
            if _NON_BOT_SLOW_SUBJECT_RE.search(cleaned):
                continue
            # For generic "太慢了" / "好慢啊" in ambient group chat, require it to be short & immediate.
            if len(cleaned) > 24:
                continue
            if seconds_since_bot_reply is not None and seconds_since_bot_reply > 60.0:
                continue
        confidence = 0.92 if direct_context else 0.72
        return UserCorrectionMatch(
            reason_tag=reason_tag,
            matched_text=m.group(0),
            confidence=confidence,
            excerpt=cleaned[:160],
        )
    return None


def detect_turn_quality_signals(
    trace: Any,
    *,
    waterfall: Mapping[str, Any] | None = None,
    previous_trace: Any | None = None,
    compacted_since_prev: bool = False,
    restarted_since_prev: bool = False,
    delivery: Mapping[str, Any] | None = None,
    cold_idle_threshold_s: float = 3600.0,
    check_delivery_missing: bool = False,
) -> list[QualitySignal]:
    """Inspect a completed TurnTrace + optional waterfall/delivery context and emit quality signals."""
    t = _coerce_trace_dict(trace)
    if not t:
        return []
    wf = dict(waterfall) if isinstance(waterfall, Mapping) else {}
    dlv = dict(delivery) if isinstance(delivery, Mapping) else {}
    prev = _coerce_trace_dict(previous_trace) if previous_trace is not None else {}

    session_key = str(t.get("session_key") or wf.get("session_key") or "")
    trace_id = str(t.get("trace_id") or wf.get("trace_id") or "")
    action_taken = str(t.get("action_taken") or wf.get("action_taken") or "")
    started_at = float(t.get("started_at") or 0.0)
    prev_started_at = float(prev["started_at"]) if prev.get("started_at") is not None else None

    prompt_tokens = int(wf.get("prompt_tokens", t.get("prompt_tokens", 0)) or 0)
    cached_tokens = int(wf.get("cached_tokens", t.get("cached_tokens", 0)) or 0)
    reasoning_tokens = int(wf.get("reasoning_tokens", t.get("reasoning_tokens", 0)) or 0)
    rounds = int(wf.get("rounds", t.get("rounds", 0)) or 0)
    llm_calls = int(wf.get("llm_calls", t.get("llm_calls", 0)) or 0)

    ttft_ms = float(wf.get("llm_ttft_ms", t.get("ttft_ms", 0.0)) or 0.0)
    total_ms = float(wf.get("total_ms", t.get("total_ms", 0.0)) or 0.0)
    enrichment_ms = float(wf.get("enrichment_ms", 0.0) or 0.0)
    queue_wait_ms = float(wf.get("queue_wait_ms", 0.0) or 0.0)

    signals: list[QualitySignal] = []

    def _add(
        signal_code: str,
        severity: TelemetrySeverity,
        category: QualityCategory,
        summary: str,
        *,
        duration_ms: float = 0.0,
        details: dict[str, Any] | None = None,
    ) -> None:
        signals.append(
            QualitySignal(
                signal_code=signal_code,
                severity=severity,
                category=category,
                summary=summary,
                session_key=session_key,
                trace_id=trace_id,
                duration_ms=round(float(duration_ms), 2),
                details=details or {},
            )
        )

    # 1. KV-cache cliff
    if prompt_tokens >= 2000:
        hit_ratio = (cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
        if hit_ratio < 0.70:
            cutoff_before = int(wf.get("image_cutoff_seq_before") or 0)
            cutoff_after = int(wf.get("image_cutoff_seq_after") or 0)
            pruned_imgs = int(wf.get("pruned_image_events") or 0)
            img_pruned = bool(pruned_imgs > 0 or (cutoff_after > cutoff_before and cutoff_after > 0))
            cause = classify_cache_cliff_reason(
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                started_at=started_at,
                previous_started_at=prev_started_at,
                compacted_since_prev=compacted_since_prev,
                restarted_since_prev=restarted_since_prev,
                explicit_reason=str(wf.get("cache_cliff_reason") or ""),
                cold_idle_threshold_s=cold_idle_threshold_s,
                image_cutoff_pruned=img_pruned,
            )
            sev: TelemetrySeverity = (
                "error"
                if (cause in ("prefix_shift", "image_cutoff_pruned") and hit_ratio < 0.40)
                else "warn"
            )
            _add(
                "cache_cliff",
                sev,
                "cache",
                f"KV-cache hit dropped to {hit_ratio * 100:.1f}% ({cached_tokens}/{prompt_tokens} tokens, cause={cause})",
                details={
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "cache_hit_ratio": round(hit_ratio, 4),
                    "cache_cliff_reason": cause,
                    "pruned_image_events": pruned_imgs,
                },
            )

    # 2. Latency anomalies: high_ttft, slow_enrichment, high_queue_wait
    if ttft_ms >= 10_000.0:
        _add(
            "high_ttft",
            "error" if ttft_ms >= 25_000.0 else "warn",
            "latency",
            f"High LLM time-to-first-token: {ttft_ms:.0f}ms",
            duration_ms=ttft_ms,
            details={"ttft_ms": round(ttft_ms, 2), "total_ms": round(total_ms, 2)},
        )
    if enrichment_ms >= 500.0:
        _add(
            "slow_enrichment",
            "error" if enrichment_ms >= 1_500.0 else "warn",
            "latency",
            f"Slow pre-turn enrichment: {enrichment_ms:.0f}ms",
            duration_ms=enrichment_ms,
            details={"enrichment_ms": round(enrichment_ms, 2)},
        )
    if queue_wait_ms >= 3_000.0:
        _add(
            "high_queue_wait",
            "error" if queue_wait_ms >= 10_000.0 else "warn",
            "latency",
            f"High scheduler queue wait: {queue_wait_ms:.0f}ms",
            duration_ms=queue_wait_ms,
            details={"queue_wait_ms": round(queue_wait_ms, 2)},
        )

    # 3. Tool errors, emoji hallucinations & dropped hallucinated quote_msg_id
    tool_logs = t.get("tool_calls_log") or []
    if isinstance(tool_logs, list):
        for tc in tool_logs:
            if not isinstance(tc, Mapping):
                continue
            tname = str(tc.get("name") or "unknown_tool")
            out_preview = tc.get("output_preview") if "output_preview" in tc else tc.get("output")
            t_dur = float(tc.get("duration_ms") or 0.0)
            if not tc.get("is_error"):
                # Detect non-fatal quote_msg_id_dropped marker in emit_reply output JSON.
                if tname == "emit_reply" and isinstance(out_preview, str) and "quote_msg_id_dropped" in out_preview:
                    dropped_ids: Any = None
                    try:
                        parsed_out = json.loads(out_preview)
                        if isinstance(parsed_out, dict) and parsed_out.get("quote_msg_id_dropped"):
                            dropped_ids = parsed_out.get("dropped_quote_msg_ids") or parsed_out.get("quote_msg_id_dropped")
                    except Exception:
                        dropped_ids = True
                    if dropped_ids:
                        _add(
                            "quote_msg_id_dropped",
                            "warn",
                            "tool",
                            "Dropped hallucinated/unknown quote_msg_id in emit_reply",
                            duration_ms=t_dur,
                            details={
                                "tool_name": tname,
                                "dropped_quote_msg_ids": dropped_ids,
                                "round": int(tc.get("round") or 0),
                            },
                        )
                continue
            err_code = str(tc.get("error_code") or extract_tool_error_code(out_preview))
            if tname == "send_emoji" and err_code in _EMOJI_HALLUCINATION_CODES:
                _add(
                    "emoji_hallucination",
                    "warn",
                    "tool",
                    f"Model hallucinated invalid emoji_id in send_emoji ({err_code})",
                    duration_ms=t_dur,
                    details={
                        "tool_name": tname,
                        "error_code": err_code,
                        "round": int(tc.get("round") or 0),
                    },
                )
            else:
                _add(
                    "tool_error",
                    "error",
                    "tool",
                    f"Tool {tname} failed ({err_code})",
                    duration_ms=t_dur,
                    details={
                        "tool_name": tname,
                        "error_code": err_code,
                        "round": int(tc.get("round") or 0),
                    },
                )

    # 4. Draft fallback blocked & empty silent anomaly
    fallback_block_reason = t.get("fallback_block_reason")
    if action_taken == "stay_silent_fallback_blocked" or fallback_block_reason:
        reason_str = str(fallback_block_reason or "unknown")
        _add(
            "draft_fallback_blocked",
            "error" if reason_str == "internal_markup" else "warn",
            "quality",
            f"Plain-text draft fallback blocked (reason={reason_str})",
            details={"fallback_block_reason": reason_str, "action_taken": action_taken},
        )
    elif action_taken == "stay_silent_empty" or (
        not action_taken
        and not t.get("error")
        and llm_calls > 0
        and not (t.get("bubbles_emitted") or [])
    ):
        _add(
            "empty_silent_anomaly",
            "warn",
            "quality",
            "Model returned empty output without calling stay_silent or emit_reply",
            details={"llm_calls": llm_calls, "rounds": rounds},
        )

    # 5. Preemption waste & superseded yield
    if action_taken == "preempted" and total_ms >= 2_500.0:
        _add(
            "preempt_waste",
            "warn",
            "gate",
            f"Preempted turn wasted {total_ms:.0f}ms before cancellation",
            duration_ms=total_ms,
            details={"total_ms": round(total_ms, 2), "rounds": rounds, "llm_calls": llm_calls},
        )
    elif action_taken == "superseded":
        _add(
            "superseded_yield",
            "warn" if total_ms >= 10_000.0 else "info",
            "gate",
            f"Turn yielded to newer inbound human message ({total_ms:.0f}ms elapsed)",
            duration_ms=total_ms,
            details={"rounds": rounds, "llm_calls": llm_calls, "total_ms": round(total_ms, 2)},
        )

    # 6. Overthinking on casual short single-round reply
    bubbles_emitted = t.get("bubbles_emitted") or []
    if (
        rounds == 1
        and action_taken in ("emit_reply", "emit_reply_fallback")
        and reasoning_tokens >= 800
    ):
        emitted_text = ""
        if isinstance(bubbles_emitted, list):
            emitted_text = "".join(
                str(b.get("text") or "") for b in bubbles_emitted if isinstance(b, Mapping)
            ).strip()
        if len(emitted_text) < 60:
            _add(
                "overthinking_casual",
                "warn",
                "quality",
                f"Overthinking on short single-round reply ({reasoning_tokens} reasoning tokens for {len(emitted_text)} chars)",
                duration_ms=total_ms,
                details={
                    "reasoning_tokens": reasoning_tokens,
                    "output_chars": len(emitted_text),
                    "trigger_reason": str(t.get("trigger_reason") or ""),
                },
            )

    # 7. Max rounds stopped & provider error
    if action_taken == "max_rounds_stopped":
        _add(
            "max_rounds_stopped",
            "error",
            "quality",
            f"Turn exhausted max tool rounds ({rounds}) without terminal action",
            duration_ms=total_ms,
            details={"rounds": rounds, "llm_calls": llm_calls},
        )

    err_text = str(t.get("error") or "").strip()
    if action_taken == "error" or err_text:
        _add(
            "provider_error",
            "error",
            "quality",
            f"Turn failed with provider/runtime error: {err_text[:140] or 'unknown'}",
            duration_ms=total_ms,
            details={"error": err_text[:300], "rounds": rounds, "llm_calls": llm_calls},
        )

    # 8. Delivery signals (forward_fallback & delivery_failed)
    if dlv.get("fell_back_to_normal"):
        _add(
            "forward_fallback",
            "warn",
            "delivery",
            "Merged-forward delivery failed and fell back to normal bubble delivery",
            duration_ms=float(dlv.get("duration_ms") or 0.0),
            details={
                "error": str(dlv.get("error") or "")[:200],
                "bubble_count": int(dlv.get("bubble_count") or 0),
            },
        )

    delivered_list = t.get("bubbles_delivered") or []
    failed_receipts = [
        r
        for r in (delivered_list if isinstance(delivered_list, list) else [])
        if isinstance(r, Mapping) and str(r.get("status") or "") == "failed"
    ]
    if str(dlv.get("status") or "") == "failed" or failed_receipts:
        err_detail = str(
            dlv.get("error")
            or (failed_receipts[0].get("error") if failed_receipts else "")
            or "delivery_failed"
        )[:200]
        _add(
            "delivery_failed",
            "error",
            "delivery",
            f"Outbound delivery failed ({err_detail})",
            duration_ms=float(dlv.get("duration_ms") or 0.0),
            details={
                "failed_count": max(len(failed_receipts), 1 if dlv.get("status") == "failed" else 0),
                "mode": str(dlv.get("mode") or (failed_receipts[0].get("mode") if failed_receipts else "normal")),
                "error": err_detail,
            },
        )
    elif (
        check_delivery_missing
        and not dlv
        and not t.get("shadow_mode", True)
        and action_taken in ("emit_reply", "emit_reply_fallback", "send_emoji", "send_voice")
        and isinstance(bubbles_emitted, list)
        and len(bubbles_emitted) > 0
        and not delivered_list
    ):
        _add(
            "delivery_missing",
            "error",
            "delivery",
            f"Emitted {len(bubbles_emitted)} live bubble(s) with zero committed delivery receipts",
            details={"bubbles_emitted": len(bubbles_emitted), "action_taken": action_taken},
        )

    return signals


class TelemetryStore:
    """Exception-safe structured telemetry recorder and SQL aggregation store."""

    def __init__(
        self,
        db: HarnessDB,
        *,
        enabled: bool = True,
        retention_days: int = 30,
        max_rows: int = 200_000,
        prune_interval_s: float = 3600.0,
        prune_every_n_writes: int = 500,
    ) -> None:
        self.db = db
        self.enabled = bool(enabled)
        self.retention_days = max(1, int(retention_days))
        self.max_rows = max(100, int(max_rows))
        self.prune_interval_s = max(1.0, float(prune_interval_s))
        self.prune_every_n_writes = max(1, int(prune_every_n_writes))
        self._lock = threading.Lock()
        self._writes_since_prune = 0
        self._last_prune_mono = time.monotonic()
        self._error_count = 0

    @property
    def error_count(self) -> int:
        return self._error_count

    def record(
        self,
        event_type: str,
        *,
        session_key: str = "",
        trace_id: str = "",
        severity: TelemetrySeverity | str = "info",
        category: str = "",
        duration_ms: float = 0.0,
        code: str = "",
        payload: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> int | None:
        """Safely append one telemetry event. Never raises to foreground callers."""
        if not self.enabled:
            return None
        try:
            row_id = self.db.insert_telemetry_event(
                event_type,
                ts=ts,
                session_key=str(session_key or ""),
                trace_id=str(trace_id or ""),
                severity=str(severity or "info"),
                category=str(category or ""),
                duration_ms=float(duration_ms or 0.0),
                code=str(code or ""),
                payload=payload or {},
            )
            self._after_write(1)
            return row_id
        except Exception as exc:
            self._record_failure("record", exc)
            return None

    def _after_write(self, count: int) -> None:
        should_prune = False
        with self._lock:
            self._writes_since_prune += count
            now_mono = time.monotonic()
            if (
                self._writes_since_prune >= self.prune_every_n_writes
                or (now_mono - self._last_prune_mono) >= self.prune_interval_s
            ):
                should_prune = True
        if should_prune:
            self.maybe_prune()

    def _record_failure(self, op: str, exc: Exception) -> None:
        with self._lock:
            self._error_count += 1
            err_n = self._error_count
        if err_n <= 5 or err_n % 100 == 0:
            logger.warning("TelemetryStore.%s failed safely (#%d): %s", op, err_n, exc)

    def maybe_prune(self, *, force: bool = False, now_ts: float | None = None) -> int:
        """Prune expired/overflow telemetry rows when due (or immediately if ``force=True``)."""
        if not self.enabled and not force:
            return 0
        with self._lock:
            now_mono = time.monotonic()
            due = (
                force
                or self._writes_since_prune >= self.prune_every_n_writes
                or (now_mono - self._last_prune_mono) >= self.prune_interval_s
            )
            if not due:
                return 0
            self._writes_since_prune = 0
            self._last_prune_mono = now_mono
        try:
            return self.db.prune_telemetry_events(
                older_than_days=self.retention_days,
                max_rows=self.max_rows,
                now_ts=now_ts,
            )
        except Exception as exc:
            self._record_failure("maybe_prune", exc)
            return 0

    # ------------------------------------------------------------------
    # Typed Lifecycle Convenience Recorders
    # ------------------------------------------------------------------

    def record_ingress(
        self,
        *,
        session_key: str = "",
        msg_id: str = "",
        sender_role: str = "",
        allowed: bool = True,
        decode_ms: float = 0.0,
        media_count: int = 0,
        long_image_tiles: int = 0,
        gif_storyboards: int = 0,
        asr_ms: float = 0.0,
        tile_max_overlap_ratio: float = 0.0,
        media_download_ms: float = 0.0,
        media_download_error: str | None = None,
        orig_w: int = 0,
        orig_h: int = 0,
        vision_w: int = 0,
        vision_h: int = 0,
        error: str | None = None,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "msg_id": str(msg_id or ""),
            "sender_role": str(sender_role or ""),
            "allowed": bool(allowed),
            "decode_ms": round(float(decode_ms or 0.0), 2),
            "media_count": int(media_count or 0),
            "long_image_tiles": int(long_image_tiles or 0),
            "gif_storyboards": int(gif_storyboards or 0),
            "asr_ms": round(float(asr_ms or 0.0), 2),
            "tile_max_overlap_ratio": round(float(tile_max_overlap_ratio or 0.0), 4),
            "media_download_ms": round(float(media_download_ms or 0.0), 2),
            "media_download_error": str(media_download_error)[:300] if media_download_error else None,
            "error": str(error)[:300] if error else None,
        }
        if orig_w or orig_h:
            payload["orig_w"] = int(orig_w or 0)
            payload["orig_h"] = int(orig_h or 0)
        if vision_w or vision_h:
            payload["vision_w"] = int(vision_w or 0)
            payload["vision_h"] = int(vision_h or 0)
        if extra:
            payload.update(extra)
        has_err = bool(error or media_download_error)
        sev: TelemetrySeverity = "error" if has_err else ("info" if allowed else "warn")
        if error:
            code = "decode_error"
        elif media_download_error:
            code = "media_download_error"
        else:
            code = "allowed" if allowed else "unapproved_drop"
        return self.record(
            EVENT_INGRESS_DECODED,
            session_key=session_key,
            severity=sev,
            category="ingress",
            duration_ms=float(decode_ms or 0.0),
            code=code,
            payload=payload,
            ts=ts,
        )

    def record_gate(
        self,
        *,
        session_key: str = "",
        msg_id: str = "",
        sender_role: str = "",
        action: str = "",
        reason: str = "",
        debounce_s: float = 0.0,
        pending_count: int = 0,
        ambient_recent_count: int = 0,
        ambient_budget: int = 0,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "msg_id": str(msg_id or ""),
            "sender_role": str(sender_role or ""),
            "action": str(action or ""),
            "reason": str(reason or ""),
            "debounce_s": round(float(debounce_s or 0.0), 3),
            "pending_count": int(pending_count or 0),
            "ambient_recent_count": int(ambient_recent_count or 0),
            "ambient_budget": int(ambient_budget or 0),
        }
        if extra:
            payload.update(extra)
        return self.record(
            EVENT_GATE_DECISION,
            session_key=session_key,
            severity="info",
            category="gate",
            duration_ms=round(float(debounce_s or 0.0) * 1000.0, 2),
            code=str(reason or action or ""),
            payload=payload,
            ts=ts,
        )

    def record_waterfall(
        self,
        *,
        session_key: str = "",
        trace_id: str = "",
        trigger_reason: str = "",
        action_taken: str = "",
        rounds: int = 0,
        llm_calls: int = 0,
        enrichment_ms: float = 0.0,
        surface_build_ms: float = 0.0,
        queue_wait_ms: float = 0.0,
        llm_ttft_ms: float = 0.0,
        llm_decode_ms: float = 0.0,
        tool_exec_ms: float = 0.0,
        delivery_ms: float = 0.0,
        total_ms: float = 0.0,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        cache_hit_ratio: float | None = None,
        cache_cliff_reason: str = "",
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        parallel_tool_batches: int = 0,
        max_batch_tools: int = 0,
        image_count: int = 0,
        shadow_mode: bool = True,
        image_cutoff_seq_before: int = 0,
        image_cutoff_seq_after: int = 0,
        pruned_image_events: int = 0,
        system_prompt_sha8: str = "",
        pinned_facts_sha8: str = "",
        round_metrics: list[dict[str, Any]] | None = None,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        p_tok = int(prompt_tokens or 0)
        c_tok = int(cached_tokens or 0)
        ratio = (
            float(cache_hit_ratio)
            if cache_hit_ratio is not None
            else (min(1.0, max(0.0, c_tok / p_tok)) if p_tok > 0 else 0.0)
        )
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "trace_id": str(trace_id or ""),
            "trigger_reason": str(trigger_reason or ""),
            "action_taken": str(action_taken or ""),
            "rounds": int(rounds or 0),
            "llm_calls": int(llm_calls or 0),
            "enrichment_ms": round(float(enrichment_ms or 0.0), 2),
            "surface_build_ms": round(float(surface_build_ms or 0.0), 2),
            "queue_wait_ms": round(float(queue_wait_ms or 0.0), 2),
            "llm_ttft_ms": round(float(llm_ttft_ms or 0.0), 2),
            "llm_decode_ms": round(float(llm_decode_ms or 0.0), 2),
            "tool_exec_ms": round(float(tool_exec_ms or 0.0), 2),
            "delivery_ms": round(float(delivery_ms or 0.0), 2),
            "total_ms": round(float(total_ms or 0.0), 2),
            "prompt_tokens": p_tok,
            "cached_tokens": c_tok,
            "cache_hit_ratio": round(ratio, 4),
            "cache_cliff_reason": str(cache_cliff_reason or ""),
            "completion_tokens": int(completion_tokens or 0),
            "reasoning_tokens": int(reasoning_tokens or 0),
            "parallel_tool_batches": int(parallel_tool_batches or 0),
            "max_batch_tools": int(max_batch_tools or 0),
            "image_count": int(image_count or 0),
            "shadow_mode": bool(shadow_mode),
        }
        if image_cutoff_seq_before or image_cutoff_seq_after or pruned_image_events:
            payload["image_cutoff_seq_before"] = int(image_cutoff_seq_before or 0)
            payload["image_cutoff_seq_after"] = int(image_cutoff_seq_after or 0)
            payload["pruned_image_events"] = int(pruned_image_events or 0)
        if system_prompt_sha8:
            payload["system_prompt_sha8"] = str(system_prompt_sha8)[:16]
        if pinned_facts_sha8:
            payload["pinned_facts_sha8"] = str(pinned_facts_sha8)[:16]
        if round_metrics:
            payload["round_metrics"] = list(round_metrics)
        if extra:
            payload.update(extra)
        sev: TelemetrySeverity = "error" if action_taken == "error" else "info"
        return self.record(
            EVENT_TURN_WATERFALL,
            session_key=session_key,
            trace_id=trace_id,
            severity=sev,
            category="latency",
            duration_ms=float(total_ms or 0.0),
            code=str(action_taken or ""),
            payload=payload,
            ts=ts,
        )

    def record_tool(
        self,
        *,
        session_key: str = "",
        trace_id: str = "",
        round_index: int = 1,
        tool_name: str = "",
        read_only: bool = False,
        is_terminal: bool = False,
        parallel_group_size: int = 1,
        duration_ms: float = 0.0,
        is_error: bool = False,
        error_code: str = "",
        error_detail: str = "",
        output_chars: int = 0,
        spooled: bool = False,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        eff_err_code = str(error_code or "") if is_error else ""
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "trace_id": str(trace_id or ""),
            "round_index": int(round_index or 0),
            "tool_name": str(tool_name or ""),
            "read_only": bool(read_only),
            "is_terminal": bool(is_terminal),
            "parallel_group_size": max(1, int(parallel_group_size or 1)),
            "duration_ms": round(float(duration_ms or 0.0), 2),
            "is_error": bool(is_error),
            "error_code": eff_err_code,
            "output_chars": int(output_chars or 0),
            "spooled": bool(spooled),
        }
        if error_detail:
            payload["error_detail"] = str(error_detail)[:200]
        if extra:
            payload.update(extra)
        return self.record(
            EVENT_TOOL_OUTCOME,
            session_key=session_key,
            trace_id=trace_id,
            severity="error" if is_error else "info",
            category="tool",
            duration_ms=float(duration_ms or 0.0),
            code=eff_err_code or ("tool_error" if is_error else "ok"),
            payload=payload,
            ts=ts,
        )

    def record_delivery(
        self,
        *,
        session_key: str = "",
        trace_id: str = "",
        mode: str = "normal",
        status: str = "sent",
        node_count: int = 0,
        bubble_count: int = 0,
        forward_trigger_reason: str = "",
        fell_back_to_normal: bool = False,
        aborted_pre_bubble0: bool = False,
        duration_ms: float = 0.0,
        error: str | None = None,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "trace_id": str(trace_id or ""),
            "mode": str(mode or "normal"),
            "status": str(status or "sent"),
            "node_count": int(node_count or 0),
            "bubble_count": int(bubble_count or 0),
            "forward_trigger_reason": str(forward_trigger_reason or ""),
            "fell_back_to_normal": bool(fell_back_to_normal),
            "aborted_pre_bubble0": bool(aborted_pre_bubble0),
            "duration_ms": round(float(duration_ms or 0.0), 2),
            "error": str(error)[:300] if error else None,
        }
        if extra:
            payload.update(extra)
        if status == "failed":
            sev: TelemetrySeverity = "error"
        elif fell_back_to_normal or status in ("blocked", "aborted"):
            sev = "warn"
        else:
            sev = "info"
        code = "forward_fallback" if fell_back_to_normal else str(status or "sent")
        return self.record(
            EVENT_DELIVERY_OUTCOME,
            session_key=session_key,
            trace_id=trace_id,
            severity=sev,
            category="delivery",
            duration_ms=float(duration_ms or 0.0),
            code=code,
            payload=payload,
            ts=ts,
        )

    def record_quality_signal(
        self,
        *,
        session_key: str = "",
        trace_id: str = "",
        signal_code: str = "",
        severity: TelemetrySeverity | str = "warn",
        category: QualityCategory | str = "quality",
        summary: str = "",
        details: dict[str, Any] | None = None,
        duration_ms: float = 0.0,
        ts: float | None = None,
    ) -> int | None:
        sev = str(severity or "warn").strip().lower()
        if sev not in ("info", "warn", "error"):
            sev = "warn"
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "trace_id": str(trace_id or ""),
            "signal_code": str(signal_code or ""),
            "severity": sev,
            "category": str(category or "quality"),
            "summary": str(summary or "")[:300],
            "details": dict(details or {}),
        }
        return self.record(
            EVENT_QUALITY_SIGNAL,
            session_key=session_key,
            trace_id=trace_id,
            severity=sev,
            category=str(category or "quality"),
            duration_ms=float(duration_ms or 0.0),
            code=str(signal_code or ""),
            payload=payload,
            ts=ts,
        )

    def record_sleep(
        self,
        *,
        session_key: str = "",
        duration_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        events_processed: int = 0,
        claims_added: int = 0,
        claims_embedded_count: int = 0,
        claims_unmapped_person_id_count: int = 0,
        profiles_updated_count: int = 0,
        max_profile_chars: int = 0,
        profile_truncated_count: int = 0,
        episodes_added: int = 0,
        compacted: bool = False,
        error: str | None = None,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "duration_ms": round(float(duration_ms or 0.0), 2),
            "prompt_tokens": int(prompt_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "events_processed": int(events_processed or 0),
            "claims_added": int(claims_added or 0),
            "claims_embedded_count": int(claims_embedded_count or 0),
            "claims_unmapped_person_id_count": int(claims_unmapped_person_id_count or 0),
            "profiles_updated_count": int(profiles_updated_count or 0),
            "max_profile_chars": int(max_profile_chars or 0),
            "profile_truncated_count": int(profile_truncated_count or 0),
            "episodes_added": int(episodes_added or 0),
            "compacted": bool(compacted),
            "error": str(error)[:300] if error else None,
        }
        if extra:
            payload.update(extra)
        return self.record(
            EVENT_SLEEP_CONSOLIDATION,
            session_key=session_key,
            severity="error" if error else "info",
            category="memory",
            duration_ms=float(duration_ms or 0.0),
            code="sleep_error" if error else ("compacted" if compacted else "consolidated"),
            payload=payload,
            ts=ts,
        )

    def record_llm_call(
        self,
        *,
        session_key: str = "",
        trace_id: str = "",
        round_index: int = 1,
        lane: str = "foreground",
        provider_key: str = "",
        model: str = "",
        queue_wait_ms: float = 0.0,
        ttft_ms: float = 0.0,
        decode_ms: float = 0.0,
        total_ms: float = 0.0,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        finish_reason: str = "",
        retry_count: int = 0,
        error: str | None = None,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        payload: dict[str, Any] = {
            "session_key": str(session_key or ""),
            "trace_id": str(trace_id or ""),
            "round_index": int(round_index or 0),
            "lane": str(lane or "foreground"),
            "provider_key": str(provider_key or ""),
            "model": str(model or ""),
            "queue_wait_ms": round(float(queue_wait_ms or 0.0), 2),
            "ttft_ms": round(float(ttft_ms or 0.0), 2),
            "decode_ms": round(float(decode_ms or 0.0), 2),
            "total_ms": round(float(total_ms or 0.0), 2),
            "prompt_tokens": int(prompt_tokens or 0),
            "cached_tokens": int(cached_tokens or 0),
            "completion_tokens": int(completion_tokens or 0),
            "reasoning_tokens": int(reasoning_tokens or 0),
            "finish_reason": str(finish_reason or ""),
            "retry_count": int(retry_count or 0),
            "error": str(error)[:300] if error else None,
        }
        if extra:
            payload.update(extra)
        return self.record(
            EVENT_LLM_CALL,
            session_key=session_key,
            trace_id=trace_id,
            severity="error" if error else "info",
            category="latency",
            duration_ms=float(total_ms or 0.0),
            code="llm_error" if error else (str(finish_reason or "ok")),
            payload=payload,
            ts=ts,
        )

    def record_onebot_ws(
        self,
        *,
        event_kind: str = "connected",
        reconnect_count: int = 0,
        error: str | None = None,
        ts: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int | None:
        payload: dict[str, Any] = {
            "event_kind": str(event_kind or "connected"),
            "reconnect_count": int(reconnect_count or 0),
            "error": str(error)[:300] if error else None,
        }
        if extra:
            payload.update(extra)
        sev: TelemetrySeverity = (
            "error" if error or event_kind == "reconnect_failed" else ("warn" if event_kind == "closed" else "info")
        )
        return self.record(
            EVENT_ONEBOT_WS,
            severity=sev,
            category="delivery",
            code=str(event_kind or "ws_event"),
            payload=payload,
            ts=ts,
        )

    def emit_turn_quality_signals(
        self,
        trace: Any,
        *,
        waterfall: Mapping[str, Any] | None = None,
        previous_trace: Any | None = None,
        compacted_since_prev: bool = False,
        restarted_since_prev: bool = False,
        delivery: Mapping[str, Any] | None = None,
        ts: float | None = None,
    ) -> list[QualitySignal]:
        """Run automatic turn quality detection and persist all detected signals safely."""
        detected = detect_turn_quality_signals(
            trace,
            waterfall=waterfall,
            previous_trace=previous_trace,
            compacted_since_prev=compacted_since_prev,
            restarted_since_prev=restarted_since_prev,
            delivery=delivery,
        )
        if not self.enabled or not detected:
            return detected
        now_ts = float(time.time() if ts is None else ts)
        batch: list[dict[str, Any]] = []
        for sig in detected:
            batch.append(
                {
                    "ts": now_ts,
                    "event_type": EVENT_QUALITY_SIGNAL,
                    "session_key": sig.session_key,
                    "trace_id": sig.trace_id,
                    "severity": sig.severity,
                    "category": sig.category,
                    "duration_ms": sig.duration_ms,
                    "code": sig.signal_code,
                    "payload": {
                        "session_key": sig.session_key,
                        "trace_id": sig.trace_id,
                        "signal_code": sig.signal_code,
                        "severity": sig.severity,
                        "category": sig.category,
                        "summary": sig.summary,
                        "details": sig.details,
                    },
                }
            )
        try:
            self.db.insert_telemetry_events_batch(batch)
            self._after_write(len(batch))
        except Exception as exc:
            self._record_failure("emit_turn_quality_signals", exc)
        return detected

    def check_and_record_user_correction(
        self,
        *,
        session_key: str,
        text: str,
        sender_role: str = "human",
        preceding_trace_id: str = "",
        msg_id: str = "",
        seconds_since_bot_reply: float | None = None,
        mentions_bot: bool = False,
        replies_to_bot: bool = False,
        is_private: bool = False,
        ts: float | None = None,
    ) -> UserCorrectionMatch | None:
        """Detect an implicit user correction on a newly arrived message and emit a quality signal."""
        match = detect_user_correction_hint(
            text,
            sender_role=sender_role,
            seconds_since_bot_reply=seconds_since_bot_reply,
            mentions_bot=mentions_bot,
            replies_to_bot=replies_to_bot,
            is_private=is_private,
        )
        if match is None:
            return None
        self.record_quality_signal(
            session_key=session_key,
            trace_id=preceding_trace_id,
            signal_code="user_correction_hint",
            severity="warn",
            category="quality",
            summary=f"Implicit user correction detected ({match.reason_tag}): {match.excerpt[:80]}",
            details={
                "reason_tag": match.reason_tag,
                "matched_text": match.matched_text,
                "confidence": match.confidence,
                "excerpt": match.excerpt,
                "msg_id": str(msg_id or ""),
                "sender_role": sender_role,
                "seconds_since_bot_reply": (
                    round(float(seconds_since_bot_reply), 2)
                    if seconds_since_bot_reply is not None
                    else None
                ),
            },
            ts=ts,
        )
        return match

    # ------------------------------------------------------------------
    # Fast SQL Aggregations & Query Helpers
    # ------------------------------------------------------------------

    def list_events(
        self,
        *,
        event_type: str | None = None,
        session_key: str | None = None,
        trace_id: str | None = None,
        severity: str | None = None,
        category: str | None = None,
        code: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        limit: int = 200,
        ascending: bool = False,
    ) -> list[dict[str, Any]]:
        try:
            return self.db.list_telemetry_events(
                event_type=event_type,
                session_key=session_key,
                trace_id=trace_id,
                severity=severity,
                category=category,
                code=code,
                since_ts=since_ts,
                until_ts=until_ts,
                limit=limit,
                ascending=ascending,
            )
        except Exception as exc:
            self._record_failure("list_events", exc)
            return []

    def get_event_counts(
        self,
        *,
        since_ts: float | None = None,
        session_key: str | None = None,
    ) -> dict[str, int]:
        try:
            return self.db.get_telemetry_counts(since_ts=since_ts, session_key=session_key)
        except Exception as exc:
            self._record_failure("get_event_counts", exc)
            return {}

    def get_gate_funnel(
        self,
        *,
        since_ts: float | None = None,
        session_key: str | None = None,
    ) -> dict[str, Any]:
        """Aggregate gate.decision and unapproved ingress drops into a funnel summary."""
        events = self.list_events(
            event_type=EVENT_GATE_DECISION,
            session_key=session_key,
            since_ts=since_ts,
            limit=50_000,
        )
        ingress_events = self.list_events(
            event_type=EVENT_INGRESS_DECODED,
            session_key=session_key,
            since_ts=since_ts,
            limit=50_000,
        )
        by_action: dict[str, int] = {}
        by_reason: dict[str, int] = {}
        for ev in events:
            p = ev["payload"]
            act = str(p.get("action") or "unknown")
            rsn = str(p.get("reason") or ev["code"] or act)
            by_action[act] = by_action.get(act, 0) + 1
            by_reason[rsn] = by_reason.get(rsn, 0) + 1

        unapproved_drops = 0
        for ev in ingress_events:
            if ev["payload"].get("allowed") is False or ev["code"] == "unapproved_drop":
                unapproved_drops += 1
        if unapproved_drops:
            by_reason["unapproved_drop"] = by_reason.get("unapproved_drop", 0) + unapproved_drops

        return {
            "total_decisions": len(events) + unapproved_drops,
            "by_action": by_action,
            "by_reason": by_reason,
            "wake": by_action.get("wake", 0),
            "passive_buffer": by_action.get("passive_buffer", 0),
            "ignore": by_action.get("ignore", 0),
            "unapproved_drop": unapproved_drops,
            "preempt_skipped": by_reason.get("preempt_skipped", 0),
        }

    def get_signal_counts(
        self,
        *,
        since_ts: float | None = None,
        session_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """Group quality.signal counts by (severity, code, category) directly in SQL."""
        clauses = ["event_type = ?"]
        params: list[Any] = [EVENT_QUALITY_SIGNAL]
        if since_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(since_ts))
        if session_key:
            clauses.append("session_key = ?")
            params.append(str(session_key))
        where_sql = f"WHERE {' AND '.join(clauses)}"
        try:
            rows = self.db.connect().execute(
                f"""
                SELECT severity, code, category, COUNT(*) AS cnt, MAX(ts) AS last_ts
                FROM telemetry_events
                {where_sql}
                GROUP BY severity, code, category
                ORDER BY
                    CASE severity WHEN 'error' THEN 0 WHEN 'warn' THEN 1 ELSE 2 END ASC,
                    cnt DESC,
                    code ASC
                """,
                tuple(params),
            ).fetchall()
            return [
                {
                    "severity": str(r["severity"]),
                    "code": str(r["code"]),
                    "category": str(r["category"]),
                    "count": int(r["cnt"]),
                    "last_ts": float(r["last_ts"] or 0.0),
                }
                for r in rows
            ]
        except Exception as exc:
            self._record_failure("get_signal_counts", exc)
            return []

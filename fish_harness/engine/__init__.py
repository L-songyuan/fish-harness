"""Unified Codex/DeepSeek-Harness agent engine: Surface, AgentLoop, SQ/EQ Actor, SleepTime."""

from __future__ import annotations

from fish_harness.engine.loop import (
    AgentLoop,
    InMemoryEventStore,
    TraceBus,
    TurnOutcome,
)
from fish_harness.engine.sleep_time import (
    ConsolidationPayload,
    SleepTimeDaemon,
)
from fish_harness.engine.sq_eq import (
    ForwardSenderFn,
    OutboundDeliveryWorker,
    SessionActor,
    SessionManager,
    contains_code_block_or_table,
    detect_forward_trigger_reason,
    evaluate_pre_gate,
    should_deliver_as_forward,
)
from fish_harness.engine.surface import (
    CompactionManager,
    SurfaceBuilder,
    build_frozen_system_prompt,
    estimate_messages_tokens,
    estimate_text_tokens,
    format_pinned_memory_block,
    pinned_facts_sha8,
    validate_and_repair_surface_messages,
)

__all__ = [
    "AgentLoop",
    "CompactionManager",
    "ConsolidationPayload",
    "ForwardSenderFn",
    "InMemoryEventStore",
    "OutboundDeliveryWorker",
    "SessionActor",
    "SessionManager",
    "SleepTimeDaemon",
    "SurfaceBuilder",
    "TraceBus",
    "TurnOutcome",
    "build_frozen_system_prompt",
    "contains_code_block_or_table",
    "detect_forward_trigger_reason",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "evaluate_pre_gate",
    "format_pinned_memory_block",
    "pinned_facts_sha8",
    "should_deliver_as_forward",
    "validate_and_repair_surface_messages",
]

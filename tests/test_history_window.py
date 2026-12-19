"""Performance paths must preserve the exact active conversation and progress cursor."""

import asyncio

from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop, _collect_recent_media_attachments, _collect_recent_msg_ids
from fish_harness.engine.sleep_time import SleepTimeDaemon
from fish_harness.engine.surface import SurfaceBuilder
from fish_harness.store.db import HarnessDB
from fish_harness.store.events import SessionEventStore
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import (
    InboundEvent,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    MediaAttachment,
    SessionEvent,
    SessionKey,
    ToolExecutionResult,
)

SK = SessionKey.parse("group:300001")


def inbound(i, sk=SK, **kw):
    return InboundEvent(
        event_id=str(i),
        msg_id=str(i),
        text=f"question {i}",
        session_key=sk,
        sender_id="500001",
        timestamp=100 + i,
        **kw,
    )


def add(store, item):
    return store.append(
        SessionEvent(
            session_key=item.session_key,
            kind="inbound_batch",
            timestamp=item.timestamp,
            payload={"events": [item.model_dump()]},
        )
    )


def test_indexed_range_skip_preserves_holes_raw_tail_and_foreign_session(tmp_path):
    builder = SurfaceBuilder(HarnessConfig(data_dir=tmp_path))
    with HarnessDB(tmp_path / "range.db") as db:
        store = SessionEventStore(db)
        for n in range(120):
            sk = SessionKey.parse("group:300002") if n == 5 else SK
            add(store, inbound(n, sk, attachments=[MediaAttachment(kind="image", media_id=f"img{n}")]))
        for lo, hi in [(1, 5), (6, 6), (7, 60), (70, 95)]:
            store.apply_compaction(SK, start_seq=lo, end_seq=hi, summary_text=f"summary{lo}")
        spans = store.list_compactions(SK)
        raw = store.list_events(SK)
        fast = store.list_turn_events(SK, spans)
        assert len(fast) < len(raw) / 2
        assert builder.build(raw, compactions=spans) == builder.build(fast, compactions=spans)
        assert _collect_recent_msg_ids(raw) == _collect_recent_msg_ids(fast)
        assert _collect_recent_media_attachments(raw) == _collect_recent_media_attachments(fast)
        assert store.list_events(SK) == raw


async def test_multi_round_reads_store_once_and_reuses_committed_tool_pairs(tmp_path, monkeypatch):
    class Provider:
        def __init__(self):
            self.calls = []

        async def chat(self, messages, **kwargs):
            self.calls.append(messages)
            n = len(self.calls)
            return LLMResponse(
                tool_calls=[LLMToolCall(id=f"c{n}", name="stay_silent" if n == 3 else "lookup", arguments="{}")]
            )

    with HarnessDB(tmp_path / "rounds.db") as db:
        cfg = HarnessConfig(data_dir=tmp_path)
        reg = ToolRegistry()
        register_action_tools(reg, config=cfg)
        reg.register(
            LLMToolSpec(name="lookup", description="test", parameters={}, read_only=True),
            lambda *_: ToolExecutionResult(name="lookup", tool_call_id="", output="ok"),
        )
        store = SessionEventStore(db)
        calls = []
        orig = store.list_events

        def count(sk):
            calls.append(sk)
            return orig(sk)

        monkeypatch.setattr(store, "list_events", count)
        provider = Provider()
        loop = AgentLoop(cfg, provider, reg.freeze(), store)
        out = await loop.run_turn(SK, [inbound(1)])
        assert out.trace.llm_calls == 3 and calls == [SK]
        assert [m.role for m in provider.calls[-1]] == ["system", "user", "assistant", "tool", "assistant", "tool"]
        assert provider.calls[0] == provider.calls[2][:2]
        assert [m.tool_call_id for m in provider.calls[-1] if m.role == "tool"] == ["c1", "c2"]


async def test_quiet_sessions_are_not_reprojected_and_overlapping_sweeps_are_serial(tmp_path, monkeypatch):
    prompts = []

    class Provider:
        async def chat(self, messages, **kwargs):
            prompts.append(messages)
            await asyncio.sleep(0)
            return LLMResponse(content='{"episode_summary":"一段对话"}')

    with HarnessDB(tmp_path / "quiet.db") as db:
        store = SessionEventStore(db)
        cfg = HarnessConfig(data_dir=tmp_path)
        add(store, inbound(1))
        daemon = SleepTimeDaemon(cfg, Provider(), store, session_activity_provider=lambda: {SK.canonical: 0})
        await asyncio.gather(daemon.run_idle_sweep(), daemon.consolidate_session(SK))
        assert len(prompts) == 1

        def reject(*_):
            raise AssertionError("unchanged chat should not be loaded")

        with monkeypatch.context() as patch:
            patch.setattr(store, "list_events", reject)
            await daemon.run_idle_sweep()
            assert not daemon.status().get("last_error")
        add(store, inbound(2))
        await daemon.run_idle_sweep()
        assert len(prompts) == 2 and "question 2" in prompts[-1][-1].content

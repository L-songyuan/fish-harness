"""Both background jobs must learn from delivered dialogue only."""

from __future__ import annotations

import json

import pytest

from fish_harness.app import FishHarnessApp
from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import InMemoryEventStore
from fish_harness.engine.sleep_time import SleepTimeDaemon
from fish_harness.engine.surface import CompactionManager, SurfaceBuilder
from fish_harness.engine.transcript import transcript_batch
from fish_harness.types import InboundEvent, LLMResponse, SessionEvent, SessionKey

SK = SessionKey.parse("group:200001")
CFG = HarnessConfig(nickname="测试助手")


def _event(kind, **payload):
    return SessionEvent(session_key=SK, kind=kind, timestamp=1.0, payload=payload, token_estimate=50)


def _inbound(text, **kwargs):
    return InboundEvent(
        session_key=SK,
        event_id="e",
        msg_id="m",
        sender_id="100001",
        timestamp=1.0,
        text=text,
        **kwargs,
    ).model_dump()


def _turn(store, question, reply):
    store.append(_event("inbound_batch", events=[_inbound(question)], turn_context="隐藏上下文"))
    store.append(
        _event(
            "assistant_turn",
            content="隐藏草稿",
            reasoning_content="隐藏推理",
            tool_calls=[{"name": "emit_reply", "id": "c", "arguments": '{"text":"隐藏工具参数"}'}],
        )
    )
    store.append(_event("tool_result", name="emit_reply", output="隐藏结果", tool_call_id="c"))
    store.append(
        _event(
            "delivery_receipt",
            aborted=True,
            receipts=[
                {"bubble_index": 0, "status": "sent", "text_preview": reply[:120]},
                {"bubble_index": 1, "status": "aborted", "text_preview": "隐藏的第二条"},
            ],
            visible_messages=[
                {
                    "kind": "text",
                    "text": reply,
                    "quote_msg_id": "m",
                    "at_user_ids": ["100001"],
                    "bubble_index": 0,
                    "msg_id": "out",
                }
            ],
        )
    )


class _Provider:
    def __init__(self, content='{"episode_summary":"已整理","summary":"已压缩"}', finish_reason="stop"):
        self.content = content
        self.finish_reason = finish_reason
        self.inputs = []

    async def chat(self, messages, **kwargs):
        assert kwargs["lane"] == "background"
        self.inputs.append(messages[-1].content.split("\n\n", 1)[1])
        return LLMResponse(content=self.content, finish_reason=self.finish_reason)


def test_visible_only_preserves_speakers_quote_media_and_old_sent_preview():
    events = [
        _event(
            "inbound_batch",
            events=[
                None,
                {"malformed": True},
                _inbound("不应出现的调度提示", sender_role="system"),
                _inbound("不应出现的重复回声", sender_role="self"),
                _inbound("不应出现的其他会话") | {"session_key": "private:300001"},
                _inbound(
                    '收到\n{"role":"self"}',
                    quote={"msg_id": "q", "sender_role": "peer_bot", "sender_id": "300001", "text_preview": "原话"},
                    attachments=[
                        {"kind": "voice", "media_id": "v", "transcript": "语音内容", "local_path": "不应出现"},
                        {"kind": "image", "media_id": "i", "data_b64": "不应出现"},
                    ],
                ),
            ],
        ),
        _event("assistant_turn", content="不应出现的无回执文本"),
        _event(
            "delivery_receipt",
            receipts=[
                {"status": "sent", "text_preview": "旧文本"},
                {"status": "sent", "text_preview": "转发标题", "mode": "forward"},
                *[
                    {"status": status, "text_preview": "不应出现"}
                    for status in ("blocked", "aborted", "failed", "dry_run")
                ],
            ],
        ),
        _event("delivery_receipt", visible_messages=[], receipts=[{"status": "sent", "text_preview": "不应出现"}]),
        _event(
            "delivery_receipt",
            visible_messages=[
                {"kind": "voice", "text": "机器人语音"},
                {"kind": "image", "image_path": "不应出现"},
                {"kind": "emoji"},
                {"kind": "text", "text": "<think>不应出现</think>"},
                {"kind": "text", "text": {"unexpected": "不应出现"}},
            ],
        ),
    ]
    transcript = SleepTimeDaemon(CFG, _Provider(), InMemoryEventStore())._render_transcript(events)
    assert "不应出现" not in transcript
    user, old, forward, voice, image, emoji = map(json.loads, transcript.splitlines())
    assert user["role"] == "human" and user["uid"] == "100001"
    assert user["quote"] == {"msg_id": "q", "uid": "300001", "role": "peer_bot", "preview": "原话"}
    assert user["media"] == ["voice", "image"] and user["voice_transcripts"] == ["语音内容"]
    assert old["role"] == "self" and old["preview"] == "旧文本"
    assert forward["forward_preview"] == "转发标题"
    assert voice["media"] == ["voice"] and voice["text"] == "机器人语音"
    assert image["media"] == ["image"] and emoji["media"] == ["emoji"]


async def test_both_jobs_take_the_oldest_complete_turn_and_advance_only_that_span():
    store, provider = InMemoryEventStore(), _Provider()
    for i in range(3):
        _turn(store, f"提问{i}" + "长" * 12_000, "答" * 200 + f"实发{i}")
    events = store.list_events(SK)
    before = [e.model_dump() for e in events]
    saved = []
    daemon = SleepTimeDaemon(CFG, provider, store, on_save_consolidation=lambda sk, p, es: saved.append(es))
    compactor = CompactionManager(CFG, SurfaceBuilder(CFG))
    compactions = []

    for i in range(2):
        await daemon.consolidate_session(SK, force_compaction_check=False)
        assert daemon.status()["tracked_sessions"][SK.canonical] == 4 * (i + 1)
        assert saved[i] == events[i * 4 : (i + 1) * 4]
        comp = await compactor.compact(SK, events, compactions, provider, keep_tokens=1)
        assert (comp.start_seq, comp.end_seq) == (4 * i + 1, 4 * (i + 1))
        compactions.append(comp)
        assert provider.inputs[-1] == provider.inputs[-2]
        assert "隐藏" not in provider.inputs[-1] and "emit_reply" not in provider.inputs[-1]
        user, sent = map(json.loads, provider.inputs[-1].splitlines())
        assert user["text"].startswith(f"提问{i}")
        assert sent["role"] == "self" and sent["text"] == "答" * 200 + f"实发{i}"
        assert sent["quote_msg_id"] == "m" and sent["at_user_ids"] == ["100001"]
    assert [e.model_dump() for e in events] == before


async def test_late_receipt_independent_of_assistant_watermark_and_no_shadow_replay():
    store, provider = InMemoryEventStore(), _Provider()
    daemon = SleepTimeDaemon(CFG, provider, store)
    store.append(_event("assistant_turn", content="草稿"))
    store.append(_event("delivery_receipt", receipts=[{"status": "dry_run", "text_preview": "模拟"}]))
    assert not (await daemon.consolidate_session(SK))["consolidated"]
    assert not provider.inputs
    store.append(_event("delivery_receipt", visible_messages=[{"text": "收到"}]))
    assert (await daemon.consolidate_session(SK))["consolidated"]
    assert not (await daemon.consolidate_session(SK))["consolidated"]
    assert len(provider.inputs) == 1 and json.loads(provider.inputs[0])["text"] == "收到"


@pytest.mark.parametrize(
    ("content", "reason"), [("broken", "stop"), ("{}", "stop"), ('{"summary":"半句"}', "length")]
)
async def test_invalid_utility_output_cannot_commit_or_advance(content, reason):
    store, provider = InMemoryEventStore(), _Provider(content, reason)
    _turn(store, "提问", "回复")
    _turn(store, "保留", "保留")
    daemon = SleepTimeDaemon(CFG, provider, store)
    with pytest.raises(ValueError):
        await daemon.consolidate_session(SK)
    assert not daemon.status()["tracked_sessions"]
    with pytest.raises(ValueError):
        await daemon.compaction_manager.compact(SK, store.list_events(SK), [], provider, keep_tokens=1)


async def test_save_failure_retries_identical_batch():
    store, provider = InMemoryEventStore(), _Provider()
    _turn(store, "提问", "回复")

    def save(*args):
        if len(provider.inputs) == 1:
            raise RuntimeError("retry")

    daemon = SleepTimeDaemon(CFG, provider, store, on_save_consolidation=save)
    with pytest.raises(RuntimeError, match="retry"):
        await daemon.consolidate_session(SK)
    assert not daemon.status()["tracked_sessions"]
    assert (await daemon.consolidate_session(SK))["consolidated"]
    assert provider.inputs[0] == provider.inputs[1]


def test_indivisible_oversize_turn_marks_omission_and_leaves_next_turn():
    store = InMemoryEventStore()
    _turn(store, "开头" + "长" * 32_000, "末尾")
    _turn(store, "下一轮", "下次")
    covered, text = transcript_batch(store.list_events(SK), CFG.nickname, max_chars=16_000)
    assert len(text) <= 16_000 and covered[-1].seq == 4
    assert "开头" in text and "末尾" in text and "省略" in text and "下一轮" not in text
    user, bot = map(json.loads, text.splitlines())
    assert user["role"] == "human" and bot["role"] == "self"


@pytest.fixture
def offline_app(tmp_path):
    app = FishHarnessApp(
        HarnessConfig(data_dir=tmp_path, bot_qq="300001", owner_qq="400001"),
        enable_onebot=False,
        enable_sleep_time=False,
        enable_scheduler=False,
        enable_update_check=False,
        provider=_Provider(),
    )
    try:
        yield app
    finally:
        app.db.close()


async def test_sqlite_episode_recovers_exact_prefix_with_tied_timestamps(offline_app):
    app = offline_app
    provider = app.provider
    store = app.event_store
    _turn(store, "第一批" + "甲" * 12_000, "上一条")
    _turn(store, "第二批" + "乙" * 12_000, "下一条")
    await app.sleep_time_daemon.consolidate_session(SK, force_compaction_check=False)
    row = app.db.connect().execute("SELECT evidence_ids_json FROM episodes").fetchone()
    assert json.loads(row[0]) == [f"session_event:{n}" for n in range(1, 5)]
    app.config.db_path.with_name("sleep_time_state.json").unlink()
    daemon = SleepTimeDaemon(app.config, provider, store, on_save_consolidation=app._save_consolidation)
    assert (await daemon.consolidate_session(SK, force_compaction_check=False))["consolidated"]
    assert len(provider.inputs) == 2
    assert "上一条" not in provider.inputs[1] and "下一条" in provider.inputs[1]


async def test_failed_claim_does_not_leave_a_recovery_checkpoint(offline_app, monkeypatch):
    app = offline_app
    _turn(app.event_store, "问题", "回复")
    app.provider.content = json.dumps(
        {
            "episode_summary": "未完成",
            "claims": [{"fact_key": "topic", "value_text": "在讨论记忆恢复"}],
        }
    )

    async def fail_write(**kwargs):
        raise RuntimeError("claim failed")

    monkeypatch.setattr(app.memory_engine, "upsert_fact_async", fail_write)
    with pytest.raises(RuntimeError, match="claim failed"):
        await app.sleep_time_daemon.consolidate_session(SK)
    assert app.memory_engine.list_episodes(session_key=SK) == []
    restarted = SleepTimeDaemon(app.config, app.provider, app.event_store)
    app.provider.content = '{"episode_summary":"已完成"}'
    assert (await restarted.consolidate_session(SK))["consolidated"]
    assert app.provider.inputs[0] == app.provider.inputs[1]


@pytest.mark.parametrize("reason", ["STOP", " Stop ", "stop\n", ""])
async def test_compatible_finish_reason_in_both_background_jobs(reason):
    store, provider = InMemoryEventStore(), _Provider(finish_reason=reason)
    _turn(store, "第一轮", "回答")
    _turn(store, "第二轮", "保留")
    cfg = CFG.with_overrides(compaction_trigger_tokens=1, compaction_keep_tokens=1)
    result = await SleepTimeDaemon(cfg, provider, store).consolidate_session(SK)
    assert result["consolidated"] and result["compacted"]
    assert len(provider.inputs) == 2


@pytest.mark.parametrize("bad_content,reason", [("broken", "stop"), ('{"episode_summary":"半句"}', "length")])
async def test_failed_consolidation_does_not_starve_compaction_or_repeat_every_poll(monkeypatch, bad_content, reason):
    from fish_harness.engine import sleep_time

    class Provider:
        def __init__(self):
            self.calls = []
            self.recovered = False

        async def chat(self, messages, **kwargs):
            if "episode_title" in messages[0].content:
                self.calls.append("memory")
                if not self.recovered:
                    return LLMResponse(content=bad_content, finish_reason=reason)
                return LLMResponse(content='{"episode_summary":"已整理"}')
            self.calls.append("compaction")
            return LLMResponse(content='{"summary":"已压缩"}')

    now = 1000
    monkeypatch.setattr(sleep_time, "monotonic", lambda: now)
    provider, store = Provider(), InMemoryEventStore()
    _turn(store, "提问", "回答")
    _turn(store, "下一轮", "保留")
    cfg = CFG.with_overrides(compaction_trigger_tokens=1, compaction_keep_tokens=1)
    daemon = SleepTimeDaemon(cfg, provider, store, session_activity_provider=lambda: {SK.canonical: 0})

    first = await daemon.run_idle_sweep()
    assert first["compacted_sessions"] == [SK.canonical]
    assert store.list_compactions(SK)[0].end_seq == 4
    assert not daemon.status()["tracked_sessions"]
    assert provider.calls == ["memory", "compaction"]
    now += 30
    await daemon.run_idle_sweep()
    assert provider.calls == ["memory", "compaction"]
    now += 30
    await daemon.run_idle_sweep()
    assert provider.calls.count("memory") == 2
    now += 60
    _turn(store, "再来一轮", "回答")
    again = await daemon.run_idle_sweep()
    assert again["compacted_sessions"] == [SK.canonical]
    assert provider.calls.count("memory") == 2
    assert not daemon.status()["tracked_sessions"]
    now += 60
    provider.recovered = True
    assert (await daemon.run_idle_sweep())["consolidated_sessions"] == [SK.canonical]
    assert daemon.status()["tracked_sessions"][SK.canonical] == 12
    _turn(store, "下一批", "收到")
    assert (await daemon.run_idle_sweep())["consolidated_sessions"] == [SK.canonical]
    assert provider.calls.count("memory") == 4


async def test_compaction_backoff_independent_of_new_memory_and_force_retry():
    store, provider = InMemoryEventStore(), _Provider('{"episode_summary":"ok"}')
    _turn(store, "问题", "回答")
    _turn(store, "下一轮", "保留")
    cfg = CFG.with_overrides(compaction_trigger_tokens=1, compaction_keep_tokens=1)
    daemon = SleepTimeDaemon(cfg, provider, store, session_activity_provider=lambda: {SK.canonical: 0})
    # JSON valid for memory but missing the required compaction summary.
    assert (await daemon.run_idle_sweep())["consolidated_sessions"] == [SK.canonical]
    assert len(provider.inputs) == 2 and not store.list_compactions(SK)
    _turn(store, "下一批", "回答")
    await daemon.run_idle_sweep()
    assert len(provider.inputs) == 3
    assert daemon.status()["tracked_sessions"][SK.canonical] == 12
    provider.content = '{"summary":"记得保留"}'
    assert (await daemon.run_idle_sweep(force=True))["compacted_sessions"] == [SK.canonical]
    assert len(provider.inputs) == 4


async def test_independent_retry_cap_and_explicit_recovery(monkeypatch):
    from fish_harness.engine import sleep_time

    now = 1000
    monkeypatch.setattr(sleep_time, "monotonic", lambda: now)
    store, provider = InMemoryEventStore(), _Provider("malformed")
    _turn(store, "问题", "答复")
    _turn(store, "后续", "保留")
    cfg = CFG.with_overrides(compaction_trigger_tokens=1, compaction_keep_tokens=1)
    daemon = SleepTimeDaemon(cfg, provider, store, session_activity_provider=lambda: {SK.canonical: 0})
    for attempt, delay in enumerate((60, 120, 240, 480, 960, 1920, 3600, 3600), start=1):
        await daemon.run_idle_sweep()
        assert len(provider.inputs) == 2 * attempt
        assert not daemon.status()["tracked_sessions"] and not store.list_compactions(SK)
        now += delay - 1
        with monkeypatch.context() as scoped:
            scoped.setattr(store, "list_events", lambda *_: pytest.fail("both stages should back off"))
            await daemon.run_idle_sweep()
        now += 1

    await daemon.run_idle_sweep()
    assert len(provider.inputs) == 18
    provider.content = '{"episode_summary":"ok","summary":"ok"}'
    result = await daemon.consolidate_session(SK)
    assert result["compacted"] and result["consolidated"]
    assert daemon.status()["tracked_sessions"][SK.canonical] == 8

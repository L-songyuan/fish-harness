"""Real session actors, synthetic senders. No model endpoint or QQ connection."""

import asyncio
import json
import time

import pytest

from fish_harness.app import FishHarnessApp
from fish_harness.config import HarnessConfig
from fish_harness.engine.loop import AgentLoop
from fish_harness.engine.recall import RecallIndex
from fish_harness.engine.sleep_time import SleepTimeDaemon
from fish_harness.engine.sq_eq import OutboundDeliveryWorker, SessionActor, evaluate_pre_gate
from fish_harness.engine.transcript import transcript_batch
from fish_harness.store.events import validate_tool_pairing
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import (
    DeliveryReceipt,
    InboundEvent,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    QuoteInfo,
    SessionKey,
    ToolExecutionResult,
)

GROUP = SessionKey.parse("group:300001")
A, B, BOT = "500001", "500002", "100001"


def msg(mid, text, uid=A, **kwargs):
    return InboundEvent(
        event_id=mid, msg_id=mid, session_key=GROUP, timestamp=time.time(), text=text, sender_id=uid, **kwargs
    )


def action(name="stay_silent", **args):
    return LLMResponse(
        tool_calls=[LLMToolCall(id="call_1", name=name, arguments=json.dumps(args, ensure_ascii=False))]
    )


class Provider:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.inputs = []

    async def chat(self, messages, **kwargs):
        self.inputs.append(messages)
        reply = next(self.outputs)
        return await reply(kwargs) if callable(reply) else reply


def make_actor(tmp_path, provider, *, store=None, registry=None, on_send=None):
    cfg = HarnessConfig(
        data_dir=tmp_path,
        outbound_enabled=True,
        debounce_group_seconds=0,
        debounce_at_bot_seconds=0,
        bubble_delay_min_s=0,
        bubble_delay_max_s=0,
    )
    reg = registry or ToolRegistry()
    register_action_tools(reg, config=cfg)
    loop = AgentLoop(cfg, provider, reg.freeze(), event_store=store)
    sent = []

    async def send(sk, bubble, live):
        sent.append(bubble.text)
        if on_send:
            on_send()
        return DeliveryReceipt(status="sent", bubble_index=0, msg_id=str(800000 + len(sent)))

    return SessionActor(GROUP, cfg, loop, OutboundDeliveryWorker(cfg, sender=send)), sent


def test_other_members_rendered_name_is_not_a_direct_call():
    cfg = HarnessConfig(alias_names=["鱼"], group_talk_value=0)
    at = {"type": "at", "data": {"qq": B}}
    for segment in [at, {"type": "json", "data": {"data": "鱼"}}]:
        assert (
            evaluate_pre_gate(msg("1", "@鱼", raw_segments=[segment], mentioned_ids=[B]), cfg).action
            == "passive_buffer"
        )
    for segment in [
        {"type": "markdown", "data": {"content": "鱼，你觉得呢"}},
        {"type": "text", "data": {"text": "鱼，在吗"}},
    ]:
        assert (
            evaluate_pre_gate(
                msg("1", "@小乙 鱼，你觉得呢", raw_segments=[at, segment], mentioned_ids=[B]), cfg
            ).reason
            == "name_mentioned"
        )


async def test_onebot_recall_during_debounce_survives_restart_and_no_extra_call(tmp_path):
    cfg = HarnessConfig(data_dir=tmp_path, debounce_at_bot_seconds=1)
    raw = {
        "post_type": "message",
        "message_type": "group",
        "self_id": 100001,
        "group_id": 300001,
        "user_id": 500001,
        "message_id": -11,
        "message": [{"type": "at", "data": {"qq": BOT}}, {"type": "text", "data": {"text": "已撤回问题"}}],
    }
    notice = {**raw, "post_type": "notice", "notice_type": "group_recall", "operator_id": 500002}
    for first in (True, False):
        provider = Provider()
        app = FishHarnessApp(
            cfg, enable_sleep_time=False, enable_scheduler=False, enable_update_check=False, provider=provider
        )
        try:
            gateway = app.onebot_gateway
            await gateway._handle_raw_payload(raw)
            if first:
                await gateway._handle_raw_payload(notice)
                await gateway._handle_raw_payload(notice)
            actor = app.session_manager.get_actor(GROUP)
            await actor.wait_idle(timeout=0.5)
            assert not provider.inputs
            assert len(app.event_store.recall_marks(GROUP)) == 1
            assert "已撤回问题" not in str(app.event_store.list_events(GROUP))
        finally:
            await app.stop()


async def test_recall_restarts_only_survivors_and_removes_nested_quote(tmp_path):
    async def recall(kwargs):
        actor.recall("m1", A)
        assert kwargs["cancel_event"].is_set()
        return action("emit_reply", bubbles=["不应发送"])

    bot = Provider(recall, action("emit_reply", bubbles=["保留下来的回答"]))
    actor, sent = make_actor(tmp_path, bot)
    try:
        actor.enqueue(msg("m1", "被撤回的原文", mentions_bot=True))
        actor.enqueue(
            msg("m2", "保留这个问题", B, quote=QuoteInfo(msg_id="m1", sender_id=A, text_preview="被撤回的原文"))
        )
        await actor.wait_idle(timeout=2)
        assert sent == ["保留下来的回答"] and len(bot.inputs) == 2
        assert "被撤回的原文" not in str(bot.inputs[1])
        assert "保留这个问题" in str(bot.inputs[1])
        turns = [e for e in actor.agent_loop.event_store.list_events(GROUP) if e.kind == "inbound_batch"]
        assert len(turns) == 1
        assert [m["msg_id"] for m in turns[0].payload["events"]] == ["m2"]
        assert turns[0].payload["turn_context"].find("trigger: ambient_human_group") >= 0
    finally:
        await actor.close()


async def test_prior_turn_recalled_while_model_is_quoting_it(tmp_path):
    async def recall(kwargs):
        actor.recall("m1", A)
        assert kwargs["cancel_event"].is_set()
        return action("emit_reply", bubbles=[{"text": "旧话题红狐狸", "quote_msg_id": "m1"}])

    provider = Provider(action(revisit_msg_id="m1"), recall, action())
    actor, sent = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("m1", "旧话题红狐狸"))
        await actor.wait_idle(timeout=2)
        actor.enqueue(msg("m2", "刚才说了什么", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert len(provider.inputs) == 3 and not sent
        assert "旧话题红狐狸" in str(provider.inputs[1]) and "旧话题红狐狸" not in str(provider.inputs[2])
        store = actor.agent_loop.event_store
        index = RecallIndex(store.recall_marks(GROUP))
        assert not index.filter_notes(store.recent_notes(GROUP))
        assert "旧话题红狐狸" in str(store.list_events(GROUP))  # immutable local audit log
        assert validate_tool_pairing(index.project(store.list_events(GROUP))) == (True, [])
    finally:
        await actor.close()


async def test_recall_after_write_stops_next_action_without_replaying_write(tmp_path):
    reg = ToolRegistry()
    writes = []

    async def write(args, ctx):
        actor.recall("1", A)
        await asyncio.sleep(0)
        writes.append(ctx.turn_id)
        return ToolExecutionResult(name="save", tool_call_id="", output="ok")

    reg.register(LLMToolSpec(name="save", description="fixture", parameters={}, read_only=False), write)
    step = action("save")
    step.tool_calls.append(LLMToolCall(id="other", name="save", arguments="{}"))
    provider = Provider(step, action())
    actor, sent = make_actor(tmp_path, provider, registry=reg)
    try:
        actor.enqueue(msg("1", "临时提议"))
        await actor.wait_idle(timeout=2)
        actor.enqueue(msg("2", "现在继续", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert len(writes) == 1 and not sent
        assert len(provider.inputs) == 2 and "临时提议" not in str(provider.inputs[-1])
    finally:
        await actor.close()


async def test_recall_between_bubbles_stops_delivery_and_removes_source_from_sleep(tmp_path):
    bot = Provider(
        action("emit_reply", bubbles=["已交付", "未交付"]), LLMResponse(content='{"episode_summary":"ok"}')
    )
    actor, sent = make_actor(tmp_path, bot, on_send=lambda: actor.recall("1", A))
    try:
        actor.enqueue(msg("1", "撤回内容"))
        await actor.wait_idle(timeout=2)
        assert sent == ["已交付"]
        trace = actor.agent_loop.trace_bus.recent_traces()[0]
        assert [r["status"] for r in trace.bubbles_delivered] == ["sent", "aborted"]
        store = actor.agent_loop.event_store
        await SleepTimeDaemon(actor.config, bot, store).consolidate_session(GROUP, force_compaction_check=False)
        text = bot.inputs[-1][-1].content
        assert "已交付" in text and "未交付" not in text and "撤回内容" not in text
    finally:
        await actor.close()


async def test_recalled_self_reply_drops_tool_arguments_and_disarms_question(tmp_path):
    bot = Provider(action("emit_reply", bubbles=["北极站吗？"], remember_keyword="北极站"), action())
    actor, sent = make_actor(tmp_path, bot)
    try:
        actor.enqueue(msg("1", "取个名字"))
        await actor.wait_idle(timeout=2)
        assert sent == ["北极站吗？"]
        actor.recall("800001", BOT)
        assert actor.enqueue(msg("2", "好啊")).reason == "ambient_post_reply_cooldown"
        actor.enqueue(msg("3", "还在吗", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert "北极站" not in str(bot.inputs[-1])
        store = actor.agent_loop.event_store
        index = RecallIndex(store.recall_marks(GROUP))
        assert not index.filter_notes(store.recent_notes(GROUP))
        assert "北极站" not in transcript_batch(index.project(store.list_events(GROUP)), "鱼", max_chars=8000)[1]
    finally:
        await actor.close()


async def test_addressing_someone_else_does_not_consume_pending_answer(tmp_path):
    provider = Provider(
        action("emit_reply", bubbles=["面的是哪家？"]),
        action(),
        action("emit_reply", bubbles=["你几点到？"]),
        action(),
    )
    actor, _ = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("1", "我面完了"))
        await actor.wait_idle(timeout=2)
        assert actor.enqueue(msg("2", "给你了", mentioned_ids=[B])).action == "passive_buffer"
        assert actor.enqueue(msg("3", "学校旁边那家")).reason == "answer_to_fish"
        await actor.wait_idle(timeout=2)
        actor.enqueue(msg("4", "我也面完了", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert actor.enqueue(msg("5", "八点", B)).reason == "answer_to_fish"
        await actor.wait_idle(timeout=2)
    finally:
        await actor.close()


@pytest.mark.parametrize("restore", ["call", "quote", "recall", "expiry"])
async def test_give_space_only_pauses_interjections_for_one_speaker(tmp_path, restore):
    provider = Provider(action(give_space_to_msg_id="1", revisit_msg_id="1"), action(), action())
    actor, sent = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("1", "先让我讲完", mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert not actor.agent_loop.event_store.recent_notes(GROUP)
        assert actor.enqueue(msg("2", "是这样的")).reason == "speaker_requested_space"
        assert actor.enqueue(msg("3", "嗯", B)).reason == "ambient_human_group"
        await actor.wait_idle(timeout=2)
        assert len(provider.inputs) == 2 and not sent
        assert 'context_only="true"' in provider.inputs[1][-1].content
        assert actor.enqueue(msg("4", "接着说")).reason == "speaker_requested_space"
        if restore == "call":
            follow = msg("5", "轮到你了", mentions_bot=True)
        elif restore == "quote":
            follow = msg("5", "再说一次", quote=QuoteInfo(msg_id="88", sender_id=BOT, sender_role="self"))
        else:
            if restore == "recall":
                actor.recall("1", A)
            else:
                actor._give_space[A] = ("1", time.monotonic() - 1)
            follow = msg("5", "好了")
        assert actor.enqueue(follow).action == "wake"
        await actor.wait_idle(timeout=2)
        assert len(provider.inputs) == 3 and A not in actor._give_space
    finally:
        await actor.close()


@pytest.mark.parametrize("case", ["unknown", "forward", "preview", "background"])
async def test_give_space_ignores_unverified_requests(tmp_path, case):
    provider = Provider(action(give_space_to_msg_id="1"), action())
    actor, _ = make_actor(tmp_path, provider)
    if case == "preview":
        actor.config.outbound_enabled = False
    try:
        actor.enqueue(
            msg(
                "missing" if case == "unknown" else "1",
                "先别回复",
                mentions_bot=True,
                is_forward=case == "forward",
                context_only=case == "background",
            )
        )
        await actor.wait_idle(timeout=2)
        assert actor.enqueue(msg("2", "普通消息")).reason == "ambient_human_group"
        await actor.wait_idle(timeout=2)
    finally:
        await actor.close()


async def test_truncated_tool_call_from_custom_provider_cannot_execute(tmp_path):
    incomplete = action("emit_reply", bubbles=["不要发送"])
    incomplete.finish_reason = " LENGTH "
    actor, sent = make_actor(tmp_path, Provider(incomplete))
    try:
        actor.enqueue(msg("1", "今天去哪玩"))
        await actor.wait_idle(timeout=2)
        trace = actor.agent_loop.trace_bus.recent_traces()[0]
        assert trace.action_taken == "error" and not trace.tool_calls_log and not sent
    finally:
        await actor.close()


async def test_recalled_source_cannot_return_through_an_old_conversation_cue(tmp_path):
    provider = Provider(action(revisit_msg_id="11"), action(), action())
    actor, _ = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("11", "明天参加海豚音乐节"))
        await actor.wait_idle(timeout=2)
        actor.agent_loop.event_store.recent_notes(GROUP)[0].timestamp -= 3600
        actor.enqueue(msg("12", "我回来了", mentions_bot=True, mentioned_ids=[BOT]))
        await actor.wait_idle(timeout=2)
        assert "海豚音乐节" in provider.inputs[-1][-1].content
        actor.recall("11", A)
        actor.enqueue(msg("13", "继续", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert "海豚音乐节" not in str(provider.inputs[-1])
        assert "我回来了" in str(provider.inputs[-1])
    finally:
        await actor.close()


async def test_preempted_raw_input_is_not_duplicated_in_trace(tmp_path):
    async def during_inference(kwargs):
        actor.recall("1", A)
        return LLMResponse(reasoning_content="撤回片段", content="撤回片段")

    provider = Provider(during_inference)
    actor, sent = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("1", "撤回片段"))
        await actor.wait_idle(timeout=2)
        trace = actor.agent_loop.trace_bus.recent_traces()[0]
        assert trace.action_taken == "preempted" and trace.preemption_reason == "recalled"
        assert "撤回片段" not in trace.model_dump_json()
        assert not sent and len(provider.inputs) == 1
    finally:
        await actor.close()


async def test_plain_execute_compatibility_never_runs_after_a_terminal(tmp_path):
    class MinimalRegistry:
        def specs(self):
            return []

        async def execute(self, tc, ctx):
            assert tc.name == "stay_silent"
            return ToolExecutionResult(tool_call_id=tc.id, name=tc.name, output="ok", is_terminal=True)

    completion = action()
    completion.tool_calls.append(LLMToolCall(id="write", name="write", arguments="{}"))
    loop = AgentLoop(HarnessConfig(data_dir=tmp_path), Provider(completion), MinimalRegistry())
    result = await loop.run_turn(GROUP, [msg("1", "在吗")])
    assert result.action_taken == "stay_silent"
    assert "skipped_after_terminal" in result.trace.tool_calls_log[-1]["output_preview"]
    assert validate_tool_pairing(loop.event_store.list_events(GROUP)) == (True, [])


async def test_scheduled_turn_discards_draft_on_recall_without_poisoning_actor(tmp_path):
    from types import SimpleNamespace

    async def recall(kwargs):
        assert "红狐狸" in str(provider.inputs[-1])
        actor.recall("1", A)
        assert kwargs["cancel_event"].is_set()
        return action("emit_reply", bubbles=["记得喝水，红狐狸"])

    provider = Provider(action(), recall, action("emit_reply", bubbles=["下一轮"]))
    actor, sent = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("1", "红狐狸", mentions_bot=True))
        await actor.wait_idle(timeout=2)
        await actor.enqueue_scheduled_task(
            SimpleNamespace(task_id="task1", title="提醒", reminder_text="喝水", creator_user_id="200001")
        )
        assert len(sent) == 1 and "喝水" in sent[0] and "红狐狸" not in sent[0]
        actor.enqueue(msg("2", "继续", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert sent[-1] == "下一轮" and "红狐狸" not in str(provider.inputs[-1])
    finally:
        await actor.close()


async def test_recall_concurrent_with_provider_failure_keeps_surviving_questions(tmp_path):
    from fish_harness.llm.provider import LLMProviderError

    async def fail(kwargs):
        actor.recall("a", A)
        raise LLMProviderError("synthetic EOF")

    provider = Provider(fail, action("emit_reply", bubbles=["回应保留的问题"]))
    actor, sent = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("a", "旧问题", mentions_bot=True))
        actor.enqueue(msg("b", "另一个问题", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert sent == ["回应保留的问题"]
        assert "旧问题" not in str(provider.inputs[-1])
    finally:
        await actor.close()


def _read_registry():
    reg = ToolRegistry()
    reg.register(
        LLMToolSpec(name="lookup", parameters={}, description="fixture", read_only=True),
        lambda *_: ToolExecutionResult(tool_call_id="", name="lookup", output="只读结果"),
    )
    return reg


async def test_withdrawal_after_committed_read_resumes_once_without_duplicate_input(tmp_path):
    async def remove_history(kwargs):
        actor.recall("1", A)
        return action("emit_reply", bubbles=["旧草稿"])

    bot = Provider(action(), action("lookup"), remove_history, action("emit_reply", bubbles=["新的回答"]))
    actor, sent = make_actor(tmp_path, bot, registry=_read_registry())
    try:
        actor.enqueue(msg("1", "旧话题"))
        await actor.wait_idle(timeout=2)
        actor.enqueue(msg("2", "另一个问题", B, mentions_bot=True))
        await actor.wait_idle(timeout=2)
        assert sent == ["新的回答"] and len(bot.inputs) == 4
        assert "旧话题" not in str(bot.inputs[-1]) and "旧资料" not in str(bot.inputs[-1])
        assert "另一个问题" in str(bot.inputs[-1])
        events = actor.agent_loop.event_store.list_events(GROUP)
        assert [ev["msg_id"] for e in events if e.kind == "inbound_batch" for ev in e.payload["events"]] == ["1", "2"]
        assert validate_tool_pairing(actor._recalls.project(events)) == (True, [])
    finally:
        await actor.close()


async def test_withdrawal_after_compression_suppresses_summary_not_its_neighbours(tmp_path):
    from fish_harness.engine.surface import CompactionManager
    from fish_harness.store.db import HarnessDB
    from fish_harness.store.events import SessionEventStore

    path = tmp_path / "compacted.db"
    with HarnessDB(path) as db:
        store = SessionEventStore(db)
        bot = Provider(action(), action(), LLMResponse(content='{"summary":"过去的蓝鲸"}'))
        actor, _ = make_actor(tmp_path, bot, store=store)
        try:
            for mid, text in [("1", "过去的蓝鲸"), ("2", "保留这轮")]:
                actor.enqueue(msg(mid, text, mentions_bot=True))
                await actor.wait_idle(timeout=2)
            manager = CompactionManager(actor.config, actor.agent_loop.surface_builder)
            comp = await manager.compact(GROUP, store.list_events(GROUP), [], bot, keep_tokens=1)
            assert "1" in comp.source_msg_ids
            store.add_compaction(comp)
            actor.recall("1", A)
        finally:
            await actor.close()
    with HarnessDB(path) as db:
        bot = Provider(action())
        actor, _ = make_actor(tmp_path, bot, store=SessionEventStore(db))
        try:
            actor.enqueue(msg("3", "还在吗", B, mentions_bot=True))
            await actor.wait_idle(timeout=2)
            assert "蓝鲸" not in str(bot.inputs[0]) and "保留这轮" in str(bot.inputs[0])
        finally:
            await actor.close()


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("speak", [True, False])
async def test_recall_resume_reclassifies_remaining_speakers_and_charges_once(tmp_path, direct, speak):
    observed = []

    async def withdraw(kwargs):
        actor.recall("1", A)
        return action("emit_reply", bubbles=["失效"])

    async def resume(kwargs):
        observed.append(
            (actor._active_turn_trigger_reason, actor._active_turn_speakers.copy(), len(actor._ambient_turn_times))
        )
        return action("emit_reply", bubbles=["可以"]) if speak else action()

    provider = Provider(action("lookup"), withdraw, resume)
    actor, sent = make_actor(tmp_path, provider, registry=_read_registry())
    try:
        actor.enqueue(msg("1", "撤回的问题", mentions_bot=direct))
        actor.enqueue(msg("2", "能去吗", B))
        await actor.wait_idle(timeout=2)
        assert observed == [("ambient_human_group", {B}, 1)]
        assert len(actor._ambient_turn_times) == int(speak)
        assert sent == (["可以"] if speak else [])
        assert actor.agent_loop.trace_bus.recent_traces()[0].trigger_reason == "ambient_human_group"
        batches = [e for e in actor.agent_loop.event_store.list_events(GROUP) if e.kind == "inbound_batch"]
        assert len(batches) == 1
    finally:
        await actor.close()


async def test_recall_wins_over_direct_message_arriving_before_cancellation_finishes(tmp_path):
    async def withdraw(kwargs):
        actor.recall("1", A)
        actor.enqueue(msg("2", "新的直接提问", B, mentions_bot=True))
        return action("emit_reply", bubbles=["旧答复"])

    provider = Provider(withdraw, action("emit_reply", bubbles=["新答复"]))
    actor, sent = make_actor(tmp_path, provider)
    try:
        actor._reconsidering = True
        actor.enqueue(msg("1", "原消息"))
        await actor.wait_idle(timeout=2)
        last, interrupted = actor.agent_loop.trace_bus.recent_traces()
        assert interrupted.preemption_reason == "recalled"
        assert last.trigger_reason == "at_bot"
        assert sent == ["新答复"] and not actor._reconsidering
        assert "原消息" not in str(provider.inputs[-1][-1].content)
    finally:
        await actor.close()


@pytest.mark.parametrize("arriving", ["direct", "ambient", "error"])
async def test_pending_input_survives_ambient_resume_after_withdrawn_mention(tmp_path, arriving):
    during_resume = []

    async def withdraw(kwargs):
        actor.recall("1", A)
        return action()

    async def resume(kwargs):
        # Ensure the pending timer expires before the resumed call completes.
        actor.enqueue(msg("3", "接着问", B, mentions_bot=arriving == "direct"))
        await asyncio.sleep(0.01)
        during_resume.append((kwargs["cancel_event"].is_set(), actor._active_cancel_reason))
        if arriving == "error":
            raise RuntimeError("synthetic resumed inference failure")
        return action("emit_reply", bubbles=["过时回答"])

    provider = Provider(action("lookup"), withdraw, resume, action("emit_reply", bubbles=["最新回答"]))
    actor, sent = make_actor(tmp_path, provider, registry=_read_registry())
    actor._reconsidering = arriving == "direct"
    try:
        actor.enqueue(msg("1", "鱼，几点", mentions_bot=True))
        actor.enqueue(msg("2", "能去吗", B))
        await actor.wait_idle(timeout=2)
        assert during_resume == ([(True, "direct_preempt_ambient")] if arriving == "direct" else [(False, "")])
        assert sent == ["最新回答"] and not actor._reconsidering
        assert len(actor._ambient_turn_times) == (0 if arriving == "direct" else 1)
        batches = [
            e.payload["events"] for e in actor.agent_loop.event_store.list_events(GROUP) if e.kind == "inbound_batch"
        ]
        assert [[m["msg_id"] for m in batch] for batch in batches] == [["1", "2"], ["3"]]
        assert "能去吗" in str(provider.inputs[-1]) and "鱼，几点" not in str(provider.inputs[-1])
    finally:
        await actor.close()

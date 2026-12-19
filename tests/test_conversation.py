"""Deterministic conversation probes. Fake model and delivery, no OneBot connection."""

import asyncio
import json
import time

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.engine.conversation import addressed_by_name, callback_note, select_cues, visible_messages
from fish_harness.engine.loop import AgentLoop
from fish_harness.engine.sq_eq import OutboundDeliveryWorker, SessionActor
from fish_harness.engine.transcript import transcript_batch
from fish_harness.gui.server import serialize_trace
from fish_harness.store.db import HarnessDB
from fish_harness.store.events import SessionEventStore
from fish_harness.tools.builtin_actions import register_action_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import (
    BubbleSpec,
    DeliveryReceipt,
    InboundEvent,
    LLMResponse,
    LLMToolCall,
    QuoteInfo,
    SessionEvent,
    SessionKey,
)

GROUP = SessionKey.parse("group:300001")
OTHER = SessionKey.parse("group:300002")
A, B, C = "500001", "500002", "500003"


def msg(mid, text, sender=A, **kw):
    return InboundEvent(
        event_id=mid,
        msg_id=mid,
        session_key=kw.pop("session_key", GROUP),
        timestamp=time.time(),
        sender_id=sender,
        text=text,
        **kw,
    )


def action(name="stay_silent", **kw):
    return LLMResponse(tool_calls=[LLMToolCall(id="c1", name=name, arguments=json.dumps(kw))])


class Script:
    def __init__(self, *replies):
        self.inputs = []
        self.replies = iter(replies)

    async def chat(self, messages, **kwargs):
        self.inputs.append(messages)
        reply = next(self.replies)
        return await reply() if callable(reply) else reply


def make_actor(tmp_path, provider, *, store=None, status="sent", **opts):
    cfg = HarnessConfig(
        data_dir=tmp_path,
        alias_names=["鱼"],
        debounce_group_seconds=0,
        debounce_at_bot_seconds=0,
        bubble_delay_max_s=0,
        bubble_delay_min_s=0,
        outbound_enabled=status != "dry_run",
        **opts,
    )
    reg = ToolRegistry()
    register_action_tools(reg, config=cfg)
    loop = AgentLoop(cfg, provider, reg.freeze(), event_store=store)

    async def sender(sk, bubble, live):
        return DeliveryReceipt(bubble_index=0, status=status, msg_id="800001", timestamp=time.time())

    return SessionActor(GROUP, cfg, loop, OutboundDeliveryWorker(cfg, sender=sender))


@pytest.mark.parametrize(
    "text,expected",
    [
        ("鱼，在吗", True),
        ("鱼你怎么看", True),
        ("@鱼", True),
        ("鱼", True),
        ("今晚吃烤鱼", False),
        ("我在摸鱼！", False),
        ("鱼香肉丝", False),
        ("鱼、虾、蟹", False),
        ("虾、鱼、蟹", False),
        ("fishbot你好", True),
        ("myFishBot2", False),
    ],
)
def test_vocative(text, expected):
    assert addressed_by_name(text, ["鱼", "FishBot"]) == expected


async def test_delivered_question_admits_one_answer_burst_without_ping(tmp_path):
    provider = Script(
        action("emit_reply", bubbles=["面的是哪家？"]),
        action("emit_reply", bubbles=[{"text": "后来呢？", "at_user_ids": [A]}]),
    )
    actor = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("1", "刚面完"))
        await actor.wait_idle(timeout=2)
        assert actor.enqueue(msg("2", "我在摸鱼", B)).reason == "ambient_post_reply_cooldown"
        assert actor.enqueue(msg("3", "学校旁边")).reason == "answer_to_fish"
        assert actor.enqueue(msg("4", "那家")).reason == "answer_to_fish"
        await actor.wait_idle(timeout=2)
        assert len(provider.inputs) == 2
        last = actor.agent_loop.trace_bus.recent_traces()[0]
        assert last.trigger_reason == "answer_to_fish"
        assert [e["context_only"] for e in last.inbound_summary] == [True, False, False]
        assert last.bubbles_emitted[0]["at_user_ids"] == []
        assert len(actor._ambient_turn_times) == 2
        assert actor.enqueue(msg("5", "吃饭")).action == "passive_buffer"
    finally:
        await actor.close()


@pytest.mark.parametrize("case", ["dry_run", "failed", "budget", "stale", "other_target", "ambiguous"])
async def test_question_does_not_create_an_uncapped_or_ambiguous_exemption(tmp_path, case):
    provider = Script(action("emit_reply", bubbles=["哪家？"]), action())
    actor = make_actor(
        tmp_path,
        provider,
        status=case if case in {"dry_run", "failed"} else "sent",
        ambient_rate_max_turns=1 if case == "budget" else 6,
    )
    try:
        actor.enqueue(msg("1", "面试"))
        if case == "ambiguous":
            actor.enqueue(msg("2", "我也是", B))
        await actor.wait_idle(timeout=2)
        reply = msg("3", "隔壁")
        if case == "stale":
            reply.timestamp -= 180
        if case == "other_target":
            reply.mentioned_ids = [B]
        decision = actor.enqueue(reply)
        assert decision.reason != "answer_to_fish"
        if case == "failed":
            assert decision.reason == "ambient_human_group"
        elif case == "budget":
            assert decision.reason == "ambient_rate_limited"
        else:
            assert decision.action == "passive_buffer"
        if case == "dry_run":
            assert "未送达" in str(
                actor.agent_loop.surface_builder.build(actor.agent_loop.event_store.list_events(GROUP))[-1].content
            )
        await actor.wait_idle(timeout=2)
    finally:
        await actor.close()


async def test_explicit_question_target_uses_a_current_message_not_a_qq_number(tmp_path):
    provider = Script(action("emit_reply", bubbles=["你觉得呢"], await_reply_to="m2"), action())
    actor = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("m1", "我喜欢鼓点"))
        actor.enqueue(msg("m2", "我也听过", B))
        await actor.wait_idle(timeout=2)
        assert actor.enqueue(msg("m3", "挺好")).action == "passive_buffer"
        assert actor.enqueue(msg("m4", "有点吵", B)).reason == "answer_to_fish"
        await actor.wait_idle(timeout=2)
    finally:
        await actor.close()


async def test_an_unrelated_quoted_thread_does_not_cancel_the_current_reply(tmp_path):
    async def first():
        actor.enqueue(msg("b2", "发我一份", B, quote=QuoteInfo(msg_id="c1", sender_id=C)))
        return action("emit_reply", bubbles=["八点半"])

    provider = Script(first, action())
    actor = make_actor(tmp_path, provider)
    try:
        actor.enqueue(msg("a1", "几点出发"))
        await actor.wait_idle(timeout=2)
        assert [t.action_taken for t in actor.agent_loop.trace_bus.recent_traces()] == ["stay_silent", "emit_reply"]
    finally:
        await actor.close()


async def test_receipt_drives_both_memory_and_future_group_callbacks(tmp_path):
    reply = action("emit_reply", bubbles=["那就叫北极站吧"], remember_keyword="北极站")
    reply.content = "未发出的构思"
    with HarnessDB(tmp_path / "cue.db") as db:
        store = SessionEventStore(db)
        actor = make_actor(tmp_path, Script(reply), store=store)
        try:
            actor.enqueue(msg("1", "给食堂最冷的窗口起个名字吧"))
            await actor.wait_idle(timeout=2)
        finally:
            await actor.close()
        events = store.list_events(GROUP)
        _, transcript = transcript_batch(events, "FishBot", max_chars=4096)
        assert "北极站" in transcript and "未发出的构思" not in transcript
        receipt = next(e for e in events if e.kind == "delivery_receipt")
        assert receipt.payload["turn_id"] == events[0].payload["turn_id"]
        store.apply_compaction(GROUP, start_seq=events[0].seq, end_seq=events[-1].seq, summary_text="讨论食堂")
        # Reload without any actor-local state or raw visible context in the prompt.
        provider = Script(action(), action(), action())
        loop = make_actor(tmp_path, provider, store=store).agent_loop
        for key, text in [(OTHER, "北极站没风了"), (GROUP, "今天去哪"), (GROUP, "北极站没风了")]:
            await loop.run_turn(key, [msg(text, text, session_key=key)])
        assert [serialize_trace(t)["conversation_cue_count"] for t in loop.trace_bus.recent_traces()] == [1, 0, 0]
        assert "那就叫北极站吧" in str(provider.inputs[-1][-1].content)
        assert provider.inputs[0][0] == provider.inputs[-1][0]
        assert "北极站" not in str(provider.inputs[-1][0].content)


async def test_pending_topic_matches_only_source_person_once_and_never_schedules(tmp_path):
    provider = Script(action(revisit_msg_id="1"), action(), action(), action())
    loop = make_actor(tmp_path, provider).agent_loop
    await loop.run_turn(GROUP, [msg("1", "今天去面试")])
    note = loop.event_store.recent_notes(GROUP)[0]
    now = note.timestamp
    assert select_cues([note], [msg("2", "过了")], now + 8 * 86400) == ([], [])
    note.timestamp -= 3600
    for i, uid in enumerate([B, A, A]):
        await loop.run_turn(GROUP, [msg(str(i + 3), "过了", uid)])
    assert [t.conversation_cue_count for t in loop.trace_bus.recent_traces()] == [0, 1, 0, 0]
    assert len(provider.inputs) == 4


def test_pending_topic_can_resume_when_addressing_only_the_bot():
    bot = "100001"
    note = SessionEvent(
        session_key=GROUP, kind="system_note", timestamp=100,
        payload={"social_cue": {"type": "pending", "speaker": A, "text": "今晚出成绩"}},
    )
    quote = QuoteInfo(msg_id="800001", sender_id=bot, sender_role="self")
    tag = {"mentions_bot": True, "mentioned_ids": [bot]}
    for event in (
        msg("1", "过了", **tag),
        msg("2", "过了", quote=quote),
        msg("3", "过了", quote=quote, **tag),
    ):
        lines, consumed = select_cues([note], [event], 3700, bot_qq=bot)
        assert consumed == [A] and "今晚出成绩" in lines[0]
        assert select_cues([note], [event], 3700) == ([], [])
    for event in (
        msg("4", "过了", B, **tag),
        msg("5", "过了", mentions_bot=True, mentioned_ids=[bot, B]),
        msg("6", "过了", mentions_bot=True, mentioned_ids=[bot, "all"]),
        msg("7", "过了", quote=QuoteInfo(msg_id="q", sender_id=B), **tag),
        msg("8", "过了", quote=quote, mentioned_ids=[B]),
        msg("9", "过了", mentioned_ids=[bot]),
        msg("10", "过了", is_forward=True, **tag),
        msg("11", "过了", context_only=True, **tag),
        msg("12", "过了", quote=QuoteInfo(msg_id="q", sender_id=B, sender_role="self")),
    ):
        assert select_cues([note], [event], 3700, bot_qq=bot) == ([], [])


def test_forward_and_voice_receipts_use_their_actual_delivery_indices():
    bubbles = [
        BubbleSpec(text="晚安", voice_bytes=b"private"),
        BubbleSpec(text="表格", quote_msg_id="1"),
        BubbleSpec(text="后半", image_path="/tmp/placeholder"),
    ]

    def receipt(i, status, mode):
        return DeliveryReceipt(bubble_index=i, status=status, mode=mode, timestamp=time.time())

    sent = visible_messages(bubbles, [receipt(0, "sent", "forward"), receipt(1, "aborted", "normal")])
    assert [m["bubble_index"] for m in sent] == [1, 2] and not sent[0]["quote_msg_id"]
    assert "placeholder" not in str(sent) and "private" not in str(sent)
    assert callback_note(sent, "未发内容") is None
    sent = visible_messages(
        bubbles, [receipt(0, "sent", "normal"), receipt(1, "failed", "normal"), receipt(2, "dry_run", "normal")]
    )
    assert [(m["kind"], m["text"]) for m in sent] == [("voice", "晚安")]


@pytest.mark.parametrize("method", ["deliver", "enqueue_and_deliver"])
async def test_cancel_after_first_bubble_stops_remaining_scheduled_messages(tmp_path, method):
    shipped = []

    async def sender(*args):
        shipped.append(args[1].text)
        return DeliveryReceipt(bubble_index=0, status="sent", timestamp=time.time())

    worker = OutboundDeliveryWorker(
        HarnessConfig(data_dir=tmp_path, bubble_delay_min_s=0, bubble_delay_max_s=0), sender
    )
    outcome = await getattr(worker, method)(
        GROUP,
        [BubbleSpec(text="一"), BubbleSpec(text="二")],
        outbound_enabled=True,
        abort_event=asyncio.Event(),
        is_current=lambda: not shipped,
    )
    assert shipped == ["一"]
    assert [r.status for r in outcome.receipts] == ["sent", "aborted"]


async def test_same_speaker_during_a_write_cannot_replay_the_action(tmp_path):
    from fish_harness.types import LLMToolSpec, ToolExecutionResult

    writes = []

    async def write(args, ctx):
        writes.append(ctx.turn_id)
        if len(writes) == 1:
            actor.enqueue(msg("more", "还有一句"))
            await asyncio.sleep(0)
        return ToolExecutionResult(name="save", tool_call_id="", output="ok")

    cfg = HarnessConfig(data_dir=tmp_path, debounce_group_seconds=0)
    reg = ToolRegistry()
    register_action_tools(reg, config=cfg)
    reg.register(LLMToolSpec(name="save", description="fixture", parameters={}, read_only=False), write)
    loop = AgentLoop(cfg, Script(action("save"), action(), action()), reg.freeze())
    actor = SessionActor(GROUP, cfg, loop)
    try:
        actor.enqueue(msg("first", "记一下"))
        await actor.wait_idle(timeout=2)
        assert len(writes) == 1
        assert [t.action_taken for t in loop.trace_bus.recent_traces()] == ["stay_silent", "stay_silent"]
        assert [e.payload["name"] for e in loop.event_store.list_events(GROUP) if e.kind == "tool_result"] == [
            "save",
            "stay_silent",
            "stay_silent",
        ]
    finally:
        await actor.close()


async def test_opt_out_does_not_persist_topic_or_assume_shadow_is_visible(tmp_path):
    for opts in ({"conversation_cues_enabled": False}, {"status": "dry_run"}):
        actor = make_actor(
            tmp_path, Script(action("emit_reply", bubbles=["叫北极站吧"], remember_keyword="北极站")), **opts
        )
        try:
            actor.enqueue(msg("1", "起个名吧"))
            await actor.wait_idle(timeout=2)
            assert not actor.agent_loop.event_store.recent_notes(GROUP)
            if opts.get("status") == "dry_run":
                assert actor.agent_loop.get_last_bot_reply(GROUP) is None
        finally:
            await actor.close()


@pytest.mark.parametrize("role", ["peer_bot", "system", "self"])
def test_only_active_human_messages_can_recall_a_bot_quote(role):
    note = SessionEvent(
        session_key=GROUP, kind="system_note", timestamp=100,
        payload={"social_cue": {"type": "self", "keyword": "北极站", "text": "就叫北极站吧"}},
    )
    events = [
        msg("1", "北极站", sender_role=role),
        msg("2", "北极站", sender_role="human", context_only=True),
        msg("3", "北极站", sender_role="owner", is_forward=True),
        msg("4", "不相关的提问"),
    ]
    assert select_cues([note], events, 200) == ([], [])
    for human in ("human", "owner"):
        assert len(select_cues([note], [msg("5", "北极站", sender_role=human)], 200)[0]) == 1


def test_chat_notes_limit_counts_cues_only_in_both_stores(tmp_path):
    from fish_harness.engine.loop import InMemoryEventStore

    with HarnessDB(tmp_path / "notes.db") as db:
        for store in (SessionEventStore(db), InMemoryEventStore()):
            def add(key, payload):
                store.append(SessionEvent(session_key=key, kind="system_note", timestamp=100, payload=payload))

            for n in range(65):
                add(GROUP, {"social_cue": {"type": "pending", "speaker": str(n)}})
            add(OTHER, {"social_cue": {"type": "self", "keyword": "不应出现"}})
            for _ in range(70):
                add(GROUP, {"text": "superseded"})
            add(GROUP, {"social_cue": None})
            notes = store.recent_notes(GROUP)
            assert [e.payload["social_cue"]["speaker"] for e in notes] == [str(n) for n in range(64, 0, -1)]


async def test_direct_loop_does_not_use_a_known_peer_even_if_labeled_human(tmp_path):
    provider = Script(action(revisit_msg_id="1"), action())
    loop = make_actor(tmp_path, provider, peer_bots=[{"group_id": GROUP.chat_id, "qq": B}]).agent_loop
    loop.event_store.append(SessionEvent(
        session_key=GROUP, kind="system_note", timestamp=time.time() - 120,
        payload={"social_cue": {"type": "self", "keyword": "北极站", "text": "就叫北极站吧"}},
    ))
    blocked = await loop.run_turn(GROUP, [msg("1", "北极站", B)])
    assert blocked.trace.conversation_cue_count == 0
    assert len(loop.event_store.recent_notes(GROUP)) == 1
    valid = await loop.run_turn(GROUP, [msg("2", "北极站", A)])
    assert valid.trace.conversation_cue_count == 1

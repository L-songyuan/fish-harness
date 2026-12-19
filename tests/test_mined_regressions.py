"""Offline regression exports from synthetic group history."""

import json

from fish_harness.diagnostics import mine_regression_cases
from fish_harness.replay import ReplayDataset
from fish_harness.store import HarnessDB, SessionEventStore
from fish_harness.types import InboundEvent, SessionEvent, SessionKey, TurnTrace

GROUP = SessionKey.parse("group:200001")


def _inbound(db, ts, mid, sender, name, text, sk=GROUP, **kwargs):
    event = InboundEvent(
        event_id=f"ev_{mid}",
        msg_id=mid,
        session_key=sk,
        timestamp=ts,
        sender_id=sender,
        sender_name=name,
        text=text,
        **kwargs,
    )
    SessionEventStore(db).append(
        SessionEvent(
            session_key=sk,
            timestamp=ts,
            kind="inbound_batch",
            payload={"events": [event.model_dump(mode="json")]},
        )
    )


def _failure(db, ts, mid, sk=GROUP, summary=None):
    db.save_turn_trace(
        TurnTrace(
            trace_id=f"tr_{ts}",
            session_key=sk.canonical,
            started_at=ts,
            ended_at=ts + 0.5,
            trigger_reason="at_bot",
            inbound_msg_ids=[mid] if mid else [],
            inbound_summary=summary or [],
            action_taken="emit_reply",
            tool_calls_log=[{"name": "web_search", "is_error": True}],
        )
    )


def test_mined_redaction_looks_ahead_without_sharing_replay_state(tmp_path):
    other = SessionKey.parse("group:200002")
    with HarnessDB(tmp_path / "cases.db") as db:
        _inbound(db, 10, "400001", "300001", "Alpha", "第一轮")
        _failure(db, 10, "400001")
        _inbound(db, 20, "400002", "300002", "Beta", "等 Alpha 300001 和 Gamma，1700300001")
        _inbound(
            db,
            30,
            "400003",
            "300003",
            "Gamma",
            "看 400002",
            quote=dict(
                msg_id="400002",
                sender_id="300002",
                sender_name="Beta",
                text_preview="Alpha",
                voice_transcript="Alpha",
            ),
            attachments=[
                dict(
                    kind="voice",
                    media_id="hidden",
                    transcript="Alpha",
                    caption="Gamma",
                    local_path="/tmp/hidden",
                    data_b64="hidden",
                    mime_type="audio/wav; name=hidden",
                    extra={"private": "hidden"},
                )
            ],
            forward_preview="Alpha",
            raw_segments=[{"raw": "hidden"}],
        )
        _failure(db, 30, "400003")
        _inbound(db, 40, "400002", "300004", "Other", "重复消息编号", other)
        _failure(db, 40, "400002", other)
        bundle = mine_regression_cases(db, now_ts=50, context_window=1)
    serialized = json.dumps(bundle)
    for value in ("Alpha", "Gamma", "Beta", "hidden", "400002"):
        assert value not in serialized
    dataset = ReplayDataset.model_validate(bundle)
    assert dataset.isolate_scenarios and not ReplayDataset().isolate_scenarios
    other_case, newer, older = dataset.scenarios
    ctx, trigger = newer.context_events[0], newer.trigger_batch[0]
    alpha = older.trigger_batch[0].sender_id
    assert ctx.text == f"等 {alpha} {alpha} 和 {trigger.sender_id}，1700300001"
    assert trigger.quote.msg_id == ctx.msg_id != other_case.trigger_batch[0].msg_id
    assert trigger.quote.sender_id == ctx.sender_id
    assert newer.metadata["trigger_source"] == "message_ids"
    assert not older.context_events


def test_missing_ids_never_borrow_another_turn(tmp_path):
    with HarnessDB(tmp_path / "cases.db") as db:
        _inbound(db, 10, "400001", "300001", "Alpha", "过去")
        _failure(db, 11, None)
        _failure(db, 12, "missing")
        _failure(db, 13, "lost", summary=[{"msg_id": "lost", "text": "摘要"}])
        _inbound(db, 14, "400002", "300002", "Beta", "未来")
        _failure(db, 40, None)
        bundle = mine_regression_cases(db, now_ts=50)
    assert bundle["mined_summary"]["skipped_missing_trigger"] == 2
    summary, inferred = ReplayDataset.model_validate(bundle).scenarios
    assert summary.metadata["trigger_source"] == "trace_summary"
    assert summary.trigger_batch[0].text == "摘要"
    assert [ev.text for ev in summary.context_events] == ["过去"]
    assert inferred.metadata["trigger_source"] == "prior_timestamp"
    assert inferred.trigger_batch[0].text == "过去"


def test_withdrawn_content_excluded_from_context_quote_and_trace_fallback(tmp_path):
    with HarnessDB(tmp_path / "cases.db") as db:
        _inbound(db, 10, "400001", "300001", "Alpha", "撤回正文")
        _failure(db, 10, "400001")
        _failure(db, 12, "400002", summary=[{"msg_id": "400002", "text": "撤回摘要"}])
        _inbound(
            db,
            15,
            "400003",
            "300002",
            "Beta",
            "继续",
            raw_segments=[{"reply": "撤回引用"}],
            quote=dict(msg_id="400001", sender_id="300001", text_preview="撤回引用"),
        )
        _failure(db, 15, "400003")
        for mid in ("400001", "400002"):
            SessionEventStore(db).append(
                SessionEvent(
                    session_key=GROUP,
                    timestamp=20,
                    kind="system_note",
                    payload={"recall": {"msg_id": mid, "sender_id": "300001", "own": False}},
                )
            )
        for redact in (True, False):
            bundle = mine_regression_cases(db, now_ts=50, redact=redact)
            assert bundle["mined_summary"]["skipped_recalled_trigger"] == 2
            assert "撤回" not in json.dumps(bundle, ensure_ascii=False)
            (case,) = ReplayDataset.model_validate(bundle).scenarios
            assert not case.context_events
            assert case.trigger_batch[0].quote is None
            assert case.trigger_batch[0].text == "继续"


def test_conflicting_summary_cannot_replace_a_missing_message(tmp_path):
    with HarnessDB(tmp_path / "cases.db") as db:
        wrong = [{"msg_id": "400002", "text": "无关摘要"}]
        _failure(db, 10, "400001", summary=wrong)
        _failure(db, 11, "400001", summary=[{"msg_id": "400001", "text": "部分匹配"}, *wrong])
        _inbound(db, 12, "400003", "300001", "Alpha", "准确原文")
        _failure(db, 12, "400003", summary=wrong)
        bundle = mine_regression_cases(db, now_ts=50)
    assert bundle["mined_summary"]["skipped_missing_trigger"] == 2
    (case,) = ReplayDataset.model_validate(bundle).scenarios
    assert case.trigger_batch[0].text == "准确原文"
    assert case.metadata["trigger_source"] == "message_ids"


def test_redact_single_character_mentions_and_paths_without_losing_prose(tmp_path):
    with HarnessDB(tmp_path / "cases.db") as db:
        text = (
            "星星和@星辰，@星 看邮箱test@example.com收到没？＠星，"
            "文件 /Users/Example Name/Secret/report.txt 已收到，"
            r"另一个 C:\Users\Example Name\report final.pdf 明天看"
        )
        _inbound(db, 10, "400001", "300001", "星", text)
        _failure(db, 10, "400001")
        bundle = mine_regression_cases(db, now_ts=50)
    (case,) = ReplayDataset.model_validate(bundle).scenarios
    assert case.trigger_batch[0].text == (
        "星星和@星辰，@user_1 看邮箱[REDACTED_EMAIL]收到没？＠user_1，"
        "文件 [REDACTED_PATH] 已收到，另一个 [REDACTED_PATH] 明天看"
    )


def test_withdrawn_bot_reply_is_not_exported_as_baseline(tmp_path):
    with HarnessDB(tmp_path / "cases.db") as db:
        _inbound(db, 10, "400001", "300001", "Alpha", "今天吃什么")
        db.save_turn_trace(
            TurnTrace(
                trace_id="t1",
                session_key=GROUP.canonical,
                started_at=10,
                ended_at=11,
                inbound_msg_ids=["400001"],
                action_taken="emit_reply",
                tool_calls_log=[{"name": "web_search", "is_error": True}],
                bubbles_emitted=[{"text": "旧答复"}],
                bubbles_delivered=[{"status": "sent", "msg_id": "800001"}],
            )
        )
        SessionEventStore(db).append(
            SessionEvent(
                session_key=GROUP,
                timestamp=20,
                kind="system_note",
                payload={"recall": {"msg_id": "800001", "sender_id": "100001", "own": True}},
            )
        )
        bundle = mine_regression_cases(db, now_ts=50, redact=False)
        assert len(bundle["scenarios"]) == 1
        assert "旧答复" not in json.dumps(bundle, ensure_ascii=False)

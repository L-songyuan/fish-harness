"""Synthetic regression cases for per-conversation memory and host-bound tool access."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fish_harness.app import FishHarnessApp
from fish_harness.config import HarnessConfig
from fish_harness.engine.sleep_time import ConsolidationPayload, ProfileRefreshNote
from fish_harness.store.db import HarnessDB
from fish_harness.store.memory import MemoryEngine
from fish_harness.store.tool_results import ToolResultStore
from fish_harness.tools.builtin_memory import register_memory_tools
from fish_harness.tools.registry import ToolRegistry
from fish_harness.types import InboundEvent, LLMToolCall, SessionKey, ToolContext

UID = "500001"
A = SessionKey.parse("group:300001")
B = SessionKey.parse("group:300002")
DM = SessionKey.parse(f"private:{UID}")


def _message(session: SessionKey, text: str) -> InboundEvent:
    return InboundEvent(session_key=session, event_id="e1", msg_id="m1", sender_id=UID, timestamp=1, text=text)


async def _call(registry: ToolRegistry, session: SessionKey, name: str, **args: str) -> dict:
    ctx = ToolContext(
        session_key=session,
        turn_id="t1",
        owner_qq="200001",
        bot_qq="100001",
        inbound_batch=[_message(session, "查询")],
    )
    result = await registry.execute(LLMToolCall(id="c1", name=name, arguments=json.dumps(args)), ctx)
    return json.loads(result.output)


@pytest.mark.asyncio
async def test_consolidation_merges_only_within_chat_and_preserves_legacy_identity(tmp_path: Path) -> None:
    cfg = HarnessConfig(data_dir=tmp_path, bot_qq="100001", owner_qq="200001", outbound_enabled=False)
    app = FishHarnessApp(cfg, enable_onebot=False, enable_sleep_time=False)
    mem = app.memory_engine
    try:
        mem.upsert_person_profile(
            person_id="imported",
            user_id=UID,
            canonical_name="旧称",
            aliases=["旧别名"],
            profile_text="旧画像",
            manual_override="管理员覆盖",
            group_cards={A.chat_id: "旧名片", B.chat_id: "其他名片"},
        )
        assert mem.get_person_profile(UID, session_key=A) is None
        (legacy_speaker,) = app._load_speaker_profiles(A, [UID])
        assert not legacy_speaker.summary and not legacy_speaker.aliases and legacy_speaker.canonical_name == UID
        shared_pin = mem.add_pinned_fact("global", "公共约定")
        mem.add_pinned_fact(B, "乙群约定")
        assert [pin.fact_id for pin in app._load_pinned_facts(A)] == [shared_pin.fact_id]
        assert not mem.match_exact_aliases(A, [_message(A, "旧别名")])

        for session, name, alias, delta in (
            (A, "甲名称", "甲别称", "甲爱好"),
            (B, "乙名称", "乙别称", "乙爱好"),
            (DM, "私名称", "私别称", "私爱好"),
            (A, "", "甲新称", "甲补充"),
        ):
            payload = ConsolidationPayload(
                profile_updates=[
                    ProfileRefreshNote(user_id=UID, canonical_name=name, add_aliases=[alias], summary_delta=delta)
                ]
            )
            await app._save_consolidation(session, payload, [])

        for session, prefix in ((A, "甲"), (B, "乙"), (DM, "私")):
            (speaker,) = app._load_speaker_profiles(session, [UID])
            assert speaker.canonical_name == prefix + "名称"
            assert prefix + "爱好" in speaker.summary
            assert ("甲补充" in speaker.summary) == (session == A)
            assert prefix + "别称" in speaker.aliases
            hits = app._load_alias_hits(session, [_message(session, "甲别称 乙别称 私别称 旧别名")])
            assert hits == [f"[alias] {prefix}别称 -> {prefix}名称 (QQ {UID})"]
            profile = mem.get_person_profile(prefix + "别称", session_key=session)
            assert profile and profile["person_id"] == "imported"
            assert all(x not in str(profile) for x in "甲乙私旧" if x != prefix)
            assert "管理员覆盖" not in str(profile)

        assert mem.get_person_profile(UID)["effective_profile"] == "管理员覆盖"
        assert "甲补充" in mem.list_person_profiles()[0]["profile_text"]
        legacy = app.db.connect().execute("SELECT profile_text FROM person_profiles").fetchall()
        assert [row["profile_text"] for row in legacy] == ["旧画像"]
    finally:
        await app.stop()


@pytest.mark.asyncio
async def test_scoped_profile_lookup_by_uid_pid_alias_and_name(tmp_path: Path) -> None:
    path = tmp_path / "profiles.db"
    with HarnessDB(path) as db:
        mem = MemoryEngine(db)
        mem.upsert_person_profile(
            session_key=A,
            person_id="pid",
            user_id=UID,
            canonical_name="甲名字",
            profile_text="甲摘要",
            aliases=["甲昵称", "500002"],
            manual_override="甲手动",
            group_cards={A.chat_id: "甲卡", B.chat_id: "乙卡"},
        )
    with HarnessDB(path) as db:
        mem = MemoryEngine(db)
        assert mem.get_speaker_profiles_fast(B, [UID]) == []
        assert mem.get_speaker_profiles_fast(A, ["500002"]) == []
        assert mem.person_id_for_user("500002") is None
        registry = ToolRegistry()
        register_memory_tools(registry, memory_engine=mem, tool_result_store=ToolResultStore(db))
        for key in (UID, "pid", "甲名字", "甲昵称"):
            result = await _call(registry, A, "person_profile_get", user_id_or_name=key)
            assert result["profile"]["effective_profile"] == "甲手动"
            assert result["profile"]["group_cards"] == {A.chat_id: "甲卡"}
            for other in (B, DM):
                result = await _call(registry, other, "person_profile_get", user_id_or_name=key)
                assert result["found"] is False


@pytest.mark.asyncio
async def test_tool_scope_all_cannot_read_or_retract_foreign_or_unattributed_data(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "memory.db") as db:
        mem = MemoryEngine(db)
        spool = ToolResultStore(db)
        registry = ToolRegistry()
        register_memory_tools(registry, memory_engine=mem, tool_result_store=spool)
        pin = mem.add_pinned_fact(A, "token 置顶")
        for other in (A, DM, ""):
            mem.add_episode(session_key=other, title="token", summary="隐藏事件")
            for kind in ("session", "person", "chat"):
                entry = mem.upsert_fact(session_key=other, content="token 隐藏内容", person_id="pid", scope_type=kind)
                result = await _call(registry, B, "memory_retract", entry_id=entry["entry_id"])
                assert result["retracted"] is False
            saved = spool.save(tool_name="memory_search", session_key=str(other), full_text="隐藏结果")
            result = await _call(registry, B, "read_tool_result", result_id=saved.result_id, keyword="隐藏")
            assert not result["ok"] and "隐藏结果" not in str(result)
            assert spool.read(saved.result_id)["content"] == "隐藏结果"
            if other:
                own_result = await _call(registry, other, "read_tool_result", result_id=saved.result_id)
                assert own_result["content"] == "隐藏结果"
        local = mem.upsert_fact(session_key=B, content="token 本地", person_id="pid", scope_type="person")
        for scope in ("session", "all"):
            result = await _call(registry, B, "memory_search", query="token", scope=scope, person_id="pid")
            assert result["scope"] == "session"
            assert [hit["id"] for hit in result["results"]] == [local["entry_id"]]
        assert not mem.retract_entry(pin.fact_id, session_key=B)
        assert not mem.retract_entry("pin_entry:" + pin.fact_id, session_key=B)
        assert mem.list_pinned_facts(A)
        assert len(mem.search("token", limit=50)) == 14
        assert mem.retract_entry("pin_entry:" + pin.fact_id, session_key=A)
        assert not mem.list_pinned_facts(A)


def test_owner_authorization_requires_active_message_from_current_session(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "acl.db") as db:
        mem = MemoryEngine(db)
        owner = _message(A, "记住约定").model_copy(update={"sender_role": "owner", "mentions_bot": True})
        for session, message in ((B, owner), (A, owner.model_copy(update={"context_only": True}))):
            ctx = ToolContext(
                session_key=session, turn_id="t1", owner_qq=UID, bot_qq="100001", inbound_batch=[message]
            )
            assert mem.upsert_owner_pinned(ctx, "不应生效")["ok"] is False
        assert mem.list_pinned_facts() == []


def test_foreign_vector_and_fts_hits_do_not_crowd_out_session(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "memory.db") as db:
        mem = MemoryEngine(db)
        for _ in range(65):
            mem.upsert_fact(session_key=A, content="token", vector=[1.0, 0.0], scope_type="person")
        mem.upsert_fact(session_key=B, content="token 本地", vector=[0.8, 0.2], scope_type="person")
        assert [r["content"] for r in mem.search("token", session_key=B)] == ["token 本地"]
        hits = mem.search("other", session_key=B, query_vector=[1.0, 0.0])
        assert [r["content"] for r in hits] == ["token 本地"]


def test_mixed_embedding_dimensions_are_queryable_after_import(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "mixed.db") as db:
        mem = MemoryEngine(db)
        mem.upsert_fact(session_key=A, content="老模型", vector=[0.0, 1.0])
        mem.upsert_fact(session_key=A, content="新模型", vector=[1.0, 0.0, 0.0])
        mem.upsert_fact(session_key=B, content="另一群", vector=[1.0, 0.0, 0.0])
        for vec, expected in (([0, 1], "老模型"), ([1, 0, 0], "新模型")):
            assert [h["content"] for h in mem.search("unused", session_key=A, query_vector=vec)] == [expected]

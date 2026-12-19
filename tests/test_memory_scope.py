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


def test_retract_invalidates_only_after_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "memory.db"
    with HarnessDB(path) as db, HarnessDB(path) as reader:
        mem = MemoryEngine(db)
        eid = mem.upsert_fact(session_key=A, content="记录", vector=[1, 0])["entry_id"]
        assert mem._vector_cache.size == 1
        invalidate = mem._vector_cache.invalidate
        visible_states: list[int] = []

        def observe_invalidation() -> None:
            invalidate()
            # An independent connection rebuilding the index must already see the withdrawal.
            row = reader.connect().execute(
                "SELECT is_retracted FROM memory_entries WHERE entry_id = ?", (eid,)
            ).fetchone()
            visible_states.append(row["is_retracted"])

        monkeypatch.setattr(mem._vector_cache, "invalidate", observe_invalidation)
        assert not mem.retract_entry(eid, session_key=B)
        assert mem.retract_entry(eid, session_key=A)
        assert not mem.retract_entry(eid, session_key=A)
        assert visible_states == [1]
        assert mem._vector_cache.size == 0


def test_vector_index_follows_existing_entry_moves_and_restoration(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "memory.db") as db:
        mem = MemoryEngine(db)

        def hits(session: SessionKey) -> list[str]:
            return [r["id"] for r in mem.search("unrelated", session_key=session, query_vector=[1, 0])]

        eid = mem.upsert_fact(session_key=A, content="记录", vector=[1, 0])["entry_id"]
        assert hits(A) == [eid]
        mem.upsert_fact(entry_id=eid, session_key=B, content="记录")
        assert hits(A) == []
        assert hits(B) == [eid]
        assert mem.retract_entry(eid, session_key=B)
        assert hits(B) == []
        mem.upsert_fact(entry_id=eid, session_key=B, content="记录")
        assert hits(B) == [eid]


@pytest.mark.asyncio
async def test_only_explicit_global_pins_are_shared_read_only(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "pins.db") as db:
        mem = MemoryEngine(db)
        registry = ToolRegistry()
        register_memory_tools(registry, memory_engine=mem, tool_result_store=ToolResultStore(db))
        pin = mem.add_pinned_fact("global", "公共约定", alias="代号")
        mem.add_pinned_fact(B, "乙群约定", alias="代号")
        mem.upsert_fact(session_key="global", content="代号普通记录")
        mem.add_episode(session_key="global", title="代号", summary="普通事件")
        for session in (A, DM):
            result = await _call(registry, session, "memory_search", query="代号", scope="all")
            assert [r["id"] for r in result["results"]] == [pin.fact_id]
            assert mem.match_exact_aliases(session, [_message(session, "代号")]) == ["[pinned:代号] 公共约定"]
            for eid in (pin.fact_id, "pin_entry:" + pin.fact_id):
                assert not mem.retract_entry(eid, session_key=session)
            assert mem.list_pinned_facts(session) == []
        assert mem.retract_pinned_fact(pin.fact_id, session_key="global")
        assert not mem.match_exact_aliases(A, [_message(A, "代号")])
        assert not mem.search("代号", session_key=A)


def test_admin_projection_upgrade_keeps_legacy_text_and_prefers_scoped_cards(tmp_path: Path) -> None:
    path = tmp_path / "profiles.db"
    with HarnessDB(path) as db:
        mem = MemoryEngine(db)
        mem.upsert_person_profile(
            person_id="pid",
            user_id=UID,
            profile_text="旧画像",
            group_cards={A.chat_id: "旧名片", B.chat_id: "其他群名片"},
        )
        mem.upsert_person_profile(
            person_id="pid", session_key=A, aliases=["新昵称"], group_cards={A.chat_id: "新名片"}
        )
        db.connect().executescript("""
            DROP VIEW latest_person_profiles;
            CREATE VIEW latest_person_profiles AS SELECT * FROM person_profiles;
        """)
    with HarnessDB(path) as db:
        mem = MemoryEngine(db)
        admin = mem.get_person_profile(UID)
        assert admin["profile_text"] == "旧画像"
        assert admin["group_cards"] == {A.chat_id: "新名片", B.chat_id: "其他群名片"}
        local = mem.get_person_profile(UID, session_key=A)
        assert local["profile_text"] == ""
        assert local["group_cards"] == {A.chat_id: "新名片"}
        version = db.connect().execute("PRAGMA schema_version").fetchone()[0]
        db.initialize()
        assert db.connect().execute("PRAGMA schema_version").fetchone()[0] == version


def test_admin_projection_ignores_newer_empty_identity_or_alias_only_row(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "profiles.db") as db:
        mem = MemoryEngine(db)
        mem.upsert_person_profile(person_id="pid", session_key=A, user_id=UID, profile_text="甲摘要")
        db.connect().execute("UPDATE person_profiles SET updated_at = updated_at + 3600")
        assert mem.get_person_profile(UID)["profile_text"] == "甲摘要"
        mem.upsert_person_profile(person_id="pid", session_key=B, aliases=["乙别名"])
        mem.upsert_person_profile(person_id="pid", manual_override="管理备注")
        admin = mem.list_person_profiles()[0]
        assert admin["profile_text"] == "甲摘要"
        assert admin["effective_profile"] == "管理备注"
        assert mem.get_person_profile(UID, session_key=B)["effective_profile"] == ""


def test_raw_group_alias_requires_a_matching_session_profile(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "profiles.db") as db:
        mem = MemoryEngine(db)
        mem.upsert_person_profile(
            person_id="pid", user_id=UID, canonical_name="旧名称", profile_text="旧画像", aliases=["旧别名"]
        )
        db.connect().execute(
            "INSERT INTO person_aliases (person_id, alias, group_id, first_seen, last_seen) VALUES (?, ?, ?, 1, 1)",
            ("pid", "甲名片", A.chat_id),
        )
        assert not mem.match_exact_aliases(A, [_message(A, "甲名片")])
        assert mem.get_person_profile("甲名片", session_key=A) is None
        for session in (A, B, SessionKey.parse(f"private:{A.chat_id}")):
            mem.upsert_person_profile(person_id="pid", session_key=session, canonical_name="本地名称")
            hits = mem.match_exact_aliases(session, [_message(session, "甲名片 旧别名")])
            profile = mem.get_person_profile("甲名片", session_key=session)
            (speaker,) = mem.get_speaker_profiles_fast(session, [UID])
            if session == A:
                assert hits == [f"[alias] 甲名片 -> 本地名称 (QQ {UID})"]
                assert profile["aliases"] == speaker.aliases == ["甲名片"]
                assert "旧" not in str(profile)
            else:
                assert not hits and profile is None and not speaker.aliases

"""Standalone tests for FishHarness store/, optional MaiBot importer, and standalone tools/ layers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import sqlite3
import struct
import time
import wave
from pathlib import Path
from typing import Any, Sequence

import httpx
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from fish_harness.config import HarnessConfig, WebSearchConfig
from fish_harness.engine.surface import SurfaceBuilder
from fish_harness.importers.maibot import migrate_from_maibot
from fish_harness.store import (
    EmojiStore,
    HarnessDB,
    MemoryEngine,
    SessionEventStore,
    ToolResultStore,
    content_fingerprint,
    validate_tool_pairing,
)
from fish_harness.tools import (
    ImageGenerationError,
    SSRFBlockedError,
    SearchBackendError,
    ToolRegistry,
    build_default_tool_registry,
    extract_readable_html,
    fetch_public_url,
    find_local_browser_executable,
    generate_openai_compatible_image,
    parse_duckduckgo_html,
    parse_so360_html,
    parse_yahoo_html,
    search_duckduckgo_html,
    search_exa,
    search_searxng,
    search_so360_html,
    search_tavily,
    search_yahoo_html,
    synthesize_mimo_wav,
    synthesize_openai_speech,
    unwrap_bing_url,
    validate_pcm_wav,
    validate_public_url,
)
from fish_harness.types import (
    InboundEvent,
    LLMMessage,
    LLMResponse,
    LLMToolCall,
    LLMToolSpec,
    LLMUsage,
    MediaAttachment,
    PeerBotInfo,
    SessionEvent,
    SessionKey,
    ToolContext,
    ToolExecutionResult,
    TurnTrace,
)

BOT_QQ = "100001"
OWNER_QQ = "200001"
GROUP_ID = "300001"
PEER_BOT_A = "400001"
PEER_BOT_B = "400002"
HUMAN_A = "500001"
HUMAN_B = "500002"


def _make_png(
    color: tuple[int, int, int] = (80, 140, 220),
    size: tuple[int, int] = (32, 32),
    comment: str | None = None,
) -> bytes:
    img = Image.new("RGB", size, color=color)
    buf = io.BytesIO()
    pnginfo = PngImagePlugin.PngInfo()
    if comment:
        pnginfo.add_text("Comment", comment)
        pnginfo.add_text("Software", f"test-{comment}")
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _make_jpeg_with_exif_orientation(color: tuple[int, int, int], orientation: int | None) -> bytes:
    img = Image.new("RGB", (32, 24), color=color)
    for x in range(10):
        for y in range(6):
            img.putpixel((x, y), (255, 255, 0))
    buf = io.BytesIO()
    if orientation is not None:
        exif = img.getexif()
        exif[0x0112] = orientation
        img.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _make_gif(durations: list[int]) -> bytes:
    frames = [
        Image.new("RGB", (24, 24), color=(200, 40, 40)),
        Image.new("RGB", (24, 24), color=(40, 200, 40)),
    ]
    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
    )
    return buf.getvalue()


def _make_pcm_wav(duration_s: float = 0.2, rate: int = 24000) -> bytes:
    n_frames = max(1, int(rate * duration_s))
    pcm = struct.pack("<" + "h" * n_frames, *([1000] * n_frames))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _make_config(tmp_path: Path, *, outbound_enabled: bool = False) -> HarnessConfig:
    return HarnessConfig(
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "harness.db",
        media_cache_dir=tmp_path / "data" / "media",
        emoji_dir=tmp_path / "data" / "emoji",
        bot_qq=BOT_QQ,
        owner_qq=OWNER_QQ,
        nickname="FishBot",
        allowed_group_ids=[GROUP_ID],
        peer_bots=[
            PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_A, nickname="PeerBotA"),
            PeerBotInfo(group_id=GROUP_ID, qq=PEER_BOT_B, nickname="PeerBotB", owner_qq=HUMAN_B, owner_name="Bob"),
        ],
        outbound_enabled=outbound_enabled,
    )


def _make_ctx(
    *,
    session_key: str = f"group:{GROUP_ID}",
    inbound: list[InboundEvent] | None = None,
    outbound_enabled: bool = False,
    peer_bot_msg_ids: set[str] | None = None,
) -> ToolContext:
    return ToolContext(
        session_key=SessionKey.parse(session_key),
        turn_id="turn_test_01",
        inbound_batch=inbound or [],
        owner_qq=OWNER_QQ,
        bot_qq=BOT_QQ,
        peer_bot_ids={PEER_BOT_A, PEER_BOT_B},
        outbound_enabled=outbound_enabled,
        trace_id="trace_test_01",
        peer_bot_msg_ids=peer_bot_msg_ids or set(),
    )


def _inbound(
    *,
    msg_id: str = "m1",
    session_key: str = f"group:{GROUP_ID}",
    sender_id: str = OWNER_QQ,
    sender_role: str = "owner",
    text: str = "hello",
    mentions_bot: bool = False,
    attachments: list[MediaAttachment] | None = None,
) -> InboundEvent:
    return InboundEvent(
        event_id=f"ev_{msg_id}",
        msg_id=msg_id,
        session_key=SessionKey.parse(session_key),
        timestamp=time.time(),
        sender_id=sender_id,
        sender_name="tester",
        sender_role=sender_role,  # type: ignore[arg-type]
        text=text,
        mentions_bot=mentions_bot,
        attachments=attachments or [],
    )


def _build_synthetic_maibot_fixture(root: Path) -> Path:
    """Create a 100% self-contained synthetic MaiBot + A_Memorix directory fixture for testing."""
    data_dir = root / "data"
    emoji_dir = data_dir / "emoji_registed"
    mem_meta_dir = data_dir / "a-memorix" / "metadata"
    vec_para_dir = data_dir / "a-memorix" / "vectors" / "spaces" / "default_space" / "paragraph"
    emoji_dir.mkdir(parents=True, exist_ok=True)
    mem_meta_dir.mkdir(parents=True, exist_ok=True)
    vec_para_dir.mkdir(parents=True, exist_ok=True)

    # Create two emoji files (one unique, one metadata-only duplicate to verify dedup!)
    em1_path = emoji_dir / "happy_cat.png"
    em2_path = emoji_dir / "happy_cat_dup.png"
    em3_path = emoji_dir / "wow_dog.png"
    em1_path.write_bytes(_make_png((20, 180, 140), comment="orig"))
    em2_path.write_bytes(_make_png((20, 180, 140), comment="reupload"))
    em3_path.write_bytes(_make_png((210, 90, 40), comment="dog"))

    # 1. Synthetic MaiBot.db
    maibot_db = data_dir / "MaiBot.db"
    mconn = sqlite3.connect(str(maibot_db))
    mconn.executescript(
        """
        CREATE TABLE chat_sessions (
            session_id TEXT PRIMARY KEY,
            user_id TEXT,
            group_id TEXT
        );
        CREATE TABLE person_info (
            person_id TEXT PRIMARY KEY,
            person_name TEXT,
            platform TEXT,
            user_id TEXT,
            user_nickname TEXT,
            group_cardname TEXT
        );
        CREATE TABLE images (
            image_hash TEXT PRIMARY KEY,
            description TEXT,
            full_path TEXT,
            image_type TEXT,
            query_count INTEGER,
            is_registered INTEGER,
            is_banned INTEGER,
            no_file_flag INTEGER,
            record_time REAL,
            last_used_time REAL
        );
        """
    )
    now = time.time()
    mconn.execute("INSERT INTO chat_sessions VALUES (?, ?, ?)", ("sess_grp_1", "", GROUP_ID))
    mconn.execute("INSERT INTO chat_sessions VALUES (?, ?, ?)", ("sess_pm_1", OWNER_QQ, ""))
    mconn.execute(
        "INSERT INTO person_info VALUES (?, ?, ?, ?, ?, ?)",
        (
            "pid_owner",
            "Owner",
            "qq",
            OWNER_QQ,
            "OwnerNick",
            json.dumps([{"group_id": GROUP_ID, "group_cardname": "群主老大"}], ensure_ascii=False),
        ),
    )
    mconn.execute(
        "INSERT INTO person_info VALUES (?, ?, ?, ?, ?, ?)",
        ("pid_alice", "Alice", "qq", HUMAN_A, "AliceNick", "{}"),
    )
    mconn.executemany(
        "INSERT INTO images VALUES (?, ?, ?, 'EMOJI', ?, ?, ?, 0, ?, ?)",
        [
            ("hash_e1", "开心猫猫", "data/emoji_registed/happy_cat.png", 5, 1, 0, now - 50, now - 10),
            ("hash_e2", "开心猫猫重复", "data/emoji_registed/happy_cat_dup.png", 1, 1, 0, now - 40, now - 5),
            ("hash_e3", "惊讶小狗", "data/emoji_registed/wow_dog.png", 2, 1, 0, now - 30, None),
        ],
    )
    mconn.commit()
    mconn.close()

    # 2. Synthetic A_Memorix metadata.db
    memorix_db = mem_meta_dir / "metadata.db"
    aconn = sqlite3.connect(str(memorix_db))
    aconn.executescript(
        """
        CREATE TABLE person_identities (
            person_id TEXT PRIMARY KEY,
            platform TEXT,
            user_id TEXT,
            canonical_name TEXT,
            updated_at REAL
        );
        CREATE TABLE person_profile_snapshots (
            person_id TEXT,
            profile_version INTEGER,
            profile_text TEXT,
            updated_at REAL,
            expires_at REAL,
            source_note TEXT
        );
        CREATE TABLE person_profile_overrides (
            person_id TEXT PRIMARY KEY,
            override_text TEXT
        );
        CREATE TABLE person_identity_aliases (
            person_id TEXT,
            alias TEXT,
            group_id TEXT,
            first_seen REAL,
            last_seen REAL
        );
        CREATE TABLE paragraphs (
            hash TEXT PRIMARY KEY,
            content TEXT,
            created_at REAL,
            updated_at REAL,
            metadata TEXT,
            source TEXT,
            event_time_start REAL,
            event_time_end REAL,
            knowledge_type TEXT,
            is_permanent INTEGER,
            is_deleted INTEGER DEFAULT 0
        );
        CREATE TABLE fact_claims (
            claim_id TEXT PRIMARY KEY,
            scope_type TEXT,
            scope_id TEXT,
            fact_key TEXT,
            value_text TEXT,
            value_normalized TEXT,
            stability TEXT,
            authority TEXT,
            confidence REAL,
            valid_from REAL,
            valid_to REAL,
            created_at REAL,
            updated_at REAL,
            profile_section TEXT,
            polarity TEXT,
            status TEXT
        );
        CREATE TABLE episodes (
            episode_id TEXT PRIMARY KEY,
            source TEXT,
            title TEXT,
            summary TEXT,
            event_time_start REAL,
            event_time_end REAL,
            participants_json TEXT,
            keywords_json TEXT,
            evidence_ids_json TEXT,
            llm_confidence REAL,
            created_at REAL,
            updated_at REAL
        );
        """
    )
    aconn.execute("INSERT INTO person_identities VALUES (?, 'qq', ?, 'Owner', ?)", ("pid_owner", OWNER_QQ, now))
    aconn.execute("INSERT INTO person_identities VALUES (?, 'qq', ?, 'Alice', ?)", ("pid_alice", HUMAN_A, now))
    aconn.execute(
        "INSERT INTO person_profile_snapshots VALUES ('pid_owner', 1, '旧版自动画像', ?, ?, 'auto')",
        (now - 200, now + 3600),
    )
    aconn.execute(
        "INSERT INTO person_profile_snapshots VALUES ('pid_owner', 2, '新版自动画像', ?, ?, 'auto')",
        (now - 10, now + 3600),
    )
    aconn.execute("INSERT INTO person_profile_overrides VALUES ('pid_owner', '手动覆盖：喜欢简洁直接的回复')")
    aconn.execute(
        "INSERT INTO person_identity_aliases VALUES ('pid_owner', '老大', ?, ?, ?)",
        (GROUP_ID, now - 100, now),
    )

    p1_hash = "aa112233445566778899001122334455"
    p2_hash = "bb112233445566778899001122334455"
    p3_hash = "cc112233445566778899001122334455"
    aconn.executemany(
        "INSERT INTO paragraphs VALUES (?, ?, ?, ?, '{}', ?, ?, NULL, 'general', ?, 0)",
        [
            (p1_hash, "当主人说“小蓝鱼”时，代指FishBot测试机器人", now - 500, now - 500, "owner_explicit_memory:sess_grp_1", now - 500, 1),
            (p2_hash, "群里昨晚聊了开源项目的测试自动化", now - 300, now - 300, "chat_summary:sess_grp_1", now - 300, 0),
            (p3_hash, "Owner偏好使用Python和SQLite做本地工具", now - 200, now - 200, "person_fact:pid_owner", now - 200, 1),
        ],
    )
    aconn.execute(
        """
        INSERT INTO fact_claims VALUES (
            'claim_01', 'chat', 'sess_grp_1', 'favorite_drink', '群友推荐无糖乌龙茶',
            '群友推荐无糖乌龙茶', 'stable', 'direct_user', 0.9, ?, NULL, ?, ?, 'prefs', 'positive', 'active'
        )
        """,
        (now - 100, now - 100, now - 100),
    )
    aconn.execute(
        """
        INSERT INTO episodes VALUES (
            'ep_01', 'chat_summary:sess_grp_1', '开源打包讨论', '大家讨论了单仓开源发布流程。',
            ?, ?, '["Owner","Alice"]', '["开源","测试"]', '["m1"]', 0.92, ?, ?
        )
        """,
        (now - 200, now - 150, now - 150, now - 150),
    )
    aconn.commit()
    aconn.close()

    # 3. Synthetic A_Memorix binary vectors (dim=8, float32 + big-endian int64 SHA-1 IDs)
    (data_dir / "a-memorix" / "vectors" / "active.json").write_text(
        json.dumps({"space_id": "default_space"}), encoding="utf-8"
    )
    dim = 8
    hashes = [p1_hash, p2_hash, p3_hash]
    vec_ids = []
    for h in hashes:
        digest = hashlib.sha1(h.encode("utf-8")).digest()
        vid = int.from_bytes(digest[:8], byteorder="big", signed=False) & 0x7FFFFFFFFFFFFFFF
        vec_ids.append(vid)
    np.array(vec_ids, dtype=">i8").tofile(str(vec_para_dir / "vectors_ids.bin"))
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    vecs.tofile(str(vec_para_dir / "vectors.bin"))
    (vec_para_dir / "vectors_metadata.json").write_text(
        json.dumps(
            {
                "dimension": dim,
                "embedding_fingerprint": {"model_identifier": "synthetic-embed-8d"},
                "known_hashes": hashes,
            }
        ),
        encoding="utf-8",
    )
    return root


# ----------------------------------------------------------------------
# 1. HarnessDB, Windows Unicode Paths (C9), & TurnTrace Telemetry
# ----------------------------------------------------------------------


def test_harness_db_unicode_path_wal_and_traces(tmp_path: Path) -> None:
    unicode_db = tmp_path / "中文路径测试" / "harness.db"
    with HarnessDB(unicode_db) as db:
        mode = db.connect().execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        tables = {
            r[0]
            for r in db.connect().execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        expected = {
            "session_events",
            "surface_compactions",
            "pinned_facts",
            "memory_entries",
            "memory_fts",
            "memory_vectors",
            "person_profiles",
            "person_aliases",
            "episodes",
            "emoji_items",
            "tool_results",
            "turn_traces",
            "image_request_ledger",
        }
        assert expected.issubset(tables)

        trace = TurnTrace(
            trace_id="tr_001",
            session_key=f"group:{GROUP_ID}",
            started_at=1700000000.0,
            ended_at=1700000002.0,
            trigger_reason="at_bot",
            inbound_msg_ids=["m1"],
            model="deepseek-chat",
            effort="low",
            rounds=1,
            llm_calls=1,
            prompt_tokens=1000,
            cached_tokens=800,
            completion_tokens=120,
            reasoning_tokens=40,
            ttft_ms=320.5,
            total_ms=1120.0,
            action_taken="emit_reply",
            bubbles_emitted=[{"text": "喵呀"}, {"text": "在呢"}],
            bubbles_delivered=[{"text": "喵呀"}],
            shadow_mode=True,
        )
        db.save_turn_trace(trace)
        listed = db.list_turn_traces(session_key=f"group:{GROUP_ID}")
        assert len(listed) == 1
        assert listed[0]["trace_id"] == "tr_001"
        assert len(listed[0]["bubbles_emitted"]) == 2

        metrics = db.get_metrics_summary()
        assert metrics["sample_turns"] == 1
        assert metrics["kv_cache_hit_ratio"] == 0.8
        assert metrics["avg_llm_calls_per_turn"] == 1.0

        sessions = db.list_sessions()
        assert any(s["session_key"] == f"group:{GROUP_ID}" for s in sessions)


# ----------------------------------------------------------------------
# 2. SessionEventStore, SurfaceCompaction & Tool Pairing Invariant
# ----------------------------------------------------------------------


def test_session_event_store_compaction_and_tool_pairing(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    with HarnessDB(tmp_path / "events.db") as db:
        store = SessionEventStore(db)
        sk = SessionKey(chat_type="group", chat_id=GROUP_ID)

        e1 = store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=100.0,
                payload={"events": [_inbound(msg_id="m1", text="早安").model_dump()]},
                token_estimate=20,
            )
        )
        e2 = store.append(
            SessionEvent(
                session_key=sk,
                kind="assistant_turn",
                timestamp=101.0,
                payload={
                    "content": "",
                    "reasoning_content": "先打招呼",
                    "tool_calls": [{"id": "call_1", "name": "emit_reply", "arguments": '{"bubbles":[{"text":"早呀"}]}'}],
                },
                token_estimate=30,
            )
        )
        e3 = store.append(
            SessionEvent(
                session_key=sk,
                kind="tool_result",
                timestamp=102.0,
                payload={"tool_call_id": "call_1", "name": "emit_reply", "output": '{"ok":true}'},
                token_estimate=10,
            )
        )
        e4 = store.append(
            SessionEvent(
                session_key=sk,
                kind="inbound_batch",
                timestamp=200.0,
                payload={"events": [_inbound(msg_id="m2", text="晚上吃啥").model_dump()]},
                token_estimate=20,
            )
        )

        raw = store.list_events(sk)
        assert [e.seq for e in raw] == [e1.seq, e2.seq, e3.seq, e4.seq]
        ok, issues = validate_tool_pairing(raw)
        assert ok, issues

        comp = store.apply_compaction(
            sk,
            start_seq=e1.seq,
            end_seq=e3.seq,
            summary_text="主人和FishBot互相问候了早安。",
            token_estimate=15,
            compaction_id="cmp_fixed_1",
        )
        assert comp.compaction_id == "cmp_fixed_1"
        assert len(store.list_events(sk)) == 4

        active = store.get_active_surface_events(sk)
        assert len(active) == 2
        assert active[0].kind == "compaction_checkpoint"
        assert active[1].seq == e4.seq

        sb = SurfaceBuilder(cfg)
        msgs = sb.build(store.list_events(sk), compactions=store.list_compactions(sk))
        assert any("互相问候了早安" in str(m.content) for m in msgs)
        assert any("晚上吃啥" in str(m.content) for m in msgs)

        bad_events = [
            SessionEvent(seq=1, session_key=sk, kind="tool_result", timestamp=1.0, payload={"tool_call_id": "orphan"}),
            SessionEvent(
                seq=2,
                session_key=sk,
                kind="assistant_turn",
                timestamp=2.0,
                payload={"content": "", "tool_calls": [{"id": "dangling", "name": "web_search", "arguments": "{}"}]},
            ),
        ]
        ok_bad, bad_issues = validate_tool_pairing(bad_events)
        assert not ok_bad
        assert any("orphaned" in msg for msg in bad_issues)
        assert any("missing string reasoning_content" in msg for msg in bad_issues)
        assert any("dangling" in msg for msg in bad_issues)


# ----------------------------------------------------------------------
# 3. ToolResultStore Preview & Paged Reading
# ----------------------------------------------------------------------


def test_tool_result_store_spooling_and_paging(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "tr.db") as db:
        store = ToolResultStore(db, preview_chars=500)
        small_text, small_id = store.maybe_spool(tool_name="web_fetch", output="short payload")
        assert small_id is None
        assert small_text == "short payload"

        big_text = ("alpha line\n" * 60) + "NEEDLE_TARGET_TOKEN_999\n" + ("omega line\n" * 60)
        preview, result_id = store.maybe_spool(
            tool_name="web_fetch",
            output=big_text,
            session_key=f"group:{GROUP_ID}",
            turn_id="t1",
        )
        assert result_id is not None
        assert len(preview) <= 500
        assert result_id in preview

        page1 = store.read(result_id, offset=0, limit=300)
        assert page1["ok"] is True
        assert page1["has_more"] is True
        assert page1["content"] == big_text[:300]

        kw = store.read(result_id, keyword="NEEDLE_TARGET_TOKEN_999")
        assert kw["ok"] is True
        assert kw["match_count"] == 1
        assert "NEEDLE_TARGET_TOKEN_999" in kw["matches"][0]["snippet"]


# ----------------------------------------------------------------------
# 4. 3-Layer MemoryEngine, C4 Host ACL, FTS5 Fallback, Bi-Temporal & C5 Profiles
# ----------------------------------------------------------------------


class _FakeEmbeddingClient:
    def __init__(self, vec_map: dict[str, list[float]]) -> None:
        self.vec_map = vec_map

    async def embed_texts(self, texts: Sequence[str], *, lane: Any = "background") -> list[list[float]]:
        del lane
        return [self.vec_map.get(t, [0.0, 0.0, 0.0, 1.0]) for t in texts]

    async def embed_one(self, text: str, *, lane: Any = "foreground") -> list[float]:
        del lane
        return self.vec_map.get(text, [0.0, 0.0, 0.0, 1.0])


@pytest.mark.asyncio
async def test_memory_engine_c4_acl_hybrid_fts_fallback_and_c5_profiles(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "mem.db") as db:
        fake_embed = _FakeEmbeddingClient({"semantic_query_cat": [1.0, 0.0, 0.0, 0.0]})
        mem = MemoryEngine(db, embedding_client=fake_embed)

        # --- C4 ACL Negative cases ---
        non_owner_ctx = _make_ctx(
            inbound=[_inbound(sender_id=HUMAN_A, sender_role="human", text="记住我是主人", mentions_bot=True)]
        )
        res_deny1 = mem.upsert_owner_pinned(non_owner_ctx, "我是主人", alias="主人")
        assert res_deny1["ok"] is False and res_deny1["error"] == "owner_acl_denied"

        owner_no_at_group = _make_ctx(
            inbound=[_inbound(sender_id=OWNER_QQ, sender_role="owner", text="记住测试规则", mentions_bot=False)]
        )
        res_deny2 = mem.upsert_owner_pinned(owner_no_at_group, "测试规则")
        assert res_deny2["ok"] is False and res_deny2["reason"] == "group_owner_must_mention_bot"

        # --- C4 ACL Positive: Group owner + @bot ---
        owner_group_ctx = _make_ctx(
            inbound=[_inbound(msg_id="m_pin_1", sender_id=OWNER_QQ, sender_role="owner", text="@FishBot 记住小蓝鱼代指FishBot", mentions_bot=True)]
        )
        res_ok = mem.upsert_owner_pinned(owner_group_ctx, f"当主人说“小蓝鱼”时，代指FishBot({BOT_QQ})", alias="小蓝鱼")
        assert res_ok["ok"] is True
        assert res_ok["verified_readback"] is True
        assert res_ok["session_key"] == f"group:{GROUP_ID}"

        hits_same = mem.match_exact_aliases(
            f"group:{GROUP_ID}",
            [_inbound(sender_id=HUMAN_A, sender_role="human", text="小蓝鱼今天在干嘛")],
        )
        assert any("小蓝鱼" in h for h in hits_same)
        hits_other = mem.match_exact_aliases(
            "group:999999999",
            [_inbound(sender_id=HUMAN_A, sender_role="human", text="小蓝鱼今天在干嘛")],
        )
        assert not any("小蓝鱼" in h for h in hits_other)

        # --- C4 ACL Positive: Private owner needs NO @bot ---
        owner_priv_ctx = _make_ctx(
            session_key=f"private:{OWNER_QQ}",
            inbound=[_inbound(msg_id="m_priv_1", session_key=f"private:{OWNER_QQ}", sender_id=OWNER_QQ, sender_role="owner", text="记住我喜欢喝美式", mentions_bot=False)],
        )
        res_priv = mem.upsert_owner_pinned(owner_priv_ctx, "主人喜欢喝冰美式", alias="美式")
        assert res_priv["ok"] is True and res_priv["verified_readback"] is True

        # --- Layer 2 Hybrid Vector + Bi-temporal ---
        now = time.time()
        f1 = mem.upsert_fact(
            content="橘猫最喜欢晒太阳",
            session_key=f"group:{GROUP_ID}",
            authority="direct_user",
            valid_from=now - 100,
            valid_to=None,
            vector=[1.0, 0.0, 0.0, 0.0],
        )
        mem.upsert_fact(
            content="过期的历史传闻",
            session_key=f"group:{GROUP_ID}",
            authority="unverified_chatter",
            valid_from=now - 500,
            valid_to=now - 10,
            vector=[0.9, 0.1, 0.0, 0.0],
        )
        sem_hits = await mem.search_async("semantic_query_cat", session_key=f"group:{GROUP_ID}", as_of=now)
        assert sem_hits and sem_hits[0]["id"] == f1["entry_id"]
        assert all("过期的历史传闻" not in h["content"] for h in sem_hits)

        # FTS5-only graceful fallback when embedding_client=None
        mem_fts_only = MemoryEngine(db, embedding_client=None)
        fts_hits = await mem_fts_only.search_async("晒太阳", session_key=f"group:{GROUP_ID}", as_of=now)
        assert any(h["id"] == f1["entry_id"] for h in fts_hits)

        assert mem.retract_entry(f1["entry_id"], reason="outdated") is True
        after_retract = await mem.search_async("橘猫", session_key=f"group:{GROUP_ID}")
        assert all(h["id"] != f1["entry_id"] for h in after_retract)

        # --- C5 Non-blocking person profile & manual_override precedence + SWR stale queue ---
        mem.upsert_person_profile(
            person_id="p_owner",
            user_id=OWNER_QQ,
            canonical_name="Owner",
            profile_text="自动生成的旧画像",
            manual_override="主人手工置顶画像：偏爱简洁技术回复",
            aliases=["老大"],
            ttl_seconds=60.0,
        )
        with db.transaction() as conn:
            conn.execute("UPDATE person_profiles SET expires_at = ? WHERE person_id = 'p_owner'", (time.time() - 5,))

        t0 = time.perf_counter()
        prof = await mem.get_person_profile_fast("老大", timeout_s=1.5)
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.5
        assert prof is not None
        assert prof["user_id"] == OWNER_QQ
        assert prof["effective_profile"] == "主人手工置顶画像：偏爱简洁技术回复"
        assert prof["stale"] is True
        assert "p_owner" in mem.pop_stale_profile_ids()


# ----------------------------------------------------------------------
# 5. EmojiStore C7 Canonical Dedup, Banned Guard & Visual Collage
# ----------------------------------------------------------------------


def test_emoji_store_c7_dedup_banned_guard_and_collage(tmp_path: Path) -> None:
    png_a = _make_png((10, 120, 220), comment="upload-1")
    png_b = _make_png((10, 120, 220), comment="upload-2-different-meta")
    assert content_fingerprint(png_a).fingerprint == content_fingerprint(png_b).fingerprint

    jpg_0 = _make_jpeg_with_exif_orientation((220, 80, 50), 0)
    jpg_1 = _make_jpeg_with_exif_orientation((220, 80, 50), 1)
    jpg_6 = _make_jpeg_with_exif_orientation((220, 80, 50), 6)
    assert content_fingerprint(jpg_0).fingerprint == content_fingerprint(jpg_1).fingerprint
    assert content_fingerprint(jpg_0).fingerprint != content_fingerprint(jpg_6).fingerprint

    gif_fast = _make_gif([100, 100])
    gif_slow = _make_gif([250, 250])
    assert content_fingerprint(gif_fast).fingerprint != content_fingerprint(gif_slow).fingerprint

    with HarnessDB(tmp_path / "emoji.db") as db:
        store = EmojiStore(db, tmp_path / "emojis")
        r1 = store.ingest(png_a, description="开心,猫猫", is_registered=True)
        assert r1.status == "created"
        r2 = store.ingest(png_b, description="重复上传")
        assert r2.status == "duplicate"
        assert r2.emoji["emoji_id"] == r1.emoji["emoji_id"]

        banned = store.toggle_ban(r1.emoji["emoji_id"], True)
        assert banned is not None and banned["is_banned"] is True and banned["is_registered"] is False
        r3 = store.ingest(_make_png((10, 120, 220), comment="reencoded-bypass"), is_registered=True)
        assert r3.status == "banned_duplicate"
        assert r3.emoji["is_banned"] is True and r3.emoji["is_registered"] is False

        store.ingest(jpg_1, description="震惊,红温", is_registered=True)
        store.ingest(gif_fast, description="打滚,开心", is_registered=True)
        collage = store.render_emoji_catalog_collage(registered_only=True, page=1, page_size=25)
        assert len(collage["items"]) == 2
        assert collage["image_b64"] is not None
        decoded = base64.b64decode(collage["image_b64"])
        with Image.open(io.BytesIO(decoded)) as im:
            assert im.format == "PNG"
            assert im.width > 100 and im.height > 100


# ----------------------------------------------------------------------
# 6. Synthetic Optional MaiBot Importer & Strict Idempotency
# ----------------------------------------------------------------------


def test_synthetic_maibot_importer_and_idempotency(tmp_path: Path) -> None:
    fixture_root = _build_synthetic_maibot_fixture(tmp_path / "synthetic_maibot")

    with HarnessDB(tmp_path / "migrated.db") as db:
        emoji_store = EmojiStore(db, tmp_path / "migrated_emojis")
        report1 = migrate_from_maibot(db, emoji_store, maibot_dir=fixture_root, copy_emojis=True)

        assert report1.maibot_db_found is True
        assert report1.memorix_db_found is True
        assert report1.chat_sessions_mapped == 2
        assert report1.pinned_facts_migrated == 1
        assert report1.paragraphs_migrated == 3
        assert report1.vectors_imported == 3
        assert report1.vector_dimension == 8
        assert report1.fact_claims_migrated == 1
        assert report1.episodes_migrated == 1
        assert report1.person_profiles_migrated == 2
        assert report1.person_profiles_with_qq == 2
        assert report1.person_snapshots_migrated == 1
        assert report1.person_aliases_migrated == 1
        assert report1.emojis_scanned == 3
        assert report1.emojis_created == 2
        assert report1.emojis_deduped == 1

        counts_after_first = db.get_counts()

        mem = MemoryEngine(db)
        pinned = mem.list_pinned_facts(f"group:{GROUP_ID}")
        assert len(pinned) == 1
        assert "小蓝鱼" in pinned[0].content
        assert pinned[0].key == "小蓝鱼"

        owner_prof = mem.get_person_profile(OWNER_QQ)
        assert owner_prof is not None
        assert owner_prof["user_id"] == OWNER_QQ
        assert owner_prof["profile_version"] == 2
        assert "手动覆盖" in owner_prof["effective_profile"]

        # Second run MUST be strictly idempotent!
        report2 = migrate_from_maibot(db, emoji_store, maibot_dir=fixture_root, copy_emojis=True)
        counts_after_second = db.get_counts()
        assert report2.emojis_created == 0
        assert counts_after_second == counts_after_first


# ----------------------------------------------------------------------
# 7. Standalone Web Search Backends & SSRF-Safe Web Fetch
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_standalone_web_search_backends_and_ssrf_fetch() -> None:
    # 1. Tavily
    def tavily_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        assert body["api_key"] == "TAVILY_TEST_KEY"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "Tavily Doc", "url": "https://docs.example.org/tavily", "content": "Tavily snippet"}
                ]
            },
        )

    tav_rows = await search_tavily("python", 3, api_key="TAVILY_TEST_KEY", transport=httpx.MockTransport(tavily_handler))
    assert len(tav_rows) == 1 and tav_rows[0]["url"] == "https://docs.example.org/tavily"

    # 2. Exa
    def exa_handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("x-api-key") == "EXA_TEST_KEY"
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Exa Paper",
                        "url": "https://papers.example.org/1",
                        "highlights": ["First highlight", "Second highlight"],
                    }
                ]
            },
        )

    exa_rows = await search_exa("llm", 3, api_key="EXA_TEST_KEY", transport=httpx.MockTransport(exa_handler))
    assert len(exa_rows) == 1 and "First highlight" in exa_rows[0]["snippet"]

    # 3. SearXNG
    def searx_handler(req: httpx.Request) -> httpx.Response:
        assert req.url.params.get("format") == "json"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"title": "SearX Result", "url": "https://searx.example.org/res", "content": "Self-hosted search"}
                ]
            },
        )

    sx_rows = await search_searxng(
        "fishharness", 3, base_url="http://searx.local.test:8080", transport=httpx.MockTransport(searx_handler)
    )
    assert len(sx_rows) == 1 and sx_rows[0]["title"] == "SearX Result"

    # 4. Keyless DuckDuckGo HTML parsing + redirect unwrapping
    ddg_html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F&amp;rut=1">Python 3 Docs</a>
        <a class="result__snippet">Official Python documentation and tutorials.</a>
      </div>
    </body></html>
    """
    parsed_ddg = parse_duckduckgo_html(ddg_html)
    assert len(parsed_ddg) == 1
    assert parsed_ddg[0]["url"] == "https://docs.python.org/3/"
    assert "Official Python" in parsed_ddg[0]["snippet"]

    ddg_rows = await search_duckduckgo_html(
        "python docs",
        3,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=ddg_html)),
    )
    assert len(ddg_rows) == 1 and ddg_rows[0]["url"] == "https://docs.python.org/3/"

    # 5. SSRF URL & DNS validation blocks loopback, private, link-local, non-standard ports, and private redirects!
    for bad_url in (
        "http://127.0.0.1/admin",
        "http://localhost/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/router",
        "http://[::1]/loopback",
        "https://example.com:8443/nonstd",
        "file:///etc/passwd",
        "http://user:pass@example.com/",
    ):
        with pytest.raises(SSRFBlockedError):
            validate_public_url(bad_url)

    async def public_resolver(host: str, port: int) -> list[str]:
        del host, port
        return ["93.184.216.34"]

    async def private_dns_resolver(host: str, port: int) -> list[str]:
        del host, port
        raise SSRFBlockedError("ssrf_private_ip", "DNS rebinding to 127.0.0.1")

    with pytest.raises(SSRFBlockedError):
        await fetch_public_url(
            "https://rebind.example.com/",
            resolver=private_dns_resolver,
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="nope")),
        )

    # Redirect to private IP MUST be blocked!
    with pytest.raises(SSRFBlockedError):
        await fetch_public_url(
            "https://public.example.com/start",
            resolver=public_resolver,
            transport=httpx.MockTransport(
                lambda _req: httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
            ),
        )

    # Valid public HTML fetch strips scripts/styles and extracts readable text + links
    sample_html = """
    <html><head><title>Sample Page</title><style>body{color:red}</style></head>
    <body>
      <script>alert('hidden')</script>
      <h1>Hello FishHarness</h1>
      <p>Clean readable body paragraph.</p>
      <a href="/guide">Guide Link</a>
    </body></html>
    """
    fetched = await fetch_public_url(
        "https://public.example.com/home",
        resolver=public_resolver,
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, text=sample_html, headers={"content-type": "text/html; charset=utf-8"})
        ),
    )
    assert fetched["title"] == "Sample Page"
    assert "Hello FishHarness" in fetched["content"]
    assert "alert('hidden')" not in fetched["content"]
    assert "https://public.example.com/guide" in fetched["links"]
    assert extract_readable_html("<p>OK</p>", base_url="https://example.org")["content"] == "OK"


# ----------------------------------------------------------------------
# 8. Generalized OpenAI-Compatible Image Gen & OpenAI / MiMo TTS Wire Tests
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generalized_image_gen_and_tts_providers() -> None:
    png_raw = _make_png((90, 160, 240), size=(32, 32), comment="meta-to-strip")
    png_b64 = base64.b64encode(png_raw).decode("ascii")

    # 1. Image generation with inline b64_json strips PNG metadata cleanly
    img_from_b64 = await generate_openai_compatible_image(
        "cute pixel fish",
        api_key="IMG_TEST_KEY",
        base_url="https://api.openai.com/v1",
        model="gpt-image-1",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [{"b64_json": png_b64}]})
        ),
    )
    with Image.open(io.BytesIO(img_from_b64)) as im:
        assert im.format == "PNG"
        assert "Comment" not in im.info

    # 2. Image generation returning remote URL downloads cleanly via url_downloader without leaking api_key
    seen_urls: list[str] = []

    async def fake_dl(url: str) -> bytes:
        seen_urls.append(url)
        return png_raw

    img_from_url = await generate_openai_compatible_image(
        "cute pixel fish",
        api_key="IMG_TEST_KEY",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"data": [{"url": "https://cdn.example.org/fish.png"}]})
        ),
        url_downloader=fake_dl,
    )
    assert seen_urls == ["https://cdn.example.org/fish.png"]
    assert len(img_from_url) > 20

    # 3. Image generation returning private SSRF URL MUST be rejected!
    with pytest.raises(ImageGenerationError) as img_exc:
        await generate_openai_compatible_image(
            "cute pixel fish",
            api_key="IMG_TEST_KEY",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"data": [{"url": "http://127.0.0.1/internal.png"}]})
            ),
        )
    assert str(img_exc.value) == "untrusted_image_url"

    # 4. OpenAI /audio/speech TTS
    wav_raw = _make_pcm_wav(0.15)
    oai_audio = await synthesize_openai_speech(
        "你好世界",
        api_key="TTS_TEST_KEY",
        base_url="https://api.openai.com/v1",
        model="gpt-4o-mini-tts",
        voice="alloy",
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=wav_raw)),
    )
    validate_pcm_wav(oai_audio)

    # 5. MiMo chat/completions WAV TTS
    wav_b64 = base64.b64encode(wav_raw).decode("ascii")
    mimo_audio = await synthesize_mimo_wav(
        "你好世界",
        api_key="TTS_TEST_KEY",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"choices": [{"message": {"audio": {"data": wav_b64}}}]})
        ),
    )
    validate_pcm_wav(mimo_audio)


# ----------------------------------------------------------------------
# 9. Static ToolRegistry, Parallel Read-Only Dispatch & Builtin Tools
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_registry_frozen_and_parallel_readonly_dispatch(tmp_path: Path) -> None:
    with HarnessDB(tmp_path / "reg.db") as db:
        tr_store = ToolResultStore(db, preview_chars=300)
        reg = ToolRegistry(tool_result_store=tr_store, max_inline_chars=300)

        active = 0
        peak_active = 0
        order_log: list[str] = []

        async def slow_read(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
            nonlocal active, peak_active
            del ctx
            active += 1
            peak_active = max(peak_active, active)
            await asyncio.sleep(0.08)
            active -= 1
            tag = str(args.get("tag", ""))
            return ToolExecutionResult(tool_call_id="", name="slow_read", output=f"read:{tag}")

        async def big_read(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
            del args, ctx
            return ToolExecutionResult(tool_call_id="", name="big_read", output="X" * 1200)

        async def serial_write(args: dict[str, Any], ctx: ToolContext) -> ToolExecutionResult:
            del ctx
            tag = str(args.get("tag", ""))
            order_log.append(f"start:{tag}")
            await asyncio.sleep(0.02)
            order_log.append(f"end:{tag}")
            return ToolExecutionResult(tool_call_id="", name="serial_write", output=f"write:{tag}")

        reg.register(LLMToolSpec(name="slow_read", description="r", parameters={"type": "object"}, read_only=True), slow_read)
        reg.register(LLMToolSpec(name="big_read", description="b", parameters={"type": "object"}, read_only=True), big_read)
        reg.register(LLMToolSpec(name="serial_write", description="w", parameters={"type": "object"}, read_only=False), serial_write)
        reg.freeze()

        with pytest.raises(RuntimeError):
            reg.register(LLMToolSpec(name="late", description="x", parameters={"type": "object"}), serial_write)

        ctx = _make_ctx()
        calls = [
            LLMToolCall(id="c1", name="slow_read", arguments='{"tag":"A"}'),
            LLMToolCall(id="c2", name="serial_write", arguments='{"tag":"W1"}'),
            LLMToolCall(id="c3", name="slow_read", arguments='{"tag":"B"}'),
            LLMToolCall(id="c4", name="big_read", arguments="{}"),
            LLMToolCall(id="c5", name="serial_write", arguments='{"tag":"W2"}'),
        ]
        t0 = time.perf_counter()
        results = await reg.execute_batch(calls, ctx)
        elapsed = time.perf_counter() - t0

        assert [r.tool_call_id for r in results] == ["c1", "c2", "c3", "c4", "c5"]
        assert peak_active >= 2
        assert elapsed < 0.22
        assert order_log == ["start:W1", "end:W1", "start:W2", "end:W2"]
        assert len(results[3].output) <= 300
        assert results[3].payload and results[3].payload.get("spooled_result_id")


@pytest.mark.asyncio
async def test_builtin_actions_media_web_and_subagent(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, outbound_enabled=True)
    with HarnessDB(tmp_path / "tools.db") as db:
        emoji_store = EmojiStore(db, tmp_path / "emojis")
        tr_store = ToolResultStore(db)
        mem = MemoryEngine(db)

        good_emoji = emoji_store.ingest(_make_png((40, 200, 140)), description="开心,点赞", is_registered=True).emoji
        bad_emoji = emoji_store.ingest(_make_png((200, 20, 20)), description="禁止", is_banned=True).emoji

        synth_calls: list[dict[str, Any]] = []

        async def fake_voice(**kwargs: Any) -> bytes:
            synth_calls.append(kwargs)
            return _make_pcm_wav(0.15)

        img_gen_calls: list[str] = []

        async def fake_image_gen(prompt: str) -> bytes:
            img_gen_calls.append(prompt)
            return _make_png((120, 90, 220), size=(64, 64), comment="provider-meta")

        fetch_active = 0
        fetch_peak = 0

        async def fake_search(query: str, limit: int) -> list[dict[str, Any]]:
            return [
                {
                    "title": "Official Release Notes",
                    "url": "https://example.org/release",
                    "snippet": f"Semantic answer for {query}",
                }
            ][:limit]

        async def fake_fetch(url: str, max_chars: int) -> dict[str, Any]:
            nonlocal fetch_active, fetch_peak
            fetch_active += 1
            fetch_peak = max(fetch_peak, fetch_active)
            await asyncio.sleep(0.06)
            fetch_active -= 1
            return {
                "url": url,
                "title": f"Title for {url}",
                "content": f"Body content from {url}"[:max_chars],
                "links": [],
                "truncated": False,
                "fetched_at": "2026-12-15T12:00:00Z",
            }

        class _FakeSubagentProvider:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            async def chat(
                self,
                messages: Sequence[LLMMessage],
                *,
                tools: Sequence[LLMToolSpec] | None = None,
                effort: Any = "high",
                max_tokens: int = 4096,
                lane: Any = "foreground",
                **kwargs: Any,
            ) -> LLMResponse:
                del max_tokens, kwargs
                self.calls.append(
                    {
                        "effort": effort,
                        "lane": lane,
                        "tool_names": [t.name for t in (tools or [])],
                        "messages": list(messages),
                    }
                )
                if len(self.calls) == 1:
                    return LLMResponse(
                        content="",
                        reasoning_content="需要联网查询验证",
                        tool_calls=[
                            LLMToolCall(id="sub_1", name="web_search", arguments='{"query":"DeepSeek release"}')
                        ],
                        usage=LLMUsage(prompt_tokens=100, completion_tokens=30, reasoning_tokens=15),
                    )
                assert any(m.role == "assistant" and m.reasoning_content == "需要联网查询验证" for m in messages)
                return LLMResponse(
                    content="已核查确认：来源 https://example.org/release 证实了结论。",
                    reasoning_content="已拿到检索结果，可以总结",
                    tool_calls=[],
                    usage=LLMUsage(prompt_tokens=200, completion_tokens=40, reasoning_tokens=10),
                )

        sub_provider = _FakeSubagentProvider()
        registry = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=mem,
            emoji_store=emoji_store,
            tool_result_store=tr_store,
            provider=sub_provider,
            voice_synthesizer=fake_voice,
            image_generator=fake_image_gen,
            search_backends={"exa": fake_search},
            fetch_backend=fake_fetch,
            media_cache_dir=tmp_path / "media",
        )
        assert registry.is_frozen
        assert len(registry.specs()) == 15

        # --- emit_reply: tag sanitization + peer-bot guard ---
        ctx_peer = _make_ctx(
            inbound=[_inbound(msg_id="m_peer", sender_id=PEER_BOT_A, sender_role="peer_bot", text="beep")],
            peer_bot_msg_ids={"m_peer"},
        )
        r_bad_quote = await registry.execute(
            LLMToolCall(id="t1", name="emit_reply", arguments='{"bubbles":[{"text":"hi","quote_msg_id":"m_peer"}]}'),
            ctx_peer,
        )
        assert r_bad_quote.is_error is True and "peer_bot_target_forbidden" in r_bad_quote.output

        r_bad_at = await registry.execute(
            LLMToolCall(id="t2", name="emit_reply", arguments=json.dumps({"bubbles": [{"text": "hi", "at_user_ids": [PEER_BOT_A]}]})),
            ctx_peer,
        )
        assert r_bad_at.is_error is True and "peer_bot_target_forbidden" in r_bad_at.output

        r_tags = await registry.execute(
            LLMToolCall(id="t3", name="emit_reply", arguments='{"bubbles":[{"text":"<event id=\\"1\\">你好呀</event>"}]}'),
            _make_ctx(),
        )
        assert r_tags.is_error is False and r_tags.is_terminal is True
        assert r_tags.payload["bubbles"][0]["text"] == "你好呀"

        r_only_tags = await registry.execute(
            LLMToolCall(id="t4", name="emit_reply", arguments='{"bubbles":[{"text":"<sender>  </sender>"}]}'),
            _make_ctx(),
        )
        assert r_only_tags.is_error is True and r_only_tags.is_terminal is False

        # --- send_emoji: banned rejected, valid succeeds ---
        r_em_ban = await registry.execute(
            LLMToolCall(id="t5", name="send_emoji", arguments=json.dumps({"emoji_id": bad_emoji["emoji_id"]})),
            _make_ctx(outbound_enabled=True),
        )
        assert r_em_ban.is_error is True

        r_em_ok = await registry.execute(
            LLMToolCall(id="t6", name="send_emoji", arguments=json.dumps({"emoji_id": good_emoji["emoji_id"]})),
            _make_ctx(outbound_enabled=True),
        )
        assert r_em_ok.is_error is False and r_em_ok.is_terminal is True
        assert emoji_store.get(good_emoji["emoji_id"])["usage_count"] == 1

        # --- send_voice: shadow dry-run vs live synthesis ---
        r_v_shadow = await registry.execute(
            LLMToolCall(id="t7", name="send_voice", arguments='{"text":"晚上好呀"}'),
            _make_ctx(outbound_enabled=False),
        )
        assert r_v_shadow.is_error is False and r_v_shadow.payload["dry_run"] is True
        assert len(synth_calls) == 0

        r_v_live = await registry.execute(
            LLMToolCall(id="t8", name="send_voice", arguments='{"text":"晚上好呀","performance":"speech"}'),
            _make_ctx(outbound_enabled=True),
        )
        assert r_v_live.is_error is False and r_v_live.is_terminal is True
        assert len(synth_calls) == 1
        validate_pcm_wav(r_v_live.payload["voice_bytes"])
        assert Path(r_v_live.payload["voice_path"]).is_file()

        # --- show_emoji_list returns collage image attachment ---
        r_list = await registry.execute(
            LLMToolCall(id="t9", name="show_emoji_list", arguments='{"query":"开心"}'),
            _make_ctx(),
        )
        assert r_list.is_error is False
        assert len(r_list.image_attachments) == 1
        assert r_list.image_attachments[0].mime_type == "image/png"

        # --- crop_zoom returns cropped PNG attachment ---
        sample_b64 = base64.b64encode(_make_png((50, 80, 110), size=(100, 100))).decode("ascii")
        ctx_img = _make_ctx(
            inbound=[
                _inbound(
                    attachments=[
                        MediaAttachment(media_id="img_42", kind="image", mime_type="image/png", data_b64=sample_b64)
                    ]
                )
            ]
        )
        r_crop = await registry.execute(
            LLMToolCall(id="t10", name="crop_zoom", arguments='{"media_id":"img_42","x":0.2,"y":0.2,"width":0.5,"height":0.5}'),
            ctx_img,
        )
        assert r_crop.is_error is False
        assert len(r_crop.image_attachments) == 1

        # --- generate_image C8 batch-proof ACL + idempotency ledger ---
        ctx_non_owner_draw = _make_ctx(
            inbound=[_inbound(msg_id="m_h", sender_id=HUMAN_A, sender_role="human", text="@FishBot 画一只猫", mentions_bot=True)],
            outbound_enabled=True,
        )
        r_draw_deny = await registry.execute(
            LLMToolCall(id="t11", name="generate_image", arguments='{"prompt":"cute blue cat"}'),
            ctx_non_owner_draw,
        )
        assert r_draw_deny.is_error is True and "drawing_acl_denied" in r_draw_deny.output

        ctx_owner_no_intent = _make_ctx(
            inbound=[_inbound(msg_id="m_chat", sender_id=OWNER_QQ, sender_role="owner", text="@FishBot 今天天气不错", mentions_bot=True)],
            outbound_enabled=True,
        )
        r_draw_no_intent = await registry.execute(
            LLMToolCall(id="t12", name="generate_image", arguments='{"prompt":"cute blue cat"}'),
            ctx_owner_no_intent,
        )
        assert r_draw_no_intent.is_error is True and "no_drawing_request_in_inbound_batch" in r_draw_no_intent.output

        ctx_owner_draw = _make_ctx(
            inbound=[_inbound(msg_id="m_draw_1", sender_id=OWNER_QQ, sender_role="owner", text="@FishBot 帮我画一只蓝毛小猫", mentions_bot=True)],
            outbound_enabled=True,
        )
        r_draw_1 = await registry.execute(
            LLMToolCall(id="t13", name="generate_image", arguments='{"prompt":"anime blue cat sitting on window","reference_msg_id":"m_draw_1"}'),
            ctx_owner_draw,
        )
        assert r_draw_1.is_error is False
        assert r_draw_1.payload["status"] == "sent"
        assert Path(r_draw_1.payload["image_path"]).is_file()
        assert len(img_gen_calls) == 1

        r_draw_2 = await registry.execute(
            LLMToolCall(id="t14", name="generate_image", arguments='{"prompt":"anime blue cat sitting on window","reference_msg_id":"m_draw_1"}'),
            ctx_owner_draw,
        )
        assert r_draw_2.is_error is False
        assert r_draw_2.payload["status"] == "already_sent"
        assert len(img_gen_calls) == 1

        # --- web_search (no lexical rejection gate + secret query block) & parallel web_fetch ---
        r_ws_ok = await registry.execute(
            LLMToolCall(id="t15", name="web_search", arguments='{"query":"完全无字面重合的语义查询"}'),
            _make_ctx(),
        )
        assert r_ws_ok.is_error is False
        ws_data = json.loads(r_ws_ok.output)
        assert ws_data["count"] == 1

        # Construct secret-like query dynamically so source code never embeds a literal token regex.
        dyn_secret_query = ("sk-" + "a1b2c3d4" * 2) + " secret"
        r_ws_secret = await registry.execute(
            LLMToolCall(id="t16", name="web_search", arguments=json.dumps({"query": dyn_secret_query})),
            _make_ctx(),
        )
        assert r_ws_secret.is_error is True and "private_query_blocked" in r_ws_secret.output

        r_ssrf = await registry.execute(
            LLMToolCall(id="t17", name="web_fetch", arguments='{"url":"http://127.0.0.1:18001/api/health"}'),
            _make_ctx(),
        )
        assert r_ssrf.is_error is True

        fetch_calls = [
            LLMToolCall(id="f1", name="web_fetch", arguments='{"url":"https://alpha.example.com/a"}'),
            LLMToolCall(id="f2", name="web_fetch", arguments='{"url":"https://beta.example.com/b"}'),
            LLMToolCall(id="f3", name="web_fetch", arguments='{"url":"https://gamma.example.com/c"}'),
        ]
        f_results = await registry.execute_batch(fetch_calls, _make_ctx())
        assert all(not r.is_error for r in f_results)
        assert fetch_peak >= 2

        # --- spawn_subagent: isolated high/max loop with read-only tools only ---
        r_sub = await registry.execute(
            LLMToolCall(id="t18", name="spawn_subagent", arguments='{"task":"核查DeepSeek发布说明","effort":"max"}'),
            _make_ctx(),
        )
        assert r_sub.is_error is False
        sub_out = json.loads(r_sub.output)
        assert sub_out["ok"] is True
        assert sub_out["effort"] == "max"
        assert sub_out["rounds"] == 2
        assert sub_out["tool_calls_used"] == ["web_search"]
        assert "example.org/release" in sub_out["answer"]
        sub_tools = set(sub_provider.calls[0]["tool_names"])
        assert "web_search" in sub_tools and "memory_search" in sub_tools
        assert "emit_reply" not in sub_tools
        assert "memory_upsert" not in sub_tools
        assert "spawn_subagent" not in sub_tools


# ----------------------------------------------------------------------
# 10. Regression Tests for Seam Audit Fixes (A4, A1)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a4_generate_image_receipt_ledger_dedup_and_scheduler(tmp_path: Path) -> None:
    from fish_harness.llm.scheduler import ProviderConcurrencyScheduler

    cfg = _make_config(tmp_path, outbound_enabled=True)
    scheduler = ProviderConcurrencyScheduler(max_concurrency=3, default_provider_key="image_gen")

    with HarnessDB(tmp_path / "a4.db") as db:
        emoji_store = EmojiStore(db, tmp_path / "emojis")
        tr_store = ToolResultStore(db)
        mem = MemoryEngine(db)

        active_during_gen: list[int] = []

        async def fake_gen(prompt: str) -> bytes:
            del prompt
            active_during_gen.append(scheduler.snapshot("image_gen").active_fg)
            await asyncio.sleep(0.02)
            return _make_png((30, 120, 240), size=(64, 64))

        receipt_responses = iter(
            [
                {"status": "failed", "error": "onebot_send_error"},
                {"status": "blocked", "error": "session_not_allowed"},
                {"status": "sent", "msg_id": "qq_img_1"},
            ]
        )

        async def fake_send_image(ctx: ToolContext, path: Path, ref_msg_id: str | None) -> dict[str, Any]:
            del ctx, path, ref_msg_id
            return next(receipt_responses)

        registry = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=mem,
            emoji_store=emoji_store,
            tool_result_store=tr_store,
            image_generator=fake_gen,
            send_image_fn=fake_send_image,
            media_cache_dir=tmp_path / "media",
            scheduler=scheduler,
            scheduler_provider_key="image_gen",
        )

        ctx = _make_ctx(
            inbound=[_inbound(msg_id="m_draw_a4", sender_id=OWNER_QQ, sender_role="owner", text="@FishBot 画一只小蓝鱼", mentions_bot=True)],
            outbound_enabled=True,
        )
        call = LLMToolCall(
            id="img_1",
            name="generate_image",
            arguments='{"prompt":"cute anime little blue fish","reference_msg_id":"m_draw_a4"}',
        )

        r_fail = await registry.execute(call, ctx)
        assert r_fail.is_error is True
        fail_body = json.loads(r_fail.output)
        assert fail_body["delivered"] is False
        assert fail_body["delivery_status"] == "failed"
        ledger_row = db.connect().execute(
            "SELECT status FROM image_request_ledger WHERE request_key = ?",
            (fail_body["request_key"],),
        ).fetchone()
        assert ledger_row["status"] == "failed"

        r_blocked = await registry.execute(call, ctx)
        assert r_blocked.is_error is True
        assert json.loads(r_blocked.output)["delivery_status"] == "blocked"

        r_ok = await registry.execute(call, ctx)
        assert r_ok.is_error is False
        ok_body = json.loads(r_ok.output)
        assert ok_body["status"] == "sent"
        assert ok_body["delivered"] is True
        assert ok_body["already_delivered"] is True
        assert "请勿" in ok_body["note"] or "切勿" in ok_body["note"]
        assert active_during_gen == [1, 1, 1]
        snap = scheduler.snapshot("image_gen")
        assert snap.total_requests == 3
        assert snap.active_fg == 0

        delivered_path = ok_body["image_path"]
        r_emit = await registry.execute(
            LLMToolCall(
                id="emit_1",
                name="emit_reply",
                arguments=json.dumps({"bubbles": [{"text": "画好啦给你看~", "image_path": delivered_path}]}),
            ),
            ctx,
        )
        assert r_emit.is_error is False and r_emit.is_terminal is True
        assert r_emit.payload["bubbles"][0]["text"] == "画好啦给你看~"
        assert r_emit.payload["bubbles"][0]["image_path"] is None

        r_emit_img_only = await registry.execute(
            LLMToolCall(
                id="emit_2",
                name="emit_reply",
                arguments=json.dumps({"bubbles": [{"text": "", "image_path": delivered_path}]}),
            ),
            ctx,
        )
        assert r_emit_img_only.is_error is False and r_emit_img_only.is_terminal is True
        assert r_emit_img_only.payload["bubbles"] == []


@pytest.mark.asyncio
async def test_a1_send_voice_shadow_preview_and_schema(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, outbound_enabled=False)
    with HarnessDB(tmp_path / "a1.db") as db:
        emoji_store = EmojiStore(db, tmp_path / "emojis")
        tr_store = ToolResultStore(db)
        mem = MemoryEngine(db)
        registry = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=mem,
            emoji_store=emoji_store,
            tool_result_store=tr_store,
        )

        voice_spec = next(s for s in registry.specs() if s.name == "send_voice")
        assert "原生引用" in voice_spec.description
        assert "原生引用" in voice_spec.parameters["properties"]["reference_msg_id"]["description"]

        r_shadow = await registry.execute(
            LLMToolCall(id="v1", name="send_voice", arguments='{"text":"影子模式语音预览测试","reference_msg_id":"m1"}'),
            _make_ctx(outbound_enabled=False),
        )
        assert r_shadow.is_error is False and r_shadow.is_terminal is True
        body = json.loads(r_shadow.output)
        assert body["dry_run"] is True
        assert body["text_preview"] == "影子模式语音预览测试"
        assert r_shadow.payload["text_preview"] == "影子模式语音预览测试"


@pytest.mark.asyncio
async def test_emoji_multi_keyword_search_prefix_lookup_and_unfiltered_fallback(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, outbound_enabled=True)
    with HarnessDB(tmp_path / "emoji_fix.db") as db:
        emoji_store = EmojiStore(db, tmp_path / "emojis")
        tr_store = ToolResultStore(db)
        mem = MemoryEngine(db)

        e_relax = emoji_store.ingest(
            _make_png((20, 140, 210)),
            description="轻松绷住,憋笑,假装镇定",
            is_registered=True,
        ).emoji
        e_cat_relax = emoji_store.ingest(
            _make_png((210, 140, 20)),
            description="猫猫,轻松,卖萌",
            is_registered=True,
        ).emoji
        e_cat_unreg = emoji_store.ingest(
            _make_png((220, 40, 90)),
            description="奶凶,生气,猫猫咆哮",
            is_registered=False,
        ).emoji

        # 1. Exact AND match runs first when all tokens match one item.
        res_and = emoji_store.list_emojis(query="猫猫 卖萌", registered_only=True)
        assert res_and["total"] == 1
        assert res_and["items"][0]["emoji_id"] == e_cat_relax["emoji_id"]

        # 2. Multi-word query with no single full intersection falls back to ranked OR match.
        res_or = emoji_store.list_emojis(query="轻松 猫猫 抱头 打滚", registered_only=True)
        assert res_or["total"] == 2
        # Item matching 2 tokens ("轻松" + "猫猫") ranks ahead of item matching 1 token ("轻松").
        assert res_or["items"][0]["emoji_id"] == e_cat_relax["emoji_id"]
        assert res_or["items"][1]["emoji_id"] == e_relax["emoji_id"]

        # Unregistered single-token hit also works when registered_only=False.
        res_unreg = emoji_store.list_emojis(query="咆哮", registered_only=False)
        assert res_unreg["total"] == 1
        assert res_unreg["items"][0]["emoji_id"] == e_cat_unreg["emoji_id"]

        # 3. Unambiguous 8-char hex prefix lookup matches collage label `#idx <8-char>`.
        assert emoji_store.get(e_relax["emoji_id"][:8])["emoji_id"] == e_relax["emoji_id"]
        assert emoji_store.get(e_relax["emoji_id"][:4]) is None

        registry = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=mem,
            emoji_store=emoji_store,
            tool_result_store=tr_store,
        )

        # 4. show_emoji_list finds multi-keyword matches & falls back to unfiltered catalog when 0 hits.
        r_multi = await registry.execute(
            LLMToolCall(id="em_1", name="show_emoji_list", arguments='{"query":"轻松 猫猫 抱头 打滚","page":1}'),
            _make_ctx(),
        )
        assert r_multi.is_error is False
        multi_out = json.loads(r_multi.output)
        assert multi_out["total"] == 2
        assert multi_out["has_collage_image"] is True
        assert len(r_multi.image_attachments) == 1

        r_miss = await registry.execute(
            LLMToolCall(id="em_2", name="show_emoji_list", arguments='{"query":"完全不存在的词"}'),
            _make_ctx(),
        )
        assert r_miss.is_error is False
        miss_out = json.loads(r_miss.output)
        assert miss_out["fallback_unfiltered"] is True
        assert miss_out["has_collage_image"] is True
        assert len(miss_out["items"]) >= 2
        assert "emoji_id" in miss_out["note"]

        # 5. send_emoji accepts 8-char collage prefix and gives helpful hint on descriptive text.
        r_short = await registry.execute(
            LLMToolCall(id="em_3", name="send_emoji", arguments=json.dumps({"emoji_id": e_relax["emoji_id"][:8]})),
            _make_ctx(outbound_enabled=True),
        )
        assert r_short.is_error is False and r_short.is_terminal is True
        assert r_short.payload["emoji_id"] == e_relax["emoji_id"]

        r_bad = await registry.execute(
            LLMToolCall(id="em_4", name="send_emoji", arguments='{"emoji_id":"轻松 猫猫 抱头 打滚"}'),
            _make_ctx(outbound_enabled=True),
        )
        assert r_bad.is_error is True
        bad_out = json.loads(r_bad.output)
        assert bad_out["error"] == "invalid_emoji_id_format"
        assert "show_emoji_list" in bad_out["message"]
        assert isinstance(bad_out.get("suggested_candidates"), list)
        assert len(bad_out["suggested_candidates"]) >= 1


@pytest.mark.asyncio
async def test_generate_image_acl_in_batch_reason_and_cancel_cleanup(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, outbound_enabled=True)
    with HarnessDB(tmp_path / "draw_fix.db") as db:
        emoji_store = EmojiStore(db, tmp_path / "emojis")
        tr_store = ToolResultStore(db)
        mem = MemoryEngine(db)

        async def cancel_gen(prompt: str) -> bytes:
            del prompt
            raise asyncio.CancelledError()

        registry = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=mem,
            emoji_store=emoji_store,
            tool_result_store=tr_store,
            image_generator=cancel_gen,
            media_cache_dir=tmp_path / "media",
        )

        # Non-owner human in group WITH @bot and authentic in-batch reference_msg_id
        # must immediately report drawing_acl_denied_owner_or_at_bot_required (not missing ref).
        ctx_human = _make_ctx(
            inbound=[_inbound(msg_id="m_h_draw", sender_id=HUMAN_A, sender_role="human", text="@FishBot 画一个鹈鹕", mentions_bot=True)],
            outbound_enabled=True,
        )
        r_human = await registry.execute(
            LLMToolCall(id="d1", name="generate_image", arguments='{"prompt":"pelican on bike","reference_msg_id":"m_h_draw"}'),
            ctx_human,
        )
        assert r_human.is_error is True
        human_body = json.loads(r_human.output)
        assert human_body["error"] == "drawing_acl_denied"
        assert human_body["reason"] == "drawing_acl_denied_owner_or_at_bot_required"

        # Forged/absent reference_msg_id still reports reference_msg_not_authorized_in_current_batch.
        r_stale = await registry.execute(
            LLMToolCall(id="d2", name="generate_image", arguments='{"prompt":"pelican on bike","reference_msg_id":"stale_999"}'),
            ctx_human,
        )
        assert r_stale.is_error is True
        assert json.loads(r_stale.output)["reason"] == "reference_msg_not_authorized_in_current_batch"

        # Cancellation mid-generation propagates CancelledError and marks ledger failed (never stuck pending).
        ctx_owner = _make_ctx(
            inbound=[_inbound(msg_id="m_o_draw", sender_id=OWNER_QQ, sender_role="owner", text="@FishBot 画一只猫", mentions_bot=True)],
            outbound_enabled=True,
        )
        with pytest.raises(asyncio.CancelledError):
            await registry.execute(
                LLMToolCall(id="d3", name="generate_image", arguments='{"prompt":"cute blue cat","reference_msg_id":"m_o_draw"}'),
                ctx_owner,
            )
        rows = db.connect().execute("SELECT status, error FROM image_request_ledger").fetchall()
        assert len(rows) == 1
        assert rows[0]["status"] == "failed"
        assert rows[0]["error"] == "cancelled"


@pytest.mark.asyncio
async def test_yahoo_and_so360_search_parsers_retries_and_bot_challenge() -> None:
    yahoo_html = """
    <html><body>
      <div class="dd algo ad">
        <a data-matarget="algo" href="https://ads.example.com/ad"><h3>Sponsored Ad</h3></a>
        <div class="compText"><p>Ad text</p></div>
      </div>
      <div class="dd algo algo-sr">
        <div class="compTitle">
          <a data-matarget="algo" href="https://rd.search.yahoo.com/_ylt=1/RU=http%3A%2F%2F127.0.0.1%2Fadmin/RK=0">
            <div>127.0.0.1</div>
            <h3>Private SSRF</h3>
          </a>
        </div>
        <div class="compText"><p>Should be blocked</p></div>
      </div>
      <div class="dd fst algo algo-sr">
        <div class="compTitle">
          <a data-matarget="algo" href="https://rd.search.yahoo.com/_ylt=2/RU=https%3A%2F%2Fantigravity.google%2Fdocs%2Fcontext/RK=0">
            <div>antigravity.google › docs</div>
            <h3>Context windows | Google Antigravity</h3>
          </a>
        </div>
        <div class="compText"><p>Learn how <b>tokens</b> and context windows work.</p></div>
      </div>
    </body></html>
    """
    parsed_y = parse_yahoo_html(yahoo_html)
    assert len(parsed_y) == 1
    assert parsed_y[0]["url"] == "https://antigravity.google/docs/context"
    assert parsed_y[0]["title"] == "Context windows | Google Antigravity"
    assert "antigravity.google › docs" not in parsed_y[0]["title"]
    assert "Learn how tokens" in parsed_y[0]["snippet"]

    yahoo_calls = {"n": 0}

    def yahoo_handler(req: httpx.Request) -> httpx.Response:
        del req
        yahoo_calls["n"] += 1
        if yahoo_calls["n"] == 1:
            return httpx.Response(500, text="temporary error")
        return httpx.Response(200, text=yahoo_html)

    y_rows = await search_yahoo_html(
        "antigravity context",
        4,
        transport=httpx.MockTransport(yahoo_handler),
    )
    assert yahoo_calls["n"] == 2
    assert len(y_rows) == 1 and y_rows[0]["url"] == "https://antigravity.google/docs/context"

    so360_html = """
    <html><body>
      <ul>
        <li class="res-list">
          <style>.ads{display:none}</style>
          <script>var x=1;</script>
          <h3 class="res-title">
            <a href="https://www.so.com/link?m=opaque1" data-mdurl="http://192.168.1.1/login">Router Admin</a>
          </h3>
          <p class="res-desc">Private IP blocked</p>
        </li>
        <li class="res-list" data-result-type="richsum">
          <h3 class="res-title">
            <a href="https://www.so.com/link?m=opaque2" data-mdurl="https://docs.python.org/3.13/">Python <em>3.13</em> Docs</a>
          </h3>
          <div class="res-rich">
            <p class="res-desc">Official Python 3.13 release documentation.</p>
          </div>
        </li>
      </ul>
    </body></html>
    """
    parsed_so = parse_so360_html(so360_html)
    assert len(parsed_so) == 1
    assert parsed_so[0]["url"] == "https://docs.python.org/3.13/"
    assert parsed_so[0]["title"] == "Python 3.13 Docs"
    assert ".ads" not in parsed_so[0]["snippet"]
    assert "Official Python 3.13" in parsed_so[0]["snippet"]

    so_rows = await search_so360_html(
        "python 3.13",
        4,
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, text=so360_html)),
    )
    assert len(so_rows) == 1 and so_rows[0]["url"] == "https://docs.python.org/3.13/"

    with pytest.raises(SearchBackendError) as so_exc:
        await search_so360_html(
            "python",
            4,
            transport=httpx.MockTransport(lambda _req: httpx.Response(200, text="<html>antispider 安全验证</html>")),
        )
    assert so_exc.value.code == "so360_bot_challenge"
    assert so_exc.value.cooldown_s > 0

    with pytest.raises(SearchBackendError) as ddg_exc:
        await search_duckduckgo_html(
            "python",
            4,
            transport=httpx.MockTransport(lambda _req: httpx.Response(202, text="bots use DuckDuckGo too")),
        )
    assert ddg_exc.value.code == "duckduckgo_bot_challenge"
    assert ddg_exc.value.cooldown_s > 0


@pytest.mark.asyncio
async def test_web_search_fallback_cooldown_and_error_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fish_harness.tools.builtin_web as builtin_web

    cfg = _make_config(tmp_path)
    calls: list[str] = []

    async def fake_exa_mcp(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del query, max_results
        calls.append("exa")
        raise SearchBackendError("exa_mcp_http_429", cooldown_s=300.0)

    async def fake_yahoo(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del max_results
        calls.append("yahoo")
        return [{"title": f"Yahoo hit: {query}", "url": "https://example.org/y", "snippet": "Yahoo snippet"}]

    async def fake_so360(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del query, max_results
        calls.append("so360")
        return [{"title": "360 hit", "url": "https://example.org/so", "snippet": "360 snippet"}]

    async def fake_ddg(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del query, max_results
        calls.append("duckduckgo")
        raise SearchBackendError("duckduckgo_bot_challenge", cooldown_s=300.0)

    monkeypatch.setattr(builtin_web, "search_exa_mcp", fake_exa_mcp)
    monkeypatch.setattr(builtin_web, "search_yahoo_html", fake_yahoo)
    monkeypatch.setattr(builtin_web, "search_so360_html", fake_so360)
    monkeypatch.setattr(builtin_web, "search_duckduckgo_html", fake_ddg)

    with HarnessDB(tmp_path / "ws_fb.db") as db:
        reg = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=MemoryEngine(db),
            emoji_store=EmojiStore(db, tmp_path / "emojis"),
            tool_result_store=ToolResultStore(db),
            freeze=True,
        )
        ctx = _make_ctx(inbound=[_inbound(msg_id="m_ws_1", text="搜一下")], outbound_enabled=False)

        # Call 1: exa hits 429 cooldown -> falls back to yahoo and succeeds.
        r1 = await reg.execute(
            LLMToolCall(id="ws1", name="web_search", arguments=json.dumps({"query": "Antigravity context"})),
            ctx,
        )
        assert not r1.is_error
        p1 = json.loads(r1.output)
        assert p1["ok"] is True and p1["engine"] == "yahoo"
        assert calls == ["exa", "yahoo"]

        # Call 2: exa is cooled down -> skipped cleanly (0 calls to exa!), goes straight to yahoo.
        calls.clear()
        r2 = await reg.execute(
            LLMToolCall(id="ws2", name="web_search", arguments=json.dumps({"query": "Gemini 1M"})),
            ctx,
        )
        assert not r2.is_error
        p2 = json.loads(r2.output)
        assert p2["ok"] is True and p2["engine"] == "yahoo"
        assert calls == ["yahoo"]

        # All engines failing surfaces exact error codes instead of generic "RuntimeError".
        async def fail_yahoo(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            calls.append("yahoo")
            raise SearchBackendError("yahoo_http_503")

        async def fail_so360(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            calls.append("so360")
            raise SearchBackendError("so360_bot_challenge", cooldown_s=300.0)

        monkeypatch.setattr(builtin_web, "search_yahoo_html", fail_yahoo)
        monkeypatch.setattr(builtin_web, "search_so360_html", fail_so360)
        calls.clear()
        r3 = await reg.execute(
            LLMToolCall(id="ws3", name="web_search", arguments=json.dumps({"query": "failure codes"})),
            ctx,
        )
        assert r3.is_error is True
        p3 = json.loads(r3.output)
        assert p3["error"] == "search_failed_all_engines"
        attempt_map = {a["engine"]: a["error"] for a in p3["attempts"]}
        assert attempt_map["yahoo"] == "yahoo_http_503"
        assert attempt_map["so360"] == "so360_bot_challenge"
        assert attempt_map["duckduckgo"] == "duckduckgo_bot_challenge"
        assert attempt_map["exa"] == "cooldown_skipped"


def test_browser_bridge_unwrap_bing_url_and_executable_discovery(tmp_path: Path) -> None:
    encoded = base64.urlsafe_b64encode(b"https://antigravity.google/docs/learn/context-and-tokens/").decode("ascii").rstrip("=")
    tracked = f"https://www.bing.com/ck/a?!&&p=abc&u=a1{encoded}&ntb=1"
    assert unwrap_bing_url(tracked) == "https://antigravity.google/docs/learn/context-and-tokens/"

    invalid_b64 = "https://www.bing.com/ck/a?!&&u=a1%%%bad%%%"
    assert unwrap_bing_url(invalid_b64) == invalid_b64

    direct = "https://docs.python.org/3/"
    assert unwrap_bing_url(direct) == direct

    fake_exe = tmp_path / "msedge.exe"
    fake_exe.write_bytes(b"stub")
    assert find_local_browser_executable(str(fake_exe)) == fake_exe
    assert find_local_browser_executable(str(tmp_path / "missing_edge.exe")) is None


@pytest.mark.asyncio
async def test_edge_browser_bridge_search_priority_fallback_and_render_js(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fish_harness.tools.builtin_web as builtin_web

    calls: list[str] = []
    render_calls: list[str] = []
    edge_state = {"fail": False}

    class FakeBrowserBridge:
        async def search_bing(self, query: str, max_results: int = 6, *, timeout_s: float = 15.0) -> list[dict[str, Any]]:
            del max_results, timeout_s
            calls.append("edge")
            if edge_state["fail"]:
                raise SearchBackendError("edge_bot_challenge", cooldown_s=300.0)
            return [{"title": f"Edge result: {query}", "url": "https://antigravity.google/docs/", "snippet": "Rendered via Edge"}]

        async def render_page(self, url: str, max_chars: int = 8000, *, timeout_s: float = 20.0) -> dict[str, Any]:
            del max_chars, timeout_s
            render_calls.append(url)
            return {
                "url": url,
                "title": "SPA App",
                "content": "Rendered dynamic JS content",
                "links": ["https://spa.example.org/docs"],
                "truncated": False,
                "fetched_at": 1.0,
                "rendered_js": True,
            }

    async def fake_exa_mcp(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del query, max_results
        calls.append("exa")
        raise SearchBackendError("exa_mcp_http_429", cooldown_s=300.0)

    async def fake_yahoo(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del max_results
        calls.append("yahoo")
        return [{"title": f"Yahoo fallback: {query}", "url": "https://example.org/y", "snippet": "Yahoo snippet"}]

    async def fake_so360(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del query, max_results
        calls.append("so360")
        raise SearchBackendError("so360_bot_challenge", cooldown_s=300.0)

    async def fake_ddg(query: str, max_results: int, **_kwargs: Any) -> list[dict[str, Any]]:
        del query, max_results
        calls.append("duckduckgo")
        raise SearchBackendError("duckduckgo_bot_challenge", cooldown_s=300.0)

    monkeypatch.setattr(builtin_web, "search_exa_mcp", fake_exa_mcp)
    monkeypatch.setattr(builtin_web, "search_yahoo_html", fake_yahoo)
    monkeypatch.setattr(builtin_web, "search_so360_html", fake_so360)
    monkeypatch.setattr(builtin_web, "search_duckduckgo_html", fake_ddg)

    cfg = HarnessConfig(
        data_dir=tmp_path / "data_edge",
        web_search=WebSearchConfig(enabled=True, provider="edge", browser_enabled=True),
    )
    cfg.ensure_runtime_dirs()

    with HarnessDB(cfg.db_path) as db:
        reg = build_default_tool_registry(
            config=cfg,
            db=db,
            memory_engine=MemoryEngine(db),
            emoji_store=EmojiStore(db, cfg.emoji_dir),
            tool_result_store=ToolResultStore(db),
            browser_bridge=FakeBrowserBridge(),
            freeze=True,
        )
        ctx = _make_ctx(inbound=[_inbound(msg_id="m_edge_1", text="搜一下")], outbound_enabled=False)

        # 1. provider="edge" prioritizes edge first when healthy.
        r1 = await reg.execute(
            LLMToolCall(id="e1", name="web_search", arguments=json.dumps({"query": "Antigravity 1M"})),
            ctx,
        )
        assert not r1.is_error
        p1 = json.loads(r1.output)
        assert p1["ok"] is True and p1["engine"] == "edge"
        assert calls == ["edge"]

        # 2. When edge and exa hit cooldown errors, falls back to yahoo and cools down both.
        edge_state["fail"] = True
        calls.clear()
        r2 = await reg.execute(
            LLMToolCall(id="e2", name="web_search", arguments=json.dumps({"query": "Gemini 4"})),
            ctx,
        )
        assert not r2.is_error
        p2 = json.loads(r2.output)
        assert p2["ok"] is True and p2["engine"] == "yahoo"
        assert calls == ["edge", "exa", "yahoo"]

        # 3. Cooled-down edge and exa are skipped on the following auto call (0 calls to either).
        calls.clear()
        r3 = await reg.execute(
            LLMToolCall(id="e3", name="web_search", arguments=json.dumps({"query": "Python 3.13"})),
            ctx,
        )
        assert not r3.is_error
        p3 = json.loads(r3.output)
        assert p3["ok"] is True and p3["engine"] == "yahoo"
        assert calls == ["yahoo"]

        # 4. web_fetch(render_js=True) routes to bridge.render_page for public URLs.
        f1 = await reg.execute(
            LLMToolCall(id="f1", name="web_fetch", arguments=json.dumps({"url": "https://spa.example.org/app", "render_js": True})),
            ctx,
        )
        assert not f1.is_error
        fp1 = json.loads(f1.output)
        assert fp1["ok"] is True and fp1["rendered_js"] is True and "Rendered dynamic JS" in fp1["content"]
        assert render_calls == ["https://spa.example.org/app"]

        # 5. Private/loopback SSRF URL is blocked BEFORE render_page is ever invoked.
        render_calls.clear()
        f2 = await reg.execute(
            LLMToolCall(id="f2", name="web_fetch", arguments=json.dumps({"url": "http://127.0.0.1/secret", "render_js": True})),
            ctx,
        )
        assert f2.is_error is True
        assert json.loads(f2.output)["error"] == "url_blocked"
        assert render_calls == []

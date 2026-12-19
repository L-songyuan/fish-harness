"""A recall during vector generation must not leave any part of the extraction behind."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from fish_harness.app import FishHarnessApp
from fish_harness.config import HarnessConfig
from fish_harness.types import InboundEvent, LLMResponse, SessionEvent, SessionKey

SK = SessionKey.parse("group:300001")
UID = "500001"


def add_message(app, mid, text):
    event = InboundEvent(
        session_key=SK,
        sender_id=UID,
        msg_id=mid,
        event_id=mid,
        text=text,
        timestamp=1.0,
    )
    app.event_store.append(
        SessionEvent(
            session_key=SK,
            kind="inbound_batch",
            timestamp=1.0,
            payload={"turn_id": mid, "events": [event.model_dump()]},
        )
    )


@pytest.fixture
def offline(tmp_path):
    content = json.dumps(
        {
            "episode_summary": "周末去球馆",
            "claims": [
                {"fact_key": "sport", "value_text": "喜欢打羽毛球", "subject_uid": UID},
                {"fact_key": "location", "value_text": "周末常去北边球馆", "subject_uid": UID},
            ],
            "profile_updates": [{"user_id": UID, "summary_delta": "喜欢打羽毛球", "add_aliases": ["球友"]}],
        }
    )
    app = FishHarnessApp(
        HarnessConfig(data_dir=tmp_path),
        provider=SimpleNamespace(chat=AsyncMock(return_value=LLMResponse(content=content))),
        embedding_client=SimpleNamespace(embed_one=AsyncMock()),
        enable_scheduler=False,
        enable_sleep_time=False,
        enable_onebot=False,
        enable_update_check=False,
    )
    try:
        yield app
    finally:
        app.db.close()


async def test_recall_during_final_embedding_discards_profiles_facts_and_checkpoint(offline):
    add_message(offline, "11", "我喜欢打羽毛球，周末常去北边球馆")
    add_message(offline, "12", "下周有空吗")

    async def embed(text, *, lane):
        if text == "周末常去北边球馆":
            await offline._handle_onebot_recall(SK, "11", UID)
        return [0.6, 0.8]

    offline.embedding_client.embed_one.side_effect = embed
    daemon = offline.sleep_time_daemon
    with pytest.raises(ValueError, match="recall"):
        await daemon.consolidate_session(SK, force_compaction_check=False)
    assert offline.embedding_client.embed_one.await_count == 2
    assert offline.memory_engine.get_person_profile(UID) is None
    assert not offline.memory_engine.list_episodes(session_key=SK)
    for table in ("person_aliases", "session_person_profiles", "memory_entries", "memory_vectors", "memory_fts"):
        assert not offline.db.connect().execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()

    offline.provider.chat.return_value = LLMResponse(content='{"episode_summary":"下周安排"}')
    assert (await daemon.consolidate_session(SK, force_compaction_check=False))["consolidated"]
    transcript = offline.provider.chat.await_args.args[0][-1].content
    assert "下周有空吗" in transcript and "北边球馆" not in transcript


async def test_old_recall_beyond_prefix_allows_text_fallback_without_retry(offline):
    add_message(offline, "21", "我喜欢打羽毛球，周末常去北边球馆" + "甲" * 12000)
    add_message(offline, "22", "下一轮" + "乙" * 12000)
    add_message(offline, "23", "已撤回")
    await offline._handle_onebot_recall(SK, "23", UID)
    offline.embedding_client.embed_one.side_effect = [TimeoutError(), [0.6, 0.8]]
    result = await offline.sleep_time_daemon.consolidate_session(SK, force_compaction_check=False)
    assert "下一轮" not in offline.provider.chat.await_args.args[0][-1].content
    assert offline.embedding_client.embed_one.await_count == 2
    assert result["claims_added"] == 2 and result["claims_embedded_count"] == 1
    assert result["episodes_added"] == result["profiles_updated_count"] == 1

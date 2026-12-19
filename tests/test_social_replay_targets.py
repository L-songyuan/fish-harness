"""Check explicit addresses after tool validation, independent of message wording."""

import json
from pathlib import Path

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.llm.provider import LLMProviderError
from fish_harness.replay import MockReplayProvider, ReplayDataset, ReplayScenario, ShadowReplayRunner
from fish_harness.types import LLMResponse, LLMToolCall

DATASET = Path(__file__).resolve().parents[1] / "examples" / "social-targets.json"


def reply(*addresses):
    bubbles = [{"text": "任意内容", **address} for address in addresses]
    return LLMResponse(
        tool_calls=[LLMToolCall(id="reply", name="emit_reply", arguments=json.dumps({"bubbles": bubbles}))]
    )


async def test_isolated_same_group_context_and_explicit_addresses(tmp_path):
    dataset = ReplayDataset.load(DATASET)
    responses = iter(
        [
            reply({"at_user_ids": ["500001"]}),
            reply({"quote_msg_id": "b2"}, {}),
            LLMResponse(tool_calls=[LLMToolCall(id="quiet", name="stay_silent", arguments="{}")]),
        ]
    )
    provider = MockReplayProvider(responder=lambda *_: next(responses))
    card = await ShadowReplayRunner(HarnessConfig(data_dir=tmp_path), mock_provider=provider).run(dataset)
    prompts = [str(call["messages"]) for call in provider.calls]
    assert "接驳车" in prompts[0] and "场租" in prompts[1]
    assert "接驳车" not in prompts[1] and "任意内容" not in prompts[1]
    assert "场租" not in prompts[2]
    for sc, prompt in zip(dataset.scenarios, prompts):
        assert sc.scenario_id not in prompt
        assert "expect_quote_msg_id" not in prompt and "expect_reply_to_user_id" not in prompt
    assert card.results[0].at_user_ids == ["500001"]
    assert card.results[1].quoted_msg_ids == ["b2"]
    assert card.target_counts == {"correct_target": 2}
    assert card.participation_counts == {"correct_reply": 2, "correct_silence": 1}
    assert card.silent_turns == 1 and card.kv_cache_warm_hit_ratio == 0


async def test_wrong_user_stale_quote_and_empty_output(tmp_path):
    responses = iter(
        [
            reply({"quote_msg_id": "a1"}, {"at_user_ids": ["500002"]}),
            reply({"quote_msg_id": "b1"}),
            LLMResponse(),
        ]
    )
    provider = MockReplayProvider(responder=lambda *_: next(responses))
    runner = ShadowReplayRunner(HarnessConfig(data_dir=tmp_path), mock_provider=provider)
    card = await runner.run(ReplayDataset.load(DATASET))
    assert card.target_counts == {"wrong_target": 2}
    assert card.participation_counts == {"correct_reply": 2, "unresolved": 1}
    assert card.silent_turns == 0 and card.unresolved_turns == 1
    assert card.category_summary["group_ambient_banter"]["unresolved"] == 1
    assert "wrong_target=2" in card.to_markdown_summary()


async def test_dropped_quote_and_blocked_draft(tmp_path):
    responses = iter([reply({"quote_msg_id": "unknown"}), LLMResponse(content="草稿")])
    provider = MockReplayProvider(responder=lambda *_: next(responses))
    runner = ShadowReplayRunner(HarnessConfig(data_dir=tmp_path), mock_provider=provider)
    card = await runner.run(ReplayDataset.load(DATASET), limit=2)
    assert card.target_counts == {"missing_target": 1, "unresolved": 1}
    assert card.results[0].quoted_msg_ids == []
    assert card.silent_turns == 0 and card.unresolved_turns == 1


@pytest.mark.parametrize(
    "change",
    [
        {"trigger_batch": []},
        {"expect_reply": False},
        {"expect_quote_msg_id": "unknown"},
        {"expect_quote_msg_id": "a2"},
        {"expect_reply_to_user_id": "unknown"},
    ],
)
def test_inconsistent_labels_are_rejected(change):
    sc = ReplayDataset.load(DATASET).scenarios[0]
    with pytest.raises(ValueError):
        ReplayScenario.model_validate({**sc.model_dump(), **change})


async def test_silence_misses_target_while_provider_error_is_unresolved(tmp_path):
    responses = iter([LLMResponse(tool_calls=[LLMToolCall(id="quiet", name="stay_silent", arguments="{}")])])

    def responder(*_):
        if response := next(responses, None):
            return response
        raise LLMProviderError("synthetic provider failure")

    runner = ShadowReplayRunner(HarnessConfig(data_dir=tmp_path), mock_provider=MockReplayProvider(responder))
    card = await runner.run(ReplayDataset.load(DATASET), limit=2)
    assert card.target_counts == {"missed_reply": 1, "unresolved": 1}
    assert card.silent_turns == card.error_turns == 1
    assert card.unresolved_turns == 0

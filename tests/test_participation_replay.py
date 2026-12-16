"""Offline evaluation of whether to speak, independent of wording and latency."""

from pathlib import Path

import pytest

from fish_harness.config import HarnessConfig
from fish_harness.replay import MockReplayProvider, ReplayDataset, ReplayScenario, ShadowReplayRunner
from fish_harness.types import LLMResponse, LLMToolCall

DATASET = Path(__file__).resolve().parents[1] / "examples" / "group-participation.json"


async def test_replay_labels_do_not_enter_prompt_or_change_hard_checks(tmp_path):
    dataset = ReplayDataset.load(DATASET)
    provider = MockReplayProvider()
    runner = ShadowReplayRunner(HarnessConfig(data_dir=tmp_path), mock_provider=provider)
    card = await runner.run(dataset)

    # The stock mock replies to every human. It should fail both silence examples.
    assert card.participation_counts == {"correct_reply": 2, "unexpected_reply": 2, "correct_passive": 1}
    assert card.total_invariant_violations == 0 and len(provider.calls) == 4
    assert "unexpected_reply=2" in card.to_markdown_summary()
    for request, reason in zip(
        provider.calls, ["ambient_human_group", "at_bot", "ambient_human_group", "reply_to_bot"]
    ):
        tail = str(request["messages"][-1].content)
        assert f"trigger: {reason}" in tail
        assert "expect_reply" not in tail and "group_ambient_banter" not in tail


async def test_replay_separates_deliberate_silence_from_blocked_and_empty_output(tmp_path):
    dataset = ReplayDataset.load(DATASET)
    silent = LLMResponse(tool_calls=[LLMToolCall(id="quiet", name="stay_silent", arguments="{}")])
    responses = iter([silent, silent, LLMResponse(content="草稿"), LLMResponse()])
    provider = MockReplayProvider(responder=lambda *_: next(responses))
    runner = ShadowReplayRunner(HarnessConfig(data_dir=tmp_path), mock_provider=provider)
    card = await runner.run(dataset)
    assert [r.participation for r in card.results] == [
        "correct_silence",
        "missed_reply",
        "unresolved",
        "unresolved",
        "correct_passive",
    ]
    assert card.results[2].action_taken == "stay_silent_fallback_blocked"
    assert card.results[3].action_taken == "stay_silent_empty"


async def test_unlabeled_scenarios_stay_unscored_and_conflicting_labels_are_invalid(tmp_path):
    dataset = ReplayDataset.load(DATASET)
    first = dataset.scenarios[0]
    with pytest.raises(ValueError, match="both silence and a reply"):
        ReplayScenario.model_validate({**first.model_dump(), "expect_reply": True})
    first.expect_silent_or_passive = False
    runner = ShadowReplayRunner(HarnessConfig(data_dir=tmp_path))
    card = await runner.run(dataset, limit=1)
    assert card.participation_counts == {}
    assert card.results[0].participation is None

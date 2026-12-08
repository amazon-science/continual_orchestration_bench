# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.feedback import EpisodeFeedback
from continual_orchestration_bench.history import (
    DEFAULT_HISTORY_CHARACTERS_PER_TOKEN,
    EpisodeTranscript,
    FifoEpisodeHistory,
    JsonCharacterTokenEstimator,
    compact_transcript_from_messages,
    estimate_fixed_overhead_tokens,
)


class FixedEstimator:
    def estimate(self, value):
        del value
        return 10


class OversizedEstimator:
    def estimate(self, value):
        del value
        return 101


def _episode(index: int) -> EpisodeTranscript:
    return EpisodeTranscript(
        episode_index=index,
        messages=(
            {"role": "user", "content": [{"text": f"task-{index}"}]},
            {
                "role": "assistant",
                "content": [{"text": f"done-{index}"}],
            },
        ),
        feedback=EpisodeFeedback(strict_success=True),
    )


def test_fifo_evicts_only_complete_oldest_episodes() -> None:
    history = FifoEpisodeHistory(
        max_context_tokens=35,
        fixed_overhead_tokens=5,
        current_episode_reserve_tokens=10,
        estimator=FixedEstimator(),
    )

    first = history.append(_episode(0))
    second = history.append(_episode(1))
    third = history.append(_episode(2))

    assert first.retained_episode_ids == (0,)
    assert second.retained_episode_ids == (0, 1)
    assert third.evicted_episode_ids == (0,)
    assert third.retained_episode_ids == (1, 2)
    assert history.retained_episode_ids == (1, 2)

    messages = history.context_messages()
    rendered = str(messages)
    assert "task-0" not in rendered
    assert "task-1" in rendered
    assert "done-1" in rendered
    assert "episode_feedback" in rendered


def test_oversized_episode_is_not_partially_retained() -> None:
    history = FifoEpisodeHistory(
        max_context_tokens=120,
        fixed_overhead_tokens=10,
        current_episode_reserve_tokens=10,
        estimator=OversizedEstimator(),
    )

    result = history.append(_episode(0))

    assert result.appended_episode_retained is False
    assert result.retained_episode_ids == ()
    assert history.context_messages() == ()


def test_budget_reserves_fixed_and_current_episode_context() -> None:
    history = FifoEpisodeHistory(
        max_context_tokens=1000,
        fixed_overhead_tokens=300,
        current_episode_reserve_tokens=400,
    )

    assert history.history_token_budget == 300


def test_live_history_calibration_is_conservative() -> None:
    estimator = JsonCharacterTokenEstimator()

    assert estimator.characters_per_token == DEFAULT_HISTORY_CHARACTERS_PER_TOKEN
    assert estimate_fixed_overhead_tokens(158_724) == 77_148


def test_compact_transcript_excludes_tool_arguments_and_results() -> None:
    transcript = compact_transcript_from_messages(
        episode_index=4,
        messages=(
            {
                "role": "user",
                "content": [{"text": "Process the current records."}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "call-1",
                            "name": "google_sheets_find_many_rows",
                            "input": {"secret_entity": "do-not-retain"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": "call-1",
                            "content": [{"text": "private-result"}],
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"text": "Completed the requested updates."}],
            },
        ),
        feedback=EpisodeFeedback(strict_success=True),
    )

    rendered = str(transcript.context_messages())
    assert "google_sheets_find_many_rows" in rendered
    assert "Process the current records" in rendered
    assert "Completed the requested updates" in rendered
    assert "do-not-retain" not in rendered
    assert "private-result" not in rendered

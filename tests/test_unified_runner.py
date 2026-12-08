# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

from continual_orchestration_bench.candidate_capability_runner import (
    compile_unified_continual_episodes,
    run_unified_continual,
)
from continual_orchestration_bench.unified_continual import (
    UNIFIED_FAMILY_ORDER,
)


class FakeBedrockRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))
        return self.responses.pop(0)


def _final_response():
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Unable to complete."}],
            }
        },
        "stopReason": "end_turn",
        "usage": {"inputTokens": 100, "outputTokens": 20},
        "metrics": {"latencyMs": 5},
    }


def test_unified_runner_uses_one_interleaved_128_episode_stream(
    tmp_path,
) -> None:
    episodes = compile_unified_continual_episodes()

    assert len(episodes) == 128
    assert [episode.run_index for episode in episodes] == list(range(128))
    assert [episode.policy_version for episode in episodes[:64]] == ["A"] * 64
    assert [episode.policy_version for episode in episodes[64:]] == ["B"] * 64
    for start in range(0, 128, 8):
        assert {
            episode.family_id for episode in episodes[start : start + 8]
        } == set(UNIFIED_FAMILY_ORDER)

    output = tmp_path / "unified.json"
    bedrock = FakeBedrockRuntime(
        [_final_response(), _final_response()]
    )
    artifact, destination = run_unified_continual(
        episode_indices=(0, 64),
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert artifact["selection"]["run_indices"] == [0, 64]
    assert artifact["summary"]["pre_shock"]["episode_count"] == 1
    assert artifact["summary"]["post_shock"]["episode_count"] == 1
    assert artifact["tool_catalog"]["tool_count"] == 226
    assert all(
        len(request["toolConfig"]["tools"]) == 226
        for request in bedrock.requests
    )

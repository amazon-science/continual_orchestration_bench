# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

from continual_orchestration_bench.candidate_capability_runner import (
    compile_derived_shock_continual_episodes,
    run_derived_shock_continual,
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


def test_derived_shock_runner_keeps_experimental_arms_isolated(
    tmp_path,
) -> None:
    shock = compile_derived_shock_continual_episodes("shock")
    control = compile_derived_shock_continual_episodes("no_shock")

    assert len(shock) == len(control) == 32
    assert [episode.policy_version for episode in shock[:16]] == ["A"] * 16
    assert [episode.policy_version for episode in shock[16:24]] == ["B"] * 8
    assert [episode.policy_version for episode in shock[24:]] == ["C"] * 8
    assert [episode.policy_version for episode in control] == ["A"] * 32

    output = tmp_path / "derived-shock.json"
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(3)])
    artifact, destination = run_derived_shock_continual(
        experiment_arm="shock",
        episode_indices=(0, 16, 24),
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert artifact["stream"]["selected_experiment_arm"] == "shock"
    assert artifact["summary"]["pre_shock"]["episode_count"] == 1
    assert artifact["summary"]["post_shock"]["episode_count"] == 1
    assert artifact["summary"]["restoration"]["episode_count"] == 1
    assert artifact["tool_catalog"]["tool_count"] == 226
    assert all(
        len(request["toolConfig"]["tools"]) == 226
        for request in bedrock.requests
    )

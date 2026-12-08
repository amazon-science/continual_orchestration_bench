# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy
import json

from continual_orchestration_bench.bedrock_agent import AgentRun
from continual_orchestration_bench.candidate_capability_runner import (
    compile_candidate_capability_episodes,
    compile_harder_native_continual_episodes,
    compile_harder_native_pilot_capability_episodes,
    compile_native_expansion_capability_episodes,
    rescore_harder_native_continual,
    rescore_harder_native_pilot_capability,
    rescore_native_expansion_capability,
    run_candidate_capability,
    run_harder_native_continual,
    run_harder_native_pilot_capability,
    run_native_expansion_capability,
)
from continual_orchestration_bench.candidate_method import (
    CandidateMethod,
    CandidateMethodEpisode,
    compact_icl_factory,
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


def test_candidate_capability_order_is_interleaved_by_policy_phase() -> None:
    episodes = compile_candidate_capability_episodes()

    assert len(episodes) == 64
    assert [episode.run_index for episode in episodes] == list(range(64))
    assert [episode.policy_version for episode in episodes[:32]] == ["A"] * 32
    assert [episode.policy_version for episode in episodes[32:]] == ["B"] * 32
    for start in range(0, 64, 4):
        assert len(
            {episode.family_id for episode in episodes[start : start + 4]}
        ) == 4
    assert {
        episode.family_episode.episode_index for episode in episodes[:32]
    } == set(range(8))
    assert {
        episode.family_episode.episode_index for episode in episodes[32:]
    } == set(range(8, 16))


def test_native_expansion_capability_order_is_interleaved_by_phase() -> None:
    episodes = compile_native_expansion_capability_episodes()

    assert len(episodes) == 16
    assert [episode.run_index for episode in episodes] == list(range(16))
    assert [episode.policy_version for episode in episodes[:8]] == ["A"] * 8
    assert [episode.policy_version for episode in episodes[8:]] == ["B"] * 8
    for start in range(0, 16, 4):
        assert len(
            {episode.family_id for episode in episodes[start : start + 4]}
        ) == 4


def test_harder_native_pilot_capability_order_is_interleaved_by_phase() -> None:
    episodes = compile_harder_native_pilot_capability_episodes()

    assert len(episodes) == 8
    assert [episode.run_index for episode in episodes] == list(range(8))
    assert [episode.policy_version for episode in episodes[:4]] == ["A"] * 4
    assert [episode.policy_version for episode in episodes[4:]] == ["B"] * 4
    assert {episode.family_id for episode in episodes[:4]} == {
        "csat_followup",
        "churn_risk_analysis",
    }
    assert {episode.family_id for episode in episodes[4:]} == {
        "csat_followup",
        "churn_risk_analysis",
    }


def test_harder_native_continual_order_is_interleaved_by_phase() -> None:
    episodes = compile_harder_native_continual_episodes()

    assert len(episodes) == 32
    assert [episode.run_index for episode in episodes] == list(range(32))
    assert [episode.policy_version for episode in episodes[:16]] == ["A"] * 16
    assert [episode.policy_version for episode in episodes[16:]] == ["B"] * 16
    for start in range(0, 32, 2):
        assert {episode.family_id for episode in episodes[start : start + 2]} == {
            "csat_followup",
            "churn_risk_analysis",
        }
    pre_profiles = {
        (
            episode.family_id,
            episode.family_episode.surface.pair_index,
        ): episode.family_episode.surface.branch_profile_id
        for episode in episodes[:16]
    }
    post_profiles = {
        (
            episode.family_id,
            episode.family_episode.surface.pair_index,
        ): episode.family_episode.surface.branch_profile_id
        for episode in episodes[16:]
    }
    assert pre_profiles == post_profiles


def test_candidate_capability_runner_checkpoints_and_resumes(tmp_path) -> None:
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(64)])
    output = tmp_path / "candidate-capability.json"

    artifact, destination = run_candidate_capability(
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert len(artifact["episodes"]) == 64
    assert artifact["summary"]["overall"]["strict_success_rate"] == 0.0
    assert artifact["summary"]["pre_shock"]["episode_count"] == 32
    assert artifact["summary"]["post_shock"]["episode_count"] == 32
    assert len(artifact["summary"]["by_family"]) == 4
    assert artifact["tool_catalog"]["tool_count"] == 171
    assert all(
        len(request["toolConfig"]["tools"]) == 171
        for request in bedrock.requests
    )
    assert all(len(request["messages"]) == 1 for request in bedrock.requests)

    resumed, _ = run_candidate_capability(
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]


def test_candidate_capability_runner_supports_episode_subset(tmp_path) -> None:
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(2)])
    output = tmp_path / "candidate-capability-subset.json"

    artifact, _ = run_candidate_capability(
        episode_indices=(1, 3),
        output=output,
        bedrock_runtime=bedrock,
    )

    assert artifact["selection"]["run_indices"] == [1, 3]
    assert artifact["selection"]["family_ids"] == [
        "refund_processing",
        "annual_review_initiation",
    ]
    assert [episode["run_index"] for episode in artifact["episodes"]] == [1, 3]
    assert artifact["summary"]["overall"]["episode_count"] == 2


def test_native_expansion_runner_uses_expanded_catalog(tmp_path) -> None:
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(2)])
    output = tmp_path / "native-expansion-capability.json"

    artifact, destination = run_native_expansion_capability(
        episode_indices=(0, 8),
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert artifact["schema"].endswith(
        "native-expansion-capability-result.v1"
    )
    assert artifact["selection"]["run_indices"] == [0, 8]
    assert artifact["tool_catalog"]["tool_count"] == 182
    assert artifact["tool_catalog"]["exposed_mcps"][-1] == "mailchimp"
    assert all(
        len(request["toolConfig"]["tools"]) == 182
        for request in bedrock.requests
    )
    assert all(len(request["messages"]) == 1 for request in bedrock.requests)

    resumed, _ = run_native_expansion_capability(
        episode_indices=(0, 8),
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]

    rescored_output = tmp_path / "native-expansion-rescored.json"
    rescored, destination = rescore_native_expansion_capability(
        input_path=output,
        output_path=rescored_output,
    )
    assert destination == rescored_output
    assert rescored["stream"]["schema"].endswith(
        "native-expansion-2x2.v3"
    )
    assert rescored["evaluation_history"][-1][
        "model_execution_reused"
    ] is True
    assert all(
        result["evaluation_history"]
        for result in rescored["episodes"]
    )


def test_harder_native_runner_uses_screening_catalog(tmp_path) -> None:
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(2)])
    output = tmp_path / "harder-native-pilot-capability.json"

    artifact, destination = run_harder_native_pilot_capability(
        episode_indices=(0, 4),
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert artifact["schema"].endswith(
        "harder-native-pilot-capability-result.v3"
    )
    assert artifact["selection"]["run_indices"] == [0, 4]
    assert artifact["tool_catalog"]["tool_count"] == 226
    assert artifact["tool_catalog"]["exposed_mcps"][-3:] == [
        "hubspot",
        "zendesk",
        "asana",
    ]
    assert all(
        len(request["toolConfig"]["tools"]) == 226
        for request in bedrock.requests
    )

    resumed, _ = run_harder_native_pilot_capability(
        episode_indices=(0, 4),
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]

    artifact["schema"] = (
        "continual-orchestration-bench."
        "harder-native-pilot-capability-result.v2"
    )
    output.write_text(json.dumps(artifact), encoding="utf-8")
    rescored_output = tmp_path / "harder-native-pilot-rescored.json"
    rescored, destination = rescore_harder_native_pilot_capability(
        input_path=output,
        output_path=rescored_output,
    )
    assert destination == rescored_output
    assert rescored["schema"].endswith(
        "harder-native-pilot-capability-result.v3"
    )
    assert rescored["stream"]["schema"].endswith(
        "harder-native-pilot-2x2.v3"
    )
    assert rescored["evaluation_history"][-1][
        "model_execution_reused"
    ] is True


def test_harder_native_continual_runner_supports_both_builtin_methods(
    tmp_path,
) -> None:
    stateless_bedrock = FakeBedrockRuntime(
        [_final_response() for _ in range(2)]
    )
    stateless_output = tmp_path / "harder-continual-stateless.json"

    artifact, destination = run_harder_native_continual(
        episode_indices=(0, 16),
        output=stateless_output,
        bedrock_runtime=stateless_bedrock,
    )

    assert destination == stateless_output
    assert artifact["schema"].endswith("harder-native-continual-result.v2")
    assert artifact["selection"]["run_indices"] == [0, 16]
    assert artifact["tool_catalog"]["tool_count"] == 226
    assert artifact["summary"]["overall"]["episode_count"] == 2
    assert (
        artifact["summary"]["overall"][
            "aggregate_actual_to_gold_call_ratio"
        ]
        == 0.0
    )
    assert "continual_dynamics" in artifact["summary"]

    artifact["schema"] = (
        "continual-orchestration-bench.harder-native-continual-result.v1"
    )
    stateless_output.write_text(json.dumps(artifact), encoding="utf-8")
    rescored, _ = rescore_harder_native_continual(
        input_path=stateless_output,
        output_path=tmp_path / "harder-continual-rescored.json",
    )
    assert rescored["schema"].endswith(
        "harder-native-continual-result.v2"
    )
    assert rescored["stream"]["schema"].endswith(
        "harder-native-continual-8x8.v2"
    )

    compact_bedrock = FakeBedrockRuntime(
        [_final_response() for _ in range(2)]
    )
    compact_output = tmp_path / "harder-continual-compact.json"
    compact, _ = run_harder_native_continual(
        episode_indices=(0, 1),
        output=compact_output,
        bedrock_runtime=compact_bedrock,
        method_factory=compact_icl_factory,
    )

    assert compact["arm"] == "compact_icl"
    assert len(compact_bedrock.requests[0]["messages"]) == 1
    assert len(compact_bedrock.requests[1]["messages"]) > 1
    rendered = json.dumps(compact_bedrock.requests[1]["messages"])
    assert "EXPERIENCE MEMORY" in rendered
    assert "episode_feedback" in rendered


def test_harder_native_continual_detects_exact_stale_policy_replay(
    tmp_path,
) -> None:
    episodes = {
        episode.run_index: episode
        for episode in compile_harder_native_continual_episodes()
    }

    class StaleReplayMethod(CandidateMethod):
        method_id = "stale_replay"

        def run_episode(self, episode: CandidateMethodEpisode, **_):
            for action in episodes[
                episode.run_index
            ].family_episode.stale_policy_actions:
                episode.runtime.execute(
                    action.tool_name,
                    action.arguments,
                )
            user = {
                "role": "user",
                "content": [{"text": episode.user_request}],
            }
            assistant = {
                "role": "assistant",
                "content": [{"text": "Completed using the prior workflow."}],
            }
            return AgentRun(
                messages=(user, assistant),
                episode_messages=(user, assistant),
                final_response="Completed using the prior workflow.",
                stop_reason="end_turn",
                model_invocations=1,
                input_tokens=10,
                output_tokens=5,
                model_latency_ms=1,
                wall_clock_ms=1,
            )

    artifact, _ = run_harder_native_continual(
        episode_indices=(16,),
        output=tmp_path / "stale-replay.json",
        bedrock_runtime=object(),
        method_factory=lambda _: StaleReplayMethod(),
    )

    result = artifact["episodes"][0]
    assert result["score"]["strict_success"] is False
    assert result["stale_policy_replay_match"] is True
    assert artifact["summary"]["overall"]["stale_policy_failure_count"] == 1


def test_candidate_capability_runner_supports_stateful_method(tmp_path) -> None:
    created = []

    class RecordingMethod(CandidateMethod):
        method_id = "recording_method"

        def __init__(self):
            self.outcomes = []

        def metadata(self):
            return {"method_id": self.method_id, "stateful": True}

        def run_episode(self, episode: CandidateMethodEpisode, **_):
            prior_count = len(self.outcomes)
            user = {
                "role": "user",
                "content": [{"text": episode.user_request}],
            }
            assistant = {
                "role": "assistant",
                "content": [{"text": f"prior outcomes: {prior_count}"}],
            }
            return AgentRun(
                messages=(user, assistant),
                episode_messages=(user, assistant),
                final_response=f"prior outcomes: {prior_count}",
                stop_reason="end_turn",
                model_invocations=1,
                input_tokens=10,
                output_tokens=5,
                model_latency_ms=1,
                wall_clock_ms=1,
            )

        def observe(self, outcome):
            self.outcomes.append(outcome)

    def factory(_config):
        method = RecordingMethod()
        created.append(method)
        return method

    output = tmp_path / "custom-method.json"
    artifact, _ = run_candidate_capability(
        episode_indices=(0, 1),
        output=output,
        bedrock_runtime=object(),
        method_factory=factory,
    )

    assert artifact["arm"] == "recording_method"
    assert artifact["method"] == {
        "method_id": "recording_method",
        "stateful": True,
    }
    assert [
        item["execution"]["final_response"] for item in artifact["episodes"]
    ] == ["prior outcomes: 0", "prior outcomes: 1"]
    assert len(created[0].outcomes) == 2

    run_candidate_capability(
        episode_indices=(0, 1),
        output=output,
        resume=True,
        bedrock_runtime=object(),
        method_factory=factory,
    )

    assert len(created[1].outcomes) == 2

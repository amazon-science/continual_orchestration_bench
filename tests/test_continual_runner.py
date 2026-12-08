# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy
from itertools import pairwise

from continual_orchestration_bench.campaign import (
    CompiledCampaignEpisode,
    execute_campaign_gold_plan,
)
from continual_orchestration_bench.continual_aggregate import (
    aggregate_continual_analyses,
)
from continual_orchestration_bench.continual_aggregate_report import (
    render_continual_aggregate_report,
)
from continual_orchestration_bench.continual_analysis import (
    analyze_continual_result,
)
from continual_orchestration_bench.continual_report import (
    render_continual_report,
)
from continual_orchestration_bench.continual_runner import (
    run_continual_stream,
)
from continual_orchestration_bench.continual_stream import (
    FamilyStreams,
    compile_manifest_episode,
)
from continual_orchestration_bench.finance import (
    CompiledFinanceEpisode,
    execute_finance_gold_plan,
)
from continual_orchestration_bench.meeting import (
    CompiledMeetingEpisode,
    execute_meeting_gold_plan,
)
from continual_orchestration_bench.models import Arm
from continual_orchestration_bench.schedule import build_smoke_manifest
from continual_orchestration_bench.support import (
    CompiledSupportEpisode,
    execute_support_gold_plan,
)


class FakeBedrockRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))
        return self.responses.pop(0)


def _response(content, *, stop_reason):
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": content,
            }
        },
        "stopReason": stop_reason,
        "usage": {"inputTokens": 100, "outputTokens": 20},
        "metrics": {"latencyMs": 5},
    }


def _gold_runtime(episode):
    if isinstance(episode, CompiledCampaignEpisode):
        return execute_campaign_gold_plan(episode)
    if isinstance(episode, CompiledMeetingEpisode):
        return execute_meeting_gold_plan(episode)
    if isinstance(episode, CompiledFinanceEpisode):
        return execute_finance_gold_plan(episode)
    if isinstance(episode, CompiledSupportEpisode):
        return execute_support_gold_plan(episode)
    raise TypeError(type(episode))


def _gold_responses(episode, run_label):
    gold = _gold_runtime(episode)
    calls = [
        {
            "toolUse": {
                "toolUseId": f"{run_label}-{index}",
                "name": call.tool_name,
                "input": dict(call.arguments),
            }
        }
        for index, call in enumerate(gold.calls, start=1)
    ]
    return [
        _response(calls, stop_reason="tool_use"),
        _response(
            [{"text": "Operation completed."}],
            stop_reason="end_turn",
        ),
    ]


def test_shared_runner_executes_all_families_and_restores_history(tmp_path) -> None:
    manifest = build_smoke_manifest()
    streams = FamilyStreams.reference()
    selected = (0, 1, 2, 3)
    responses = []
    for episode_index in selected:
        episode = compile_manifest_episode(
            manifest.episodes[episode_index],
            streams,
        )
        for arm in Arm:
            responses.extend(
                _gold_responses(
                    episode,
                    f"{episode_index}-{arm.value}",
                )
            )
    bedrock = FakeBedrockRuntime(responses)
    output = tmp_path / "smoke.json"

    artifact, destination = run_continual_stream(
        manifest=manifest,
        streams=streams,
        episode_indices=selected,
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert artifact["paired_summary"]["paired_episode_count"] == 4
    assert artifact["paired_summary"]["icl_strict_success_gain"] == 0
    assert artifact["config"]["history_characters_per_token"] == 2.2
    assert artifact["config"]["history_fixed_overhead_tokens"] == 77_148
    for arm in Arm:
        episodes = artifact["arms"][arm.value]["episodes"]
        assert len(episodes) == 4
        assert all(item["score"]["strict_success"] for item in episodes)
        assert {
            item["stream_episode"]["family_id"] for item in episodes
        } == {
            episode.family_id
            for episode in manifest.episodes[:4]
        }

    icl = artifact["arms"][Arm.FLAT_ICL.value]["episodes"]
    assert icl[0]["history_before"]["history_token_budget"] == 72_852
    assert icl[0]["history_before"]["retained_episode_ids"] == []
    assert icl[-1]["history_before"]["retained_episode_ids"] == [0, 1, 2]
    assert icl[-1]["history_after"]["retained_episode_ids"] == [0, 1, 2, 3]

    final_icl_request = bedrock.requests[-2]["messages"]
    roles = [message["role"] for message in final_icl_request]
    assert all(first != second for first, second in pairwise(roles))
    assert "episode_feedback" in str(final_icl_request)

    resumed_runtime = FakeBedrockRuntime([])
    resumed, _ = run_continual_stream(
        manifest=manifest,
        streams=streams,
        episode_indices=selected,
        output=output,
        resume=True,
        bedrock_runtime=resumed_runtime,
    )

    assert resumed["paired_summary"]["paired_episode_count"] == 4
    assert resumed_runtime.requests == []

    analysis = analyze_continual_result(artifact)
    assert analysis["episode_count_per_arm"] == 4
    assert analysis["paired"]["icl_strict_success_gain"] == 0
    assert analysis["arms"][Arm.FLAT_ICL.value]["history"][
        "final_retained_episode_ids"
    ] == [0, 1, 2, 3]

    report = render_continual_report(
        artifact,
        analysis=analysis,
    )
    assert "Four-family continual-orchestration smoke run" in report
    assert "All episodes and questions" in report

    second_analysis = copy.deepcopy(analysis)
    second_analysis["replicate_id"] = 1
    aggregate = aggregate_continual_analyses(
        [analysis, second_analysis],
    )
    assert aggregate["replicate_count"] == 2
    assert len(aggregate["phases"]) == 1
    assert aggregate["phases"][0]["newly_shocked_family"] is None
    assert aggregate["phases"][0]["episode_indices"] == [0, 1, 2, 3]
    assert aggregate["paired"]["icl_strict_success_gain"]["mean"] == 0
    assert aggregate["paired"]["icl_mean_total_token_delta"]["mean"] == 0

    aggregate_report = render_continual_aggregate_report(aggregate)
    assert "Continual-orchestration smoke aggregate" in aggregate_report
    assert "Independent trajectories" in aggregate_report
    assert "Token difference" in aggregate_report
    assert "Readout" in aggregate_report
    assert "do not establish an accuracy difference" in aggregate_report
    assert "Accuracy and tool use across shocks" in aggregate_report
    assert "Strict final-state success" in aggregate_report
    assert "Mean tool calls per episode" in aggregate_report

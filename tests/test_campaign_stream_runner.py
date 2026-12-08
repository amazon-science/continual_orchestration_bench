# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy
from itertools import pairwise

from continual_orchestration_bench.campaign import (
    REVIEW_NOTE_BODY,
    REVIEW_NOTE_TITLE,
    compile_campaign_episode,
)
from continual_orchestration_bench.campaign_stream import (
    build_reference_campaign_stream,
)
from continual_orchestration_bench.campaign_stream_runner import (
    run_campaign_continual_stream,
)
from continual_orchestration_bench.models import Arm, PolicyVersion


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


def _gold_responses(episode, run_label):
    calls = []
    call_index = 0
    for contact_id in episode.eligible_contact_ids:
        if episode.policy_version == PolicyVersion.B:
            call_index += 1
            calls.append(
                {
                    "toolUse": {
                        "toolUseId": (f"{run_label}-note-{call_index}"),
                        "name": "salesforce_note_create",
                        "input": {
                            "parent_id": contact_id,
                            "custom_type": "contact",
                            "title": REVIEW_NOTE_TITLE,
                            "body": REVIEW_NOTE_BODY,
                        },
                    }
                }
            )
        call_index += 1
        calls.append(
            {
                "toolUse": {
                    "toolUseId": f"{run_label}-member-{call_index}",
                    "name": "salesforce_contact_add_to_campaign",
                    "input": {
                        "CampaignId": episode.campaign_id,
                        "ContactId": contact_id,
                        "Status": "Sent",
                    },
                }
            }
        )
    return [
        _response(calls, stop_reason="tool_use"),
        _response(
            [{"text": "Campaign operation completed."}],
            stop_reason="end_turn",
        ),
    ]


def test_paired_runner_persists_and_restores_fifo_history(tmp_path) -> None:
    stream = build_reference_campaign_stream()
    selected = (0, 8)
    responses = []
    for episode_index in selected:
        policy = PolicyVersion.A if episode_index < stream.shock_episode else PolicyVersion.B
        episode = compile_campaign_episode(
            variant_index=episode_index,
            policy_version=policy,
            surface=stream.episodes[episode_index],
        )
        for arm in Arm:
            responses.extend(
                _gold_responses(
                    episode,
                    f"{episode_index}-{arm.value}",
                )
            )
    bedrock = FakeBedrockRuntime(responses)
    output = tmp_path / "paired.json"

    artifact, destination = run_campaign_continual_stream(
        stream=stream,
        episode_indices=selected,
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert output.exists()
    assert artifact["paired_summary"]["paired_episode_count"] == 2
    assert artifact["paired_summary"]["icl_strict_success_gain"] == 0
    assert artifact["config"]["history_characters_per_token"] == 2.2
    assert artifact["config"]["history_fixed_overhead_tokens"] == 77_148
    for arm in Arm:
        episodes = artifact["arms"][arm.value]["episodes"]
        assert len(episodes) == 2
        assert all(item["score"]["strict_success"] for item in episodes)

    icl = artifact["arms"][Arm.FLAT_ICL.value]["episodes"]
    assert icl[0]["history_before"]["history_token_budget"] == 72_852
    assert icl[0]["history_before"]["retained_episode_ids"] == []
    assert icl[1]["history_before"]["retained_episode_ids"] == [0]
    assert icl[1]["history_after"]["retained_episode_ids"] == [0, 8]

    shock_icl_request = bedrock.requests[6]["messages"]
    roles = [message["role"] for message in shock_icl_request]
    assert all(first != second for first, second in pairwise(roles))
    assert "episode_feedback" in str(shock_icl_request)

    resumed_runtime = FakeBedrockRuntime([])
    resumed, _ = run_campaign_continual_stream(
        stream=stream,
        episode_indices=selected,
        output=output,
        resume=True,
        bedrock_runtime=resumed_runtime,
    )

    assert resumed["paired_summary"]["paired_episode_count"] == 2
    assert resumed_runtime.requests == []

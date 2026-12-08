# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

from botocore.exceptions import EndpointConnectionError

from continual_orchestration_bench.automationbench_runtime import (
    AutomationBenchRuntime,
)
from continual_orchestration_bench.bedrock_agent import (
    FlatBedrockAgent,
    bedrock_tool_specs,
    tool_catalog_metadata,
)
from continual_orchestration_bench.campaign import compile_campaign_episode
from continual_orchestration_bench.candidate_common import (
    CANDIDATE_EXPOSED_MCPS,
    candidate_runtime,
)
from continual_orchestration_bench.models import PolicyVersion
from continual_orchestration_bench.refund_processing import (
    compile_reference_refund_stream,
)


class FakeBedrockRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))
        return self.responses.pop(0)


class TransientBedrockRuntime(FakeBedrockRuntime):
    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _response(content, *, stop_reason, input_tokens=100, output_tokens=20):
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": content,
            }
        },
        "stopReason": stop_reason,
        "usage": {
            "inputTokens": input_tokens,
            "outputTokens": output_tokens,
        },
        "metrics": {"latencyMs": 12},
    }


def test_fixed_bedrock_catalog_exposes_130_tools_across_eight_mcps() -> None:
    specs = bedrock_tool_specs()
    metadata = tool_catalog_metadata()

    assert len(specs) == 130
    assert metadata["tool_count"] == 130
    assert len(metadata["exposed_mcps"]) == 8
    assert all(count > 0 for count in metadata["tools_by_mcp"].values())
    contact_add = next(
        item["toolSpec"]
        for item in specs
        if item["toolSpec"]["name"] == "salesforce_contact_add_to_campaign"
    )
    note_create = next(
        item["toolSpec"] for item in specs if item["toolSpec"]["name"] == "salesforce_note_create"
    )
    assert contact_add["inputSchema"]["json"]["required"] == []
    assert note_create["inputSchema"]["json"]["required"] == ["parent_id"]


def test_flat_agent_executes_parallel_native_tools_and_records_usage() -> None:
    episode = compile_campaign_episode(
        variant_index=0,
        policy_version=PolicyVersion.A,
    )
    calls = [
        {
            "toolUse": {
                "toolUseId": f"call-{index}",
                "name": "salesforce_contact_add_to_campaign",
                "input": {
                    "CampaignId": episode.campaign_id,
                    "ContactId": contact_id,
                    "Status": "Sent",
                },
            }
        }
        for index, contact_id in enumerate(
            episode.eligible_contact_ids,
            start=1,
        )
    ]
    bedrock = FakeBedrockRuntime(
        [
            _response(calls, stop_reason="tool_use"),
            _response(
                [{"text": "Campaign enrollment completed."}],
                stop_reason="end_turn",
            ),
        ]
    )
    runtime = AutomationBenchRuntime(episode.task)
    run = FlatBedrockAgent(
        bedrock_runtime=bedrock,
        max_turns=3,
    ).run(
        runtime=runtime,
        system_prompt=episode.system_prompt,
        user_request=episode.user_request,
    )

    assert runtime.score().strict_success is True
    assert len(runtime.calls) == 4
    assert run.final_response == "Campaign enrollment completed."
    assert run.episode_messages[0]["role"] == "user"
    assert len(run.episode_messages) == 4
    assert run.model_invocations == 2
    assert run.input_tokens == 200
    assert run.output_tokens == 40
    assert len(bedrock.requests[0]["toolConfig"]["tools"]) == 130
    tool_results = bedrock.requests[1]["messages"][-1]["content"]
    assert len(tool_results) == 4


def test_flat_agent_uses_the_runtime_candidate_catalog() -> None:
    episode = compile_reference_refund_stream()[0]
    bedrock = FakeBedrockRuntime(
        [
            _response(
                [{"text": "No actions taken."}],
                stop_reason="end_turn",
            )
        ]
    )
    runtime = candidate_runtime(episode.task)

    FlatBedrockAgent(
        bedrock_runtime=bedrock,
        max_turns=1,
    ).run(
        runtime=runtime,
        system_prompt=episode.task["prompt"][0]["content"],
        user_request=episode.user_request,
    )

    specs = bedrock.requests[0]["toolConfig"]["tools"]
    assert len(specs) == 171
    assert runtime.exposed_mcps == CANDIDATE_EXPOSED_MCPS
    assert any(
        spec["toolSpec"]["name"] == "gorgias_create_ticket_message"
        for spec in specs
    )


def test_flat_agent_retries_transient_endpoint_failure() -> None:
    episode = compile_campaign_episode(
        variant_index=0,
        policy_version=PolicyVersion.A,
    )
    bedrock = TransientBedrockRuntime(
        [
            EndpointConnectionError(endpoint_url="https://example.invalid"),
            _response(
                [{"text": "Recovered."}],
                stop_reason="end_turn",
            ),
        ]
    )
    runtime = AutomationBenchRuntime(episode.task)

    run = FlatBedrockAgent(
        bedrock_runtime=bedrock,
        max_turns=1,
        request_attempts=2,
        retry_base_seconds=0,
    ).run(
        runtime=runtime,
        system_prompt=episode.system_prompt,
        user_request=episode.user_request,
    )

    assert run.final_response == "Recovered."
    assert len(bedrock.requests) == 2

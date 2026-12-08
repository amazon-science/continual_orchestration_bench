# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

from continual_orchestration_bench.bedrock_agent import tool_catalog_metadata
from continual_orchestration_bench.native_calibration import (
    HARD_NATIVE_SCREENING_MCPS,
    HARD_NATIVE_TASKS,
    NEAR_SOLVABLE_NATIVE_CORE,
    load_hard_native_slice,
    validate_hard_native_slice,
)
from continual_orchestration_bench.native_calibration_report import (
    render_hard_native_report,
)
from continual_orchestration_bench.native_calibration_runner import (
    run_hard_native_calibration,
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


def test_hard_native_slice_preserves_public_contracts() -> None:
    episodes = load_hard_native_slice()
    validation = validate_hard_native_slice()

    assert len(episodes) == 8
    assert tuple(episode.task_name for episode in episodes) == HARD_NATIVE_TASKS
    assert validation["accepted"] is True
    assert len(validation["domains"]) == 5
    assert all(item["initial_state_score"]["partial_credit"] == 0.0 for item in validation["tasks"])
    assert all(len(item["mcp_boundaries"]) >= 3 for item in validation["tasks"])
    assert all(item["evaluated_assertion_count"] == item["assertion_count"] for item in validation["tasks"])
    assert set(NEAR_SOLVABLE_NATIVE_CORE) < set(HARD_NATIVE_TASKS)


def test_candidate_screening_catalog_covers_churn_and_dr_tasks() -> None:
    selected = (
        "support.zendesk_hubspot_churn_risk",
        "operations.zoom_dr_drill",
    )

    validation = validate_hard_native_slice(
        selected,
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
    )

    assert validation["accepted"] is True
    assert validation["exposed_mcps"] == list(HARD_NATIVE_SCREENING_MCPS)
    assert all(not item["missing_from_tool_catalog"] for item in validation["tasks"])
    assert {"hubspot", "zendesk"} <= set(
        validation["tasks"][0]["mcp_boundaries"]
    )
    assert {"asana", "confluence", "zoom"} <= set(
        validation["tasks"][1]["mcp_boundaries"]
    )


def test_stateless_native_runner_checkpoints_and_reports(tmp_path) -> None:
    selected = HARD_NATIVE_TASKS[:2]
    bedrock = FakeBedrockRuntime([_final_response(), _final_response()])
    output = tmp_path / "native.json"

    artifact, destination = run_hard_native_calibration(
        task_names=selected,
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert len(artifact["episodes"]) == 2
    assert artifact["summary"]["strict_success_rate"] == 0.0
    assert artifact["summary"]["mean_tool_calls"] == 0
    assert artifact["summary"]["mean_total_tokens"] == 120
    assert all(len(request["messages"]) == 1 for request in bedrock.requests)
    assert all(len(request["toolConfig"]["tools"]) == 130 for request in bedrock.requests)

    resumed, _ = run_hard_native_calibration(
        task_names=selected,
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]

    report = render_hard_native_report(artifact, source_name=str(output))
    assert "Hard Native Stateless Calibration" in report
    assert selected[0] in report
    assert "0.0%" in report


def test_stateless_native_runner_accepts_screening_catalog(tmp_path) -> None:
    bedrock = FakeBedrockRuntime([_final_response()])

    artifact, _ = run_hard_native_calibration(
        task_names=("support.zendesk_hubspot_churn_risk",),
        output=tmp_path / "screening.json",
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
        bedrock_runtime=bedrock,
    )

    expected = tool_catalog_metadata(HARD_NATIVE_SCREENING_MCPS)
    assert artifact["tool_catalog"] == expected
    assert len(bedrock.requests[0]["toolConfig"]["tools"]) == expected["tool_count"]

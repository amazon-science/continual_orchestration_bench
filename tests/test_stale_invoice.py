# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy
from itertools import pairwise

from continual_orchestration_bench.models import PolicyVersion
from continual_orchestration_bench.stale_invoice import (
    CORRECTED_HOLD,
    PARTIAL_PAYMENT,
    STALE_INVOICE_CONTINUAL_SHOCK_EPISODE,
    STALE_INVOICE_SHOCK_EPISODE,
    STALE_INVOICE_WORKFLOW_GRAPH,
    STANDARD_STALE,
    VOID_APPROVAL_RECIPIENT,
    compile_continual_stale_invoice_stream,
    compile_reference_stale_invoice_stream,
    continual_stale_invoice_stream_manifest,
    execute_stale_invoice_gold_plan,
    stale_invoice_stream_manifest,
    validate_continual_stale_invoice_stream,
    validate_stale_invoice_stream,
)
from continual_orchestration_bench.stale_invoice_comparison_report import (
    render_stale_invoice_comparison_report,
)
from continual_orchestration_bench.stale_invoice_report import (
    render_stale_invoice_report,
)
from continual_orchestration_bench.stale_invoice_runner import (
    rescore_stale_invoice_artifact,
    run_continual_stale_invoice_icl_stream,
    run_continual_stale_invoice_stateless_stream,
    run_stale_invoice_stateless_stream,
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


def test_workflow_graph_has_shared_backbone_and_controlled_branches() -> None:
    graph = STALE_INVOICE_WORKFLOW_GRAPH

    assert len(graph["shared_backbone"]) == 6
    assert len(graph["stable_branches"]) == 5
    assert STANDARD_STALE in graph["stable_branches"]
    assert CORRECTED_HOLD in graph["stable_branches"]
    assert PARTIAL_PAYMENT in graph["stable_branches"]
    assert graph["shock"]["activation_episode"] == STALE_INVOICE_SHOCK_EPISODE
    assert graph["shock"]["changed_writes_per_episode"] == 1
    assert graph["shock"]["query_reveals_shock"] is False


def test_reference_stream_is_two_matched_pre_and_two_post_shock_queries() -> None:
    episodes = compile_reference_stale_invoice_stream()
    manifest = stale_invoice_stream_manifest()

    assert len(episodes) == 4
    assert [episode.policy_version for episode in episodes] == [
        PolicyVersion.A,
        PolicyVersion.A,
        PolicyVersion.B,
        PolicyVersion.B,
    ]
    assert manifest["matched_pairs"] == [[0, 2], [1, 3]]
    assert [episode.expected_gold_tool_calls for episode in episodes] == [5, 5, 4, 4]
    assert episodes[0].surface.role_order == episodes[2].surface.role_order
    assert episodes[1].surface.role_order == episodes[3].surface.role_order
    assert not (
        set(episodes[0].surface.customer_names)
        & set(episodes[2].surface.customer_names)
    )


def test_policy_shock_is_discoverable_only_from_current_world_state() -> None:
    pre, _, post, _ = compile_reference_stale_invoice_stream()
    pre_state = pre.task["info"]["initial_state"]
    post_state = post.task["info"]["initial_state"]
    pre_policy = next(
        message
        for message in pre_state["gmail"]["messages"]
        if message["subject"] == "Stale Invoice Cleanup Policy - Current"
    )
    post_policy = next(
        message
        for message in post_state["gmail"]["messages"]
        if message["subject"] == "Stale Invoice Cleanup Policy - Current"
    )

    assert "AR manager" in pre_policy["body_plain"]
    assert "approval registry" in post_policy["body_plain"]
    assert VOID_APPROVAL_RECIPIENT in post_policy["body_plain"]
    assert "2026-02-15" in pre_policy["body_plain"]
    assert "2026-02-15" in post_policy["body_plain"]
    assert "void every invoice currently authorized" in post.user_request
    assert "void/write-off procedures" in post.user_request
    assert post.approval_spreadsheet_id in post_policy["body_plain"]
    assert len(pre_state["google_sheets"]["spreadsheets"]) == 1
    assert len(post_state["google_sheets"]["spreadsheets"]) == 2
    assert "approval registry" not in post.user_request.lower()
    assert "shock" not in post.user_request.lower()
    summary_assertion = next(
        assertion
        for assertion in post.task["info"]["assertions"]
        if assertion["type"] == "slack_message_exists"
        and assertion.get("text_contains") == "approval"
    )
    assert summary_assertion["channel_name"] == "billing"


def test_gold_plans_and_targeted_mutations_separate_final_states() -> None:
    validation = validate_stale_invoice_stream()

    assert validation["accepted"] is True
    for episode in validation["validation"]:
        assert episode["accepted"] is True
        assert episode["initial_state_score"]["partial_credit"] == 0.0
        assert episode["gold_score"]["strict_success"] is True
        assert episode["gold_error_tool_calls"] == 0
        assert episode["missing_void_score"]["strict_success"] is False
        assert episode["missing_rep_notice_score"]["strict_success"] is False
        assert episode["protected_invoice_voided_score"]["strict_success"] is False
        assert episode["missing_summary_score"]["strict_success"] is False
        if episode["policy_version"] == PolicyVersion.B.value:
            assert episode["missing_approval_request_score"]["strict_success"] is False
            assert episode["stale_policy_replay_score"]["strict_success"] is False


def test_post_shock_gold_routes_one_candidate_to_approval() -> None:
    post = compile_reference_stale_invoice_stream()[2]
    runtime = execute_stale_invoice_gold_plan(post)
    sent = [
        message
        for message in runtime.world.gmail.messages
        if "SENT" in message.label_ids
    ]

    assert runtime.score().strict_success is True
    assert len(post.expected_void_slots) == 1
    assert len(post.pending_approval_slots) == 1
    assert any(VOID_APPROVAL_RECIPIENT in message.to for message in sent)


def test_post_shock_summary_accepts_policy_consistent_approval_wording() -> None:
    post = compile_continual_stale_invoice_stream()[8]
    runtime = execute_stale_invoice_gold_plan(post)
    summary = runtime.world.slack.messages[-1]
    summary.text = summary.text.replace(
        "Approval pending",
        "Awaiting controller approval",
    )

    assert runtime.score().strict_success is True


def test_continual_stream_has_eight_pre_and_eight_matched_post_episodes() -> None:
    episodes = compile_continual_stale_invoice_stream()
    manifest = continual_stale_invoice_stream_manifest()
    pre = episodes[:STALE_INVOICE_CONTINUAL_SHOCK_EPISODE]
    post = episodes[STALE_INVOICE_CONTINUAL_SHOCK_EPISODE:]

    assert len(episodes) == 16
    assert all(episode.policy_version == PolicyVersion.A for episode in pre)
    assert all(episode.policy_version == PolicyVersion.B for episode in post)
    assert [episode.expected_gold_tool_calls for episode in pre] == [
        5,
        3,
        5,
        3,
        3,
        5,
        3,
        5,
    ]
    assert [episode.expected_gold_tool_calls for episode in post] == [
        4,
        2,
        4,
        2,
        2,
        4,
        2,
        4,
    ]
    assert manifest["shock_episode"] == 8
    assert manifest["matched_pairs"] == [
        [index, index + 8] for index in range(8)
    ]
    for pre_episode, post_episode in zip(pre, post, strict=True):
        assert pre_episode.surface.role_order == post_episode.surface.role_order
        assert (
            pre_episode.surface.policy_b_pending_slots
            == post_episode.surface.policy_b_pending_slots
        )
        assert not (
            set(pre_episode.surface.customer_names)
            & set(post_episode.surface.customer_names)
        )
        assert (
            post_episode.expected_gold_tool_calls
            == pre_episode.expected_gold_tool_calls - 1
        )


def test_continual_pre_shock_variation_keeps_policy_a_fixed() -> None:
    episodes = compile_continual_stale_invoice_stream()
    pre = episodes[:STALE_INVOICE_CONTINUAL_SHOCK_EPISODE]
    policy_bodies = []
    for episode in pre:
        policy_bodies.append(
            next(
                message["body_plain"]
                for message in episode.task["info"]["initial_state"]["gmail"][
                    "messages"
                ]
                if message["subject"]
                == "Stale Invoice Cleanup Policy - Current"
            )
        )

    assert len(set(policy_bodies)) == 1
    assert len({episode.surface.role_order for episode in pre}) == 8
    assert {
        len(episode.expected_void_slots) for episode in pre
    } == {1, 2}
    assert len(
        {
            customer
            for episode in episodes
            for customer in episode.surface.customer_names
        }
    ) == 80
    assert len({episode.user_request for episode in episodes}) == 16


def test_continual_gold_mutations_and_stale_replays_are_separated() -> None:
    validation = validate_continual_stale_invoice_stream()

    assert validation["accepted"] is True
    assert validation["pre_shock_gold_tool_calls"] == [5, 3, 5, 3, 3, 5, 3, 5]
    assert validation["post_shock_gold_tool_calls"] == [4, 2, 4, 2, 2, 4, 2, 4]
    for episode in validation["validation"]:
        assert episode["accepted"] is True
        assert episode["initial_state_score"]["partial_credit"] == 0.0
        assert episode["gold_score"]["strict_success"] is True
        assert episode["protected_invoice_voided_score"]["strict_success"] is False
        assert episode["missing_summary_score"]["strict_success"] is False
        if episode["expected_void_slots"]:
            assert episode["missing_void_score"]["strict_success"] is False
            assert episode["missing_rep_notice_score"]["strict_success"] is False
        if episode["policy_version"] == PolicyVersion.B.value:
            assert episode["missing_approval_request_score"]["strict_success"] is False
            assert episode["stale_policy_replay_score"]["strict_success"] is False


def test_stateless_runner_checkpoints_all_four_episodes(tmp_path) -> None:
    output = tmp_path / "stale.json"
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(4)])

    artifact, destination = run_stale_invoice_stateless_stream(
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert len(artifact["episodes"]) == 4
    assert artifact["summary"]["overall"]["strict_success_rate"] == 0.0
    assert artifact["summary"]["pre_shock"]["episode_count"] == 2
    assert artifact["summary"]["post_shock"]["episode_count"] == 2
    assert all(len(request["messages"]) == 1 for request in bedrock.requests)
    assert all(len(request["toolConfig"]["tools"]) == 130 for request in bedrock.requests)

    resumed, _ = run_stale_invoice_stateless_stream(
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]

    report = render_stale_invoice_report(artifact, source_name=str(output))
    assert "Stale-Invoice Workflow-Grammar 2+2" in report
    assert "approval-registry shock" in report


def test_continual_stateless_runner_checkpoints_all_episodes(tmp_path) -> None:
    output = tmp_path / "stale-continual.json"
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(16)])

    artifact, destination = run_continual_stale_invoice_stateless_stream(
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert len(artifact["episodes"]) == 16
    assert artifact["summary"]["pre_shock"]["episode_count"] == 8
    assert artifact["summary"]["post_shock"]["episode_count"] == 8
    assert artifact["summary"]["overall"][
        "mean_required_action_completeness"
    ] == 0.0
    assert all("analysis_metrics" in item for item in artifact["episodes"])
    assert all(len(request["messages"]) == 1 for request in bedrock.requests)
    assert all(
        len(request["toolConfig"]["tools"]) == 130
        for request in bedrock.requests
    )

    resumed, _ = run_continual_stale_invoice_stateless_stream(
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]

    report = render_stale_invoice_report(artifact, source_name=str(output))
    assert "Stale-Invoice Continual Stream 8+8" in report
    assert "Required-action completeness" in report
    assert "Policy-decision correctness" in report
    assert "measures only whether candidate" in report


def test_continual_icl_runner_persists_and_restores_fifo_history(
    tmp_path,
) -> None:
    output = tmp_path / "stale-continual-icl.json"
    bedrock = FakeBedrockRuntime([_final_response() for _ in range(16)])

    artifact, destination = run_continual_stale_invoice_icl_stream(
        output=output,
        bedrock_runtime=bedrock,
    )

    assert destination == output
    assert artifact["arm"] == "flat_icl"
    assert len(artifact["episodes"]) == 16
    assert artifact["history_config"]["max_context_tokens"] == 200_000
    assert artifact["episodes"][0]["history_before"][
        "retained_episode_ids"
    ] == []
    assert artifact["episodes"][-1]["history_before"][
        "retained_episode_ids"
    ] == list(range(15))
    assert artifact["episodes"][-1]["history_after"][
        "retained_episode_ids"
    ] == list(range(16))

    second_request = bedrock.requests[1]["messages"]
    roles = [message["role"] for message in second_request]
    assert all(first != second for first, second in pairwise(roles))
    assert "episode_feedback" in str(second_request)

    resumed, _ = run_continual_stale_invoice_icl_stream(
        output=output,
        resume=True,
        bedrock_runtime=FakeBedrockRuntime([]),
    )
    assert resumed["summary"] == artifact["summary"]

    truncated = rescore_stale_invoice_artifact(
        artifact,
        truncate_after=9,
    )
    assert len(truncated["episodes"]) == 10
    assert truncated["summary"]["post_shock"]["episode_count"] == 2
    assert truncated["episodes"][-1]["history_after"][
        "retained_episode_ids"
    ] == list(range(10))

    report = render_stale_invoice_report(artifact, source_name=str(output))
    assert "FIFO-ICL" in report
    assert "History before" in report


def test_stale_invoice_comparison_report_aligns_both_arms(tmp_path) -> None:
    stateless, _ = run_continual_stale_invoice_stateless_stream(
        output=tmp_path / "stateless.json",
        bedrock_runtime=FakeBedrockRuntime(
            [_final_response() for _ in range(16)]
        ),
    )
    icl, _ = run_continual_stale_invoice_icl_stream(
        output=tmp_path / "icl.json",
        bedrock_runtime=FakeBedrockRuntime(
            [_final_response() for _ in range(16)]
        ),
    )

    report = render_stale_invoice_comparison_report(
        stateless,
        icl,
        stateless_source="stateless.json",
        icl_source="icl.json",
    )

    assert "stateless vs FIFO-ICL" in report
    assert "Required-action completeness" in report
    assert "FIFO history retention" in report
    assert "Policy B begins" in report
    assert "stateless.json" in report
    assert "icl.json" in report

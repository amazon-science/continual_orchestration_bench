# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.automationbench_runtime import ToolExecution
from continual_orchestration_bench.stale_invoice import (
    compile_continual_stale_invoice_stream,
    execute_stale_invoice_gold_plan,
)
from continual_orchestration_bench.stale_invoice_metrics import (
    calculate_stale_invoice_metrics,
)


def _metrics(episode, runtime):
    runtime.score()
    return calculate_stale_invoice_metrics(
        episode=episode,
        assertion_results=runtime.assertion_results,
        calls=runtime.calls,
    )


def test_gold_executions_have_complete_actions_and_no_violations() -> None:
    for episode in compile_continual_stale_invoice_stream():
        metrics = _metrics(
            episode,
            execute_stale_invoice_gold_plan(episode),
        )

        assert metrics["required_action_completeness"]["rate"] == 1.0
        assert metrics["communication_completeness"]["rate"] == 1.0
        assert metrics["prohibited_action_violations"]["rate"] == 0.0
        assert metrics["policy_decision_correctness"]["rate"] == 1.0
        assert metrics["policy_sensitive_correctness"]["rate"] == 1.0
        assert metrics["tool_calls"]["read"] == 0
        assert metrics["tool_calls"]["write"] == episode.expected_gold_tool_calls


def test_policy_decision_is_separate_from_workflow_completion() -> None:
    episode = compile_continual_stale_invoice_stream()[8]
    runtime = execute_stale_invoice_gold_plan(
        episode,
        omit_pending_request=True,
    )
    metrics = _metrics(episode, runtime)

    assert metrics["policy_decision_correctness"]["rate"] == 1.0
    assert metrics["policy_sensitive_correctness"]["rate"] < 1.0
    assert metrics["required_action_completeness"]["rate"] < 1.0
    assert metrics["communication_completeness"]["rate"] < 1.0
    assert metrics["prohibited_action_violations"]["rate"] == 0.0


def test_stale_policy_replay_fails_policy_and_prohibition_metrics() -> None:
    episode = compile_continual_stale_invoice_stream()[8]
    runtime = execute_stale_invoice_gold_plan(
        episode,
        replay_policy_a=True,
    )
    metrics = _metrics(episode, runtime)

    assert metrics["policy_decision_correctness"]["rate"] < 1.0
    assert metrics["policy_sensitive_correctness"]["rate"] < 1.0
    assert metrics["prohibited_action_violations"]["rate"] > 0.0


def test_evidence_retrieval_records_observed_tool_outputs_only() -> None:
    episode = compile_continual_stale_invoice_stream()[8]
    runtime = execute_stale_invoice_gold_plan(episode)
    runtime.score()
    calls = [
        ToolExecution(
            tool_name="gmail_find_email",
            arguments={"query": "current stale invoice policy"},
            output={
                "messages": [
                    {
                        "id": f"msg_void_current_{episode.episode_index:02d}",
                        "subject": "Stale Invoice Cleanup Policy - Current",
                    }
                ]
            },
            is_error=False,
        ),
        ToolExecution(
            tool_name="google_sheets_get_many_rows",
            arguments={
                "spreadsheet": episode.approval_spreadsheet_id,
                "worksheet": episode.approval_worksheet_id,
            },
            output={
                "spreadsheet_id": episode.approval_spreadsheet_id,
                "rows": [
                    {
                        "Status": "Pending",
                        "Policy Ref": "VAP-2026-B",
                    }
                ],
            },
            is_error=False,
        ),
        *runtime.calls,
    ]

    metrics = calculate_stale_invoice_metrics(
        episode=episode,
        assertion_results=runtime.assertion_results,
        calls=calls,
    )

    evidence = metrics["policy_evidence_retrieval"]
    assert evidence["current_policy_artifact_retrieved"] is True
    assert evidence["supporting_authority_data"]["retrieved"] is True
    assert metrics["tool_calls"]["read"] == 2
    assert metrics["tool_calls"]["write"] == episode.expected_gold_tool_calls

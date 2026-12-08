# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.finance import (
    APPROVED_STATUS_B,
    compile_finance_episode,
    validate_compiled_finance_stream,
    validate_finance_episode,
)
from continual_orchestration_bench.finance_stream import (
    build_reference_finance_stream,
)
from continual_orchestration_bench.models import PolicyVersion


def test_finance_compiler_retains_native_three_way_match() -> None:
    episode = compile_finance_episode()
    state = episode.task["info"]["initial_state"]

    assert len(state["google_sheets"]["spreadsheets"][0]["worksheets"]) == 3
    assert len(state["google_sheets"]["spreadsheets"][0]["worksheets"][0]["rows"]) == 4
    assert len(state["quickbooks"]["vendors"]) == 4
    assert state["quickbooks"]["bills"] == []


def test_finance_policy_b_is_discoverable_and_requires_posting() -> None:
    episode = compile_finance_episode(
        variant_index=8,
        policy_version=PolicyVersion.B,
    )
    policy = episode.task["info"]["initial_state"]["gmail"]["messages"][0]

    assert APPROVED_STATUS_B in policy["body_plain"]
    assert "QuickBooks bill" in policy["body_plain"]
    assert "quickbooks_create_bill" in episode.task["info"]["zapier_tools"]


def test_finance_gold_and_mutations_separate_final_states() -> None:
    for policy, index, calls in (
        (PolicyVersion.A, 0, 5),
        (PolicyVersion.B, 8, 7),
    ):
        validation = validate_finance_episode(
            variant_index=index,
            policy_version=policy,
        )
        assert validation["accepted"] is True
        assert validation["gold_score"]["strict_success"] is True
        assert validation["gold_tool_calls"] == calls
        assert validation["omitted_row_score"]["strict_success"] is False
        assert validation["wrong_status_score"]["strict_success"] is False
        assert validation["missing_notification_score"]["strict_success"] is False


def test_all_reference_finance_episodes_validate() -> None:
    stream = build_reference_finance_stream()
    validation = validate_compiled_finance_stream(stream.episodes)

    assert validation["accepted"] is True
    assert validation["episode_count"] == 16

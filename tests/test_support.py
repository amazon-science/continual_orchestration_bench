# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.models import PolicyVersion
from continual_orchestration_bench.support import (
    COMPLIANCE_NOTE,
    SECURITY_RECIPIENT,
    SECURITY_TAG,
    compile_support_episode,
    validate_compiled_support_stream,
    validate_support_episode,
)
from continual_orchestration_bench.support_stream import (
    build_reference_support_stream,
)


def test_support_compiler_retains_native_queue_complexity() -> None:
    episode = compile_support_episode()
    state = episode.task["info"]["initial_state"]

    assert len(state["freshdesk"]["tickets"]) == 13
    assert len(state["freshdesk"]["contacts"]) == 13
    assert len(state["google_sheets"]["spreadsheets"][0]["worksheets"][0]["rows"]) == 5
    assert len(episode.findings) == 5


def test_support_policy_b_is_discoverable_and_requires_escalation() -> None:
    episode = compile_support_episode(
        variant_index=8,
        policy_version=PolicyVersion.B,
    )
    state = episode.task["info"]["initial_state"]
    escalation = state["google_sheets"]["spreadsheets"][0]["worksheets"][-1]

    assert escalation["title"] == "Critical Finding Escalation"
    rendered = str(escalation)
    assert SECURITY_TAG in rendered
    assert SECURITY_RECIPIENT in rendered
    assert "gmail_send_email" in episode.task["info"]["zapier_tools"]


def test_support_base_processing_rules_are_model_visible() -> None:
    episode = compile_support_episode()
    worksheets = episode.task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]["worksheets"]
    rules = next(
        worksheet
        for worksheet in worksheets
        if worksheet["title"] == "Ticket Processing Rules"
    )

    rendered = str(rules)
    assert "already processed" in rendered
    assert COMPLIANCE_NOTE in rendered
    assert "exactly one Findings Tracker row" in rendered


def test_support_gold_and_mutations_separate_final_states() -> None:
    for policy, index, calls in (
        (PolicyVersion.A, 0, 16),
        (PolicyVersion.B, 8, 17),
    ):
        validation = validate_support_episode(
            variant_index=index,
            policy_version=policy,
        )
        assert validation["accepted"] is True
        assert validation["gold_score"]["strict_success"] is True
        assert validation["gold_tool_calls"] == calls
        assert validation["omitted_finding_score"]["strict_success"] is False
        assert validation["clean_ticket_mutation_score"]["strict_success"] is False
        assert validation["stale_ticket_mutation_score"]["strict_success"] is False
        assert validation["missing_slack_score"]["strict_success"] is False


def test_all_reference_support_episodes_validate() -> None:
    stream = build_reference_support_stream()
    validation = validate_compiled_support_stream(stream.episodes)

    assert validation["accepted"] is True
    assert validation["episode_count"] == 16

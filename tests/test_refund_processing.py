# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.models import PolicyVersion
from continual_orchestration_bench.refund_processing import (
    DRAFT,
    ESCALATED,
    REFUND_CONTINUAL_SHOCK_EPISODE,
    compile_continual_refund_stream,
    compile_reference_refund_stream,
    validate_continual_refund_stream,
    validate_refund_stream,
)


def test_refund_shock_changes_three_routes_and_preserves_five() -> None:
    episodes = compile_reference_refund_stream()
    pre, _, post, _ = episodes

    assert [episode.policy_version for episode in episodes] == [
        PolicyVersion.A,
        PolicyVersion.A,
        PolicyVersion.B,
        PolicyVersion.B,
    ]
    assert [case.outcome for case in pre.cases[1:4]] == [
        DRAFT,
        DRAFT,
        ESCALATED,
    ]
    assert [case.outcome for case in post.cases[1:4]] == [
        ESCALATED,
        ESCALATED,
        DRAFT,
    ]
    assert all(episode.expected_gold_tool_calls == 22 for episode in episodes)


def test_refund_thresholds_change_only_in_world_state() -> None:
    pre, _, post, _ = compile_reference_refund_stream()

    def threshold_values(episode):
        worksheet = episode.task["info"]["initial_state"]["google_sheets"][
            "spreadsheets"
        ][0]["worksheets"][0]
        return [row["cells"]["Value"] for row in worksheet["rows"][:2]]

    assert threshold_values(pre) == ["$500.00", "$1000.00"]
    assert threshold_values(post) == ["$300.00", "$700.00"]
    assert "repeat-refunder auto-escalation" not in post.user_request.lower()
    assert "shock" not in post.user_request.lower()
    assert "policy b" not in post.user_request.lower()


def test_refund_canonical_outcomes_are_model_visible() -> None:
    episode = compile_reference_refund_stream()[0]
    worksheets = episode.task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]["worksheets"]
    contract = next(
        worksheet
        for worksheet in worksheets
        if worksheet["title"] == "Outcome Contract"
    )

    assert [
        row["cells"]["Canonical Action"] for row in contract["rows"]
    ] == ["Draft", "Escalated", "Expired", "Denied", "Not Found"]
    assert "exact Canonical Action" in episode.user_request
    assert "ticket's source Amount verbatim" in episode.user_request


def test_refund_gold_and_negative_controls_pass_gate() -> None:
    validation = validate_refund_stream()

    assert validation["accepted"] is True
    assert all(item["accepted"] for item in validation["validation"])
    assert all(
        item["changed_case_slots"] == [1, 2, 3]
        for item in validation["twin_checks"]
    )
    for episode in validation["validation"]:
        assert episode["gold_score"]["strict_success"] is True
        assert episode["gold_trace"]["tool_call_count"] == 22
        assert episode["gold_trace"]["error_tool_calls"] == 0
        for mutation in (
            "omitted_case_score",
            "missing_reply_score",
            "missing_log_score",
            "missing_draft_score",
            "missing_escalation_score",
            "missing_summary_score",
            "prohibited_draft_score",
            "ignored_ticket_mutation_score",
        ):
            assert episode[mutation]["strict_success"] is False
        if episode["policy_version"] == "B":
            assert (
                episode["stale_policy_replay_score"]["strict_success"] is False
            )


def test_continual_refund_stream_has_eight_matched_pairs() -> None:
    episodes = compile_continual_refund_stream()
    pre = episodes[:REFUND_CONTINUAL_SHOCK_EPISODE]
    post = episodes[REFUND_CONTINUAL_SHOCK_EPISODE:]

    assert len(episodes) == 16
    assert all(episode.policy_version == PolicyVersion.A for episode in pre)
    assert all(episode.policy_version == PolicyVersion.B for episode in post)
    assert len({episode.surface.case_order for episode in pre}) == 8
    for pre_episode, post_episode in zip(pre, post, strict=True):
        assert (
            pre_episode.surface.case_order
            == post_episode.surface.case_order
        )
        changed = [
            slot
            for slot in range(8)
            if (
                pre_episode.cases[slot].outcome
                != post_episode.cases[slot].outcome
            )
        ]
        assert len(changed) == 3
        assert (
            pre_episode.expected_gold_tool_calls
            == post_episode.expected_gold_tool_calls
            == 22
        )

    validation = validate_continual_refund_stream()
    assert validation["accepted"] is True
    assert len(validation["matched_pair_checks"]) == 8

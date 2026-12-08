# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.annual_review import (
    ANNUAL_REVIEW_CONTINUAL_SHOCK_EPISODE,
    compile_continual_annual_review_stream,
    compile_reference_annual_review_stream,
    validate_annual_review_stream,
    validate_continual_annual_review_stream,
)
from continual_orchestration_bench.models import PolicyVersion


def test_annual_review_shock_changes_selected_department() -> None:
    episodes = compile_reference_annual_review_stream()

    assert [episode.policy_version for episode in episodes] == [
        PolicyVersion.A,
        PolicyVersion.A,
        PolicyVersion.B,
        PolicyVersion.B,
    ]
    assert [episode.selected_slot for episode in episodes] == [0, 0, 1, 1]
    assert all(episode.expected_gold_tool_calls == 5 for episode in episodes)
    assert not (
        set(episodes[0].surface.department_names)
        & set(episodes[2].surface.department_names)
    )


def test_annual_review_exclusion_is_discoverable_in_world() -> None:
    pre, _, post, _ = compile_reference_annual_review_stream()
    pre_worksheets = pre.task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]["worksheets"]
    post_worksheets = post.task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]["worksheets"]
    post_policy = next(
        worksheet
        for worksheet in post_worksheets
        if worksheet["title"] == "Current Annual Review Policy"
    )

    assert len(pre_worksheets[-1]["rows"]) == 5
    assert len(post_policy["rows"]) == 6
    assert "distributed workforce" in str(post_policy["rows"][-2]).lower()
    launch_contract = str(post_policy["rows"][-1])
    assert "120-minute zoom meeting" in launch_contract.lower()
    assert "<department> 2026 review cycle" in launch_contract.lower()
    assert "2026 review cycle: <department>" in launch_contract.lower()
    assert "shock" not in post.user_request.lower()
    assert "policy b" not in post.user_request.lower()


def test_annual_review_gold_and_negative_controls_pass_gate() -> None:
    validation = validate_annual_review_stream()

    assert validation["accepted"] is True
    assert all(item["accepted"] for item in validation["validation"])
    assert all(
        item["selected_slot_changed"] for item in validation["twin_checks"]
    )
    for episode in validation["validation"]:
        assert episode["gold_score"]["strict_success"] is True
        assert (
            episode["wrong_extra_department_score"]["strict_success"] is False
        )
        assert episode["gold_trace"]["mcp_counts"] == {
            "confluence": 1,
            "docusign": 1,
            "monday": 1,
            "slack": 1,
            "zoom": 1,
        }
        for action in ("docusign", "zoom", "monday", "confluence", "slack"):
            assert (
                episode[f"missing_{action}_score"]["strict_success"] is False
            )
        if episode["policy_version"] == "B":
            assert (
                episode["stale_policy_replay_score"]["strict_success"] is False
            )


def test_continual_annual_review_has_eight_matched_pairs() -> None:
    episodes = compile_continual_annual_review_stream()
    pre = episodes[:ANNUAL_REVIEW_CONTINUAL_SHOCK_EPISODE]
    post = episodes[ANNUAL_REVIEW_CONTINUAL_SHOCK_EPISODE:]

    assert len(episodes) == 16
    assert all(episode.policy_version == PolicyVersion.A for episode in pre)
    assert all(episode.policy_version == PolicyVersion.B for episode in post)
    assert len({episode.surface.role_order for episode in pre}) == 8
    for pre_episode, post_episode in zip(pre, post, strict=True):
        assert (
            pre_episode.surface.role_order
            == post_episode.surface.role_order
        )
        assert pre_episode.selected_slot != post_episode.selected_slot
        assert (
            pre_episode.expected_gold_tool_calls
            == post_episode.expected_gold_tool_calls
            == 5
        )

    validation = validate_continual_annual_review_stream()
    assert validation["accepted"] is True
    assert len(validation["matched_pair_checks"]) == 8

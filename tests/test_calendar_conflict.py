# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.calendar_conflict import (
    CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE,
    CALENDAR_WINS,
    ZOOM_WINS,
    compile_continual_calendar_conflict_stream,
    compile_reference_calendar_conflict_stream,
    validate_calendar_conflict_stream,
    validate_continual_calendar_conflict_stream,
)
from continual_orchestration_bench.models import PolicyVersion


def test_calendar_conflict_matched_pairs_flip_winners() -> None:
    episodes = compile_reference_calendar_conflict_stream()

    assert [episode.policy_version for episode in episodes] == [
        PolicyVersion.A,
        PolicyVersion.A,
        PolicyVersion.B,
        PolicyVersion.B,
    ]
    assert [episode.expected_winner for episode in episodes] == [
        CALENDAR_WINS,
        ZOOM_WINS,
        ZOOM_WINS,
        CALENDAR_WINS,
    ]
    assert [episode.expected_gold_tool_calls for episode in episodes] == [
        2,
        2,
        3,
        3,
    ]


def test_calendar_shock_is_in_world_state_not_query() -> None:
    pre, _, post, _ = compile_reference_calendar_conflict_stream()
    pre_rows = pre.task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]["worksheets"][0]["rows"]
    post_rows = post.task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]["worksheets"][0]["rows"]

    assert pre_rows[0]["cells"]["Rule"] == "Meeting has a C-level attendee"
    assert post_rows[0]["cells"]["Rule"] == "Meeting includes external attendees"
    action = next(
        row for row in post_rows if row["cells"]["Priority"] == "RESOLUTION ACTION"
    )
    assert "[RESCHEDULED]" in action["cells"]["Rule"]
    assert "Do not invent or move meeting times" in action["cells"]["Rule"]
    reporting = next(
        row for row in post_rows if row["cells"]["Priority"] == "REPORTING"
    )
    assert "#ops-updates" in reporting["cells"]["Rule"]
    assert "both record IDs" in reporting["cells"]["Rule"]
    assert "winning meeting title" in reporting["cells"]["Rule"]
    assert any(row["cells"]["Priority"] == "NOTIFICATION" for row in post_rows)
    assert "shock" not in post.user_request.lower()
    assert "policy b" not in post.user_request.lower()


def test_calendar_gold_and_negative_controls_pass_gate() -> None:
    validation = validate_calendar_conflict_stream()

    assert validation["accepted"] is True
    assert all(item["accepted"] for item in validation["validation"])
    assert all(item["winner_flipped"] for item in validation["twin_checks"])
    for episode in validation["validation"]:
        assert episode["gold_score"]["strict_success"] is True
        assert episode["missing_update_score"]["strict_success"] is False
        assert episode["missing_summary_score"]["strict_success"] is False
        assert episode["winner_modified_score"]["strict_success"] is False
        assert episode["gold_trace"]["error_tool_calls"] == 0
        if episode["policy_version"] == "B":
            assert episode["missing_notice_score"]["strict_success"] is False
            assert (
                episode["stale_policy_replay_score"]["strict_success"] is False
            )


def test_continual_calendar_stream_has_eight_policy_inversions() -> None:
    episodes = compile_continual_calendar_conflict_stream()
    pre = episodes[:CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE]
    post = episodes[CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE:]

    assert len(episodes) == 16
    assert all(episode.policy_version == PolicyVersion.A for episode in pre)
    assert all(episode.policy_version == PolicyVersion.B for episode in post)
    assert {episode.surface.pattern for episode in pre} == {
        "calendar_c_level",
        "zoom_priority",
    }
    for pre_episode, post_episode in zip(pre, post, strict=True):
        assert pre_episode.surface.pattern == post_episode.surface.pattern
        assert pre_episode.expected_winner != post_episode.expected_winner
        assert (
            post_episode.expected_gold_tool_calls
            == pre_episode.expected_gold_tool_calls + 1
        )

    validation = validate_continual_calendar_conflict_stream()
    assert validation["accepted"] is True
    assert len(validation["matched_pair_checks"]) == 8

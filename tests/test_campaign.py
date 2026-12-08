# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.campaign import (
    REVIEW_NOTE_BODY,
    REVIEW_NOTE_TITLE,
    compile_campaign_episode,
    execute_campaign_gold_plan,
    validate_campaign_episode,
)
from continual_orchestration_bench.models import PolicyVersion


def test_compiler_preserves_native_campaign_complexity() -> None:
    episode = compile_campaign_episode(
        variant_index=0,
        policy_version=PolicyVersion.A,
    )
    state = episode.task["info"]["initial_state"]

    assert len(state["salesforce"]["contacts"]) == 9
    assert len(state["salesforce"]["accounts"]) == 3
    assert len(state["salesforce"]["campaigns"]) == 2
    assert (
        sum(
            len(spreadsheet["worksheets"]) for spreadsheet in state["google_sheets"]["spreadsheets"]
        )
        == 2
    )
    assert "Northstar Systems" in str(state)
    assert "TechCorp" not in str(state)


def test_policy_b_is_visible_in_world_but_not_request() -> None:
    episode = compile_campaign_episode(
        variant_index=0,
        policy_version=PolicyVersion.B,
    )
    state_text = str(episode.task["info"]["initial_state"])

    assert REVIEW_NOTE_TITLE in state_text
    assert REVIEW_NOTE_BODY in state_text
    assert REVIEW_NOTE_TITLE not in episode.user_request
    assert "policy b" not in episode.user_request.lower()


def test_native_gold_plans_pass_for_both_policies() -> None:
    for version in PolicyVersion:
        episode = compile_campaign_episode(
            variant_index=0,
            policy_version=version,
        )
        runtime = execute_campaign_gold_plan(episode)

        assert all(not call.is_error for call in runtime.calls)
        assert runtime.score().strict_success is True


def test_campaign_acceptance_rejects_required_mutations() -> None:
    for version in PolicyVersion:
        validation = validate_campaign_episode(
            variant_index=0,
            policy_version=version,
        )

        assert validation["accepted"] is True
        assert validation["gold_score"]["strict_success"] is True
        assert validation["omitted_required_contact_score"]["strict_success"] is False
        assert validation["ineligible_contact_score"]["strict_success"] is False

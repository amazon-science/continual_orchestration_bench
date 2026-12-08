# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.harder_native_pilot import (
    CHURN_FAMILY_ID,
    CSAT_FAMILY_ID,
    HARDER_NATIVE_FAMILY_SEEDS,
    compile_all_harder_native_pilot_families,
    harder_native_pilot_manifest,
    validate_harder_native_pilot_gate,
)
from continual_orchestration_bench.models import PolicyVersion


def test_harder_native_pilot_has_two_matched_two_plus_two_families() -> None:
    families = compile_all_harder_native_pilot_families()
    manifest = harder_native_pilot_manifest()

    assert set(families) == set(HARDER_NATIVE_FAMILY_SEEDS)
    assert manifest["selection"]["episode_count"] == 8
    assert len(manifest["schedule"]) == 8
    for episodes in families.values():
        assert [episode.policy_version for episode in episodes] == [
            PolicyVersion.A,
            PolicyVersion.A,
            PolicyVersion.B,
            PolicyVersion.B,
        ]
        assert [episode.surface.matched_episode_index for episode in episodes] == [
            2,
            3,
            0,
            1,
        ]
        for pre, post in zip(episodes[:2], episodes[2:], strict=True):
            assert pre.surface.twin_id == post.surface.twin_id
            assert not set(pre.entity_fingerprint) & set(post.entity_fingerprint)
            assert pre.policy_summary != post.policy_summary


def test_harder_native_policy_shocks_change_required_actions() -> None:
    families = compile_all_harder_native_pilot_families()

    csat = families[CSAT_FAMILY_ID]
    assert len(csat[2].gold_actions) == len(csat[0].gold_actions) + 3
    assert "fd_east_411" in str(csat[2].gold_actions)
    assert "fd_north_411" not in str(csat[0].gold_actions)
    assert "at most one automated CSAT email" in str(csat[0].task)
    assert "Full automation exclusion" in str(csat[0].task)
    assert "Low: N; Medium: N; High: N" in csat[0].user_request

    churn = families[CHURN_FAMILY_ID]
    assert "salesforce_task_create" in str(churn[0].gold_actions)
    assert "Acme Widgets East" in str(churn[2].gold_actions)
    assert "ChurnedCo East" in str(churn[2].gold_actions)
    assert churn[0].policy_summary != churn[2].policy_summary


def test_harder_native_gate_rejects_all_negative_controls() -> None:
    gate = validate_harder_native_pilot_gate()

    assert gate["accepted"] is True
    assert gate["summary"]["validated_family_count"] == 2
    assert gate["summary"]["validated_episode_count"] == 8
    assert gate["summary"]["matched_pair_count"] == 4
    assert set(gate["summary"]["actual_gold_mcp_boundaries"]) == {
        "freshdesk",
        "gmail",
        "google_sheets",
        "hubspot",
        "salesforce",
        "slack",
    }
    for family_results in gate["validation"].values():
        for result in family_results:
            assert result["accepted"] is True
            assert result["initial_state_score"]["partial_credit"] == 0.0
            assert result["gold_score"]["strict_success"] is True
            assert result["gold_trace"]["error_tool_calls"] == 0
            assert all(
                not omitted["score"]["strict_success"]
                for omitted in result["omitted_action_scores"]
            )
            assert result["prohibited_action_score"]["strict_success"] is False
            if result["policy_version"] == "B":
                assert (
                    result["stale_policy_replay_score"]["strict_success"]
                    is False
                )

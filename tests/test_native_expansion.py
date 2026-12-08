# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from types import SimpleNamespace

from continual_orchestration_bench.candidate_common import (
    CANDIDATE_EXPOSED_MCPS,
    NATIVE_EXPANSION_EXPOSED_MCPS,
    native_expansion_catalog_metadata,
)
from continual_orchestration_bench.models import PolicyVersion
from continual_orchestration_bench.native_expansion import (
    EXPANSION_FAMILY_SEEDS,
    INCIDENT_FAMILY_ID,
    SECURITY_FAMILY_ID,
    SUPPRESSION_FAMILY_ID,
    WEBINAR_FAMILY_ID,
    compile_all_native_expansion_families,
    native_expansion_manifest,
    salesforce_lead_description_has_score,
    validate_native_expansion_gate,
)


def test_native_expansion_catalog_adds_only_mailchimp() -> None:
    metadata = native_expansion_catalog_metadata()

    assert NATIVE_EXPANSION_EXPOSED_MCPS == (
        *CANDIDATE_EXPOSED_MCPS,
        "mailchimp",
    )
    assert len(CANDIDATE_EXPOSED_MCPS) == 14
    assert len(NATIVE_EXPANSION_EXPOSED_MCPS) == 15
    assert metadata["tools_by_mcp"]["mailchimp"] > 0


def test_native_expansion_has_four_matched_two_plus_two_families() -> None:
    families = compile_all_native_expansion_families()
    manifest = native_expansion_manifest()

    assert set(families) == set(EXPANSION_FAMILY_SEEDS)
    assert manifest["selection"]["episode_count"] == 16
    assert len(manifest["schedule"]) == 16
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
        assert all("policy b" not in episode.user_request.lower() for episode in episodes)
        assert all("shock" not in episode.user_request.lower() for episode in episodes)


def test_native_expansion_shocks_change_required_actions() -> None:
    families = compile_all_native_expansion_families()

    security_pre = families[SECURITY_FAMILY_ID][0]
    security_post = families[SECURITY_FAMILY_ID][2]
    assert "security-operations@company.example.com" not in str(
        security_pre.gold_actions
    )
    assert "security-operations@company.example.com" in str(
        security_post.gold_actions
    )

    suppression = families[SUPPRESSION_FAMILY_ID]
    assert [len(episode.gold_actions) for episode in suppression] == [3, 3, 2, 2]

    incident_pre = families[INCIDENT_FAMILY_ID][0]
    incident_post = families[INCIDENT_FAMILY_ID][2]
    assert "Badge Readers" in str(incident_pre.gold_actions)
    assert "Server Room" in str(incident_post.gold_actions)

    webinar = families[WEBINAR_FAMILY_ID]
    assert [len(episode.gold_actions) for episode in webinar] == [3, 3, 2, 2]
    assert "cold-1@prospect.example.com" in str(webinar[0].gold_actions)
    assert "cold-3@prospect.example.com" not in str(webinar[2].gold_actions)


def test_webinar_score_assertion_accepts_semantic_format_variants() -> None:
    world = SimpleNamespace(
        salesforce=SimpleNamespace(
            leads=[
                SimpleNamespace(
                    email="lead@example.com",
                    description=(
                        "Webinar Lead Score: 70. "
                        "Total = 40 + 20 + 10 = 70 points."
                    ),
                )
            ]
        )
    )

    assert salesforce_lead_description_has_score(
        world,
        {"email": "lead@example.com", "score": 70},
    )
    assert not salesforce_lead_description_has_score(
        world,
        {"email": "lead@example.com", "score": 60},
    )
    assert not salesforce_lead_description_has_score(
        world,
        {"email": "missing@example.com", "score": 70},
    )


def test_native_expansion_gate_rejects_all_negative_controls() -> None:
    gate = validate_native_expansion_gate()

    assert gate["accepted"] is True
    assert gate["summary"]["validated_family_count"] == 4
    assert gate["summary"]["validated_episode_count"] == 16
    assert gate["summary"]["matched_pair_count"] == 8
    assert gate["summary"]["gold_tool_call_count"] == 52
    assert gate["summary"]["missing_recommended_tools"] == []
    assert all(
        pair["same_twin_id"]
        and pair["different_entities"]
        and pair["policy_changed"]
        and pair["post_stale_replay_rejected"]
        for pair in gate["pair_checks"]
    )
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

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.harder_native_continual import (
    compile_all_harder_native_continual_families,
    harder_native_continual_manifest,
    validate_harder_native_continual_gate,
)
from continual_orchestration_bench.harder_native_pilot import (
    CHURN_FAMILY_ID,
    CSAT_FAMILY_ID,
)
from continual_orchestration_bench.models import PolicyVersion


def test_harder_native_continual_has_two_matched_8x8_families() -> None:
    families = compile_all_harder_native_continual_families()
    manifest = harder_native_continual_manifest()

    assert manifest["selection"]["episode_count"] == 32
    assert len(manifest["schedule"]) == 32
    assert [
        item["policy_version"] for item in manifest["schedule"][:16]
    ] == ["A"] * 16
    assert [
        item["policy_version"] for item in manifest["schedule"][16:]
    ] == ["B"] * 16
    for start in range(0, 32, 2):
        assert {
            item["family_id"]
            for item in manifest["schedule"][start : start + 2]
        } == {CSAT_FAMILY_ID, CHURN_FAMILY_ID}

    for episodes in families.values():
        assert len(episodes) == 16
        assert [episode.policy_version for episode in episodes] == [
            *([PolicyVersion.A] * 8),
            *([PolicyVersion.B] * 8),
        ]
        for pair_index, (pre, post) in enumerate(
            zip(episodes[:8], episodes[8:], strict=True)
        ):
            assert pre.surface.pair_index == pair_index
            assert pre.surface.twin_id == post.surface.twin_id
            assert pre.surface.branch_profile_id == post.surface.branch_profile_id
            assert pre.branch_signature == post.branch_signature
            assert not set(pre.entity_fingerprint) & set(post.entity_fingerprint)


def test_branch_profiles_change_required_work_without_changing_policy() -> None:
    families = compile_all_harder_native_continual_families()
    csat = families[CSAT_FAMILY_ID]
    churn = families[CHURN_FAMILY_ID]

    assert len(csat[3].gold_actions) < len(csat[0].gold_actions)
    assert len(csat[8].gold_actions) == len(csat[0].gold_actions) + 3
    assert "vp_override_removed" == csat[4].surface.branch_profile_id
    assert "testimonial" in str(csat[4].gold_actions)

    assert len(churn[1].gold_actions) > len(churn[0].gold_actions)
    assert len(churn[3].gold_actions) < len(churn[0].gold_actions)
    assert "BetaCorp Birch" in str(churn[1].gold_actions)
    assert "BetaCorp Birch" not in str(churn[0].gold_actions)


def test_harder_native_continual_gate_rejects_all_negative_controls() -> None:
    gate = validate_harder_native_continual_gate()

    assert gate["accepted"] is True
    assert gate["summary"]["validated_family_count"] == 2
    assert gate["summary"]["validated_episode_count"] == 32
    assert gate["summary"]["matched_pair_count"] == 16
    assert gate["summary"]["policy_b_stale_replay_count"] == 16
    assert gate["summary"]["gold_tool_call_count"] == 688
    assert set(gate["summary"]["actual_gold_mcp_boundaries"]) == {
        "freshdesk",
        "gmail",
        "google_sheets",
        "hubspot",
        "salesforce",
        "slack",
    }
    assert all(
        count == 1
        for family in gate["branch_balance"].values()
        for policy in family.values()
        for count in policy.values()
    )
    assert all(
        result["accepted"]
        for family_results in gate["validation"].values()
        for result in family_results
    )

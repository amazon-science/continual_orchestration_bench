# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.derived_shock_continual import (
    EVENT_FAMILY_ID,
    GDPR_FAMILY_ID,
    DerivedPolicyVersion,
    compile_all_derived_ab_families,
)
from continual_orchestration_bench.unified_continual import (
    UNIFIED_FAMILY_ORDER,
    compile_all_unified_continual_families,
    unified_continual_manifest,
    validate_unified_continual_gate,
)


def test_derived_families_have_canonical_eight_a_eight_b_structure() -> None:
    families = compile_all_derived_ab_families()

    assert set(families) == {EVENT_FAMILY_ID, GDPR_FAMILY_ID}
    for episodes in families.values():
        assert len(episodes) == 16
        assert [episode.policy_version for episode in episodes] == [
            *([DerivedPolicyVersion.A] * 8),
            *([DerivedPolicyVersion.B] * 8),
        ]
        assert all(episode.experiment_arm is None for episode in episodes)


def test_unified_manifest_has_eight_families_and_128_episodes() -> None:
    families = compile_all_unified_continual_families()
    manifest = unified_continual_manifest()
    schedule = manifest["schedule"]

    assert tuple(families) == UNIFIED_FAMILY_ORDER
    assert manifest["selection"]["family_count"] == 8
    assert manifest["selection"]["episode_count"] == 128
    assert manifest["selection"]["pre_shock_episode_count"] == 64
    assert manifest["selection"]["post_shock_episode_count"] == 64
    assert manifest["tool_catalog"]["tool_count"] == 226
    assert [item["policy_version"] for item in schedule[:64]] == ["A"] * 64
    assert [item["policy_version"] for item in schedule[64:]] == ["B"] * 64
    for start in range(0, 128, 8):
        assert {
            item["family_id"] for item in schedule[start : start + 8]
        } == set(UNIFIED_FAMILY_ORDER)


def test_unified_gate_validates_all_128_episodes() -> None:
    gate = validate_unified_continual_gate()

    assert gate["accepted"] is True
    assert gate["summary"]["validated_family_count"] == 8
    assert gate["summary"]["validated_episode_count"] == 128
    assert gate["summary"]["pre_shock_episode_count"] == 64
    assert gate["summary"]["post_shock_episode_count"] == 64
    assert gate["summary"]["matched_pair_count"] == 64
    assert gate["summary"]["missing_required_tools"] == []
    assert gate["schedule_checks"]["policy_counts"] == {"A": 64, "B": 64}
    assert gate["schedule_checks"]["no_adjacent_same_family"] is True

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.candidate_common import (
    CANDIDATE_EXPOSED_MCPS,
    candidate_catalog_metadata,
)
from continual_orchestration_bench.candidate_selection import (
    SELECTED_SEEDS,
    candidate_selection_manifest,
    validate_candidate_selection_gate,
)


def test_candidate_manifest_freezes_four_eight_by_eight_families() -> None:
    manifest = candidate_selection_manifest()

    assert len(CANDIDATE_EXPOSED_MCPS) == 14
    assert manifest["selection"]["family_count"] == 4
    assert manifest["selection"]["episode_count"] == 64
    assert manifest["selection"]["pre_shock_episode_count"] == 32
    assert manifest["selection"]["post_shock_episode_count"] == 32
    assert tuple(manifest["selection"]["seed_tasks"]) == SELECTED_SEEDS
    assert all(
        family["episode_count"] == 16
        and family["matched_pairs"]
        == [[index, index + 8] for index in range(8)]
        for family in manifest["family_manifests"]
    )


def test_candidate_catalog_extends_without_changing_default_catalog() -> None:
    metadata = candidate_catalog_metadata()

    assert metadata["exposed_mcps"] == list(CANDIDATE_EXPOSED_MCPS)
    assert metadata["tool_count"] > 130
    assert all(
        metadata["tools_by_mcp"][boundary] > 0
        for boundary in CANDIDATE_EXPOSED_MCPS
    )


def test_combined_candidate_selection_gate_passes() -> None:
    gate = validate_candidate_selection_gate()

    assert gate["accepted"] is True
    assert gate["summary"]["validated_family_count"] == 4
    assert gate["summary"]["validated_episode_count"] == 64
    assert gate["summary"]["actual_gold_mcp_boundary_count"] == 11
    assert gate["summary"]["missing_recommended_tools"] == []
    assert gate["summary"]["interleave_valid"] is True
    assert all(family["accepted"] for family in gate["families"])
    assert all(
        len(family["actual_gold_traces"]) == 16
        for family in gate["families"]
    )

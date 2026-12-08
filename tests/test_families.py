# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.families import (
    EXPOSED_MCPS,
    FAMILIES,
    SHOCKS,
    full_tool_names,
    load_seed_task,
    validate_seed_contracts,
)


def test_four_native_seed_tasks_are_available() -> None:
    for family in FAMILIES:
        task = load_seed_task(family.family_id)

        assert task["task"] == family.seed_task_name
        assert task["info"]["initial_state"]
        assert task["info"]["assertions"]
        assert task["info"]["zapier_tools"]


def test_full_catalog_exposes_all_eight_mcps() -> None:
    names = full_tool_names()

    assert len(EXPOSED_MCPS) == 8
    for service in EXPOSED_MCPS:
        assert any(name.startswith(service + "_") for name in names)


def test_all_seed_tools_are_in_the_fixed_full_catalog() -> None:
    validation = validate_seed_contracts()

    assert validation["accepted"] is True
    assert all(not family["missing_from_full_catalog"] for family in validation["families"])


def test_each_shock_is_final_state_only() -> None:
    assert len(SHOCKS) == 4
    for shock in SHOCKS:
        rendered = str(shock.to_dict()).lower()
        assert shock.final_state_requirements
        assert shock.newly_required_tools
        assert "must_precede" not in rendered
        assert "organization_rejection" not in rendered

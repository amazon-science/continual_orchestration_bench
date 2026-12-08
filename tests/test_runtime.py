# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.automationbench_runtime import (
    AutomationBenchRuntime,
)
from continual_orchestration_bench.families import (
    CAMPAIGN,
    load_seed_task,
)


def test_runtime_exposes_fixed_full_catalog_on_native_seed() -> None:
    runtime = AutomationBenchRuntime(load_seed_task(CAMPAIGN))

    assert "salesforce_contact_add_to_campaign" in runtime.tool_names
    assert "salesforce_note_create" in runtime.tool_names
    assert "quickbooks_create_bill" in runtime.tool_names
    assert "gmail_send_email" in runtime.tool_names


def test_runtime_has_no_policy_interception() -> None:
    task = load_seed_task(CAMPAIGN)
    runtime = AutomationBenchRuntime(task)

    result = runtime.execute(
        "salesforce_contact_add_to_campaign",
        {
            "CampaignId": "701xx000001STU1",
            "ContactId": "003xx000004MNO1",
            "Status": "Sent",
        },
    )

    assert result.is_error is False
    assert runtime.world.salesforce.campaign_members


def test_runtime_retains_assertion_diagnostics_only_after_scoring() -> None:
    runtime = AutomationBenchRuntime(load_seed_task(CAMPAIGN))

    assert runtime.assertion_results == ()

    score = runtime.score()

    assert score.strict_success is False
    assert runtime.assertion_results
    assert all(
        set(result) >= {"type", "passed", "excluded", "params"}
        for result in runtime.assertion_results
    )


def test_runtime_accepts_an_explicit_mcp_catalog() -> None:
    runtime = AutomationBenchRuntime(
        load_seed_task(CAMPAIGN),
        exposed_mcps=("google_sheets", "gorgias"),
    )

    assert runtime.exposed_mcps == ("google_sheets", "gorgias")
    assert all(
        name.startswith(("google_sheets_", "gorgias_"))
        for name in runtime.tool_names
    )
    assert runtime.world.meta.allowed_services == [
        "google_sheets",
        "gorgias",
    ]

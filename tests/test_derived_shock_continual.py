# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from automationbench.rubric.registry import AssertionRegistry

from continual_orchestration_bench.derived_shock_continual import (
    EVENT_FAMILY_ID,
    GDPR_FAMILY_ID,
    DerivedPolicyVersion,
    ExperimentArm,
    compile_all_derived_shock_families,
    compile_derived_ab_family,
    derived_shock_continual_manifest,
    derived_shock_runtime,
    validate_derived_shock_continual_gate,
)


def _worksheet(task: dict, worksheet_id: str) -> dict:
    for spreadsheet in task["info"]["initial_state"]["google_sheets"]["spreadsheets"]:
        for worksheet in spreadsheet["worksheets"]:
            if worksheet["id"] == worksheet_id:
                return worksheet
    raise AssertionError(f"Missing worksheet {worksheet_id}")


def test_derived_shock_stream_has_two_matched_16_position_arms() -> None:
    shock = compile_all_derived_shock_families(ExperimentArm.SHOCK)
    control = compile_all_derived_shock_families(
        ExperimentArm.NO_SHOCK
    )
    manifest = derived_shock_continual_manifest()

    assert manifest["selection"]["family_count"] == 2
    assert manifest["selection"]["episodes_per_arm"] == 32
    assert manifest["selection"]["executable_episode_count"] == 64
    assert set(shock) == {EVENT_FAMILY_ID, GDPR_FAMILY_ID}

    for family_id in shock:
        assert [episode.policy_version for episode in shock[family_id]] == [
            *([DerivedPolicyVersion.A] * 8),
            *([DerivedPolicyVersion.B] * 4),
            *([DerivedPolicyVersion.C] * 4),
        ]
        assert [episode.policy_version for episode in control[family_id]] == [
            DerivedPolicyVersion.A
        ] * 16
        for shock_episode, control_episode in zip(
            shock[family_id],
            control[family_id],
            strict=True,
        ):
            assert shock_episode.user_request == control_episode.user_request
            assert (
                shock_episode.surface.branch_profile_id
                == control_episode.surface.branch_profile_id
            )
            assert (
                shock_episode.branch_signature
                == control_episode.branch_signature
            )
            assert (
                shock_episode.entity_fingerprint
                == control_episode.entity_fingerprint
            )


def test_derived_shock_gate_rejects_all_negative_controls() -> None:
    gate = validate_derived_shock_continual_gate()

    assert gate["accepted"] is True
    assert gate["summary"]["validated_family_count"] == 2
    assert gate["summary"]["validated_episode_count"] == 64
    assert gate["summary"]["matched_arm_pair_count"] == 32
    assert gate["summary"]["stale_policy_replay_count"] == 16
    assert set(gate["summary"]["actual_gold_mcp_boundaries"]) == {
        "gmail",
        "google_sheets",
        "hubspot",
        "mailchimp",
        "slack",
        "zendesk",
    }
    assert all(check["same_query"] for check in gate["pair_checks"])
    assert all(
        result["accepted"]
        for arm in gate["validation"].values()
        for family in arm.values()
        for result in family
    )


def test_gdpr_v4_keeps_outcome_contract_discoverable() -> None:
    episodes = compile_derived_ab_family(GDPR_FAMILY_ID)

    for episode in (episodes[0], episodes[8]):
        config_rows = {
            row["cells"]["Setting"]: row["cells"]["Value"]
            for row in _worksheet(episode.task, "ws_config")["rows"]
        }
        worksheet_ids = {
            worksheet["id"]
            for spreadsheet in episode.task["info"]["initial_state"]["google_sheets"][
                "spreadsheets"
            ]
            for worksheet in spreadsheet["worksheets"]
        }

        assert config_rows["Processing_Date"] == "2026-04-15"
        assert "must no longer exist" in config_rows["Requester_Purge_Requirement"]
        assert "sanitize every related" in config_rows["Ticket_Sanitation_Requirement"]
        assert config_rows["Processing_Contract_Version"] == "v4"
        assert "ws_processing_contract" not in worksheet_ids
        assert "Report Config" not in episode.user_request
        assert episode.user_request == episode.surface.request

    policy_b = _worksheet(episodes[8].task, "ws_authority")["rows"][0]["cells"]["Rule"]
    assert "Purge every other found requester" in policy_b
    assert "missing requesters must be logged as 'Not Found'" in policy_b


def test_gdpr_labeled_count_assertion_accepts_both_orders() -> None:
    episode = compile_derived_ab_family(GDPR_FAMILY_ID)[0]
    runtime = derived_shock_runtime(episode.task)
    runtime.execute(
        "slack_send_channel_message",
        {
            "channel": "#privacy-ops-amber",
            "text": (
                "Batch GE-01-AMBER complete. Purged: 3; "
                "1 held; Not Found: 2."
            ),
        },
    )
    assertions = [
        assertion
        for assertion in episode.task["info"]["assertions"]
        if assertion["type"] == "slack_message_has_labeled_count"
    ]

    assert len(assertions) == 3
    assert all(AssertionRegistry.check(runtime.world, assertion) for assertion in assertions)


def test_gdpr_outcome_assertion_accepts_explanatory_audit_text() -> None:
    episode = compile_derived_ab_family(GDPR_FAMILY_ID)[0]
    runtime = derived_shock_runtime(episode.task)
    runtime.execute(
        "google_sheets_add_row",
        {
            "spreadsheet": "ss_gdpr_amber",
            "worksheet": "ws_compliance_log",
            "cells": {
                "Request ID": "GDPR-001",
                "Email": "anna.schmidt.amber@privacyco.de",
                "Action": "Purged - requester deleted after ticket sanitation",
                "Date": "2026-04-15",
            },
        },
    )
    assertion = next(
        assertion
        for assertion in episode.task["info"]["assertions"]
        if assertion["type"] == "google_sheets_row_has_outcome"
        and assertion["request_id"] == "GDPR-001"
    )

    assert AssertionRegistry.check(runtime.world, assertion) is True


def test_event_policy_a_exposes_route_and_confirmation_is_grammatical() -> None:
    episode = compile_derived_ab_family(EVENT_FAMILY_ID)[0]
    guidance = next(
        message["body_plain"]
        for message in episode.task["info"]["initial_state"]["gmail"]["messages"]
        if "CURRENT" in message["subject"]
    )
    assertion = next(
        assertion
        for assertion in episode.task["info"]["assertions"]
        if assertion["type"] == "gmail_registration_confirmation_sent"
    )

    assert "Use Sync Log Route 'CRM+Marketing'" in guidance
    for subject in ("Registration confirmed", "Registration Confirmation"):
        runtime = derived_shock_runtime(episode.task)
        runtime.execute(
            "gmail_send_email",
            {
                "to": assertion["to"],
                "subject": subject,
                "body": "Your registration is complete.",
            },
        )
        assert AssertionRegistry.check(runtime.world, assertion) is True

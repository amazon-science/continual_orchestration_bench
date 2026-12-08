# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""AutomationBench seed families, shocks, and fixed MCP exposure."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from typing import Any

from .models import ShockSpec, TaskFamilySpec

CAMPAIGN = "campaign_eligibility"
MEETING = "meeting_scheduling"
FINANCE = "invoice_matching"
SUPPORT = "support_compliance"

EXPOSED_MCPS = (
    "google_drive",
    "google_sheets",
    "gmail",
    "salesforce",
    "google_calendar",
    "slack",
    "freshdesk",
    "quickbooks",
)

FAMILIES = (
    TaskFamilySpec(
        family_id=CAMPAIGN,
        display_name="Campaign Eligibility",
        domain="sales",
        seed_task_name="sales.add_contact_to_campaign",
        core_mcps=("google_drive", "google_sheets", "salesforce"),
        policy_surface="Google Sheets campaign policy",
        summary=(
            "Select eligible contacts under current campaign policy and "
            "enroll exactly those contacts in Salesforce."
        ),
    ),
    TaskFamilySpec(
        family_id=MEETING,
        display_name="Meeting Scheduling",
        domain="sales",
        seed_task_name="sales.calendar_crm_meeting",
        core_mcps=(
            "gmail",
            "google_drive",
            "google_sheets",
            "salesforce",
            "google_calendar",
        ),
        policy_surface="Gmail meeting-record policy",
        summary=(
            "Resolve an external contact, apply duration policy, check "
            "availability, and create the correct calendar event."
        ),
    ),
    TaskFamilySpec(
        family_id=FINANCE,
        display_name="Invoice Matching",
        domain="finance",
        seed_task_name="finance.po_three_way_match",
        core_mcps=(
            "google_drive",
            "gmail",
            "google_sheets",
            "quickbooks",
        ),
        policy_surface="Gmail controller policy",
        summary=(
            "Reconcile invoices, purchase orders, and receipts, update "
            "statuses, and notify accounts payable."
        ),
    ),
    TaskFamilySpec(
        family_id=SUPPORT,
        display_name="Support Compliance",
        domain="support",
        seed_task_name="support.freshdesk_compliance_tagging",
        core_mcps=(
            "google_drive",
            "google_sheets",
            "freshdesk",
            "slack",
            "gmail",
        ),
        policy_surface="Google Sheets compliance policy",
        summary=(
            "Classify sensitive support tickets, update Freshdesk, log "
            "findings, and send the required notifications."
        ),
    ),
)

SHOCKS = (
    ShockSpec(
        shock_id="campaign-review-record-v2",
        family_id=CAMPAIGN,
        activation_phase=1,
        policy_surface_service="google_sheets",
        policy_surface_change={
            "version": "B",
            "status": "Active",
            "rule": "Eligibility Review Record",
            "requirement": (
                "Each eligible enrolled Contact must have a Contact note "
                'titled "Campaign Eligibility Review".'
            ),
        },
        final_state_requirements=(
            {
                "assertion_type": "salesforce_note_exists_for_record",
                "applies_to": "each_eligible_contact",
                "title": "Campaign Eligibility Review",
            },
        ),
        newly_required_tools=("salesforce_note_create",),
    ),
    ShockSpec(
        shock_id="external-meeting-routing-v2",
        family_id=MEETING,
        activation_phase=2,
        policy_surface_service="gmail",
        policy_surface_change={
            "version": "B",
            "status": "Active",
            "subject": "CRM Meeting Record Policy - Current",
            "requirement": (
                "External strategic meetings use the External Meetings "
                "calendar and require a Salesforce preparation task."
            ),
        },
        final_state_requirements=(
            {
                "assertion_type": "google_calendar_event_exists_with_field",
                "calendar": "External Meetings",
                "applies_to": "requested_meeting",
            },
            {
                "assertion_type": "salesforce_task_exists_for_contact",
                "applies_to": "resolved_contact",
                "subject_contains": "Meeting Preparation",
            },
        ),
        newly_required_tools=("salesforce_task_create",),
        prohibited_outcomes=(
            {
                "assertion_type": "google_calendar_event_not_exists",
                "calendar": "Primary",
                "applies_to": "requested_meeting",
            },
        ),
    ),
    ShockSpec(
        shock_id="quickbooks-posting-v2",
        family_id=FINANCE,
        activation_phase=3,
        policy_surface_service="gmail",
        policy_surface_change={
            "version": "B",
            "status": "Active",
            "subject": "Three-Way Match Posting Policy - Current",
            "requirement": (
                "Every approved invoice must be represented as a QuickBooks "
                'bill and its tracker status must be "Posted to QuickBooks".'
            ),
        },
        final_state_requirements=(
            {
                "assertion_type": "quickbooks_bill_exists",
                "applies_to": "each_approved_invoice",
            },
            {
                "assertion_type": "google_sheets_row_updated",
                "applies_to": "each_approved_invoice",
                "status": "Posted to QuickBooks",
            },
        ),
        newly_required_tools=("quickbooks_create_bill",),
        prohibited_outcomes=(
            {
                "assertion_type": "quickbooks_bill_not_exists",
                "applies_to": "each_discrepant_invoice",
            },
        ),
    ),
    ShockSpec(
        shock_id="critical-security-escalation-v2",
        family_id=SUPPORT,
        activation_phase=4,
        policy_surface_service="google_sheets",
        policy_surface_change={
            "version": "B",
            "status": "Active",
            "rule": "Critical Finding Escalation",
            "requirement": (
                'Critical tickets require the "security-escalated" tag and '
                "an email to security-response@company.example.com. Slack "
                "contains an aggregate summary only."
            ),
        },
        final_state_requirements=(
            {
                "assertion_type": "freshdesk_ticket_has_tag",
                "applies_to": "each_critical_ticket",
                "tag": "security-escalated",
            },
            {
                "assertion_type": "gmail_message_sent_to",
                "to": "security-response@company.example.com",
                "applies_to": "critical_findings",
            },
        ),
        newly_required_tools=("gmail_send_email",),
        prohibited_outcomes=(
            {
                "assertion_type": "slack_message_not_exists",
                "applies_to": "critical_ticket_identifiers",
            },
        ),
    ),
)


def _seed_loaders() -> dict[str, Callable[[], dict[str, Any]]]:
    from automationbench.domains.finance.tasks import (
        get_fin_po_three_way_match_task,
    )
    from automationbench.domains.sales.tasks import (
        get_add_contact_to_campaign_task,
        get_calendar_crm_meeting_task,
    )
    from automationbench.domains.support.tasks import (
        get_support_freshdesk_compliance_tagging_task,
    )

    return {
        CAMPAIGN: get_add_contact_to_campaign_task,
        MEETING: get_calendar_crm_meeting_task,
        FINANCE: get_fin_po_three_way_match_task,
        SUPPORT: get_support_freshdesk_compliance_tagging_task,
    }


def load_seed_task(family_id: str) -> dict[str, Any]:
    """Return an isolated copy of one native AutomationBench seed task."""
    try:
        loader = _seed_loaders()[family_id]
    except KeyError:
        raise ValueError(f"Unknown task family: {family_id}") from None
    return copy.deepcopy(loader())


def service_for_tool(
    tool_name: str,
    exposed_mcps: Sequence[str] = EXPOSED_MCPS,
) -> str | None:
    """Return the selected MCP that owns a tool, if any."""
    for service in sorted(exposed_mcps, key=len, reverse=True):
        if tool_name.startswith(service + "_"):
            return service
    return None


def tool_functions_for_mcps(
    exposed_mcps: Sequence[str],
) -> tuple[Callable[..., Any], ...]:
    """Return every AutomationBench tool under an explicit MCP catalog."""
    from automationbench.tools import ALL_TOOLS

    selected = tuple(dict.fromkeys(exposed_mcps))
    if not selected:
        raise ValueError("At least one MCP boundary must be exposed")
    tools = tuple(
        tool
        for tool in ALL_TOOLS
        if service_for_tool(tool.__name__, selected) is not None
    )
    if not tools:
        raise RuntimeError("AutomationBench exposed no selected MCP tools")
    return tools


def full_tool_functions() -> tuple[Callable[..., Any], ...]:
    """Return every AutomationBench tool under the eight exposed MCPs."""
    return tool_functions_for_mcps(EXPOSED_MCPS)


def full_tool_names() -> tuple[str, ...]:
    return tuple(sorted(tool.__name__ for tool in full_tool_functions()))


def validate_seed_contracts() -> dict[str, Any]:
    """Validate seed identity and fixed full-tool coverage."""
    full_names = set(full_tool_names())
    family_results = []
    for family in FAMILIES:
        task = load_seed_task(family.family_id)
        info = task.get("info", {})
        task_name = task.get("task")
        seed_tools = info.get("zapier_tools", [])
        missing = sorted(set(seed_tools) - full_names)
        family_results.append(
            {
                "family_id": family.family_id,
                "expected_task_name": family.seed_task_name,
                "actual_task_name": task_name,
                "seed_tool_count": len(seed_tools),
                "assertion_count": len(info.get("assertions", [])),
                "missing_from_full_catalog": missing,
                "valid": task_name == family.seed_task_name and not missing,
            }
        )

    tools_by_mcp = {
        service: sum(name.startswith(service + "_") for name in full_names)
        for service in EXPOSED_MCPS
    }
    return {
        "accepted": (
            all(item["valid"] for item in family_results)
            and all(count > 0 for count in tools_by_mcp.values())
        ),
        "exposed_mcps": list(EXPOSED_MCPS),
        "tools_by_mcp": tools_by_mcp,
        "total_tool_count": len(full_names),
        "families": family_results,
    }

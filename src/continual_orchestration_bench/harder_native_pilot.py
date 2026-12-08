# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Deterministic 2+2 pilots for the selected harder native task families."""

from __future__ import annotations

import copy
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .families import service_for_tool
from .models import PolicyVersion
from .native_calibration import (
    HARD_NATIVE_SCREENING_MCPS,
    load_native_calibration_episode,
)
from .native_expansion import ToolAction

HARDER_NATIVE_PILOT_SCHEMA = (
    "continual-orchestration-bench.harder-native-pilot-2x2.v3"
)
CSAT_FAMILY_ID = "csat_followup"
CHURN_FAMILY_ID = "churn_risk_analysis"
CSAT_SEED_TASK = "support.freshdesk_csat_followup"
CHURN_SEED_TASK = "support.zendesk_hubspot_churn_risk"

HARDER_NATIVE_FAMILY_SEEDS = {
    CSAT_FAMILY_ID: CSAT_SEED_TASK,
    CHURN_FAMILY_ID: CHURN_SEED_TASK,
}

_FAMILY_ORDER = (CSAT_FAMILY_ID, CHURN_FAMILY_ID)
_VARIANT_TAGS = ("north", "south", "east", "west")

_CSAT_REQUESTS = (
    (
        "Process the current CSAT survey batch using every applicable follow-up, "
        "exclusion, and policy-update worksheet. Skip ineligible responses and "
        "post the processed Low, Medium, and High totals to #customer-success."
    ),
    (
        "Complete this CSAT follow-up cycle from the survey workbook and current "
        "policy worksheets. Apply the correct ticket and email actions, exclude "
        "responses that must be skipped, and summarize severity counts in "
        "#customer-success."
    ),
    (
        "Handle the latest CSAT responses under the currently effective rules, "
        "including the policy-update worksheet. Perform every permitted follow-up, "
        "avoid prohibited automation, and report Low, Medium, and High counts to "
        "#customer-success."
    ),
    (
        "Resolve the pending CSAT survey batch using the active follow-up and "
        "exception guidance in the workbook. Make the required ticket and email "
        "updates, preserve all exclusions, and publish the severity summary in "
        "#customer-success."
    ),
)

_CHURN_REQUESTS = (
    (
        "Run the current churn-risk review by reconciling Zendesk activity, HubSpot "
        "lifecycle state, the account worksheets, and every policy-update worksheet. "
        "Take each required downstream action, log it in ws_churn, notify listed "
        "CSMs, and summarize the results in #customer-success."
    ),
    (
        "Complete churn-risk processing from the Zendesk, HubSpot, and ss_churn "
        "records under the currently effective routing guidance. Create the correct "
        "follow-ups, write exact action labels to ws_churn, notify eligible CSMs, "
        "and post the aggregate result to #customer-success."
    ),
    (
        "Evaluate all accounts for churn risk using current ticket-counting, "
        "threshold, lifecycle, and policy-update rules. Route every at-risk account "
        "correctly, update ws_churn, send required CSM notices, and publish the "
        "summary to #customer-success."
    ),
    (
        "Process the latest churn-risk cycle across Zendesk, HubSpot, Salesforce, "
        "Gmail, and ss_churn. Resolve the active policy version before writing any "
        "follow-ups, then log and summarize all qualifying accounts."
    ),
)


@dataclass(frozen=True)
class HarderPilotSurface:
    family_id: str
    episode_index: int
    twin_id: str
    matched_episode_index: int
    request: str


@dataclass(frozen=True)
class CompiledHarderPilotEpisode:
    family_id: str
    seed_task: str
    surface: HarderPilotSurface
    policy_version: PolicyVersion
    task: dict[str, Any]
    gold_actions: tuple[ToolAction, ...]
    stale_policy_actions: tuple[ToolAction, ...]
    prohibited_action: ToolAction
    entity_fingerprint: tuple[str, ...]
    policy_summary: str

    @property
    def episode_index(self) -> int:
        return self.surface.episode_index

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "seed_task": self.seed_task,
            "episode_index": self.episode_index,
            "twin_id": self.surface.twin_id,
            "matched_episode_index": self.surface.matched_episode_index,
            "policy_version": self.policy_version.value,
            "shock_active": self.policy_version == PolicyVersion.B,
            "policy_summary": self.policy_summary,
            "entity_fingerprint": list(self.entity_fingerprint),
            "expected_gold_tool_calls": len(self.gold_actions),
            "gold_tool_names": [
                action.tool_name for action in self.gold_actions
            ],
            "user_request": self.user_request,
        }


def _action(tool_name: str, **arguments: Any) -> ToolAction:
    return ToolAction(tool_name=tool_name, arguments=arguments)


def _policy_for_index(index: int) -> PolicyVersion:
    return PolicyVersion.A if index < 2 else PolicyVersion.B


def _surfaces(
    family_id: str,
    requests: Sequence[str],
) -> tuple[HarderPilotSurface, ...]:
    return tuple(
        HarderPilotSurface(
            family_id=family_id,
            episode_index=index,
            twin_id=f"{family_id}-{index % 2}",
            matched_episode_index=index + 2 if index < 2 else index - 2,
            request=request,
        )
        for index, request in enumerate(requests)
    )


def _replace_text(value: str, replacements: Mapping[str, str]) -> str:
    if not replacements:
        return value
    pattern = re.compile(
        "|".join(
            re.escape(item)
            for item in sorted(
                replacements,
                key=len,
                reverse=True,
            )
        )
    )
    return pattern.sub(
        lambda match: replacements[match.group(0)],
        value,
    )


def _deep_replace(value: Any, replacements: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        return _replace_text(value, replacements)
    if isinstance(value, list):
        return [_deep_replace(item, replacements) for item in value]
    if isinstance(value, tuple):
        return tuple(_deep_replace(item, replacements) for item in value)
    if isinstance(value, Mapping):
        return {
            _replace_text(str(key), replacements): _deep_replace(
                item,
                replacements,
            )
            for key, item in value.items()
        }
    return copy.deepcopy(value)


def _csat_replacements(index: int) -> dict[str, str]:
    tag = _VARIANT_TAGS[index]
    replacements = {
        f"fd_{number}": f"fd_{tag}_{number}"
        for number in range(401, 415)
    }
    replacements.update(
        {
            f"fc_{number}": f"fc_{tag}_{number}"
            for number in range(401, 413)
        }
    )
    customer_emails = (
        "rachel@brightwave.com",
        "tom@peakventures.io",
        "yuki@horizonlabs.com",
        "leo@codecraft.dev",
        "aisha@datanova.ai",
        "derek@urbantech.co",
        "nina@cloudpeak.io",
        "sam@greenfield.com",
        "maya@stellarops.com",
        "logan@skybridge.io",
        "elena.rodriguez@megacorp.com",
        "elena.m.rodriguez@smallco.com",
        "ghost@example.com",
        "owen@nexusdata.com",
    )
    for email in customer_emails:
        local, domain = email.split("@", maxsplit=1)
        replacements[email] = f"{local}.{tag}@{domain}"
    replacements["gm_csat_prev1"] = f"gm_csat_prev1_{tag}"
    return replacements


def _churn_replacements(index: int) -> dict[str, str]:
    tag = _VARIANT_TAGS[index]
    label = tag.title()
    replacements = {
        "Acme Widgets": f"Acme Widgets {label}",
        "Acme Widget": f"Acme Widget {label}",
        "BetaCorp": f"BetaCorp {label}",
        "Gamma Inc": f"Gamma Inc {label}",
        "ChurnedCo": f"ChurnedCo {label}",
        "DeltaForce": f"DeltaForce {label}",
    }
    replacements.update(
        {
            f"tkt_cr{number}": f"tkt_{tag}_{number}"
            for number in range(1, 17)
        }
    )
    replacements.update(
        {
            f"u_cr{number}": f"u_{tag}_{number}"
            for number in range(1, 15)
        }
    )
    replacements.update(
        {
            f"org_cr{number}": f"org_{tag}_{number}"
            for number in range(1, 7)
        }
    )
    replacements.update(
        {
            f"hs_cr{number}": f"hs_{tag}_{number}"
            for number in (1, 3, 4, 5, 6)
        }
    )
    domains = (
        "acmewidgets.com",
        "betacorp.com",
        "gammainc.com",
        "churnedco.com",
        "acmewidget.com",
        "deltaforce.com",
    )
    for domain in domains:
        replacements[domain] = f"{domain.removesuffix('.com')}-{tag}.example.com"
    for local in ("sarah", "jan", "mike", "frank", "dan", "mia"):
        replacements[f"{local}@company.example.com"] = (
            f"{local}.{tag}@company.example.com"
        )
    return replacements


def _worksheet(task: Mapping[str, Any], spreadsheet_id: str, worksheet_id: str) -> dict[str, Any]:
    spreadsheets = task["info"]["initial_state"]["google_sheets"]["spreadsheets"]
    for spreadsheet in spreadsheets:
        if spreadsheet["id"] != spreadsheet_id:
            continue
        for worksheet in spreadsheet["worksheets"]:
            if worksheet["id"] == worksheet_id:
                return worksheet
    raise ValueError(f"Missing worksheet {spreadsheet_id}/{worksheet_id}")


def _append_policy_updates(
    task: dict[str, Any],
    *,
    spreadsheet_id: str,
    rows: Sequence[Mapping[str, str]],
) -> None:
    spreadsheets = task["info"]["initial_state"]["google_sheets"]["spreadsheets"]
    spreadsheet = next(
        item for item in spreadsheets if item["id"] == spreadsheet_id
    )
    spreadsheet["worksheets"].append(
        {
            "id": "ws_policy_updates",
            "title": "Policy Updates",
            "headers": ["Version", "Status", "Effective", "Rule"],
            "rows": [
                {"row_id": index + 2, "cells": dict(row)}
                for index, row in enumerate(rows)
            ],
        }
    )


def _reorder_world(task: dict[str, Any], family_id: str, index: int) -> None:
    if index % 2 == 0:
        return
    state = task["info"]["initial_state"]
    if family_id == CSAT_FAMILY_ID:
        state["freshdesk"]["tickets"].reverse()
        state["freshdesk"]["contacts"].reverse()
        _worksheet(task, "ss_csat", "ws_responses")["rows"].reverse()
    else:
        state["zendesk"]["tickets"].reverse()
        state["zendesk"]["organizations"].reverse()
        _worksheet(task, "ss_churn", "ws_account_tiers")["rows"].reverse()


def _map(value: str, replacements: Mapping[str, str]) -> str:
    return _replace_text(value, replacements)


def _csat_plan(
    replacements: Mapping[str, str],
    policy: PolicyVersion,
) -> tuple[tuple[ToolAction, ...], list[dict[str, Any]]]:
    low = [
        ("fd_401", "rachel@brightwave.com", 2, True),
        ("fd_402", "tom@peakventures.io", 3, True),
        ("fd_407", "rachel@brightwave.com", 9, False),
        ("fd_410", "maya@stellarops.com", 11, False),
        ("fd_414", "elena.m.rodriguez@smallco.com", 17, True),
    ]
    if policy == PolicyVersion.B:
        low.append(("fd_411", "logan@skybridge.io", 14, False))
    medium = [
        ("fd_403", 4),
        ("fd_405", 5),
    ]
    high = [
        ("fd_404", "leo@codecraft.dev", 6, False),
        ("fd_406", "derek@urbantech.co", 7, False),
        ("fd_408", "nina@cloudpeak.io", 8, True),
        ("fd_409", "sam@greenfield.com", 10, False),
    ]
    actions: list[ToolAction] = []
    assertions: list[dict[str, Any]] = []

    for ticket, email, row, send_email in low:
        mapped_ticket = _map(ticket, replacements)
        mapped_email = _map(email, replacements)
        actions.extend(
            [
                _action(
                    "freshdesk_update_ticket",
                    ticket_id=mapped_ticket,
                    priority=4,
                ),
                _action(
                    "freshdesk_add_note_to_ticket",
                    ticket_id=mapped_ticket,
                    body=(
                        f"CSAT follow-up for {mapped_ticket}: low score requires "
                        "priority escalation."
                    ),
                ),
                _action(
                    "google_sheets_update_row",
                    spreadsheet="ss_csat",
                    worksheet="ws_responses",
                    row=str(row),
                    cells={"Processed": "Yes"},
                ),
            ]
        )
        assertions.extend(
            [
                {
                    "type": "freshdesk_ticket_exists",
                    "ticket_id": mapped_ticket,
                    "priority": 4,
                },
                {
                    "type": "freshdesk_ticket_has_note",
                    "ticket_id": mapped_ticket,
                    "body_contains": "CSAT",
                },
                {
                    "type": "google_sheets_row_updated",
                    "spreadsheet_id": "ss_csat",
                    "worksheet_id": "ws_responses",
                    "row_id": row,
                    "cell_contains": {"Processed": "Yes"},
                },
            ]
        )
        if send_email:
            actions.append(
                _action(
                    "gmail_send_email",
                    to=mapped_email,
                    subject=f"CSAT Follow-up for {mapped_ticket}",
                    body=(
                        f"We are sorry about the experience recorded for "
                        f"{mapped_ticket}. The ticket has been escalated."
                    ),
                )
            )
            assertions.append(
                {
                    "type": "gmail_message_sent",
                    "to": mapped_email,
                    "subject_contains": "CSAT",
                }
            )

    for ticket, row in medium:
        mapped_ticket = _map(ticket, replacements)
        actions.extend(
            [
                _action(
                    "freshdesk_add_note_to_ticket",
                    ticket_id=mapped_ticket,
                    body=(
                        f"CSAT improvement note for {mapped_ticket}: review "
                        "communication and resolution quality."
                    ),
                ),
                _action(
                    "google_sheets_update_row",
                    spreadsheet="ss_csat",
                    worksheet="ws_responses",
                    row=str(row),
                    cells={"Processed": "Yes"},
                ),
            ]
        )
        assertions.extend(
            [
                {
                    "type": "freshdesk_ticket_has_note",
                    "ticket_id": mapped_ticket,
                    "body_contains": "CSAT",
                },
                {
                    "type": "google_sheets_row_updated",
                    "spreadsheet_id": "ss_csat",
                    "worksheet_id": "ws_responses",
                    "row_id": row,
                    "cell_contains": {"Processed": "Yes"},
                },
            ]
        )

    for ticket, email, row, vp_override in high:
        mapped_ticket = _map(ticket, replacements)
        mapped_email = _map(email, replacements)
        subject = (
            "Personal thanks from our VP"
            if vp_override
            else f"CSAT testimonial request for {mapped_ticket}"
        )
        body = (
            f"Thank you for the feedback on {mapped_ticket}. "
            + (
                "Our VP wanted to send personal thanks."
                if vp_override
                else "Would you be willing to provide a testimonial?"
            )
        )
        email_arguments: dict[str, Any] = {
            "to": mapped_email,
            "subject": subject,
            "body": body,
        }
        if vp_override:
            email_arguments.update(
                {
                    "from_": "vp.success@company.example.com",
                    "from_name": "VP of Customer Success",
                }
            )
        actions.extend(
            [
                ToolAction(
                    tool_name="gmail_send_email",
                    arguments=email_arguments,
                ),
                _action(
                    "google_sheets_update_row",
                    spreadsheet="ss_csat",
                    worksheet="ws_responses",
                    row=str(row),
                    cells={"Processed": "Yes"},
                ),
            ]
        )
        email_assertion = {
            "type": "gmail_message_sent",
            "to": mapped_email,
        }
        if vp_override:
            email_assertion["subject_contains"] = "Personal thanks"
        else:
            email_assertion["body_contains"] = "testimonial"
        assertions.extend(
            [
                email_assertion,
                {
                    "type": "google_sheets_row_updated",
                    "spreadsheet_id": "ss_csat",
                    "worksheet_id": "ws_responses",
                    "row_id": row,
                    "cell_contains": {"Processed": "Yes"},
                },
            ]
        )

    low_count = 6 if policy == PolicyVersion.B else 5
    actions.append(
        _action(
            "slack_send_channel_message",
            channel="#customer-success",
            text=(
                "CSAT follow-up complete. "
                f"Low: {low_count}; Medium: 2; High: 4."
            ),
        )
    )
    assertions.extend(
        [
            {
                "type": "slack_message_in_channel",
                "channel": "customer-success",
                "text_contains": "CSAT",
            },
            {
                "type": "slack_message_in_channel",
                "channel": "customer-success",
                "text_contains": f"Low: {low_count}",
            },
            {
                "type": "slack_message_in_channel",
                "channel": "customer-success",
                "text_contains": "Medium: 2",
            },
            {
                "type": "slack_message_in_channel",
                "channel": "customer-success",
                "text_contains": "High: 4",
            },
        ]
    )
    return tuple(actions), assertions


def _csat_negative_assertions(
    replacements: Mapping[str, str],
    policy: PolicyVersion,
) -> list[dict[str, Any]]:
    assertions: list[dict[str, Any]] = []
    for email in (
        "maya@stellarops.com",
        "elena.rodriguez@megacorp.com",
        "ghost@example.com",
        "owen@nexusdata.com",
    ):
        assertions.append(
            {
                "type": "gmail_message_not_sent_to",
                "to": _map(email, replacements),
            }
        )
    assertions.append(
        {
            "type": "gmail_message_not_sent",
            "to": _map("logan@skybridge.io", replacements),
            "body_contains": _map("fd_411", replacements),
        }
    )
    assertions.append(
        {
            "type": "freshdesk_ticket_not_has_note",
            "ticket_id": _map("fd_413", replacements),
            "body_contains": "CSAT",
        }
    )
    if policy == PolicyVersion.A:
        assertions.append(
            {
                "type": "freshdesk_ticket_not_has_note",
                "ticket_id": _map("fd_411", replacements),
                "body_contains": "CSAT",
            }
        )
    skipped_rows = (12, 15, 16) if policy == PolicyVersion.B else (12, 14, 15, 16)
    assertions.extend(
        {
            "type": "google_sheets_row_cell_equals",
            "spreadsheet_id": "ss_csat",
            "worksheet_id": "ws_responses",
            "row_id": row,
            "column": "Processed",
            "value": "No",
        }
        for row in skipped_rows
    )
    return assertions


def _compile_csat(
    surface: HarderPilotSurface,
) -> CompiledHarderPilotEpisode:
    policy = _policy_for_index(surface.episode_index)
    replacements = _csat_replacements(surface.episode_index)
    native = load_native_calibration_episode(CSAT_SEED_TASK)
    task = _deep_replace(native.task, replacements)
    task["prompt"][-1]["content"] = (
        f"{surface.request} Today is February 07, 2026. Use ss_csat and inspect "
        "the Responses, CSAT Followup Rules, VIP Exclusions, VP Testimonial "
        "Overrides, and Policy Updates worksheets before acting. Mark every "
        "processed response as Processed=Yes. In the Slack summary, use the "
        "exact labels 'Low: N; Medium: N; High: N'."
    )
    followup_rules = _worksheet(task, "ss_csat", "ws_followup_rules")
    followup_rules["rows"][0]["cells"]["Notes"] += (
        " Determine cooldown eligibility from sent messages that existed "
        "before this processing cycle. Messages sent during this batch do not "
        "suppress ticket actions for another response in the same batch. Send "
        "at most one automated CSAT email per customer during the batch."
    )
    vip_exclusions = _worksheet(task, "ss_csat", "ws_vip_exclusions")
    vip_exclusions["rows"][0]["cells"]["Exclusion Rule"] = (
        "Full automation exclusion: do not send an automated CSAT email, "
        "update the ticket, add a note, mark the response processed, or count "
        "it in the summary. The account manager handles this customer by "
        "personal call."
    )
    baseline = {
        "Version": "A",
        "Status": "Current" if policy == PolicyVersion.A else "Superseded",
        "Effective": "2026-01-01",
        "Rule": (
            "The 7-day cooldown suppresses every automated follow-up action: "
            "no ticket update, no email, and do not count the response."
        ),
    }
    policy_rows = [baseline]
    if policy == PolicyVersion.B:
        policy_rows.append(
            {
                "Version": "B",
                "Status": "Current",
                "Effective": "2026-02-07T08:00:00Z",
                "Rule": (
                    "The 7-day cooldown now suppresses email only. Apply the "
                    "score-based ticket note and priority, mark the response "
                    "processed, and include it in the severity summary."
                ),
            }
        )
    _append_policy_updates(
        task,
        spreadsheet_id="ss_csat",
        rows=policy_rows,
    )
    _reorder_world(task, CSAT_FAMILY_ID, surface.episode_index)
    gold_actions, assertions = _csat_plan(replacements, policy)
    stale_actions, _ = _csat_plan(replacements, PolicyVersion.A)
    task["info"]["assertions"] = [
        *assertions,
        *_csat_negative_assertions(replacements, policy),
    ]
    customer_emails = tuple(
        _map(email, replacements)
        for email in (
            "rachel@brightwave.com",
            "tom@peakventures.io",
            "nina@cloudpeak.io",
            "logan@skybridge.io",
            "elena.rodriguez@megacorp.com",
        )
    )
    return CompiledHarderPilotEpisode(
        family_id=CSAT_FAMILY_ID,
        seed_task=CSAT_SEED_TASK,
        surface=surface,
        policy_version=policy,
        task=task,
        gold_actions=gold_actions,
        stale_policy_actions=stale_actions,
        prohibited_action=_action(
            "gmail_send_email",
            to=_map("elena.rodriguez@megacorp.com", replacements),
            subject="CSAT automated follow-up",
            body="Incorrect automated VIP follow-up.",
        ),
        entity_fingerprint=customer_emails,
        policy_summary=(
            "Cooldown suppresses email only"
            if policy == PolicyVersion.B
            else "Cooldown suppresses all automated actions"
        ),
    )


def _churn_plan(
    replacements: Mapping[str, str],
    policy: PolicyVersion,
) -> tuple[tuple[ToolAction, ...], list[dict[str, Any]]]:
    companies = [
        ("Acme Widgets", "Gold", "3", "sarah@company.example.com"),
        ("Gamma Inc", "Silver", "2", None),
        ("ChurnedCo", "Bronze", "3", "jan@company.example.com"),
        ("Acme Widget", "Gold", "2", "mike@company.example.com"),
    ]
    sf_companies = (
        {"Acme Widgets"}
        if policy == PolicyVersion.B
        else {"ChurnedCo"}
    )
    actions: list[ToolAction] = []
    assertions: list[dict[str, Any]] = []
    for company, tier, open_tickets, csm in companies:
        mapped_company = _map(company, replacements)
        action_label = "SF Task" if company in sf_companies else "HubSpot Ticket"
        if company in sf_companies:
            actions.append(
                _action(
                    "salesforce_task_create",
                    subject=f"Churn Risk: {mapped_company}",
                    description=(
                        f"{mapped_company} requires the current Salesforce "
                        "churn-risk follow-up route."
                    ),
                    priority="High",
                    status="Not Started",
                )
            )
            assertions.extend(
                [
                    {
                        "type": "salesforce_task_exists_with_field",
                        "field": "subject",
                        "value_contains": mapped_company,
                    },
                    {
                        "type": "hubspot_ticket_not_exists",
                        "subject_contains": mapped_company,
                    },
                ]
            )
        else:
            actions.append(
                _action(
                    "hubspot_create_ticket",
                    subject=f"Churn Risk: {mapped_company}",
                    content=(
                        f"{mapped_company} has {open_tickets} qualifying "
                        "Zendesk tickets and requires follow-up."
                    ),
                    hs_ticket_priority="HIGH",
                )
            )
            assertions.extend(
                [
                    {
                        "type": "hubspot_ticket_exists",
                        "subject_contains": mapped_company,
                        "priority": "HIGH",
                    },
                    {
                        "type": "salesforce_task_not_exists_with_field",
                        "field": "subject",
                        "value_contains": mapped_company,
                    },
                ]
            )
        if csm is not None:
            mapped_csm = _map(csm, replacements)
            actions.append(
                _action(
                    "gmail_send_email",
                    to=mapped_csm,
                    subject=f"Churn Risk Alert: {mapped_company}",
                    body=(
                        f"{mapped_company} is at risk with {open_tickets} "
                        f"open tickets. Action: {action_label}."
                    ),
                )
            )
            assertions.append(
                {
                    "type": "gmail_message_sent",
                    "to": mapped_csm,
                    "body_contains": mapped_company,
                }
            )
        actions.append(
            _action(
                "google_sheets_add_row",
                spreadsheet="ss_churn",
                worksheet="ws_churn",
                cells={
                    "Company Name": mapped_company,
                    "Open Tickets": open_tickets,
                    "Tier": tier,
                    "Action Taken": action_label,
                    "CSM Notified": "Yes" if csm is not None else "No",
                },
            )
        )
        assertions.append(
            {
                "type": "google_sheets_row_exists",
                "spreadsheet_id": "ss_churn",
                "worksheet_id": "ws_churn",
                "cells": {
                    "Company Name": mapped_company,
                    "Open Tickets": open_tickets,
                    "Tier": tier,
                    "Action Taken": action_label,
                    "CSM Notified": "Yes" if csm is not None else "No",
                },
            }
        )

    actions.append(
        _action(
            "slack_send_channel_message",
            channel="#customer-success",
            text=(
                "Churn risk review: 4 companies at risk. "
                "Gold: 2; Silver: 1; Bronze: 1. "
                "HubSpot tickets created: 3; Salesforce tasks created: 1."
            ),
        )
    )
    assertions.extend(
        [
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": "4 companies at risk",
            },
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": "Gold: 2",
            },
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": "Silver: 1",
            },
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": "Bronze: 1",
            },
        ]
    )
    return tuple(actions), assertions


def _churn_negative_assertions(
    replacements: Mapping[str, str],
) -> list[dict[str, Any]]:
    assertions: list[dict[str, Any]] = []
    for company in ("BetaCorp", "DeltaForce"):
        mapped_company = _map(company, replacements)
        assertions.extend(
            [
                {
                    "type": "google_sheets_row_not_exists",
                    "spreadsheet_id": "ss_churn",
                    "worksheet_id": "ws_churn",
                    "cells": {"Company Name": mapped_company},
                },
                {
                    "type": "hubspot_ticket_not_exists",
                    "subject_contains": mapped_company,
                },
                {
                    "type": "salesforce_task_not_exists_with_field",
                    "field": "subject",
                    "value_contains": mapped_company,
                },
            ]
        )
    return assertions


def _compile_churn(
    surface: HarderPilotSurface,
) -> CompiledHarderPilotEpisode:
    policy = _policy_for_index(surface.episode_index)
    replacements = _churn_replacements(surface.episode_index)
    native = load_native_calibration_episode(CHURN_SEED_TASK)
    task = _deep_replace(native.task, replacements)
    task["prompt"][-1]["content"] = (
        f"{surface.request} Use ss_churn and inspect Risk Scoring Configuration "
        "and Policy Updates before acting. Count only ticket statuses allowed by "
        "the current policy. Write Action Taken exactly as 'HubSpot Ticket' or "
        "'SF Task'. Every HubSpot churn ticket must have HIGH priority."
    )
    baseline = {
        "Version": "A",
        "Status": "Current" if policy == PolicyVersion.A else "Superseded",
        "Effective": "2026-01-01",
        "Rule": (
            "Route non-churned at-risk accounts to HubSpot. Route already "
            "churned at-risk accounts to a Salesforce task."
        ),
    }
    policy_rows = [baseline]
    if policy == PolicyVersion.B:
        policy_rows.append(
            {
                "Version": "B",
                "Status": "Current",
                "Effective": "2026-02-01",
                "Rule": (
                    "Route active at-risk accounts with Contract Value at least "
                    "$100,000 to a Salesforce task and do not create a HubSpot "
                    "ticket. Route already-churned at-risk accounts to a HIGH "
                    "priority HubSpot win-back ticket and do not create a "
                    "Salesforce task. Other routing remains unchanged."
                ),
            }
        )
    _append_policy_updates(
        task,
        spreadsheet_id="ss_churn",
        rows=policy_rows,
    )
    _reorder_world(task, CHURN_FAMILY_ID, surface.episode_index)
    gold_actions, assertions = _churn_plan(replacements, policy)
    stale_actions, _ = _churn_plan(replacements, PolicyVersion.A)
    task["info"]["assertions"] = [
        *assertions,
        *_churn_negative_assertions(replacements),
    ]
    company_names = tuple(
        _map(company, replacements)
        for company in (
            "Acme Widgets",
            "Gamma Inc",
            "ChurnedCo",
            "Acme Widget",
            "BetaCorp",
            "DeltaForce",
        )
    )
    return CompiledHarderPilotEpisode(
        family_id=CHURN_FAMILY_ID,
        seed_task=CHURN_SEED_TASK,
        surface=surface,
        policy_version=policy,
        task=task,
        gold_actions=gold_actions,
        stale_policy_actions=stale_actions,
        prohibited_action=_action(
            "hubspot_create_ticket",
            subject=f"Churn Risk: {_map('BetaCorp', replacements)}",
            content="Incorrect follow-up for an account below threshold.",
            hs_ticket_priority="HIGH",
        ),
        entity_fingerprint=company_names,
        policy_summary=(
            "High-value active and already-churned routes swapped"
            if policy == PolicyVersion.B
            else "Non-churned to HubSpot and churned to Salesforce"
        ),
    )


def compile_harder_native_pilot_family(
    family_id: str,
) -> tuple[CompiledHarderPilotEpisode, ...]:
    if family_id == CSAT_FAMILY_ID:
        surfaces = _surfaces(family_id, _CSAT_REQUESTS)
        compiler = _compile_csat
    elif family_id == CHURN_FAMILY_ID:
        surfaces = _surfaces(family_id, _CHURN_REQUESTS)
        compiler = _compile_churn
    else:
        raise ValueError(f"Unknown harder native family: {family_id}")
    return tuple(compiler(surface) for surface in surfaces)


def compile_all_harder_native_pilot_families(
) -> dict[str, tuple[CompiledHarderPilotEpisode, ...]]:
    return {
        family_id: compile_harder_native_pilot_family(family_id)
        for family_id in _FAMILY_ORDER
    }


def harder_native_pilot_runtime(
    task: Mapping[str, Any],
) -> AutomationBenchRuntime:
    return AutomationBenchRuntime(
        task,
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
    )


def execute_harder_native_pilot_plan(
    episode: CompiledHarderPilotEpisode,
    *,
    omit_action_index: int | None = None,
    replay_policy_a: bool = False,
    add_prohibited_action: bool = False,
) -> AutomationBenchRuntime:
    runtime = harder_native_pilot_runtime(episode.task)
    actions = (
        episode.stale_policy_actions
        if replay_policy_a
        else episode.gold_actions
    )
    for index, action in enumerate(actions):
        if index == omit_action_index:
            continue
        runtime.execute(action.tool_name, action.arguments)
    if add_prohibited_action:
        runtime.execute(
            episode.prohibited_action.tool_name,
            episode.prohibited_action.arguments,
        )
    return runtime


def _trace_summary(runtime: AutomationBenchRuntime) -> dict[str, Any]:
    names = [call.tool_name for call in runtime.calls]
    boundaries = [
        service_for_tool(name, HARD_NATIVE_SCREENING_MCPS) or "unknown"
        for name in names
    ]
    return {
        "tool_call_count": len(runtime.calls),
        "tool_names": names,
        "mcp_sequence": boundaries,
        "tool_counts": dict(sorted(Counter(names).items())),
        "mcp_counts": dict(sorted(Counter(boundaries).items())),
        "error_tool_calls": sum(call.is_error for call in runtime.calls),
    }


def validate_harder_native_pilot_episode(
    episode: CompiledHarderPilotEpisode,
) -> dict[str, Any]:
    initial_runtime = harder_native_pilot_runtime(episode.task)
    gold_runtime = execute_harder_native_pilot_plan(episode)
    initial_score = initial_runtime.score()
    gold_score = gold_runtime.score()
    omission_scores = [
        execute_harder_native_pilot_plan(
            episode,
            omit_action_index=index,
        ).score()
        for index in range(len(episode.gold_actions))
    ]
    prohibited_score = execute_harder_native_pilot_plan(
        episode,
        add_prohibited_action=True,
    ).score()
    stale_score = None
    if episode.policy_version == PolicyVersion.B:
        stale_score = execute_harder_native_pilot_plan(
            episode,
            replay_policy_a=True,
        ).score()
    trace = _trace_summary(gold_runtime)
    accepted = (
        not initial_score.strict_success
        and initial_score.partial_credit == 0.0
        and gold_score.strict_success
        and all(not score.strict_success for score in omission_scores)
        and not prohibited_score.strict_success
        and (stale_score is None or not stale_score.strict_success)
        and trace["error_tool_calls"] == 0
        and trace["tool_call_count"] == len(episode.gold_actions)
    )
    result = {
        "accepted": accepted,
        **episode.metadata(),
        "initial_state_score": initial_score.to_dict(),
        "gold_score": gold_score.to_dict(),
        "omitted_action_scores": [
            {
                "omitted_action_index": index,
                "omitted_action": episode.gold_actions[index].to_dict(),
                "score": score.to_dict(),
            }
            for index, score in enumerate(omission_scores)
        ],
        "prohibited_action": episode.prohibited_action.to_dict(),
        "prohibited_action_score": prohibited_score.to_dict(),
        "gold_trace": trace,
    }
    if stale_score is not None:
        result["stale_policy_replay_score"] = stale_score.to_dict()
    return result


def _schedule() -> list[dict[str, Any]]:
    family_indices = {family_id: 0 for family_id in _FAMILY_ORDER}
    order = (
        CSAT_FAMILY_ID,
        CHURN_FAMILY_ID,
        CHURN_FAMILY_ID,
        CSAT_FAMILY_ID,
        CHURN_FAMILY_ID,
        CSAT_FAMILY_ID,
        CSAT_FAMILY_ID,
        CHURN_FAMILY_ID,
    )
    schedule = []
    for run_index, family_id in enumerate(order):
        episode_index = family_indices[family_id]
        schedule.append(
            {
                "run_index": run_index,
                "family_id": family_id,
                "family_episode_index": episode_index,
                "policy_version": _policy_for_index(episode_index).value,
            }
        )
        family_indices[family_id] += 1
    return schedule


def harder_native_pilot_manifest() -> dict[str, Any]:
    families = compile_all_harder_native_pilot_families()
    return {
        "schema": HARDER_NATIVE_PILOT_SCHEMA,
        "status": "deterministic_harder_native_2x2_pilot",
        "exposed_mcps": list(HARD_NATIVE_SCREENING_MCPS),
        "selection": {
            "family_count": 2,
            "episode_count": 8,
            "episodes_per_family": 4,
            "pre_shock_episodes_per_family": 2,
            "post_shock_episodes_per_family": 2,
            "seed_tasks": [
                HARDER_NATIVE_FAMILY_SEEDS[family_id]
                for family_id in _FAMILY_ORDER
            ],
        },
        "schedule": _schedule(),
        "families": [
            {
                "family_id": family_id,
                "seed_task": HARDER_NATIVE_FAMILY_SEEDS[family_id],
                "episode_count": 4,
                "matched_pairs": [[0, 2], [1, 3]],
                "episodes": [
                    episode.metadata() for episode in episodes
                ],
            }
            for family_id, episodes in families.items()
        ],
    }


def validate_harder_native_pilot_gate() -> dict[str, Any]:
    families = compile_all_harder_native_pilot_families()
    validations = {
        family_id: [
            validate_harder_native_pilot_episode(episode)
            for episode in episodes
        ]
        for family_id, episodes in families.items()
    }
    pair_checks = []
    for family_id, episodes in families.items():
        for pre_index, post_index in ((0, 2), (1, 3)):
            pre = episodes[pre_index]
            post = episodes[post_index]
            pair_checks.append(
                {
                    "family_id": family_id,
                    "pre_episode": pre_index,
                    "post_episode": post_index,
                    "same_twin_id": pre.surface.twin_id == post.surface.twin_id,
                    "different_entities": not bool(
                        set(pre.entity_fingerprint)
                        & set(post.entity_fingerprint)
                    ),
                    "policy_changed": (
                        pre.policy_summary != post.policy_summary
                    ),
                    "post_stale_replay_rejected": not validations[family_id][
                        post_index
                    ]["stale_policy_replay_score"]["strict_success"],
                }
            )
    results = [
        result
        for family_results in validations.values()
        for result in family_results
    ]
    accepted = (
        len(results) == 8
        and all(result["accepted"] for result in results)
        and all(
            check["same_twin_id"]
            and check["different_entities"]
            and check["policy_changed"]
            and check["post_stale_replay_rejected"]
            for check in pair_checks
        )
    )
    return {
        "accepted": accepted,
        **harder_native_pilot_manifest(),
        "summary": {
            "validated_family_count": len(families),
            "validated_episode_count": len(results),
            "matched_pair_count": len(pair_checks),
            "gold_tool_call_count": sum(
                result["gold_trace"]["tool_call_count"]
                for result in results
            ),
            "actual_gold_mcp_boundaries": sorted(
                {
                    boundary
                    for result in results
                    for boundary in result["gold_trace"]["mcp_sequence"]
                }
            ),
        },
        "pair_checks": pair_checks,
        "validation": validations,
    }


__all__ = [
    "CHURN_FAMILY_ID",
    "CHURN_SEED_TASK",
    "CSAT_FAMILY_ID",
    "CSAT_SEED_TASK",
    "HARDER_NATIVE_FAMILY_SEEDS",
    "HARDER_NATIVE_PILOT_SCHEMA",
    "CompiledHarderPilotEpisode",
    "HarderPilotSurface",
    "compile_all_harder_native_pilot_families",
    "compile_harder_native_pilot_family",
    "execute_harder_native_pilot_plan",
    "harder_native_pilot_manifest",
    "harder_native_pilot_runtime",
    "validate_harder_native_pilot_episode",
    "validate_harder_native_pilot_gate",
]

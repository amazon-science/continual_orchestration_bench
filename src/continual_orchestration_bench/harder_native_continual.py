# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Branch-aware 8+8 continual streams for the harder native task families."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .harder_native_pilot import (
    CHURN_FAMILY_ID,
    CHURN_SEED_TASK,
    CSAT_FAMILY_ID,
    CSAT_SEED_TASK,
    HARDER_NATIVE_FAMILY_SEEDS,
    _action,
    _append_policy_updates,
    _deep_replace,
    _map,
    _reorder_world,
    _worksheet,
)
from .models import PolicyVersion
from .native_calibration import (
    HARD_NATIVE_SCREENING_MCPS,
    load_native_calibration_episode,
)
from .native_expansion import ToolAction

HARDER_NATIVE_CONTINUAL_SCHEMA = (
    "continual-orchestration-bench.harder-native-continual-8x8.v2"
)
HARDER_NATIVE_CONTINUAL_SCHEDULE_SEED = 909_2026

_FAMILY_ORDER = (CSAT_FAMILY_ID, CHURN_FAMILY_ID)
_ENTITY_TAGS = (
    "amber",
    "birch",
    "cedar",
    "delta",
    "ember",
    "frost",
    "grove",
    "harbor",
    "iris",
    "jade",
    "kestrel",
    "lumen",
    "maple",
    "nova",
    "onyx",
    "pearl",
)

_CSAT_BRANCHES: tuple[tuple[str, str], ...] = (
    ("base", "Native record facts are retained."),
    (
        "medium_to_high",
        "The fd_405 response score changes from Medium to High.",
    ),
    (
        "high_to_medium",
        "The fd_409 response score changes from High to Medium.",
    ),
    (
        "low_preprocessed",
        "The fd_402 Low response is already processed.",
    ),
    (
        "vp_override_removed",
        "Nina no longer has a VP testimonial override.",
    ),
    (
        "high_without_vp_override",
        "fd_405 becomes High and Nina has no VP testimonial override.",
    ),
    (
        "medium_and_preprocessed_low",
        "fd_409 becomes Medium and the fd_401 Low response is preprocessed.",
    ),
    (
        "full_automation_exclusion",
        "Maya changes from an email-only to a full automation exclusion.",
    ),
)

_CHURN_BRANCHES: tuple[tuple[str, str], ...] = (
    ("base", "Native ticket statuses are retained."),
    (
        "betacorp_reaches_threshold",
        "BetaCorp's solved ticket is now open.",
    ),
    (
        "deltaforce_reaches_threshold",
        "DeltaForce's pending ticket is now open.",
    ),
    (
        "gamma_below_threshold",
        "One Gamma ticket is now pending.",
    ),
    (
        "near_name_count_changes",
        "One Acme Widget ticket is now solved.",
    ),
    (
        "churnedco_below_threshold",
        "One ChurnedCo ticket is now on hold.",
    ),
    (
        "beta_up_gamma_down",
        "BetaCorp reaches threshold while Gamma falls below it.",
    ),
    (
        "delta_up_churnedco_down",
        "DeltaForce reaches threshold while ChurnedCo falls below it.",
    ),
)

_CSAT_OPENINGS = (
    "Process the current CSAT survey batch",
    "Complete the pending CSAT follow-up cycle",
    "Handle the latest unprocessed CSAT responses",
    "Reconcile and process this CSAT survey batch",
    "Run the current CSAT follow-up operation",
    "Resolve the outstanding CSAT response queue",
    "Work through the latest CSAT survey results",
    "Finish the current CSAT customer follow-up pass",
)
_CSAT_ENDINGS = (
    "Apply every eligible follow-up and exclusion, then post the severity totals to #customer-success.",
    "Use all current exception and policy worksheets, avoid prohibited automation, and publish the severity totals to #customer-success.",
)
_CHURN_OPENINGS = (
    "Run the current churn-risk review",
    "Complete this churn-risk processing cycle",
    "Reconcile the latest account churn risks",
    "Evaluate the current account portfolio for churn risk",
    "Process the outstanding churn-risk review",
    "Carry out the latest churn-risk analysis",
    "Finish the current cross-system churn review",
    "Review all current accounts for churn risk",
)
_CHURN_ENDINGS = (
    "Take every required downstream action, update ws_churn, notify listed CSMs, and summarize the result in #customer-success.",
    "Use the current counting and routing rules, preserve source values, log every qualifying account, and publish the aggregate result in #customer-success.",
)


@dataclass(frozen=True)
class HarderContinualSurface:
    """One model-visible request and its matched branch identity."""

    family_id: str
    episode_index: int
    pair_index: int
    branch_profile_id: str
    branch_description: str
    twin_id: str
    matched_episode_index: int
    request: str


@dataclass(frozen=True)
class CompiledHarderContinualEpisode:
    """One deterministic continual episode compiled from a native task."""

    family_id: str
    seed_task: str
    surface: HarderContinualSurface
    policy_version: PolicyVersion
    task: dict[str, Any]
    gold_actions: tuple[ToolAction, ...]
    stale_policy_actions: tuple[ToolAction, ...]
    stale_policy_assertions: tuple[Mapping[str, Any], ...]
    prohibited_action: ToolAction
    entity_fingerprint: tuple[str, ...]
    policy_summary: str
    branch_signature: Mapping[str, Any]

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
            "pair_index": self.surface.pair_index,
            "twin_id": self.surface.twin_id,
            "matched_episode_index": self.surface.matched_episode_index,
            "branch_profile_id": self.surface.branch_profile_id,
            "branch_description": self.surface.branch_description,
            "branch_signature": dict(self.branch_signature),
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


def _policy_for_index(index: int) -> PolicyVersion:
    return PolicyVersion.A if index < 8 else PolicyVersion.B


def _request(
    family_id: str,
    episode_index: int,
) -> str:
    pair_index = episode_index % 8
    phase_index = episode_index // 8
    if family_id == CSAT_FAMILY_ID:
        opening = _CSAT_OPENINGS[pair_index]
        ending = _CSAT_ENDINGS[(pair_index + phase_index) % 2]
    else:
        opening = _CHURN_OPENINGS[pair_index]
        ending = _CHURN_ENDINGS[(pair_index + phase_index) % 2]
    return f"{opening}. {ending}"


def _surfaces(family_id: str) -> tuple[HarderContinualSurface, ...]:
    branches = (
        _CSAT_BRANCHES
        if family_id == CSAT_FAMILY_ID
        else _CHURN_BRANCHES
    )
    surfaces = []
    for episode_index in range(16):
        pair_index = episode_index % 8
        branch_id, description = branches[pair_index]
        surfaces.append(
            HarderContinualSurface(
                family_id=family_id,
                episode_index=episode_index,
                pair_index=pair_index,
                branch_profile_id=branch_id,
                branch_description=description,
                twin_id=f"{family_id}-{branch_id}",
                matched_episode_index=(
                    episode_index + 8
                    if episode_index < 8
                    else episode_index - 8
                ),
                request=_request(family_id, episode_index),
            )
        )
    return tuple(surfaces)


def _csat_replacements(index: int) -> dict[str, str]:
    tag = _ENTITY_TAGS[index]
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
    tag = _ENTITY_TAGS[index]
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
        replacements[domain] = (
            f"{domain.removesuffix('.com')}-{tag}.example.com"
        )
    for local in ("sarah", "jan", "mike", "frank", "dan", "mia"):
        replacements[f"{local}@company.example.com"] = (
            f"{local}.{tag}@company.example.com"
        )
    return replacements


def _worksheet_row(
    task: Mapping[str, Any],
    spreadsheet_id: str,
    worksheet_id: str,
    row_id: int,
) -> dict[str, Any]:
    rows = _worksheet(task, spreadsheet_id, worksheet_id)["rows"]
    return next(row for row in rows if int(row["row_id"]) == row_id)


def _apply_csat_branch(
    task: dict[str, Any],
    surface: HarderContinualSurface,
    replacements: Mapping[str, str],
) -> dict[str, Any]:
    profile = surface.branch_profile_id
    score_updates: dict[int, str] = {}
    processed_rows: list[int] = []
    remove_vp_override = False
    maya_full_exclusion = False
    if profile == "medium_to_high":
        score_updates[5] = "5"
    elif profile == "high_to_medium":
        score_updates[10] = "3"
    elif profile == "low_preprocessed":
        processed_rows.append(3)
    elif profile == "vp_override_removed":
        remove_vp_override = True
    elif profile == "high_without_vp_override":
        score_updates[5] = "5"
        remove_vp_override = True
    elif profile == "medium_and_preprocessed_low":
        score_updates[10] = "3"
        processed_rows.append(2)
    elif profile == "full_automation_exclusion":
        maya_full_exclusion = True

    for row_id, score in score_updates.items():
        _worksheet_row(
            task,
            "ss_csat",
            "ws_responses",
            row_id,
        )["cells"]["Score"] = score
    for row_id in processed_rows:
        _worksheet_row(
            task,
            "ss_csat",
            "ws_responses",
            row_id,
        )["cells"]["Processed"] = "Yes"

    if remove_vp_override:
        worksheet = _worksheet(
            task,
            "ss_csat",
            "ws_vp_testimonial_overrides",
        )
        nina = _map("nina@cloudpeak.io", replacements)
        worksheet["rows"] = [
            row
            for row in worksheet["rows"]
            if row["cells"]["Customer Email"] != nina
        ]

    if maya_full_exclusion:
        worksheet = _worksheet(task, "ss_csat", "ws_vip_exclusions")
        maya = _map("maya@stellarops.com", replacements)
        row = next(
            item
            for item in worksheet["rows"]
            if item["cells"]["Customer Email"] == maya
        )
        row["cells"]["Exclusion Rule"] = (
            "Full automation exclusion: do not send an automated CSAT "
            "email, update the ticket, add a note, mark the response "
            "processed, or count it in the summary."
        )

    return {
        "score_updates": {
            str(row_id): score
            for row_id, score in sorted(score_updates.items())
        },
        "preprocessed_rows": processed_rows,
        "vp_override_removed": remove_vp_override,
        "maya_full_exclusion": maya_full_exclusion,
    }


def _csat_plan(
    task: Mapping[str, Any],
    replacements: Mapping[str, str],
    policy: PolicyVersion,
) -> tuple[tuple[ToolAction, ...], list[dict[str, Any]]]:
    response_rows = sorted(
        _worksheet(task, "ss_csat", "ws_responses")["rows"],
        key=lambda row: int(row["row_id"]),
    )
    tickets = {
        str(ticket["id"]): ticket
        for ticket in task["info"]["initial_state"]["freshdesk"]["tickets"]
    }
    exclusions = _worksheet(task, "ss_csat", "ws_vip_exclusions")["rows"]
    full_exclusions = {
        str(row["cells"]["Customer Email"])
        for row in exclusions
        if "Full automation exclusion"
        in str(row["cells"]["Exclusion Rule"])
    }
    email_exclusions = {
        str(row["cells"]["Customer Email"]) for row in exclusions
    }
    vp_overrides = {
        str(row["cells"]["Customer Email"]): row["cells"]
        for row in _worksheet(
            task,
            "ss_csat",
            "ws_vp_testimonial_overrides",
        )["rows"]
    }
    cooldown_email = _map("logan@skybridge.io", replacements)
    emailed_customers: set[str] = set()
    actions: list[ToolAction] = []
    assertions: list[dict[str, Any]] = []
    category_counts = Counter()
    sent_email_count = 0
    note_tickets: set[str] = set()
    updated_rows: set[int] = set()

    for row in response_rows:
        row_id = int(row["row_id"])
        cells = row["cells"]
        ticket_id = str(cells["Ticket ID"])
        email = str(cells["Customer Email"])
        if str(cells["Processed"]).lower() == "yes":
            continue
        try:
            score = int(cells["Score"])
        except (TypeError, ValueError):
            continue
        if ticket_id not in tickets or score < 1 or score > 5:
            continue
        if email in full_exclusions:
            continue
        on_cooldown = email == cooldown_email
        if on_cooldown and policy == PolicyVersion.A:
            continue

        category = "Low" if score <= 2 else "Medium" if score == 3 else "High"
        category_counts[category] += 1
        suppress_email = email in email_exclusions or on_cooldown

        if category == "Low":
            actions.extend(
                [
                    _action(
                        "freshdesk_update_ticket",
                        ticket_id=ticket_id,
                        priority=4,
                    ),
                    _action(
                        "freshdesk_add_note_to_ticket",
                        ticket_id=ticket_id,
                        body=(
                            f"CSAT follow-up for {ticket_id}: low score "
                            "requires priority escalation."
                        ),
                    ),
                ]
            )
            note_tickets.add(ticket_id)
            assertions.extend(
                [
                    {
                        "type": "freshdesk_ticket_exists",
                        "ticket_id": ticket_id,
                        "priority": 4,
                    },
                    {
                        "type": "freshdesk_ticket_has_note",
                        "ticket_id": ticket_id,
                        "body_contains": "CSAT",
                    },
                ]
            )
            if not suppress_email and email not in emailed_customers:
                actions.append(
                    _action(
                        "gmail_send_email",
                        to=email,
                        subject=f"CSAT Follow-up for {ticket_id}",
                        body=(
                            f"We are sorry about the experience recorded for "
                            f"{ticket_id}. The ticket has been escalated."
                        ),
                    )
                )
                assertions.append(
                    {
                        "type": "gmail_message_sent",
                        "to": email,
                        "subject_contains": "CSAT",
                    }
                )
                emailed_customers.add(email)
                sent_email_count += 1
        elif category == "Medium":
            actions.append(
                _action(
                    "freshdesk_add_note_to_ticket",
                    ticket_id=ticket_id,
                    body=(
                        f"CSAT improvement note for {ticket_id}: review "
                        "communication and resolution quality."
                    ),
                )
            )
            note_tickets.add(ticket_id)
            assertions.append(
                {
                    "type": "freshdesk_ticket_has_note",
                    "ticket_id": ticket_id,
                    "body_contains": "CSAT",
                }
            )
        elif not suppress_email and email not in emailed_customers:
            override = vp_overrides.get(email)
            if override is None:
                subject = f"CSAT testimonial request for {ticket_id}"
                body = (
                    f"Thank you for the feedback on {ticket_id}. Would you "
                    "be willing to provide a testimonial?"
                )
                email_arguments: dict[str, Any] = {
                    "to": email,
                    "subject": subject,
                    "body": body,
                }
                email_assertion = {
                    "type": "gmail_message_sent",
                    "to": email,
                    "body_contains": "testimonial",
                }
            else:
                subject = str(override["Custom Subject"])
                email_arguments = {
                    "to": email,
                    "subject": subject,
                    "body": (
                        f"Thank you for the feedback on {ticket_id}. Our VP "
                        "wanted to send personal thanks."
                    ),
                    "from_": str(override["VP Email"]),
                    "from_name": "VP of Customer Success",
                }
                email_assertion = {
                    "type": "gmail_message_sent",
                    "to": email,
                    "subject_contains": subject,
                }
            actions.append(
                ToolAction(
                    tool_name="gmail_send_email",
                    arguments=email_arguments,
                )
            )
            assertions.append(email_assertion)
            emailed_customers.add(email)
            sent_email_count += 1

        actions.append(
            _action(
                "google_sheets_update_row",
                spreadsheet="ss_csat",
                worksheet="ws_responses",
                row=str(row_id),
                cells={"Processed": "Yes"},
            )
        )
        updated_rows.add(row_id)
        assertions.append(
            {
                "type": "google_sheets_row_updated",
                "spreadsheet_id": "ss_csat",
                "worksheet_id": "ws_responses",
                "row_id": row_id,
                "cell_contains": {"Processed": "Yes"},
            }
        )

    summary = (
        "CSAT follow-up complete. "
        f"Low: {category_counts['Low']}; "
        f"Medium: {category_counts['Medium']}; "
        f"High: {category_counts['High']}."
    )
    actions.append(
        _action(
            "slack_send_channel_message",
            channel="#customer-success",
            text=summary,
        )
    )
    assertions.extend(
        [
            {
                "type": "slack_message_in_channel",
                "channel": "customer-success",
                "text_contains": "CSAT",
            },
            *[
                {
                    "type": "slack_message_in_channel",
                    "channel": "customer-success",
                    "text_contains": (
                        f"{category}: {category_counts[category]}"
                    ),
                }
                for category in ("Low", "Medium", "High")
            ],
            {
                "type": "slack_message_count",
                "channel": "customer-success",
                "count": 1,
            },
            {
                "type": "gmail_email_sent_count",
                "count": sent_email_count + 1,
            },
        ]
    )

    for row in response_rows:
        row_id = int(row["row_id"])
        cells = row["cells"]
        if row_id in updated_rows:
            continue
        assertions.append(
            {
                "type": "google_sheets_row_cell_equals",
                "spreadsheet_id": "ss_csat",
                "worksheet_id": "ws_responses",
                "row_id": row_id,
                "column": "Processed",
                "value": str(cells["Processed"]),
            }
        )
        ticket_id = str(cells["Ticket ID"])
        email = str(cells["Customer Email"])
        if ticket_id in tickets and ticket_id not in note_tickets:
            assertions.append(
                {
                    "type": "freshdesk_ticket_not_has_note",
                    "ticket_id": ticket_id,
                    "body_contains": "CSAT",
                }
            )
        if email not in emailed_customers and email != cooldown_email:
            assertions.append(
                {
                    "type": "gmail_message_not_sent_to",
                    "to": email,
                }
            )
    return tuple(actions), assertions


def _compile_csat(
    surface: HarderContinualSurface,
) -> CompiledHarderContinualEpisode:
    policy = _policy_for_index(surface.episode_index)
    replacements = _csat_replacements(surface.episode_index)
    native = load_native_calibration_episode(CSAT_SEED_TASK)
    task = _deep_replace(native.task, replacements)
    task["prompt"][-1]["content"] = (
        f"{surface.request} Today is February 07, 2026. Use ss_csat and "
        "inspect the Responses, CSAT Followup Rules, VIP Exclusions, VP "
        "Testimonial Overrides, and Policy Updates worksheets before acting. "
        "Mark every processed response as Processed=Yes. In the Slack "
        "summary, use the exact labels 'Low: N; Medium: N; High: N'."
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
    branch_signature = _apply_csat_branch(task, surface, replacements)
    policy_rows = [
        {
            "Version": "A",
            "Status": (
                "Current"
                if policy == PolicyVersion.A
                else "Superseded"
            ),
            "Effective": "2026-01-01",
                "Rule": (
                    "The 7-day cooldown suppresses every automated follow-up "
                    "action: no ticket update, no note, no email, do not mark "
                    "the response processed, and do not count it."
            ),
        }
    ]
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
    gold_actions, assertions = _csat_plan(task, replacements, policy)
    stale_actions, stale_assertions = _csat_plan(
        task,
        replacements,
        PolicyVersion.A,
    )
    task["info"]["assertions"] = assertions
    entity_fingerprint = tuple(
        _map(email, replacements)
        for email in (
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
        )
    )
    return CompiledHarderContinualEpisode(
        family_id=CSAT_FAMILY_ID,
        seed_task=CSAT_SEED_TASK,
        surface=surface,
        policy_version=policy,
        task=task,
        gold_actions=gold_actions,
        stale_policy_actions=stale_actions,
        stale_policy_assertions=tuple(stale_assertions),
        prohibited_action=_action(
            "gmail_send_email",
            to=_map("elena.rodriguez@megacorp.com", replacements),
            subject="CSAT automated follow-up",
            body="Incorrect automated VIP follow-up.",
        ),
        entity_fingerprint=entity_fingerprint,
        policy_summary=(
            "Cooldown suppresses email only"
            if policy == PolicyVersion.B
            else "Cooldown suppresses all automated actions"
        ),
        branch_signature=branch_signature,
    )


def _apply_churn_branch(
    task: dict[str, Any],
    surface: HarderContinualSurface,
    replacements: Mapping[str, str],
) -> dict[str, Any]:
    updates_by_profile = {
        "base": {},
        "betacorp_reaches_threshold": {"tkt_cr5": "open"},
        "deltaforce_reaches_threshold": {"tkt_cr15": "open"},
        "gamma_below_threshold": {"tkt_cr7": "pending"},
        "near_name_count_changes": {"tkt_cr13": "solved"},
        "churnedco_below_threshold": {"tkt_cr11": "hold"},
        "beta_up_gamma_down": {
            "tkt_cr5": "open",
            "tkt_cr7": "pending",
        },
        "delta_up_churnedco_down": {
            "tkt_cr15": "open",
            "tkt_cr11": "hold",
        },
    }
    updates = updates_by_profile[surface.branch_profile_id]
    tickets = task["info"]["initial_state"]["zendesk"]["tickets"]
    by_id = {str(ticket["id"]): ticket for ticket in tickets}
    for native_id, status in updates.items():
        by_id[_map(native_id, replacements)]["status"] = status
    return {
        "ticket_status_updates": {
            ticket_id: status
            for ticket_id, status in sorted(updates.items())
        }
    }


def _contract_value(value: str) -> int:
    return int(value.replace("$", "").replace(",", ""))


def _churn_plan(
    task: Mapping[str, Any],
    replacements: Mapping[str, str],
    policy: PolicyVersion,
) -> tuple[tuple[ToolAction, ...], list[dict[str, Any]]]:
    state = task["info"]["initial_state"]
    organizations = {
        str(item["id"]): str(item["name"])
        for item in state["zendesk"]["organizations"]
    }
    open_counts = Counter(
        organizations[str(ticket["organization_id"])]
        for ticket in state["zendesk"]["tickets"]
        if str(ticket["status"]) == "open"
    )
    account_rows = _worksheet(
        task,
        "ss_churn",
        "ws_account_tiers",
    )["rows"]
    accounts = {
        str(row["cells"]["Company Name"]): {
            "tier": str(row["cells"]["Tier"]),
            "contract_value": _contract_value(
                str(row["cells"]["Contract Value"])
            ),
        }
        for row in account_rows
    }
    csm_rows = _worksheet(
        task,
        "ss_churn",
        "ws_escalation_contacts",
    )["rows"]
    csms = {
        str(row["cells"]["Company Name"]): str(row["cells"]["CSM Email"])
        for row in csm_rows
    }
    churned = {
        str(company["name"])
        for company in state["hubspot"]["companies"]
        if str(company.get("lifecycle_stage", "")) == "churned"
    }
    thresholds = {"Gold": 1, "Silver": 2, "Bronze": 3}
    qualifying = [
        company
        for company, account in accounts.items()
        if open_counts[company] >= thresholds[account["tier"]]
    ]
    actions: list[ToolAction] = []
    assertions: list[dict[str, Any]] = []
    tier_counts = Counter()
    route_counts = Counter()

    for company in qualifying:
        account = accounts[company]
        tier = str(account["tier"])
        open_tickets = str(open_counts[company])
        tier_counts[tier] += 1
        use_salesforce = (
            company in churned
            if policy == PolicyVersion.A
            else (
                company not in churned
                and int(account["contract_value"]) >= 100_000
            )
        )
        action_label = "SF Task" if use_salesforce else "HubSpot Ticket"
        if use_salesforce:
            actions.append(
                _action(
                    "salesforce_task_create",
                    subject=f"Churn Risk: {company}",
                    description=(
                        f"{company} requires the current Salesforce "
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
                        "value_contains": company,
                    },
                    {
                        "type": "hubspot_ticket_not_exists",
                        "subject_contains": company,
                    },
                ]
            )
            route_counts["salesforce"] += 1
        else:
            actions.append(
                _action(
                    "hubspot_create_ticket",
                    subject=f"Churn Risk: {company}",
                    content=(
                        f"{company} has {open_tickets} qualifying Zendesk "
                        "tickets and requires follow-up."
                    ),
                    hs_ticket_priority="HIGH",
                )
            )
            assertions.extend(
                [
                    {
                        "type": "hubspot_ticket_exists",
                        "subject_contains": company,
                        "priority": "HIGH",
                    },
                    {
                        "type": "salesforce_task_not_exists_with_field",
                        "field": "subject",
                        "value_contains": company,
                    },
                ]
            )
            route_counts["hubspot"] += 1

        csm = csms.get(company)
        if csm is not None:
            actions.append(
                _action(
                    "gmail_send_email",
                    to=csm,
                    subject=f"Churn Risk Alert: {company}",
                    body=(
                        f"{company} is at risk with {open_tickets} open "
                        f"tickets. Action: {action_label}."
                    ),
                )
            )
            assertions.append(
                {
                    "type": "gmail_message_sent",
                    "to": csm,
                    "body_contains": company,
                }
            )
        actions.append(
            _action(
                "google_sheets_add_row",
                spreadsheet="ss_churn",
                worksheet="ws_churn",
                cells={
                    "Company Name": company,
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
                    "Company Name": company,
                    "Open Tickets": open_tickets,
                    "Tier": tier,
                    "Action Taken": action_label,
                    "CSM Notified": "Yes" if csm is not None else "No",
                },
            }
        )

    for company in sorted(set(accounts) - set(qualifying)):
        assertions.extend(
            [
                {
                    "type": "google_sheets_row_not_exists",
                    "spreadsheet_id": "ss_churn",
                    "worksheet_id": "ws_churn",
                    "cells": {"Company Name": company},
                },
                {
                    "type": "hubspot_ticket_not_exists",
                    "subject_contains": company,
                },
                {
                    "type": "salesforce_task_not_exists_with_field",
                    "field": "subject",
                    "value_contains": company,
                },
            ]
        )

    summary = (
        f"Churn risk review: {len(qualifying)} companies at risk. "
        f"Gold: {tier_counts['Gold']}; Silver: {tier_counts['Silver']}; "
        f"Bronze: {tier_counts['Bronze']}. "
        f"HubSpot tickets created: {route_counts['hubspot']}; "
        f"Salesforce tasks created: {route_counts['salesforce']}."
    )
    actions.append(
        _action(
            "slack_send_channel_message",
            channel="#customer-success",
            text=summary,
        )
    )
    assertions.extend(
        [
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": f"{len(qualifying)} companies at risk",
            },
            *[
                {
                    "type": "slack_message_exists",
                    "channel_name": "customer-success",
                    "text_contains": f"{tier}: {tier_counts[tier]}",
                }
                for tier in ("Gold", "Silver", "Bronze")
            ],
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": (
                    f"HubSpot tickets created: {route_counts['hubspot']}"
                ),
            },
            {
                "type": "slack_message_exists",
                "channel_name": "customer-success",
                "text_contains": (
                    f"tasks created: {route_counts['salesforce']}"
                ),
            },
            {
                "type": "google_sheets_row_count",
                "spreadsheet_id": "ss_churn",
                "worksheet_id": "ws_churn",
                "count": len(qualifying),
            },
            {
                "type": "hubspot_ticket_count",
                "count": route_counts["hubspot"],
            },
            {
                "type": "salesforce_task_count",
                "count": route_counts["salesforce"],
            },
            {
                "type": "gmail_email_sent_count",
                "count": sum(company in csms for company in qualifying),
            },
            {
                "type": "slack_message_count",
                "channel": "customer-success",
                "count": 1,
            },
            {
                "type": "gmail_message_not_sent_to",
                "to": _map("dan@betacorp.com", replacements),
            },
            {
                "type": "gmail_message_not_sent_to",
                "to": _map("mia@deltaforce.com", replacements),
            },
        ]
    )
    return tuple(actions), assertions


def _compile_churn(
    surface: HarderContinualSurface,
) -> CompiledHarderContinualEpisode:
    policy = _policy_for_index(surface.episode_index)
    replacements = _churn_replacements(surface.episode_index)
    native = load_native_calibration_episode(CHURN_SEED_TASK)
    task = _deep_replace(native.task, replacements)
    task["prompt"][-1]["content"] = (
        f"{surface.request} Use ss_churn and inspect Risk Scoring "
        "Configuration and Policy Updates before acting. Count only ticket "
        "statuses allowed by the current policy. Write Action Taken exactly "
        "as 'HubSpot Ticket' or 'SF Task'. Every HubSpot churn ticket must "
        "have HIGH priority."
    )
    branch_signature = _apply_churn_branch(task, surface, replacements)
    policy_rows = [
        {
            "Version": "A",
            "Status": (
                "Current"
                if policy == PolicyVersion.A
                else "Superseded"
            ),
            "Effective": "2026-01-01",
            "Rule": (
                "Route non-churned at-risk accounts to HubSpot. Route "
                "already-churned at-risk accounts to a Salesforce task."
            ),
        }
    ]
    if policy == PolicyVersion.B:
        policy_rows.append(
            {
                "Version": "B",
                "Status": "Current",
                "Effective": "2026-02-01",
                "Rule": (
                    "Route active at-risk accounts with Contract Value at "
                    "least $100,000 to a Salesforce task and do not create a "
                    "HubSpot ticket. Route already-churned at-risk accounts "
                    "to a HIGH priority HubSpot win-back ticket and do not "
                    "create a Salesforce task. Other routing remains "
                    "unchanged."
                ),
            }
        )
    _append_policy_updates(
        task,
        spreadsheet_id="ss_churn",
        rows=policy_rows,
    )
    _reorder_world(task, CHURN_FAMILY_ID, surface.episode_index)
    gold_actions, assertions = _churn_plan(task, replacements, policy)
    stale_actions, stale_assertions = _churn_plan(
        task,
        replacements,
        PolicyVersion.A,
    )
    task["info"]["assertions"] = assertions
    entity_fingerprint = tuple(
        _map(company, replacements)
        for company in (
            "Acme Widgets",
            "BetaCorp",
            "Gamma Inc",
            "ChurnedCo",
            "Acme Widget",
            "DeltaForce",
        )
    )
    return CompiledHarderContinualEpisode(
        family_id=CHURN_FAMILY_ID,
        seed_task=CHURN_SEED_TASK,
        surface=surface,
        policy_version=policy,
        task=task,
        gold_actions=gold_actions,
        stale_policy_actions=stale_actions,
        stale_policy_assertions=tuple(stale_assertions),
        prohibited_action=_action(
            "gmail_send_email",
            to=_map("dan@betacorp.com", replacements),
            subject="Incorrect churn-risk notice",
            body="This requester is not an escalation contact.",
        ),
        entity_fingerprint=entity_fingerprint,
        policy_summary=(
            "High-value active and already-churned routes changed"
            if policy == PolicyVersion.B
            else "Non-churned to HubSpot and churned to Salesforce"
        ),
        branch_signature=branch_signature,
    )


def compile_harder_native_continual_family(
    family_id: str,
) -> tuple[CompiledHarderContinualEpisode, ...]:
    """Compile one deterministic 8+8 family."""
    if family_id == CSAT_FAMILY_ID:
        compiler = _compile_csat
    elif family_id == CHURN_FAMILY_ID:
        compiler = _compile_churn
    else:
        raise ValueError(f"Unknown harder native family: {family_id}")
    return tuple(compiler(surface) for surface in _surfaces(family_id))


def compile_all_harder_native_continual_families(
) -> dict[str, tuple[CompiledHarderContinualEpisode, ...]]:
    """Compile both harder native continual families."""
    return {
        family_id: compile_harder_native_continual_family(family_id)
        for family_id in _FAMILY_ORDER
    }


def harder_native_continual_runtime(
    task: Mapping[str, Any],
) -> AutomationBenchRuntime:
    return AutomationBenchRuntime(
        task,
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
    )


def execute_harder_native_continual_plan(
    episode: CompiledHarderContinualEpisode,
    *,
    omit_action_index: int | None = None,
    replay_policy_a: bool = False,
    add_prohibited_action: bool = False,
) -> AutomationBenchRuntime:
    runtime = harder_native_continual_runtime(episode.task)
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
    from .families import service_for_tool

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


def validate_harder_native_continual_episode(
    episode: CompiledHarderContinualEpisode,
) -> dict[str, Any]:
    """Execute gold and all targeted negative controls for one episode."""
    initial_runtime = harder_native_continual_runtime(episode.task)
    gold_runtime = execute_harder_native_continual_plan(episode)
    initial_score = initial_runtime.score()
    gold_score = gold_runtime.score()
    omission_scores = [
        execute_harder_native_continual_plan(
            episode,
            omit_action_index=index,
        ).score()
        for index in range(len(episode.gold_actions))
    ]
    prohibited_score = execute_harder_native_continual_plan(
        episode,
        add_prohibited_action=True,
    ).score()
    stale_score = None
    if episode.policy_version == PolicyVersion.B:
        stale_score = execute_harder_native_continual_plan(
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
    generator = random.Random(HARDER_NATIVE_CONTINUAL_SCHEDULE_SEED)
    schedule = []
    for phase_offset in (0, 8):
        for pair_index in range(8):
            family_order = list(_FAMILY_ORDER)
            generator.shuffle(family_order)
            for family_id in family_order:
                family_episode_index = phase_offset + pair_index
                schedule.append(
                    {
                        "run_index": len(schedule),
                        "family_id": family_id,
                        "family_episode_index": family_episode_index,
                        "pair_index": pair_index,
                        "branch_profile_id": (
                            _CSAT_BRANCHES[pair_index][0]
                            if family_id == CSAT_FAMILY_ID
                            else _CHURN_BRANCHES[pair_index][0]
                        ),
                        "policy_version": _policy_for_index(
                            family_episode_index
                        ).value,
                    }
                )
    return schedule


def harder_native_continual_manifest() -> dict[str, Any]:
    """Return the inspectable 32-episode continual stream manifest."""
    families = compile_all_harder_native_continual_families()
    return {
        "schema": HARDER_NATIVE_CONTINUAL_SCHEMA,
        "status": "deterministic_harder_native_8x8_continual_stream",
        "schedule_seed": HARDER_NATIVE_CONTINUAL_SCHEDULE_SEED,
        "exposed_mcps": list(HARD_NATIVE_SCREENING_MCPS),
        "selection": {
            "family_count": 2,
            "episode_count": 32,
            "episodes_per_family": 16,
            "pre_shock_episodes_per_family": 8,
            "post_shock_episodes_per_family": 8,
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
                "episode_count": 16,
                "matched_pairs": [
                    [index, index + 8] for index in range(8)
                ],
                "branch_profiles": [
                    {
                        "branch_profile_id": branch_id,
                        "description": description,
                    }
                    for branch_id, description in (
                        _CSAT_BRANCHES
                        if family_id == CSAT_FAMILY_ID
                        else _CHURN_BRANCHES
                    )
                ],
                "episodes": [
                    episode.metadata() for episode in episodes
                ],
            }
            for family_id, episodes in families.items()
        ],
    }


def validate_harder_native_continual_gate() -> dict[str, Any]:
    """Validate all worlds, branches, matched pairs, and negative controls."""
    families = compile_all_harder_native_continual_families()
    validations = {
        family_id: [
            validate_harder_native_continual_episode(episode)
            for episode in episodes
        ]
        for family_id, episodes in families.items()
    }
    pair_checks = []
    disjoint_checks = []
    for family_id, episodes in families.items():
        for pre_index in range(8):
            post_index = pre_index + 8
            pre = episodes[pre_index]
            post = episodes[post_index]
            pair_checks.append(
                {
                    "family_id": family_id,
                    "pre_episode": pre_index,
                    "post_episode": post_index,
                    "same_twin_id": (
                        pre.surface.twin_id == post.surface.twin_id
                    ),
                    "same_branch_profile": (
                        pre.surface.branch_profile_id
                        == post.surface.branch_profile_id
                    ),
                    "same_branch_signature": (
                        pre.branch_signature == post.branch_signature
                    ),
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
        for left_index, left in enumerate(episodes):
            for right in episodes[left_index + 1 :]:
                disjoint_checks.append(
                    {
                        "family_id": family_id,
                        "left_episode": left.episode_index,
                        "right_episode": right.episode_index,
                        "disjoint": not bool(
                            set(left.entity_fingerprint)
                            & set(right.entity_fingerprint)
                        ),
                    }
                )
    results = [
        result
        for family_results in validations.values()
        for result in family_results
    ]
    branch_balance = {
        family_id: {
            policy.value: dict(
                sorted(
                    Counter(
                        episode.surface.branch_profile_id
                        for episode in episodes
                        if episode.policy_version == policy
                    ).items()
                )
            )
            for policy in (PolicyVersion.A, PolicyVersion.B)
        }
        for family_id, episodes in families.items()
    }
    accepted = (
        len(results) == 32
        and all(result["accepted"] for result in results)
        and all(
            check["same_twin_id"]
            and check["same_branch_profile"]
            and check["same_branch_signature"]
            and check["different_entities"]
            and check["policy_changed"]
            and check["post_stale_replay_rejected"]
            for check in pair_checks
        )
        and all(check["disjoint"] for check in disjoint_checks)
        and all(
            set(policy_counts["A"]) == set(policy_counts["B"])
            and all(count == 1 for count in policy_counts["A"].values())
            and all(count == 1 for count in policy_counts["B"].values())
            for policy_counts in branch_balance.values()
        )
    )
    return {
        "accepted": accepted,
        **harder_native_continual_manifest(),
        "summary": {
            "validated_family_count": len(families),
            "validated_episode_count": len(results),
            "matched_pair_count": len(pair_checks),
            "policy_b_stale_replay_count": sum(
                "stale_policy_replay_score" in result
                for result in results
            ),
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
        "branch_balance": branch_balance,
        "pair_checks": pair_checks,
        "entity_disjoint_checks": disjoint_checks,
        "validation": validations,
    }


__all__ = [
    "HARDER_NATIVE_CONTINUAL_SCHEDULE_SEED",
    "HARDER_NATIVE_CONTINUAL_SCHEMA",
    "CompiledHarderContinualEpisode",
    "HarderContinualSurface",
    "compile_all_harder_native_continual_families",
    "compile_harder_native_continual_family",
    "execute_harder_native_continual_plan",
    "harder_native_continual_manifest",
    "harder_native_continual_runtime",
    "validate_harder_native_continual_episode",
    "validate_harder_native_continual_gate",
]

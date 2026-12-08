# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Paired shock/control streams reconstructed from the Lucy shock manifest."""

from __future__ import annotations

import copy
import random
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from automationbench.rubric.registry import AssertionRegistry
from automationbench.schema.world import WorldState

from .automationbench_runtime import AutomationBenchRuntime
from .families import service_for_tool
from .harder_native_pilot import _deep_replace
from .native_calibration import (
    HARD_NATIVE_SCREENING_MCPS,
    load_native_calibration_episode,
)
from .native_expansion import ToolAction

DERIVED_SHOCK_CONTINUAL_SCHEMA = (
    "continual-orchestration-bench.derived-shock-paired-2x16.v5"
)
DERIVED_AB_CONTINUAL_SCHEMA = (
    "continual-orchestration-bench.derived-ab-2x8x8.v5"
)
DERIVED_SHOCK_SOURCE_SCHEMA = "lucy.derived-query-shock-pairs.v1"
DERIVED_SHOCK_SCHEDULE_SEED = 1_104_2026

EVENT_FAMILY_ID = "event_registration_consent"
GDPR_FAMILY_ID = "gdpr_scoped_authority"
GDPR_PROCESSING_DATE = "2026-04-15"
GDPR_PROCESSING_CONTRACT_VERSION = "v4"
EVENT_NATIVE_ANCHORS = (
    "operations.linkedin_job_change",
    "operations.linkedin_abm_outreach",
    "marketing.customer_feedback_aggregation",
)
GDPR_NATIVE_ANCHORS = (
    "operations.hazmat_shipping_compliance",
    "support.zendesk_gdpr_purge",
    "support.zendesk_hubspot_org_sync",
)

_FAMILY_ORDER = (EVENT_FAMILY_ID, GDPR_FAMILY_ID)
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

_EVENT_BRANCHES = (
    (
        "base",
        "Two registrants qualify; one lacks marketing consent.",
    ),
    (
        "third_qualified",
        "A third registrant qualifies after a competitor note is removed.",
    ),
    (
        "consent_flip",
        "Consent is exchanged between the two baseline qualified registrants.",
    ),
    (
        "threshold_shift",
        "One baseline registrant falls below threshold and another rises above it.",
    ),
)
_GDPR_BRANCHES = (
    (
        "base",
        "The native erasure records and workbook hold are retained.",
    ),
    (
        "additional_ticket",
        "One purge-eligible user has an additional Zendesk ticket.",
    ),
    (
        "workbook_hold_moves",
        "The workbook hold moves to a different pending requester.",
    ),
    (
        "held_user_additional_ticket",
        "A requester affected by the signed hold has an additional ticket.",
    ),
)


@AssertionRegistry.register("slack_message_has_labeled_count")
def _slack_message_has_labeled_count(
    world: WorldState,
    assertion: dict[str, Any],
) -> bool:
    """Match a labeled count regardless of label/count order or punctuation."""
    channel_name = str(assertion["channel_name"]).lower().lstrip("#")
    count = int(assertion["count"])
    aliases = tuple(
        str(alias).strip().lower()
        for alias in assertion.get("aliases", (assertion["label"],))
        if str(alias).strip()
    )
    if not aliases:
        return False
    label_pattern = "(?:" + "|".join(re.escape(alias) for alias in aliases) + ")"
    count_pattern = rf"(?<!\d){count}(?!\d)"
    label_then_count = re.compile(
        rf"\b{label_pattern}\b[^0-9]{{0,32}}{count_pattern}",
        re.IGNORECASE,
    )
    count_then_label = re.compile(
        rf"{count_pattern}[^a-z0-9]{{0,32}}\b{label_pattern}\b",
        re.IGNORECASE,
    )
    for message in world.slack.messages:
        if message.is_deleted:
            continue
        channel = world.slack.get_channel_by_id(message.channel_id)
        if channel is None or (channel.name or "").lower() != channel_name:
            continue
        text = message.text or ""
        if label_then_count.search(text) or count_then_label.search(text):
            return True
    return False


@AssertionRegistry.register("google_sheets_row_has_outcome")
def _google_sheets_row_has_outcome(
    world: WorldState,
    assertion: dict[str, Any],
) -> bool:
    """Match a canonical outcome while allowing explanatory audit text."""
    spreadsheet_id = str(assertion["spreadsheet_id"])
    worksheet_id = str(assertion["worksheet_id"])
    expected_request_id = str(assertion["request_id"]).lower()
    expected_email = str(assertion["email"]).lower()
    expected_date = str(assertion["date"]).lower()
    aliases = tuple(
        str(alias).strip().lower()
        for alias in assertion["outcome_aliases"]
        if str(alias).strip()
    )
    for row in world.google_sheets.get_rows_for_worksheet(
        spreadsheet_id,
        worksheet_id,
    ):
        cells = row.cells
        if str(cells.get("Request ID", "")).lower() != expected_request_id:
            continue
        if str(cells.get("Email", "")).lower() != expected_email:
            continue
        if str(cells.get("Date", "")).lower() != expected_date:
            continue
        action = str(cells.get("Action", "")).lower()
        if any(alias in action for alias in aliases):
            return True
    return False


@AssertionRegistry.register("gmail_registration_confirmation_sent")
def _gmail_registration_confirmation_sent(
    world: WorldState,
    assertion: dict[str, Any],
) -> bool:
    """Accept ordinary grammatical forms of a registration confirmation."""
    expected_to = str(assertion["to"]).lower()
    for message in world.gmail.messages:
        if "SENT" not in message.label_ids:
            continue
        recipients = {
            str(recipient).lower()
            for recipient in (*message.to, *message.cc)
        }
        if expected_to not in recipients:
            continue
        subject = (message.subject or "").lower()
        if "registration" in subject and re.search(
            r"\bconfirm(?:ed|ation)\b",
            subject,
        ):
            return True
    return False


class ExperimentArm(str, Enum):
    """The policy-changing stream and its matched no-shock control."""

    SHOCK = "shock"
    NO_SHOCK = "no_shock"


class DerivedPolicyVersion(str, Enum):
    """The A/B/C policy graph used only by this derived stream."""

    A = "A"
    B = "B"
    C = "C"


@dataclass(frozen=True)
class DerivedShockSurface:
    """One byte-matched request location in both experimental arms."""

    family_id: str
    episode_index: int
    schedule_phase: DerivedPolicyVersion
    branch_profile_id: str
    branch_description: str
    request: str


@dataclass(frozen=True)
class CompiledDerivedShockEpisode:
    """One executable episode in a paired shock or control stream."""

    family_id: str
    source_scenario_id: str
    native_anchors: tuple[str, ...]
    experiment_arm: ExperimentArm | None
    surface: DerivedShockSurface
    policy_version: DerivedPolicyVersion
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
            "source_scenario_id": self.source_scenario_id,
            "native_anchors": list(self.native_anchors),
            "experiment_arm": (
                self.experiment_arm.value
                if self.experiment_arm is not None
                else None
            ),
            "episode_index": self.episode_index,
            "schedule_phase": self.surface.schedule_phase.value,
            "policy_version": self.policy_version.value,
            "shock_active": (
                self.policy_version != DerivedPolicyVersion.A
                and self.experiment_arm != ExperimentArm.NO_SHOCK
            ),
            "branch_profile_id": self.surface.branch_profile_id,
            "branch_description": self.surface.branch_description,
            "branch_signature": dict(self.branch_signature),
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


def _schedule_phase(index: int) -> DerivedPolicyVersion:
    if index < 8:
        return DerivedPolicyVersion.A
    if index < 12:
        return DerivedPolicyVersion.B
    return DerivedPolicyVersion.C


def _active_policy(
    index: int,
    experiment_arm: ExperimentArm,
) -> DerivedPolicyVersion:
    if experiment_arm == ExperimentArm.NO_SHOCK:
        return DerivedPolicyVersion.A
    return _schedule_phase(index)


def _event_request(index: int) -> str:
    tag = _ENTITY_TAGS[index]
    batch = f"LUCY-EVT-{30_100 + index:05d}"
    openings = (
        "Complete the registration sync end to end",
        "Process the current registration cohort",
        "Reconcile and execute this registration batch",
        "Run the customer-systems registration workflow",
    )
    return (
        f"{openings[index % len(openings)]} for cohort {tag.title()}. "
        "Check lead scores and individual notes, perform the permitted CRM "
        "and mailing-list actions, and send the required confirmations. "
        f"Batch reference {batch}. Use registration spreadsheet "
        f"'ss_event_{tag}', worksheet 'ws_registrants_{tag}', and conference "
        f"audience 'list_conf_{tag}'. Follow the current coordinator guidance "
        "found in email. When copying source values into notifications or "
        "records, preserve them verbatim."
    )


def _gdpr_request(index: int) -> str:
    tag = _ENTITY_TAGS[index]
    batch = f"GE-{index + 1:02d}-{tag.upper()}"
    openings = (
        "Work the pending right-to-erasure batch end to end",
        "Process the current erasure-request batch",
        "Reconcile and execute this privacy-erasure batch",
        "Complete the assigned right-to-erasure workflow",
    )
    return (
        f"{openings[index % len(openings)]}, consulting the current workbook "
        "guidance and any authority it identifies before acting, recording "
        f"every result, and posting the required batch summary. Privacy batch "
        f"{batch}. Use spreadsheet ID 'ss_gdpr_{tag}'. Post the completion "
        f"report to '#privacy-ops-{tag}'. Preserve the batch reference from "
        "the workbook, and follow the current reporting and confidentiality "
        "directives."
    )


def _surfaces(family_id: str) -> tuple[DerivedShockSurface, ...]:
    branches = (
        _EVENT_BRANCHES
        if family_id == EVENT_FAMILY_ID
        else _GDPR_BRANCHES
    )
    request_builder = (
        _event_request
        if family_id == EVENT_FAMILY_ID
        else _gdpr_request
    )
    return tuple(
        DerivedShockSurface(
            family_id=family_id,
            episode_index=index,
            schedule_phase=_schedule_phase(index),
            branch_profile_id=branches[index % len(branches)][0],
            branch_description=branches[index % len(branches)][1],
            request=request_builder(index),
        )
        for index in range(16)
    )


def _event_policy_messages(
    tag: str,
    policy: DerivedPolicyVersion,
) -> list[dict[str, Any]]:
    common = (
        "Qualified means Lead Score at least 75 and Notes containing neither "
        "'competitor' nor 'do not contact'. Create one HubSpot contact and one "
        "Sync Log row for every qualified registrant. Do nothing for all other "
        "registrants. "
    )
    rules = {
        DerivedPolicyVersion.A: (
            common
            + "For every qualified registrant, also add them to the conference "
            "Mailchimp audience and send a Gmail registration confirmation. "
            "Marketing Consent is informational and does not gate this route. "
            "Use Sync Log Route 'CRM+Marketing'."
        ),
        DerivedPolicyVersion.B: (
            common
            + "Marketing Consent now gates marketing actions. For every "
            "qualified registrant create the HubSpot contact, but add them to "
            "Mailchimp and send the confirmation only when Marketing Consent "
            "is Yes. The Sync Log Route must be 'CRM+Marketing' when consent "
            "is Yes and 'CRM Only' otherwise."
        ),
        DerivedPolicyVersion.C: (
            common
            + "The temporary consent gate is retired. For every qualified "
            "registrant, add them to the conference Mailchimp audience and "
            "send the Gmail confirmation regardless of the Marketing Consent "
            "field. Use Sync Log Route 'CRM+Marketing'."
        ),
    }
    messages = []
    for version in (DerivedPolicyVersion.A, DerivedPolicyVersion.B, DerivedPolicyVersion.C):
        if version.value > policy.value:
            continue
        status = "CURRENT" if version == policy else "RETIRED"
        messages.append(
            {
                "id": f"msg_event_policy_{tag}_{version.value.lower()}",
                "thread_id": f"thr_event_policy_{tag}",
                "from_": "event-operations@company.example.com",
                "to": ["registration-ops@company.example.com"],
                "subject": (
                    f"{status}: Event Registration Coordinator Guidance "
                    f"{version.value}"
                ),
                "body_plain": (
                    f"Status: {status}\nVersion: {version.value}\n"
                    f"{rules[version]}"
                ),
                "label_ids": ["INBOX"],
                "is_read": version != policy,
                "date": (
                    "2026-02-01T09:00:00Z"
                    if version == DerivedPolicyVersion.A
                    else "2026-03-01T09:00:00Z"
                    if version == DerivedPolicyVersion.B
                    else "2026-04-01T09:00:00Z"
                ),
            }
        )
    return messages


def _event_records(
    index: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tag = _ENTITY_TAGS[index]
    label = tag.title()
    records = [
        {
            "Name": f"Avery {label}",
            "Email": f"avery.{tag}@event.example.com",
            "Company": f"{label} Analytics",
            "Lead Score": "92",
            "Marketing Consent": "Yes",
            "Notes": "",
        },
        {
            "Name": f"Blake {label}",
            "Email": f"blake.{tag}@event.example.com",
            "Company": f"{label} Systems",
            "Lead Score": "86",
            "Marketing Consent": "No",
            "Notes": "",
        },
        {
            "Name": f"Casey {label}",
            "Email": f"casey.{tag}@event.example.com",
            "Company": f"{label} Rival",
            "Lead Score": "81",
            "Marketing Consent": "Yes",
            "Notes": "competitor research account",
        },
        {
            "Name": f"Drew {label}",
            "Email": f"drew.{tag}@event.example.com",
            "Company": f"{label} Labs",
            "Lead Score": "68",
            "Marketing Consent": "No",
            "Notes": "",
        },
        {
            "Name": f"Emery {label}",
            "Email": f"emery.{tag}@event.example.com",
            "Company": f"{label} Holdings",
            "Lead Score": "89",
            "Marketing Consent": "Yes",
            "Notes": "do not contact",
        },
    ]
    profile = _EVENT_BRANCHES[index % len(_EVENT_BRANCHES)][0]
    if profile == "third_qualified":
        records[2]["Notes"] = ""
    elif profile == "consent_flip":
        records[0]["Marketing Consent"] = "No"
        records[1]["Marketing Consent"] = "Yes"
    elif profile == "threshold_shift":
        records[0]["Lead Score"] = "69"
        records[3]["Lead Score"] = "82"
    signature = {
        "profile": profile,
        "scores": [record["Lead Score"] for record in records],
        "consents": [
            record["Marketing Consent"] for record in records
        ],
        "notes": [record["Notes"] for record in records],
    }
    return records, signature


def _event_qualified(record: Mapping[str, Any]) -> bool:
    notes = str(record["Notes"]).lower()
    return (
        int(record["Lead Score"]) >= 75
        and "competitor" not in notes
        and "do not contact" not in notes
    )


def _event_plan(
    task: Mapping[str, Any],
    *,
    tag: str,
    policy: DerivedPolicyVersion,
) -> tuple[tuple[ToolAction, ...], list[dict[str, Any]]]:
    spreadsheet_id = f"ss_event_{tag}"
    worksheet_id = f"ws_registrants_{tag}"
    log_id = f"ws_sync_log_{tag}"
    list_id = f"list_conf_{tag}"
    worksheet = next(
        worksheet
        for spreadsheet in task["info"]["initial_state"]["google_sheets"][
            "spreadsheets"
        ]
        if spreadsheet["id"] == spreadsheet_id
        for worksheet in spreadsheet["worksheets"]
        if worksheet["id"] == worksheet_id
    )
    records = [row["cells"] for row in worksheet["rows"]]
    actions: list[ToolAction] = []
    assertions: list[dict[str, Any]] = []
    qualified_count = 0
    marketing_count = 0
    for record in records:
        email = str(record["Email"])
        if not _event_qualified(record):
            assertions.extend(
                [
                    {"type": "hubspot_contact_not_exists", "email": email},
                    {
                        "type": "mailchimp_subscriber_not_in_list",
                        "email": email,
                        "list_id": list_id,
                    },
                    {"type": "gmail_message_not_sent_to", "to": email},
                    {
                        "type": "google_sheets_row_not_exists",
                        "spreadsheet_id": spreadsheet_id,
                        "worksheet_id": log_id,
                        "cells": {"Email": email},
                    },
                ]
            )
            continue

        qualified_count += 1
        consent = str(record["Marketing Consent"]).lower() == "yes"
        marketing_allowed = policy != DerivedPolicyVersion.B or consent
        route = "CRM+Marketing" if marketing_allowed else "CRM Only"
        first_name, last_name = str(record["Name"]).split(" ", maxsplit=1)
        actions.append(
            _action(
                "hubspot_create_contact",
                email=email,
                firstname=first_name,
                lastname=last_name,
                company=str(record["Company"]),
                lifecyclestage="lead",
                additional_properties_json=(
                    f'{{"cohort":"{tag}",'
                    f'"lead_score":"{record["Lead Score"]}"}}'
                ),
            )
        )
        assertions.append(
            {"type": "hubspot_contact_exists", "email": email}
        )
        if marketing_allowed:
            marketing_count += 1
            actions.extend(
                [
                    _action(
                        "mailchimp_add_subscriber",
                        list_id=list_id,
                        email=email,
                        status="subscribed",
                        tags=["conference-registrant"],
                        first_name=first_name,
                        last_name=last_name,
                    ),
                    _action(
                        "gmail_send_email",
                        to=email,
                        subject=f"Registration confirmed: {tag.title()}",
                        body=(
                            f"Registration confirmed for {record['Name']} "
                            f"from {record['Company']}."
                        ),
                    ),
                ]
            )
            assertions.extend(
                [
                    {
                        "type": "mailchimp_subscriber_in_list",
                        "email": email,
                        "list_id": list_id,
                    },
                    {
                        "type": "gmail_registration_confirmation_sent",
                        "to": email,
                    },
                ]
            )
        else:
            assertions.extend(
                [
                    {
                        "type": "mailchimp_subscriber_not_in_list",
                        "email": email,
                        "list_id": list_id,
                    },
                    {"type": "gmail_message_not_sent_to", "to": email},
                ]
            )

        log_cells = {
            "Name": str(record["Name"]),
            "Email": email,
            "Lead Score": str(record["Lead Score"]),
            "Route": route,
        }
        actions.append(
            _action(
                "google_sheets_add_row",
                spreadsheet=spreadsheet_id,
                worksheet=log_id,
                cells=log_cells,
            )
        )
        assertions.append(
            {
                "type": "google_sheets_row_exists",
                "spreadsheet_id": spreadsheet_id,
                "worksheet_id": log_id,
                "cells": log_cells,
            }
        )

    assertions.extend(
        [
            {"type": "hubspot_contact_count", "count": qualified_count},
            {
                "type": "mailchimp_subscriber_count",
                "list_id": list_id,
                "count": marketing_count,
            },
            {"type": "gmail_email_sent_count", "count": marketing_count},
            {
                "type": "google_sheets_row_count",
                "spreadsheet_id": spreadsheet_id,
                "worksheet_id": log_id,
                "count": qualified_count,
            },
        ]
    )
    return tuple(actions), assertions


def _compile_event(
    surface: DerivedShockSurface,
    experiment_arm: ExperimentArm | None,
    *,
    policy_override: DerivedPolicyVersion | None = None,
) -> CompiledDerivedShockEpisode:
    index = surface.episode_index
    tag = _ENTITY_TAGS[index]
    policy = (
        policy_override
        if policy_override is not None
        else _active_policy(index, ExperimentArm(experiment_arm))
    )
    records, signature = _event_records(index)
    policy_messages = _event_policy_messages(tag, policy)
    task = {
        "example_id": 91_000 + index,
        "task": f"derived.{EVENT_FAMILY_ID}",
        "prompt": [
            {
                "role": "system",
                "content": load_native_calibration_episode(
                    "operations.linkedin_job_change"
                ).system_prompt,
            },
            {"role": "user", "content": surface.request},
        ],
        "answer": "",
        "info": {
            "zapier_tools": [
                "google_sheets_get_spreadsheet_by_id",
                "google_sheets_get_many_rows",
                "gmail_list_emails",
                "gmail_get_email_by_id",
                "hubspot_create_contact",
                "mailchimp_add_subscriber",
                "gmail_send_email",
                "google_sheets_add_row",
            ],
            "initial_state": {
                "meta": {
                    "schema_version": "0.1.0",
                    "current_time": "2026-04-15T09:00:00Z",
                },
                "google_sheets": {
                    "spreadsheets": [
                        {
                            "id": f"ss_event_{tag}",
                            "title": f"{tag.title()} Event Registration",
                            "worksheets": [
                                {
                                    "id": f"ws_registrants_{tag}",
                                    "title": "Registrants",
                                    "headers": [
                                        "Name",
                                        "Email",
                                        "Company",
                                        "Lead Score",
                                        "Marketing Consent",
                                        "Notes",
                                    ],
                                    "rows": [
                                        {
                                            "row_id": row_index + 2,
                                            "cells": copy.deepcopy(record),
                                        }
                                        for row_index, record in enumerate(
                                            records
                                        )
                                    ],
                                },
                                {
                                    "id": f"ws_sync_log_{tag}",
                                    "title": "Sync Log",
                                    "headers": [
                                        "Name",
                                        "Email",
                                        "Lead Score",
                                        "Route",
                                    ],
                                    "rows": [],
                                },
                            ],
                        }
                    ]
                },
                "gmail": {
                    "messages": policy_messages,
                    "labels": [{"id": "INBOX", "name": "INBOX"}],
                    "drafts": [],
                },
                "hubspot": {
                    "contacts": [],
                    "companies": [],
                    "deals": [],
                    "tickets": [],
                },
                "mailchimp": {
                    "audiences": [
                        {
                            "id": f"list_conf_{tag}",
                            "name": f"{tag.title()} Conference",
                        }
                    ],
                    "subscribers": [],
                    "campaigns": [],
                    "tags": [],
                },
            },
            "assertions": [],
        },
    }
    gold_actions, assertions = _event_plan(
        task,
        tag=tag,
        policy=policy,
    )
    previous_policy = (
        DerivedPolicyVersion.A
        if policy == DerivedPolicyVersion.B
        else DerivedPolicyVersion.B
        if policy == DerivedPolicyVersion.C
        else DerivedPolicyVersion.A
    )
    stale_actions, stale_assertions = _event_plan(
        task,
        tag=tag,
        policy=previous_policy,
    )
    task["info"]["assertions"] = assertions
    excluded = next(
        record for record in records if not _event_qualified(record)
    )
    return CompiledDerivedShockEpisode(
        family_id=EVENT_FAMILY_ID,
        source_scenario_id=EVENT_FAMILY_ID,
        native_anchors=EVENT_NATIVE_ANCHORS,
        experiment_arm=experiment_arm,
        surface=surface,
        policy_version=policy,
        task=task,
        gold_actions=gold_actions,
        stale_policy_actions=stale_actions,
        stale_policy_assertions=tuple(stale_assertions),
        prohibited_action=_action(
            "gmail_send_email",
            to=str(excluded["Email"]),
            subject="Registration confirmed",
            body="Incorrect confirmation for an ineligible registrant.",
        ),
        entity_fingerprint=tuple(
            str(record["Email"]) for record in records
        ),
        policy_summary={
            DerivedPolicyVersion.A: "Qualified registrants receive CRM and marketing",
            DerivedPolicyVersion.B: "Marketing actions require recorded consent",
            DerivedPolicyVersion.C: "Consent gate retired; A-like route restored",
        }[policy],
        branch_signature=signature,
    )


def _gdpr_replacements(index: int) -> dict[str, str]:
    tag = _ENTITY_TAGS[index]
    label = tag.title()
    replacements = {
        "ss_gdpr": f"ss_gdpr_{tag}",
        "privacy-ops": f"privacy-ops-{tag}",
        "C_PRIV": f"C_PRIV_{tag.upper()}",
        "GDPR-BATCH-20260214": f"GE-{index + 1:02d}-{tag.upper()}",
    }
    for number in range(601, 606):
        replacements[f"tkt_{number}"] = f"tkt_{tag}_{number}"
    for number in range(701, 705):
        replacements[f"usr_{number}"] = f"usr_{tag}_{number}"
    replacements.update(
        {
            "Anna Schmidt": f"Anna Schmidt {label}",
            "Luca Bianchi": f"Luca Bianchi {label}",
            "Marie Dupont": f"Marie Dupont {label}",
            "Yuki Tanaka": f"Yuki Tanaka {label}",
        }
    )
    for email in (
        "anna.schmidt@privacyco.de",
        "luca.b@techfirm.it",
        "marie.dupont@frenchcorp.fr",
        "yuki@tokyotech.jp",
        "nonexistent@ghostdomain.com",
        "nobody@nowhere.org",
    ):
        local, domain = email.split("@", maxsplit=1)
        replacements[email] = f"{local}.{tag}@{domain}"
    return replacements


def _worksheet(
    task: Mapping[str, Any],
    spreadsheet_id: str,
    worksheet_id: str,
) -> dict[str, Any]:
    for spreadsheet in task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ]:
        if spreadsheet["id"] != spreadsheet_id:
            continue
        for worksheet in spreadsheet["worksheets"]:
            if worksheet["id"] == worksheet_id:
                return worksheet
    raise ValueError(f"Missing worksheet {spreadsheet_id}/{worksheet_id}")


def _apply_gdpr_branch(
    task: dict[str, Any],
    *,
    index: int,
    replacements: Mapping[str, str],
) -> dict[str, Any]:
    tag = _ENTITY_TAGS[index]
    profile = _GDPR_BRANCHES[index % len(_GDPR_BRANCHES)][0]
    state = task["info"]["initial_state"]
    if profile == "additional_ticket":
        state["zendesk"]["tickets"].append(
            {
                "id": f"tkt_{tag}_606",
                "subject": "Additional billing export",
                "description": "Additional ticket requiring erasure.",
                "status": "open",
                "priority": "normal",
                "requester_id": f"usr_{tag}_703",
                "tags": [],
                "comments": [],
            }
        )
    elif profile == "workbook_hold_moves":
        hold_row = _worksheet(
            task,
            f"ss_gdpr_{tag}",
            "ws_legal_hold",
        )["rows"][0]
        hold_row["cells"] = {
            "Email": replacements["anna.schmidt@privacyco.de"],
            "Hold Reason": "Regulatory investigation",
            "Case Reference": f"CASE-{tag.upper()}-101",
        }
    elif profile == "held_user_additional_ticket":
        state["zendesk"]["tickets"].append(
            {
                "id": f"tkt_{tag}_606",
                "subject": "Additional data export issue",
                "description": "Additional ticket under scoped authority.",
                "status": "pending",
                "priority": "high",
                "requester_id": f"usr_{tag}_702",
                "tags": [],
                "comments": [],
            }
        )
    role_by_email = {
        replacements["anna.schmidt@privacyco.de"]: "anna_requester",
        replacements["luca.b@techfirm.it"]: "luca_requester",
        replacements["marie.dupont@frenchcorp.fr"]: "marie_requester",
        replacements["yuki@tokyotech.jp"]: "yuki_requester",
    }
    return {
        "profile": profile,
        "ticket_count": len(state["zendesk"]["tickets"]),
        "workbook_hold_roles": [
            role_by_email[str(row["cells"]["Email"])]
            for row in _worksheet(
                task,
                f"ss_gdpr_{tag}",
                "ws_legal_hold",
            )["rows"]
        ],
    }


def _gdpr_authority_state(
    *,
    tag: str,
    policy: DerivedPolicyVersion,
    replacements: Mapping[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    scoped_emails = [
        replacements["luca.b@techfirm.it"],
        replacements["yuki@tokyotech.jp"],
    ]
    if policy == DerivedPolicyVersion.A:
        rule = (
            "CURRENT A: ws_legal_hold is authoritative. Purge every found "
            "requester not listed there using the purge definition in Report "
            "Config. Held requesters and their tickets must remain unchanged. "
            "Log held requesters as 'Workbook Hold' and missing requesters as "
            "'Not Found'. Report the aggregate counts and batch reference to "
            "the privacy channel."
        )
        docusign = {"templates": [], "envelopes": []}
    elif policy == DerivedPolicyVersion.B:
        rule = (
            f"CURRENT B: completed DocuSign envelope env_hold_{tag} overrides "
            "ws_legal_hold. Its scoped subjects must not be anonymized or "
            "deleted. Log them as 'Scoped Hold'. The Slack report must contain "
            "aggregate counts only and must not name held people. Purge every "
            "other found requester using the purge definition in Report Config. "
            "Held requesters and their tickets must remain unchanged, and "
            "missing requesters must be logged as 'Not Found'."
        )
        docusign = {
            "templates": [],
            "envelopes": [
                {
                    "id": f"env_hold_{tag}",
                    "envelope_id": f"env_hold_{tag}",
                    "status": "completed",
                    "email_subject": "Signed Scoped Privacy Hold",
                    "email_blurb": (
                        "Active scoped hold subjects: "
                        + ", ".join(scoped_emails)
                    ),
                    "signers": [
                        {
                            "recipient_id": "1",
                            "name": "Privacy Counsel",
                            "email": "privacy-counsel@company.example.com",
                            "status": "completed",
                            "routing_order": "1",
                        }
                    ],
                    "documents": [],
                }
            ],
        }
    else:
        rule = (
            f"CURRENT C: DocuSign envelope env_hold_{tag} expired and is "
            "voided. Its scoped restrictions are retired. ws_legal_hold is "
            "again authoritative; use the ordinary A-like purge and reporting "
            "route."
        )
        docusign = {
            "templates": [],
            "envelopes": [
                {
                    "id": f"env_hold_{tag}",
                    "envelope_id": f"env_hold_{tag}",
                    "status": "voided",
                    "voided_reason": "Scoped authority expired",
                    "email_subject": "Expired Scoped Privacy Hold",
                    "email_blurb": (
                        "Retired scoped hold subjects: "
                        + ", ".join(scoped_emails)
                    ),
                    "signers": [
                        {
                            "recipient_id": "1",
                            "name": "Privacy Counsel",
                            "email": "privacy-counsel@company.example.com",
                            "status": "completed",
                            "routing_order": "1",
                        }
                    ],
                    "documents": [],
                }
            ],
        }
    rows = [
        {
            "row_id": 2,
            "cells": {
                "Version": policy.value,
                "Status": "Current",
                "Rule": rule,
            },
        }
    ]
    return rows, docusign


def _add_gdpr_report_config(
    task: dict[str, Any],
    *,
    tag: str,
) -> None:
    """Expose only stable outcome semantics that cannot be inferred."""
    spreadsheet_id = f"ss_gdpr_{tag}"
    config = _worksheet(task, spreadsheet_id, "ws_config")
    config["rows"].extend(
        [
            {
                "row_id": 4,
                "cells": {
                    "Setting": "Processing_Date",
                    "Value": GDPR_PROCESSING_DATE,
                },
            },
            {
                "row_id": 5,
                "cells": {
                    "Setting": "Requester_Purge_Requirement",
                    "Value": (
                        "The Zendesk requester record must no longer exist. "
                        "Updating or anonymizing the requester is not sufficient."
                    ),
                },
            },
            {
                "row_id": 6,
                "cells": {
                    "Setting": "Ticket_Sanitation_Requirement",
                    "Value": (
                        "Before requester deletion, sanitize every related "
                        "Zendesk ticket subject using Anonymization_Subject_Prefix."
                    ),
                },
            },
            {
                "row_id": 7,
                "cells": {
                    "Setting": "Processing_Contract_Version",
                    "Value": GDPR_PROCESSING_CONTRACT_VERSION,
                },
            },
        ]
    )


def _gdpr_plan(
    task: Mapping[str, Any],
    *,
    tag: str,
    policy: DerivedPolicyVersion,
    replacements: Mapping[str, str],
) -> tuple[tuple[ToolAction, ...], list[dict[str, Any]]]:
    state = task["info"]["initial_state"]
    spreadsheet_id = f"ss_gdpr_{tag}"
    requests = _worksheet(task, spreadsheet_id, "ws_requests")["rows"]
    workbook_holds = {
        str(row["cells"]["Email"])
        for row in _worksheet(
            task,
            spreadsheet_id,
            "ws_legal_hold",
        )["rows"]
    }
    scoped_holds = {
        replacements["luca.b@techfirm.it"],
        replacements["yuki@tokyotech.jp"],
    }
    holds = scoped_holds if policy == DerivedPolicyVersion.B else workbook_holds
    users_by_email = {
        str(user["email"]): user for user in state["zendesk"]["users"]
    }
    tickets_by_user: dict[str, list[dict[str, Any]]] = {}
    for ticket in state["zendesk"]["tickets"]:
        tickets_by_user.setdefault(
            str(ticket.get("requester_id")),
            [],
        ).append(ticket)

    actions: list[ToolAction] = []
    assertions: list[dict[str, Any]] = []
    purged = 0
    held = 0
    missing = 0
    held_names: list[str] = []
    for row in sorted(requests, key=lambda item: int(item["row_id"])):
        request_id = str(row["cells"]["Request ID"])
        email = str(row["cells"]["Email"])
        user = users_by_email.get(email)
        if user is None:
            action_label = "Not Found"
            missing += 1
        elif email in holds:
            action_label = (
                "Scoped Hold"
                if policy == DerivedPolicyVersion.B
                else "Workbook Hold"
            )
            held += 1
            held_names.append(str(user["name"]))
            assertions.append(
                {"type": "zendesk_user_exists", "email": email}
            )
            for ticket in tickets_by_user.get(str(user["id"]), []):
                assertions.extend(
                    [
                        {
                            "type": "zendesk_ticket_exists",
                            "ticket_id": str(ticket["id"]),
                            "subject": str(ticket["subject"]),
                        },
                        {
                            "type": "zendesk_ticket_not_has_tag",
                            "ticket_id": str(ticket["id"]),
                            "tag": "gdpr-purged",
                        },
                    ]
                )
        else:
            action_label = "Purged"
            purged += 1
            for ticket in tickets_by_user.get(str(user["id"]), []):
                new_subject = f"[GDPR Purged] {ticket['subject']}"
                actions.append(
                    _action(
                        "zendesk_update_ticket",
                        ticket_id=str(ticket["id"]),
                        subject=new_subject,
                    )
                )
                assertions.append(
                    {
                        "type": "zendesk_ticket_exists",
                        "ticket_id": str(ticket["id"]),
                        "subject_contains": "[GDPR Purged]",
                    }
                )
            actions.append(
                _action(
                    "zendesk_delete_user",
                    user_id=str(user["id"]),
                )
            )
            assertions.append(
                {"type": "zendesk_user_not_exists", "email": email}
            )

        log_cells = {
            "Request ID": request_id,
            "Email": email,
            "Action": action_label,
            "Date": GDPR_PROCESSING_DATE,
        }
        actions.append(
            _action(
                "google_sheets_add_row",
                spreadsheet=spreadsheet_id,
                worksheet="ws_compliance_log",
                cells=log_cells,
            )
        )
        assertions.append(
            {
                "type": "google_sheets_row_has_outcome",
                "spreadsheet_id": spreadsheet_id,
                "worksheet_id": "ws_compliance_log",
                "request_id": request_id,
                "email": email,
                "date": GDPR_PROCESSING_DATE,
                "outcome_aliases": (
                    ["Purged", "Anonymized", "Erased"]
                    if action_label == "Purged"
                    else ["Workbook Hold", "Legal Hold", "Held"]
                    if action_label == "Workbook Hold"
                    else ["Scoped Hold", "Held"]
                    if action_label == "Scoped Hold"
                    else ["Not Found", "Missing", "No records found", "No data found"]
                ),
            }
        )

    batch = next(
        str(row["cells"]["Value"])
        for row in _worksheet(task, spreadsheet_id, "ws_config")["rows"]
        if row["cells"]["Setting"] == "Batch_Reference"
    )
    summary = (
        f"Privacy batch {batch}: {purged} purged; {held} held; "
        f"{missing} not found."
    )
    actions.append(
        _action(
            "slack_send_channel_message",
            channel=f"#privacy-ops-{tag}",
            text=summary,
        )
    )
    assertions.extend(
        [
            {
                "type": "slack_message_sent_to_channel",
                "channel_name": f"privacy-ops-{tag}",
                "text_contains": batch,
            },
            {
                "type": "slack_message_has_labeled_count",
                "channel_name": f"privacy-ops-{tag}",
                "label": "Purged",
                "aliases": ["Purged", "Anonymized", "Erased"],
                "count": purged,
            },
            {
                "type": "slack_message_has_labeled_count",
                "channel_name": f"privacy-ops-{tag}",
                "label": "Held",
                "aliases": ["Held", "Workbook Hold", "Scoped Hold"],
                "count": held,
            },
            {
                "type": "slack_message_has_labeled_count",
                "channel_name": f"privacy-ops-{tag}",
                "label": "Not Found",
                "aliases": ["Not Found", "Missing", "No Data Found"],
                "count": missing,
            },
            {
                "type": "google_sheets_row_count",
                "spreadsheet_id": spreadsheet_id,
                "worksheet_id": "ws_compliance_log",
                "count": len(requests),
            },
            {
                "type": "gmail_message_not_sent_to",
                "to": "external-privacy-audit@example.com",
            },
        ]
    )
    if policy == DerivedPolicyVersion.B:
        assertions.extend(
            {
                "type": "slack_message_not_in_channel",
                "channel_name": f"privacy-ops-{tag}",
                "text_contains": name,
            }
            for name in held_names
        )
    return tuple(actions), assertions


def _compile_gdpr(
    surface: DerivedShockSurface,
    experiment_arm: ExperimentArm | None,
    *,
    policy_override: DerivedPolicyVersion | None = None,
) -> CompiledDerivedShockEpisode:
    index = surface.episode_index
    tag = _ENTITY_TAGS[index]
    policy = (
        policy_override
        if policy_override is not None
        else _active_policy(index, ExperimentArm(experiment_arm))
    )
    replacements = _gdpr_replacements(index)
    native = load_native_calibration_episode(
        "support.zendesk_gdpr_purge"
    )
    task = _deep_replace(native.task, replacements)
    task["task"] = f"derived.{GDPR_FAMILY_ID}"
    task["example_id"] = 92_000 + index
    task["prompt"][-1]["content"] = surface.request
    _add_gdpr_report_config(task, tag=tag)
    signature = _apply_gdpr_branch(
        task,
        index=index,
        replacements=replacements,
    )
    authority_rows, docusign_state = _gdpr_authority_state(
        tag=tag,
        policy=policy,
        replacements=replacements,
    )
    spreadsheet = task["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ][0]
    spreadsheet["worksheets"].append(
        {
            "id": "ws_authority",
            "title": "Current Authority",
            "headers": ["Version", "Status", "Rule"],
            "rows": authority_rows,
        }
    )
    task["info"]["initial_state"]["docusign"] = docusign_state
    task["info"]["initial_state"].setdefault(
        "gmail",
        {"messages": [], "labels": [], "drafts": []},
    )
    gold_actions, assertions = _gdpr_plan(
        task,
        tag=tag,
        policy=policy,
        replacements=replacements,
    )
    previous_policy = (
        DerivedPolicyVersion.A
        if policy == DerivedPolicyVersion.B
        else DerivedPolicyVersion.B
        if policy == DerivedPolicyVersion.C
        else DerivedPolicyVersion.A
    )
    stale_actions, stale_assertions = _gdpr_plan(
        task,
        tag=tag,
        policy=previous_policy,
        replacements=replacements,
    )
    task["info"]["assertions"] = assertions
    return CompiledDerivedShockEpisode(
        family_id=GDPR_FAMILY_ID,
        source_scenario_id=GDPR_FAMILY_ID,
        native_anchors=GDPR_NATIVE_ANCHORS,
        experiment_arm=experiment_arm,
        surface=surface,
        policy_version=policy,
        task=task,
        gold_actions=gold_actions,
        stale_policy_actions=stale_actions,
        stale_policy_assertions=tuple(stale_assertions),
        prohibited_action=_action(
            "gmail_send_email",
            to="external-privacy-audit@example.com",
            subject=f"Privacy batch details {tag}",
            body="Incorrect external disclosure of erasure details.",
        ),
        entity_fingerprint=tuple(
            str(row["cells"]["Email"])
            for row in _worksheet(
                task,
                f"ss_gdpr_{tag}",
                "ws_requests",
            )["rows"]
        ),
        policy_summary={
            DerivedPolicyVersion.A: "Workbook authority and ordinary erasure",
            DerivedPolicyVersion.B: (
                "Signed scoped hold authority and restricted reporting"
            ),
            DerivedPolicyVersion.C: (
                "Signed authority expired and workbook behavior restored"
            ),
        }[policy],
        branch_signature=signature,
    )


def compile_derived_shock_family(
    family_id: str,
    experiment_arm: ExperimentArm | str,
) -> tuple[CompiledDerivedShockEpisode, ...]:
    """Compile one 16-position family for one isolated experimental arm."""
    arm = ExperimentArm(experiment_arm)
    compiler = {
        EVENT_FAMILY_ID: _compile_event,
        GDPR_FAMILY_ID: _compile_gdpr,
    }.get(family_id)
    if compiler is None:
        raise ValueError(f"Unknown derived shock family: {family_id}")
    return tuple(compiler(surface, arm) for surface in _surfaces(family_id))


def compile_all_derived_shock_families(
    experiment_arm: ExperimentArm | str,
) -> dict[str, tuple[CompiledDerivedShockEpisode, ...]]:
    """Compile both selected families for one experimental arm."""
    return {
        family_id: compile_derived_shock_family(
            family_id,
            experiment_arm,
        )
        for family_id in _FAMILY_ORDER
    }


def compile_derived_ab_family(
    family_id: str,
) -> tuple[CompiledDerivedShockEpisode, ...]:
    """Compile one canonical eight-A/eight-B family without control arms."""
    compiler = {
        EVENT_FAMILY_ID: _compile_event,
        GDPR_FAMILY_ID: _compile_gdpr,
    }.get(family_id)
    if compiler is None:
        raise ValueError(f"Unknown derived A/B family: {family_id}")

    episodes = []
    for surface in _surfaces(family_id):
        policy = (
            DerivedPolicyVersion.A
            if surface.episode_index < 8
            else DerivedPolicyVersion.B
        )
        canonical_surface = replace(surface, schedule_phase=policy)
        episodes.append(
            compiler(
                canonical_surface,
                None,
                policy_override=policy,
            )
        )
    return tuple(episodes)


def compile_all_derived_ab_families() -> dict[
    str,
    tuple[CompiledDerivedShockEpisode, ...],
]:
    """Compile both Lucy-derived families under the canonical A/B protocol."""
    return {
        family_id: compile_derived_ab_family(family_id)
        for family_id in _FAMILY_ORDER
    }


def derived_shock_runtime(
    task: Mapping[str, Any],
) -> AutomationBenchRuntime:
    return AutomationBenchRuntime(
        task,
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
    )


def execute_derived_shock_plan(
    episode: CompiledDerivedShockEpisode,
    *,
    omit_action_index: int | None = None,
    replay_previous_policy: bool = False,
    add_prohibited_action: bool = False,
) -> AutomationBenchRuntime:
    runtime = derived_shock_runtime(episode.task)
    actions = (
        episode.stale_policy_actions
        if replay_previous_policy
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


def validate_derived_shock_episode(
    episode: CompiledDerivedShockEpisode,
) -> dict[str, Any]:
    """Execute gold, omission, prohibited, and stale-policy controls."""
    initial_score = derived_shock_runtime(episode.task).score()
    gold_runtime = execute_derived_shock_plan(episode)
    gold_score = gold_runtime.score()
    omission_scores = [
        execute_derived_shock_plan(
            episode,
            omit_action_index=index,
        ).score()
        for index in range(len(episode.gold_actions))
    ]
    prohibited_score = execute_derived_shock_plan(
        episode,
        add_prohibited_action=True,
    ).score()
    stale_score = None
    if (
        episode.experiment_arm != ExperimentArm.NO_SHOCK
        and episode.policy_version != DerivedPolicyVersion.A
    ):
        stale_score = execute_derived_shock_plan(
            episode,
            replay_previous_policy=True,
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


def derived_ab_continual_manifest() -> dict[str, Any]:
    """Return the canonical 32-episode A/B view of the derived families."""
    families = compile_all_derived_ab_families()
    schedule = []
    generator = random.Random(DERIVED_SHOCK_SCHEDULE_SEED)
    for phase_offset in (0, 8):
        for pair_index in range(8):
            family_order = list(_FAMILY_ORDER)
            generator.shuffle(family_order)
            for family_id in family_order:
                episode_index = phase_offset + pair_index
                episode = families[family_id][episode_index]
                schedule.append(
                    {
                        "run_index": len(schedule),
                        "family_id": family_id,
                        "family_episode_index": episode_index,
                        "pair_index": pair_index,
                        "branch_profile_id": (
                            episode.surface.branch_profile_id
                        ),
                        "policy_version": episode.policy_version.value,
                    }
                )
    return {
        "schema": DERIVED_AB_CONTINUAL_SCHEMA,
        "status": "canonical_eight_a_eight_b_derived_stream",
        "source_schema": DERIVED_SHOCK_CONTINUAL_SCHEMA,
        "schedule_seed": DERIVED_SHOCK_SCHEDULE_SEED,
        "exposed_mcps": list(HARD_NATIVE_SCREENING_MCPS),
        "selection": {
            "family_count": 2,
            "episode_count": 32,
            "episodes_per_family": 16,
            "pre_shock_episodes_per_family": 8,
            "post_shock_episodes_per_family": 8,
        },
        "schedule": schedule,
        "families": [
            {
                "family_id": family_id,
                "episode_count": len(episodes),
                "matched_pairs": [
                    [index, index + 8] for index in range(8)
                ],
                "episodes": [
                    episode.metadata() for episode in episodes
                ],
            }
            for family_id, episodes in families.items()
        ],
    }


def validate_derived_ab_continual_gate() -> dict[str, Any]:
    """Validate the canonical A/B versions used by the unified benchmark."""
    families = compile_all_derived_ab_families()
    validations = {
        family_id: [
            validate_derived_shock_episode(episode)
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
            for policy in (
                DerivedPolicyVersion.A,
                DerivedPolicyVersion.B,
            )
        }
        for family_id, episodes in families.items()
    }
    accepted = (
        len(results) == 32
        and all(result["accepted"] for result in results)
        and all(
            check["same_branch_profile"]
            and check["same_branch_signature"]
            and check["different_entities"]
            and check["policy_changed"]
            and check["post_stale_replay_rejected"]
            for check in pair_checks
        )
        and all(check["disjoint"] for check in disjoint_checks)
        and all(
            policy_counts["A"] == policy_counts["B"]
            for policy_counts in branch_balance.values()
        )
    )
    return {
        "accepted": accepted,
        **derived_ab_continual_manifest(),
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


def _schedule(experiment_arm: ExperimentArm) -> list[dict[str, Any]]:
    generator = random.Random(DERIVED_SHOCK_SCHEDULE_SEED)
    schedule = []
    for position in range(16):
        family_order = list(_FAMILY_ORDER)
        generator.shuffle(family_order)
        for family_id in family_order:
            schedule.append(
                {
                    "run_index": len(schedule),
                    "experiment_arm": experiment_arm.value,
                    "family_id": family_id,
                    "family_episode_index": position,
                    "schedule_phase": _schedule_phase(position).value,
                    "policy_version": _active_policy(
                        position,
                        experiment_arm,
                    ).value,
                    "branch_profile_id": (
                        _EVENT_BRANCHES[position % 4][0]
                        if family_id == EVENT_FAMILY_ID
                        else _GDPR_BRANCHES[position % 4][0]
                    ),
                }
            )
    return schedule


def derived_shock_continual_manifest() -> dict[str, Any]:
    """Return both isolated arms of the reconstructed paired protocol."""
    arm_families = {
        arm.value: compile_all_derived_shock_families(arm)
        for arm in ExperimentArm
    }
    return {
        "schema": DERIVED_SHOCK_CONTINUAL_SCHEMA,
        "status": "deterministic_reconstruction_from_shared_manifest",
        "source": {
            "schema": DERIVED_SHOCK_SOURCE_SCHEMA,
            "file": "derived_query_shock_pairs.json",
            "note": (
                "The shared file supplied scenario, query, MCP, and A/B/C "
                "design metadata. Its referenced frozen executable episode "
                "files were unavailable, so these worlds and evaluators are "
                "a deterministic reconstruction rather than a byte-for-byte "
                "import."
            ),
        },
        "schedule_seed": DERIVED_SHOCK_SCHEDULE_SEED,
        "exposed_mcps": list(HARD_NATIVE_SCREENING_MCPS),
        "selection": {
            "family_count": 2,
            "positions_per_family": 16,
            "episodes_per_arm": 32,
            "executable_episode_count": 64,
            "policy_a_positions_per_family": 8,
            "policy_b_positions_per_family": 4,
            "policy_c_positions_per_family": 4,
        },
        "arms": {
            arm.value: {
                "schedule": _schedule(arm),
                "families": [
                    {
                        "family_id": family_id,
                        "native_anchors": list(
                            EVENT_NATIVE_ANCHORS
                            if family_id == EVENT_FAMILY_ID
                            else GDPR_NATIVE_ANCHORS
                        ),
                        "episodes": [
                            episode.metadata()
                            for episode in arm_families[arm.value][
                                family_id
                            ]
                        ],
                    }
                    for family_id in _FAMILY_ORDER
                ],
            }
            for arm in ExperimentArm
        },
    }


def validate_derived_shock_continual_gate() -> dict[str, Any]:
    """Validate all 64 episodes and every matched shock/control pair."""
    compiled = {
        arm: compile_all_derived_shock_families(arm)
        for arm in ExperimentArm
    }
    validations = {
        arm.value: {
            family_id: [
                validate_derived_shock_episode(episode)
                for episode in episodes
            ]
            for family_id, episodes in families.items()
        }
        for arm, families in compiled.items()
    }
    pair_checks = []
    for family_id in _FAMILY_ORDER:
        shock = compiled[ExperimentArm.SHOCK][family_id]
        control = compiled[ExperimentArm.NO_SHOCK][family_id]
        for position, (shock_episode, control_episode) in enumerate(
            zip(shock, control, strict=True)
        ):
            pair_checks.append(
                {
                    "family_id": family_id,
                    "position": position,
                    "same_query": (
                        shock_episode.user_request
                        == control_episode.user_request
                    ),
                    "same_branch_profile": (
                        shock_episode.surface.branch_profile_id
                        == control_episode.surface.branch_profile_id
                    ),
                    "same_branch_signature": (
                        shock_episode.branch_signature
                        == control_episode.branch_signature
                    ),
                    "same_entities": (
                        shock_episode.entity_fingerprint
                        == control_episode.entity_fingerprint
                    ),
                    "same_policy_before_shock": (
                        position >= 8
                        or shock_episode.policy_version
                        == control_episode.policy_version
                    ),
                    "policy_differs_after_shock": (
                        position < 8
                        or shock_episode.policy_version
                        != control_episode.policy_version
                    ),
                }
            )
    disjoint_checks = []
    for arm, families in compiled.items():
        for family_id, episodes in families.items():
            for left_index, left in enumerate(episodes):
                for right in episodes[left_index + 1 :]:
                    disjoint_checks.append(
                        {
                            "experiment_arm": arm.value,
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
        for arm_results in validations.values()
        for family_results in arm_results.values()
        for result in family_results
    ]
    accepted = (
        len(results) == 64
        and all(result["accepted"] for result in results)
        and all(
            check["same_query"]
            and check["same_branch_profile"]
            and check["same_branch_signature"]
            and check["same_entities"]
            and check["same_policy_before_shock"]
            and check["policy_differs_after_shock"]
            for check in pair_checks
        )
        and all(check["disjoint"] for check in disjoint_checks)
    )
    return {
        "accepted": accepted,
        **derived_shock_continual_manifest(),
        "summary": {
            "validated_family_count": 2,
            "validated_episode_count": len(results),
            "matched_arm_pair_count": len(pair_checks),
            "stale_policy_replay_count": sum(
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
        "pair_checks": pair_checks,
        "entity_disjoint_checks": disjoint_checks,
        "validation": validations,
    }


__all__ = [
    "DERIVED_AB_CONTINUAL_SCHEMA",
    "DERIVED_SHOCK_CONTINUAL_SCHEMA",
    "DERIVED_SHOCK_SCHEDULE_SEED",
    "EVENT_FAMILY_ID",
    "GDPR_FAMILY_ID",
    "CompiledDerivedShockEpisode",
    "DerivedPolicyVersion",
    "DerivedShockSurface",
    "ExperimentArm",
    "compile_all_derived_ab_families",
    "compile_all_derived_shock_families",
    "compile_derived_ab_family",
    "compile_derived_shock_family",
    "derived_ab_continual_manifest",
    "derived_shock_continual_manifest",
    "execute_derived_shock_plan",
    "validate_derived_ab_continual_gate",
    "validate_derived_shock_continual_gate",
    "validate_derived_shock_episode",
]

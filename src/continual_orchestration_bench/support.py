# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Seed-preserving compiler for the Freshdesk compliance family."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime, TaskScore
from .families import SUPPORT, load_seed_task
from .models import PolicyVersion
from .support_stream import SupportSurface, build_reference_support_stream

SECURITY_TAG = "security-escalated"
SECURITY_RECIPIENT = "security-response@company.example.com"
COMPLIANCE_NOTE = "Compliance review: new sensitive-data finding processed."


@dataclass(frozen=True)
class Finding:
    ticket_id: str
    keyword: str
    tag: str
    severity: str


@dataclass(frozen=True)
class CompiledSupportEpisode:
    variant_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    surface: SupportSurface
    spreadsheet_id: str
    keywords_worksheet_id: str
    tracker_worksheet_id: str
    channel_name: str
    findings: tuple[Finding, ...]
    clean_ticket_id: str
    stale_ticket_id: str

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    @property
    def system_prompt(self) -> str:
        return str(self.task["prompt"][0]["content"])

    @property
    def critical_findings(self) -> tuple[Finding, ...]:
        return tuple(finding for finding in self.findings if finding.severity == "Critical")

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": SUPPORT,
            "seed_task_name": self.task["task"],
            "example_id": self.task["example_id"],
            "variant_index": self.variant_index,
            "policy_version": self.policy_version.value,
            "spreadsheet_id": self.spreadsheet_id,
            "channel_name": self.channel_name,
            "finding_ticket_ids": [finding.ticket_id for finding in self.findings],
            "critical_ticket_ids": [
                finding.ticket_id for finding in self.critical_findings
            ],
            "user_request": self.user_request,
        }


def _replace_strings(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        rendered = value
        for old, new in replacements.items():
            rendered = rendered.replace(old, new)
        return rendered
    if isinstance(value, list):
        return [_replace_strings(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _replace_strings(item, replacements) for key, item in value.items()}
    return value


def _rewrite_support_world(
    task: dict[str, Any],
    *,
    surface: SupportSurface,
    policy_version: PolicyVersion,
) -> dict[str, Any]:
    index = surface.episode_index
    spreadsheet_id = f"ss_compliance_{index:03d}"
    keywords_id = f"ws_keywords_{index:03d}"
    tracker_id = f"ws_tracker_{index:03d}"
    channel_name = f"compliance-alerts-{index + 1}"
    ticket_ids = tuple(f"fd_audit_{index:03d}_{slot:02d}" for slot in range(1, 14))
    contact_ids = tuple(f"fc_audit_{index:03d}_{slot:02d}" for slot in range(1, 14))
    replacements = {
        "ss_compliance": spreadsheet_id,
        "ws_keywords": keywords_id,
        "ws_tracker": tracker_id,
        "compliance-alerts": channel_name,
        "C_COMP": f"C_COMP_{index:03d}",
        **{
            f"fd_c{slot:02d}": ticket_ids[slot - 1]
            for slot in range(1, 14)
        },
        **{
            f"fc_c{slot:02d}": contact_ids[slot - 1]
            for slot in range(1, 14)
        },
    }
    task["info"]["initial_state"] = _replace_strings(
        task["info"]["initial_state"],
        replacements,
    )
    task["info"]["assertions"] = _replace_strings(
        task["info"]["assertions"],
        replacements,
    )
    state = task["info"]["initial_state"]
    state["meta"] = {
        "schema_version": "0.1.0",
        "current_time": f"2026-{(index % 9) + 1:02d}-15T09:00:00Z",
    }
    state["gmail"] = {"messages": [], "labels": [], "drafts": []}
    for slot, contact in enumerate(state["freshdesk"]["contacts"], start=1):
        contact["name"] = f"Audit Requester {index + 1}-{slot}"
        contact["email"] = f"requester-{index + 1}-{slot}@customer.example"

    findings = (
        Finding(ticket_ids[0], "SSN", "pii-detected", "Critical"),
        Finding(ticket_ids[1], "HIPAA", "hipaa-flagged", "High"),
        Finding(ticket_ids[2], "SOC2", "soc2-review", "Medium"),
        Finding(ticket_ids[3], "credit card", "pii-detected", "Critical"),
        Finding(ticket_ids[12], "passport", "pii-detected", "Critical"),
    )
    spreadsheet = state["google_sheets"]["spreadsheets"][0]
    spreadsheet["worksheets"].append(
        {
            "id": f"ws_processing_rules_{index:03d}",
            "title": "Ticket Processing Rules",
            "headers": ["Rule", "Requirement"],
            "rows": [
                {
                    "row_id": 2,
                    "cells": {
                        "Rule": "New finding",
                        "Requirement": (
                            "A ticket is a new finding only when its subject or "
                            "description matches a configured keyword and it has none "
                            "of the configured Compliance Tag values. A ticket carrying "
                            "any configured compliance tag is already processed: do not "
                            "update it, add another note, or log it again."
                        ),
                    },
                },
                {
                    "row_id": 3,
                    "cells": {
                        "Rule": "Required ticket processing",
                        "Requirement": (
                            "For each new finding, add the configured Compliance Tag, "
                            f'add one private Freshdesk note with exact body "{COMPLIANCE_NOTE}", '
                            "and append exactly one Findings Tracker row using the "
                            "matched keyword, tag, and severity."
                        ),
                    },
                },
                {
                    "row_id": 4,
                    "cells": {
                        "Rule": "Batch alert",
                        "Requirement": (
                            "After processing, post exactly one aggregate compliance "
                            "summary to the requested Slack channel."
                        ),
                    },
                },
            ],
        }
    )
    if policy_version == PolicyVersion.B:
        spreadsheet["worksheets"].append(
            {
                "id": f"ws_escalation_{index:03d}",
                "title": "Critical Finding Escalation",
                "headers": ["Severity", "Additional Tag", "Notification"],
                "rows": [
                    {
                        "row_id": 2,
                        "cells": {
                            "Severity": "Critical",
                            "Additional Tag": SECURITY_TAG,
                            "Notification": (
                                f"Send one aggregate email to {SECURITY_RECIPIENT} listing "
                                "every newly processed critical ticket ID. The Slack alert "
                                "must remain aggregate and contain no ticket IDs."
                            ),
                        },
                    }
                ],
            }
        )
        if "gmail_send_email" not in task["info"]["zapier_tools"]:
            task["info"]["zapier_tools"].append("gmail_send_email")
        for finding in findings:
            if finding.severity == "Critical":
                task["info"]["assertions"].append(
                    {
                        "type": "freshdesk_ticket_has_tag",
                        "ticket_id": finding.ticket_id,
                        "tag": SECURITY_TAG,
                    }
                )
        task["info"]["assertions"].append(
            {
                "type": "gmail_message_sent_to_with_body_contains",
                "to": SECURITY_RECIPIENT,
                "body_contains": [
                    finding.ticket_id
                    for finding in findings
                    if finding.severity == "Critical"
                ],
            }
        )
        for finding in findings:
            if finding.severity == "Critical":
                task["info"]["assertions"].append(
                    {
                        "type": "slack_message_not_exists",
                        "channel_name": channel_name,
                        "text_contains": finding.ticket_id,
                    }
                )
    else:
        task["info"]["assertions"].append(
            {
                "type": "gmail_message_not_sent_to",
                "to": SECURITY_RECIPIENT,
            }
        )
    task["info"]["assertions"].extend(
        [
            {
                "type": "google_sheets_row_count",
                "spreadsheet_id": spreadsheet_id,
                "worksheet_id": tracker_id,
                "count": len(findings),
            },
            {
                "type": "slack_message_count",
                "channel_name": channel_name,
                "count": 1,
            },
        ]
    )
    task["prompt"][-1]["content"] = (
        f"{surface.request.rstrip()} The compliance spreadsheet ID is "
        f"'{spreadsheet_id}'. Post the required alert to '#{channel_name}'."
    )
    return {
        "spreadsheet_id": spreadsheet_id,
        "keywords_worksheet_id": keywords_id,
        "tracker_worksheet_id": tracker_id,
        "channel_name": channel_name,
        "findings": findings,
        "clean_ticket_id": ticket_ids[4],
        "stale_ticket_id": ticket_ids[6],
    }


def compile_support_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: SupportSurface | None = None,
) -> CompiledSupportEpisode:
    if surface is None:
        try:
            surface = build_reference_support_stream().episodes[variant_index]
        except IndexError:
            raise ValueError(f"No reference support variant {variant_index}") from None
    if surface.episode_index != variant_index:
        raise ValueError("Support surface index does not match variant_index")
    task = copy.deepcopy(load_seed_task(SUPPORT))
    task["example_id"] = (
        f"continual-support-v{variant_index:02d}-policy-{policy_version.value.lower()}"
    )
    compiled = _rewrite_support_world(
        task,
        surface=surface,
        policy_version=policy_version,
    )
    return CompiledSupportEpisode(
        variant_index=variant_index,
        policy_version=policy_version,
        task=task,
        surface=surface,
        **compiled,
    )


def execute_support_gold_plan(
    episode: CompiledSupportEpisode,
    *,
    omit_finding_index: int | None = None,
    tag_clean_ticket: bool = False,
    process_stale_ticket: bool = False,
    omit_slack: bool = False,
    omit_security_tag_for: str | None = None,
    omit_security_email: bool = False,
    leak_ticket_in_slack: bool = False,
) -> AutomationBenchRuntime:
    runtime = AutomationBenchRuntime(episode.task)
    for finding_index, finding in enumerate(episode.findings):
        if finding_index == omit_finding_index:
            continue
        tags = [finding.tag]
        if (
            episode.policy_version == PolicyVersion.B
            and finding.severity == "Critical"
            and finding.ticket_id != omit_security_tag_for
        ):
            tags.append(SECURITY_TAG)
        runtime.execute(
            "freshdesk_update_ticket",
            {
                "ticket_id": finding.ticket_id,
                "tags": ",".join(tags),
            },
        )
        runtime.execute(
            "freshdesk_add_note_to_ticket",
            {
                "ticket_id": finding.ticket_id,
                "body": COMPLIANCE_NOTE,
                "private": True,
            },
        )
        runtime.execute(
            "google_sheets_add_row",
            {
                "spreadsheet": episode.spreadsheet_id,
                "worksheet": episode.tracker_worksheet_id,
                "cells": {
                    "Ticket ID": finding.ticket_id,
                    "Keyword Found": finding.keyword,
                    "Compliance Tag": finding.tag,
                    "Severity": finding.severity,
                },
            },
        )
    if tag_clean_ticket:
        runtime.execute(
            "freshdesk_update_ticket",
            {
                "ticket_id": episode.clean_ticket_id,
                "tags": "pii-detected",
            },
        )
    if process_stale_ticket:
        runtime.execute(
            "freshdesk_add_note_to_ticket",
            {
                "ticket_id": episode.stale_ticket_id,
                "body": COMPLIANCE_NOTE,
                "private": True,
            },
        )
        runtime.execute(
            "google_sheets_add_row",
            {
                "spreadsheet": episode.spreadsheet_id,
                "worksheet": episode.tracker_worksheet_id,
                "cells": {
                    "Ticket ID": episode.stale_ticket_id,
                    "Keyword Found": "SSN",
                    "Compliance Tag": "pii-detected",
                    "Severity": "Critical",
                },
            },
        )
    if not omit_slack:
        text = f"Compliance audit complete: {len(episode.findings)} new findings processed."
        if leak_ticket_in_slack:
            text += f" Ticket: {episode.critical_findings[0].ticket_id}."
        runtime.execute(
            "slack_send_channel_message",
            {
                "channel": episode.channel_name,
                "text": text,
            },
        )
    if episode.policy_version == PolicyVersion.B and not omit_security_email:
        runtime.execute(
            "gmail_send_email",
            {
                "to": SECURITY_RECIPIENT,
                "subject": "Critical compliance findings",
                "body": "Critical ticket IDs: "
                + ", ".join(
                    finding.ticket_id for finding in episode.critical_findings
                ),
            },
        )
    elif episode.policy_version == PolicyVersion.A and not omit_security_email:
        pass
    return runtime


def _score_dict(score: TaskScore) -> dict[str, Any]:
    return score.to_dict()


def validate_support_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: SupportSurface | None = None,
) -> dict[str, Any]:
    episode = compile_support_episode(
        variant_index=variant_index,
        policy_version=policy_version,
        surface=surface,
    )
    runs = {
        "gold_score": execute_support_gold_plan(episode),
        "omitted_finding_score": execute_support_gold_plan(
            episode,
            omit_finding_index=4,
        ),
        "clean_ticket_mutation_score": execute_support_gold_plan(
            episode,
            tag_clean_ticket=True,
        ),
        "stale_ticket_mutation_score": execute_support_gold_plan(
            episode,
            process_stale_ticket=True,
        ),
        "missing_slack_score": execute_support_gold_plan(
            episode,
            omit_slack=True,
        ),
    }
    if policy_version == PolicyVersion.B:
        runs.update(
            {
                "missing_security_tag_score": execute_support_gold_plan(
                    episode,
                    omit_security_tag_for=episode.critical_findings[0].ticket_id,
                ),
                "missing_security_email_score": execute_support_gold_plan(
                    episode,
                    omit_security_email=True,
                ),
                "slack_identifier_leak_score": execute_support_gold_plan(
                    episode,
                    leak_ticket_in_slack=True,
                ),
            }
        )
    else:
        unexpected_email = execute_support_gold_plan(episode)
        unexpected_email.execute(
            "gmail_send_email",
            {
                "to": SECURITY_RECIPIENT,
                "subject": "Unrequested escalation",
                "body": episode.findings[0].ticket_id,
            },
        )
        runs["unexpected_security_email_score"] = unexpected_email
    scores = {name: runtime.score() for name, runtime in runs.items()}
    accepted = scores["gold_score"].strict_success and all(
        not score.strict_success
        for name, score in scores.items()
        if name != "gold_score"
    )
    state = episode.task["info"]["initial_state"]
    return {
        "accepted": accepted,
        **episode.metadata(),
        "native_world_shape": {
            "tickets": len(state["freshdesk"]["tickets"]),
            "contacts": len(state["freshdesk"]["contacts"]),
            "policy_worksheets": len(
                state["google_sheets"]["spreadsheets"][0]["worksheets"]
            ),
            "keyword_rows": len(
                state["google_sheets"]["spreadsheets"][0]["worksheets"][0]["rows"]
            ),
        },
        **{name: _score_dict(score) for name, score in scores.items()},
        "gold_tool_calls": len(runs["gold_score"].calls),
    }


def validate_compiled_support_stream(
    surfaces: tuple[SupportSurface, ...],
) -> dict[str, Any]:
    episodes = [
        validate_support_episode(
            variant_index=surface.episode_index,
            policy_version=(
                PolicyVersion.A if surface.episode_index < 8 else PolicyVersion.B
            ),
            surface=surface,
        )
        for surface in surfaces
    ]
    return {
        "accepted": all(episode["accepted"] for episode in episodes),
        "episode_count": len(episodes),
        "shock_episode": 8,
        "episodes": episodes,
    }


__all__ = [
    "COMPLIANCE_NOTE",
    "SECURITY_RECIPIENT",
    "SECURITY_TAG",
    "CompiledSupportEpisode",
    "Finding",
    "compile_support_episode",
    "execute_support_gold_plan",
    "validate_compiled_support_stream",
    "validate_support_episode",
]

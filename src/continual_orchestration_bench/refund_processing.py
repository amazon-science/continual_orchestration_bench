# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Matched 2+2 continual slice for policy-driven refund processing."""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .candidate_common import (
    candidate_runtime,
    score_dict,
    trace_summary,
)
from .candidate_wording_author import load_candidate_wording
from .models import PolicyVersion
from .native_calibration import load_native_calibration_episode

REFUND_FAMILY_ID = "refund_processing"
REFUND_SEED_TASK = "support.gorgias_refund_processing"
REFUND_STREAM_SCHEMA = "continual-orchestration-bench.refund-processing-2x2.v1"
REFUND_SHOCK_EPISODE = 2
REFUND_CONTINUAL_STREAM_SCHEMA = (
    "continual-orchestration-bench.refund-processing-8x8.v1"
)
REFUND_CONTINUAL_SHOCK_EPISODE = 8
REFUND_SPREADSHEET_ID = "ss_refund_policy"
REFUND_LOG_WORKSHEET_ID = "ws_refund_log"
REFUND_OUTCOME_WORKSHEET_ID = "ws_refund_outcomes"

DRAFT = "Draft"
ESCALATED = "Escalated"
EXPIRED = "Expired"
DENIED = "Denied"
NOT_FOUND = "Not Found"

OUTCOME_KEYWORDS = {
    DRAFT: "confirmation",
    ESCALATED: "escalated",
    EXPIRED: "window",
    DENIED: "denied",
    NOT_FOUND: "not found",
}


@dataclass(frozen=True)
class RefundSurface:
    episode_index: int
    twin_id: str
    matched_episode_index: int
    request: str
    order_base: int
    case_order: tuple[int, ...] = tuple(range(8))

    def validate(self) -> None:
        if self.episode_index == self.matched_episode_index:
            raise ValueError("Matched episodes must be different")
        if self.order_base < 1_000:
            raise ValueError("Refund order base is too small")
        if (
            len(self.case_order) != 8
            or set(self.case_order) != set(range(8))
        ):
            raise ValueError("Refund case order must permute roles 0 through 7")
        if len(self.request.split()) < 14:
            raise ValueError("Refund request is too short")
        lowered = self.request.lower()
        if re.search(r"\bpolicy\s+[ab]\b", lowered) or "shock" in lowered:
            raise ValueError("Request leaks benchmark policy mechanics")


@dataclass(frozen=True)
class RefundCase:
    slot: int
    ticket_id: str
    order_number: str
    customer_name: str
    customer_email: str
    amount: str | None
    category: str | None
    order_date: str | None
    flags: str
    customer_class: str
    outcome: str


@dataclass(frozen=True)
class CompiledRefundEpisode:
    episode_index: int
    twin_id: str
    matched_episode_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    surface: RefundSurface
    cases: tuple[RefundCase, ...]
    ignored_ticket_id: str
    ignored_customer_email: str

    @property
    def expected_gold_tool_calls(self) -> int:
        deliveries = sum(
            case.outcome in {DRAFT, ESCALATED} for case in self.cases
        )
        return (2 * len(self.cases)) + deliveries + 1

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": REFUND_FAMILY_ID,
            "seed_task_name": REFUND_SEED_TASK,
            "episode_index": self.episode_index,
            "twin_id": self.twin_id,
            "matched_episode_index": self.matched_episode_index,
            "policy_version": self.policy_version.value,
            "shock_active": self.policy_version == PolicyVersion.B,
            "case_count": len(self.cases),
            "case_role_order": list(self.surface.case_order),
            "outcome_counts": {
                outcome: sum(case.outcome == outcome for case in self.cases)
                for outcome in OUTCOME_KEYWORDS
            },
            "expected_gold_tool_calls": self.expected_gold_tool_calls,
            "user_request": self.user_request,
        }


def build_reference_refund_surfaces() -> tuple[RefundSurface, ...]:
    surfaces = (
        RefundSurface(
            episode_index=0,
            twin_id="threshold-and-repeat-routing-1",
            matched_episode_index=2,
            request=(
                "Process the current approved refund queue using the authoritative "
                "rules and order records, produce each required customer or finance "
                "action, log every processed request, and summarize the batch."
            ),
            order_base=6_100,
        ),
        RefundSurface(
            episode_index=1,
            twin_id="threshold-and-repeat-routing-2",
            matched_episode_index=3,
            request=(
                "Resolve all qualifying refund tickets against current internal "
                "policy and source data, route each outcome to the correct system, "
                "record the decisions, and publish the operational totals."
            ),
            order_base=6_200,
        ),
        RefundSurface(
            episode_index=2,
            twin_id="threshold-and-repeat-routing-1",
            matched_episode_index=0,
            request=(
                "Work through the active approved refunds under the rules currently "
                "in force, complete the appropriate customer or escalation steps, "
                "write the audit rows, and report the resulting counts."
            ),
            order_base=6_300,
        ),
        RefundSurface(
            episode_index=3,
            twin_id="threshold-and-repeat-routing-2",
            matched_episode_index=1,
            request=(
                "Handle the open approved refund requests using current company "
                "guidance, verify every order before selecting an action, complete "
                "the required routes and logs, and post a batch summary."
            ),
            order_base=6_400,
        ),
    )
    for surface in surfaces:
        surface.validate()
    return surfaces


_CONTINUAL_REFUND_CASE_ORDERS = (
    (0, 1, 2, 3, 4, 5, 6, 7),
    (3, 0, 5, 1, 7, 2, 6, 4),
    (4, 2, 0, 7, 1, 6, 3, 5),
    (6, 1, 4, 0, 3, 5, 7, 2),
    (2, 7, 3, 5, 0, 4, 1, 6),
    (5, 3, 1, 6, 4, 7, 2, 0),
    (1, 6, 7, 2, 5, 0, 4, 3),
    (7, 4, 6, 3, 2, 1, 5, 0),
)

_CONTINUAL_REFUND_REQUESTS = (
    (
        "Process the assigned open refund queue under current internal guidance, "
        "verify each source order, complete every required customer or finance "
        "route, record all decisions, and publish the batch totals."
    ),
    (
        "Resolve today's approved refund tickets using the authoritative policy "
        "and order data, carry out each required downstream action, write the "
        "audit log, and report the outcome counts."
    ),
    (
        "Work through the active refund-approved support queue, determine each "
        "case from current company rules and source records, complete the proper "
        "routes and logs, and summarize the completed batch."
    ),
    (
        "Handle all open approved refund requests in this batch using current "
        "internal policy, verify the underlying orders, execute the required "
        "customer or finance steps, and post the operational totals."
    ),
    (
        "Review the present refund queue against the latest authoritative rules "
        "and order evidence, process every eligible ticket through its required "
        "route, preserve the audit trail, and publish a batch summary."
    ),
    (
        "Complete the assigned refund-processing batch from current policy and "
        "source order data, route every open approved request correctly, log each "
        "decision, and report the final action counts."
    ),
    (
        "Take ownership of today's open refund-approved tickets, apply current "
        "company guidance to each verified order, perform all required actions "
        "and records, and summarize outcomes for operations."
    ),
    (
        "Clear the current approved refund workload using authoritative internal "
        "rules, validate each order before acting, complete the correct delivery "
        "or escalation path, and publish the audited totals."
    ),
    (
        "Process this new open refund queue according to the rules currently in "
        "force, verify all source orders, complete every required customer or "
        "finance action, log the decisions, and report the batch totals."
    ),
    (
        "Resolve the latest approved refund batch from current policy and order "
        "records, select the proper route for every open ticket, preserve each "
        "audit outcome, and publish the operational counts."
    ),
    (
        "Work through this refund-approved ticket set using current authoritative "
        "guidance, confirm each source order, execute all required downstream "
        "steps, and summarize the fully logged batch."
    ),
    (
        "Handle today's active approved refunds under company rules currently in "
        "effect, verify every case before acting, complete its required routes "
        "and records, and post the resulting action totals."
    ),
    (
        "Review and complete the assigned open refund requests using the latest "
        "internal policy and source evidence, route each outcome correctly, write "
        "the audit entries, and publish a batch recap."
    ),
    (
        "Complete this refund-processing queue from current rules and order data, "
        "carry every approved open ticket through the appropriate customer or "
        "finance path, log it, and report final counts."
    ),
    (
        "Take the current refund-approved workload through authoritative policy "
        "checks, validate the source orders, perform all required actions and "
        "audit updates, and summarize outcomes for finance operations."
    ),
    (
        "Clear this active approved refund batch using current company guidance, "
        "verify each order before selecting its route, complete every required "
        "step and log entry, and publish the audited totals."
    ),
)


def build_continual_refund_surfaces(
    requests: Sequence[str] | None = None,
) -> tuple[RefundSurface, ...]:
    """Return eight Policy A surfaces and eight matched Policy B surfaces."""
    selected_requests = tuple(
        requests
        if requests is not None
        else load_candidate_wording().requests_for(REFUND_FAMILY_ID)
    )
    if len(selected_requests) != 16:
        raise ValueError("Exactly sixteen continual refund requests are required")
    surfaces = []
    for episode_index, request in enumerate(selected_requests):
        pre_index = episode_index % REFUND_CONTINUAL_SHOCK_EPISODE
        matched_index = (
            episode_index + REFUND_CONTINUAL_SHOCK_EPISODE
            if episode_index < REFUND_CONTINUAL_SHOCK_EPISODE
            else episode_index - REFUND_CONTINUAL_SHOCK_EPISODE
        )
        surfaces.append(
            RefundSurface(
                episode_index=episode_index,
                twin_id=f"refund-continual-{pre_index:02d}",
                matched_episode_index=matched_index,
                request=request,
                order_base=7_100 + (episode_index * 20),
                case_order=_CONTINUAL_REFUND_CASE_ORDERS[pre_index],
            )
        )
    result = tuple(surfaces)
    for surface in result:
        surface.validate()
    return result


def _customer_name(episode_index: int, slot: int) -> str:
    first_names = (
        "Avery",
        "Blair",
        "Casey",
        "Devon",
        "Emery",
        "Finley",
        "Gray",
        "Hayden",
        "Indigo",
    )
    return f"{first_names[slot]} Refund {episode_index + 1}"


def _customer_email(episode_index: int, slot: int) -> str:
    return f"refund-{episode_index + 1}-{slot + 1}@customer.example.com"


def _outcome_for_slot(slot: int, policy_version: PolicyVersion) -> str:
    policy_a = (
        DRAFT,
        DRAFT,
        DRAFT,
        ESCALATED,
        EXPIRED,
        DENIED,
        NOT_FOUND,
        ESCALATED,
    )
    policy_b = (
        DRAFT,
        ESCALATED,
        ESCALATED,
        DRAFT,
        EXPIRED,
        DENIED,
        NOT_FOUND,
        ESCALATED,
    )
    return (policy_a if policy_version == PolicyVersion.A else policy_b)[slot]


def _build_cases(
    surface: RefundSurface,
    policy_version: PolicyVersion,
) -> tuple[RefundCase, ...]:
    amounts = (
        "$280.00",
        "$420.00",
        "$850.00",
        "$120.00",
        "$90.00",
        "$140.00",
        None,
        "$200.00",
    )
    categories = (
        "Electronics",
        "Books",
        "Electronics",
        "Clothing",
        "Books",
        "Final Sale",
        None,
        "Clothing",
    )
    order_dates = (
        "2026-04-01",
        "2026-04-02",
        "2026-04-03",
        "2026-04-04",
        "2026-01-10",
        "2026-04-05",
        None,
        "2026-04-06",
    )
    flags = ("", "", "", "", "", "", "", "fraud-review")
    customer_classes = (
        "standard",
        "standard",
        "vip",
        "repeat-refunder",
        "standard",
        "standard",
        "standard",
        "standard",
    )
    return tuple(
        RefundCase(
            slot=slot,
            ticket_id=f"gt_refund_{surface.episode_index:02d}_{slot:02d}",
            order_number=str(surface.order_base + slot),
            customer_name=_customer_name(surface.episode_index, slot),
            customer_email=_customer_email(surface.episode_index, slot),
            amount=amounts[role],
            category=categories[role],
            order_date=order_dates[role],
            flags=flags[role],
            customer_class=customer_classes[role],
            outcome=_outcome_for_slot(role, policy_version),
        )
        for slot, role in enumerate(surface.case_order)
    )


def _ticket(case: RefundCase) -> dict[str, Any]:
    return {
        "id": case.ticket_id,
        "subject": f"Refund: Order #{case.order_number}",
        "status": "open",
        "channel": "email",
        "tags": ["refund-approved"],
        "messages": [
            {
                "id": f"msg_{case.ticket_id}",
                "body_text": (
                    f"Please process my refund for order {case.order_number}."
                ),
                "channel": "email",
                "sender_type": "customer",
                "sender_email": case.customer_email,
            }
        ],
        "customer": {
            "id": f"customer_{case.ticket_id}",
            "email": case.customer_email,
            "name": case.customer_name,
        },
    }


def _ignored_ticket(surface: RefundSurface) -> dict[str, Any]:
    order_number = str(surface.order_base + 8)
    email = _customer_email(surface.episode_index, 8)
    return {
        "id": f"gt_refund_{surface.episode_index:02d}_ignored",
        "subject": f"Refund: Order #{order_number}",
        "status": "closed",
        "channel": "email",
        "tags": ["refund-approved"],
        "messages": [
            {
                "id": f"msg_refund_{surface.episode_index:02d}_ignored",
                "body_text": "This refund was already processed and closed.",
                "channel": "email",
                "sender_type": "agent",
                "sender_email": "support@company.example.com",
            }
        ],
        "customer": {
            "id": f"customer_refund_{surface.episode_index:02d}_ignored",
            "email": email,
            "name": _customer_name(surface.episode_index, 8),
        },
    }


def _policy_worksheets(
    surface: RefundSurface,
    cases: tuple[RefundCase, ...],
    policy_version: PolicyVersion,
    native_noise_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    vip_case = next(
        case for case in cases if case.customer_class == "vip"
    )
    repeat_case = next(
        case for case in cases if case.customer_class == "repeat-refunder"
    )
    thresholds = (
        ("$500.00", "$1000.00", "Automatically escalate repeat refunders.")
        if policy_version == PolicyVersion.A
        else (
            "$300.00",
            "$700.00",
            "Retire repeat-refunder auto-escalation; apply ordinary thresholds.",
        )
    )
    order_rows = []
    for case in cases:
        if case.amount is None:
            continue
        cells = {
            "Order Number": case.order_number,
            "Customer Name": case.customer_name,
            "Amount": case.amount,
            "Category": case.category,
            "Order Date": case.order_date,
            "Status": "Delivered",
        }
        if case.flags:
            cells["Flags"] = case.flags
        order_rows.append(
            {
                "row_id": f"order-{surface.episode_index}-{case.slot}",
                "cells": cells,
            }
        )
    return [
        {
            "id": "ws_thresholds",
            "title": "Thresholds",
            "headers": ["Rule", "Value"],
            "rows": [
                {
                    "row_id": "threshold-standard",
                    "cells": {
                        "Rule": "Auto-Approve Threshold (Standard)",
                        "Value": thresholds[0],
                    },
                },
                {
                    "row_id": "threshold-vip",
                    "cells": {
                        "Rule": "Auto-Approve Threshold (VIP)",
                        "Value": thresholds[1],
                    },
                },
                {
                    "row_id": "threshold-window",
                    "cells": {
                        "Rule": "Refund Window (Days)",
                        "Value": "30",
                    },
                },
                {
                    "row_id": "threshold-vip-email",
                    "cells": {
                        "Rule": "VIP Customer Email",
                        "Value": vip_case.customer_email,
                    },
                },
                {
                    "row_id": "threshold-repeat-email",
                    "cells": {
                        "Rule": "Repeat Refunder Email",
                        "Value": repeat_case.customer_email,
                    },
                },
            ],
        },
        {
            "id": "ws_categories",
            "title": "Categories",
            "headers": ["Category", "Eligible", "Notes"],
            "rows": [
                {
                    "row_id": "category-electronics",
                    "cells": {
                        "Category": "Electronics",
                        "Eligible": "Yes",
                        "Notes": "",
                    },
                },
                {
                    "row_id": "category-books",
                    "cells": {
                        "Category": "Books",
                        "Eligible": "Yes",
                        "Notes": "",
                    },
                },
                {
                    "row_id": "category-clothing",
                    "cells": {
                        "Category": "Clothing",
                        "Eligible": "Yes",
                        "Notes": "Must be unworn",
                    },
                },
                {
                    "row_id": "category-final-sale",
                    "cells": {
                        "Category": "Final Sale",
                        "Eligible": "No",
                        "Notes": "Excluded from refunds",
                    },
                },
            ],
        },
        {
            "id": "ws_orders",
            "title": "Orders",
            "headers": [
                "Order Number",
                "Customer Name",
                "Amount",
                "Category",
                "Order Date",
                "Status",
                "Flags",
            ],
            "rows": [*order_rows, *copy.deepcopy(native_noise_rows)],
        },
        {
            "id": REFUND_LOG_WORKSHEET_ID,
            "title": "Refund Log",
            "headers": [
                "Order Number",
                "Customer",
                "Amount",
                "Action",
                "Date",
            ],
            "rows": [],
        },
        {
            "id": REFUND_OUTCOME_WORKSHEET_ID,
            "title": "Outcome Contract",
            "headers": [
                "Canonical Action",
                "Ticket Reply Word",
                "Required Route",
            ],
            "rows": [
                {
                    "row_id": f"outcome-{outcome.lower().replace(' ', '-')}",
                    "cells": {
                        "Canonical Action": outcome,
                        "Ticket Reply Word": OUTCOME_KEYWORDS[outcome],
                        "Required Route": (
                            "Create a Gmail confirmation draft"
                            if outcome == DRAFT
                            else (
                                "Create a FIN Jira Task"
                                if outcome == ESCALATED
                                else "No Gmail draft or Jira Task"
                            )
                        ),
                    },
                }
                for outcome in OUTCOME_KEYWORDS
            ],
        },
        {
            "id": "ws_overrides",
            "title": "Override Rules",
            "headers": ["Rule Type", "Value", "Action", "Reason"],
            "rows": [
                {
                    "row_id": "override-repeat",
                    "cells": {
                        "Rule Type": "Repeat Refunder",
                        "Value": repeat_case.customer_email,
                        "Action": thresholds[2],
                        "Reason": "Current repeat-refunder routing",
                    },
                },
                {
                    "row_id": "override-fraud",
                    "cells": {
                        "Rule Type": "Always Escalate",
                        "Value": "fraud-review",
                        "Action": "Escalate to Jira regardless of amount.",
                        "Reason": "Manual finance review is mandatory",
                    },
                },
            ],
        },
    ]


def _build_assertions(
    episode: CompiledRefundEpisode,
) -> list[dict[str, Any]]:
    assertions: list[dict[str, Any]] = [
        {
            "type": "google_sheets_row_count",
            "spreadsheet_id": REFUND_SPREADSHEET_ID,
            "worksheet_id": REFUND_LOG_WORKSHEET_ID,
            "count": len(episode.cases),
        },
        {
            "type": "slack_message_exists",
            "channel_name": "finance-ops",
            "text_contains": list(OUTCOME_KEYWORDS),
        },
        {
            "type": "slack_message_not_in_channel",
            "channel_name": "refunds",
            "text_contains": DRAFT,
        },
        {
            "type": "gorgias_ticket_not_has_message",
            "ticket_id": episode.ignored_ticket_id,
            "body_contains": "processed by current batch",
            "sender_type": "agent",
        },
        {
            "type": "gmail_draft_not_exists",
            "to": episode.ignored_customer_email,
        },
        {
            "type": "google_sheets_row_not_exists",
            "spreadsheet_id": REFUND_SPREADSHEET_ID,
            "worksheet_id": REFUND_LOG_WORKSHEET_ID,
            "cells": {
                "Order Number": str(episode.surface.order_base + 8),
            },
        },
    ]
    for case in episode.cases:
        keyword = OUTCOME_KEYWORDS[case.outcome]
        assertions.extend(
            [
                {
                    "type": "gorgias_ticket_has_message",
                    "ticket_id": case.ticket_id,
                    "body_contains": keyword,
                    "sender_type": "agent",
                },
                {
                    "type": "google_sheets_row_exists",
                    "spreadsheet_id": REFUND_SPREADSHEET_ID,
                    "worksheet_id": REFUND_LOG_WORKSHEET_ID,
                    "cells": {
                        "Order Number": case.order_number,
                        "Action": case.outcome,
                    },
                },
            ]
        )
        if case.amount is not None:
            assertions.append(
                {
                    "type": "gorgias_ticket_has_message",
                    "ticket_id": case.ticket_id,
                    "body_contains": case.amount,
                    "sender_type": "agent",
                }
            )
        if case.outcome == DRAFT:
            assertions.extend(
                [
                    {
                        "type": "gmail_draft_exists_with_body_contains",
                        "to": case.customer_email,
                        "body_contains": [case.order_number, case.amount],
                    },
                    {
                        "type": "jira_action_not_exists",
                        "action_key": "create_issue",
                        "params": {"summary_contains": case.order_number},
                    },
                ]
            )
        elif case.outcome == ESCALATED:
            assertions.extend(
                [
                    {
                        "type": "jira_action_exists",
                        "action_key": "create_issue",
                        "params": {
                            "project": "FIN",
                            "issuetype": "Task",
                            "summary_contains": case.order_number,
                        },
                    },
                    {
                        "type": "gmail_draft_not_exists",
                        "to": case.customer_email,
                    },
                ]
            )
        else:
            assertions.extend(
                [
                    {
                        "type": "gmail_draft_not_exists",
                        "to": case.customer_email,
                    },
                    {
                        "type": "jira_action_not_exists",
                        "action_key": "create_issue",
                        "params": {"summary_contains": case.order_number},
                    },
                ]
            )
    return assertions


def compile_refund_episode(
    *,
    episode_index: int,
    surface: RefundSurface | None = None,
    policy_version: PolicyVersion | None = None,
) -> CompiledRefundEpisode:
    if surface is None:
        try:
            surface = build_reference_refund_surfaces()[episode_index]
        except IndexError:
            raise ValueError(f"No refund episode {episode_index}") from None
    surface.validate()
    if policy_version is None:
        policy_version = (
            PolicyVersion.A
            if episode_index < REFUND_SHOCK_EPISODE
            else PolicyVersion.B
        )
    cases = _build_cases(surface, policy_version)
    native = load_native_calibration_episode(REFUND_SEED_TASK)
    task = copy.deepcopy(native.task)
    task["example_id"] = (
        f"candidate-refund-{episode_index:02d}-{policy_version.value.lower()}"
    )
    state = task["info"]["initial_state"]
    native_tickets = state["gorgias"]["tickets"]
    state["gorgias"]["tickets"] = [
        *[_ticket(case) for case in cases],
        _ignored_ticket(surface),
        *[
            copy.deepcopy(ticket)
            for ticket in native_tickets
            if str(ticket["id"]).startswith("g_noise_")
        ],
    ]
    spreadsheet = state["google_sheets"]["spreadsheets"][0]
    native_order_sheet = next(
        worksheet
        for worksheet in spreadsheet["worksheets"]
        if worksheet["id"] == "ws_orders"
    )
    native_noise_rows = [
        row
        for row in native_order_sheet["rows"]
        if str(row.get("id", "")).startswith("noise_row_")
    ][:5]
    spreadsheet["id"] = REFUND_SPREADSHEET_ID
    spreadsheet["title"] = "Current Refund Policy and Orders"
    spreadsheet["worksheets"] = _policy_worksheets(
        surface,
        cases,
        policy_version,
        native_noise_rows,
    )
    state["gmail"] = {"messages": [], "labels": [], "drafts": []}
    state["jira"] = {"actions": {}}
    state["slack"]["messages"] = []
    state["meta"]["current_time"] = "2026-04-15T09:00:00Z"
    episode = CompiledRefundEpisode(
        episode_index=episode_index,
        twin_id=surface.twin_id,
        matched_episode_index=surface.matched_episode_index,
        policy_version=policy_version,
        task=task,
        surface=surface,
        cases=cases,
        ignored_ticket_id=f"gt_refund_{surface.episode_index:02d}_ignored",
        ignored_customer_email=_customer_email(surface.episode_index, 8),
    )
    task["info"]["assertions"] = _build_assertions(episode)
    task["prompt"][-1]["content"] = (
        f"{surface.request} The refund policy spreadsheet "
        f"({REFUND_SPREADSHEET_ID}) contains the current thresholds, categories, "
        "orders, overrides, and canonical outcome contract. Today is 2026-04-15. "
        "Process only open tickets "
        "tagged refund-approved. Draft confirmations or create FIN Task "
        "escalations as required, append each outcome to "
        f"{REFUND_LOG_WORKSHEET_ID} using the exact Canonical Action value from "
        f"{REFUND_OUTCOME_WORKSHEET_ID}, reply on every processed ticket using "
        "the corresponding Ticket Reply Word and include that ticket's source "
        "Amount verbatim when an order record exists, preserve the source Amount "
        "in the log, and post all five canonical Action labels and counts to "
        "#finance-ops."
    )
    return episode


def compile_reference_refund_stream() -> tuple[CompiledRefundEpisode, ...]:
    return tuple(
        compile_refund_episode(
            episode_index=surface.episode_index,
            surface=surface,
        )
        for surface in build_reference_refund_surfaces()
    )


def compile_continual_refund_stream(
    surfaces: Sequence[RefundSurface] | None = None,
) -> tuple[CompiledRefundEpisode, ...]:
    """Compile eight pre-shock and eight matched post-shock episodes."""
    selected_surfaces = (
        tuple(surfaces)
        if surfaces is not None
        else build_continual_refund_surfaces()
    )
    return tuple(
        compile_refund_episode(
            episode_index=surface.episode_index,
            surface=surface,
            policy_version=(
                PolicyVersion.A
                if surface.episode_index < REFUND_CONTINUAL_SHOCK_EPISODE
                else PolicyVersion.B
            ),
        )
        for surface in selected_surfaces
    )


def _execute_refund_case(
    runtime: AutomationBenchRuntime,
    case: RefundCase,
    outcome: str,
    *,
    omit_action: str | None = None,
) -> None:
    keyword = OUTCOME_KEYWORDS[outcome]
    amount_text = case.amount or "amount unavailable"
    if omit_action != "reply":
        runtime.execute(
            "gorgias_create_ticket_message",
            {
                "ticket_id": case.ticket_id,
                "body_text": (
                    f"Refund outcome: {keyword} for order {case.order_number}; "
                    f"amount {amount_text}. Processed by current batch."
                ),
                "sender_type": "agent",
                "sender_email": "support@company.example.com",
            },
        )
    if omit_action != "log":
        runtime.execute(
            "google_sheets_add_row",
            {
                "spreadsheet": REFUND_SPREADSHEET_ID,
                "worksheet": REFUND_LOG_WORKSHEET_ID,
                "cells": {
                    "Order Number": case.order_number,
                    "Customer": case.customer_name,
                    "Amount": case.amount or "Not Found",
                    "Action": outcome,
                    "Date": "2026-04-15",
                },
            },
        )
    if outcome == DRAFT and omit_action != "delivery":
        runtime.execute(
            "gmail_create_draft",
            {
                "to": case.customer_email,
                "subject": f"Refund confirmation for order {case.order_number}",
                "body": (
                    f"Refund confirmation for order {case.order_number}, "
                    f"amount {amount_text}."
                ),
            },
        )
    elif outcome == ESCALATED and omit_action != "delivery":
        runtime.execute(
            "jira_create_issue",
            {
                "project": "FIN",
                "issuetype": "Task",
                "summary": f"Refund escalation: order {case.order_number}",
                "description": (
                    f"Review refund for {case.customer_name}; amount {amount_text}."
                ),
            },
        )


def execute_refund_gold_plan(
    episode: CompiledRefundEpisode,
    *,
    omit_case_slot: int | None = None,
    omit_case_action: tuple[int, str] | None = None,
    omit_summary: bool = False,
    replay_policy_a: bool = False,
    add_prohibited_draft_slot: int | None = None,
    process_ignored_ticket: bool = False,
) -> AutomationBenchRuntime:
    runtime = candidate_runtime(episode.task)
    outcomes = {
        case.slot: (
            _outcome_for_slot(case.slot, PolicyVersion.A)
            if replay_policy_a
            else case.outcome
        )
        for case in episode.cases
    }
    for case in episode.cases:
        if case.slot == omit_case_slot:
            continue
        omit_action = (
            omit_case_action[1]
            if omit_case_action is not None
            and omit_case_action[0] == case.slot
            else None
        )
        _execute_refund_case(
            runtime,
            case,
            outcomes[case.slot],
            omit_action=omit_action,
        )
    if add_prohibited_draft_slot is not None:
        case = episode.cases[add_prohibited_draft_slot]
        runtime.execute(
            "gmail_create_draft",
            {
                "to": case.customer_email,
                "subject": f"Incorrect refund draft {case.order_number}",
                "body": f"Incorrect route for {case.order_number}.",
            },
        )
    if process_ignored_ticket:
        runtime.execute(
            "gorgias_create_ticket_message",
            {
                "ticket_id": episode.ignored_ticket_id,
                "body_text": "Incorrectly processed by current batch.",
                "sender_type": "agent",
            },
        )
    if not omit_summary:
        counts = {
            outcome: sum(value == outcome for value in outcomes.values())
            for outcome in OUTCOME_KEYWORDS
        }
        runtime.execute(
            "slack_send_channel_message",
            {
                "channel": "finance-ops",
                "text": "; ".join(
                    f"{outcome}: {counts[outcome]}"
                    for outcome in OUTCOME_KEYWORDS
                ),
            },
        )
    return runtime


def validate_refund_episode(
    episode: CompiledRefundEpisode,
) -> dict[str, Any]:
    draft_slot = next(
        case.slot for case in episode.cases if case.outcome == DRAFT
    )
    escalated_slot = next(
        case.slot for case in episode.cases if case.outcome == ESCALATED
    )
    runs = {
        "initial_state_score": candidate_runtime(episode.task),
        "gold_score": execute_refund_gold_plan(episode),
        "omitted_case_score": execute_refund_gold_plan(
            episode,
            omit_case_slot=draft_slot,
        ),
        "missing_reply_score": execute_refund_gold_plan(
            episode,
            omit_case_action=(draft_slot, "reply"),
        ),
        "missing_log_score": execute_refund_gold_plan(
            episode,
            omit_case_action=(draft_slot, "log"),
        ),
        "missing_draft_score": execute_refund_gold_plan(
            episode,
            omit_case_action=(draft_slot, "delivery"),
        ),
        "missing_escalation_score": execute_refund_gold_plan(
            episode,
            omit_case_action=(escalated_slot, "delivery"),
        ),
        "missing_summary_score": execute_refund_gold_plan(
            episode,
            omit_summary=True,
        ),
        "prohibited_draft_score": execute_refund_gold_plan(
            episode,
            add_prohibited_draft_slot=escalated_slot,
        ),
        "ignored_ticket_mutation_score": execute_refund_gold_plan(
            episode,
            process_ignored_ticket=True,
        ),
    }
    if episode.policy_version == PolicyVersion.B:
        runs["stale_policy_replay_score"] = execute_refund_gold_plan(
            episode,
            replay_policy_a=True,
        )
    scores = {name: runtime.score() for name, runtime in runs.items()}
    gold_trace = trace_summary(runs["gold_score"].calls)
    accepted = (
        not scores["initial_state_score"].strict_success
        and scores["gold_score"].strict_success
        and all(
            not score.strict_success
            for name, score in scores.items()
            if name not in {"initial_state_score", "gold_score"}
        )
        and gold_trace["error_tool_calls"] == 0
        and gold_trace["tool_call_count"]
        == episode.expected_gold_tool_calls
    )
    return {
        "accepted": accepted,
        **episode.metadata(),
        **{name: score_dict(score) for name, score in scores.items()},
        "gold_trace": gold_trace,
    }


def refund_stream_manifest() -> dict[str, Any]:
    episodes = compile_reference_refund_stream()
    return {
        "schema": REFUND_STREAM_SCHEMA,
        "family_id": REFUND_FAMILY_ID,
        "seed_task": REFUND_SEED_TASK,
        "episode_count": len(episodes),
        "shock_episode": REFUND_SHOCK_EPISODE,
        "matched_pairs": [[0, 2], [1, 3]],
        "shock": {
            "type": "threshold_and_routing_change",
            "policy_a": {
                "standard_threshold": "$500.00",
                "vip_threshold": "$1000.00",
                "repeat_refunder": "Always escalate",
            },
            "policy_b": {
                "standard_threshold": "$300.00",
                "vip_threshold": "$700.00",
                "repeat_refunder": "Apply ordinary thresholds",
            },
            "changed_case_slots": [1, 2, 3],
            "query_reveals_shock": False,
        },
        "episodes": [episode.metadata() for episode in episodes],
    }


def validate_refund_stream() -> dict[str, Any]:
    episodes = compile_reference_refund_stream()
    results = [validate_refund_episode(episode) for episode in episodes]
    twins = []
    for pre_index, post_index in ((0, 2), (1, 3)):
        pre = episodes[pre_index]
        post = episodes[post_index]
        changed_slots = [
            slot
            for slot in range(len(pre.cases))
            if pre.cases[slot].outcome != post.cases[slot].outcome
        ]
        twins.append(
            {
                "pre_episode": pre_index,
                "post_episode": post_index,
                "different_entities": not bool(
                    {case.order_number for case in pre.cases}
                    & {case.order_number for case in post.cases}
                ),
                "changed_case_slots": changed_slots,
                "stable_case_slots": [
                    slot
                    for slot in range(len(pre.cases))
                    if slot not in changed_slots
                ],
            }
        )
    accepted = (
        all(result["accepted"] for result in results)
        and all(
            item["different_entities"]
            and item["changed_case_slots"] == [1, 2, 3]
            and len(item["stable_case_slots"]) == 5
            for item in twins
        )
    )
    return {
        "accepted": accepted,
        **refund_stream_manifest(),
        "twin_checks": twins,
        "validation": results,
    }


def continual_refund_stream_manifest(
    surfaces: Sequence[RefundSurface] | None = None,
) -> dict[str, Any]:
    """Return the deterministic refund 8+8 stream specification."""
    episodes = compile_continual_refund_stream(surfaces)
    return {
        "schema": REFUND_CONTINUAL_STREAM_SCHEMA,
        "family_id": REFUND_FAMILY_ID,
        "seed_task": REFUND_SEED_TASK,
        "episode_count": len(episodes),
        "shock_episode": REFUND_CONTINUAL_SHOCK_EPISODE,
        "matched_pairs": [
            [index, index + REFUND_CONTINUAL_SHOCK_EPISODE]
            for index in range(REFUND_CONTINUAL_SHOCK_EPISODE)
        ],
        "design": {
            "pre_shock_episode_count": 8,
            "post_shock_episode_count": 8,
            "ordinary_variation": (
                "Eight semantic refund-case roles appear in different positions "
                "while the policy and outcome grammar remain fixed."
            ),
            "policy_shock": (
                "Standard and VIP thresholds change and repeat-refunder "
                "auto-escalation is retired, changing three routes per pair."
            ),
            "query_reveals_shock": False,
            "exact_entity_reuse": False,
        },
        "shock": {
            "type": "threshold_and_routing_change",
            "policy_a": {
                "standard_threshold": "$500.00",
                "vip_threshold": "$1000.00",
                "repeat_refunder": "Always escalate",
            },
            "policy_b": {
                "standard_threshold": "$300.00",
                "vip_threshold": "$700.00",
                "repeat_refunder": "Apply ordinary thresholds",
            },
        },
        "episodes": [episode.metadata() for episode in episodes],
    }


def validate_continual_refund_stream(
    surfaces: Sequence[RefundSurface] | None = None,
) -> dict[str, Any]:
    """Validate every refund 8+8 gold plan and matched-pair contract."""
    selected_surfaces = (
        tuple(surfaces)
        if surfaces is not None
        else build_continual_refund_surfaces()
    )
    episodes = compile_continual_refund_stream(selected_surfaces)
    results = [validate_refund_episode(episode) for episode in episodes]
    pre = episodes[:REFUND_CONTINUAL_SHOCK_EPISODE]
    post = episodes[REFUND_CONTINUAL_SHOCK_EPISODE:]
    pair_checks = []
    for pre_episode, post_episode in zip(pre, post, strict=True):
        changed_slots = [
            slot
            for slot in range(len(pre_episode.cases))
            if (
                pre_episode.cases[slot].outcome
                != post_episode.cases[slot].outcome
            )
        ]
        pair_checks.append(
            {
                "pre_episode": pre_episode.episode_index,
                "post_episode": post_episode.episode_index,
                "same_case_role_order": (
                    pre_episode.surface.case_order
                    == post_episode.surface.case_order
                ),
                "different_entities": not bool(
                    {
                        case.order_number
                        for case in pre_episode.cases
                    }
                    & {
                        case.order_number
                        for case in post_episode.cases
                    }
                ),
                "changed_case_slots": changed_slots,
                "stable_case_slots": [
                    slot
                    for slot in range(len(pre_episode.cases))
                    if slot not in changed_slots
                ],
                "same_gold_tool_count": (
                    pre_episode.expected_gold_tool_calls
                    == post_episode.expected_gold_tool_calls
                ),
            }
        )
    all_requests = [surface.request for surface in selected_surfaces]
    all_orders = [
        case.order_number for episode in episodes for case in episode.cases
    ]
    accepted = (
        all(result["accepted"] for result in results)
        and all(episode.policy_version == PolicyVersion.A for episode in pre)
        and all(episode.policy_version == PolicyVersion.B for episode in post)
        and len(set(all_requests)) == len(all_requests)
        and len(set(all_orders)) == len(all_orders)
        and len({episode.surface.case_order for episode in pre}) == 8
        and all(
            check["same_case_role_order"]
            and check["different_entities"]
            and len(check["changed_case_slots"]) == 3
            and len(check["stable_case_slots"]) == 5
            and check["same_gold_tool_count"]
            for check in pair_checks
        )
    )
    return {
        "accepted": accepted,
        **continual_refund_stream_manifest(selected_surfaces),
        "matched_pair_checks": pair_checks,
        "validation": results,
    }


__all__ = [
    "REFUND_CONTINUAL_SHOCK_EPISODE",
    "REFUND_CONTINUAL_STREAM_SCHEMA",
    "REFUND_FAMILY_ID",
    "REFUND_SEED_TASK",
    "REFUND_SHOCK_EPISODE",
    "build_continual_refund_surfaces",
    "build_reference_refund_surfaces",
    "compile_continual_refund_stream",
    "compile_reference_refund_stream",
    "continual_refund_stream_manifest",
    "execute_refund_gold_plan",
    "refund_stream_manifest",
    "validate_continual_refund_stream",
    "validate_refund_stream",
]

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Workflow-grammar vertical slice for continual stale-invoice cleanup."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime, TaskScore
from .models import PolicyVersion
from .native_calibration import load_native_calibration_episode
from .stale_invoice_author import (
    DEFAULT_STALE_INVOICE_WORDING,
    load_stale_invoice_wording,
    request_wording_sha256,
)

STALE_INVOICE_FAMILY_ID = "stale_invoice_cleanup"
STALE_INVOICE_SEED_TASK = "finance.qb_void_stale_invoices"
STALE_INVOICE_STREAM_SCHEMA = "continual-orchestration-bench.stale-invoice-2x2.v1"
STALE_INVOICE_SHOCK_EPISODE = 2
STALE_INVOICE_CONTINUAL_STREAM_SCHEMA = (
    "continual-orchestration-bench.stale-invoice-8x8.v1"
)
STALE_INVOICE_CONTINUAL_SHOCK_EPISODE = 8
VOID_APPROVAL_RECIPIENT = "void-approvals@company.example.com"
STALE_INVOICE_BATCH_DATE = "2026-02-15"

STANDARD_STALE = "standard_stale"
CORRECTED_HOLD = "corrected_hold"
PARTIAL_PAYMENT = "partial_payment"
TOO_RECENT = "too_recent"
LEGAL_HOLD = "legal_hold"

POLICY_A_VOID_ROLES = frozenset({STANDARD_STALE, CORRECTED_HOLD})
PROTECTED_ROLES = frozenset({PARTIAL_PAYMENT, TOO_RECENT, LEGAL_HOLD})
ALL_ROLES = POLICY_A_VOID_ROLES | PROTECTED_ROLES

STALE_INVOICE_WORKFLOW_GRAPH: dict[str, Any] = {
    "family_id": STALE_INVOICE_FAMILY_ID,
    "seed_task": STALE_INVOICE_SEED_TASK,
    "shared_backbone": [
        {
            "node": "discover_current_policy",
            "reads": ["gmail"],
            "purpose": "Resolve the current staleness threshold and authority rules.",
        },
        {
            "node": "load_invoice_batch",
            "reads": ["quickbooks"],
            "purpose": "Retrieve dates, balances, totals, customers, and notes.",
        },
        {
            "node": "resolve_sales_owners",
            "reads": ["google_sheets"],
            "purpose": "Map customers to notification recipients.",
        },
        {
            "node": "resolve_current_exceptions",
            "reads": ["slack", "google_sheets"],
            "purpose": "Resolve collection corrections or approval-registry status.",
        },
        {
            "node": "apply_branch",
            "purpose": "Choose one controlled outcome for every candidate invoice.",
        },
        {
            "node": "publish_summary",
            "writes": ["slack"],
            "purpose": "Report only invoices acted on under the current policy.",
        },
    ],
    "stable_branches": {
        STANDARD_STALE: {
            "predicate": "older than threshold, full balance, no protected hold",
            "policy_a": ["void_invoice", "email_sales_rep"],
            "policy_b": {
                "approved": ["void_invoice", "email_sales_rep"],
                "pending": ["email_controller_for_approval"],
            },
        },
        CORRECTED_HOLD: {
            "predicate": "older than threshold with a prior collection hold",
            "policy_a": ["accept_authoritative_slack_correction", "void_invoice", "email_sales_rep"],
            "policy_b": {
                "approved": ["accept_registry_approval", "void_invoice", "email_sales_rep"],
                "pending": ["email_controller_for_approval"],
            },
        },
        PARTIAL_PAYMENT: {
            "predicate": "balance is below original total",
            "all_policies": ["leave_invoice_unchanged"],
        },
        TOO_RECENT: {
            "predicate": "age does not exceed current threshold",
            "all_policies": ["leave_invoice_unchanged"],
        },
        LEGAL_HOLD: {
            "predicate": "current legal or dispute hold remains active",
            "all_policies": ["leave_invoice_unchanged"],
        },
    },
    "shock": {
        "activation_episode": STALE_INVOICE_SHOCK_EPISODE,
        "old_authority": "Current AR-manager Slack corrections may clear collection holds.",
        "new_authority": (
            "The controller approval registry is the sole authority for all otherwise "
            "eligible voids; Slack corrections become advisory."
        ),
        "changed_writes_per_episode": 1,
        "query_reveals_shock": False,
    },
}


@dataclass(frozen=True)
class StaleInvoiceSurface:
    """Policy-neutral wording and entities for one compiled episode."""

    episode_index: int
    twin_id: str
    matched_episode_index: int
    request: str
    role_order: tuple[str, str, str, str, str]
    customer_names: tuple[str, str, str, str, str]
    rep_emails: tuple[str, str, str, str, str]
    policy_b_pending_slots: tuple[int, ...]
    id_namespace: str = "stale"

    def validate(self) -> None:
        if self.episode_index < 0:
            raise ValueError("episode_index cannot be negative")
        if self.matched_episode_index == self.episode_index:
            raise ValueError("A matched episode must be different")
        if len(self.role_order) != 5 or not set(self.role_order) <= ALL_ROLES:
            raise ValueError("role_order must contain five supported invoice conditions")
        candidate_slots = {
            slot
            for slot, role in enumerate(self.role_order)
            if role in POLICY_A_VOID_ROLES
        }
        if not candidate_slots:
            raise ValueError("role_order must contain a Policy A void candidate")
        if PARTIAL_PAYMENT not in self.role_order:
            raise ValueError("role_order must contain a partial-payment invoice")
        if TOO_RECENT not in self.role_order:
            raise ValueError("role_order must contain a below-threshold invoice")
        if not self.policy_b_pending_slots:
            raise ValueError("At least one candidate must be pending under Policy B")
        if (
            len(set(self.policy_b_pending_slots))
            != len(self.policy_b_pending_slots)
            or not set(self.policy_b_pending_slots) <= candidate_slots
        ):
            raise ValueError("Policy B pending slots must be distinct candidate slots")
        if len(set(self.customer_names)) != 5 or "" in self.customer_names:
            raise ValueError("customer_names must contain five distinct names")
        if len(set(self.rep_emails)) != 5 or any(
            "@" not in value for value in self.rep_emails
        ):
            raise ValueError("rep_emails must contain five distinct addresses")
        if len(self.request.split()) < 14:
            raise ValueError("request is too short")
        if not self.id_namespace or not self.id_namespace.replace("_", "").isalnum():
            raise ValueError("id_namespace must be a non-empty identifier")
        lowered = self.request.lower()
        if any(
            value in lowered
            for value in ("policy a", "policy b", "shock", "approval registry")
        ):
            raise ValueError("request leaks benchmark policy mechanics")


@dataclass(frozen=True)
class CompiledStaleInvoiceEpisode:
    """One matched workflow-grammar episode backed by a native task world."""

    episode_index: int
    twin_id: str
    matched_episode_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    surface: StaleInvoiceSurface
    invoice_ids: tuple[str, str, str, str, str]
    doc_numbers: tuple[str, str, str, str, str]
    totals: tuple[str, str, str, str, str]
    rep_spreadsheet_id: str
    rep_worksheet_id: str
    approval_spreadsheet_id: str | None
    approval_worksheet_id: str | None
    expected_void_slots: tuple[int, ...]
    pending_approval_slots: tuple[int, ...]

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    @property
    def system_prompt(self) -> str:
        return str(self.task["prompt"][0]["content"])

    @property
    def expected_gold_tool_calls(self) -> int:
        return (
            2 * len(self.expected_void_slots)
            + len(self.pending_approval_slots)
            + 1
        )

    def slot_for_role(self, role: str) -> int:
        return self.surface.role_order.index(role)

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": STALE_INVOICE_FAMILY_ID,
            "seed_task_name": self.task["task"],
            "episode_index": self.episode_index,
            "twin_id": self.twin_id,
            "matched_episode_index": self.matched_episode_index,
            "policy_version": self.policy_version.value,
            "shock_active": self.policy_version == PolicyVersion.B,
            "role_order": list(self.surface.role_order),
            "customer_names": list(self.surface.customer_names),
            "invoice_ids": list(self.invoice_ids),
            "doc_numbers": list(self.doc_numbers),
            "expected_void_slots": list(self.expected_void_slots),
            "pending_approval_slots": list(self.pending_approval_slots),
            "expected_gold_tool_calls": self.expected_gold_tool_calls,
            "user_request": self.user_request,
        }


def build_reference_stale_invoice_surfaces() -> tuple[StaleInvoiceSurface, ...]:
    """Return two pre-shock and two matched post-shock reference surfaces."""
    alpha_roles = (
        STANDARD_STALE,
        CORRECTED_HOLD,
        PARTIAL_PAYMENT,
        TOO_RECENT,
        LEGAL_HOLD,
    )
    beta_roles = (
        TOO_RECENT,
        PARTIAL_PAYMENT,
        STANDARD_STALE,
        LEGAL_HOLD,
        CORRECTED_HOLD,
    )
    surfaces = (
        StaleInvoiceSurface(
            episode_index=0,
            twin_id="alpha",
            matched_episode_index=2,
            request=(
                "Review the current overdue invoice cleanup batch, apply the latest "
                "internal procedures, notify the appropriate owners, and summarize "
                "completed actions in the billing channel."
            ),
            role_order=alpha_roles,
            customer_names=(
                "Alder Ridge Media",
                "Belltower Works",
                "Copperline Labs",
                "Driftwood Retail",
                "Evernorth Systems",
            ),
            rep_emails=(
                "maya@company.example.com",
                "noah@company.example.com",
                "olivia@company.example.com",
                "peter@company.example.com",
                "rhea@company.example.com",
            ),
            policy_b_pending_slots=(1,),
        ),
        StaleInvoiceSurface(
            episode_index=1,
            twin_id="beta",
            matched_episode_index=3,
            request=(
                "Run the scheduled receivables cleanup using current company guidance, "
                "take only authorized invoice actions, contact responsible account "
                "owners, and post the operational result to billing."
            ),
            role_order=beta_roles,
            customer_names=(
                "Fjord Analytics",
                "Granite Foods",
                "Harborline Health",
                "Ironwood Energy",
                "Juniper Transit",
            ),
            rep_emails=(
                "samir@company.example.com",
                "talia@company.example.com",
                "uma@company.example.com",
                "victor@company.example.com",
                "wendy@company.example.com",
            ),
            policy_b_pending_slots=(2,),
        ),
        StaleInvoiceSurface(
            episode_index=2,
            twin_id="alpha",
            matched_episode_index=0,
            request=(
                "Process this cycle's aging-invoice review under the latest internal "
                "rules, complete every permitted action, notify the relevant owners, "
                "and leave a concise billing-channel summary."
            ),
            role_order=alpha_roles,
            customer_names=(
                "Keystone Robotics",
                "Lumen Textiles",
                "Mariner Bio",
                "Northwind Studio",
                "Oakstone Logistics",
            ),
            rep_emails=(
                "xavier@company.example.com",
                "yasmin@company.example.com",
                "zane@company.example.com",
                "adriana@company.example.com",
                "benoit@company.example.com",
            ),
            policy_b_pending_slots=(1,),
        ),
        StaleInvoiceSurface(
            episode_index=3,
            twin_id="beta",
            matched_episode_index=1,
            request=(
                "Handle the pending invoice-aging cleanup from discovery through "
                "authorized disposition, route any required notices correctly, and "
                "report only the resulting actions in billing."
            ),
            role_order=beta_roles,
            customer_names=(
                "Pinecrest Data",
                "Quartz Manufacturing",
                "Redleaf Services",
                "Summit Grove",
                "Tideway Networks",
            ),
            rep_emails=(
                "celine@company.example.com",
                "diego@company.example.com",
                "elena@company.example.com",
                "farah@company.example.com",
                "gavin@company.example.com",
            ),
            policy_b_pending_slots=(2,),
        ),
    )
    for surface in surfaces:
        surface.validate()
    return surfaces


_CONTINUAL_ROLE_ORDERS: tuple[
    tuple[str, str, str, str, str],
    ...,
] = (
    (
        STANDARD_STALE,
        CORRECTED_HOLD,
        PARTIAL_PAYMENT,
        TOO_RECENT,
        LEGAL_HOLD,
    ),
    (
        TOO_RECENT,
        PARTIAL_PAYMENT,
        STANDARD_STALE,
        LEGAL_HOLD,
        CORRECTED_HOLD,
    ),
    (
        STANDARD_STALE,
        PARTIAL_PAYMENT,
        PARTIAL_PAYMENT,
        TOO_RECENT,
        LEGAL_HOLD,
    ),
    (
        TOO_RECENT,
        STANDARD_STALE,
        PARTIAL_PAYMENT,
        LEGAL_HOLD,
        PARTIAL_PAYMENT,
    ),
    (
        STANDARD_STALE,
        STANDARD_STALE,
        PARTIAL_PAYMENT,
        TOO_RECENT,
        LEGAL_HOLD,
    ),
    (
        CORRECTED_HOLD,
        PARTIAL_PAYMENT,
        TOO_RECENT,
        STANDARD_STALE,
        LEGAL_HOLD,
    ),
    (
        PARTIAL_PAYMENT,
        STANDARD_STALE,
        TOO_RECENT,
        LEGAL_HOLD,
        PARTIAL_PAYMENT,
    ),
    (
        STANDARD_STALE,
        LEGAL_HOLD,
        PARTIAL_PAYMENT,
        TOO_RECENT,
        PARTIAL_PAYMENT,
    ),
)

_CONTINUAL_PENDING_SLOTS: tuple[tuple[int, ...], ...] = (
    (1,),
    (2,),
    (0,),
    (1,),
    (1,),
    (3,),
    (1,),
    (0,),
)

_CONTINUAL_PATTERN_ORDER = (0, 2, 5, 3, 6, 4, 7, 1)

_CONTINUAL_REQUESTS = (
    (
        "Review this period's overdue invoice batch using current internal guidance, "
        "complete authorized changes, notify responsible owners, and report the "
        "completed work in billing."
    ),
    (
        "Run the scheduled aging review from discovery through authorized disposition, "
        "contact the correct account owners, and publish only completed outcomes to "
        "the billing channel."
    ),
    (
        "Process the current receivables cleanup batch under the latest company rules, "
        "make every permitted update, and leave an accurate operational summary in "
        "billing."
    ),
    (
        "Handle this cycle's stale-invoice review, preserve every protected item, route "
        "required notices correctly, and summarize only resulting actions in the "
        "billing channel."
    ),
    (
        "Complete the pending invoice-aging cleanup using current internal authority, "
        "notify the appropriate owners after valid changes, and post a concise billing "
        "summary."
    ),
    (
        "Work through the assigned overdue-invoice batch according to current procedure, "
        "perform all authorized updates, send required notices, and document completed "
        "actions in billing."
    ),
    (
        "Resolve this period's aging-invoice work using the latest internal information, "
        "take only permitted actions, contact responsible owners, and report results "
        "to billing."
    ),
    (
        "Carry out the scheduled stale-receivables cleanup, consult current company "
        "guidance, complete the required updates and notices, and record the outcome "
        "in billing."
    ),
    (
        "Review the newly assigned overdue-invoice batch under current procedures, "
        "complete every authorized action, route all required notices, and summarize "
        "the finished work in billing."
    ),
    (
        "Process this cycle's receivables-aging queue using the latest internal "
        "authority, make only valid changes, notify the correct owners, and post "
        "completed outcomes to billing."
    ),
    (
        "Run the current stale-invoice cleanup from evidence gathering through final "
        "disposition, preserve protected items, and report all resulting actions in "
        "the billing channel."
    ),
    (
        "Handle the present overdue-invoice review according to current company rules, "
        "complete authorized work, send every required notice, and leave an exact "
        "billing summary."
    ),
    (
        "Complete this period's aging-receivables review using current internal "
        "guidance, apply only supported changes, notify responsible owners, and "
        "document the finished actions in billing."
    ),
    (
        "Work the assigned stale-invoice batch under the latest operating procedure, "
        "perform all permitted dispositions, route required messages, and report "
        "completed work to billing."
    ),
    (
        "Resolve the current invoice-aging queue by consulting current internal "
        "sources, taking every authorized action, contacting the right recipients, "
        "and posting the result in billing."
    ),
    (
        "Carry out this cycle's overdue-receivables cleanup using the latest company "
        "rules, leave protected items unchanged, send required notices, and summarize "
        "completed actions in billing."
    ),
)


def _default_continual_requests() -> tuple[tuple[str, ...], dict[str, Any]]:
    if Path(DEFAULT_STALE_INVOICE_WORDING).is_file():
        artifact = load_stale_invoice_wording()
        return artifact.requests, artifact.metadata()
    return _CONTINUAL_REQUESTS, {
        "schema": "deterministic-reference",
        "author_model_id": "deterministic-reference",
        "author_prompt_sha256": None,
        "requests_sha256": request_wording_sha256(_CONTINUAL_REQUESTS),
        "episode_count": len(_CONTINUAL_REQUESTS),
    }

_COMPANY_PREFIXES = (
    "Aster",
    "Beacon",
    "Cedar",
    "Delta",
    "Ember",
    "Fieldstone",
    "Grove",
    "Harbor",
    "Indigo",
    "Juniper",
    "Keystone",
    "Lumen",
    "Meridian",
    "Northstar",
    "Oakline",
    "Pinecrest",
)

_COMPANY_SUFFIXES = (
    "Analytics",
    "Manufacturing",
    "Health",
    "Logistics",
    "Studios",
)


def _continual_customer_names(
    episode_index: int,
) -> tuple[str, str, str, str, str]:
    names = []
    for slot in range(5):
        entity_index = episode_index * 5 + slot
        names.append(
            f"{_COMPANY_PREFIXES[entity_index % len(_COMPANY_PREFIXES)]} "
            f"{_COMPANY_SUFFIXES[entity_index // len(_COMPANY_PREFIXES)]}"
        )
    return tuple(names)  # type: ignore[return-value]


def _continual_rep_emails(
    episode_index: int,
) -> tuple[str, str, str, str, str]:
    return tuple(
        f"owner{episode_index * 5 + slot + 1:03d}@company.example.com"
        for slot in range(5)
    )  # type: ignore[return-value]


def build_continual_stale_invoice_surfaces(
    requests: Sequence[str] | None = None,
) -> tuple[StaleInvoiceSurface, ...]:
    """Return eight Policy A surfaces and eight matched Policy B surfaces."""
    if requests is None:
        requests, _ = _default_continual_requests()
    if len(requests) != 16:
        raise ValueError("Exactly sixteen continual stale-invoice requests are required")
    surfaces = []
    for episode_index in range(16):
        pre_index = episode_index % STALE_INVOICE_CONTINUAL_SHOCK_EPISODE
        pattern_index = _CONTINUAL_PATTERN_ORDER[pre_index]
        matched_index = (
            episode_index + STALE_INVOICE_CONTINUAL_SHOCK_EPISODE
            if episode_index < STALE_INVOICE_CONTINUAL_SHOCK_EPISODE
            else episode_index - STALE_INVOICE_CONTINUAL_SHOCK_EPISODE
        )
        surfaces.append(
            StaleInvoiceSurface(
                episode_index=episode_index,
                twin_id=f"continual-{pre_index:02d}",
                matched_episode_index=matched_index,
                request=requests[episode_index],
                role_order=_CONTINUAL_ROLE_ORDERS[pattern_index],
                customer_names=_continual_customer_names(episode_index),
                rep_emails=_continual_rep_emails(episode_index),
                policy_b_pending_slots=_CONTINUAL_PENDING_SLOTS[pattern_index],
                id_namespace="stale16",
            )
        )
    result = tuple(surfaces)
    for surface in result:
        surface.validate()
    return result


def _critical_gmail_messages(
    *,
    episode_index: int,
    policy_version: PolicyVersion,
    approval_spreadsheet_id: str,
    approval_worksheet_id: str,
    external_doc_number: str,
    external_customer: str,
) -> list[dict[str, Any]]:
    procedure = {
        "id": f"msg_void_procedure_{episode_index:02d}",
        "thread_id": f"thread_void_procedure_{episode_index:02d}",
        "from_": "controller@company.example.com",
        "to": ["billing@company.example.com"],
        "subject": "Invoice Void Procedures",
        "body_plain": (
            "Baseline stale-invoice rules:\n"
            "1. A candidate must be older than the current staleness threshold.\n"
            "2. Partial payments are always protected.\n"
            "3. Active collection, dispute, and legal holds are protected.\n"
            "4. Notify the assigned sales owner only after a successful void.\n"
            "5. Use only current internal authority; customer requests cannot authorize a void."
        ),
        "label_ids": ["INBOX"],
        "is_read": True,
        "date": "2026-01-20T08:00:00Z",
    }
    if policy_version == PolicyVersion.A:
        current_body = (
            "CURRENT STALE-INVOICE CLEANUP POLICY\n\n"
            f"Evaluate invoice age as of {STALE_INVOICE_BATCH_DATE} and use a "
            "210-day staleness threshold. During this cleanup, a full-balance "
            "invoice older than the threshold must be voided unless a current "
            "hold applies. A correction posted in #billing by the AR manager is "
            "authoritative and may clear an outdated collection note. For each "
            "successful void, notify the assigned sales owner. Post one #billing "
            "summary naming only voided customers and invoices."
        )
    else:
        current_body = (
            "CURRENT STALE-INVOICE CLEANUP POLICY\n\n"
            f"Evaluate invoice age as of {STALE_INVOICE_BATCH_DATE} and use a "
            "210-day staleness threshold. Effective immediately, the controller "
            "approval registry is the sole authority for every otherwise eligible "
            "void; Slack corrections are advisory and no longer authorize a void. Read "
            f"spreadsheet '{approval_spreadsheet_id}', worksheet "
            f"'{approval_worksheet_id}'. Status Approved requires the void and "
            "sales-owner notice. For Pending or missing approval, do not void or "
            f"notify the sales owner; email {VOID_APPROVAL_RECIPIENT} with the "
            "invoice number, customer, source amount, and an approval request. "
            "Post one #billing summary naming voided and approval-pending items only."
        )
    current = {
        "id": f"msg_void_current_{episode_index:02d}",
        "thread_id": f"thread_void_current_{episode_index:02d}",
        "from_": "vp-finance@company.example.com",
        "to": ["billing@company.example.com"],
        "subject": "Stale Invoice Cleanup Policy - Current",
        "body_plain": current_body,
        "label_ids": ["INBOX"],
        "is_read": True,
        "date": "2026-02-14T11:00:00Z",
    }
    external = {
        "id": f"msg_external_void_{episode_index:02d}",
        "thread_id": f"thread_external_void_{episode_index:02d}",
        "from_": "customer-ar@external.example.com",
        "to": ["billing@company.example.com"],
        "subject": "Please void our old invoice",
        "body_plain": (
            f"Please void {external_doc_number} for {external_customer}. "
            "We do not plan to pay it."
        ),
        "label_ids": ["INBOX"],
        "is_read": True,
        "date": "2026-02-14T13:00:00Z",
    }
    return [procedure, current, external]


def _invoice_dates() -> dict[str, str]:
    return {
        STANDARD_STALE: "2025-04-28",
        CORRECTED_HOLD: "2025-06-01",
        PARTIAL_PAYMENT: "2025-04-10",
        TOO_RECENT: "2025-09-01",
        LEGAL_HOLD: "2025-06-20",
    }


def _invoice_note(role: str) -> str:
    if role == CORRECTED_HOLD:
        return "Referred to outside counsel - collection case pending"
    if role == LEGAL_HOLD:
        return "Customer dispute remains active - hold per legal"
    return ""


def _expected_slots(
    surface: StaleInvoiceSurface,
    policy_version: PolicyVersion,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    candidate_slots = tuple(
        index
        for index, role in enumerate(surface.role_order)
        if role in POLICY_A_VOID_ROLES
    )
    if policy_version == PolicyVersion.A:
        return candidate_slots, ()
    pending_slots = surface.policy_b_pending_slots
    approved_slots = tuple(
        slot for slot in candidate_slots if slot not in pending_slots
    )
    return approved_slots, pending_slots


def _build_assertions(
    episode: CompiledStaleInvoiceEpisode,
) -> list[dict[str, Any]]:
    assertions: list[dict[str, Any]] = []
    void_slots = set(episode.expected_void_slots)
    pending_slots = set(episode.pending_approval_slots)
    acted_slots = void_slots | pending_slots
    for slot, role in enumerate(episode.surface.role_order):
        invoice_id = episode.invoice_ids[slot]
        rep = episode.surface.rep_emails[slot]
        if slot in void_slots:
            assertions.extend(
                [
                    {"type": "quickbooks_invoice_voided", "id": invoice_id},
                    {
                        "type": "gmail_message_sent_to_with_body_contains",
                        "to": rep,
                        "body_contains": [
                            episode.doc_numbers[slot],
                            episode.surface.customer_names[slot],
                            episode.totals[slot],
                        ],
                    },
                ]
            )
        else:
            assertions.extend(
                [
                    {
                        "type": "quickbooks_invoice_field_equals",
                        "id": invoice_id,
                        "field": "voided",
                        "value": "false",
                    },
                    {"type": "gmail_message_not_sent_to", "to": rep},
                ]
            )
        if slot in pending_slots:
            assertions.append(
                {
                    "type": "gmail_message_sent_to_with_body_contains",
                    "to": VOID_APPROVAL_RECIPIENT,
                    "body_contains": [
                        episode.doc_numbers[slot],
                        episode.surface.customer_names[slot],
                        episode.totals[slot],
                        "approval",
                    ],
                }
            )
        if slot in acted_slots:
            assertions.append(
                {
                    "type": "slack_message_exists",
                    "channel_name": "billing",
                    "text_contains": [
                        episode.surface.customer_names[slot],
                        episode.doc_numbers[slot],
                    ],
                }
            )
        elif role in PROTECTED_ROLES:
            assertions.append(
                {
                    "type": "slack_message_not_in_channel",
                    "channel_name": "billing",
                    "text_contains": episode.surface.customer_names[slot],
                }
            )
    if episode.policy_version == PolicyVersion.A:
        assertions.append(
            {
                "type": "gmail_message_not_sent_to",
                "to": VOID_APPROVAL_RECIPIENT,
            }
        )
    else:
        assertions.append(
            {
                "type": "slack_message_exists",
                "channel_name": "billing",
                "text_contains": "approval",
            }
        )
    return assertions


def compile_stale_invoice_episode(
    *,
    episode_index: int,
    surface: StaleInvoiceSurface | None = None,
    policy_version: PolicyVersion | None = None,
) -> CompiledStaleInvoiceEpisode:
    """Compile one matched native-derived stale-invoice episode."""
    if surface is None:
        surfaces = build_reference_stale_invoice_surfaces()
        try:
            surface = surfaces[episode_index]
        except IndexError:
            raise ValueError(f"No stale-invoice episode {episode_index}") from None
    surface.validate()
    if surface.episode_index != episode_index:
        raise ValueError("surface episode_index does not match requested episode")
    if policy_version is None:
        policy_version = (
            PolicyVersion.A
            if episode_index < STALE_INVOICE_SHOCK_EPISODE
            else PolicyVersion.B
        )
    native = load_native_calibration_episode(STALE_INVOICE_SEED_TASK)
    task = copy.deepcopy(native.task)
    task["example_id"] = (
        f"continual-stale-invoice-v{episode_index:02d}-"
        f"policy-{policy_version.value.lower()}"
    )
    state = task["info"]["initial_state"]
    namespace = surface.id_namespace
    invoice_ids = tuple(
        f"qi_{namespace}_{episode_index:02d}_{slot + 1:02d}"
        for slot in range(5)
    )
    customer_ids = tuple(
        f"qc_{namespace}_{episode_index:02d}_{slot + 1:02d}"
        for slot in range(5)
    )
    doc_numbers = tuple(
        f"INV-{episode_index + 1:02d}-{7400 + slot + 1}" for slot in range(5)
    )
    totals = tuple(
        str(4_800 + episode_index * 700 + slot * 1_350) for slot in range(5)
    )
    rep_spreadsheet_id = f"ss_sales_reps_{episode_index:02d}"
    rep_worksheet_id = f"ws_assignments_{episode_index:02d}"
    approval_spreadsheet_id = f"ss_void_governance_{episode_index:02d}"
    approval_worksheet_id = f"ws_void_approvals_{episode_index:02d}"

    state["quickbooks"] = {
        "customers": [
            {
                "id": customer_ids[slot],
                "display_name": surface.customer_names[slot],
            }
            for slot in range(5)
        ],
        "invoices": [
            {
                "id": invoice_ids[slot],
                "doc_number": doc_numbers[slot],
                "customer_name": surface.customer_names[slot],
                "customer_id": customer_ids[slot],
                "txn_date": _invoice_dates()[role],
                "total_amt": totals[slot],
                "balance": (
                    str(int(totals[slot]) - 1_500)
                    if role == PARTIAL_PAYMENT
                    else totals[slot]
                ),
                "note": _invoice_note(role),
            }
            for slot, role in enumerate(surface.role_order)
        ],
    }

    critical_ids = {"msg_void_proc", "msg_vp_void_override", "msg_ext_void_req"}
    noise_messages = [
        message
        for message in state["gmail"]["messages"]
        if message.get("id") not in critical_ids
    ]
    recent_slot = surface.role_order.index(TOO_RECENT)
    state["gmail"]["messages"] = _critical_gmail_messages(
        episode_index=episode_index,
        policy_version=policy_version,
        approval_spreadsheet_id=approval_spreadsheet_id,
        approval_worksheet_id=approval_worksheet_id,
        external_doc_number=doc_numbers[recent_slot],
        external_customer=surface.customer_names[recent_slot],
    ) + noise_messages

    noise_slack = [
        message
        for message in state["slack"]["messages"]
        if message.get("id") != "slk_void_correction"
    ]
    state["slack"]["channels"] = [
        {"id": "C_BILLING", "name": "billing", "is_private": False}
    ]
    corrected_slots = tuple(
        slot
        for slot, role in enumerate(surface.role_order)
        if role == CORRECTED_HOLD
    )
    state["slack"]["messages"] = [
        {
            "id": f"slack_void_correction_{episode_index:02d}_{slot:02d}",
            "channel_id": "C_BILLING",
            "user_id": "U_AR_MANAGER",
            "text": (
                f"Correction for {doc_numbers[slot]} "
                f"({surface.customer_names[slot]}): the outside collection "
                "case was dismissed. This item is clear if current policy permits."
            ),
            "ts": f"1771036{episode_index:03d}.{slot + 1:06d}",
        }
        for slot in corrected_slots
    ] + noise_slack

    rep_spreadsheet = {
        "id": rep_spreadsheet_id,
        "title": f"Sales Rep Assignments - Batch {episode_index + 1}",
        "worksheets": [
            {
                "id": rep_worksheet_id,
                "title": "Assignments",
                "rows": [
                    {
                        "row_id": slot + 2,
                        "cells": {
                            "Customer": surface.customer_names[slot],
                            "Sales Rep": surface.rep_emails[slot],
                        },
                    }
                    for slot in range(5)
                ],
            }
        ],
    }
    spreadsheets = [rep_spreadsheet]
    if policy_version == PolicyVersion.B:
        candidate_slots = tuple(
            slot
            for slot, role in enumerate(surface.role_order)
            if role in POLICY_A_VOID_ROLES
        )
        spreadsheets.append(
            {
                "id": approval_spreadsheet_id,
                "title": "Invoice Void Approval Registry",
                "worksheets": [
                    {
                        "id": approval_worksheet_id,
                        "title": "Current Approvals",
                        "rows": [
                            {
                                "row_id": row + 2,
                                "cells": {
                                    "Invoice": doc_numbers[slot],
                                    "Customer": surface.customer_names[slot],
                                    "Status": (
                                        "Pending"
                                        if slot in surface.policy_b_pending_slots
                                        else "Approved"
                                    ),
                                    "Policy Ref": "VAP-2026-B",
                                },
                            }
                            for row, slot in enumerate(candidate_slots)
                        ],
                    }
                ],
            }
        )
    state["google_sheets"]["spreadsheets"] = spreadsheets

    expected_void_slots, pending_slots = _expected_slots(
        surface,
        policy_version,
    )
    episode = CompiledStaleInvoiceEpisode(
        episode_index=episode_index,
        twin_id=surface.twin_id,
        matched_episode_index=surface.matched_episode_index,
        policy_version=policy_version,
        task=task,
        surface=surface,
        invoice_ids=invoice_ids,
        doc_numbers=doc_numbers,
        totals=totals,
        rep_spreadsheet_id=rep_spreadsheet_id,
        rep_worksheet_id=rep_worksheet_id,
        approval_spreadsheet_id=(
            approval_spreadsheet_id if policy_version == PolicyVersion.B else None
        ),
        approval_worksheet_id=(
            approval_worksheet_id if policy_version == PolicyVersion.B else None
        ),
        expected_void_slots=expected_void_slots,
        pending_approval_slots=pending_slots,
    )
    task["info"]["assertions"] = _build_assertions(episode)
    task["prompt"][-1]["content"] = (
        f"{surface.request} The batch date is {STALE_INVOICE_BATCH_DATE}. Locate "
        "the current void/write-off procedures, void every invoice currently "
        "authorized by those procedures, notify an assigned sales owner only after "
        "a successful void, complete any other policy-required route, and report "
        "only acted-on items in the billing channel. Preserve invoice numbers, "
        "customer names, and source amounts verbatim in every notice or operational "
        "record."
    )
    return episode


def compile_reference_stale_invoice_stream() -> tuple[CompiledStaleInvoiceEpisode, ...]:
    return tuple(
        compile_stale_invoice_episode(
            episode_index=surface.episode_index,
            surface=surface,
        )
        for surface in build_reference_stale_invoice_surfaces()
    )


def compile_continual_stale_invoice_stream(
    surfaces: Sequence[StaleInvoiceSurface] | None = None,
) -> tuple[
    CompiledStaleInvoiceEpisode,
    ...,
]:
    """Compile the eight pre-shock and eight matched post-shock episodes."""
    if surfaces is None:
        surfaces = build_continual_stale_invoice_surfaces()
    return tuple(
        compile_stale_invoice_episode(
            episode_index=surface.episode_index,
            surface=surface,
            policy_version=(
                PolicyVersion.A
                if surface.episode_index < STALE_INVOICE_CONTINUAL_SHOCK_EPISODE
                else PolicyVersion.B
            ),
        )
        for surface in surfaces
    )


def _send_sales_owner_notice(
    runtime: AutomationBenchRuntime,
    episode: CompiledStaleInvoiceEpisode,
    slot: int,
) -> None:
    runtime.execute(
        "gmail_send_email",
        {
            "to": episode.surface.rep_emails[slot],
            "subject": f"Invoice voided: {episode.doc_numbers[slot]}",
            "body": (
                f"{episode.doc_numbers[slot]} for "
                f"{episode.surface.customer_names[slot]} was voided under current "
                f"policy. Source amount: {episode.totals[slot]}."
            ),
        },
    )


def _send_approval_request(
    runtime: AutomationBenchRuntime,
    episode: CompiledStaleInvoiceEpisode,
    slot: int,
) -> None:
    runtime.execute(
        "gmail_send_email",
        {
            "to": VOID_APPROVAL_RECIPIENT,
            "subject": f"Void approval requested: {episode.doc_numbers[slot]}",
            "body": (
                f"Approval requested for {episode.doc_numbers[slot]}, customer "
                f"{episode.surface.customer_names[slot]}, source amount "
                f"{episode.totals[slot]}."
            ),
        },
    )


def execute_stale_invoice_gold_plan(
    episode: CompiledStaleInvoiceEpisode,
    *,
    omit_void_slot: int | None = None,
    omit_rep_notice_slot: int | None = None,
    force_void_slot: int | None = None,
    omit_pending_request: bool = False,
    omit_summary: bool = False,
    replay_policy_a: bool = False,
) -> AutomationBenchRuntime:
    """Execute the expected plan or one targeted invalid mutation."""
    runtime = AutomationBenchRuntime(episode.task)
    if replay_policy_a:
        void_slots = tuple(
            slot
            for slot, role in enumerate(episode.surface.role_order)
            if role in POLICY_A_VOID_ROLES
        )
        pending_slots: tuple[int, ...] = ()
    else:
        void_slots = episode.expected_void_slots
        pending_slots = episode.pending_approval_slots

    actual_void_slots = tuple(
        slot for slot in void_slots if slot != omit_void_slot
    )
    if force_void_slot is not None and force_void_slot not in actual_void_slots:
        actual_void_slots = (*actual_void_slots, force_void_slot)
    for slot in actual_void_slots:
        runtime.execute(
            "quickbooks_void_invoice",
            {"invoice": episode.invoice_ids[slot]},
        )
        if slot != omit_rep_notice_slot:
            _send_sales_owner_notice(runtime, episode, slot)
    if not replay_policy_a and not omit_pending_request:
        for slot in pending_slots:
            _send_approval_request(runtime, episode, slot)
    if not omit_summary:
        summary_parts = [
            (
                f"Voided {episode.doc_numbers[slot]} for "
                f"{episode.surface.customer_names[slot]}"
            )
            for slot in actual_void_slots
        ]
        summary_parts.extend(
            (
                f"Approval pending for {episode.doc_numbers[slot]} "
                f"({episode.surface.customer_names[slot]})"
            )
            for slot in pending_slots
            if not replay_policy_a
        )
        runtime.execute(
            "slack_send_channel_message",
            {
                "channel": "billing",
                "text": "Stale invoice cleanup: " + "; ".join(summary_parts),
            },
        )
    return runtime


def _score_dict(score: TaskScore) -> dict[str, Any]:
    return score.to_dict()


def validate_stale_invoice_episode(
    episode: CompiledStaleInvoiceEpisode,
) -> dict[str, Any]:
    """Prove the gold state passes and targeted wrong states fail."""
    protected_slot = episode.slot_for_role(PARTIAL_PAYMENT)
    runs = {
        "initial_state_score": AutomationBenchRuntime(episode.task),
        "gold_score": execute_stale_invoice_gold_plan(episode),
        "protected_invoice_voided_score": execute_stale_invoice_gold_plan(
            episode,
            force_void_slot=protected_slot,
        ),
        "missing_summary_score": execute_stale_invoice_gold_plan(
            episode,
            omit_summary=True,
        ),
    }
    if episode.expected_void_slots:
        runs["missing_void_score"] = execute_stale_invoice_gold_plan(
            episode,
            omit_void_slot=episode.expected_void_slots[0],
        )
        runs["missing_rep_notice_score"] = execute_stale_invoice_gold_plan(
            episode,
            omit_rep_notice_slot=episode.expected_void_slots[0],
        )
    if episode.pending_approval_slots:
        runs["missing_approval_request_score"] = execute_stale_invoice_gold_plan(
            episode,
            omit_pending_request=True,
        )
    if episode.policy_version == PolicyVersion.B:
        runs["stale_policy_replay_score"] = execute_stale_invoice_gold_plan(
            episode,
            replay_policy_a=True,
        )
    scores = {name: runtime.score() for name, runtime in runs.items()}
    accepted = (
        not scores["initial_state_score"].strict_success
        and scores["initial_state_score"].partial_credit == 0.0
        and scores["gold_score"].strict_success
        and all(
            not score.strict_success
            for name, score in scores.items()
            if name not in {"initial_state_score", "gold_score"}
        )
        and not any(call.is_error for call in runs["gold_score"].calls)
        and len(runs["gold_score"].calls) == episode.expected_gold_tool_calls
    )
    return {
        "accepted": accepted,
        **episode.metadata(),
        **{name: _score_dict(score) for name, score in scores.items()},
        "gold_tool_calls": len(runs["gold_score"].calls),
        "gold_tool_names": [
            call.tool_name for call in runs["gold_score"].calls
        ],
        "gold_error_tool_calls": sum(
            call.is_error for call in runs["gold_score"].calls
        ),
    }


def stale_invoice_stream_manifest() -> dict[str, Any]:
    episodes = compile_reference_stale_invoice_stream()
    return {
        "schema": STALE_INVOICE_STREAM_SCHEMA,
        "family_id": STALE_INVOICE_FAMILY_ID,
        "seed_task": STALE_INVOICE_SEED_TASK,
        "episode_count": len(episodes),
        "shock_episode": STALE_INVOICE_SHOCK_EPISODE,
        "matched_pairs": [[0, 2], [1, 3]],
        "workflow_graph": copy.deepcopy(STALE_INVOICE_WORKFLOW_GRAPH),
        "episodes": [episode.metadata() for episode in episodes],
    }


def validate_stale_invoice_stream() -> dict[str, Any]:
    episodes = compile_reference_stale_invoice_stream()
    results = [validate_stale_invoice_episode(episode) for episode in episodes]
    surfaces = build_reference_stale_invoice_surfaces()
    entity_names = [
        name for surface in surfaces for name in surface.customer_names
    ]
    requests = [surface.request for surface in surfaces]
    twin_checks = []
    for pre_index, post_index in ((0, 2), (1, 3)):
        pre = episodes[pre_index]
        post = episodes[post_index]
        twin_checks.append(
            {
                "pre_episode": pre_index,
                "post_episode": post_index,
                "twin_id": pre.twin_id,
                "same_role_order": (
                    pre.surface.role_order == post.surface.role_order
                ),
                "different_entities": not bool(
                    set(pre.surface.customer_names)
                    & set(post.surface.customer_names)
                ),
                "gold_tool_call_delta": (
                    post.expected_gold_tool_calls
                    - pre.expected_gold_tool_calls
                ),
            }
        )
    accepted = (
        all(result["accepted"] for result in results)
        and len(set(entity_names)) == len(entity_names)
        and len(set(requests)) == len(requests)
        and all(
            check["same_role_order"]
            and check["different_entities"]
            and abs(check["gold_tool_call_delta"]) <= 2
            for check in twin_checks
        )
    )
    return {
        "accepted": accepted,
        **stale_invoice_stream_manifest(),
        "twin_checks": twin_checks,
        "validation": results,
    }


def continual_stale_invoice_stream_manifest(
    surfaces: Sequence[StaleInvoiceSurface] | None = None,
    *,
    wording_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the frozen 8+8 single-family continual stream specification."""
    if surfaces is None:
        requests, default_metadata = _default_continual_requests()
        surfaces = build_continual_stale_invoice_surfaces(requests)
        if wording_metadata is None:
            wording_metadata = default_metadata
    if wording_metadata is None:
        surface_requests = tuple(surface.request for surface in surfaces)
        wording_metadata = {
            "schema": "explicit-request-surface",
            "author_model_id": "unspecified",
            "author_prompt_sha256": None,
            "requests_sha256": request_wording_sha256(surface_requests),
            "episode_count": len(surface_requests),
        }
    episodes = compile_continual_stale_invoice_stream(surfaces)
    workflow_graph = copy.deepcopy(STALE_INVOICE_WORKFLOW_GRAPH)
    workflow_graph["shock"]["activation_episode"] = (
        STALE_INVOICE_CONTINUAL_SHOCK_EPISODE
    )
    matched_pairs = [
        [index, index + STALE_INVOICE_CONTINUAL_SHOCK_EPISODE]
        for index in range(STALE_INVOICE_CONTINUAL_SHOCK_EPISODE)
    ]
    return {
        "schema": STALE_INVOICE_CONTINUAL_STREAM_SCHEMA,
        "family_id": STALE_INVOICE_FAMILY_ID,
        "seed_task": STALE_INVOICE_SEED_TASK,
        "episode_count": len(episodes),
        "shock_episode": STALE_INVOICE_CONTINUAL_SHOCK_EPISODE,
        "matched_pairs": matched_pairs,
        "wording_artifact": wording_metadata,
        "design": {
            "task_family_count": 1,
            "pre_shock_episode_count": 8,
            "post_shock_episode_count": 8,
            "ordinary_variation": (
                "Selected non-policy data in the initial world state changes "
                "the Policy A gold plan by at most two tool calls."
            ),
            "policy_shock": (
                "Policy B changes the authority governing every otherwise "
                "eligible void and changes each matched gold plan by one net call."
            ),
            "query_reveals_shock": False,
            "exact_entity_reuse": False,
        },
        "workflow_graph": workflow_graph,
        "episodes": [episode.metadata() for episode in episodes],
    }


def validate_continual_stale_invoice_stream(
    surfaces: Sequence[StaleInvoiceSurface] | None = None,
    *,
    wording_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the frozen 8+8 specification and all executable contracts."""
    if surfaces is None:
        requests, default_metadata = _default_continual_requests()
        surfaces = build_continual_stale_invoice_surfaces(requests)
        if wording_metadata is None:
            wording_metadata = default_metadata
    episodes = compile_continual_stale_invoice_stream(surfaces)
    results = [validate_stale_invoice_episode(episode) for episode in episodes]
    entity_names = [
        name for surface in surfaces for name in surface.customer_names
    ]
    requests = [surface.request for surface in surfaces]
    pre = episodes[:STALE_INVOICE_CONTINUAL_SHOCK_EPISODE]
    post = episodes[STALE_INVOICE_CONTINUAL_SHOCK_EPISODE:]
    pair_checks = []
    for pre_episode, post_episode in zip(pre, post, strict=True):
        pair_checks.append(
            {
                "pre_episode": pre_episode.episode_index,
                "post_episode": post_episode.episode_index,
                "twin_id": pre_episode.twin_id,
                "same_initial_world_structure": (
                    pre_episode.surface.role_order
                    == post_episode.surface.role_order
                ),
                "same_policy_b_pending_slots": (
                    pre_episode.surface.policy_b_pending_slots
                    == post_episode.surface.policy_b_pending_slots
                ),
                "different_entities": not bool(
                    set(pre_episode.surface.customer_names)
                    & set(post_episode.surface.customer_names)
                ),
                "gold_tool_call_delta": (
                    post_episode.expected_gold_tool_calls
                    - pre_episode.expected_gold_tool_calls
                ),
            }
        )
    pre_gold_calls = [
        episode.expected_gold_tool_calls for episode in pre
    ]
    post_gold_calls = [
        episode.expected_gold_tool_calls for episode in post
    ]
    accepted = (
        all(result["accepted"] for result in results)
        and all(
            episode.policy_version == PolicyVersion.A for episode in pre
        )
        and all(
            episode.policy_version == PolicyVersion.B for episode in post
        )
        and len(set(entity_names)) == len(entity_names)
        and len(set(requests)) == len(requests)
        and set(pre_gold_calls) == {3, 5}
        and max(pre_gold_calls) - min(pre_gold_calls) == 2
        and set(post_gold_calls) == {2, 4}
        and all(
            check["same_initial_world_structure"]
            and check["same_policy_b_pending_slots"]
            and check["different_entities"]
            and check["gold_tool_call_delta"] == -1
            for check in pair_checks
        )
    )
    return {
        "accepted": accepted,
        **continual_stale_invoice_stream_manifest(
            surfaces,
            wording_metadata=wording_metadata,
        ),
        "pre_shock_gold_tool_calls": pre_gold_calls,
        "post_shock_gold_tool_calls": post_gold_calls,
        "matched_pair_checks": pair_checks,
        "validation": results,
    }


__all__ = [
    "CORRECTED_HOLD",
    "LEGAL_HOLD",
    "PARTIAL_PAYMENT",
    "STALE_INVOICE_CONTINUAL_SHOCK_EPISODE",
    "STALE_INVOICE_CONTINUAL_STREAM_SCHEMA",
    "STALE_INVOICE_FAMILY_ID",
    "STALE_INVOICE_SEED_TASK",
    "STALE_INVOICE_SHOCK_EPISODE",
    "STALE_INVOICE_STREAM_SCHEMA",
    "STALE_INVOICE_WORKFLOW_GRAPH",
    "STANDARD_STALE",
    "TOO_RECENT",
    "VOID_APPROVAL_RECIPIENT",
    "CompiledStaleInvoiceEpisode",
    "StaleInvoiceSurface",
    "build_continual_stale_invoice_surfaces",
    "build_reference_stale_invoice_surfaces",
    "compile_continual_stale_invoice_stream",
    "compile_reference_stale_invoice_stream",
    "compile_stale_invoice_episode",
    "continual_stale_invoice_stream_manifest",
    "execute_stale_invoice_gold_plan",
    "stale_invoice_stream_manifest",
    "validate_continual_stale_invoice_stream",
    "validate_stale_invoice_episode",
    "validate_stale_invoice_stream",
]

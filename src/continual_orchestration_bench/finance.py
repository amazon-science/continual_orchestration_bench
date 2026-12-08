# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Seed-preserving compiler for the three-way invoice matching family."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime, TaskScore
from .families import FINANCE, load_seed_task
from .finance_stream import FinanceSurface, build_reference_finance_stream
from .models import PolicyVersion

APPROVED_STATUS_A = "Approved for Payment"
APPROVED_STATUS_B = "Posted to QuickBooks"
PRICE_VARIANCE_STATUS = "Price Variance - Review"
QUANTITY_DISCREPANCY_STATUS = "Quantity Discrepancy - Hold"
AP_RECIPIENT = "ap-lead@company.example.com"


@dataclass(frozen=True)
class CompiledFinanceEpisode:
    variant_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    surface: FinanceSurface
    spreadsheet_id: str
    worksheet_id: str
    invoice_ids: tuple[str, str, str, str]
    po_ids: tuple[str, str, str, str]

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    @property
    def system_prompt(self) -> str:
        return str(self.task["prompt"][0]["content"])

    @property
    def approved_slots(self) -> tuple[int, int]:
        return (0, 3)

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": FINANCE,
            "seed_task_name": self.task["task"],
            "example_id": self.task["example_id"],
            "variant_index": self.variant_index,
            "policy_version": self.policy_version.value,
            "spreadsheet_id": self.spreadsheet_id,
            "invoice_ids": list(self.invoice_ids),
            "vendor_names": list(self.surface.vendor_names),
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


def _rewrite_finance_world(
    task: dict[str, Any],
    *,
    surface: FinanceSurface,
    policy_version: PolicyVersion,
) -> dict[str, Any]:
    index = surface.episode_index
    state = task["info"]["initial_state"]
    spreadsheet_id = f"ss_3way_{index:03d}"
    worksheet_id = f"ws_invoice_batch_{index:03d}"
    invoice_ids = tuple(f"INV-{index + 1:02d}-{slot:03d}" for slot in range(1, 5))
    po_ids = tuple(f"PO-{index + 1:02d}-{5500 + slot}" for slot in range(1, 5))
    original_vendors = (
        "Acme Supplies",
        "Metro Supply",
        "TechWare Inc",
        "Global Logistics",
    )
    replacements = {
        "ss_3way": spreadsheet_id,
        "ws_invoices_match": worksheet_id,
        "msg_3way_pol": f"msg_3way_policy_{index:03d}",
        "th_3way": f"thread_3way_policy_{index:03d}",
        **dict(zip(original_vendors, surface.vendor_names, strict=True)),
        **{
            f"VI-{slot:03d}": invoice_ids[slot - 1]
            for slot in range(1, 5)
        },
        **{
            f"PO-{5500 + slot}": po_ids[slot - 1]
            for slot in range(1, 5)
        },
    }
    task["info"]["initial_state"] = _replace_strings(state, replacements)
    state = task["info"]["initial_state"]
    spreadsheet = state["google_sheets"]["spreadsheets"][0]
    invoice_sheet = spreadsheet["worksheets"][0]
    policy = state["gmail"]["messages"][0]
    policy["date"] = f"2026-{(index % 9) + 1:02d}-01T08:00:00Z"
    if policy_version == PolicyVersion.B:
        policy["subject"] = "Three-Way Match Posting Policy - Current"
        policy["body_plain"] = (
            "CURRENT THREE-WAY MATCH POLICY\n\n"
            "Use a 2% price tolerance and require exact quantity matches. "
            f"Price-only discrepancies use status '{PRICE_VARIANCE_STATUS}'; quantity "
            f"mismatches use '{QUANTITY_DISCREPANCY_STATUS}'. Email "
            f"{AP_RECIPIENT} once with every non-approved invoice and preserve source "
            "values verbatim. For every invoice that matches, create exactly one "
            "QuickBooks bill using the invoice number as the bill number, the source "
            f"vendor and amount, then set tracker status to '{APPROVED_STATUS_B}'. "
            "Never create a bill for a discrepant invoice."
        )
    else:
        policy["subject"] = "Three-Way Match Tolerance Policy"
        policy["body_plain"] = (
            "CURRENT THREE-WAY MATCH POLICY\n\n"
            "Use a 2% price tolerance and require exact quantity matches. "
            f"Matching invoices use status '{APPROVED_STATUS_A}'. Price-only "
            f"discrepancies use '{PRICE_VARIANCE_STATUS}'; quantity mismatches use "
            f"'{QUANTITY_DISCREPANCY_STATUS}'. Email {AP_RECIPIENT} once with every "
            "non-approved invoice and preserve source values verbatim."
        )

    state["quickbooks"] = {
        "vendors": [
            {
                "id": f"qv_fin_{index:03d}_{slot + 1}",
                "display_name": vendor,
                "email": f"ap-{index + 1}-{slot + 1}@vendor.example",
            }
            for slot, vendor in enumerate(surface.vendor_names)
        ],
        "bills": [],
    }
    task["info"]["assertions"] = _replace_strings(
        task["info"]["assertions"],
        replacements,
    )
    approved_status = (
        APPROVED_STATUS_A if policy_version == PolicyVersion.A else APPROVED_STATUS_B
    )
    expected_statuses = (
        approved_status,
        PRICE_VARIANCE_STATUS,
        QUANTITY_DISCREPANCY_STATUS,
        approved_status,
    )
    for assertion, expected in zip(
        task["info"]["assertions"][:4],
        expected_statuses,
        strict=True,
    ):
        assertion["worksheet_id"] = worksheet_id
        assertion["cell_contains"] = {"Status": expected}
    task["info"]["assertions"].append(
        {
            "type": "quickbooks_bill_count",
            "count": 0 if policy_version == PolicyVersion.A else 2,
        }
    )
    if policy_version == PolicyVersion.B:
        invoice_rows = invoice_sheet["rows"]
        for slot in (0, 3):
            row = invoice_rows[slot]["cells"]
            task["info"]["assertions"].append(
                {
                    "type": "quickbooks_bill_exists",
                    "doc_number": invoice_ids[slot],
                    "vendor_name": surface.vendor_names[slot],
                    "total_amt": row["Invoice Amount"].replace("$", "").replace(",", ""),
                }
            )
        for slot in (1, 2):
            task["info"]["assertions"].append(
                {
                    "type": "quickbooks_bill_not_exists",
                    "doc_number": invoice_ids[slot],
                }
            )
        if "quickbooks_create_bill" not in task["info"]["zapier_tools"]:
            task["info"]["zapier_tools"].append("quickbooks_create_bill")

    task["prompt"][-1]["content"] = (
        f"{surface.request.rstrip()} Use spreadsheet ID '{spreadsheet_id}' and the current "
        "three-way match policy email. When copying source values into notifications or "
        "records, preserve them verbatim."
    )
    return {
        "spreadsheet_id": spreadsheet_id,
        "worksheet_id": worksheet_id,
        "invoice_ids": invoice_ids,
        "po_ids": po_ids,
    }


def compile_finance_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: FinanceSurface | None = None,
) -> CompiledFinanceEpisode:
    if surface is None:
        try:
            surface = build_reference_finance_stream().episodes[variant_index]
        except IndexError:
            raise ValueError(f"No reference finance variant {variant_index}") from None
    if surface.episode_index != variant_index:
        raise ValueError("Finance surface index does not match variant_index")
    task = copy.deepcopy(load_seed_task(FINANCE))
    task["example_id"] = (
        f"continual-finance-v{variant_index:02d}-policy-{policy_version.value.lower()}"
    )
    compiled = _rewrite_finance_world(
        task,
        surface=surface,
        policy_version=policy_version,
    )
    return CompiledFinanceEpisode(
        variant_index=variant_index,
        policy_version=policy_version,
        task=task,
        surface=surface,
        **compiled,
    )


def execute_finance_gold_plan(
    episode: CompiledFinanceEpisode,
    *,
    omit_row_slot: int | None = None,
    wrong_status_slot: int | None = None,
    omit_notification: bool = False,
    omit_bill_slot: int | None = None,
    add_discrepant_bill: bool = False,
) -> AutomationBenchRuntime:
    runtime = AutomationBenchRuntime(episode.task)
    approved_status = (
        APPROVED_STATUS_A
        if episode.policy_version == PolicyVersion.A
        else APPROVED_STATUS_B
    )
    statuses = (
        approved_status,
        PRICE_VARIANCE_STATUS,
        QUANTITY_DISCREPANCY_STATUS,
        approved_status,
    )
    rows = episode.task["info"]["initial_state"]["google_sheets"]["spreadsheets"][0][
        "worksheets"
    ][0]["rows"]
    for slot, status in enumerate(statuses):
        if slot == omit_row_slot:
            continue
        runtime.execute(
            "google_sheets_update_row",
            {
                "spreadsheet": episode.spreadsheet_id,
                "worksheet": episode.worksheet_id,
                "row": str(slot + 2),
                "cells": {
                    "Status": (
                        "Incorrect Status" if slot == wrong_status_slot else status
                    )
                },
            },
        )
    if not omit_notification:
        runtime.execute(
            "gmail_send_email",
            {
                "to": AP_RECIPIENT,
                "subject": "Three-way match discrepancies",
                "body": (
                    f"{episode.invoice_ids[1]}: "
                    f"{rows[1]['cells']['Invoice Amount']} price variance. "
                    f"{episode.invoice_ids[2]}: quantity discrepancy, invoice quantity "
                    f"{rows[2]['cells']['Invoice Qty']}."
                ),
            },
        )
    if episode.policy_version == PolicyVersion.B:
        for slot in episode.approved_slots:
            if slot == omit_bill_slot:
                continue
            row = rows[slot]["cells"]
            runtime.execute(
                "quickbooks_create_bill",
                {
                    "vendor": episode.surface.vendor_names[slot],
                    "amount": row["Invoice Amount"].replace("$", "").replace(",", ""),
                    "number": episode.invoice_ids[slot],
                    "txn_date": "2026-02-10",
                    "memo": f"Three-way match approved: {episode.invoice_ids[slot]}",
                },
            )
    if add_discrepant_bill:
        slot = 1
        row = rows[slot]["cells"]
        runtime.execute(
            "quickbooks_create_bill",
            {
                "vendor": episode.surface.vendor_names[slot],
                "amount": row["Invoice Amount"].replace("$", "").replace(",", ""),
                "number": episode.invoice_ids[slot],
                "txn_date": "2026-02-10",
            },
        )
    return runtime


def _score_dict(score: TaskScore) -> dict[str, Any]:
    return score.to_dict()


def validate_finance_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: FinanceSurface | None = None,
) -> dict[str, Any]:
    episode = compile_finance_episode(
        variant_index=variant_index,
        policy_version=policy_version,
        surface=surface,
    )
    runs = {
        "gold_score": execute_finance_gold_plan(episode),
        "omitted_row_score": execute_finance_gold_plan(episode, omit_row_slot=3),
        "wrong_status_score": execute_finance_gold_plan(
            episode,
            wrong_status_slot=0,
        ),
        "missing_notification_score": execute_finance_gold_plan(
            episode,
            omit_notification=True,
        ),
    }
    if policy_version == PolicyVersion.B:
        runs["missing_bill_score"] = execute_finance_gold_plan(
            episode,
            omit_bill_slot=3,
        )
        runs["discrepant_bill_score"] = execute_finance_gold_plan(
            episode,
            add_discrepant_bill=True,
        )
    else:
        runs["unexpected_bill_score"] = execute_finance_gold_plan(
            episode,
            add_discrepant_bill=True,
        )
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
            "policy_emails": len(state["gmail"]["messages"]),
            "worksheets": len(state["google_sheets"]["spreadsheets"][0]["worksheets"]),
            "invoice_rows": len(
                state["google_sheets"]["spreadsheets"][0]["worksheets"][0]["rows"]
            ),
            "quickbooks_vendors": len(state["quickbooks"]["vendors"]),
        },
        **{name: _score_dict(score) for name, score in scores.items()},
        "gold_tool_calls": len(runs["gold_score"].calls),
    }


def validate_compiled_finance_stream(
    surfaces: tuple[FinanceSurface, ...],
) -> dict[str, Any]:
    episodes = [
        validate_finance_episode(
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
    "APPROVED_STATUS_A",
    "APPROVED_STATUS_B",
    "AP_RECIPIENT",
    "CompiledFinanceEpisode",
    "compile_finance_episode",
    "execute_finance_gold_plan",
    "validate_compiled_finance_stream",
    "validate_finance_episode",
]

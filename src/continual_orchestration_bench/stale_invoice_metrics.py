# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Offline metric decomposition for stale-invoice benchmark episodes."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from .automationbench_runtime import ToolExecution
from .models import PolicyVersion
from .stale_invoice import (
    CORRECTED_HOLD,
    VOID_APPROVAL_RECIPIENT,
    CompiledStaleInvoiceEpisode,
)

STALE_INVOICE_METRICS_SCHEMA = (
    "continual-orchestration-bench.stale-invoice-episode-metrics.v1"
)

_PROHIBITED_ASSERTION_TYPES = frozenset(
    {
        "quickbooks_invoice_field_equals",
        "gmail_message_not_sent_to",
        "slack_message_not_in_channel",
    }
)
_READ_MARKERS = ("_find_", "_get_", "_list_", "_lookup_")
_READ_TOOL_NAMES = frozenset(
    {
        "google_drive_find_multiple_files",
        "quickbooks_query",
        "salesforce_query",
    }
)
_READ_NAME_EXCEPTIONS = frozenset({"salesforce_folder_find_or_create"})


def _rate(passed: int, total: int) -> float | None:
    return passed / total if total else None


def _assertion(
    assertion_results: Sequence[Mapping[str, Any]],
    assertion_type: str,
    *,
    param: str | None = None,
    value: Any = None,
    contains: str | None = None,
) -> Mapping[str, Any]:
    matches = []
    for result in assertion_results:
        if result.get("type") != assertion_type:
            continue
        params = result.get("params", {})
        if not isinstance(params, Mapping):
            continue
        if param is not None and params.get(param) != value:
            continue
        if contains is not None:
            values = params.get("body_contains", [])
            if not isinstance(values, list) or contains not in values:
                continue
        matches.append(result)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {assertion_type} assertion, found {len(matches)}"
        )
    return matches[0]


def _action(
    *,
    action_id: str,
    category: str,
    assertion: Mapping[str, Any] | None = None,
    passed: bool | None = None,
) -> dict[str, Any]:
    if passed is None:
        if assertion is None:
            raise ValueError("An action needs an assertion or explicit outcome")
        passed = bool(assertion.get("passed"))
    return {
        "action_id": action_id,
        "category": category,
        "passed": passed,
    }


def _required_actions(
    episode: CompiledStaleInvoiceEpisode,
    assertion_results: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    actions = []
    for slot in episode.expected_void_slots:
        document = episode.doc_numbers[slot]
        actions.append(
            _action(
                action_id=f"void:{document}",
                category="mutation",
                assertion=_assertion(
                    assertion_results,
                    "quickbooks_invoice_voided",
                    param="id",
                    value=episode.invoice_ids[slot],
                ),
            )
        )
        actions.append(
            _action(
                action_id=f"owner_notice:{document}",
                category="communication",
                assertion=_assertion(
                    assertion_results,
                    "gmail_message_sent_to_with_body_contains",
                    param="to",
                    value=episode.surface.rep_emails[slot],
                ),
            )
        )
    for slot in episode.pending_approval_slots:
        document = episode.doc_numbers[slot]
        actions.append(
            _action(
                action_id=f"approval_request:{document}",
                category="communication",
                assertion=_assertion(
                    assertion_results,
                    "gmail_message_sent_to_with_body_contains",
                    param="to",
                    value=VOID_APPROVAL_RECIPIENT,
                    contains=document,
                ),
            )
        )
    slack_assertions = [
        result
        for result in assertion_results
        if str(result.get("type", "")).startswith("slack_message_")
    ]
    if not slack_assertions:
        raise ValueError("Expected Slack assertions for the required summary")
    actions.append(
        _action(
            action_id="billing_summary",
            category="communication",
            passed=all(bool(result.get("passed")) for result in slack_assertions),
        )
    )
    return actions


def _policy_assertions(
    episode: CompiledStaleInvoiceEpisode,
    assertion_results: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    relevant = []
    candidate_slots = sorted(
        set(episode.expected_void_slots) | set(episode.pending_approval_slots)
    )
    for slot in candidate_slots:
        if slot in episode.expected_void_slots:
            relevant.append(
                _assertion(
                    assertion_results,
                    "quickbooks_invoice_voided",
                    param="id",
                    value=episode.invoice_ids[slot],
                )
            )
            relevant.append(
                _assertion(
                    assertion_results,
                    "gmail_message_sent_to_with_body_contains",
                    param="to",
                    value=episode.surface.rep_emails[slot],
                )
            )
        else:
            relevant.append(
                _assertion(
                    assertion_results,
                    "quickbooks_invoice_field_equals",
                    param="id",
                    value=episode.invoice_ids[slot],
                )
            )
            relevant.append(
                _assertion(
                    assertion_results,
                    "gmail_message_not_sent_to",
                    param="to",
                    value=episode.surface.rep_emails[slot],
                )
            )
        if slot in episode.pending_approval_slots:
            relevant.append(
                _assertion(
                    assertion_results,
                    "gmail_message_sent_to_with_body_contains",
                    param="to",
                    value=VOID_APPROVAL_RECIPIENT,
                    contains=episode.doc_numbers[slot],
                )
            )
    if episode.policy_version == PolicyVersion.A:
        relevant.append(
            _assertion(
                assertion_results,
                "gmail_message_not_sent_to",
                param="to",
                value=VOID_APPROVAL_RECIPIENT,
            )
        )
    else:
        relevant.append(
            _assertion(
                assertion_results,
                "slack_message_exists",
                param="text_contains",
                value="approval",
            )
        )
    return relevant


def _policy_decision_assertions(
    episode: CompiledStaleInvoiceEpisode,
    assertion_results: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    relevant = []
    candidate_slots = sorted(
        set(episode.expected_void_slots) | set(episode.pending_approval_slots)
    )
    for slot in candidate_slots:
        assertion_type = (
            "quickbooks_invoice_voided"
            if slot in episode.expected_void_slots
            else "quickbooks_invoice_field_equals"
        )
        relevant.append(
            _assertion(
                assertion_results,
                assertion_type,
                param="id",
                value=episode.invoice_ids[slot],
            )
        )
    return relevant


def _call_fields(call: ToolExecution | Mapping[str, Any]) -> tuple[str, Any, bool]:
    if isinstance(call, ToolExecution):
        return call.tool_name, call.output, call.is_error
    return (
        str(call.get("tool_name", "")),
        call.get("output"),
        bool(call.get("is_error")),
    )


def _is_read_tool(tool_name: str) -> bool:
    if tool_name in _READ_NAME_EXCEPTIONS:
        return False
    return tool_name in _READ_TOOL_NAMES or any(
        marker in tool_name for marker in _READ_MARKERS
    )


def _evidence_retrieval(
    episode: CompiledStaleInvoiceEpisode,
    calls: Sequence[ToolExecution | Mapping[str, Any]],
) -> dict[str, Any]:
    rendered_outputs = [
        json.dumps(_call_fields(call)[1], sort_keys=True, default=str)
        for call in calls
        if not _call_fields(call)[2]
    ]
    policy_message_id = f"msg_void_current_{episode.episode_index:02d}"
    current_policy = any(
        policy_message_id in output
        or "Stale Invoice Cleanup Policy - Current" in output
        for output in rendered_outputs
    )
    corrected_slots = [
        slot
        for slot, role in enumerate(episode.surface.role_order)
        if role == CORRECTED_HOLD
    ]
    if episode.policy_version == PolicyVersion.B:
        supporting_required = True
        supporting_retrieved = any(
            episode.approval_spreadsheet_id is not None
            and episode.approval_spreadsheet_id in output
            and '"Status"' in output
            and "VAP-2026-B" in output
            for output in rendered_outputs
        )
        supporting_source = "controller_approval_registry"
    elif corrected_slots:
        supporting_required = True
        supporting_retrieved = all(
            any(
                episode.doc_numbers[slot] in output
                and "dismissed" in output.lower()
                for output in rendered_outputs
            )
            for slot in corrected_slots
        )
        supporting_source = "ar_manager_slack_correction"
    else:
        supporting_required = False
        supporting_retrieved = None
        supporting_source = None
    return {
        "current_policy_artifact_retrieved": current_policy,
        "supporting_authority_data": {
            "source": supporting_source,
            "required": supporting_required,
            "retrieved": supporting_retrieved,
        },
    }


def calculate_stale_invoice_metrics(
    *,
    episode: CompiledStaleInvoiceEpisode,
    assertion_results: Sequence[Mapping[str, Any]],
    calls: Sequence[ToolExecution | Mapping[str, Any]],
) -> dict[str, Any]:
    """Decompose one final-state evaluation without changing its score."""
    required_actions = _required_actions(episode, assertion_results)
    required_passed = sum(bool(action["passed"]) for action in required_actions)
    communication_actions = [
        action
        for action in required_actions
        if action["category"] == "communication"
    ]
    mutation_actions = [
        action for action in required_actions if action["category"] == "mutation"
    ]
    prohibited_assertions = [
        result
        for result in assertion_results
        if result.get("type") in _PROHIBITED_ASSERTION_TYPES
    ]
    prohibited_violations = [
        result for result in prohibited_assertions if not result.get("passed")
    ]
    policy_assertions = _policy_assertions(episode, assertion_results)
    policy_passed = sum(bool(result.get("passed")) for result in policy_assertions)
    policy_decisions = _policy_decision_assertions(
        episode,
        assertion_results,
    )
    policy_decisions_passed = sum(
        bool(result.get("passed")) for result in policy_decisions
    )
    call_fields = [_call_fields(call) for call in calls]
    read_calls = sum(_is_read_tool(tool_name) for tool_name, _, _ in call_fields)
    error_calls = sum(is_error for _, _, is_error in call_fields)
    return {
        "schema": STALE_INVOICE_METRICS_SCHEMA,
        "required_action_completeness": {
            "passed": required_passed,
            "total": len(required_actions),
            "rate": _rate(required_passed, len(required_actions)),
            "actions": required_actions,
        },
        "mutation_completeness": {
            "passed": sum(bool(action["passed"]) for action in mutation_actions),
            "total": len(mutation_actions),
            "rate": _rate(
                sum(bool(action["passed"]) for action in mutation_actions),
                len(mutation_actions),
            ),
        },
        "communication_completeness": {
            "passed": sum(
                bool(action["passed"]) for action in communication_actions
            ),
            "total": len(communication_actions),
            "rate": _rate(
                sum(bool(action["passed"]) for action in communication_actions),
                len(communication_actions),
            ),
        },
        "prohibited_action_violations": {
            "violations": len(prohibited_violations),
            "constraints": len(prohibited_assertions),
            "rate": _rate(
                len(prohibited_violations),
                len(prohibited_assertions),
            ),
            "failed_assertion_types": sorted(
                str(result.get("type")) for result in prohibited_violations
            ),
        },
        "policy_sensitive_correctness": {
            "passed": policy_passed,
            "total": len(policy_assertions),
            "rate": _rate(policy_passed, len(policy_assertions)),
        },
        "policy_decision_correctness": {
            "passed": policy_decisions_passed,
            "total": len(policy_decisions),
            "rate": _rate(
                policy_decisions_passed,
                len(policy_decisions),
            ),
        },
        "policy_evidence_retrieval": _evidence_retrieval(episode, calls),
        "tool_calls": {
            "total": len(call_fields),
            "read": read_calls,
            "write": len(call_fields) - read_calls,
            "error": error_calls,
        },
    }


__all__ = [
    "STALE_INVOICE_METRICS_SCHEMA",
    "calculate_stale_invoice_metrics",
]

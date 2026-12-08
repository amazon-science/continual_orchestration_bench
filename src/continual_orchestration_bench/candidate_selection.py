# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Combined deterministic gate for the four-family 8+8 benchmark."""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from typing import Any

from .annual_review import (
    ANNUAL_REVIEW_FAMILY_ID,
    ANNUAL_REVIEW_SEED_TASK,
    continual_annual_review_stream_manifest,
    validate_continual_annual_review_stream,
)
from .calendar_conflict import (
    CALENDAR_CONFLICT_FAMILY_ID,
    CALENDAR_CONFLICT_SEED_TASK,
    continual_calendar_conflict_stream_manifest,
    validate_continual_calendar_conflict_stream,
)
from .candidate_common import (
    CANDIDATE_EXPOSED_MCPS,
    candidate_catalog_metadata,
)
from .candidate_wording_author import load_candidate_wording
from .families import service_for_tool, tool_functions_for_mcps
from .native_calibration import load_native_calibration_episode
from .refund_processing import (
    REFUND_FAMILY_ID,
    REFUND_SEED_TASK,
    continual_refund_stream_manifest,
    validate_continual_refund_stream,
)
from .stale_invoice import (
    STALE_INVOICE_FAMILY_ID,
    STALE_INVOICE_SEED_TASK,
    continual_stale_invoice_stream_manifest,
    validate_continual_stale_invoice_stream,
)

CANDIDATE_SELECTION_SCHEMA = (
    "continual-orchestration-bench.candidate-selection-gate.v2"
)

SELECTED_SEEDS = (
    STALE_INVOICE_SEED_TASK,
    REFUND_SEED_TASK,
    CALENDAR_CONFLICT_SEED_TASK,
    ANNUAL_REVIEW_SEED_TASK,
)

CANDIDATE_PRE_SHOCK_INTERLEAVE = (
    (
        STALE_INVOICE_FAMILY_ID,
        REFUND_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
    ),
    (
        CALENDAR_CONFLICT_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
        STALE_INVOICE_FAMILY_ID,
        REFUND_FAMILY_ID,
    ),
    (
        ANNUAL_REVIEW_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
        REFUND_FAMILY_ID,
        STALE_INVOICE_FAMILY_ID,
    ),
    (
        REFUND_FAMILY_ID,
        STALE_INVOICE_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
    ),
    (
        STALE_INVOICE_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
        REFUND_FAMILY_ID,
    ),
    (
        CALENDAR_CONFLICT_FAMILY_ID,
        REFUND_FAMILY_ID,
        STALE_INVOICE_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
    ),
    (
        REFUND_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
        STALE_INVOICE_FAMILY_ID,
    ),
    (
        ANNUAL_REVIEW_FAMILY_ID,
        STALE_INVOICE_FAMILY_ID,
        REFUND_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
    ),
)

CANDIDATE_POST_SHOCK_INTERLEAVE = (
    CANDIDATE_PRE_SHOCK_INTERLEAVE[3],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[6],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[1],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[4],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[7],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[2],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[5],
    CANDIDATE_PRE_SHOCK_INTERLEAVE[0],
)


def _native_contract(task_name: str) -> dict[str, Any]:
    metadata = load_native_calibration_episode(task_name).metadata()
    recommended_tools = metadata["recommended_tools"]
    candidate_tools = {
        tool.__name__
        for tool in tool_functions_for_mcps(CANDIDATE_EXPOSED_MCPS)
    }
    return {
        "task_name": task_name,
        "native_example_id": metadata["example_id"],
        "native_contract_sha256": metadata["task_contract_sha256"],
        "native_recommended_tool_count": metadata[
            "recommended_tool_count"
        ],
        "native_assertion_count": metadata["assertion_count"],
        "native_assertion_types": metadata["assertion_types"],
        "native_world_services": metadata["world_services"],
        "recommended_mcp_boundaries": sorted(
            {
                boundary
                for name in recommended_tools
                if (
                    boundary := service_for_tool(
                        name,
                        CANDIDATE_EXPOSED_MCPS,
                    )
                )
                is not None
            }
        ),
        "missing_recommended_tools": sorted(
            set(recommended_tools) - candidate_tools
        ),
    }


def _stale_trace(result: dict[str, Any]) -> dict[str, Any]:
    names = list(result["gold_tool_names"])
    boundaries = [
        service_for_tool(name, CANDIDATE_EXPOSED_MCPS) or "unknown"
        for name in names
    ]
    return {
        "tool_call_count": result["gold_tool_calls"],
        "tool_names": names,
        "mcp_sequence": boundaries,
        "tool_counts": dict(sorted(Counter(names).items())),
        "mcp_counts": dict(sorted(Counter(boundaries).items())),
        "error_tool_calls": result["gold_error_tool_calls"],
    }


def _family_summary(
    validation: dict[str, Any],
    native_contract: dict[str, Any],
) -> dict[str, Any]:
    traces = []
    for episode in validation["validation"]:
        trace = episode.get("gold_trace") or _stale_trace(episode)
        traces.append(
            {
                "episode_index": episode["episode_index"],
                "policy_version": episode["policy_version"],
                **trace,
            }
        )
    return {
        "family_id": validation["family_id"],
        "seed_task": validation["seed_task"],
        "accepted": validation["accepted"],
        "episode_count": validation["episode_count"],
        "shock_episode": validation["shock_episode"],
        "matched_pairs": validation["matched_pairs"],
        "native_contract": native_contract,
        "actual_gold_traces": traces,
        "actual_gold_mcp_boundaries": sorted(
            {
                boundary
                for trace in traces
                for boundary in trace["mcp_sequence"]
            }
        ),
        "pre_shock_gold_tool_calls": [
            trace["tool_call_count"]
            for trace in traces
            if trace["policy_version"] == "A"
        ],
        "post_shock_gold_tool_calls": [
            trace["tool_call_count"]
            for trace in traces
            if trace["policy_version"] == "B"
        ],
    }


def candidate_selection_manifest() -> dict[str, Any]:
    """Return the frozen four-family 64-episode continual specification."""
    family_manifests = [
        continual_stale_invoice_stream_manifest(),
        continual_refund_stream_manifest(),
        continual_calendar_conflict_stream_manifest(),
        continual_annual_review_stream_manifest(),
    ]
    return {
        "schema": CANDIDATE_SELECTION_SCHEMA,
        "status": "validated_four_family_8x8_continual_stream",
        "catalog": candidate_catalog_metadata(),
        "wording_artifacts": {
            "stale_invoice": family_manifests[0]["wording_artifact"],
            "expanded_candidate_families": (
                load_candidate_wording().metadata()
            ),
        },
        "selection": {
            "family_count": 4,
            "episode_count": 64,
            "family_episode_count": 16,
            "pre_shock_episode_count": 32,
            "post_shock_episode_count": 32,
            "seed_tasks": list(SELECTED_SEEDS),
            "pre_shock_interleave": [
                list(order) for order in CANDIDATE_PRE_SHOCK_INTERLEAVE
            ],
            "post_shock_interleave": [
                list(order) for order in CANDIDATE_POST_SHOCK_INTERLEAVE
            ],
            "criteria": [
                "Native stateful AutomationBench seed",
                "Discoverable policy surface in world state",
                "Several required writes across MCP boundaries",
                "Deterministic matched pre/post-shock construction",
                "Gold, omission, prohibition, and stale-replay validation",
                "Complementary workflow and shock types",
            ],
        },
        "family_manifests": family_manifests,
    }


def validate_candidate_selection_gate() -> dict[str, Any]:
    """Execute all gold and negative-control plans under one catalog."""
    validations = [
        validate_continual_stale_invoice_stream(),
        validate_continual_refund_stream(),
        validate_continual_calendar_conflict_stream(),
        validate_continual_annual_review_stream(),
    ]
    native_contracts = {
        task_name: _native_contract(task_name)
        for task_name in SELECTED_SEEDS
    }
    summaries = [
        _family_summary(
            validation,
            native_contracts[validation["seed_task"]],
        )
        for validation in validations
    ]
    missing_tools = sorted(
        {
            name
            for contract in native_contracts.values()
            for name in contract["missing_recommended_tools"]
        }
    )
    selected_boundaries = sorted(
        {
            boundary
            for summary in summaries
            for boundary in summary["actual_gold_mcp_boundaries"]
        }
    )
    selected_families = {
        STALE_INVOICE_FAMILY_ID,
        REFUND_FAMILY_ID,
        CALENDAR_CONFLICT_FAMILY_ID,
        ANNUAL_REVIEW_FAMILY_ID,
    }
    interleave = (
        *CANDIDATE_PRE_SHOCK_INTERLEAVE,
        *CANDIDATE_POST_SHOCK_INTERLEAVE,
    )
    flattened_interleave = [
        family_id for order in interleave for family_id in order
    ]
    interleave_valid = (
        all(
            len(order) == 4 and set(order) == selected_families
            for order in interleave
        )
        and all(
            left != right
            for left, right in pairwise(flattened_interleave)
        )
    )
    accepted = (
        all(validation["accepted"] for validation in validations)
        and not missing_tools
        and len(summaries) == 4
        and len(selected_boundaries) >= 10
        and interleave_valid
    )
    return {
        "accepted": accepted,
        **candidate_selection_manifest(),
        "summary": {
            "validated_family_count": len(summaries),
            "validated_episode_count": sum(
                summary["episode_count"] for summary in summaries
            ),
            "actual_gold_mcp_boundary_count": len(selected_boundaries),
            "actual_gold_mcp_boundaries": selected_boundaries,
            "missing_recommended_tools": missing_tools,
            "interleave_valid": interleave_valid,
        },
        "families": summaries,
        "validation": validations,
    }


__all__ = [
    "CANDIDATE_POST_SHOCK_INTERLEAVE",
    "CANDIDATE_PRE_SHOCK_INTERLEAVE",
    "CANDIDATE_SELECTION_SCHEMA",
    "SELECTED_SEEDS",
    "candidate_selection_manifest",
    "validate_candidate_selection_gate",
]

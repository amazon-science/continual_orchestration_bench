# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Canonical eight-family, 128-episode continual benchmark."""

from __future__ import annotations

import random
from collections import Counter
from itertools import pairwise
from typing import Any

from .annual_review import (
    ANNUAL_REVIEW_FAMILY_ID,
    compile_continual_annual_review_stream,
)
from .bedrock_agent import tool_catalog_metadata
from .calendar_conflict import (
    CALENDAR_CONFLICT_FAMILY_ID,
    compile_continual_calendar_conflict_stream,
)
from .candidate_selection import (
    candidate_selection_manifest,
    validate_candidate_selection_gate,
)
from .derived_shock_continual import (
    EVENT_FAMILY_ID,
    GDPR_FAMILY_ID,
    compile_all_derived_ab_families,
    derived_ab_continual_manifest,
    validate_derived_ab_continual_gate,
)
from .families import tool_functions_for_mcps
from .harder_native_continual import (
    compile_all_harder_native_continual_families,
    harder_native_continual_manifest,
    validate_harder_native_continual_gate,
)
from .harder_native_pilot import CHURN_FAMILY_ID, CSAT_FAMILY_ID
from .native_calibration import HARD_NATIVE_SCREENING_MCPS
from .refund_processing import (
    REFUND_FAMILY_ID,
    compile_continual_refund_stream,
)
from .stale_invoice import (
    STALE_INVOICE_FAMILY_ID,
    compile_continual_stale_invoice_stream,
)

UNIFIED_CONTINUAL_SCHEMA = (
    "continual-orchestration-bench.unified-eight-family-8x8.v5"
)
UNIFIED_CONTINUAL_SCHEDULE_SEED = 902_2026

UNIFIED_FAMILY_ORDER = (
    STALE_INVOICE_FAMILY_ID,
    REFUND_FAMILY_ID,
    CALENDAR_CONFLICT_FAMILY_ID,
    ANNUAL_REVIEW_FAMILY_ID,
    CSAT_FAMILY_ID,
    CHURN_FAMILY_ID,
    EVENT_FAMILY_ID,
    GDPR_FAMILY_ID,
)


def compile_all_unified_continual_families() -> dict[
    str,
    tuple[Any, ...],
]:
    """Compile all eight families under the same eight-A/eight-B contract."""
    harder = compile_all_harder_native_continual_families()
    derived = compile_all_derived_ab_families()
    return {
        STALE_INVOICE_FAMILY_ID: (
            compile_continual_stale_invoice_stream()
        ),
        REFUND_FAMILY_ID: compile_continual_refund_stream(),
        CALENDAR_CONFLICT_FAMILY_ID: (
            compile_continual_calendar_conflict_stream()
        ),
        ANNUAL_REVIEW_FAMILY_ID: (
            compile_continual_annual_review_stream()
        ),
        CSAT_FAMILY_ID: harder[CSAT_FAMILY_ID],
        CHURN_FAMILY_ID: harder[CHURN_FAMILY_ID],
        EVENT_FAMILY_ID: derived[EVENT_FAMILY_ID],
        GDPR_FAMILY_ID: derived[GDPR_FAMILY_ID],
    }


def _schedule() -> list[dict[str, Any]]:
    families = compile_all_unified_continual_families()
    generator = random.Random(UNIFIED_CONTINUAL_SCHEDULE_SEED)
    schedule = []
    previous_family: str | None = None
    for phase_offset in (0, 8):
        for pair_index in range(8):
            family_order = list(UNIFIED_FAMILY_ORDER)
            generator.shuffle(family_order)
            if previous_family == family_order[0]:
                family_order = family_order[1:] + family_order[:1]
            for family_id in family_order:
                episode_index = phase_offset + pair_index
                episode = families[family_id][episode_index]
                schedule.append(
                    {
                        "run_index": len(schedule),
                        "family_id": family_id,
                        "family_episode_index": episode_index,
                        "pair_index": pair_index,
                        "policy_version": episode.policy_version.value,
                    }
                )
            previous_family = family_order[-1]
    return schedule


def unified_continual_manifest() -> dict[str, Any]:
    """Return the canonical eight-family method-comparison manifest."""
    families = compile_all_unified_continual_families()
    return {
        "schema": UNIFIED_CONTINUAL_SCHEMA,
        "status": "canonical_eight_family_128_episode_benchmark",
        "schedule_seed": UNIFIED_CONTINUAL_SCHEDULE_SEED,
        "exposed_mcps": list(HARD_NATIVE_SCREENING_MCPS),
        "tool_catalog": tool_catalog_metadata(
            HARD_NATIVE_SCREENING_MCPS
        ),
        "selection": {
            "family_count": 8,
            "episode_count": 128,
            "episodes_per_family": 16,
            "policy_a_episodes_per_family": 8,
            "policy_b_episodes_per_family": 8,
            "pre_shock_episode_count": 64,
            "post_shock_episode_count": 64,
            "family_ids": list(UNIFIED_FAMILY_ORDER),
        },
        "component_streams": {
            "original_four_family": candidate_selection_manifest()["schema"],
            "harder_native": harder_native_continual_manifest()["schema"],
            "lucy_derived_ab": derived_ab_continual_manifest()["schema"],
        },
        "schedule": _schedule(),
        "families": [
            {
                "family_id": family_id,
                "episode_count": len(families[family_id]),
                "matched_pairs": [
                    [index, index + 8] for index in range(8)
                ],
                "episodes": [
                    episode.metadata()
                    for episode in families[family_id]
                ],
            }
            for family_id in UNIFIED_FAMILY_ORDER
        ],
    }


def _schedule_checks(schedule: list[dict[str, Any]]) -> dict[str, Any]:
    blocks = [
        schedule[start : start + len(UNIFIED_FAMILY_ORDER)]
        for start in range(0, len(schedule), len(UNIFIED_FAMILY_ORDER))
    ]
    family_counts = Counter(
        str(item["family_id"]) for item in schedule
    )
    policy_counts = Counter(
        str(item["policy_version"]) for item in schedule
    )
    flattened = [str(item["family_id"]) for item in schedule]
    return {
        "run_indices_contiguous": [
            int(item["run_index"]) for item in schedule
        ]
        == list(range(128)),
        "every_block_contains_all_families": all(
            len(block) == 8
            and {str(item["family_id"]) for item in block}
            == set(UNIFIED_FAMILY_ORDER)
            for block in blocks
        ),
        "policy_a_then_policy_b": (
            [str(item["policy_version"]) for item in schedule[:64]]
            == ["A"] * 64
            and [str(item["policy_version"]) for item in schedule[64:]]
            == ["B"] * 64
        ),
        "no_adjacent_same_family": all(
            left != right for left, right in pairwise(flattened)
        ),
        "family_counts": dict(sorted(family_counts.items())),
        "policy_counts": dict(sorted(policy_counts.items())),
    }


def validate_unified_continual_gate() -> dict[str, Any]:
    """Validate component workflows plus the unified schedule and catalog."""
    original = validate_candidate_selection_gate()
    harder = validate_harder_native_continual_gate()
    derived = validate_derived_ab_continual_gate()
    manifest = unified_continual_manifest()
    schedule_checks = _schedule_checks(manifest["schedule"])

    families = compile_all_unified_continual_families()
    available_tools = {
        tool.__name__
        for tool in tool_functions_for_mcps(HARD_NATIVE_SCREENING_MCPS)
    }
    required_tools = {
        str(tool_name)
        for episodes in families.values()
        for episode in episodes
        for tool_name in episode.task["info"]["zapier_tools"]
    }
    missing_tools = sorted(required_tools - available_tools)

    original_gold_calls = sum(
        int(trace["tool_call_count"])
        for family in original["families"]
        for trace in family["actual_gold_traces"]
    )
    component_boundaries = sorted(
        {
            *original["summary"]["actual_gold_mcp_boundaries"],
            *harder["summary"]["actual_gold_mcp_boundaries"],
            *derived["summary"]["actual_gold_mcp_boundaries"],
        }
    )
    accepted = (
        original["accepted"]
        and harder["accepted"]
        and derived["accepted"]
        and len(families) == 8
        and all(len(episodes) == 16 for episodes in families.values())
        and all(
            check is True
            for key, check in schedule_checks.items()
            if key
            not in {
                "family_counts",
                "policy_counts",
            }
        )
        and set(schedule_checks["family_counts"].values()) == {16}
        and schedule_checks["policy_counts"] == {"A": 64, "B": 64}
        and not missing_tools
        and manifest["tool_catalog"]["tool_count"] == 226
    )
    return {
        "accepted": accepted,
        **manifest,
        "summary": {
            "validated_family_count": 8,
            "validated_episode_count": 128,
            "pre_shock_episode_count": 64,
            "post_shock_episode_count": 64,
            "matched_pair_count": 64,
            "policy_b_stale_replay_count": (
                32
                + int(
                    harder["summary"]["policy_b_stale_replay_count"]
                )
                + int(
                    derived["summary"]["policy_b_stale_replay_count"]
                )
            ),
            "gold_tool_call_count": (
                original_gold_calls
                + int(harder["summary"]["gold_tool_call_count"])
                + int(derived["summary"]["gold_tool_call_count"])
            ),
            "actual_gold_mcp_boundaries": component_boundaries,
            "missing_required_tools": missing_tools,
        },
        "schedule_checks": schedule_checks,
        "component_gates": {
            "original_four_family": original,
            "harder_native": harder,
            "lucy_derived_ab": derived,
        },
    }


__all__ = [
    "UNIFIED_CONTINUAL_SCHEDULE_SEED",
    "UNIFIED_CONTINUAL_SCHEMA",
    "UNIFIED_FAMILY_ORDER",
    "compile_all_unified_continual_families",
    "unified_continual_manifest",
    "validate_unified_continual_gate",
]

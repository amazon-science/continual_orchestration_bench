# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Aggregate independent four-family continual smoke replicates."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from statistics import mean, stdev
from typing import Any

from .continual_analysis import CONTINUAL_ANALYSIS_SCHEMA
from .models import Arm

CONTINUAL_AGGREGATE_SCHEMA = (
    "continual-orchestration-bench.four-family-aggregate.v1"
)

_T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


def _estimate(values: Sequence[float | int | None]) -> dict[str, Any]:
    observed = [float(value) for value in values if value is not None]
    if not observed:
        return {
            "n": 0,
            "mean": None,
            "sample_stddev": None,
            "ci95_low": None,
            "ci95_high": None,
            "values": [],
        }
    average = mean(observed)
    if len(observed) == 1:
        deviation = None
        low = None
        high = None
    else:
        deviation = stdev(observed)
        critical = _T_975.get(len(observed) - 1, 1.96)
        half_width = critical * deviation / math.sqrt(len(observed))
        low = average - half_width
        high = average + half_width
    return {
        "n": len(observed),
        "mean": average,
        "sample_stddev": deviation,
        "ci95_low": low,
        "ci95_high": high,
        "values": observed,
    }


def _metric(
    analyses: Sequence[Mapping[str, Any]],
    *path: str,
) -> dict[str, Any]:
    values = []
    for analysis in analyses:
        value: Any = analysis
        for key in path:
            value = value[key]
        values.append(value)
    return _estimate(values)


def aggregate_continual_analyses(
    analyses: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Combine independent paired trajectories with uncertainty intervals."""
    if not analyses:
        raise ValueError("At least one continual analysis is required")
    for analysis in analyses:
        if analysis.get("schema") != CONTINUAL_ANALYSIS_SCHEMA:
            raise ValueError("Unsupported continual analysis schema")
    replicate_ids = [int(analysis["replicate_id"]) for analysis in analyses]
    if len(replicate_ids) != len(set(replicate_ids)):
        raise ValueError("Replicate identifiers must be unique")
    for key in (
        "model_id",
        "stream_name",
        "episode_count_per_arm",
        "compiled_contract_sha256",
        "surface_sha256",
    ):
        if len({str(analysis[key]) for analysis in analyses}) != 1:
            raise ValueError(f"Replicates use different {key}")

    family_ids = sorted(
        analyses[0]["arms"][Arm.FLAT_STATELESS.value]["by_family"]
    )
    phase_ids = sorted(
        int(value)
        for value in analyses[0]["arms"][Arm.FLAT_STATELESS.value][
            "by_phase"
        ]
    )
    for analysis in analyses[1:]:
        candidate_phase_ids = sorted(
            int(value)
            for value in analysis["arms"][Arm.FLAT_STATELESS.value][
                "by_phase"
            ]
        )
        if candidate_phase_ids != phase_ids:
            raise ValueError("Replicates use different stream phases")

    representative_trajectory = analyses[0]["arms"][
        Arm.FLAT_STATELESS.value
    ]["trajectory"]
    first_policy_b_phase = {
        family_id: min(
            (
                int(point["phase_index"])
                for point in representative_trajectory
                if point["family_id"] == family_id
                and point["policy_version"] == "B"
            ),
            default=None,
        )
        for family_id in family_ids
    }
    newly_shocked_by_phase = {
        phase_id: next(
            (
                family_id
                for family_id, first_phase in first_policy_b_phase.items()
                if first_phase == phase_id
            ),
            None,
        )
        for phase_id in phase_ids
    }
    arms = {}
    for arm in Arm:
        arms[arm.value] = {
            "strict_success_rate": _metric(
                analyses,
                "arms",
                arm.value,
                "overall",
                "strict_success_rate",
            ),
            "mean_tool_calls": _metric(
                analyses,
                "arms",
                arm.value,
                "overall",
                "mean_tool_calls",
            ),
            "mean_model_invocations": _metric(
                analyses,
                "arms",
                arm.value,
                "overall",
                "mean_model_invocations",
            ),
            "mean_total_tokens": _metric(
                analyses,
                "arms",
                arm.value,
                "overall",
                "mean_total_tokens",
            ),
            "total_error_tool_calls": _metric(
                analyses,
                "arms",
                arm.value,
                "overall",
                "total_error_tool_calls",
            ),
        }

    families = {}
    for family_id in family_ids:
        family_arms = {}
        for arm in Arm:
            prefix = ("arms", arm.value, "by_family", family_id)
            family_arms[arm.value] = {
                "overall_success_rate": _metric(
                    analyses,
                    *prefix,
                    "overall",
                    "strict_success_rate",
                ),
                "overall_mean_tool_calls": _metric(
                    analyses,
                    *prefix,
                    "overall",
                    "mean_tool_calls",
                ),
                "pre_shock_success_rate": _metric(
                    analyses,
                    *prefix,
                    "pre_shock",
                    "strict_success_rate",
                ),
                "post_shock_success_rate": _metric(
                    analyses,
                    *prefix,
                    "post_shock",
                    "strict_success_rate",
                ),
                "learning_success_gain": _metric(
                    analyses,
                    *prefix,
                    "learning",
                    "strict_success_rate_gain",
                ),
                "learning_tool_call_delta": _metric(
                    analyses,
                    *prefix,
                    "learning",
                    "mean_tool_call_delta",
                ),
                "immediate_shock_success_rate": _metric(
                    analyses,
                    *prefix,
                    "shock",
                    "immediate_episode",
                    "strict_success_rate",
                ),
                "immediate_shock_tool_calls": _metric(
                    analyses,
                    *prefix,
                    "shock",
                    "immediate_episode",
                    "mean_tool_calls",
                ),
                "shock_tool_call_delta": _metric(
                    analyses,
                    *prefix,
                    "shock",
                    "tool_call_delta_vs_late_pre_shock",
                ),
                "recovery_occurrence_lag": _metric(
                    analyses,
                    *prefix,
                    "recovery",
                    "occurrence_lag_after_shock",
                ),
            }
        families[family_id] = {
            "arms": family_arms,
            "paired_icl_success_gain": _metric(
                analyses,
                "paired",
                "by_family",
                family_id,
                "icl_strict_success_gain",
            ),
            "paired_icl_tool_call_delta": _metric(
                analyses,
                "paired",
                "by_family",
                family_id,
                "icl_mean_tool_call_delta",
            ),
        }

    return {
        "schema": CONTINUAL_AGGREGATE_SCHEMA,
        "source_schema": CONTINUAL_ANALYSIS_SCHEMA,
        "replicate_count": len(analyses),
        "replicate_ids": sorted(replicate_ids),
        "model_id": analyses[0]["model_id"],
        "stream_name": analyses[0]["stream_name"],
        "episode_count_per_arm_per_replicate": analyses[0][
            "episode_count_per_arm"
        ],
        "compiled_contract_sha256": analyses[0][
            "compiled_contract_sha256"
        ],
        "surface_sha256": analyses[0]["surface_sha256"],
        "arms": arms,
        "paired": {
            "icl_strict_success_gain": _metric(
                analyses,
                "paired",
                "icl_strict_success_gain",
            ),
            "icl_mean_tool_call_delta": _metric(
                analyses,
                "paired",
                "icl_mean_tool_call_delta",
            ),
            "icl_mean_model_invocation_delta": _metric(
                analyses,
                "paired",
                "icl_mean_model_invocation_delta",
            ),
            "icl_mean_total_token_delta": _metric(
                analyses,
                "paired",
                "icl_mean_total_token_delta",
            ),
            "icl_total_error_tool_call_delta": _metric(
                analyses,
                "paired",
                "icl_total_error_tool_call_delta",
            ),
        },
        "families": families,
        "phases": [
            {
                "phase_index": phase_id,
                "newly_shocked_family": newly_shocked_by_phase[phase_id],
                "episode_indices": sorted(
                    int(point["episode_index"])
                    for point in representative_trajectory
                    if int(point["phase_index"]) == phase_id
                ),
                "arms": {
                    arm.value: {
                        "strict_success_rate": _metric(
                            analyses,
                            "arms",
                            arm.value,
                            "by_phase",
                            str(phase_id),
                            "strict_success_rate",
                        ),
                        "mean_tool_calls": _metric(
                            analyses,
                            "arms",
                            arm.value,
                            "by_phase",
                            str(phase_id),
                            "mean_tool_calls",
                        ),
                    }
                    for arm in Arm
                },
            }
            for phase_id in phase_ids
        ],
        "fifo": {
            "eviction_observed_rate": _estimate(
                [
                    int(
                        analysis["arms"][Arm.FLAT_ICL.value]["history"][
                            "eviction_observed"
                        ]
                    )
                    for analysis in analyses
                ]
            ),
            "final_retained_episode_count": _estimate(
                [
                    len(
                        analysis["arms"][Arm.FLAT_ICL.value]["history"][
                            "final_retained_episode_ids"
                        ]
                    )
                    for analysis in analyses
                ]
            ),
            "final_occupancy_rate": _metric(
                analyses,
                "arms",
                Arm.FLAT_ICL.value,
                "history",
                "final_occupancy_rate",
            ),
        },
        "replicates": [
            {
                "replicate_id": int(analysis["replicate_id"]),
                "stateless_success_rate": analysis["arms"][
                    Arm.FLAT_STATELESS.value
                ]["overall"]["strict_success_rate"],
                "icl_success_rate": analysis["arms"][Arm.FLAT_ICL.value][
                    "overall"
                ]["strict_success_rate"],
                "icl_success_gain": analysis["paired"][
                    "icl_strict_success_gain"
                ],
                "icl_tool_call_delta": analysis["paired"][
                    "icl_mean_tool_call_delta"
                ],
                "icl_total_token_delta": analysis["paired"][
                    "icl_mean_total_token_delta"
                ],
                "fifo_eviction_observed": analysis["arms"][
                    Arm.FLAT_ICL.value
                ]["history"]["eviction_observed"],
            }
            for analysis in sorted(
                analyses,
                key=lambda value: int(value["replicate_id"]),
            )
        ],
        "interpretation_limits": [
            (
                "Student-t intervals describe variation across independent "
                "replicate trajectories; with five replicates they remain wide."
            ),
            (
                "Episode outcomes within one trajectory are sequentially "
                "dependent and are not treated as independent samples."
            ),
            (
                "Family shock estimates use one immediate post-shock episode "
                "per replicate."
            ),
            (
                "Tool-call efficiency and token cost are separate: FIFO "
                "history can reduce actions while increasing input tokens."
            ),
        ],
    }


__all__ = [
    "CONTINUAL_AGGREGATE_SCHEMA",
    "aggregate_continual_analyses",
]

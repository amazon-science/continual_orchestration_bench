# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Derived metrics for four-family continual-stream artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from .continual_runner import CONTINUAL_RESULT_SCHEMA
from .models import Arm

CONTINUAL_ANALYSIS_SCHEMA = "continual-orchestration-bench.four-family-analysis.v1"


def _episode_index(episode: Mapping[str, Any]) -> int:
    return int(episode["stream_episode"]["episode_index"])


def _family_id(episode: Mapping[str, Any]) -> str:
    return str(episode["stream_episode"]["family_id"])


def _phase_index(episode: Mapping[str, Any]) -> int:
    return int(episode["stream_episode"]["phase_index"])


def _success(episode: Mapping[str, Any]) -> bool:
    return bool(episode["score"]["strict_success"])


def _tool_calls(episode: Mapping[str, Any]) -> int:
    return int(episode["execution"]["tool_calls"])


def _total_tokens(episode: Mapping[str, Any]) -> int:
    metrics = episode["execution"]["metrics"]
    return int(metrics["input_tokens"]) + int(metrics["output_tokens"])


def _ordered_episodes(
    artifact: Mapping[str, Any],
    arm: Arm,
) -> list[Mapping[str, Any]]:
    episodes = artifact.get("arms", {}).get(arm.value, {}).get("episodes", [])
    if not isinstance(episodes, list):
        raise TypeError(f"{arm.value} episodes must be a list")
    return sorted(episodes, key=_episode_index)


def _window_summary(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not episodes:
        return {
            "episode_indices": [],
            "episode_count": 0,
            "strict_success_rate": None,
            "mean_partial_credit": None,
            "mean_tool_calls": None,
            "mean_model_invocations": None,
            "mean_total_tokens": None,
            "total_error_tool_calls": 0,
        }
    return {
        "episode_indices": [_episode_index(episode) for episode in episodes],
        "episode_count": len(episodes),
        "strict_success_rate": mean(
            int(_success(episode)) for episode in episodes
        ),
        "mean_partial_credit": mean(
            float(episode["score"]["partial_credit"]) for episode in episodes
        ),
        "mean_tool_calls": mean(_tool_calls(episode) for episode in episodes),
        "mean_model_invocations": mean(
            int(episode["execution"]["metrics"]["model_invocations"])
            for episode in episodes
        ),
        "mean_total_tokens": mean(_total_tokens(episode) for episode in episodes),
        "total_error_tool_calls": sum(
            int(episode["execution"]["error_tool_calls"])
            for episode in episodes
        ),
    }


def _trajectory(
    episodes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "episode_index": _episode_index(episode),
            "phase_index": _phase_index(episode),
            "family_id": _family_id(episode),
            "family_variant_index": int(
                episode["stream_episode"]["family_variant_index"]
            ),
            "policy_version": str(
                episode["stream_episode"]["policy_version"]
            ),
            "strict_success": _success(episode),
            "partial_credit": float(episode["score"]["partial_credit"]),
            "tool_calls": _tool_calls(episode),
            "model_invocations": int(
                episode["execution"]["metrics"]["model_invocations"]
            ),
            "error_tool_calls": int(
                episode["execution"]["error_tool_calls"]
            ),
            "input_tokens": int(
                episode["execution"]["metrics"]["input_tokens"]
            ),
            "output_tokens": int(
                episode["execution"]["metrics"]["output_tokens"]
            ),
        }
        for episode in episodes
    ]


def _family_analysis(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    pre = [
        episode
        for episode in episodes
        if episode["stream_episode"]["policy_version"] == "A"
    ]
    post = [
        episode
        for episode in episodes
        if episode["stream_episode"]["policy_version"] == "B"
    ]
    midpoint = max(1, len(pre) // 2)
    early = pre[:midpoint]
    late = pre[midpoint:]
    immediate = post[:1]
    post_after_immediate = post[1:]
    early_summary = _window_summary(early)
    late_summary = _window_summary(late)
    immediate_summary = _window_summary(immediate)
    recovery_occurrence = next(
        (
            occurrence
            for occurrence, episode in enumerate(post)
            if _success(episode)
        ),
        None,
    )
    learning_success_gain = None
    learning_tool_call_delta = None
    if early and late:
        learning_success_gain = (
            late_summary["strict_success_rate"]
            - early_summary["strict_success_rate"]
        )
        learning_tool_call_delta = (
            late_summary["mean_tool_calls"]
            - early_summary["mean_tool_calls"]
        )
    shock_success_delta = None
    shock_tool_call_delta = None
    if immediate and late:
        shock_success_delta = (
            int(_success(immediate[0]))
            - late_summary["strict_success_rate"]
        )
        shock_tool_call_delta = (
            _tool_calls(immediate[0])
            - late_summary["mean_tool_calls"]
        )
    return {
        "overall": _window_summary(episodes),
        "pre_shock": _window_summary(pre),
        "post_shock": _window_summary(post),
        "early_pre_shock": early_summary,
        "late_pre_shock": late_summary,
        "learning": {
            "strict_success_rate_gain": learning_success_gain,
            "mean_tool_call_delta": learning_tool_call_delta,
        },
        "shock": {
            "episode_index": (
                _episode_index(immediate[0]) if immediate else None
            ),
            "immediate_episode": immediate_summary,
            "strict_success_delta_vs_late_pre_shock": shock_success_delta,
            "tool_call_delta_vs_late_pre_shock": shock_tool_call_delta,
        },
        "recovery": {
            "first_successful_post_shock_occurrence": recovery_occurrence,
            "occurrence_lag_after_shock": recovery_occurrence,
            "post_shock_after_immediate": _window_summary(
                post_after_immediate
            ),
        },
        "trajectory": _trajectory(episodes),
    }


def _history_analysis(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    with_history = [
        episode for episode in episodes if episode.get("history_after")
    ]
    if not with_history:
        return None
    evictions = [
        {
            "episode_index": _episode_index(episode),
            "evicted_episode_ids": [
                int(value)
                for value in episode["history_after"].get(
                    "evicted_episode_ids",
                    [],
                )
            ],
        }
        for episode in with_history
        if episode["history_after"].get("evicted_episode_ids")
    ]
    final = with_history[-1]["history_after"]
    budget = int(final["history_token_budget"])
    tokens = int(final["history_tokens"])
    return {
        "history_token_budget": budget,
        "final_history_tokens": tokens,
        "final_occupancy_rate": tokens / budget,
        "final_retained_episode_ids": [
            int(value)
            for value in final.get("retained_episode_ids", [])
        ],
        "evictions": evictions,
        "evicted_episode_ids": sorted(
            {
                episode_id
                for event in evictions
                for episode_id in event["evicted_episode_ids"]
            }
        ),
        "eviction_observed": bool(evictions),
    }


def _interference_analysis(
    episodes: Sequence[Mapping[str, Any]],
    *,
    phases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    results = []
    for phase in phases[1:]:
        phase_index = int(phase["phase_index"])
        newly_activated = str(phase["newly_activated_family"])
        for family_id in sorted({_family_id(episode) for episode in episodes}):
            if family_id == newly_activated:
                continue
            before = [
                episode
                for episode in episodes
                if _family_id(episode) == family_id
                and _phase_index(episode) == phase_index - 1
            ]
            after = [
                episode
                for episode in episodes
                if _family_id(episode) == family_id
                and _phase_index(episode) == phase_index
            ]
            if not before or not after:
                continue
            before_summary = _window_summary(before)
            after_summary = _window_summary(after)
            results.append(
                {
                    "transition_phase": phase_index,
                    "newly_shocked_family": newly_activated,
                    "unaffected_family": family_id,
                    "success_rate_delta": (
                        after_summary["strict_success_rate"]
                        - before_summary["strict_success_rate"]
                    ),
                    "mean_tool_call_delta": (
                        after_summary["mean_tool_calls"]
                        - before_summary["mean_tool_calls"]
                    ),
                    "before": before_summary,
                    "after": after_summary,
                }
            )
    return results


def _paired_analysis(
    stateless: Sequence[Mapping[str, Any]],
    icl: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    stateless_by_index = {
        _episode_index(episode): episode for episode in stateless
    }
    icl_by_index = {_episode_index(episode): episode for episode in icl}
    indices = sorted(set(stateless_by_index) & set(icl_by_index))
    if not indices:
        return {"paired_episode_count": 0}

    def paired_for(selected: Sequence[int]) -> dict[str, Any]:
        if not selected:
            return {"paired_episode_count": 0}
        return {
            "paired_episode_count": len(selected),
            "icl_strict_success_gain": mean(
                int(_success(icl_by_index[index]))
                - int(_success(stateless_by_index[index]))
                for index in selected
            ),
            "icl_mean_tool_call_delta": mean(
                _tool_calls(icl_by_index[index])
                - _tool_calls(stateless_by_index[index])
                for index in selected
            ),
            "icl_mean_model_invocation_delta": mean(
                int(
                    icl_by_index[index]["execution"]["metrics"][
                        "model_invocations"
                    ]
                )
                - int(
                    stateless_by_index[index]["execution"]["metrics"][
                        "model_invocations"
                    ]
                )
                for index in selected
            ),
            "icl_mean_total_token_delta": mean(
                _total_tokens(icl_by_index[index])
                - _total_tokens(stateless_by_index[index])
                for index in selected
            ),
            "icl_total_error_tool_call_delta": sum(
                int(
                    icl_by_index[index]["execution"][
                        "error_tool_calls"
                    ]
                )
                - int(
                    stateless_by_index[index]["execution"][
                        "error_tool_calls"
                    ]
                )
                for index in selected
            ),
        }

    families = sorted(
        {
            _family_id(stateless_by_index[index])
            for index in indices
        }
    )
    return {
        **paired_for(indices),
        "episode_indices": indices,
        "by_family": {
            family_id: paired_for(
                [
                    index
                    for index in indices
                    if _family_id(stateless_by_index[index]) == family_id
                ]
            )
            for family_id in families
        },
    }


def _arm_analysis(
    episodes: Sequence[Mapping[str, Any]],
    *,
    phases: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    families = sorted({_family_id(episode) for episode in episodes})
    phase_ids = sorted({_phase_index(episode) for episode in episodes})
    return {
        "overall": _window_summary(episodes),
        "by_family": {
            family_id: _family_analysis(
                [
                    episode
                    for episode in episodes
                    if _family_id(episode) == family_id
                ]
            )
            for family_id in families
        },
        "by_phase": {
            str(phase_index): _window_summary(
                [
                    episode
                    for episode in episodes
                    if _phase_index(episode) == phase_index
                ]
            )
            for phase_index in phase_ids
        },
        "interference": _interference_analysis(
            episodes,
            phases=phases,
        ),
        "history": _history_analysis(episodes),
        "trajectory": _trajectory(episodes),
    }


def analyze_continual_result(
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive learning, shock, recovery, interference, and FIFO metrics."""
    if artifact.get("schema") != CONTINUAL_RESULT_SCHEMA:
        raise ValueError("Unsupported four-family result schema")
    stateless = _ordered_episodes(artifact, Arm.FLAT_STATELESS)
    icl = _ordered_episodes(artifact, Arm.FLAT_ICL)
    if not stateless or not icl:
        raise ValueError("Four-family analysis requires both benchmark arms")
    stateless_indices = [_episode_index(episode) for episode in stateless]
    icl_indices = [_episode_index(episode) for episode in icl]
    if stateless_indices != icl_indices:
        raise ValueError("Four-family analysis requires paired episode indices")
    phases = artifact["manifest"]["phases"]
    return {
        "schema": CONTINUAL_ANALYSIS_SCHEMA,
        "source_schema": artifact["schema"],
        "replicate_id": int(artifact["config"]["replicate_id"]),
        "model_id": artifact["config"]["model_id"],
        "stream_name": artifact["manifest"]["stream_name"],
        "episode_count_per_arm": len(stateless),
        "compiled_contract_sha256": artifact[
            "compiled_contract_metadata"
        ]["sha256"],
        "surface_sha256": artifact["surface_metadata"]["sha256"],
        "arms": {
            Arm.FLAT_STATELESS.value: _arm_analysis(
                stateless,
                phases=phases,
            ),
            Arm.FLAT_ICL.value: _arm_analysis(
                icl,
                phases=phases,
            ),
        },
        "paired": _paired_analysis(stateless, icl),
        "interpretation_limits": [
            (
                "A smoke replicate validates mechanics and estimates one "
                "stochastic trajectory; aggregate claims require all planned "
                "independent replicates."
            ),
            (
                "Each family has two episodes per phase, so phase-level and "
                "interference estimates are intentionally low-resolution."
            ),
            (
                "Policy shocks are staggered by family; pre- and post-shock "
                "sample counts therefore differ across families."
            ),
            (
                "Provider-reported token totals sum all model invocations "
                "inside an episode and include the fixed 130-tool catalog."
            ),
        ],
    }


__all__ = [
    "CONTINUAL_ANALYSIS_SCHEMA",
    "analyze_continual_result",
]

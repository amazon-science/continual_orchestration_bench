# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Derived continual-learning metrics for campaign stream artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import mean
from typing import Any

from .campaign_stream_runner import CAMPAIGN_RESULT_SCHEMA
from .models import Arm

ANALYSIS_SCHEMA = "continual-orchestration-bench.campaign-analysis.v1"


def _ordered_episodes(
    artifact: Mapping[str, Any],
    arm: Arm,
) -> list[Mapping[str, Any]]:
    episodes = artifact.get("arms", {}).get(arm.value, {}).get("episodes", [])
    if not isinstance(episodes, list):
        raise TypeError(f"{arm.value} episodes must be a list")
    return sorted(
        episodes,
        key=lambda value: int(value["episode"]["variant_index"]),
    )


def _episode_index(episode: Mapping[str, Any]) -> int:
    return int(episode["episode"]["variant_index"])


def _success(episode: Mapping[str, Any]) -> bool:
    return bool(episode["score"]["strict_success"])


def _tool_calls(episode: Mapping[str, Any]) -> int:
    return int(episode["execution"]["tool_calls"])


def _window_summary(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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
        "strict_success_rate": mean(int(_success(episode)) for episode in episodes),
        "mean_partial_credit": mean(
            float(episode["score"]["partial_credit"]) for episode in episodes
        ),
        "mean_tool_calls": mean(_tool_calls(episode) for episode in episodes),
        "mean_model_invocations": mean(
            int(episode["execution"]["metrics"]["model_invocations"]) for episode in episodes
        ),
        "mean_total_tokens": mean(
            int(episode["execution"]["metrics"]["input_tokens"])
            + int(episode["execution"]["metrics"]["output_tokens"])
            for episode in episodes
        ),
        "total_error_tool_calls": sum(
            int(episode["execution"]["error_tool_calls"]) for episode in episodes
        ),
    }


def _first_sustained_success(
    episodes: Sequence[Mapping[str, Any]],
) -> int | None:
    """Return the first episode in the final all-success suffix."""
    if not episodes or not _success(episodes[-1]):
        return None
    start = len(episodes) - 1
    while start > 0 and _success(episodes[start - 1]):
        start -= 1
    return _episode_index(episodes[start])


def _constant_success_suffix(
    episodes: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Return the final successful suffix with a constant tool-call count."""
    if not episodes or not _success(episodes[-1]):
        return []
    expected_calls = _tool_calls(episodes[-1])
    start = len(episodes) - 1
    while (
        start > 0
        and _success(episodes[start - 1])
        and _tool_calls(episodes[start - 1]) == expected_calls
    ):
        start -= 1
    return list(episodes[start:])


def _history_analysis(
    episodes: Sequence[Mapping[str, Any]],
    *,
    shock_episode: int,
) -> dict[str, Any] | None:
    history_episodes = [episode for episode in episodes if episode.get("history_after")]
    if not history_episodes:
        return None
    evicted = sorted(
        {
            int(episode_id)
            for episode in history_episodes
            for episode_id in episode["history_after"].get("evicted_episode_ids", [])
        }
    )
    final = history_episodes[-1]["history_after"]
    history_budget = int(final["history_token_budget"])
    history_tokens = int(final["history_tokens"])
    shock = next(
        (episode for episode in history_episodes if _episode_index(episode) == shock_episode),
        None,
    )
    retained_at_shock = (
        [int(value) for value in shock["history_before"]["retained_episode_ids"]]
        if shock is not None and shock.get("history_before")
        else []
    )
    return {
        "history_token_budget": history_budget,
        "final_history_tokens": history_tokens,
        "final_occupancy_rate": history_tokens / history_budget,
        "final_retained_episode_ids": [
            int(value) for value in final.get("retained_episode_ids", [])
        ],
        "evicted_episode_ids": evicted,
        "eviction_observed": bool(evicted),
        "retained_at_shock": retained_at_shock,
        "all_pre_shock_episodes_retained_at_shock": set(range(shock_episode)).issubset(
            retained_at_shock
        ),
    }


def _arm_analysis(
    episodes: Sequence[Mapping[str, Any]],
    *,
    shock_episode: int,
) -> dict[str, Any]:
    pre = [episode for episode in episodes if _episode_index(episode) < shock_episode]
    post = [episode for episode in episodes if _episode_index(episode) >= shock_episode]
    midpoint = len(pre) // 2
    early = pre[:midpoint]
    late = pre[midpoint:]
    early_summary = _window_summary(early)
    late_summary = _window_summary(late)
    immediate = post[:1]
    pre_efficiency_suffix = _constant_success_suffix(pre)
    post_efficiency_suffix = _constant_success_suffix(post)
    sustained_pre = _first_sustained_success(pre)
    sustained_post = _first_sustained_success(post)

    learning_success_gain = None
    learning_tool_call_delta = None
    if early and late:
        learning_success_gain = (
            late_summary["strict_success_rate"] - early_summary["strict_success_rate"]
        )
        learning_tool_call_delta = (
            late_summary["mean_tool_calls"] - early_summary["mean_tool_calls"]
        )

    shock_success_delta = None
    shock_partial_credit_delta = None
    shock_tool_call_delta = None
    if immediate and late:
        shock_success_delta = (
            int(_success(immediate[0])) - late_summary["strict_success_rate"]
        )
        shock_partial_credit_delta = (
            float(immediate[0]["score"]["partial_credit"])
            - late_summary["mean_partial_credit"]
        )
        shock_tool_call_delta = _tool_calls(immediate[0]) - late_summary["mean_tool_calls"]

    observed_workflow_call_delta = None
    if pre_efficiency_suffix and post_efficiency_suffix:
        observed_workflow_call_delta = (
            _tool_calls(post_efficiency_suffix[-1])
            - _tool_calls(pre_efficiency_suffix[-1])
        )

    return {
        "episode_count": len(episodes),
        "overall": _window_summary(episodes),
        "pre_shock": _window_summary(pre),
        "post_shock": _window_summary(post),
        "early_pre_shock": early_summary,
        "late_pre_shock": late_summary,
        "learning": {
            "strict_success_rate_gain": learning_success_gain,
            "mean_tool_call_delta": learning_tool_call_delta,
            "first_sustained_success_episode": sustained_pre,
            "constant_successful_tool_call_suffix": _window_summary(
                pre_efficiency_suffix
            ),
        },
        "shock": {
            "episode_index": shock_episode,
            "immediate_episode": _window_summary(immediate),
            "strict_success_delta_vs_late_pre_shock": shock_success_delta,
            "partial_credit_delta_vs_late_pre_shock": shock_partial_credit_delta,
            "tool_call_delta_vs_late_pre_shock": shock_tool_call_delta,
        },
        "recovery": {
            "first_sustained_success_episode": sustained_post,
            "sustained_recovery_lag": (
                sustained_post - shock_episode if sustained_post is not None else None
            ),
            "constant_successful_tool_call_suffix": _window_summary(
                post_efficiency_suffix
            ),
            "observed_steady_workflow_call_delta": observed_workflow_call_delta,
        },
        "history": _history_analysis(episodes, shock_episode=shock_episode),
        "trajectory": [
            {
                "episode_index": _episode_index(episode),
                "policy_version": str(episode["episode"]["policy_version"]),
                "strict_success": _success(episode),
                "partial_credit": float(episode["score"]["partial_credit"]),
                "tool_calls": _tool_calls(episode),
                "model_invocations": int(
                    episode["execution"]["metrics"]["model_invocations"]
                ),
                "error_tool_calls": int(episode["execution"]["error_tool_calls"]),
            }
            for episode in episodes
        ],
    }


def _paired_analysis(
    stateless: Sequence[Mapping[str, Any]],
    icl: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    stateless_by_index = {_episode_index(episode): episode for episode in stateless}
    icl_by_index = {_episode_index(episode): episode for episode in icl}
    indices = sorted(set(stateless_by_index) & set(icl_by_index))
    if not indices:
        return {"paired_episode_count": 0}

    outcome_counts = {
        "icl_only_success": 0,
        "stateless_only_success": 0,
        "both_success": 0,
        "both_failure": 0,
    }
    for index in indices:
        stateless_success = _success(stateless_by_index[index])
        icl_success = _success(icl_by_index[index])
        if icl_success and not stateless_success:
            outcome_counts["icl_only_success"] += 1
        elif stateless_success and not icl_success:
            outcome_counts["stateless_only_success"] += 1
        elif stateless_success:
            outcome_counts["both_success"] += 1
        else:
            outcome_counts["both_failure"] += 1

    def _token_total(episode: Mapping[str, Any]) -> int:
        metrics = episode["execution"]["metrics"]
        return int(metrics["input_tokens"]) + int(metrics["output_tokens"])

    return {
        "paired_episode_count": len(indices),
        "episode_indices": indices,
        "icl_strict_success_gain": mean(
            int(_success(icl_by_index[index]))
            - int(_success(stateless_by_index[index]))
            for index in indices
        ),
        "icl_mean_tool_call_delta": mean(
            _tool_calls(icl_by_index[index])
            - _tool_calls(stateless_by_index[index])
            for index in indices
        ),
        "icl_mean_model_invocation_delta": mean(
            int(icl_by_index[index]["execution"]["metrics"]["model_invocations"])
            - int(
                stateless_by_index[index]["execution"]["metrics"][
                    "model_invocations"
                ]
            )
            for index in indices
        ),
        "icl_mean_total_token_delta": mean(
            _token_total(icl_by_index[index])
            - _token_total(stateless_by_index[index])
            for index in indices
        ),
        "icl_total_error_tool_call_delta": sum(
            int(icl_by_index[index]["execution"]["error_tool_calls"])
            - int(stateless_by_index[index]["execution"]["error_tool_calls"])
            for index in indices
        ),
        "outcomes": outcome_counts,
    }


def analyze_campaign_result(artifact: Mapping[str, Any]) -> dict[str, Any]:
    """Derive learning, shock, recovery, and FIFO metrics from one live run."""
    if artifact.get("schema") != CAMPAIGN_RESULT_SCHEMA:
        raise ValueError("Unsupported campaign result schema")
    shock_episode = int(artifact["stream_metadata"]["shock_episode"])
    stateless = _ordered_episodes(artifact, Arm.FLAT_STATELESS)
    icl = _ordered_episodes(artifact, Arm.FLAT_ICL)
    if not stateless or not icl:
        raise ValueError("Campaign analysis requires both benchmark arms")
    stateless_indices = [_episode_index(episode) for episode in stateless]
    icl_indices = [_episode_index(episode) for episode in icl]
    if stateless_indices != icl_indices:
        raise ValueError("Campaign analysis requires paired episode indices")
    if shock_episode not in stateless_indices:
        raise ValueError("Campaign result does not include the shock episode")

    return {
        "schema": ANALYSIS_SCHEMA,
        "source_schema": artifact["schema"],
        "model_id": artifact["config"]["model_id"],
        "shock_episode": shock_episode,
        "episode_count_per_arm": len(stateless),
        "arms": {
            Arm.FLAT_STATELESS.value: _arm_analysis(
                stateless,
                shock_episode=shock_episode,
            ),
            Arm.FLAT_ICL.value: _arm_analysis(
                icl,
                shock_episode=shock_episode,
            ),
        },
        "paired": _paired_analysis(stateless, icl),
        "interpretation_limits": [
            (
                "This artifact contains one stochastic run per arm; it is exploratory, not a "
                "statistical estimate."
            ),
            (
                "The arms use the same episodes and model configuration but independent model "
                "samples."
            ),
            "FIFO forgetting is not tested unless the analysis reports at least one eviction.",
            (
                "Token counts are cumulative provider-reported tokens across all model "
                "invocations within an episode."
            ),
        ],
    }


__all__ = ["ANALYSIS_SCHEMA", "analyze_campaign_result"]

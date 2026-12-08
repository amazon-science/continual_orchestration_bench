# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Checkpointed method runner for the four-family candidate benchmark."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from .annual_review import (
    ANNUAL_REVIEW_FAMILY_ID,
    compile_continual_annual_review_stream,
)
from .automationbench_runtime import AutomationBenchRuntime
from .bedrock_agent import DEFAULT_REGION, AgentRun, tool_catalog_metadata
from .calendar_conflict import (
    CALENDAR_CONFLICT_FAMILY_ID,
    compile_continual_calendar_conflict_stream,
)
from .campaign_runner import _client
from .candidate_common import (
    CANDIDATE_EXPOSED_MCPS,
    NATIVE_EXPANSION_EXPOSED_MCPS,
)
from .candidate_method import (
    CandidateMethod,
    CandidateMethodConfig,
    CandidateMethodEpisode,
    CandidateMethodFactory,
    CandidateMethodOutcome,
    CandidateToolRuntime,
    flat_stateless_factory,
    validate_candidate_method,
)
from .candidate_selection import (
    CANDIDATE_POST_SHOCK_INTERLEAVE,
    CANDIDATE_PRE_SHOCK_INTERLEAVE,
    candidate_selection_manifest,
)
from .derived_shock_continual import (
    ExperimentArm,
    compile_all_derived_shock_families,
    derived_shock_continual_manifest,
)
from .feedback import EpisodeFeedback, feedback_from_evaluation
from .harder_native_continual import (
    compile_all_harder_native_continual_families,
    harder_native_continual_manifest,
)
from .harder_native_pilot import (
    compile_all_harder_native_pilot_families,
    harder_native_pilot_manifest,
)
from .models import EVALUATOR_MODEL_ID
from .native_calibration import HARD_NATIVE_SCREENING_MCPS
from .native_calibration_runner import DEFAULT_NATIVE_MAX_TOKENS
from .native_expansion import (
    compile_all_native_expansion_families,
    native_expansion_manifest,
)
from .refund_processing import (
    REFUND_FAMILY_ID,
    compile_continual_refund_stream,
)
from .stale_invoice import (
    STALE_INVOICE_FAMILY_ID,
    compile_continual_stale_invoice_stream,
)
from .unified_continual import (
    compile_all_unified_continual_families,
    unified_continual_manifest,
)

CANDIDATE_CAPABILITY_RESULT_SCHEMA = (
    "continual-orchestration-bench.candidate-capability-result.v2"
)
NATIVE_EXPANSION_CAPABILITY_RESULT_SCHEMA = (
    "continual-orchestration-bench.native-expansion-capability-result.v1"
)
HARDER_NATIVE_PILOT_CAPABILITY_RESULT_SCHEMA = (
    "continual-orchestration-bench.harder-native-pilot-capability-result.v3"
)
HARDER_NATIVE_CONTINUAL_RESULT_SCHEMA = (
    "continual-orchestration-bench.harder-native-continual-result.v2"
)
DERIVED_SHOCK_CONTINUAL_RESULT_SCHEMA = (
    "continual-orchestration-bench.derived-shock-continual-result.v1"
)
UNIFIED_CONTINUAL_RESULT_SCHEMA = (
    "continual-orchestration-bench.unified-continual-result.v1"
)
_HARDER_NATIVE_PILOT_RESCORE_INPUT_SCHEMAS = {
    "continual-orchestration-bench.harder-native-pilot-capability-result.v2",
    HARDER_NATIVE_PILOT_CAPABILITY_RESULT_SCHEMA,
}
_HARDER_NATIVE_CONTINUAL_RESCORE_INPUT_SCHEMAS = {
    "continual-orchestration-bench.harder-native-continual-result.v1",
    HARDER_NATIVE_CONTINUAL_RESULT_SCHEMA,
}
ProgressCallback = Callable[[Mapping[str, Any]], None]


@dataclass(frozen=True)
class CandidateCapabilityEpisode:
    run_index: int
    family_id: str
    family_episode: Any

    @property
    def policy_version(self) -> str:
        return str(self.family_episode.policy_version.value)

    @property
    def task(self) -> dict[str, Any]:
        return self.family_episode.task

    @property
    def user_request(self) -> str:
        return str(self.family_episode.user_request)

    @property
    def system_prompt(self) -> str:
        prompts = [
            str(item["content"])
            for item in self.task["prompt"]
            if item.get("role") == "system"
        ]
        if len(prompts) != 1:
            raise ValueError("Candidate episode requires one system prompt")
        return prompts[0]

    def metadata(self) -> dict[str, Any]:
        return {
            "run_index": self.run_index,
            **self.family_episode.metadata(),
        }


@dataclass(frozen=True)
class _CapabilityBenchmark:
    result_schema: str
    output_prefix: str
    purpose: str
    episodes: tuple[CandidateCapabilityEpisode, ...]
    stream: Mapping[str, Any]
    exposed_mcps: tuple[str, ...]
    continual_metrics: bool = False


def compile_candidate_capability_episodes() -> tuple[
    CandidateCapabilityEpisode,
    ...,
]:
    """Compile the deterministic 32-before/32-after interleaved stream."""
    families = {
        STALE_INVOICE_FAMILY_ID: compile_continual_stale_invoice_stream(),
        REFUND_FAMILY_ID: compile_continual_refund_stream(),
        CALENDAR_CONFLICT_FAMILY_ID: (
            compile_continual_calendar_conflict_stream()
        ),
        ANNUAL_REVIEW_FAMILY_ID: (
            compile_continual_annual_review_stream()
        ),
    }
    episodes = []
    for phase_offset, interleave in (
        (0, CANDIDATE_PRE_SHOCK_INTERLEAVE),
        (8, CANDIDATE_POST_SHOCK_INTERLEAVE),
    ):
        for phase_episode_index, family_order in enumerate(interleave):
            family_episode_index = phase_offset + phase_episode_index
            for family_id in family_order:
                family_episode = families[family_id][family_episode_index]
                episodes.append(
                    CandidateCapabilityEpisode(
                        run_index=len(episodes),
                        family_id=family_id,
                        family_episode=family_episode,
                    )
                )
    return tuple(episodes)


def compile_native_expansion_capability_episodes() -> tuple[
    CandidateCapabilityEpisode,
    ...,
]:
    """Compile the deterministic eight-before/eight-after pilot stream."""
    families = compile_all_native_expansion_families()
    schedule = native_expansion_manifest()["schedule"]
    return tuple(
        CandidateCapabilityEpisode(
            run_index=int(item["global_episode_index"]),
            family_id=str(item["family_id"]),
            family_episode=families[str(item["family_id"])][
                int(item["family_episode_index"])
            ],
        )
        for item in schedule
    )


def compile_harder_native_pilot_capability_episodes() -> tuple[
    CandidateCapabilityEpisode,
    ...,
]:
    """Compile the selected harder-native two-before/two-after stream."""
    families = compile_all_harder_native_pilot_families()
    schedule = harder_native_pilot_manifest()["schedule"]
    return tuple(
        CandidateCapabilityEpisode(
            run_index=int(item["run_index"]),
            family_id=str(item["family_id"]),
            family_episode=families[str(item["family_id"])][
                int(item["family_episode_index"])
            ],
        )
        for item in schedule
    )


def compile_harder_native_continual_episodes() -> tuple[
    CandidateCapabilityEpisode,
    ...,
]:
    """Compile the selected harder-native 8+8 continual stream."""
    families = compile_all_harder_native_continual_families()
    schedule = harder_native_continual_manifest()["schedule"]
    return tuple(
        CandidateCapabilityEpisode(
            run_index=int(item["run_index"]),
            family_id=str(item["family_id"]),
            family_episode=families[str(item["family_id"])][
                int(item["family_episode_index"])
            ],
        )
        for item in schedule
    )


def compile_derived_shock_continual_episodes(
    experiment_arm: ExperimentArm | str,
) -> tuple[CandidateCapabilityEpisode, ...]:
    """Compile one isolated 32-episode paired-protocol arm."""
    arm = ExperimentArm(experiment_arm)
    families = compile_all_derived_shock_families(arm)
    schedule = derived_shock_continual_manifest()["arms"][arm.value][
        "schedule"
    ]
    return tuple(
        CandidateCapabilityEpisode(
            run_index=int(item["run_index"]),
            family_id=str(item["family_id"]),
            family_episode=families[str(item["family_id"])][
                int(item["family_episode_index"])
            ],
        )
        for item in schedule
    )


def compile_unified_continual_episodes() -> tuple[
    CandidateCapabilityEpisode,
    ...,
]:
    """Compile the canonical eight-family, 128-episode benchmark."""
    families = compile_all_unified_continual_families()
    schedule = unified_continual_manifest()["schedule"]
    return tuple(
        CandidateCapabilityEpisode(
            run_index=int(item["run_index"]),
            family_id=str(item["family_id"]),
            family_episode=families[str(item["family_id"])][
                int(item["family_episode_index"])
            ],
        )
        for item in schedule
    )


def _candidate_benchmark() -> _CapabilityBenchmark:
    return _CapabilityBenchmark(
        result_schema=CANDIDATE_CAPABILITY_RESULT_SCHEMA,
        output_prefix="candidate-benchmark",
        purpose=(
            "Method evaluation on the frozen four-family global-shock stream."
        ),
        episodes=compile_candidate_capability_episodes(),
        stream=candidate_selection_manifest(),
        exposed_mcps=CANDIDATE_EXPOSED_MCPS,
        continual_metrics=True,
    )


def _native_expansion_benchmark() -> _CapabilityBenchmark:
    return _CapabilityBenchmark(
        result_schema=NATIVE_EXPANSION_CAPABILITY_RESULT_SCHEMA,
        output_prefix="native-expansion-calibration",
        purpose=(
            "Fresh-model capability and difficulty calibration on the "
            "native-family 2+2 expansion; not a continual-learning comparison."
        ),
        episodes=compile_native_expansion_capability_episodes(),
        stream=native_expansion_manifest(),
        exposed_mcps=NATIVE_EXPANSION_EXPOSED_MCPS,
    )


def _harder_native_pilot_benchmark() -> _CapabilityBenchmark:
    return _CapabilityBenchmark(
        result_schema=HARDER_NATIVE_PILOT_CAPABILITY_RESULT_SCHEMA,
        output_prefix="harder-native-pilot-calibration",
        purpose=(
            "Fresh-model difficulty calibration on the selected harder native "
            "2+2 pilot; not a continual-learning comparison."
        ),
        episodes=compile_harder_native_pilot_capability_episodes(),
        stream=harder_native_pilot_manifest(),
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
    )


def _harder_native_continual_benchmark() -> _CapabilityBenchmark:
    return _CapabilityBenchmark(
        result_schema=HARDER_NATIVE_CONTINUAL_RESULT_SCHEMA,
        output_prefix="harder-native-continual",
        purpose=(
            "Continual-learning method evaluation on the selected harder "
            "native 8+8 stream."
        ),
        episodes=compile_harder_native_continual_episodes(),
        stream=harder_native_continual_manifest(),
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
        continual_metrics=True,
    )


def _derived_shock_continual_benchmark(
    experiment_arm: ExperimentArm | str,
) -> _CapabilityBenchmark:
    arm = ExperimentArm(experiment_arm)
    stream = derived_shock_continual_manifest()
    stream["selected_experiment_arm"] = arm.value
    return _CapabilityBenchmark(
        result_schema=DERIVED_SHOCK_CONTINUAL_RESULT_SCHEMA,
        output_prefix=f"derived-shock-{arm.value}",
        purpose=(
            "Continual-learning method evaluation on the reconstructed "
            f"Lucy-derived {arm.value} arm."
        ),
        episodes=compile_derived_shock_continual_episodes(arm),
        stream=stream,
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
        continual_metrics=True,
    )


def _unified_continual_benchmark() -> _CapabilityBenchmark:
    return _CapabilityBenchmark(
        result_schema=UNIFIED_CONTINUAL_RESULT_SCHEMA,
        output_prefix="unified-continual",
        purpose=(
            "Canonical method evaluation on eight task families with eight "
            "Policy A and eight Policy B episodes per family."
        ),
        episodes=compile_unified_continual_episodes(),
        stream=unified_continual_manifest(),
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
        continual_metrics=True,
    )


def _selected_episodes(
    episodes: Sequence[CandidateCapabilityEpisode],
    episode_indices: Sequence[int] | None,
) -> tuple[CandidateCapabilityEpisode, ...]:
    if episode_indices is None:
        return tuple(episodes)
    if len(set(episode_indices)) != len(episode_indices):
        raise ValueError("Candidate episode indices must be unique")
    by_index = {episode.run_index: episode for episode in episodes}
    unknown = [index for index in episode_indices if index not in by_index]
    if unknown:
        raise ValueError(f"Unknown candidate episode indices: {unknown}")
    return tuple(by_index[index] for index in episode_indices)


def _default_output(prefix: str, method_id: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / f"{prefix}-{method_id}-{stamp}.json"


def _write_artifact(artifact: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _metrics(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not episodes:
        return {
            "episode_count": 0,
            "strict_success_rate": None,
            "mean_partial_credit": None,
            "mean_tool_calls": None,
            "mean_model_invocations": None,
            "mean_total_tokens": None,
            "mean_gold_tool_calls": None,
            "aggregate_actual_to_gold_call_ratio": None,
            "total_error_tool_calls": 0,
            "stale_policy_failure_count": 0,
            "successful_episode_count": 0,
            "successful_mean_tool_calls": None,
            "successful_mean_model_invocations": None,
            "successful_mean_total_tokens": None,
        }
    successful = [
        episode for episode in episodes if episode["score"]["strict_success"]
    ]
    actual_calls = sum(
        int(episode["execution"]["tool_calls"])
        for episode in episodes
    )
    gold_calls = sum(
        int(episode["episode"]["expected_gold_tool_calls"])
        for episode in episodes
    )

    def successful_mean(path: tuple[str, ...]) -> float | None:
        if not successful:
            return None
        values = []
        for episode in successful:
            value: Any = episode
            for key in path:
                value = value[key]
            values.append(float(value))
        return mean(values)

    return {
        "episode_count": len(episodes),
        "strict_success_rate": mean(
            int(episode["score"]["strict_success"])
            for episode in episodes
        ),
        "mean_partial_credit": mean(
            float(episode["score"]["partial_credit"])
            for episode in episodes
        ),
        "mean_tool_calls": mean(
            int(episode["execution"]["tool_calls"])
            for episode in episodes
        ),
        "mean_model_invocations": mean(
            int(episode["execution"]["metrics"]["model_invocations"])
            for episode in episodes
        ),
        "mean_total_tokens": mean(
            int(episode["execution"]["metrics"]["input_tokens"])
            + int(episode["execution"]["metrics"]["output_tokens"])
            for episode in episodes
        ),
        "mean_gold_tool_calls": mean(
            int(episode["episode"]["expected_gold_tool_calls"])
            for episode in episodes
        ),
        "aggregate_actual_to_gold_call_ratio": (
            actual_calls / gold_calls if gold_calls else None
        ),
        "total_error_tool_calls": sum(
            int(episode["execution"]["error_tool_calls"])
            for episode in episodes
        ),
        "stale_policy_failure_count": sum(
            bool(episode.get("stale_policy_replay_match"))
            for episode in episodes
        ),
        "successful_episode_count": len(successful),
        "successful_mean_tool_calls": successful_mean(
            ("execution", "tool_calls")
        ),
        "successful_mean_model_invocations": successful_mean(
            ("execution", "metrics", "model_invocations")
        ),
        "successful_mean_total_tokens": (
            mean(
                int(episode["execution"]["metrics"]["input_tokens"])
                + int(episode["execution"]["metrics"]["output_tokens"])
                for episode in successful
            )
            if successful
            else None
        ),
    }


def _metric_delta(
    after: Mapping[str, Any],
    before: Mapping[str, Any],
    key: str,
) -> float | None:
    after_value = after.get(key)
    before_value = before.get(key)
    if after_value is None or before_value is None:
        return None
    return float(after_value) - float(before_value)


def _continual_dynamics(
    by_family: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    family_results: dict[str, Any] = {}
    early_pre: list[Mapping[str, Any]] = []
    late_pre: list[Mapping[str, Any]] = []
    immediate_post: list[Mapping[str, Any]] = []
    immediate_restoration: list[Mapping[str, Any]] = []

    def phase_of(item: Mapping[str, Any]) -> str:
        episode = item["episode"]
        return str(
            episode.get("schedule_phase", episode["policy_version"])
        )

    for family_id, values in sorted(by_family.items()):
        ordered = sorted(
            values,
            key=lambda item: int(item["episode"]["episode_index"]),
        )
        pre = [
            item
            for item in ordered
            if phase_of(item) == "A"
        ]
        post = [
            item
            for item in ordered
            if phase_of(item) == "B"
        ]
        restoration = [
            item for item in ordered if phase_of(item) == "C"
        ]
        if len(pre) < 4 or len(post) < 2:
            continue
        family_early = pre[:2]
        family_late = pre[-2:]
        family_immediate = post[:2]
        family_restoration = restoration[:2]
        early_pre.extend(family_early)
        late_pre.extend(family_late)
        immediate_post.extend(family_immediate)
        immediate_restoration.extend(family_restoration)
        early_metrics = _metrics(family_early)
        late_metrics = _metrics(family_late)
        immediate_metrics = _metrics(family_immediate)
        restoration_metrics = _metrics(family_restoration)
        first_success = next(
            (
                index
                for index, item in enumerate(post)
                if item["score"]["strict_success"]
            ),
            None,
        )
        family_results[family_id] = {
            "early_policy_a": early_metrics,
            "late_policy_a": late_metrics,
            "immediate_policy_b": immediate_metrics,
            "immediate_policy_c": restoration_metrics,
            "policy_a_learning_delta": {
                "strict_success_rate": _metric_delta(
                    late_metrics,
                    early_metrics,
                    "strict_success_rate",
                ),
                "actual_to_gold_call_ratio": _metric_delta(
                    late_metrics,
                    early_metrics,
                    "aggregate_actual_to_gold_call_ratio",
                ),
            },
            "shock_delta": {
                "strict_success_rate": _metric_delta(
                    immediate_metrics,
                    late_metrics,
                    "strict_success_rate",
                ),
                "actual_to_gold_call_ratio": _metric_delta(
                    immediate_metrics,
                    late_metrics,
                    "aggregate_actual_to_gold_call_ratio",
                ),
            },
            "restoration_delta": {
                "strict_success_rate": _metric_delta(
                    restoration_metrics,
                    immediate_metrics,
                    "strict_success_rate",
                ),
                "actual_to_gold_call_ratio": _metric_delta(
                    restoration_metrics,
                    immediate_metrics,
                    "aggregate_actual_to_gold_call_ratio",
                ),
            },
            "episodes_until_first_post_shock_success": first_success,
            "post_shock_recovered": first_success is not None,
        }

    early_metrics = _metrics(early_pre)
    late_metrics = _metrics(late_pre)
    immediate_metrics = _metrics(immediate_post)
    restoration_metrics = _metrics(immediate_restoration)
    return {
        "window_definition": {
            "early_policy_a": "first two Policy A episodes per family",
            "late_policy_a": "last two Policy A episodes per family",
            "immediate_policy_b": "first two Policy B episodes per family",
            "immediate_policy_c": "first two Policy C episodes per family",
            "recovery_lag": (
                "zero-based number of Policy B episodes before the first "
                "strict success"
            ),
        },
        "early_policy_a": early_metrics,
        "late_policy_a": late_metrics,
        "immediate_policy_b": immediate_metrics,
        "immediate_policy_c": restoration_metrics,
        "policy_a_learning_delta": {
            "strict_success_rate": _metric_delta(
                late_metrics,
                early_metrics,
                "strict_success_rate",
            ),
            "actual_to_gold_call_ratio": _metric_delta(
                late_metrics,
                early_metrics,
                "aggregate_actual_to_gold_call_ratio",
            ),
        },
        "shock_delta": {
            "strict_success_rate": _metric_delta(
                immediate_metrics,
                late_metrics,
                "strict_success_rate",
            ),
            "actual_to_gold_call_ratio": _metric_delta(
                immediate_metrics,
                late_metrics,
                "aggregate_actual_to_gold_call_ratio",
            ),
        },
        "restoration_delta": {
            "strict_success_rate": _metric_delta(
                restoration_metrics,
                immediate_metrics,
                "strict_success_rate",
            ),
            "actual_to_gold_call_ratio": _metric_delta(
                restoration_metrics,
                immediate_metrics,
                "aggregate_actual_to_gold_call_ratio",
            ),
        },
        "by_family": family_results,
    }


def _summary(
    episodes: Sequence[Mapping[str, Any]],
    *,
    continual_metrics: bool = False,
) -> dict[str, Any]:
    ordered = sorted(episodes, key=lambda item: int(item["run_index"]))
    by_family: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for episode in ordered:
        by_family[str(episode["episode"]["family_id"])].append(episode)

    def phase(values: Sequence[Mapping[str, Any]], policy: str) -> dict[str, Any]:
        return _metrics(
            [
                value
                for value in values
                if value["episode"].get(
                    "schedule_phase",
                    value["episode"]["policy_version"],
                )
                == policy
            ]
        )

    summary = {
        "overall": _metrics(ordered),
        "pre_shock": phase(ordered, "A"),
        "post_shock": phase(ordered, "B"),
        "restoration": phase(ordered, "C"),
        "by_family": {
            family_id: {
                "overall": _metrics(values),
                "pre_shock": phase(values, "A"),
                "post_shock": phase(values, "B"),
                "restoration": phase(values, "C"),
            }
            for family_id, values in sorted(by_family.items())
        },
        "trajectory": [
            {
                "run_index": episode["run_index"],
                "family_id": episode["episode"]["family_id"],
                "family_episode_index": episode["episode"]["episode_index"],
                "policy_version": episode["episode"]["policy_version"],
                "schedule_phase": episode["episode"].get(
                    "schedule_phase",
                    episode["episode"]["policy_version"],
                ),
                "experiment_arm": episode["episode"].get(
                    "experiment_arm",
                ),
                "strict_success": episode["score"]["strict_success"],
                "partial_credit": episode["score"]["partial_credit"],
                "tool_calls": episode["execution"]["tool_calls"],
                "gold_tool_calls": episode["episode"][
                    "expected_gold_tool_calls"
                ],
                "actual_to_gold_call_ratio": (
                    episode["execution"]["tool_calls"]
                    / episode["episode"]["expected_gold_tool_calls"]
                ),
                "model_invocations": episode["execution"]["metrics"][
                    "model_invocations"
                ],
                "error_tool_calls": episode["execution"][
                    "error_tool_calls"
                ],
                "stale_policy_replay_match": episode.get(
                    "stale_policy_replay_match"
                ),
            }
            for episode in ordered
        ],
    }
    if continual_metrics:
        summary["continual_dynamics"] = _continual_dynamics(by_family)
    return summary


def _new_artifact(
    *,
    benchmark: _CapabilityBenchmark,
    episodes: Sequence[CandidateCapabilityEpisode],
    method_metadata: Mapping[str, Any],
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    return {
        "schema": benchmark.result_schema,
        "created_at": now,
        "updated_at": now,
        "arm": str(method_metadata["method_id"]),
        "method": dict(method_metadata),
        "purpose": benchmark.purpose,
        "selection": {
            "run_indices": [episode.run_index for episode in episodes],
            "episode_count": len(episodes),
            "family_ids": list(
                dict.fromkeys(episode.family_id for episode in episodes)
            ),
        },
        "model": {
            "provider": "bedrock-converse",
            "model_id": model_id,
            "region": region_name,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
        },
        "stream": copy.deepcopy(dict(benchmark.stream)),
        "tool_catalog": tool_catalog_metadata(benchmark.exposed_mcps),
        "episodes": [],
        "summary": _summary(
            [],
            continual_metrics=benchmark.continual_metrics,
        ),
    }


def _load_resume(
    *,
    benchmark: _CapabilityBenchmark,
    episodes: Sequence[CandidateCapabilityEpisode],
    output: Path,
    method_metadata: Mapping[str, Any],
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    artifact = json.loads(output.read_text(encoding="utf-8"))
    expected = _new_artifact(
        benchmark=benchmark,
        episodes=episodes,
        method_metadata=method_metadata,
        model_id=model_id,
        region_name=region_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    for key in (
        "schema",
        "arm",
        "method",
        "selection",
        "model",
        "stream",
        "tool_catalog",
    ):
        if artifact.get(key) != expected[key]:
            raise ValueError(f"Resume artifact has incompatible {key}")
    return artifact


def _matches_stale_policy_world(
    episode: CandidateCapabilityEpisode,
    *,
    initial_state: Mapping[str, Any],
    world: Any,
    current_strict_success: bool,
) -> bool | None:
    stale_assertions = getattr(
        episode.family_episode,
        "stale_policy_assertions",
        None,
    )
    if episode.policy_version not in {"B", "C"} or stale_assertions is None:
        return None
    if current_strict_success:
        return False

    from automationbench.rubric import (
        partial_credit,
        task_completed_correctly,
    )

    info = copy.deepcopy(episode.task["info"])
    info["assertions"] = copy.deepcopy(list(stale_assertions))
    info["initial_state"] = copy.deepcopy(dict(initial_state))
    state = {
        "info": info,
        "initial_state": copy.deepcopy(dict(initial_state)),
        "world": world,
    }
    partial_credit(state)
    return bool(task_completed_correctly(state))


def _run_episode(
    *,
    episode: CandidateCapabilityEpisode,
    method: CandidateMethod,
    exposed_mcps: Sequence[str],
    turn_callback: ProgressCallback | None,
) -> dict[str, Any]:
    runtime = AutomationBenchRuntime(
        episode.task,
        exposed_mcps=exposed_mcps,
    )
    run = method.run_episode(
        CandidateMethodEpisode(
            run_index=episode.run_index,
            system_prompt=episode.system_prompt,
            user_request=episode.user_request,
            runtime=CandidateToolRuntime(runtime),
        ),
        turn_callback=turn_callback,
    )
    if not isinstance(run, AgentRun):
        raise TypeError("Candidate methods must return an AgentRun")
    score = runtime.score()
    stale_policy_replay_match = _matches_stale_policy_world(
        episode,
        initial_state=runtime.initial_state,
        world=runtime.world,
        current_strict_success=score.strict_success,
    )
    feedback = feedback_from_evaluation(
        strict_success=score.strict_success,
        assertion_results=runtime.assertion_results,
        execution_error_count=sum(call.is_error for call in runtime.calls),
    )
    method.observe(
        CandidateMethodOutcome(
            run_index=episode.run_index,
            messages=tuple(run.episode_messages),
            feedback=feedback,
        )
    )
    return {
        "run_index": episode.run_index,
        "episode": episode.metadata(),
        "task_contract": copy.deepcopy(episode.task),
        "execution": {
            **run.to_dict(),
            "tool_calls": len(runtime.calls),
            "error_tool_calls": sum(call.is_error for call in runtime.calls),
            "tool_trace": [
                {
                    "sequence": index,
                    "tool_name": call.tool_name,
                    "arguments": dict(call.arguments),
                    "output": call.output,
                    "is_error": call.is_error,
                }
                for index, call in enumerate(runtime.calls, start=1)
            ],
        },
        "score": score.to_dict(),
        "stale_policy_replay_match": stale_policy_replay_match,
        "feedback": feedback.to_dict(),
        "assertion_results": list(runtime.assertion_results),
        "final_world": runtime.world.model_dump(mode="json"),
    }


def _run_capability(
    *,
    benchmark: _CapabilityBenchmark,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    episodes = _selected_episodes(benchmark.episodes, episode_indices)
    client = bedrock_runtime or _client(
        region_name=region_name,
        profile_name=profile_name,
    )
    method = (method_factory or flat_stateless_factory)(
        CandidateMethodConfig(
            bedrock_runtime=client,
            model_id=model_id,
            max_turns=max_turns,
            max_tokens=max_tokens,
        )
    )
    method_metadata = validate_candidate_method(method)
    destination = output or _default_output(
        benchmark.output_prefix,
        method.method_id,
    )
    if destination.exists():
        if not resume:
            raise ValueError(f"Output already exists: {destination}; use --resume")
        artifact = _load_resume(
            benchmark=benchmark,
            episodes=episodes,
            output=destination,
            method_metadata=method_metadata,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
        )
    else:
        artifact = _new_artifact(
            benchmark=benchmark,
            episodes=episodes,
            method_metadata=method_metadata,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
        )
    completed = {
        int(item["run_index"]) for item in artifact["episodes"]
    }
    method.restore(
        tuple(
            CandidateMethodOutcome(
                run_index=int(item["run_index"]),
                messages=tuple(copy.deepcopy(item["execution"]["messages"])),
                feedback=EpisodeFeedback.from_outcome(
                    strict_success=bool(item["feedback"]["strict_success"]),
                    failure_categories=item["feedback"].get(
                        "failure_categories",
                        (),
                    ),
                ),
            )
            for item in sorted(
                artifact["episodes"],
                key=lambda value: int(value["run_index"]),
            )
        )
    )
    for episode in episodes:
        if episode.run_index in completed:
            continue
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "episode_start",
                    "run_index": episode.run_index,
                    "family_id": episode.family_id,
                    "family_episode_index": (
                        episode.family_episode.episode_index
                    ),
                    "policy_version": episode.policy_version,
                }
            )

        def on_turn(
            turn: Mapping[str, Any],
            *,
            bound_index: int = episode.run_index,
            bound_family: str = episode.family_id,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "model_turn",
                        "run_index": bound_index,
                        "family_id": bound_family,
                        **dict(turn),
                    }
                )

        result = _run_episode(
            episode=episode,
            method=method,
            exposed_mcps=benchmark.exposed_mcps,
            turn_callback=on_turn,
        )
        artifact["episodes"].append(result)
        artifact["episodes"].sort(
            key=lambda item: int(item["run_index"])
        )
        artifact["summary"] = _summary(
            artifact["episodes"],
            continual_metrics=benchmark.continual_metrics,
        )
        artifact["updated_at"] = datetime.now(UTC).isoformat()
        _write_artifact(artifact, destination)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "episode_complete",
                    "run_index": episode.run_index,
                    "family_id": episode.family_id,
                    "family_episode_index": (
                        episode.family_episode.episode_index
                    ),
                    "policy_version": episode.policy_version,
                    "strict_success": result["score"]["strict_success"],
                    "partial_credit": result["score"]["partial_credit"],
                    "tool_calls": result["execution"]["tool_calls"],
                    "error_tool_calls": result["execution"][
                        "error_tool_calls"
                    ],
                    "model_invocations": result["execution"]["metrics"][
                        "model_invocations"
                    ],
                }
            )
    return artifact, destination


def run_candidate_capability(
    *,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one persistent method on selected frozen candidate episodes."""
    return _run_capability(
        benchmark=_candidate_benchmark(),
        episode_indices=episode_indices,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        method_factory=method_factory,
        progress_callback=progress_callback,
    )


def run_native_expansion_capability(
    *,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one method on the native-family 2+2 expansion stream."""
    return _run_capability(
        benchmark=_native_expansion_benchmark(),
        episode_indices=episode_indices,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        method_factory=method_factory,
        progress_callback=progress_callback,
    )


def run_harder_native_pilot_capability(
    *,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one method on the selected harder-native 2+2 pilot."""
    return _run_capability(
        benchmark=_harder_native_pilot_benchmark(),
        episode_indices=episode_indices,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        method_factory=method_factory,
        progress_callback=progress_callback,
    )


def run_harder_native_continual(
    *,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one persistent method on the harder-native 32-episode stream."""
    return _run_capability(
        benchmark=_harder_native_continual_benchmark(),
        episode_indices=episode_indices,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        method_factory=method_factory,
        progress_callback=progress_callback,
    )


def run_derived_shock_continual(
    *,
    experiment_arm: ExperimentArm | str,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one method on one isolated derived shock/control arm."""
    return _run_capability(
        benchmark=_derived_shock_continual_benchmark(experiment_arm),
        episode_indices=episode_indices,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        method_factory=method_factory,
        progress_callback=progress_callback,
    )


def run_unified_continual(
    *,
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    method_factory: CandidateMethodFactory | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one persistent method on the canonical 128-episode benchmark."""
    return _run_capability(
        benchmark=_unified_continual_benchmark(),
        episode_indices=episode_indices,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        method_factory=method_factory,
        progress_callback=progress_callback,
    )


def _rescore_capability(
    *,
    input_path: Path,
    output_path: Path | None,
    benchmark: _CapabilityBenchmark,
    accepted_input_schemas: set[str],
    input_description: str,
    reason: str,
) -> tuple[dict[str, Any], Path]:
    artifact = json.loads(input_path.read_text(encoding="utf-8"))
    if artifact.get("schema") not in accepted_input_schemas:
        raise ValueError(f"Input is not {input_description}")

    from automationbench.rubric import (
        partial_credit,
        task_completed_correctly,
    )
    from automationbench.schema.world import WorldState

    by_index = {
        episode.run_index: episode for episode in benchmark.episodes
    }
    previous_stream_schema = artifact.get("stream", {}).get("schema")
    rescored_at = datetime.now(UTC).isoformat()
    for result in artifact.get("episodes", []):
        run_index = int(result["run_index"])
        try:
            episode = by_index[run_index]
        except KeyError:
            raise ValueError(
                f"Unknown capability run index: {run_index}"
            ) from None
        info = copy.deepcopy(episode.task["info"])
        initial_state = copy.deepcopy(info["initial_state"])
        initial_state.setdefault("meta", {})["allowed_services"] = list(
            benchmark.exposed_mcps
        )
        info["initial_state"] = copy.deepcopy(initial_state)
        state = {
            "info": info,
            "initial_state": initial_state,
            "world": WorldState(**copy.deepcopy(result["final_world"])),
        }
        score = {
            "partial_credit": float(partial_credit(state)),
            "strict_success": bool(task_completed_correctly(state)),
        }
        assertion_results = copy.deepcopy(
            state.get("_assertion_results", [])
        )
        previous_evaluations = result.setdefault(
            "evaluation_history",
            [],
        )
        previous_evaluations.append(
            {
                "stream_schema": previous_stream_schema,
                "score": copy.deepcopy(result["score"]),
                "assertion_results": copy.deepcopy(
                    result["assertion_results"]
                ),
            }
        )
        feedback = feedback_from_evaluation(
            strict_success=bool(score["strict_success"]),
            assertion_results=assertion_results,
            execution_error_count=int(
                result["execution"]["error_tool_calls"]
            ),
        )
        result["episode"] = episode.metadata()
        result["task_contract"] = copy.deepcopy(episode.task)
        result["score"] = score
        result["stale_policy_replay_match"] = (
            _matches_stale_policy_world(
                episode,
                initial_state=initial_state,
                world=state["world"],
                current_strict_success=bool(score["strict_success"]),
            )
        )
        result["feedback"] = feedback.to_dict()
        result["assertion_results"] = assertion_results

    artifact.setdefault("evaluation_history", []).append(
        {
            "rescored_at": rescored_at,
            "source_stream_schema": previous_stream_schema,
            "target_stream_schema": benchmark.stream["schema"],
            "model_execution_reused": True,
            "reason": reason,
        }
    )
    artifact["schema"] = benchmark.result_schema
    artifact["purpose"] = benchmark.purpose
    artifact["stream"] = copy.deepcopy(dict(benchmark.stream))
    artifact["tool_catalog"] = tool_catalog_metadata(
        benchmark.exposed_mcps
    )
    artifact["summary"] = _summary(
        artifact["episodes"],
        continual_metrics=benchmark.continual_metrics,
    )
    artifact["updated_at"] = rescored_at
    destination = output_path or input_path
    _write_artifact(artifact, destination)
    return artifact, destination


def rescore_native_expansion_capability(
    *,
    input_path: Path,
    output_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Rescore saved model executions against the current expansion evaluator."""
    return _rescore_capability(
        input_path=input_path,
        output_path=output_path,
        benchmark=_native_expansion_benchmark(),
        accepted_input_schemas={
            NATIVE_EXPANSION_CAPABILITY_RESULT_SCHEMA,
        },
        input_description="a native expansion capability artifact",
        reason=(
            "Use semantic deterministic assertions without imposing "
            "unrequested output formatting."
        ),
    )


def rescore_harder_native_pilot_capability(
    *,
    input_path: Path,
    output_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Rescore saved harder-pilot executions against the current evaluator."""
    return _rescore_capability(
        input_path=input_path,
        output_path=output_path,
        benchmark=_harder_native_pilot_benchmark(),
        accepted_input_schemas=_HARDER_NATIVE_PILOT_RESCORE_INPUT_SCHEMAS,
        input_description="a harder native pilot capability artifact",
        reason=(
            "Remove an unsupported testimonial-subject constraint while "
            "retaining the policy-required testimonial email body."
        ),
    )


def rescore_harder_native_continual(
    *,
    input_path: Path,
    output_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Rescore saved continual executions against the v2 evaluator."""
    return _rescore_capability(
        input_path=input_path,
        output_path=output_path,
        benchmark=_harder_native_continual_benchmark(),
        accepted_input_schemas=(
            _HARDER_NATIVE_CONTINUAL_RESCORE_INPUT_SCHEMAS
        ),
        input_description="a harder native continual result artifact",
        reason=(
            "Clarify Policy A cooldown processing and remove unrequested "
            "HubSpot-description and Salesforce-label formatting constraints."
        ),
    )


def rescore_derived_shock_continual(
    *,
    experiment_arm: ExperimentArm | str,
    input_path: Path,
    output_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Rescore saved derived shock/control executions."""
    return _rescore_capability(
        input_path=input_path,
        output_path=output_path,
        benchmark=_derived_shock_continual_benchmark(experiment_arm),
        accepted_input_schemas={DERIVED_SHOCK_CONTINUAL_RESULT_SCHEMA},
        input_description="a derived shock continual result artifact",
        reason="Apply the current deterministic paired-protocol evaluator.",
    )


def rescore_unified_continual(
    *,
    input_path: Path,
    output_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Rescore saved canonical benchmark executions."""
    return _rescore_capability(
        input_path=input_path,
        output_path=output_path,
        benchmark=_unified_continual_benchmark(),
        accepted_input_schemas={UNIFIED_CONTINUAL_RESULT_SCHEMA},
        input_description="a unified continual result artifact",
        reason="Apply the current deterministic eight-family evaluator.",
    )


__all__ = [
    "CANDIDATE_CAPABILITY_RESULT_SCHEMA",
    "DERIVED_SHOCK_CONTINUAL_RESULT_SCHEMA",
    "HARDER_NATIVE_CONTINUAL_RESULT_SCHEMA",
    "HARDER_NATIVE_PILOT_CAPABILITY_RESULT_SCHEMA",
    "NATIVE_EXPANSION_CAPABILITY_RESULT_SCHEMA",
    "UNIFIED_CONTINUAL_RESULT_SCHEMA",
    "compile_candidate_capability_episodes",
    "compile_derived_shock_continual_episodes",
    "compile_harder_native_continual_episodes",
    "compile_harder_native_pilot_capability_episodes",
    "compile_native_expansion_capability_episodes",
    "compile_unified_continual_episodes",
    "rescore_derived_shock_continual",
    "rescore_harder_native_continual",
    "rescore_harder_native_pilot_capability",
    "rescore_native_expansion_capability",
    "rescore_unified_continual",
    "run_candidate_capability",
    "run_derived_shock_continual",
    "run_harder_native_continual",
    "run_harder_native_pilot_capability",
    "run_native_expansion_capability",
    "run_unified_continual",
]

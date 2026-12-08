# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Dedicated runner for the evaluator-privileged retrieval positive control."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .bedrock_agent import (
    DEFAULT_REGION,
    AgentRun,
    FlatBedrockAgent,
)
from .campaign_runner import _client
from .candidate_capability_runner import (
    CandidateCapabilityEpisode,
    _candidate_benchmark,
    _CapabilityBenchmark,
    _matches_stale_policy_world,
    _selected_episodes,
    _summary,
    _unified_continual_benchmark,
)
from .candidate_capability_runner import (
    _new_artifact as _new_candidate_artifact,
)
from .candidate_method import CandidateToolRuntime
from .feedback import feedback_from_evaluation
from .models import EVALUATOR_MODEL_ID
from .native_calibration_runner import DEFAULT_NATIVE_MAX_TOKENS
from .privileged_retrieval import (
    PRIVILEGED_RETRIEVAL_METHOD_ID,
    PrivilegedRetrievalAccess,
    PrivilegedRetrievalObservation,
    PrivilegedRetrievalSelector,
    selector_decision,
)

PRIVILEGED_RETRIEVAL_RESULT_SCHEMA = (
    "continual-orchestration-bench.privileged-retrieval-result.v1"
)
ProgressCallback = Callable[[Mapping[str, Any]], None]
SelectorFactory = Callable[[], PrivilegedRetrievalSelector]


class PrivilegedBenchmark(str, Enum):
    """Benchmark streams supported by the positive-control runner."""

    LEGACY64 = "legacy64"
    CANONICAL128 = "canonical128"


def _benchmark(value: PrivilegedBenchmark | str) -> _CapabilityBenchmark:
    selected = PrivilegedBenchmark(value)
    if selected == PrivilegedBenchmark.LEGACY64:
        return _candidate_benchmark()
    return _unified_continual_benchmark()


def _default_output(
    benchmark: PrivilegedBenchmark,
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / (
        f"{benchmark.value}-{PRIVILEGED_RETRIEVAL_METHOD_ID}-{stamp}.json"
    )


def _write_artifact_atomic(
    artifact: Mapping[str, Any],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp")
    temporary.write_text(
        json.dumps(artifact, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)


def _new_artifact(
    *,
    benchmark_name: PrivilegedBenchmark,
    benchmark: _CapabilityBenchmark,
    episodes: Sequence[CandidateCapabilityEpisode],
    selector: PrivilegedRetrievalSelector,
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    artifact = _new_candidate_artifact(
        benchmark=benchmark,
        episodes=episodes,
        method_metadata=selector.metadata(),
        model_id=model_id,
        region_name=region_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    artifact["schema"] = PRIVILEGED_RETRIEVAL_RESULT_SCHEMA
    artifact["purpose"] = (
        "Explicitly privileged positive control using evaluator-side task "
        "family and policy-version labels. It is not a deployable method."
    )
    artifact["source_benchmark"] = {
        "name": benchmark_name.value,
        "result_schema": benchmark.result_schema,
    }
    artifact["selector_state"] = selector.snapshot_state()
    return artifact


def _load_resume(
    *,
    benchmark_name: PrivilegedBenchmark,
    benchmark: _CapabilityBenchmark,
    episodes: Sequence[CandidateCapabilityEpisode],
    output: Path,
    selector: PrivilegedRetrievalSelector,
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    artifact = json.loads(output.read_text(encoding="utf-8"))
    expected = _new_artifact(
        benchmark_name=benchmark_name,
        benchmark=benchmark,
        episodes=episodes,
        selector=selector,
        model_id=model_id,
        region_name=region_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    for key in (
        "schema",
        "arm",
        "method",
        "purpose",
        "selection",
        "model",
        "stream",
        "tool_catalog",
        "source_benchmark",
    ):
        if artifact.get(key) != expected[key]:
            raise ValueError(
                f"Privileged Retrieval resume artifact has incompatible {key}"
            )
    return artifact


def _access(
    episode: CandidateCapabilityEpisode,
) -> PrivilegedRetrievalAccess:
    return PrivilegedRetrievalAccess(
        current_run_index=episode.run_index,
        family_id=episode.family_id,
        policy_version=episode.policy_version,
    )


def _observation(
    episode: CandidateCapabilityEpisode,
    result: Mapping[str, Any],
) -> PrivilegedRetrievalObservation:
    return PrivilegedRetrievalObservation(
        run_index=episode.run_index,
        family_id=episode.family_id,
        policy_version=episode.policy_version,
        strict_success=bool(result["score"]["strict_success"]),
        task_environment_tool_calls=int(
            result["execution"]["tool_calls"]
        ),
        actor_messages=tuple(
            copy.deepcopy(result["execution"]["messages"])
        ),
    )


def _restore_selector(
    *,
    artifact: dict[str, Any],
    episodes: Sequence[CandidateCapabilityEpisode],
    selector: PrivilegedRetrievalSelector,
    output: Path,
) -> None:
    completed_results = sorted(
        artifact.get("episodes", []),
        key=lambda value: int(value["run_index"]),
    )
    completed_indices = [
        int(result["run_index"]) for result in completed_results
    ]
    expected_prefix = [
        episode.run_index for episode in episodes[: len(completed_results)]
    ]
    if completed_indices != expected_prefix:
        raise ValueError(
            "Privileged Retrieval completed episodes must form the selected "
            "stream prefix"
        )

    selector.restore(())
    repaired = False
    for episode, result in zip(
        episodes[: len(completed_results)],
        completed_results,
        strict=True,
    ):
        if result.get("episode") != episode.metadata():
            raise ValueError(
                f"Privileged Retrieval episode metadata changed at run "
                f"{episode.run_index}"
            )
        access = _access(episode)
        selected = selector.select(access)
        expected_decision = selector_decision(access, selected)
        recorded = result.get("privileged_retrieval", {})
        for key in ("selector_access", "memory_hit", "selected"):
            if recorded.get(key) != expected_decision[key]:
                raise ValueError(
                    "Privileged Retrieval resume selection differs at run "
                    f"{episode.run_index}"
                )

        stored = selector.observe(_observation(episode, result))
        state_after = selector.snapshot_state()
        if recorded.get("observation_applied") is True:
            if (
                recorded.get("observation_stored") != stored
                or recorded.get("selector_state_after") != state_after
            ):
                raise ValueError(
                    "Privileged Retrieval checkpoint state differs at run "
                    f"{episode.run_index}"
                )
        else:
            recorded["observation_applied"] = True
            recorded["observation_stored"] = stored
            recorded["selector_state_after"] = state_after
            result["privileged_retrieval"] = recorded
            repaired = True

    restored_state = selector.snapshot_state()
    if repaired:
        artifact["selector_state"] = restored_state
        artifact["summary"] = _summary(
            completed_results,
            continual_metrics=True,
        )
        artifact["updated_at"] = datetime.now(UTC).isoformat()
        _write_artifact_atomic(artifact, output)
    elif artifact.get("selector_state") != restored_state:
        raise ValueError(
            "Privileged Retrieval top-level selector state differs on resume"
        )


def _run_scored_episode(
    *,
    episode: CandidateCapabilityEpisode,
    benchmark: _CapabilityBenchmark,
    actor: FlatBedrockAgent,
    selector: PrivilegedRetrievalSelector,
    turn_callback: ProgressCallback | None,
) -> tuple[dict[str, Any], PrivilegedRetrievalObservation]:
    runtime = AutomationBenchRuntime(
        episode.task,
        exposed_mcps=benchmark.exposed_mcps,
    )
    access = _access(episode)
    selected = selector.select(access)
    history_messages = (
        () if selected is None else selected.context_messages()
    )
    run = actor.run(
        runtime=CandidateToolRuntime(runtime),
        system_prompt=episode.system_prompt,
        user_request=episode.user_request,
        history_messages=history_messages,
        turn_callback=turn_callback,
    )
    if not isinstance(run, AgentRun):
        raise TypeError("Privileged Retrieval actor must return an AgentRun")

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
    result = {
        "run_index": episode.run_index,
        "episode": episode.metadata(),
        "task_contract": copy.deepcopy(episode.task),
        "execution": {
            **run.to_dict(),
            "tool_calls": len(runtime.calls),
            "error_tool_calls": sum(
                call.is_error for call in runtime.calls
            ),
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
        "privileged_retrieval": {
            **selector_decision(access, selected),
            "observation_applied": False,
            "observation_stored": None,
            "selector_state_after": None,
        },
    }
    return result, _observation(episode, result)


def run_privileged_retrieval(
    *,
    benchmark_name: PrivilegedBenchmark | str = (
        PrivilegedBenchmark.CANONICAL128
    ),
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    selector_factory: SelectorFactory = PrivilegedRetrievalSelector,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run the explicit privileged positive control in causal stream order."""
    selected_benchmark = PrivilegedBenchmark(benchmark_name)
    benchmark = _benchmark(selected_benchmark)
    episodes = _selected_episodes(
        benchmark.episodes,
        episode_indices,
    )
    run_indices = [episode.run_index for episode in episodes]
    if run_indices != sorted(run_indices):
        raise ValueError(
            "Privileged Retrieval episodes must be in increasing stream order"
        )

    selector = selector_factory()
    if not isinstance(selector, PrivilegedRetrievalSelector):
        raise TypeError(
            "selector_factory must return a PrivilegedRetrievalSelector"
        )
    client = bedrock_runtime or _client(
        region_name=region_name,
        profile_name=profile_name,
    )
    actor = FlatBedrockAgent(
        bedrock_runtime=client,
        model_id=model_id,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    destination = output or _default_output(selected_benchmark)
    if destination.exists():
        if not resume:
            raise ValueError(
                f"Output already exists: {destination}; use --resume"
            )
        artifact = _load_resume(
            benchmark_name=selected_benchmark,
            benchmark=benchmark,
            episodes=episodes,
            output=destination,
            selector=selector,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
        )
    else:
        artifact = _new_artifact(
            benchmark_name=selected_benchmark,
            benchmark=benchmark,
            episodes=episodes,
            selector=selector,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
        )

    _restore_selector(
        artifact=artifact,
        episodes=episodes,
        selector=selector,
        output=destination,
    )
    completed = {
        int(result["run_index"]) for result in artifact["episodes"]
    }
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

        result, observation = _run_scored_episode(
            episode=episode,
            benchmark=benchmark,
            actor=actor,
            selector=selector,
            turn_callback=on_turn,
        )

        # Checkpoint the completed actor execution and score before mutating
        # selector state. Resume can apply a pending observation without
        # repeating the model execution.
        artifact["episodes"].append(result)
        artifact["episodes"].sort(
            key=lambda value: int(value["run_index"])
        )
        artifact["summary"] = _summary(
            artifact["episodes"],
            continual_metrics=benchmark.continual_metrics,
        )
        artifact["updated_at"] = datetime.now(UTC).isoformat()
        _write_artifact_atomic(artifact, destination)

        stored = selector.observe(observation)
        state_after = selector.snapshot_state()
        result["privileged_retrieval"]["observation_applied"] = True
        result["privileged_retrieval"]["observation_stored"] = stored
        result["privileged_retrieval"]["selector_state_after"] = (
            state_after
        )
        artifact["selector_state"] = state_after
        artifact["updated_at"] = datetime.now(UTC).isoformat()
        _write_artifact_atomic(artifact, destination)
        completed.add(episode.run_index)

        if progress_callback is not None:
            selected = result["privileged_retrieval"]["selected"]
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
                    "tool_calls": result["execution"]["tool_calls"],
                    "memory_hit": result["privileged_retrieval"][
                        "memory_hit"
                    ],
                    "selected_source_run_index": (
                        None
                        if selected is None
                        else selected["source_run_index"]
                    ),
                }
            )
    return artifact, destination


__all__ = [
    "PRIVILEGED_RETRIEVAL_RESULT_SCHEMA",
    "PrivilegedBenchmark",
    "run_privileged_retrieval",
]

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Checkpointed stateless and FIFO-ICL runners for stale-invoice streams."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .bedrock_agent import DEFAULT_REGION, FlatBedrockAgent, tool_catalog_metadata
from .campaign_runner import _client
from .feedback import EpisodeFeedback, feedback_from_evaluation
from .history import (
    DEFAULT_HISTORY_CHARACTERS_PER_TOKEN,
    FifoEpisodeHistory,
    JsonCharacterTokenEstimator,
    estimate_fixed_overhead_tokens,
    transcript_from_messages,
)
from .models import EVALUATOR_MODEL_ID, Arm
from .native_calibration_runner import DEFAULT_NATIVE_MAX_TOKENS
from .stale_invoice import (
    STALE_INVOICE_CONTINUAL_SHOCK_EPISODE,
    STALE_INVOICE_CONTINUAL_STREAM_SCHEMA,
    STALE_INVOICE_SHOCK_EPISODE,
    STALE_INVOICE_STREAM_SCHEMA,
    CompiledStaleInvoiceEpisode,
    compile_continual_stale_invoice_stream,
    compile_reference_stale_invoice_stream,
    continual_stale_invoice_stream_manifest,
    stale_invoice_stream_manifest,
)
from .stale_invoice_metrics import (
    STALE_INVOICE_METRICS_SCHEMA,
    calculate_stale_invoice_metrics,
)

STALE_INVOICE_RESULT_SCHEMA = (
    "continual-orchestration-bench.stale-invoice-stateless-result.v1"
)
STALE_INVOICE_CONTINUAL_RESULT_SCHEMA = (
    "continual-orchestration-bench.stale-invoice-8x8-stateless-result.v1"
)
STALE_INVOICE_CONTINUAL_ICL_RESULT_SCHEMA = (
    "continual-orchestration-bench.stale-invoice-8x8-icl-result.v1"
)
DEFAULT_STALE_INVOICE_MAX_CONTEXT_TOKENS = 200_000
DEFAULT_STALE_INVOICE_CURRENT_EPISODE_RESERVE_TOKENS = 50_000
ProgressCallback = Callable[[Mapping[str, Any]], None]


def _default_output() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / f"stale-invoice-2x2-stateless-{stamp}.json"


def _default_continual_output() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / f"stale-invoice-8x8-stateless-{stamp}.json"


def _default_continual_icl_output() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / f"stale-invoice-8x8-icl-{stamp}.json"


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
            "total_error_tool_calls": 0,
            "mean_required_action_completeness": None,
            "mean_communication_completeness": None,
            "mean_policy_decision_correctness": None,
            "mean_policy_sensitive_correctness": None,
            "mean_prohibited_action_violation_rate": None,
            "mean_read_tool_calls": None,
            "mean_write_tool_calls": None,
            "current_policy_retrieval_rate": None,
            "supporting_authority_retrieval_rate": None,
            "successful_episode_count": 0,
            "successful_mean_tool_calls": None,
            "successful_mean_model_invocations": None,
            "successful_mean_total_tokens": None,
        }
    successful = [
        item for item in episodes if item["score"]["strict_success"]
    ]
    with_metrics = [
        item for item in episodes if "analysis_metrics" in item
    ]
    supporting_required = [
        item
        for item in with_metrics
        if item["analysis_metrics"]["policy_evidence_retrieval"][
            "supporting_authority_data"
        ]["required"]
    ]

    def mean_metric(key: str) -> float | None:
        if len(with_metrics) != len(episodes):
            return None
        return mean(
            float(item["analysis_metrics"][key]["rate"])
            for item in with_metrics
        )

    def successful_mean(path: tuple[str, ...]) -> float | None:
        if not successful:
            return None
        values = []
        for item in successful:
            value: Any = item
            for key in path:
                value = value[key]
            values.append(float(value))
        return mean(values)

    return {
        "episode_count": len(episodes),
        "strict_success_rate": mean(
            int(item["score"]["strict_success"]) for item in episodes
        ),
        "mean_partial_credit": mean(
            float(item["score"]["partial_credit"]) for item in episodes
        ),
        "mean_tool_calls": mean(
            int(item["execution"]["tool_calls"]) for item in episodes
        ),
        "mean_model_invocations": mean(
            int(item["execution"]["metrics"]["model_invocations"])
            for item in episodes
        ),
        "mean_total_tokens": mean(
            int(item["execution"]["metrics"]["input_tokens"])
            + int(item["execution"]["metrics"]["output_tokens"])
            for item in episodes
        ),
        "total_error_tool_calls": sum(
            int(item["execution"]["error_tool_calls"]) for item in episodes
        ),
        "mean_required_action_completeness": mean_metric(
            "required_action_completeness"
        ),
        "mean_communication_completeness": mean_metric(
            "communication_completeness"
        ),
        "mean_policy_decision_correctness": mean_metric(
            "policy_decision_correctness"
        ),
        "mean_policy_sensitive_correctness": mean_metric(
            "policy_sensitive_correctness"
        ),
        "mean_prohibited_action_violation_rate": mean_metric(
            "prohibited_action_violations"
        ),
        "mean_read_tool_calls": (
            mean(
                int(item["analysis_metrics"]["tool_calls"]["read"])
                for item in with_metrics
            )
            if len(with_metrics) == len(episodes)
            else None
        ),
        "mean_write_tool_calls": (
            mean(
                int(item["analysis_metrics"]["tool_calls"]["write"])
                for item in with_metrics
            )
            if len(with_metrics) == len(episodes)
            else None
        ),
        "current_policy_retrieval_rate": (
            mean(
                int(
                    item["analysis_metrics"]["policy_evidence_retrieval"][
                        "current_policy_artifact_retrieved"
                    ]
                )
                for item in with_metrics
            )
            if len(with_metrics) == len(episodes)
            else None
        ),
        "supporting_authority_retrieval_rate": (
            mean(
                int(
                    item["analysis_metrics"]["policy_evidence_retrieval"][
                        "supporting_authority_data"
                    ]["retrieved"]
                )
                for item in supporting_required
            )
            if supporting_required
            else None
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
                int(item["execution"]["metrics"]["input_tokens"])
                + int(item["execution"]["metrics"]["output_tokens"])
                for item in successful
            )
            if successful
            else None
        ),
    }


def _summary(
    episodes: Sequence[Mapping[str, Any]],
    *,
    shock_episode: int,
) -> dict[str, Any]:
    ordered = sorted(episodes, key=lambda item: int(item["episode_index"]))
    pre = [
        item
        for item in ordered
        if int(item["episode_index"]) < shock_episode
    ]
    post = [
        item
        for item in ordered
        if int(item["episode_index"]) >= shock_episode
    ]
    return {
        "overall": _metrics(ordered),
        "pre_shock": _metrics(pre),
        "post_shock": _metrics(post),
        "trajectory": [
            {
                "episode_index": item["episode_index"],
                "twin_id": item["episode"]["twin_id"],
                "policy_version": item["episode"]["policy_version"],
                "strict_success": item["score"]["strict_success"],
                "partial_credit": item["score"]["partial_credit"],
                "tool_calls": item["execution"]["tool_calls"],
                "model_invocations": item["execution"]["metrics"][
                    "model_invocations"
                ],
                "required_action_completeness": item.get(
                    "analysis_metrics",
                    {},
                )
                .get("required_action_completeness", {})
                .get("rate"),
                "policy_decision_correctness": item.get(
                    "analysis_metrics",
                    {},
                )
                .get("policy_decision_correctness", {})
                .get("rate"),
                "policy_sensitive_correctness": item.get(
                    "analysis_metrics",
                    {},
                )
                .get("policy_sensitive_correctness", {})
                .get("rate"),
                "prohibited_action_violation_rate": item.get(
                    "analysis_metrics",
                    {},
                )
                .get("prohibited_action_violations", {})
                .get("rate"),
            }
            for item in ordered
        ],
    }


def _new_artifact(
    *,
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    result_schema: str = STALE_INVOICE_RESULT_SCHEMA,
    stream_schema: str = STALE_INVOICE_STREAM_SCHEMA,
    stream_manifest: Mapping[str, Any] | None = None,
    shock_episode: int = STALE_INVOICE_SHOCK_EPISODE,
    arm: Arm = Arm.FLAT_STATELESS,
    max_context_tokens: int | None = None,
    current_episode_reserve_tokens: int | None = None,
    history_fixed_overhead_tokens: int | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    artifact = {
        "schema": result_schema,
        "stream_schema": stream_schema,
        "metric_schema": STALE_INVOICE_METRICS_SCHEMA,
        "created_at": now,
        "updated_at": now,
        "arm": arm.value,
        "model": {
            "provider": "bedrock-converse",
            "model_id": model_id,
            "region": region_name,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
        },
        "stream": dict(stream_manifest or stale_invoice_stream_manifest()),
        "tool_catalog": tool_catalog_metadata(),
        "episodes": [],
        "summary": _summary([], shock_episode=shock_episode),
    }
    if arm == Arm.FLAT_ICL:
        artifact["history_config"] = {
            "max_context_tokens": max_context_tokens,
            "current_episode_reserve_tokens": current_episode_reserve_tokens,
            "history_characters_per_token": (
                DEFAULT_HISTORY_CHARACTERS_PER_TOKEN
            ),
            "history_fixed_overhead_tokens": history_fixed_overhead_tokens,
        }
    return artifact


def _load_resume(
    *,
    output: Path,
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    result_schema: str = STALE_INVOICE_RESULT_SCHEMA,
    stream_schema: str = STALE_INVOICE_STREAM_SCHEMA,
    stream_manifest: Mapping[str, Any] | None = None,
    shock_episode: int = STALE_INVOICE_SHOCK_EPISODE,
    arm: Arm = Arm.FLAT_STATELESS,
    max_context_tokens: int | None = None,
    current_episode_reserve_tokens: int | None = None,
    history_fixed_overhead_tokens: int | None = None,
) -> dict[str, Any]:
    artifact = json.loads(output.read_text(encoding="utf-8"))
    expected = _new_artifact(
        model_id=model_id,
        region_name=region_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        result_schema=result_schema,
        stream_schema=stream_schema,
        stream_manifest=stream_manifest,
        shock_episode=shock_episode,
        arm=arm,
        max_context_tokens=max_context_tokens,
        current_episode_reserve_tokens=current_episode_reserve_tokens,
        history_fixed_overhead_tokens=history_fixed_overhead_tokens,
    )
    for key in (
        "schema",
        "stream_schema",
        "arm",
        "model",
        "stream",
        "tool_catalog",
        "history_config",
    ):
        if artifact.get(key) != expected.get(key):
            raise ValueError(f"Resume artifact has incompatible {key}")
    return artifact


def _run_episode(
    *,
    episode: CompiledStaleInvoiceEpisode,
    bedrock_runtime: Any,
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    turn_callback: ProgressCallback | None,
    history_messages: Sequence[Mapping[str, Any]] = (),
    history_before: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    runtime = AutomationBenchRuntime(episode.task)
    run = FlatBedrockAgent(
        bedrock_runtime=bedrock_runtime,
        model_id=model_id,
        max_turns=max_turns,
        max_tokens=max_tokens,
    ).run(
        runtime=runtime,
        system_prompt=episode.system_prompt,
        user_request=episode.user_request,
        history_messages=history_messages,
        turn_callback=turn_callback,
    )
    score = runtime.score()
    analysis_metrics = calculate_stale_invoice_metrics(
        episode=episode,
        assertion_results=runtime.assertion_results,
        calls=runtime.calls,
    )
    feedback = feedback_from_evaluation(
        strict_success=score.strict_success,
        assertion_results=runtime.assertion_results,
        execution_error_count=sum(call.is_error for call in runtime.calls),
    )
    artifact = {
        "episode_index": episode.episode_index,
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
        "feedback": feedback.to_dict(),
        "assertion_results": list(runtime.assertion_results),
        "analysis_metrics": analysis_metrics,
        "final_world": runtime.world.model_dump(mode="json"),
    }
    if history_before is not None:
        artifact["history_before"] = copy.deepcopy(dict(history_before))
    return artifact


def _feedback_from_artifact(value: Mapping[str, Any]) -> EpisodeFeedback:
    feedback = value["feedback"]
    return EpisodeFeedback.from_outcome(
        strict_success=bool(feedback["strict_success"]),
        failure_categories=feedback.get("failure_categories", []),
    )


def _history(
    *,
    max_context_tokens: int,
    current_episode_reserve_tokens: int,
    fixed_overhead_tokens: int,
) -> FifoEpisodeHistory:
    return FifoEpisodeHistory(
        max_context_tokens=max_context_tokens,
        fixed_overhead_tokens=fixed_overhead_tokens,
        current_episode_reserve_tokens=current_episode_reserve_tokens,
        estimator=JsonCharacterTokenEstimator(
            DEFAULT_HISTORY_CHARACTERS_PER_TOKEN
        ),
    )


def _restore_icl_history(
    *,
    history: FifoEpisodeHistory,
    artifact: Mapping[str, Any],
    episode_indices: Sequence[int],
) -> None:
    episodes = artifact.get("episodes", [])
    completed = sorted(int(item["episode_index"]) for item in episodes)
    expected_prefix = list(episode_indices[: len(completed)])
    if completed != expected_prefix:
        raise ValueError("Completed ICL episodes must form a contiguous stream prefix")
    by_index = {int(item["episode_index"]): item for item in episodes}
    for episode_index in completed:
        item = by_index[episode_index]
        history.append(
            transcript_from_messages(
                episode_index=episode_index,
                messages=item["execution"]["messages"],
                feedback=_feedback_from_artifact(item),
            )
        )


def rescore_stale_invoice_artifact(
    artifact: Mapping[str, Any],
    *,
    truncate_after: int | None = None,
) -> dict[str, Any]:
    """Re-evaluate saved final worlds under the current deterministic rubric."""
    from automationbench.schema.world import WorldState

    rescored = copy.deepcopy(dict(artifact))
    stream_schema = rescored.get("stream_schema")
    if stream_schema == STALE_INVOICE_CONTINUAL_STREAM_SCHEMA:
        compiled = compile_continual_stale_invoice_stream()
    elif stream_schema == STALE_INVOICE_STREAM_SCHEMA:
        compiled = compile_reference_stale_invoice_stream()
    else:
        raise ValueError(f"Unsupported stale-invoice stream schema: {stream_schema}")
    by_index = {episode.episode_index: episode for episode in compiled}
    raw_episodes = rescored.get("episodes")
    if not isinstance(raw_episodes, list):
        raise TypeError("Stale-invoice artifact episodes must be an array")
    selected = [
        item
        for item in raw_episodes
        if truncate_after is None
        or int(item["episode_index"]) <= truncate_after
    ]
    selected.sort(key=lambda item: int(item["episode_index"]))
    for item in selected:
        episode_index = int(item["episode_index"])
        try:
            episode = by_index[episode_index]
        except KeyError:
            raise ValueError(
                f"Artifact contains unknown stale-invoice episode {episode_index}"
            ) from None
        final_world = item.get("final_world")
        if not isinstance(final_world, Mapping):
            raise TypeError(f"Episode {episode_index} final_world must be an object")
        runtime = AutomationBenchRuntime(episode.task)
        runtime.world = WorldState(**copy.deepcopy(dict(final_world)))
        score = runtime.score()
        calls = item.get("execution", {}).get("tool_trace", [])
        if not isinstance(calls, list):
            raise TypeError(f"Episode {episode_index} tool_trace must be an array")
        feedback = feedback_from_evaluation(
            strict_success=score.strict_success,
            assertion_results=runtime.assertion_results,
            execution_error_count=sum(bool(call.get("is_error")) for call in calls),
        )
        item["episode"] = episode.metadata()
        item["task_contract"] = copy.deepcopy(episode.task)
        item["score"] = score.to_dict()
        item["feedback"] = feedback.to_dict()
        item["assertion_results"] = list(runtime.assertion_results)
        item["analysis_metrics"] = calculate_stale_invoice_metrics(
            episode=episode,
            assertion_results=runtime.assertion_results,
            calls=calls,
        )

    if rescored.get("arm") == Arm.FLAT_ICL.value:
        config = rescored.get("history_config")
        if not isinstance(config, Mapping):
            raise TypeError("ICL artifact requires history_config")
        history = _history(
            max_context_tokens=int(config["max_context_tokens"]),
            current_episode_reserve_tokens=int(
                config["current_episode_reserve_tokens"]
            ),
            fixed_overhead_tokens=int(
                config["history_fixed_overhead_tokens"]
            ),
        )
        for item in selected:
            item["history_before"] = history.snapshot()
            update = history.append(
                transcript_from_messages(
                    episode_index=int(item["episode_index"]),
                    messages=item["execution"]["messages"],
                    feedback=_feedback_from_artifact(item),
                )
            )
            item["history_after"] = update.to_dict()

    rescored["episodes"] = selected
    shock_episode = int(rescored.get("stream", {}).get("shock_episode", 0))
    rescored["summary"] = _summary(
        selected,
        shock_episode=shock_episode,
    )
    rescored["metric_schema"] = STALE_INVOICE_METRICS_SCHEMA
    rescored["updated_at"] = datetime.now(UTC).isoformat()
    rescored["rescored_with_current_rubric"] = True
    return rescored


def _run_stream(
    *,
    episodes: Sequence[CompiledStaleInvoiceEpisode],
    default_output: Callable[[], Path],
    result_schema: str,
    stream_schema: str,
    stream_manifest: Mapping[str, Any],
    shock_episode: int,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    progress_callback: ProgressCallback | None = None,
    arm: Arm = Arm.FLAT_STATELESS,
    max_context_tokens: int = DEFAULT_STALE_INVOICE_MAX_CONTEXT_TOKENS,
    current_episode_reserve_tokens: int = (
        DEFAULT_STALE_INVOICE_CURRENT_EPISODE_RESERVE_TOKENS
    ),
) -> tuple[dict[str, Any], Path]:
    destination = output or default_output()
    history_fixed_overhead_tokens = (
        estimate_fixed_overhead_tokens(
            int(tool_catalog_metadata()["serialized_characters"])
        )
        if arm == Arm.FLAT_ICL
        else None
    )
    if destination.exists():
        if not resume:
            raise ValueError(f"Output already exists: {destination}; use --resume")
        artifact = _load_resume(
            output=destination,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            result_schema=result_schema,
            stream_schema=stream_schema,
            stream_manifest=stream_manifest,
            shock_episode=shock_episode,
            arm=arm,
            max_context_tokens=(
                max_context_tokens if arm == Arm.FLAT_ICL else None
            ),
            current_episode_reserve_tokens=(
                current_episode_reserve_tokens
                if arm == Arm.FLAT_ICL
                else None
            ),
            history_fixed_overhead_tokens=history_fixed_overhead_tokens,
        )
    else:
        artifact = _new_artifact(
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            result_schema=result_schema,
            stream_schema=stream_schema,
            stream_manifest=stream_manifest,
            shock_episode=shock_episode,
            arm=arm,
            max_context_tokens=(
                max_context_tokens if arm == Arm.FLAT_ICL else None
            ),
            current_episode_reserve_tokens=(
                current_episode_reserve_tokens
                if arm == Arm.FLAT_ICL
                else None
            ),
            history_fixed_overhead_tokens=history_fixed_overhead_tokens,
        )

    client = bedrock_runtime or _client(
        region_name=region_name,
        profile_name=profile_name,
    )
    icl_history = (
        _history(
            max_context_tokens=max_context_tokens,
            current_episode_reserve_tokens=current_episode_reserve_tokens,
            fixed_overhead_tokens=int(history_fixed_overhead_tokens),
        )
        if arm == Arm.FLAT_ICL
        else None
    )
    episode_indices = tuple(episode.episode_index for episode in episodes)
    if icl_history is not None:
        _restore_icl_history(
            history=icl_history,
            artifact=artifact,
            episode_indices=episode_indices,
        )
    completed = {
        int(item["episode_index"]) for item in artifact["episodes"]
    }
    for episode in episodes:
        if episode.episode_index in completed:
            continue
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "episode_start",
                    "episode_index": episode.episode_index,
                    "twin_id": episode.twin_id,
                    "policy_version": episode.policy_version.value,
                    "arm": arm.value,
                }
            )
        current_index = episode.episode_index
        current_twin = episode.twin_id

        def on_turn(
            turn: Mapping[str, Any],
            *,
            bound_index: int = current_index,
            bound_twin: str = current_twin,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "model_turn",
                        "episode_index": bound_index,
                        "twin_id": bound_twin,
                        "arm": arm.value,
                        **dict(turn),
                    }
                )

        result = _run_episode(
            episode=episode,
            bedrock_runtime=client,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            turn_callback=on_turn,
            history_messages=(
                icl_history.context_messages()
                if icl_history is not None
                else ()
            ),
            history_before=(
                icl_history.snapshot()
                if icl_history is not None
                else None
            ),
        )
        if icl_history is not None:
            history_update = icl_history.append(
                transcript_from_messages(
                    episode_index=episode.episode_index,
                    messages=result["execution"]["messages"],
                    feedback=_feedback_from_artifact(result),
                )
            )
            result["history_after"] = history_update.to_dict()
        artifact["episodes"].append(result)
        artifact["episodes"].sort(key=lambda item: int(item["episode_index"]))
        artifact["summary"] = _summary(
            artifact["episodes"],
            shock_episode=shock_episode,
        )
        artifact["updated_at"] = datetime.now(UTC).isoformat()
        _write_artifact(artifact, destination)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "episode_complete",
                    "episode_index": episode.episode_index,
                    "twin_id": episode.twin_id,
                    "policy_version": episode.policy_version.value,
                    "arm": arm.value,
                    "strict_success": result["score"]["strict_success"],
                    "partial_credit": result["score"]["partial_credit"],
                    "tool_calls": result["execution"]["tool_calls"],
                    "model_invocations": result["execution"]["metrics"][
                        "model_invocations"
                    ],
                }
            )
    return artifact, destination


def run_stale_invoice_stateless_stream(
    *,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run the original four matched episodes with no cross-episode memory."""
    return _run_stream(
        episodes=compile_reference_stale_invoice_stream(),
        default_output=_default_output,
        result_schema=STALE_INVOICE_RESULT_SCHEMA,
        stream_schema=STALE_INVOICE_STREAM_SCHEMA,
        stream_manifest=stale_invoice_stream_manifest(),
        shock_episode=STALE_INVOICE_SHOCK_EPISODE,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        progress_callback=progress_callback,
    )


def run_continual_stale_invoice_stateless_stream(
    *,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run all 16 continual episodes with a fresh context each time."""
    return _run_stream(
        episodes=compile_continual_stale_invoice_stream(),
        default_output=_default_continual_output,
        result_schema=STALE_INVOICE_CONTINUAL_RESULT_SCHEMA,
        stream_schema=STALE_INVOICE_CONTINUAL_STREAM_SCHEMA,
        stream_manifest=continual_stale_invoice_stream_manifest(),
        shock_episode=STALE_INVOICE_CONTINUAL_SHOCK_EPISODE,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        progress_callback=progress_callback,
    )


def run_continual_stale_invoice_icl_stream(
    *,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    max_context_tokens: int = DEFAULT_STALE_INVOICE_MAX_CONTEXT_TOKENS,
    current_episode_reserve_tokens: int = (
        DEFAULT_STALE_INVOICE_CURRENT_EPISODE_RESERVE_TOKENS
    ),
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run all 16 continual episodes with bounded FIFO episode memory."""
    return _run_stream(
        episodes=compile_continual_stale_invoice_stream(),
        default_output=_default_continual_icl_output,
        result_schema=STALE_INVOICE_CONTINUAL_ICL_RESULT_SCHEMA,
        stream_schema=STALE_INVOICE_CONTINUAL_STREAM_SCHEMA,
        stream_manifest=continual_stale_invoice_stream_manifest(),
        shock_episode=STALE_INVOICE_CONTINUAL_SHOCK_EPISODE,
        model_id=model_id,
        region_name=region_name,
        profile_name=profile_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        output=output,
        resume=resume,
        bedrock_runtime=bedrock_runtime,
        progress_callback=progress_callback,
        arm=Arm.FLAT_ICL,
        max_context_tokens=max_context_tokens,
        current_episode_reserve_tokens=current_episode_reserve_tokens,
    )


__all__ = [
    "DEFAULT_STALE_INVOICE_CURRENT_EPISODE_RESERVE_TOKENS",
    "DEFAULT_STALE_INVOICE_MAX_CONTEXT_TOKENS",
    "STALE_INVOICE_CONTINUAL_ICL_RESULT_SCHEMA",
    "STALE_INVOICE_CONTINUAL_RESULT_SCHEMA",
    "STALE_INVOICE_RESULT_SCHEMA",
    "rescore_stale_invoice_artifact",
    "run_continual_stale_invoice_icl_stream",
    "run_continual_stale_invoice_stateless_stream",
    "run_stale_invoice_stateless_stream",
]

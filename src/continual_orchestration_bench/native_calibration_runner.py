# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Checkpointed flat-stateless runner for the hard native task slice."""

from __future__ import annotations

import copy
import json
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .bedrock_agent import DEFAULT_REGION, FlatBedrockAgent, tool_catalog_metadata
from .campaign_runner import _client
from .families import EXPOSED_MCPS
from .feedback import feedback_from_evaluation
from .models import EVALUATOR_MODEL_ID, Arm
from .native_calibration import (
    AUTOMATIONBENCH_REVISION,
    CALIBRATION_SLICE_ID,
    HARD_NATIVE_TASKS,
    NativeCalibrationEpisode,
    load_hard_native_slice,
)

NATIVE_CALIBRATION_RESULT_SCHEMA = (
    "continual-orchestration-bench.native-calibration-result.v1"
)
DEFAULT_NATIVE_MAX_TOKENS = 16_384
ProgressCallback = Callable[[Mapping[str, Any]], None]


def _default_output() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / f"{CALIBRATION_SLICE_ID}-stateless-{stamp}.json"


def _write_artifact(artifact: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _summary(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not episodes:
        return {
            "episode_count": 0,
            "strict_success_rate": None,
            "mean_partial_credit": None,
            "mean_tool_calls": None,
            "mean_model_invocations": None,
            "mean_total_tokens": None,
            "total_error_tool_calls": 0,
            "by_domain": {},
        }

    def metrics(values: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "episode_count": len(values),
            "strict_success_rate": mean(
                int(item["score"]["strict_success"]) for item in values
            ),
            "mean_partial_credit": mean(
                float(item["score"]["partial_credit"]) for item in values
            ),
            "mean_tool_calls": mean(
                int(item["execution"]["tool_calls"]) for item in values
            ),
            "mean_model_invocations": mean(
                int(item["execution"]["metrics"]["model_invocations"])
                for item in values
            ),
            "mean_total_tokens": mean(
                int(item["execution"]["metrics"]["input_tokens"])
                + int(item["execution"]["metrics"]["output_tokens"])
                for item in values
            ),
            "total_error_tool_calls": sum(
                int(item["execution"]["error_tool_calls"]) for item in values
            ),
        }

    by_domain: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for episode in episodes:
        by_domain[str(episode["episode"]["domain"])].append(episode)
    return {
        **metrics(episodes),
        "by_domain": {
            domain: metrics(values) for domain, values in sorted(by_domain.items())
        },
    }


def _new_artifact(
    *,
    task_names: Sequence[str],
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    exposed_mcps: Sequence[str],
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    return {
        "schema": NATIVE_CALIBRATION_RESULT_SCHEMA,
        "slice_id": CALIBRATION_SLICE_ID,
        "automationbench_revision": AUTOMATIONBENCH_REVISION,
        "created_at": now,
        "updated_at": now,
        "arm": Arm.FLAT_STATELESS.value,
        "model": {
            "provider": "bedrock-converse",
            "model_id": model_id,
            "region": region_name,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
        },
        "task_names": list(task_names),
        "tool_catalog": tool_catalog_metadata(exposed_mcps),
        "episodes": [],
        "summary": _summary([]),
    }


def _load_resume(
    *,
    output: Path,
    task_names: Sequence[str],
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    exposed_mcps: Sequence[str],
) -> dict[str, Any]:
    artifact = json.loads(output.read_text(encoding="utf-8"))
    expected = _new_artifact(
        task_names=task_names,
        model_id=model_id,
        region_name=region_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
        exposed_mcps=exposed_mcps,
    )
    for key in ("schema", "slice_id", "automationbench_revision", "arm"):
        if artifact.get(key) != expected[key]:
            raise ValueError(f"Resume artifact has incompatible {key}")
    if artifact.get("model") != expected["model"]:
        raise ValueError("Resume artifact has incompatible model configuration")
    if artifact.get("task_names") != expected["task_names"]:
        raise ValueError("Resume artifact has incompatible task selection")
    if artifact.get("tool_catalog") != expected["tool_catalog"]:
        raise ValueError("Resume artifact has incompatible tool catalog")
    return artifact


def _run_episode(
    *,
    episode: NativeCalibrationEpisode,
    episode_index: int,
    bedrock_runtime: Any,
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    exposed_mcps: Sequence[str],
    turn_callback: ProgressCallback | None,
) -> dict[str, Any]:
    runtime = AutomationBenchRuntime(
        episode.task,
        exposed_mcps=exposed_mcps,
    )
    agent = FlatBedrockAgent(
        bedrock_runtime=bedrock_runtime,
        model_id=model_id,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    run = agent.run(
        runtime=runtime,
        system_prompt=episode.system_prompt,
        user_request=episode.user_request,
        turn_callback=turn_callback,
    )
    score = runtime.score()
    feedback = feedback_from_evaluation(
        strict_success=score.strict_success,
        assertion_results=runtime.assertion_results,
        execution_error_count=sum(call.is_error for call in runtime.calls),
    )
    return {
        "episode_index": episode_index,
        "episode": episode.metadata(exposed_mcps),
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
        "final_world": runtime.world.model_dump(mode="json"),
    }


def run_hard_native_calibration(
    *,
    task_names: Sequence[str] = HARD_NATIVE_TASKS,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = DEFAULT_NATIVE_MAX_TOKENS,
    output: Path | None = None,
    resume: bool = False,
    exposed_mcps: Sequence[str] = EXPOSED_MCPS,
    bedrock_runtime: Any | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run one fresh stateless Sonnet trajectory over the selected native tasks."""
    selected = tuple(str(name) for name in task_names)
    selected_mcps = tuple(dict.fromkeys(exposed_mcps))
    episodes = load_hard_native_slice(selected)
    destination = output or _default_output()
    if destination.exists():
        if not resume:
            raise ValueError(f"Output already exists: {destination}; use --resume")
        artifact = _load_resume(
            output=destination,
            task_names=selected,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            exposed_mcps=selected_mcps,
        )
    else:
        artifact = _new_artifact(
            task_names=selected,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            exposed_mcps=selected_mcps,
        )

    client = bedrock_runtime or _client(
        region_name=region_name,
        profile_name=profile_name,
    )
    completed = {
        str(item["episode"]["task_name"]) for item in artifact["episodes"]
    }
    for episode_index, episode in enumerate(episodes):
        if episode.task_name in completed:
            continue
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "episode_start",
                    "episode_index": episode_index,
                    "task_name": episode.task_name,
                }
            )

        current_index = episode_index
        current_task_name = episode.task_name

        def on_turn(
            turn: Mapping[str, Any],
            *,
            bound_index: int = current_index,
            bound_task_name: str = current_task_name,
        ) -> None:
            if progress_callback is not None:
                progress_callback(
                    {
                        "event": "model_turn",
                        "episode_index": bound_index,
                        "task_name": bound_task_name,
                        **dict(turn),
                    }
                )

        result = _run_episode(
            episode=episode,
            episode_index=episode_index,
            bedrock_runtime=client,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            exposed_mcps=selected_mcps,
            turn_callback=on_turn,
        )
        artifact["episodes"].append(result)
        artifact["episodes"].sort(key=lambda item: int(item["episode_index"]))
        artifact["summary"] = _summary(artifact["episodes"])
        artifact["updated_at"] = datetime.now(UTC).isoformat()
        _write_artifact(artifact, destination)
        if progress_callback is not None:
            progress_callback(
                {
                    "event": "episode_complete",
                    "episode_index": episode_index,
                    "task_name": episode.task_name,
                    "strict_success": result["score"]["strict_success"],
                    "partial_credit": result["score"]["partial_credit"],
                    "tool_calls": result["execution"]["tool_calls"],
                    "model_invocations": result["execution"]["metrics"][
                        "model_invocations"
                    ],
                }
            )
    return artifact, destination

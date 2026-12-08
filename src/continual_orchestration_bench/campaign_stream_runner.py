# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Paired stateless and FIFO-ICL runner for the campaign stream."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from .bedrock_agent import tool_catalog_metadata
from .campaign import compile_campaign_episode
from .campaign_runner import _client, evaluate_campaign_episode
from .campaign_stream import (
    CampaignStream,
    campaign_stream_metadata,
    validate_campaign_surfaces,
)
from .feedback import EpisodeFeedback
from .history import (
    DEFAULT_HISTORY_CHARACTERS_PER_TOKEN,
    FifoEpisodeHistory,
    JsonCharacterTokenEstimator,
    estimate_fixed_overhead_tokens,
    transcript_from_messages,
)
from .models import EVALUATOR_MODEL_ID, Arm, PolicyVersion

CAMPAIGN_RESULT_SCHEMA = "continual-orchestration-bench.campaign-result.v1"
DEFAULT_MAX_CONTEXT_TOKENS = 200_000
DEFAULT_CURRENT_EPISODE_RESERVE_TOKENS = 50_000


def _default_output() -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / f"campaign-continual-{stamp}.json"


def _write_artifact(artifact: Mapping[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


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
        current_episode_reserve_tokens=(current_episode_reserve_tokens),
        estimator=JsonCharacterTokenEstimator(
            DEFAULT_HISTORY_CHARACTERS_PER_TOKEN
        ),
    )


def _arm_summary(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    ordered = sorted(
        episodes,
        key=lambda value: int(value["episode"]["variant_index"]),
    )
    if not ordered:
        return {
            "episode_count": 0,
            "strict_success_rate": None,
            "mean_tool_calls": None,
            "mean_total_tokens": None,
            "trajectory": [],
        }

    def _group(policy: str) -> list[Mapping[str, Any]]:
        return [episode for episode in ordered if episode["episode"]["policy_version"] == policy]

    def _rate(values: Sequence[Mapping[str, Any]]) -> float | None:
        if not values:
            return None
        return sum(bool(value["score"]["strict_success"]) for value in values) / len(values)

    def _mean_calls(
        values: Sequence[Mapping[str, Any]],
    ) -> float | None:
        if not values:
            return None
        return mean(int(value["execution"]["tool_calls"]) for value in values)

    stable = _group(PolicyVersion.A.value)
    shocked = _group(PolicyVersion.B.value)
    return {
        "episode_count": len(ordered),
        "strict_success_rate": _rate(ordered),
        "policy_a_success_rate": _rate(stable),
        "policy_b_success_rate": _rate(shocked),
        "mean_tool_calls": _mean_calls(ordered),
        "policy_a_mean_tool_calls": _mean_calls(stable),
        "policy_b_mean_tool_calls": _mean_calls(shocked),
        "mean_total_tokens": mean(
            int(value["execution"]["metrics"]["input_tokens"])
            + int(value["execution"]["metrics"]["output_tokens"])
            for value in ordered
        ),
        "total_model_invocations": sum(
            int(value["execution"]["metrics"]["model_invocations"]) for value in ordered
        ),
        "total_error_tool_calls": sum(
            int(value["execution"]["error_tool_calls"]) for value in ordered
        ),
        "trajectory": [
            {
                "episode_index": value["episode"]["variant_index"],
                "policy_version": value["episode"]["policy_version"],
                "strict_success": value["score"]["strict_success"],
                "partial_credit": value["score"]["partial_credit"],
                "tool_calls": value["execution"]["tool_calls"],
                "model_invocations": value["execution"]["metrics"]["model_invocations"],
                "input_tokens": value["execution"]["metrics"]["input_tokens"],
                "output_tokens": value["execution"]["metrics"]["output_tokens"],
            }
            for value in ordered
        ],
    }


def _paired_summary(arms: Mapping[str, Any]) -> dict[str, Any]:
    stateless = {
        int(item["episode"]["variant_index"]): item
        for item in arms.get(Arm.FLAT_STATELESS.value, {}).get("episodes", [])
    }
    icl = {
        int(item["episode"]["variant_index"]): item
        for item in arms.get(Arm.FLAT_ICL.value, {}).get("episodes", [])
    }
    paired_indices = sorted(set(stateless) & set(icl))
    if not paired_indices:
        return {"paired_episode_count": 0}
    return {
        "paired_episode_count": len(paired_indices),
        "icl_strict_success_gain": mean(
            int(icl[index]["score"]["strict_success"])
            - int(stateless[index]["score"]["strict_success"])
            for index in paired_indices
        ),
        "icl_mean_tool_call_delta": mean(
            int(icl[index]["execution"]["tool_calls"])
            - int(stateless[index]["execution"]["tool_calls"])
            for index in paired_indices
        ),
        "paired_indices": paired_indices,
    }


def _refresh_summaries(artifact: dict[str, Any]) -> None:
    for arm_value in artifact["arms"].values():
        arm_value["summary"] = _arm_summary(arm_value["episodes"])
    artifact["paired_summary"] = _paired_summary(artifact["arms"])
    artifact["updated_at"] = datetime.now(UTC).isoformat()


def _new_artifact(
    *,
    stream: CampaignStream,
    arms: Sequence[Arm],
    episode_indices: Sequence[int],
    model_id: str,
    region_name: str,
    max_turns: int,
    max_tokens: int,
    max_context_tokens: int,
    current_episode_reserve_tokens: int,
    history_fixed_overhead_tokens: int,
) -> dict[str, Any]:
    created_at = datetime.now(UTC).isoformat()
    return {
        "schema": CAMPAIGN_RESULT_SCHEMA,
        "created_at": created_at,
        "updated_at": created_at,
        "stream": stream.to_dict(),
        "stream_metadata": campaign_stream_metadata(stream),
        "config": {
            "arms": [arm.value for arm in arms],
            "episode_indices": list(episode_indices),
            "model_id": model_id,
            "region_name": region_name,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
            "max_context_tokens": max_context_tokens,
            "current_episode_reserve_tokens": (current_episode_reserve_tokens),
            "history_characters_per_token": (
                DEFAULT_HISTORY_CHARACTERS_PER_TOKEN
            ),
            "history_fixed_overhead_tokens": history_fixed_overhead_tokens,
        },
        "arms": {arm.value: {"episodes": [], "summary": {}} for arm in arms},
        "paired_summary": {},
        "errors": [],
    }


def _load_resume(
    *,
    output: Path,
    stream: CampaignStream,
    arms: Sequence[Arm],
    episode_indices: Sequence[int],
    model_id: str,
    history_fixed_overhead_tokens: int,
) -> dict[str, Any]:
    artifact = json.loads(output.read_text(encoding="utf-8"))
    if artifact.get("schema") != CAMPAIGN_RESULT_SCHEMA:
        raise ValueError("Resume artifact has an unsupported schema")
    if artifact.get("stream") != stream.to_dict():
        raise ValueError("Resume artifact uses a different campaign stream")
    config = artifact.get("config", {})
    if config.get("arms") != [arm.value for arm in arms]:
        raise ValueError("Resume artifact uses different arms")
    if config.get("episode_indices") != list(episode_indices):
        raise ValueError("Resume artifact uses different episodes")
    expected = {
        "model_id": model_id,
        "history_characters_per_token": (
            DEFAULT_HISTORY_CHARACTERS_PER_TOKEN
        ),
        "history_fixed_overhead_tokens": history_fixed_overhead_tokens,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Resume artifact uses different {key}")
    return artifact


def _restore_icl_history(
    *,
    history: FifoEpisodeHistory,
    artifact: Mapping[str, Any],
    episode_indices: Sequence[int],
) -> None:
    episodes = artifact["arms"].get(Arm.FLAT_ICL.value, {}).get("episodes", [])
    completed = sorted(int(item["episode"]["variant_index"]) for item in episodes)
    expected_prefix = list(episode_indices[: len(completed)])
    if completed != expected_prefix:
        raise ValueError("Completed ICL episodes must form a contiguous stream prefix")
    by_index = {int(item["episode"]["variant_index"]): item for item in episodes}
    for episode_index in completed:
        item = by_index[episode_index]
        history.append(
            transcript_from_messages(
                episode_index=episode_index,
                messages=item["execution"]["messages"],
                feedback=_feedback_from_artifact(item),
            )
        )


def run_campaign_continual_stream(
    *,
    stream: CampaignStream,
    arms: Sequence[Arm] = (
        Arm.FLAT_STATELESS,
        Arm.FLAT_ICL,
    ),
    episode_indices: Sequence[int] | None = None,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = "us-east-1",
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = 8192,
    max_context_tokens: int = DEFAULT_MAX_CONTEXT_TOKENS,
    current_episode_reserve_tokens: int = (DEFAULT_CURRENT_EPISODE_RESERVE_TOKENS),
    output: Path | None = None,
    resume: bool = False,
    bedrock_runtime: Any | None = None,
) -> tuple[dict[str, Any], Path]:
    """Run paired episodes, checkpointing after every completed arm."""
    validate_campaign_surfaces(stream)
    normalized_arms = tuple(Arm(arm) for arm in arms)
    if not normalized_arms or len(set(normalized_arms)) != len(normalized_arms):
        raise ValueError("Campaign run arms must be unique and non-empty")
    selected = tuple(range(len(stream.episodes)) if episode_indices is None else episode_indices)
    if (
        not selected
        or tuple(sorted(set(selected))) != selected
        or any(index < 0 or index >= len(stream.episodes) for index in selected)
    ):
        raise ValueError("episode_indices must be unique, increasing, and in range")

    history_fixed_overhead_tokens = estimate_fixed_overhead_tokens(
        int(tool_catalog_metadata()["serialized_characters"])
    )
    destination = output or _default_output()
    if destination.exists() and not resume:
        raise FileExistsError(f"Result already exists; use resume=True: {destination}")
    artifact = (
        _load_resume(
            output=destination,
            stream=stream,
            arms=normalized_arms,
            episode_indices=selected,
            model_id=model_id,
            history_fixed_overhead_tokens=history_fixed_overhead_tokens,
        )
        if resume and destination.exists()
        else _new_artifact(
            stream=stream,
            arms=normalized_arms,
            episode_indices=selected,
            model_id=model_id,
            region_name=region_name,
            max_turns=max_turns,
            max_tokens=max_tokens,
            max_context_tokens=max_context_tokens,
            current_episode_reserve_tokens=(current_episode_reserve_tokens),
            history_fixed_overhead_tokens=history_fixed_overhead_tokens,
        )
    )
    runtime_client = bedrock_runtime or _client(
        region_name=region_name,
        profile_name=profile_name,
    )
    icl_history = (
        _history(
            max_context_tokens=max_context_tokens,
            current_episode_reserve_tokens=(current_episode_reserve_tokens),
            fixed_overhead_tokens=history_fixed_overhead_tokens,
        )
        if Arm.FLAT_ICL in normalized_arms
        else None
    )
    if icl_history is not None:
        _restore_icl_history(
            history=icl_history,
            artifact=artifact,
            episode_indices=selected,
        )

    completed = {
        arm.value: {
            int(item["episode"]["variant_index"])
            for item in artifact["arms"][arm.value]["episodes"]
        }
        for arm in normalized_arms
    }
    for episode_index in selected:
        surface = stream.episodes[episode_index]
        policy_version = (
            PolicyVersion.A if episode_index < stream.shock_episode else PolicyVersion.B
        )
        episode = compile_campaign_episode(
            variant_index=episode_index,
            policy_version=policy_version,
            surface=surface,
        )
        for arm in normalized_arms:
            if episode_index in completed[arm.value]:
                continue
            history_messages: Sequence[Mapping[str, Any]] = ()
            history_before = None
            if arm == Arm.FLAT_ICL:
                if icl_history is None:
                    raise RuntimeError("ICL history was not initialized")
                history_messages = icl_history.context_messages()
                history_before = icl_history.snapshot()
            try:
                result = evaluate_campaign_episode(
                    episode=episode,
                    arm=arm,
                    bedrock_runtime=runtime_client,
                    model_id=model_id,
                    region_name=region_name,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    history_messages=history_messages,
                    history_before=history_before,
                )
                episode_artifact = result.artifact
                if arm == Arm.FLAT_ICL:
                    history_update = icl_history.append(
                        transcript_from_messages(
                            episode_index=episode_index,
                            messages=result.episode_messages,
                            feedback=result.feedback,
                        )
                    )
                    episode_artifact["history_after"] = history_update.to_dict()
                artifact["arms"][arm.value]["episodes"].append(episode_artifact)
                artifact["arms"][arm.value]["episodes"].sort(
                    key=lambda value: int(value["episode"]["variant_index"])
                )
                completed[arm.value].add(episode_index)
                _refresh_summaries(artifact)
                _write_artifact(artifact, destination)
            except Exception as error:
                artifact["errors"].append(
                    {
                        "episode_index": episode_index,
                        "arm": arm.value,
                        "error_type": type(error).__name__,
                        "message": str(error),
                        "created_at": datetime.now(UTC).isoformat(),
                    }
                )
                _refresh_summaries(artifact)
                _write_artifact(artifact, destination)
                raise

    _refresh_summaries(artifact)
    _write_artifact(artifact, destination)
    return artifact, destination

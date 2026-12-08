# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Run and persist the first live campaign benchmark episode."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from .automationbench_runtime import AutomationBenchRuntime
from .bedrock_agent import (
    DEFAULT_REGION,
    FlatBedrockAgent,
    tool_catalog_metadata,
)
from .campaign import CompiledCampaignEpisode, compile_campaign_episode
from .feedback import EpisodeFeedback, feedback_from_evaluation
from .models import EVALUATOR_MODEL_ID, Arm, PolicyVersion

RESULT_SCHEMA = "continual-orchestration-bench.episode-result.v1"


@dataclass(frozen=True)
class CampaignEpisodeRun:
    artifact: dict[str, Any]
    feedback: EpisodeFeedback
    episode_messages: tuple[dict[str, Any], ...]


def _default_output(
    *,
    variant_index: int,
    policy_version: PolicyVersion,
) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return Path("results") / (
        f"campaign-v{variant_index:02d}-policy-{policy_version.value.lower()}-{stamp}.json"
    )


def _client(
    *,
    region_name: str,
    profile_name: str | None,
) -> Any:
    session = boto3.Session(
        profile_name=profile_name,
        region_name=region_name,
    )
    return session.client(
        "bedrock-runtime",
        region_name=region_name,
        config=Config(
            connect_timeout=10,
            read_timeout=180,
            retries={"total_max_attempts": 2, "mode": "adaptive"},
        ),
    )


def evaluate_campaign_episode(
    *,
    episode: CompiledCampaignEpisode,
    arm: Arm,
    bedrock_runtime: Any,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    max_turns: int = 50,
    max_tokens: int = 8192,
    history_messages: Sequence[Mapping[str, Any]] = (),
    history_before: Mapping[str, Any] | None = None,
    turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> CampaignEpisodeRun:
    """Execute one compiled episode without deciding artifact placement."""
    runtime = AutomationBenchRuntime(episode.task)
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
        history_messages=history_messages,
        turn_callback=turn_callback,
    )
    score = runtime.score()
    feedback = feedback_from_evaluation(
        strict_success=score.strict_success,
        assertion_results=runtime.assertion_results,
        execution_error_count=sum(call.is_error for call in runtime.calls),
    )
    artifact = {
        "schema": RESULT_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "arm": arm.value,
        "model": {
            "provider": "bedrock-converse",
            "model_id": model_id,
            "region": region_name,
            "max_turns": max_turns,
            "max_tokens": max_tokens,
        },
        "episode": episode.metadata(),
        "tool_catalog": tool_catalog_metadata(),
        "task_contract": copy.deepcopy(episode.task),
        "history_before": (
            copy.deepcopy(dict(history_before)) if history_before is not None else None
        ),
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
    return CampaignEpisodeRun(
        artifact=artifact,
        feedback=feedback,
        episode_messages=run.episode_messages,
    )


def run_campaign_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    model_id: str = EVALUATOR_MODEL_ID,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = None,
    max_turns: int = 50,
    max_tokens: int = 8192,
    output: Path | None = None,
    bedrock_runtime: Any | None = None,
) -> tuple[dict[str, Any], Path]:
    """Execute one stateless episode and write its complete audit artifact."""
    episode = compile_campaign_episode(
        variant_index=variant_index,
        policy_version=policy_version,
    )
    result = evaluate_campaign_episode(
        episode=episode,
        arm=Arm.FLAT_STATELESS,
        bedrock_runtime=bedrock_runtime
        or _client(
            region_name=region_name,
            profile_name=profile_name,
        ),
        model_id=model_id,
        region_name=region_name,
        max_turns=max_turns,
        max_tokens=max_tokens,
    )
    artifact = result.artifact
    destination = output or _default_output(
        variant_index=variant_index,
        policy_version=policy_version,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(artifact, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return artifact, destination

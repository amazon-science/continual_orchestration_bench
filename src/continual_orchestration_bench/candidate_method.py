# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Public method plug-in contract for the 64-episode candidate benchmark."""

from __future__ import annotations

import importlib
import json
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime, ToolExecution
from .bedrock_agent import (
    AgentRun,
    FlatBedrockAgent,
    tool_catalog_metadata,
)
from .feedback import EpisodeFeedback
from .history import (
    FifoEpisodeHistory,
    JsonCharacterTokenEstimator,
    compact_transcript_from_messages,
    estimate_fixed_overhead_tokens,
)
from .native_calibration import HARD_NATIVE_SCREENING_MCPS

DEFAULT_COMPACT_MAX_CONTEXT_TOKENS = 200_000
DEFAULT_COMPACT_CURRENT_EPISODE_RESERVE_TOKENS = 50_000


@dataclass(frozen=True)
class CandidateMethodConfig:
    """Run configuration supplied to a method factory."""

    bedrock_runtime: Any
    model_id: str
    max_turns: int
    max_tokens: int


class CandidateToolRuntime:
    """Restricted tool-only view of an AutomationBench episode."""

    def __init__(self, runtime: AutomationBenchRuntime) -> None:
        self.exposed_mcps = runtime.exposed_mcps
        self.tool_names = runtime.tool_names
        self._execute = runtime.execute

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> ToolExecution:
        return self._execute(tool_name, arguments)


@dataclass(frozen=True)
class CandidateMethodEpisode:
    """The model-visible inputs and tool environment for one episode."""

    run_index: int
    system_prompt: str
    user_request: str
    runtime: CandidateToolRuntime


@dataclass(frozen=True)
class CandidateMethodOutcome:
    """Information a method may retain after an episode."""

    run_index: int
    messages: tuple[Mapping[str, Any], ...]
    feedback: EpisodeFeedback


class CandidateMethod(ABC):
    """One persistent orchestration method evaluated across the stream."""

    method_id: str

    def metadata(self) -> Mapping[str, Any]:
        """Return stable, JSON-serializable method configuration."""
        return {"method_id": self.method_id}

    def restore(
        self,
        completed: Sequence[CandidateMethodOutcome],
    ) -> None:
        """Restore method state when resuming from a checkpoint."""
        for outcome in completed:
            self.observe(outcome)

    def observe(self, outcome: CandidateMethodOutcome) -> None:
        """Receive sparse feedback after scoring; stateless methods ignore it."""

    @abstractmethod
    def run_episode(
        self,
        episode: CandidateMethodEpisode,
        *,
        turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> AgentRun:
        """Execute one episode through the supplied tool runtime."""


CandidateMethodFactory = Callable[[CandidateMethodConfig], CandidateMethod]


class FlatStatelessCandidateMethod(CandidateMethod):
    """The built-in fresh-context, full-tool baseline."""

    method_id = "flat_stateless"

    def __init__(self, config: CandidateMethodConfig) -> None:
        self._agent = FlatBedrockAgent(
            bedrock_runtime=config.bedrock_runtime,
            model_id=config.model_id,
            max_turns=config.max_turns,
            max_tokens=config.max_tokens,
        )

    def metadata(self) -> Mapping[str, Any]:
        return {
            "method_id": self.method_id,
            "stateful": False,
            "description": "Fresh model context for every episode.",
        }

    def run_episode(
        self,
        episode: CandidateMethodEpisode,
        *,
        turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> AgentRun:
        return self._agent.run(
            runtime=episode.runtime,
            system_prompt=episode.system_prompt,
            user_request=episode.user_request,
            turn_callback=turn_callback,
        )


class CompactIclCandidateMethod(CandidateMethod):
    """Bounded FIFO memory without raw tool inputs or tool results."""

    method_id = "compact_icl"

    def __init__(self, config: CandidateMethodConfig) -> None:
        self._agent = FlatBedrockAgent(
            bedrock_runtime=config.bedrock_runtime,
            model_id=config.model_id,
            max_turns=config.max_turns,
            max_tokens=config.max_tokens,
        )
        catalog = tool_catalog_metadata(HARD_NATIVE_SCREENING_MCPS)
        self._history = FifoEpisodeHistory(
            max_context_tokens=DEFAULT_COMPACT_MAX_CONTEXT_TOKENS,
            fixed_overhead_tokens=estimate_fixed_overhead_tokens(
                int(catalog["serialized_characters"])
            ),
            current_episode_reserve_tokens=(
                DEFAULT_COMPACT_CURRENT_EPISODE_RESERVE_TOKENS
            ),
            estimator=JsonCharacterTokenEstimator(),
        )

    def metadata(self) -> Mapping[str, Any]:
        return {
            "method_id": self.method_id,
            "stateful": True,
            "memory": "bounded_compact_experience_fifo",
            "retained_fields": [
                "request_excerpt",
                "ordered_tool_names",
                "final_response_excerpt",
                "sparse_feedback",
            ],
            "excluded_fields": [
                "tool_arguments",
                "tool_results",
                "raw_transcript",
            ],
            "max_context_tokens": DEFAULT_COMPACT_MAX_CONTEXT_TOKENS,
            "current_episode_reserve_tokens": (
                DEFAULT_COMPACT_CURRENT_EPISODE_RESERVE_TOKENS
            ),
        }

    def run_episode(
        self,
        episode: CandidateMethodEpisode,
        *,
        turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> AgentRun:
        return self._agent.run(
            runtime=episode.runtime,
            system_prompt=episode.system_prompt,
            user_request=episode.user_request,
            history_messages=self._history.context_messages(),
            turn_callback=turn_callback,
        )

    def observe(self, outcome: CandidateMethodOutcome) -> None:
        self._history.append(
            compact_transcript_from_messages(
                episode_index=outcome.run_index,
                messages=outcome.messages,
                feedback=outcome.feedback,
            )
        )


def flat_stateless_factory(
    config: CandidateMethodConfig,
) -> CandidateMethod:
    """Construct the built-in stateless baseline."""
    return FlatStatelessCandidateMethod(config)


def compact_icl_factory(
    config: CandidateMethodConfig,
) -> CandidateMethod:
    """Construct the built-in compact experience-memory baseline."""
    return CompactIclCandidateMethod(config)


def load_candidate_method_factory(spec: str) -> CandidateMethodFactory:
    """Load a built-in alias or ``module:factory`` method entry point."""
    if spec in {"privileged_retrieval", "privileged_retrieval_v1"}:
        raise ValueError(
            "Privileged Retrieval is not a CandidateMethod. Use the dedicated "
            "'run-privileged-retrieval' command so family and policy labels "
            "remain outside the ordinary method boundary."
        )
    if spec == "flat_stateless":
        return flat_stateless_factory
    if spec == "compact_icl":
        return compact_icl_factory
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError(
            "Method must be 'flat_stateless', 'compact_icl', or an import "
            "path such as 'my_package.my_method:build_method'"
        )
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute, None)
    if not callable(factory):
        raise TypeError(f"Candidate method factory is not callable: {spec}")
    return factory


def validate_candidate_method(method: CandidateMethod) -> dict[str, Any]:
    """Validate the runtime interface and freeze stable method metadata."""
    if not isinstance(method, CandidateMethod):
        raise TypeError("Method factories must return a CandidateMethod")
    if not isinstance(method.method_id, str) or not method.method_id.strip():
        raise ValueError("Candidate methods require a non-empty method_id")
    metadata = dict(method.metadata())
    if metadata.get("method_id") != method.method_id:
        raise ValueError("Method metadata must contain its exact method_id")
    try:
        json.dumps(metadata, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise TypeError("Method metadata must be JSON serializable") from error
    return metadata


__all__ = [
    "DEFAULT_COMPACT_CURRENT_EPISODE_RESERVE_TOKENS",
    "DEFAULT_COMPACT_MAX_CONTEXT_TOKENS",
    "CandidateMethod",
    "CandidateMethodConfig",
    "CandidateMethodEpisode",
    "CandidateMethodFactory",
    "CandidateMethodOutcome",
    "CandidateToolRuntime",
    "CompactIclCandidateMethod",
    "FlatStatelessCandidateMethod",
    "compact_icl_factory",
    "flat_stateless_factory",
    "load_candidate_method_factory",
    "validate_candidate_method",
]

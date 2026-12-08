# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Example bounded FIFO-ICL method for the candidate benchmark."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from continual_orchestration_bench.bedrock_agent import (
    AgentRun,
    FlatBedrockAgent,
    tool_catalog_metadata,
)
from continual_orchestration_bench.candidate_common import (
    CANDIDATE_EXPOSED_MCPS,
)
from continual_orchestration_bench.candidate_method import (
    CandidateMethod,
    CandidateMethodConfig,
    CandidateMethodEpisode,
    CandidateMethodOutcome,
)
from continual_orchestration_bench.history import (
    FifoEpisodeHistory,
    JsonCharacterTokenEstimator,
    estimate_fixed_overhead_tokens,
    transcript_from_messages,
)

MAX_CONTEXT_TOKENS = 200_000
CURRENT_EPISODE_RESERVE_TOKENS = 50_000


class FifoIclMethod(CandidateMethod):
    """Retain complete prior episodes and sparse feedback in FIFO order."""

    method_id = "example_fifo_icl"

    def __init__(self, config: CandidateMethodConfig) -> None:
        self._agent = FlatBedrockAgent(
            bedrock_runtime=config.bedrock_runtime,
            model_id=config.model_id,
            max_turns=config.max_turns,
            max_tokens=config.max_tokens,
        )
        catalog = tool_catalog_metadata(CANDIDATE_EXPOSED_MCPS)
        self._history = FifoEpisodeHistory(
            max_context_tokens=MAX_CONTEXT_TOKENS,
            fixed_overhead_tokens=estimate_fixed_overhead_tokens(
                int(catalog["serialized_characters"])
            ),
            current_episode_reserve_tokens=(
                CURRENT_EPISODE_RESERVE_TOKENS
            ),
            estimator=JsonCharacterTokenEstimator(),
        )

    def metadata(self) -> Mapping[str, Any]:
        return {
            "method_id": self.method_id,
            "stateful": True,
            "memory": "bounded_complete_episode_fifo",
            "max_context_tokens": MAX_CONTEXT_TOKENS,
            "current_episode_reserve_tokens": (
                CURRENT_EPISODE_RESERVE_TOKENS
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
            transcript_from_messages(
                episode_index=outcome.run_index,
                messages=outcome.messages,
                feedback=outcome.feedback,
            )
        )

    def restore(
        self,
        completed: Sequence[CandidateMethodOutcome],
    ) -> None:
        for outcome in completed:
            self.observe(outcome)


def build_method(config: CandidateMethodConfig) -> CandidateMethod:
    """CLI factory for ``--method examples.methods.fifo_icl:build_method``."""
    return FifoIclMethod(config)

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from methods.mem0_baseline import (
    LisbonMem0Method,
    _BedrockCallRecorder,
    compact_experience,
)

from continual_orchestration_bench.bedrock_agent import AgentRun
from continual_orchestration_bench.candidate_method import (
    CandidateMethodConfig,
    CandidateMethodEpisode,
    CandidateMethodOutcome,
)
from continual_orchestration_bench.feedback import EpisodeFeedback


class FakeMemory:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.searches: list[str] = []
        self.add_modes: list[bool] = []

    def add(
        self,
        messages: list[dict[str, str]],
        *,
        run_id: str,
        metadata: dict[str, Any],
        infer: bool,
        prompt: str | None = None,
    ) -> dict[str, Any]:
        del run_id, prompt
        self.add_modes.append(infer)
        source = messages[0]["content"]
        memory = "Use the observed successful tool route." if infer else source
        item = {"memory": memory, "metadata": dict(metadata)}
        self.items.append(item)
        return {
            "results": [
                {
                    "id": str(len(self.items)),
                    "memory": memory,
                    "event": "ADD",
                }
            ]
        }

    def search(
        self,
        query: str,
        *,
        top_k: int,
        filters: dict[str, str],
        threshold: float,
        rerank: bool,
    ) -> dict[str, Any]:
        del top_k, filters, threshold, rerank
        self.searches.append(query)
        return {
            "results": [
                {
                    **item,
                    "id": str(index),
                    "score": 0.9,
                }
                for index, item in enumerate(self.items)
            ]
        }

    def get_all(
        self,
        *,
        filters: dict[str, str],
        top_k: int,
    ) -> dict[str, Any]:
        del filters, top_k
        return {"results": [{**item, "id": str(index)} for index, item in enumerate(self.items)]}


class FakeAgent:
    def __init__(self) -> None:
        self.histories: list[tuple[dict[str, Any], ...]] = []

    def run(self, **kwargs: Any) -> AgentRun:
        history = tuple(kwargs.get("history_messages", ()))
        self.histories.append(history)
        messages = (
            {"role": "user", "content": [{"text": kwargs["user_request"]}]},
            {"role": "assistant", "content": [{"text": "done"}]},
        )
        return AgentRun(
            messages=messages,
            episode_messages=messages,
            final_response="done",
            stop_reason="end_turn",
            model_invocations=1,
            input_tokens=1,
            output_tokens=1,
            model_latency_ms=1.0,
            wall_clock_ms=1.0,
        )


class FakeBedrock:
    def __init__(self) -> None:
        self.request: dict[str, Any] | None = None

    def converse(self, **request: Any) -> dict[str, Any]:
        self.request = request
        return {
            "usage": {"inputTokens": 1, "outputTokens": 1},
            "output": {
                "message": {
                    "content": [
                        {"reasoningContent": {"reasoningText": {"text": "hidden"}}},
                        {"text": '{"memory":[]}'},
                    ]
                }
            },
        }


def _config() -> CandidateMethodConfig:
    return CandidateMethodConfig(
        bedrock_runtime=object(),
        model_id="us.anthropic.claude-sonnet-5",
        max_turns=50,
        max_tokens=15_000,
    )


def _outcome(index: int = 0) -> CandidateMethodOutcome:
    return CandidateMethodOutcome(
        run_index=index,
        messages=(
            {
                "role": "user",
                "content": [{"text": "Resolve the invoice workflow."}],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "name": "quickbooks_search_invoices",
                            "input": {"secret_invoice_id": "qi-secret"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "status": "error",
                            "content": [{"json": {"secret": "result-secret"}}],
                        }
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [{"text": "The workflow could not be completed."}],
            },
        ),
        feedback=EpisodeFeedback.from_outcome(
            strict_success=False,
            failure_categories=("requested_update_incomplete",),
        ),
    )


def test_projection_excludes_tool_arguments_and_results() -> None:
    projection = compact_experience(_outcome())
    rendered = json.dumps(projection)
    assert projection["ordered_tool_names"] == ["quickbooks_search_invoices"]
    assert projection["tool_error_count"] == 1
    assert "qi-secret" not in rendered
    assert "result-secret" not in rendered


def test_sonnet5_mem0_compatibility_normalizes_request_and_response() -> None:
    client = FakeBedrock()
    recorder = _BedrockCallRecorder(client, component="test")
    response = recorder.converse(
        modelId="us.anthropic.claude-sonnet-5",
        inferenceConfig={"maxTokens": 15_000, "temperature": 0.0},
    )
    assert client.request is not None
    assert "temperature" not in client.request["inferenceConfig"]
    assert response["output"]["message"]["content"][0] == {"text": '{"memory":[]}'}


def test_memory_is_retrieved_only_after_observation(tmp_path: Path) -> None:
    memory = FakeMemory()
    agent = FakeAgent()
    method = LisbonMem0Method(
        _config(),
        memory=memory,
        agent=agent,
        audit_path=tmp_path / "audit.jsonl",
    )
    episode = CandidateMethodEpisode(
        run_index=0,
        system_prompt="system",
        user_request="request",
        runtime=object(),
    )
    method.run_episode(episode)
    assert agent.histories[-1] == ()
    method.observe(_outcome())
    method.run_episode(episode)
    assert memory.searches == ["request"]
    assert "RETRIEVED PROCEDURAL MEMORY" in (agent.histories[-1][0]["content"][0]["text"])


def test_restore_uses_cached_snapshot_without_writer_call(
    tmp_path: Path,
) -> None:
    audit_path = tmp_path / "audit.jsonl"
    first_memory = FakeMemory()
    first = LisbonMem0Method(
        _config(),
        memory=first_memory,
        agent=FakeAgent(),
        audit_path=audit_path,
    )
    outcome = _outcome()
    first.observe(outcome)

    restored_memory = FakeMemory()
    restored = LisbonMem0Method(
        _config(),
        memory=restored_memory,
        agent=FakeAgent(),
        audit_path=audit_path,
    )
    restored.restore((outcome,))
    assert restored_memory.items
    assert restored_memory.add_modes == [False]

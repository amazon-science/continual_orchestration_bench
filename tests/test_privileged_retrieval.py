# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from continual_orchestration_bench import privileged_retrieval_runner
from continual_orchestration_bench.candidate_capability_runner import (
    _CapabilityBenchmark,
    compile_harder_native_continual_episodes,
)
from continual_orchestration_bench.candidate_method import (
    load_candidate_method_factory,
)
from continual_orchestration_bench.native_calibration import (
    HARD_NATIVE_SCREENING_MCPS,
)
from continual_orchestration_bench.privileged_retrieval import (
    PrivilegedRetrievalAccess,
    PrivilegedRetrievalObservation,
    PrivilegedRetrievalSelector,
)
from continual_orchestration_bench.privileged_retrieval_runner import (
    PrivilegedBenchmark,
    run_privileged_retrieval,
)

FIXTURE = (
    Path(__file__).parent
    / "fixtures"
    / "privileged_retrieval_selector_replay.json"
)


def _transcript(transcript_id: str) -> tuple[dict, ...]:
    return (
        {
            "role": "user",
            "content": [{"text": f"Process request {transcript_id}."}],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": f"tool-{transcript_id}",
                        "name": "example_lookup",
                        "input": {
                            "record_id": transcript_id,
                            "nested": {"preserve": True},
                        },
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": f"tool-{transcript_id}",
                        "content": [
                            {
                                "json": {
                                    "record_id": transcript_id,
                                    "status": "found",
                                }
                            }
                        ],
                    }
                }
            ],
        },
        {
            "role": "assistant",
            "content": [{"text": f"Completed {transcript_id}."}],
        },
    )


def _observe(
    selector: PrivilegedRetrievalSelector,
    *,
    run_index: int,
    family_id: str,
    policy_version: str,
    strict_success: bool,
    calls: int,
    transcript_id: str,
) -> bool:
    return selector.observe(
        PrivilegedRetrievalObservation(
            run_index=run_index,
            family_id=family_id,
            policy_version=policy_version,
            strict_success=strict_success,
            task_environment_tool_calls=calls,
            actor_messages=_transcript(transcript_id),
        )
    )


def _select(
    selector: PrivilegedRetrievalSelector,
    *,
    run_index: int,
    family_id: str,
    policy_version: str,
):
    return selector.select(
        PrivilegedRetrievalAccess(
            current_run_index=run_index,
            family_id=family_id,
            policy_version=policy_version,
        )
    )


def test_family_policy_isolation_and_failure_exclusion() -> None:
    selector = PrivilegedRetrievalSelector()
    _observe(
        selector,
        run_index=0,
        family_id="invoice",
        policy_version="A",
        strict_success=True,
        calls=12,
        transcript_id="invoice-a",
    )
    _observe(
        selector,
        run_index=1,
        family_id="invoice",
        policy_version="B",
        strict_success=False,
        calls=1,
        transcript_id="invoice-b-failure",
    )

    assert _select(
        selector,
        run_index=2,
        family_id="invoice",
        policy_version="A",
    ).source_run_index == 0
    assert (
        _select(
            selector,
            run_index=2,
            family_id="invoice",
            policy_version="B",
        )
        is None
    )
    assert (
        _select(
            selector,
            run_index=2,
            family_id="refund",
            policy_version="A",
        )
        is None
    )


def test_fewest_calls_and_deterministic_earliest_tie_break() -> None:
    selector = PrivilegedRetrievalSelector()
    _observe(
        selector,
        run_index=0,
        family_id="invoice",
        policy_version="A",
        strict_success=True,
        calls=12,
        transcript_id="slow",
    )
    _observe(
        selector,
        run_index=4,
        family_id="invoice",
        policy_version="A",
        strict_success=True,
        calls=8,
        transcript_id="fast-earlier",
    )
    _observe(
        selector,
        run_index=8,
        family_id="invoice",
        policy_version="A",
        strict_success=True,
        calls=8,
        transcript_id="fast-later",
    )

    selected = _select(
        selector,
        run_index=12,
        family_id="invoice",
        policy_version="A",
    )
    assert selected is not None
    assert selected.source_run_index == 4
    assert selected.task_environment_tool_calls == 8


def test_first_policy_b_is_cold_and_future_records_are_ineligible() -> None:
    selector = PrivilegedRetrievalSelector()
    _observe(
        selector,
        run_index=0,
        family_id="invoice",
        policy_version="A",
        strict_success=True,
        calls=10,
        transcript_id="policy-a",
    )
    assert (
        _select(
            selector,
            run_index=32,
            family_id="invoice",
            policy_version="B",
        )
        is None
    )

    future = PrivilegedRetrievalSelector()
    _observe(
        future,
        run_index=10,
        family_id="invoice",
        policy_version="A",
        strict_success=True,
        calls=3,
        transcript_id="future",
    )
    assert (
        _select(
            future,
            run_index=5,
            family_id="invoice",
            policy_version="A",
        )
        is None
    )


def test_complete_transcript_is_preserved_without_label_leakage() -> None:
    selector = PrivilegedRetrievalSelector()
    family_label = "FAMILY_LABEL_DO_NOT_SHOW"
    policy_label = "POLICY_LABEL_DO_NOT_SHOW"
    _observe(
        selector,
        run_index=0,
        family_id=family_label,
        policy_version=policy_label,
        strict_success=True,
        calls=2,
        transcript_id="complete",
    )
    selected = _select(
        selector,
        run_index=1,
        family_id=family_label,
        policy_version=policy_label,
    )
    assert selected is not None
    context = selected.context_messages()
    assert context[:-1] == _transcript("complete")
    assert context[1]["content"][0]["toolUse"]["input"] == {
        "record_id": "complete",
        "nested": {"preserve": True},
    }
    assert context[2]["content"][0]["toolResult"]["content"][0]["json"] == {
        "record_id": "complete",
        "status": "found",
    }
    rendered = json.dumps(context)
    assert family_label not in rendered
    assert policy_label not in rendered
    assert '"strict_success":true' in context[-1]["content"][0]["text"]


def test_metadata_marks_privilege_and_information_access() -> None:
    metadata = PrivilegedRetrievalSelector().metadata()

    assert metadata["privileged"] is True
    assert metadata["deployable"] is False
    assert metadata["role"] == "positive_control"
    assert metadata["information_access"]["actor_model_visible_labels"] == []
    assert metadata["information_access"]["future_episodes"] is False
    assert metadata["selection"]["deterministic_tie_break"] == (
        "earliest_source_run_index"
    )


def test_offline_selector_fixture_replays_paper_described_choices() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    selector = PrivilegedRetrievalSelector()

    for step in fixture["steps"]:
        if "observe" in step:
            value = step["observe"]
            _observe(
                selector,
                run_index=value["run_index"],
                family_id=value["family_id"],
                policy_version=value["policy_version"],
                strict_success=value["strict_success"],
                calls=value["task_environment_tool_calls"],
                transcript_id=value["transcript_id"],
            )
            continue
        value = step["select"]
        selected = _select(
            selector,
            run_index=value["run_index"],
            family_id=value["family_id"],
            policy_version=value["policy_version"],
        )
        actual = None if selected is None else selected.source_run_index
        assert actual == step["expected_source_run_index"]


def test_privileged_control_cannot_load_through_candidate_method_boundary() -> None:
    with pytest.raises(ValueError, match="not a CandidateMethod"):
        load_candidate_method_factory("privileged_retrieval")


class _FakeBedrockRuntime:
    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.requests = []

    def converse(self, **request):
        self.requests.append(copy.deepcopy(request))
        if not self.responses:
            raise AssertionError("Unexpected additional model invocation")
        return self.responses.pop(0)


def _gold_responses(episode) -> list[dict]:
    tool_content = [
        {
            "toolUse": {
                "toolUseId": f"run-{episode.run_index}-tool-{index}",
                "name": action.tool_name,
                "input": copy.deepcopy(dict(action.arguments)),
            }
        }
        for index, action in enumerate(
            episode.family_episode.gold_actions,
            start=1,
        )
    ]
    return [
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": tool_content,
                }
            },
            "stopReason": "tool_use",
            "usage": {"inputTokens": 100, "outputTokens": 20},
            "metrics": {"latencyMs": 5},
        },
        {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "Completed."}],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 100, "outputTokens": 20},
            "metrics": {"latencyMs": 5},
        },
    ]


def _two_csat_policy_a_episodes():
    return tuple(
        episode
        for episode in compile_harder_native_continual_episodes()
        if episode.family_id == "csat_followup"
        and episode.policy_version == "A"
    )[:2]


class _FailFirstObservationSelector(PrivilegedRetrievalSelector):
    def __init__(self) -> None:
        super().__init__()
        self.failed = False

    def observe(self, observation):
        if not self.failed:
            self.failed = True
            raise RuntimeError("synthetic failure after score checkpoint")
        return super().observe(observation)


def test_runner_resume_matches_uninterrupted_without_duplicate_observation(
    tmp_path,
    monkeypatch,
) -> None:
    episodes = _two_csat_policy_a_episodes()
    indices = tuple(episode.run_index for episode in episodes)
    benchmark = _CapabilityBenchmark(
        result_schema="test.privileged-source.v1",
        output_prefix="test-privileged",
        purpose="Focused privileged runner test.",
        episodes=episodes,
        stream={"schema": "test.privileged-stream.v1"},
        exposed_mcps=HARD_NATIVE_SCREENING_MCPS,
        continual_metrics=True,
    )
    monkeypatch.setattr(
        privileged_retrieval_runner,
        "_benchmark",
        lambda _value: benchmark,
    )

    interrupted_output = tmp_path / "interrupted.json"
    first_bedrock = _FakeBedrockRuntime(_gold_responses(episodes[0]))
    with pytest.raises(RuntimeError, match="after score checkpoint"):
        run_privileged_retrieval(
            benchmark_name=PrivilegedBenchmark.CANONICAL128,
            episode_indices=indices,
            output=interrupted_output,
            bedrock_runtime=first_bedrock,
            selector_factory=_FailFirstObservationSelector,
        )
    pending = json.loads(interrupted_output.read_text(encoding="utf-8"))
    assert len(pending["episodes"]) == 1
    assert pending["episodes"][0]["privileged_retrieval"][
        "observation_applied"
    ] is False
    pending_messages = copy.deepcopy(
        pending["episodes"][0]["execution"]["messages"]
    )

    resume_bedrock = _FakeBedrockRuntime(_gold_responses(episodes[1]))
    resumed, _ = run_privileged_retrieval(
        benchmark_name=PrivilegedBenchmark.CANONICAL128,
        episode_indices=indices,
        output=interrupted_output,
        resume=True,
        bedrock_runtime=resume_bedrock,
    )

    assert len(first_bedrock.requests) == 2
    assert len(resume_bedrock.requests) == 2
    assert resumed["episodes"][0]["execution"]["messages"] == pending_messages
    assert resumed["episodes"][0]["score"]["strict_success"] is True
    assert resumed["episodes"][1]["privileged_retrieval"]["memory_hit"] is True
    assert resumed["episodes"][1]["privileged_retrieval"]["selected"][
        "source_run_index"
    ] == episodes[0].run_index
    assert resumed["method"]["privileged"] is True
    assert resumed["method"]["deployable"] is False

    reconstructed = PrivilegedRetrievalSelector()
    reconstructed.restore(
        tuple(
            PrivilegedRetrievalObservation(
                run_index=episode.run_index,
                family_id=episode.family_id,
                policy_version=episode.policy_version,
                strict_success=bool(result["score"]["strict_success"]),
                task_environment_tool_calls=int(
                    result["execution"]["tool_calls"]
                ),
                actor_messages=tuple(result["execution"]["messages"]),
            )
            for episode, result in zip(
                episodes,
                resumed["episodes"],
                strict=True,
            )
        )
    )
    assert reconstructed.snapshot_state() == resumed["selector_state"]

    second_request = resume_bedrock.requests[0]
    assert len(second_request["messages"]) > 2
    rendered = json.dumps(second_request["messages"])
    assert "episode_feedback" in rendered
    assert "toolResult" in rendered

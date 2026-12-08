# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Offline tests for the Terra Mem0 audited client views (no model calls)."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from methods import mem0_views
from methods.mem0_views import (
    EMBEDDER_ATTRIBUTE,
    WRITER_ATTRIBUTE,
    AuditedBedrockClientView,
    BedrockAuditRetryExhausted,
    attach_views,
)


class ThrottlingError(Exception):
    response: ClassVar[dict[str, Any]] = {"Error": {"Code": "ThrottlingException"}}


class ValidationError(Exception):
    response: ClassVar[dict[str, Any]] = {"Error": {"Code": "ValidationException"}}


class StubBedrock:
    """Stands in for a boto3 bedrock-runtime client. Makes no network calls."""

    meta = "stub-meta"

    def __init__(self, *, converse_text: str = '{"memory": []}', failures: list[Exception] = ()):
        self.converse_text = converse_text
        self.failures = list(failures)
        self.converse_calls: list[dict[str, Any]] = []
        self.invoke_calls: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.converse_calls.append(request)
        if self.failures:
            raise self.failures.pop(0)
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": self.converse_text}]}},
            "usage": {"inputTokens": 11, "outputTokens": 7, "totalTokens": 18},
        }

    def invoke_model(self, **request: Any) -> dict[str, Any]:
        self.invoke_calls.append(request)
        return {"body": io.BytesIO(json.dumps({"embedding": [0.1] * 1024}).encode())}


def _events(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_views_forward_calls_and_audit_metadata_only(tmp_path: Path) -> None:
    client = StubBedrock()
    audit = tmp_path / "calls.jsonl"
    writer, embedder = attach_views(client, phase="test", audit_path=audit)
    assert getattr(client, WRITER_ATTRIBUTE) is writer
    assert getattr(client, EMBEDDER_ATTRIBUTE) is embedder

    writer.set_context(3, "memory_write")
    response = writer.converse(
        modelId="us.openai.gpt-5.6-terra",
        messages=[{"role": "user", "content": [{"text": "SECRET PROMPT"}]}],
        system=[{"text": "sys"}],
        inferenceConfig={"maxTokens": 100},
    )
    assert response["output"]["message"]["content"][0]["text"] == '{"memory": []}'
    embedder.set_context(3, "memory_write")
    body = embedder.invoke_model(
        body=json.dumps({"inputText": "SECRET TEXT"}),
        modelId="amazon.titan-embed-text-v2:0",
    )["body"]
    assert len(json.loads(body.read())["embedding"]) == 1024
    assert embedder.meta == "stub-meta"  # other attributes forward to the client

    events = _events(audit)
    assert [event["component"] for event in events] == ["mem0_writer", "mem0_embedder"]
    assert all(event["schema"] == "terra56.bedrock-call.v1" for event in events)
    assert all(event["run_index"] == 3 and event["context_phase"] == "memory_write" for event in events)
    assert events[0]["operation"] == "converse"
    assert events[0]["usage"]["input_tokens"] == 11 and events[0]["usage"]["output_tokens"] == 7
    assert events[0]["message_count"] == 1 and events[0]["max_tokens"] == 100
    assert events[1]["operation"] == "invoke_model"
    assert events[1]["model_id"] == "amazon.titan-embed-text-v2:0"
    assert {event["status"] for event in events} == {"success"}
    assert "SECRET" not in audit.read_text(encoding="utf-8")


def test_transient_errors_are_retried_and_recorded(tmp_path: Path) -> None:
    client = StubBedrock(failures=[ThrottlingError("slow down")])
    audit = tmp_path / "calls.jsonl"
    sleeps: list[float] = []
    view = AuditedBedrockClientView(
        client=client,
        phase="test",
        arm="flat_mem0",
        component="mem0_writer",
        execution_id="e1",
        audit_paths=[audit],
        retry_delays=(1, 2),
        sleep=sleeps.append,
    )
    view.converse(modelId="m", messages=[])
    events = _events(audit)
    assert [(event["status"], event["retry_ordinal"]) for event in events] == [
        ("error", 0),
        ("success", 1),
    ]
    assert events[0]["error_code"] == "ThrottlingException"
    assert sleeps == [1]


def test_retry_budget_is_bounded_and_other_errors_raise(tmp_path: Path) -> None:
    audit = tmp_path / "calls.jsonl"

    def make(client: StubBedrock) -> AuditedBedrockClientView:
        return AuditedBedrockClientView(
            client=client,
            phase="test",
            arm="flat_mem0",
            component="mem0_writer",
            execution_id="e1",
            audit_paths=[audit],
            retry_delays=(0, 0),
            sleep=lambda _: None,
        )

    with pytest.raises(BedrockAuditRetryExhausted):
        make(StubBedrock(failures=[ThrottlingError("a"), ThrottlingError("b")])).converse(
            modelId="m", messages=[]
        )
    with pytest.raises(ValidationError):
        make(StubBedrock(failures=[ValidationError("bad")])).converse(modelId="m", messages=[])
    assert _events(audit)[-1]["error_code"] == "ValidationException"


def test_install_attaches_views_to_the_runner_client(monkeypatch: pytest.MonkeyPatch) -> None:
    import continual_orchestration_bench.candidate_capability_runner as runner

    spec = importlib.util.spec_from_file_location("mem0_terra", HERE / "mem0_terra.py")
    assert spec is not None and spec.loader is not None
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)

    stub = StubBedrock()
    monkeypatch.setattr(runner, "_client", lambda **_: stub)
    entry.install(phase="test")
    client = runner._client(region_name="us-east-1", profile_name=None)
    assert client is stub
    assert isinstance(getattr(client, WRITER_ATTRIBUTE), AuditedBedrockClientView)
    assert isinstance(getattr(client, EMBEDDER_ATTRIBUTE), AuditedBedrockClientView)


# The deliberately refused construction below leaves a half-built object whose
# __del__ (in the unmodified flat_mem0.py) touches an unset attribute.
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_flat_mem0_constructs_and_audits_through_the_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mem0")
    pytest.importorskip("qdrant_client")
    monkeypatch.setenv("TERRA56_PHASE", "test")
    from methods import flat_mem0

    from continual_orchestration_bench.candidate_method import (
        CandidateMethodConfig,
        CandidateMethodOutcome,
    )
    from continual_orchestration_bench.feedback import EpisodeFeedback

    client = StubBedrock()
    call_audit = tmp_path / "calls.jsonl"
    attach_views(client, phase="test", audit_path=call_audit, sleep=lambda _: None)
    config = CandidateMethodConfig(
        bedrock_runtime=client,
        model_id=flat_mem0.MODEL_ID,
        max_turns=5,
        max_tokens=100,
    )
    memory_audit = tmp_path / "memory.jsonl"

    # Without the views the method refuses to build, as before.
    with pytest.raises(RuntimeError, match="audit views"):
        flat_mem0.FlatMem0Method(
            CandidateMethodConfig(
                bedrock_runtime=object(), model_id=flat_mem0.MODEL_ID, max_turns=5, max_tokens=100
            ),
            audit_path=memory_audit,
            state_root=tmp_path / "state-none",
        )

    method = flat_mem0.FlatMem0Method(
        config, audit_path=memory_audit, state_root=tmp_path / "state"
    )
    outcome = CandidateMethodOutcome(
        run_index=4,
        messages=(
            {"role": "user", "content": [{"text": "Void stale invoices."}]},
            {"role": "assistant", "content": [{"text": "Done."}]},
        ),
        feedback=EpisodeFeedback.from_outcome(strict_success=True),
    )
    method.observe(outcome)

    # set_context reached both views through observe().
    writer = getattr(client, WRITER_ATTRIBUTE)
    embedder = getattr(client, EMBEDDER_ATTRIBUTE)
    assert (writer.run_index, writer.context_phase) == (4, "memory_write")
    assert (embedder.run_index, embedder.context_phase) == (4, "memory_write")

    # The method wrote its own memory audit, and the views wrote call records.
    assert [event["event"] for event in _events(memory_audit)] == ["memory_update"]
    assert client.converse_calls, "the memory writer should have called converse"
    calls = _events(call_audit)
    assert calls and {event["component"] for event in calls} <= {"mem0_writer", "mem0_embedder"}
    assert "mem0_writer" in {event["component"] for event in calls}
    assert all(event["run_index"] == 4 for event in calls)
    assert mem0_views.ARM == "flat_mem0"

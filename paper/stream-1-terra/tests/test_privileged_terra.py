# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Offline tests for the Terra Privileged Retrieval adapter (no model calls)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import continual_orchestration_bench.privileged_retrieval_runner as runner
from continual_orchestration_bench.bedrock_agent import FlatBedrockAgent
from continual_orchestration_bench.privileged_retrieval import PrivilegedRetrievalObservation

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("privileged_terra", HERE / "privileged_terra.py")
assert _spec is not None and _spec.loader is not None
adapter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(adapter)

TERRA_MESSAGE = {
    "role": "assistant",
    "content": [
        {"reasoningContent": {"redactedContent": b"\x00\x01opaque\xff"}},
        {"text": "Done."},
        {"toolUse": {"toolUseId": "t1", "name": "gmail_find_email", "input": {"q": "policy"}}},
    ],
}


def test_bytes_round_trip_exactly() -> None:
    safe = adapter.to_json_safe((TERRA_MESSAGE,))
    json.dumps(safe)  # JSON-serializable
    assert adapter.from_json_safe(safe) == (TERRA_MESSAGE,)


def test_safe_transcript_is_accepted_by_the_unmodified_selector() -> None:
    PrivilegedRetrievalObservation(
        run_index=0,
        family_id="stale_invoice_cleanup",
        policy_version="A",
        strict_success=True,
        task_environment_tool_calls=1,
        actor_messages=adapter.to_json_safe((TERRA_MESSAGE,)),
    )


def test_transcripts_without_bytes_are_unchanged() -> None:
    fixture = json.loads(
        (REPO / "tests" / "fixtures" / "privileged_retrieval_selector_replay.json").read_text(
            encoding="utf-8"
        )
    )
    assert adapter.to_json_safe(fixture) == fixture
    assert adapter.from_json_safe(fixture) == fixture


def test_install_swaps_only_the_runner_actor() -> None:
    original = runner.FlatBedrockAgent
    try:
        adapter.install()
        assert runner.FlatBedrockAgent is adapter.TerraPrivilegedAgent
        assert issubclass(adapter.TerraPrivilegedAgent, FlatBedrockAgent)
    finally:
        runner.FlatBedrockAgent = original

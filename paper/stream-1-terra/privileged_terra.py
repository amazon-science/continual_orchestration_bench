# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Run Privileged Retrieval with GPT-5.6 Terra without modifying src/.

GPT-5.6 Terra returns its redacted reasoning as raw bytes
(``reasoningContent.redactedContent``). The Privileged Retrieval runner in
src/ stores each successful transcript as canonical JSON so that it can be
replayed, and rejects bytes. Sonnet 5 transcripts contain no bytes, so that
runner is kept byte-identical to the code that produced the paper's Sonnet
Privileged Retrieval results.

This adapter wraps only the actor:
- transcripts leaving the actor carry bytes as ``{"__bytes_b64__": "<base64>"}``;
- replayed transcripts are turned back into bytes before they reach Bedrock.

Transcripts without bytes pass through unchanged. The selector, information
boundary, scoring, and checkpoints are the unmodified runner's.

Usage (normally via ``paper/stream-1-terra/run_arm.sh privileged``):
    uv run --frozen python paper/stream-1-terra/privileged_terra.py \\
        --benchmark legacy64 --model-id us.openai.gpt-5.6-terra ... --run-bedrock
"""

from __future__ import annotations

import base64
import dataclasses
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import continual_orchestration_bench.privileged_retrieval_runner as runner
from continual_orchestration_bench.bedrock_agent import AgentRun, FlatBedrockAgent
from continual_orchestration_bench.cli import build_parser

BYTES_TAG = "__bytes_b64__"


def to_json_safe(value: Any) -> Any:
    """Replace bytes with a tagged base64 object, leaving everything else intact."""
    if isinstance(value, (bytes, bytearray)):
        return {BYTES_TAG: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, Mapping):
        return {key: to_json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(to_json_safe(item) for item in value)
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    return value


def from_json_safe(value: Any) -> Any:
    """Invert ``to_json_safe``."""
    if isinstance(value, Mapping):
        if set(value) == {BYTES_TAG}:
            return base64.b64decode(value[BYTES_TAG])
        return {key: from_json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(from_json_safe(item) for item in value)
    if isinstance(value, list):
        return [from_json_safe(item) for item in value]
    return value


class TerraPrivilegedAgent(FlatBedrockAgent):
    """FlatBedrockAgent whose transcripts survive JSON storage and replay."""

    def run(
        self,
        *,
        history_messages: Sequence[Mapping[str, Any]] = (),
        **kwargs: Any,
    ) -> AgentRun:
        run = super().run(
            history_messages=tuple(from_json_safe(message) for message in history_messages),
            **kwargs,
        )
        return dataclasses.replace(
            run,
            messages=to_json_safe(run.messages),
            episode_messages=to_json_safe(run.episode_messages),
        )


def install() -> None:
    """Make the unmodified runner construct the Terra-safe actor."""
    runner.FlatBedrockAgent = TerraPrivilegedAgent


def main(argv: Sequence[str]) -> int:
    install()
    args = build_parser().parse_args(["run-privileged-retrieval", *argv])
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

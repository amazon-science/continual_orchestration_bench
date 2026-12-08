# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Named wrapper around the frozen benchmark's complete-episode FIFO ICL."""

import ast
import copy
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from continual_orchestration_bench.candidate_method import (
    CandidateMethod,
    CandidateMethodConfig,
    CandidateMethodOutcome,
)
from examples.methods.fifo_icl import FifoIclMethod


def _restore_checkpoint_bytes(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], ...]:
    restored = copy.deepcopy(tuple(messages))
    for message in restored:
        content = message.get("content", ())
        if not isinstance(content, Sequence) or isinstance(
            content,
            (str, bytes),
        ):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            reasoning = block.get("reasoningContent")
            if not isinstance(reasoning, dict):
                continue
            redacted = reasoning.get("redactedContent")
            if not isinstance(redacted, str) or not redacted.startswith(
                ("b'", 'b"'),
            ):
                continue
            try:
                hydrated = ast.literal_eval(redacted)
            except (SyntaxError, ValueError):
                continue
            if isinstance(hydrated, bytes):
                reasoning["redactedContent"] = hydrated
    return restored


class FlatIclMethod(FifoIclMethod):
    """Preserve the reference implementation while exposing the arm ID."""

    method_id = "flat_icl"

    def restore(
        self,
        completed: Sequence[CandidateMethodOutcome],
    ) -> None:
        for outcome in completed:
            self.observe(
                replace(
                    outcome,
                    messages=_restore_checkpoint_bytes(outcome.messages),
                )
            )


def build_method(config: CandidateMethodConfig) -> CandidateMethod:
    return FlatIclMethod(config)


__all__ = ["FlatIclMethod", "_restore_checkpoint_bytes", "build_method"]

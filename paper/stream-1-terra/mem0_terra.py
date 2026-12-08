# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Run the GPT-5.6 Terra Mem0 arm without the original run supervisor.

``methods/flat_mem0.py`` needs two audited Bedrock client views on the runtime
client (``terra56_mem0_writer_view`` and ``terra56_mem0_embedder_view``). The
original run supervisor created them and is not part of this repository.
``methods/mem0_views.py`` reconstructs them. This entry point makes the
unmodified ``run_candidate_capability()`` build its Bedrock client with the two
views attached, then runs ``methods.flat_mem0:build_method`` on the same stream,
catalog, and limits as the other Terra arms.

Usage (normally via ``paper/stream-1-terra/run_arm.sh mem0``):
    uv run --frozen --extra mem0 python paper/stream-1-terra/mem0_terra.py \\
        --model-id us.openai.gpt-5.6-terra --output ... --run-bedrock

The call audit is written to ``audit/<phase>/flat_mem0.jsonl`` and the method's
own memory audit to ``audit/<phase>/flat_mem0_memory.jsonl``, both under
``paper/stream-1-terra/``. The phase is ``TERRA56_PHASE`` (default ``full``).
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from methods.mem0_views import ARM, attach_views

import continual_orchestration_bench.candidate_capability_runner as runner
from continual_orchestration_bench.cli import build_parser

METHOD = "methods.flat_mem0:build_method"
DEFAULT_PHASE = "full"


def install(*, phase: str) -> None:
    """Make the runner's Bedrock client carry the writer and embedder views."""
    original = runner._client

    def client_with_views(**kwargs: Any) -> Any:
        client = original(**kwargs)
        attach_views(client, phase=phase)
        return client

    runner._client = client_with_views


def main(argv: Sequence[str]) -> int:
    os.environ.setdefault("TERRA56_PHASE", DEFAULT_PHASE)
    os.environ.setdefault("TERRA56_ARM", ARM)
    os.environ.setdefault("MEM0_TELEMETRY", "false")
    install(phase=os.environ["TERRA56_PHASE"])
    args = build_parser().parse_args(
        ["run-candidate-capability", "--method", METHOD, *argv]
    )
    return int(args.handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

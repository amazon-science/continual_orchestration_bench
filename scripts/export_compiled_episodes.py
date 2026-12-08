# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Export, or check, the frozen compiled episodes under data/compiled/.

Every episode is compiled deterministically by this repository. This script
writes them as plain JSON so they can be inspected without running the code:
the request, the initial world, the hidden assertions, and episode metadata.

    uv run --frozen python scripts/export_compiled_episodes.py           # write
    uv run --frozen python scripts/export_compiled_episodes.py --check   # verify

Files:
  data/compiled/stream-1.json       the 64 Stream 1 episodes (171-tool catalog)
  data/compiled/canonical-128.json  all 128 episodes (226-tool catalog); Stream 2
                                    is the subset listed in stream_2_run_indices
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from continual_orchestration_bench.bedrock_agent import tool_catalog_metadata
from continual_orchestration_bench.candidate_capability_runner import (
    compile_candidate_capability_episodes,
    compile_unified_continual_episodes,
)
from continual_orchestration_bench.candidate_common import CANDIDATE_EXPOSED_MCPS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "compiled"
CANONICAL_GATE = ROOT / "data" / "candidate_selection" / "unified_continual_8x8_gate.json"
STREAM_2_RUN_INDICES = (
    3, 4, 5, 7, 8, 9, 10, 15, 16, 19, 20, 22, 25, 27, 28, 29,
    32, 33, 36, 38, 41, 42, 45, 47, 51, 52, 53, 54, 57, 59, 60, 61,
    64, 65, 67, 71, 73, 75, 76, 79, 82, 83, 85, 87, 89, 92, 93, 95,
    96, 100, 102, 103, 107, 108, 109, 111, 112, 113, 117, 119, 120, 125, 126, 127,
)  # fmt: skip


def _catalog(exposed_mcps: Any) -> dict[str, Any]:
    meta = tool_catalog_metadata(exposed_mcps)
    return {
        "exposed_mcps": list(exposed_mcps),
        "tool_count": meta["tool_count"],
        "sha256": meta["sha256"],
    }


def _episodes(compiled: Any) -> list[dict[str, Any]]:
    return [
        {"run_index": item.run_index, "episode": item.metadata(), "task": item.task}
        for item in sorted(compiled, key=lambda episode: episode.run_index)
    ]


def build() -> dict[str, dict[str, Any]]:
    canonical_mcps = json.loads(CANONICAL_GATE.read_text(encoding="utf-8"))["exposed_mcps"]
    stream_1 = _episodes(compile_candidate_capability_episodes())
    canonical = _episodes(compile_unified_continual_episodes())
    families = sorted(
        {
            item["episode"]["family_id"]
            for item in canonical
            if item["run_index"] in STREAM_2_RUN_INDICES
        }
    )
    return {
        "stream-1.json": {
            "schema": "continual-orchestration-bench.compiled-episodes.v1",
            "stream": "stream-1",
            "description": "Stream 1: 32 Policy A episodes, then 32 matched Policy B episodes.",
            "tool_catalog": _catalog(CANDIDATE_EXPOSED_MCPS),
            "episode_count": len(stream_1),
            "episodes": stream_1,
        },
        "canonical-128.json": {
            "schema": "continual-orchestration-bench.compiled-episodes.v1",
            "stream": "canonical-128",
            "description": (
                "All eight families: 64 Policy A episodes, then 64 Policy B episodes. "
                "Stream 2 is the subset in stream_2_run_indices."
            ),
            "tool_catalog": _catalog(canonical_mcps),
            "stream_2_run_indices": list(STREAM_2_RUN_INDICES),
            "stream_2_families": families,
            "episode_count": len(canonical),
            "episodes": canonical,
        },
    }


def _render(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify instead of writing")
    args = parser.parse_args(argv)
    outputs = build()
    if args.check:
        stale = [
            name
            for name, payload in outputs.items()
            if not (OUT / name).is_file()
            or (OUT / name).read_text(encoding="utf-8") != _render(payload)
        ]
        for name in stale:
            print(f"MISMATCH data/compiled/{name}")
        if not stale:
            print("data/compiled/ matches the episodes compiled by this repository.")
        return 1 if stale else 0
    OUT.mkdir(parents=True, exist_ok=True)
    for name, payload in outputs.items():
        (OUT / name).write_text(_render(payload), encoding="utf-8")
        print(f"wrote data/compiled/{name} ({payload['episode_count']} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

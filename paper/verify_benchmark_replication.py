# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Verify that this repository regenerates the exact benchmark used in the paper.

No model calls are made. For every episode in a released result artifact, the
episode is recompiled from this repository and compared with the artifact's
recorded episode metadata and complete task contract (request, initial world,
and hidden assertions). The recorded final world is then re-graded with the
pinned AutomationBench rubric and must reproduce the recorded strict success
and partial credit. The artifact's tool-catalog hash is also recomputed.

Usage:
    uv run --frozen python paper/verify_benchmark_replication.py RESULT.json [...]

The stream is selected from each artifact's schema:
  * stream-1 (Tables 3, 6, 8): 64 episodes, 171 tools.
  * canonical 128-episode stream, of which stream-2 is a 64-episode
    subset: 226 tools.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from continual_orchestration_bench.bedrock_agent import tool_catalog_metadata
from continual_orchestration_bench.candidate_capability_runner import (
    compile_candidate_capability_episodes,
    compile_unified_continual_episodes,
)
from continual_orchestration_bench.candidate_common import CANDIDATE_EXPOSED_MCPS

STREAM1_SCHEMA = "continual-orchestration-bench.candidate-selection-gate.v2"
CANONICAL128_SCHEMA_PREFIX = "continual-orchestration-bench.unified-eight-family-8x8."


def _digest(value: Any) -> str:
    rendered = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _recorded_score(record: Mapping[str, Any]) -> tuple[bool, float]:
    score = record["score"]
    return bool(score["strict_success"]), round(float(score["partial_credit"]), 12)


def _regrade(
    task: Mapping[str, Any],
    record: Mapping[str, Any],
    allowed_services: Sequence[str],
) -> tuple[bool, float]:
    """Re-score the recorded final world with the pinned AutomationBench rubric."""
    from automationbench.rubric import partial_credit, task_completed_correctly
    from automationbench.schema.world import WorldState

    info = copy.deepcopy(task["info"])
    initial_state = copy.deepcopy(info["initial_state"])
    initial_state.setdefault("meta", {})["allowed_services"] = list(allowed_services)
    info["initial_state"] = copy.deepcopy(initial_state)
    state = {
        "info": info,
        "initial_state": initial_state,
        "world": WorldState(**copy.deepcopy(record["final_world"])),
    }
    # Same order as the benchmark evaluator: partial_credit() populates the
    # assertion results that task_completed_correctly() reads.
    credit = float(partial_credit(state))
    return bool(task_completed_correctly(state)), round(credit, 12)


def _stream(artifact: Mapping[str, Any]) -> tuple[str, Callable[[], Sequence[Any]], Any]:
    schema = str(artifact.get("stream", {}).get("schema", ""))
    if schema == STREAM1_SCHEMA:
        return "stream-1", compile_candidate_capability_episodes, CANDIDATE_EXPOSED_MCPS
    if schema.startswith(CANONICAL128_SCHEMA_PREFIX):
        return "canonical-128", compile_unified_continual_episodes, None
    raise ValueError(f"Unrecognized stream schema: {schema!r}")


def verify(path: Path, compiled_cache: dict[str, dict[int, Any]]) -> bool:
    artifact = json.loads(path.read_text(encoding="utf-8"))
    name, compile_stream, exposed_mcps = _stream(artifact)
    if name not in compiled_cache:
        compiled_cache[name] = {item.run_index: item for item in compile_stream()}
    compiled = compiled_cache[name]

    recorded_catalog = artifact["tool_catalog"]["sha256"]
    if exposed_mcps is not None:
        catalog_ok = tool_catalog_metadata(exposed_mcps)["sha256"] == recorded_catalog
    else:
        mcps = artifact["tool_catalog"].get("exposed_mcps") or artifact["stream"].get(
            "tool_catalog", {}
        ).get("exposed_mcps")
        catalog_ok = bool(mcps) and tool_catalog_metadata(mcps)["sha256"] == recorded_catalog

    allowed_services = list(exposed_mcps or artifact["tool_catalog"]["exposed_mcps"])
    mismatches = []
    regraded = 0
    for record in artifact["episodes"]:
        episode = compiled.get(int(record["run_index"]))
        if episode is None:
            mismatches.append((record["run_index"], "missing"))
            continue
        if _digest(episode.metadata()) != _digest(record["episode"]):
            mismatches.append((record["run_index"], "episode_metadata"))
        if _digest(episode.task) != _digest(record["task_contract"]):
            mismatches.append((record["run_index"], "task_contract"))
        if _regrade(episode.task, record, allowed_services) != _recorded_score(record):
            mismatches.append((record["run_index"], "score (re-graded final world)"))
        regraded += 1

    count = len(artifact["episodes"])
    matched = count - len({index for index, _ in mismatches})
    status = "OK" if catalog_ok and not mismatches else "MISMATCH"
    print(
        f"{status}  {path}  stream={name}  episodes={matched}/{count}  "
        f"regraded={regraded}  "
        f"tool_catalog={'match' if catalog_ok else 'MISMATCH'} ({recorded_catalog[:12]})"
    )
    for index, field in mismatches[:10]:
        print(f"      run_index={index}: {field} differs")
    return status == "OK"


def main(argv: Sequence[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    cache: dict[str, dict[int, Any]] = {}
    results = [verify(Path(item), cache) for item in argv]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

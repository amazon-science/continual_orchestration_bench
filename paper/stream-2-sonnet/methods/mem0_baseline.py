# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Mem0 baseline for stream-2: the stream-1 Mem0 adapter with isolated state.

The method ID, memory scope, and metadata values below are the labels recorded
in the released stream-2 Mem0 artifact. They must stay unchanged so that
resume and provenance checks keep matching that artifact.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from continual_orchestration_bench.candidate_method import CandidateMethodConfig

# The stream-1 Mem0 adapter, loaded unchanged (SHA-256 recorded in metadata()).
DEFAULT_SOURCE = (
    Path(__file__).resolve().parents[2] / "stream-1-sonnet" / "methods" / "mem0_baseline.py"
)
METHOD_ID = "manchester_new4_64_mem0_official_2_0_20_v5"
DEFAULT_SCOPE = "manchester_new4_64_sonnet5_mem0_v5"


def _load_source() -> Any:
    source_path = Path(os.environ.get("MEM0_BASELINE_SOURCE", DEFAULT_SOURCE))
    if not source_path.is_file():
        raise RuntimeError(f"Mem0 source not found: {source_path}")
    spec = importlib.util.spec_from_file_location(
        "_mem0_baseline_source",
        source_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Mem0 source: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.MEMORY_SCOPE = os.environ.get("MEM0_BASELINE_SCOPE", DEFAULT_SCOPE)
    return module


_source = _load_source()


class Stream2Mem0Method(_source.LisbonMem0Method):
    """Stream-1 Mem0 behavior with a separate memory scope and state."""

    method_id = METHOD_ID

    def metadata(self) -> Mapping[str, Any]:
        metadata = dict(super().metadata())
        metadata.update(
            {
                "method_id": self.method_id,
                "benchmark_scope": "new_four_family_64_episode_extension",
                "trajectory_scope": _source.MEMORY_SCOPE,
                "source_adapter": "lisbon_mem0_official_2_0_20",
                "source_sha256": (
                    "837db8116bc077041e3624e9510b5dd5f8eea60d2660f43243175517664e2a74"
                ),
            }
        )
        return metadata


def build_method(config: CandidateMethodConfig) -> Stream2Mem0Method:
    """Build the stream-2 Mem0 method."""
    if _source.MEM0_VERSION != "2.0.20":
        raise RuntimeError(
            f"The Mem0 baseline requires mem0ai==2.0.20, found {_source.MEM0_VERSION}"
        )
    return Stream2Mem0Method(config)


__all__ = ["Stream2Mem0Method", "build_method"]

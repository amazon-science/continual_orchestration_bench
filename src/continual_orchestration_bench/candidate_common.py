# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Shared catalog and trace helpers for candidate-family selection gates."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from .automationbench_runtime import (
    AutomationBenchRuntime,
    TaskScore,
    ToolExecution,
)
from .families import EXPOSED_MCPS, service_for_tool, tool_functions_for_mcps

CANDIDATE_EXPOSED_MCPS = (
    *EXPOSED_MCPS,
    "gorgias",
    "jira",
    "zoom",
    "docusign",
    "monday",
    "confluence",
)

NATIVE_EXPANSION_EXPOSED_MCPS = (
    *CANDIDATE_EXPOSED_MCPS,
    "mailchimp",
)


def candidate_runtime(task: Mapping[str, Any]) -> AutomationBenchRuntime:
    """Create a native runtime under the frozen candidate-selection catalog."""
    return AutomationBenchRuntime(
        task,
        exposed_mcps=CANDIDATE_EXPOSED_MCPS,
    )


def candidate_catalog_metadata() -> dict[str, Any]:
    """Describe the catalog shared by every candidate family."""
    return _catalog_metadata(CANDIDATE_EXPOSED_MCPS)


def native_expansion_runtime(
    task: Mapping[str, Any],
) -> AutomationBenchRuntime:
    """Create a runtime for the next-wave native-family pilots."""
    return AutomationBenchRuntime(
        task,
        exposed_mcps=NATIVE_EXPANSION_EXPOSED_MCPS,
    )


def native_expansion_catalog_metadata() -> dict[str, Any]:
    """Describe the catalog shared by all next-wave native pilots."""
    return _catalog_metadata(NATIVE_EXPANSION_EXPOSED_MCPS)


def _catalog_metadata(exposed_mcps: Sequence[str]) -> dict[str, Any]:
    tools = tool_functions_for_mcps(exposed_mcps)
    names = sorted(tool.__name__ for tool in tools)
    return {
        "exposed_mcps": list(exposed_mcps),
        "tool_count": len(names),
        "tools_by_mcp": {
            mcp: sum(name.startswith(f"{mcp}_") for name in names)
            for mcp in exposed_mcps
        },
    }


def trace_summary(
    calls: Sequence[ToolExecution],
) -> dict[str, Any]:
    """Summarize an executable gold trace by tool and MCP boundary."""
    names = [call.tool_name for call in calls]
    boundaries = [
        service_for_tool(name, CANDIDATE_EXPOSED_MCPS) or "unknown"
        for name in names
    ]
    return {
        "tool_call_count": len(calls),
        "tool_names": names,
        "mcp_sequence": boundaries,
        "tool_counts": dict(sorted(Counter(names).items())),
        "mcp_counts": dict(sorted(Counter(boundaries).items())),
        "error_tool_calls": sum(call.is_error for call in calls),
    }


def score_dict(score: TaskScore) -> dict[str, Any]:
    return score.to_dict()


__all__ = [
    "CANDIDATE_EXPOSED_MCPS",
    "NATIVE_EXPANSION_EXPOSED_MCPS",
    "candidate_catalog_metadata",
    "candidate_runtime",
    "native_expansion_catalog_metadata",
    "native_expansion_runtime",
    "score_dict",
    "trace_summary",
]

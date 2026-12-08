# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Direct native AutomationBench execution without policy interception."""

from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .families import EXPOSED_MCPS, tool_functions_for_mcps


@dataclass(frozen=True)
class ToolExecution:
    """One native tool result retained in the raw episode transcript."""

    tool_name: str
    arguments: Mapping[str, Any]
    output: Any
    is_error: bool


@dataclass(frozen=True)
class TaskScore:
    partial_credit: float
    strict_success: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "partial_credit": self.partial_credit,
            "strict_success": self.strict_success,
        }


class AutomationBenchRuntime:
    """Execute a compiled task through unchanged AutomationBench tools."""

    def __init__(
        self,
        task: Mapping[str, Any],
        *,
        exposed_mcps: Sequence[str] = EXPOSED_MCPS,
    ) -> None:
        from automationbench.schema.world import WorldState

        self.task = copy.deepcopy(dict(task))
        info = self.task.get("info")
        if not isinstance(info, Mapping):
            raise TypeError("Task info must be an object")
        initial_state = info.get("initial_state")
        assertions = info.get("assertions")
        if not isinstance(initial_state, Mapping):
            raise TypeError("Task initial_state must be an object")
        if not isinstance(assertions, list):
            raise TypeError("Task assertions must be a list")

        selected_mcps = tuple(dict.fromkeys(exposed_mcps))
        if not selected_mcps:
            raise ValueError("At least one MCP boundary must be exposed")
        normalized_initial_state = copy.deepcopy(dict(initial_state))
        meta = normalized_initial_state.setdefault("meta", {})
        if not isinstance(meta, dict):
            raise TypeError("Task meta state must be an object")
        meta["allowed_services"] = list(selected_mcps)

        self.initial_state = normalized_initial_state
        self.world = WorldState(**copy.deepcopy(self.initial_state))
        self.info = copy.deepcopy(dict(info))
        self.info["initial_state"] = copy.deepcopy(self.initial_state)
        self.exposed_mcps = selected_mcps
        self._tools = {
            tool.__name__: tool
            for tool in tool_functions_for_mcps(selected_mcps)
        }
        self.calls: list[ToolExecution] = []
        self._assertion_results: tuple[dict[str, Any], ...] = ()

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    @property
    def assertion_results(self) -> tuple[dict[str, Any], ...]:
        """Return evaluator-only diagnostics from the latest score call."""
        return copy.deepcopy(self._assertion_results)

    def execute(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
    ) -> ToolExecution:
        """Invoke the selected native function with no organizational guard."""
        tool = self._tools.get(tool_name)
        if tool is None:
            execution = ToolExecution(
                tool_name=tool_name,
                arguments=dict(arguments),
                output={
                    "error": {
                        "code": "UNKNOWN_TOOL",
                        "message": f"Unknown tool: {tool_name}",
                    }
                },
                is_error=True,
            )
            self.calls.append(execution)
            return execution

        normalized = {
            key: value
            for key, value in arguments.items()
            if not (isinstance(value, dict) and not value)
        }
        if "world" in inspect.signature(tool).parameters:
            normalized["world"] = self.world
        try:
            raw_output = tool(**normalized)
            output = self._structured_output(raw_output)
            is_error = (
                isinstance(output, Mapping) and "error" in output and not output.get("success")
            )
        # Third-party benchmark tools may raise heterogeneous provider errors.
        except Exception as error:  # noqa: BLE001
            output = {
                "error": {
                    "code": type(error).__name__,
                    "message": str(error),
                }
            }
            is_error = True

        execution = ToolExecution(
            tool_name=tool_name,
            arguments=dict(arguments),
            output=output,
            is_error=is_error,
        )
        self.calls.append(execution)
        return execution

    def score(self) -> TaskScore:
        """Score the final world with native AutomationBench assertions."""
        from automationbench.rubric import (
            partial_credit,
            task_completed_correctly,
        )

        state = {
            "info": self.info,
            "initial_state": copy.deepcopy(self.initial_state),
            "world": self.world,
        }
        partial = float(partial_credit(state))
        strict = bool(task_completed_correctly(state))
        self._assertion_results = tuple(copy.deepcopy(state.get("_assertion_results", [])))
        return TaskScore(
            partial_credit=partial,
            strict_success=strict,
        )

    @staticmethod
    def _structured_output(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

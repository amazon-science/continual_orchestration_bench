# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Hard native AutomationBench tasks for stateless difficulty calibration."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .candidate_common import NATIVE_EXPANSION_EXPOSED_MCPS
from .families import EXPOSED_MCPS, service_for_tool, tool_functions_for_mcps

CALIBRATION_SLICE_ID = "hard-native-v1"
AUTOMATIONBENCH_REVISION = "4a8e1061254004d9dac807054eed33fad7d1ff14"

# These are native public tasks, including AutomationBench's deterministic
# production-noise injection. Selection is structural, not based on model outcomes.
HARD_NATIVE_TASKS = (
    "marketing.event_sponsorship_screen",
    "marketing.voice_of_customer",
    "support.freshdesk_faq_drafts",
    "support.freshdesk_csat_followup",
    "sales.feedback_routing",
    "operations.vendor_compliance_audit",
    "operations.holiday_coverage_planning",
    "finance.qb_void_stale_invoices",
)

NEAR_SOLVABLE_NATIVE_CORE = (
    "marketing.event_sponsorship_screen",
    "support.freshdesk_csat_followup",
    "sales.feedback_routing",
    "finance.qb_void_stale_invoices",
)

HARD_NATIVE_SCREENING_MCPS = (
    *NATIVE_EXPANSION_EXPOSED_MCPS,
    "hubspot",
    "zendesk",
    "asana",
)


@dataclass(frozen=True)
class NativeCalibrationEpisode:
    """One unmodified public AutomationBench task."""

    task_name: str
    domain: str
    example_id: int
    system_prompt: str
    user_request: str
    task: dict[str, Any]

    def metadata(
        self,
        exposed_mcps: Sequence[str] = EXPOSED_MCPS,
    ) -> dict[str, Any]:
        info = self.task["info"]
        tools = tuple(str(name) for name in info["zapier_tools"])
        assertions = info["assertions"]
        serialized = json.dumps(
            self.task,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        assertion_types = Counter(str(item.get("type", "unknown")) for item in assertions)
        return {
            "slice_id": CALIBRATION_SLICE_ID,
            "task_name": self.task_name,
            "domain": self.domain,
            "example_id": self.example_id,
            "task_contract_sha256": hashlib.sha256(serialized).hexdigest(),
            "recommended_tools": list(tools),
            "recommended_tool_count": len(tools),
            "mcp_boundaries": sorted(
                {
                    service
                    for name in tools
                    if (
                        service := service_for_tool(
                            name,
                            exposed_mcps,
                        )
                    )
                    is not None
                }
            ),
            "assertion_count": len(assertions),
            "assertion_types": dict(sorted(assertion_types.items())),
            "world_services": sorted(
                key for key in info["initial_state"] if key != "meta"
            ),
            "user_request": self.user_request,
        }


def _prompt_text(prompt: list[dict[str, Any]], role: str) -> str:
    values = [str(item["content"]) for item in prompt if item.get("role") == role]
    if len(values) != 1:
        raise ValueError(f"Expected exactly one {role} prompt, found {len(values)}")
    return values[0]


@lru_cache(maxsize=6)
def _domain_tasks(domain: str) -> tuple[dict[str, Any], ...]:
    module = importlib.import_module(f"automationbench.domains.{domain}.tasks")
    dataset_factory = getattr(module, f"get_{domain}_dataset")
    tasks = []
    for dataset_row in dataset_factory():
        row = copy.deepcopy(dict(dataset_row))
        info = json.loads(row["info"])
        task_name = str(info["task_name"])
        row["task"] = task_name
        row["info"] = info
        tasks.append(row)
    return tuple(tasks)


def load_native_calibration_episode(task_name: str) -> NativeCalibrationEpisode:
    """Load one exact public task by its stable AutomationBench task name."""
    try:
        domain, _ = task_name.split(".", maxsplit=1)
    except ValueError:
        raise ValueError(f"Invalid AutomationBench task name: {task_name}") from None
    for task in _domain_tasks(domain):
        if task["task"] == task_name:
            prompt = task["prompt"]
            return NativeCalibrationEpisode(
                task_name=task_name,
                domain=domain,
                example_id=int(task["example_id"]),
                system_prompt=_prompt_text(prompt, "system"),
                user_request=_prompt_text(prompt, "user"),
                task=copy.deepcopy(task),
            )
    raise ValueError(f"Unknown AutomationBench task: {task_name}")


def load_hard_native_slice(
    task_names: tuple[str, ...] = HARD_NATIVE_TASKS,
) -> tuple[NativeCalibrationEpisode, ...]:
    """Load the selected hard slice in its frozen evaluation order."""
    if len(set(task_names)) != len(task_names):
        raise ValueError("Calibration task names must be unique")
    return tuple(load_native_calibration_episode(name) for name in task_names)


def validate_hard_native_slice(
    task_names: tuple[str, ...] = HARD_NATIVE_TASKS,
    *,
    exposed_mcps: Sequence[str] = EXPOSED_MCPS,
) -> dict[str, Any]:
    """Check catalog coverage and native evaluator integrity without model calls."""
    selected_mcps = tuple(dict.fromkeys(exposed_mcps))
    catalog = {
        tool.__name__
        for tool in tool_functions_for_mcps(selected_mcps)
    }
    task_results = []
    for episode in load_hard_native_slice(task_names):
        metadata = episode.metadata(selected_mcps)
        missing_tools = sorted(set(metadata["recommended_tools"]) - catalog)
        runtime = AutomationBenchRuntime(
            episode.task,
            exposed_mcps=selected_mcps,
        )
        baseline = runtime.score()
        assertion_results = runtime.assertion_results
        evaluator_errors = [
            dict(result) for result in assertion_results if result.get("error")
        ]
        accepted = (
            not missing_tools
            and len(metadata["mcp_boundaries"]) >= 3
            and metadata["assertion_count"] > 0
            and len(assertion_results) == metadata["assertion_count"]
            and not evaluator_errors
            and not baseline.strict_success
            and baseline.partial_credit == 0.0
        )
        task_results.append(
            {
                **metadata,
                "missing_from_tool_catalog": missing_tools,
                "initial_state_score": baseline.to_dict(),
                "evaluated_assertion_count": len(assertion_results),
                "evaluator_errors": evaluator_errors,
                "accepted": accepted,
            }
        )

    return {
        "slice_id": CALIBRATION_SLICE_ID,
        "automationbench_revision": AUTOMATIONBENCH_REVISION,
        "accepted": all(item["accepted"] for item in task_results),
        "task_count": len(task_results),
        "domains": sorted({item["domain"] for item in task_results}),
        "exposed_mcps": list(selected_mcps),
        "tool_count": len(catalog),
        "tasks": task_results,
    }

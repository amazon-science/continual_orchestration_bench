# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Direct Bedrock Converse loop for a flat AutomationBench agent."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from automationbench.tools.zapier.meta import ToolRegistry
from botocore.exceptions import (
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
)

from .automationbench_runtime import AutomationBenchRuntime
from .families import EXPOSED_MCPS, tool_functions_for_mcps
from .models import EVALUATOR_MODEL_ID

DEFAULT_REGION = "us-east-1"
DEFAULT_REQUEST_ATTEMPTS = 5

_SYSTEM_ADDENDUM = """You are the flat continual-orchestration benchmark agent.

Complete the user's operational request by using the available enterprise
tools. The tool catalog is intentionally broad. Inspect authoritative current
records and policies as needed, perform every required write, and avoid
unrequested writes. Tool results are authoritative. Never invent identifiers
or claim a write succeeded when its tool result says otherwise.

You may issue independent tool calls in parallel. Do not repeat successful
calls. When the operation is complete or cannot be completed, return a concise
final response. Do not expose private reasoning."""


class BedrockAgentError(RuntimeError):
    """Raised when Bedrock cannot produce a valid agent turn."""


@dataclass(frozen=True)
class AgentRun:
    messages: tuple[dict[str, Any], ...]
    episode_messages: tuple[dict[str, Any], ...]
    final_response: str
    stop_reason: str
    model_invocations: int
    input_tokens: int
    output_tokens: int
    model_latency_ms: float
    wall_clock_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": [copy.deepcopy(message) for message in self.episode_messages],
            "request_context_message_count": len(self.messages),
            "final_response": self.final_response,
            "stop_reason": self.stop_reason,
            "metrics": {
                "model_invocations": self.model_invocations,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "model_latency_ms": round(self.model_latency_ms, 3),
                "wall_clock_ms": round(self.wall_clock_ms, 3),
            },
        }


@lru_cache(maxsize=8)
def _catalog_data(
    exposed_mcps: tuple[str, ...],
) -> tuple[tuple[dict[str, Any], ...], str]:
    functions = {
        tool.__name__: tool
        for tool in tool_functions_for_mcps(exposed_mcps)
    }
    registry = ToolRegistry(list(functions.values()))
    tools = tuple(
        {
            "toolSpec": {
                "name": item["name"],
                "description": item["description"],
                "inputSchema": {
                    "json": _normalize_parameter_schema(
                        item["parameters"],
                        functions[item["name"]],
                    )
                },
            }
        }
        for item in sorted(
            registry._tool_info,
            key=lambda value: value["name"],
        )
    )
    rendered = json.dumps(
        tools,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return tools, hashlib.sha256(rendered).hexdigest()


def _normalize_parameter_schema(
    schema: Mapping[str, Any],
    tool: Any,
) -> dict[str, Any]:
    """Correct required fields using the native function defaults."""
    normalized = copy.deepcopy(dict(schema))
    normalized["required"] = [
        name
        for name, parameter in inspect.signature(tool).parameters.items()
        if name != "world"
        and parameter.default is inspect.Parameter.empty
        and parameter.kind
        not in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }
    ]
    return normalized


def bedrock_tool_specs(
    exposed_mcps: Sequence[str] = EXPOSED_MCPS,
) -> tuple[dict[str, Any], ...]:
    """Return one explicit MCP catalog in Bedrock format."""
    selected = tuple(dict.fromkeys(exposed_mcps))
    return copy.deepcopy(_catalog_data(selected)[0])


def tool_catalog_metadata(
    exposed_mcps: Sequence[str] = EXPOSED_MCPS,
) -> dict[str, Any]:
    selected = tuple(dict.fromkeys(exposed_mcps))
    tools, digest = _catalog_data(selected)
    rendered = json.dumps(
        tools,
        sort_keys=True,
        separators=(",", ":"),
    )
    counts = {
        service: sum(item["toolSpec"]["name"].startswith(service + "_") for item in tools)
        for service in selected
    }
    return {
        "exposed_mcps": list(selected),
        "tool_count": len(tools),
        "tools_by_mcp": counts,
        "sha256": digest,
        "serialized_characters": len(rendered),
    }


def _result_content(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, (dict, list)):
        return [{"json": value}]
    return [{"text": str(value)}]


def _response_text(content: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(str(block["text"]) for block in content if "text" in block).strip()


def _append_message(
    messages: list[dict[str, Any]],
    message: Mapping[str, Any],
) -> None:
    copied = copy.deepcopy(dict(message))
    if messages and messages[-1].get("role") == copied.get("role"):
        previous_content = messages[-1].get("content")
        current_content = copied.get("content")
        if isinstance(previous_content, list) and isinstance(current_content, list):
            previous_content.extend(current_content)
            return
    messages.append(copied)


class FlatBedrockAgent:
    """Run one flat, full-tool episode through Bedrock Converse."""

    def __init__(
        self,
        *,
        bedrock_runtime: Any,
        model_id: str = EVALUATOR_MODEL_ID,
        max_turns: int = 50,
        max_tokens: int = 8192,
        request_attempts: int = DEFAULT_REQUEST_ATTEMPTS,
        retry_base_seconds: float = 1.0,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be positive")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if request_attempts < 1:
            raise ValueError("request_attempts must be positive")
        if retry_base_seconds < 0:
            raise ValueError("retry_base_seconds cannot be negative")
        self.bedrock_runtime = bedrock_runtime
        self.model_id = model_id
        self.max_turns = max_turns
        self.max_tokens = max_tokens
        self.request_attempts = request_attempts
        self.retry_base_seconds = retry_base_seconds

    def _converse(self, request: Mapping[str, Any]) -> Mapping[str, Any]:
        transient_errors = (
            ConnectionClosedError,
            EndpointConnectionError,
            ReadTimeoutError,
        )
        for attempt in range(self.request_attempts):
            try:
                return self.bedrock_runtime.converse(**dict(request))
            except transient_errors:
                if attempt + 1 >= self.request_attempts:
                    raise
                delay = min(
                    self.retry_base_seconds * (2**attempt),
                    8.0,
                )
                time.sleep(delay)
        raise AssertionError("Unreachable Bedrock retry state")

    def run(
        self,
        *,
        runtime: AutomationBenchRuntime,
        system_prompt: str,
        user_request: str,
        history_messages: Sequence[Mapping[str, Any]] = (),
        turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> AgentRun:
        messages: list[dict[str, Any]] = []
        for message in history_messages:
            _append_message(messages, message)
        current_request = {
            "role": "user",
            "content": [{"text": user_request}],
        }
        _append_message(messages, current_request)
        episode_messages = [copy.deepcopy(current_request)]
        system = [{"text": system_prompt + "\n\n" + _SYSTEM_ADDENDUM}]
        tool_specs = list(bedrock_tool_specs(runtime.exposed_mcps))
        input_tokens = 0
        output_tokens = 0
        model_latency_ms = 0.0
        model_invocations = 0
        final_response = ""
        stop_reason = "max_turns"
        started = time.perf_counter()

        for _ in range(self.max_turns):
            request = {
                "modelId": self.model_id,
                "system": system,
                "messages": messages,
                "inferenceConfig": {"maxTokens": self.max_tokens},
                "toolConfig": {"tools": tool_specs},
            }
            call_started = time.perf_counter()
            try:
                response = self._converse(request)
            except Exception as error:
                raise BedrockAgentError(
                    f"Bedrock Converse failed for {self.model_id}: {error}"
                ) from error
            measured_latency = (time.perf_counter() - call_started) * 1000.0
            usage = response.get("usage", {})
            model_invocations += 1
            input_tokens += int(usage.get("inputTokens", 0))
            output_tokens += int(usage.get("outputTokens", 0))
            metrics = response.get("metrics", {})
            model_latency_ms += float(metrics.get("latencyMs", measured_latency))

            try:
                assistant = copy.deepcopy(response["output"]["message"])
                content = assistant["content"]
            except (KeyError, TypeError):
                raise BedrockAgentError(
                    "Bedrock response is missing output.message.content"
                ) from None
            if not isinstance(content, list) or not content:
                raise BedrockAgentError("Bedrock returned empty assistant content")
            messages.append(assistant)
            episode_messages.append(copy.deepcopy(assistant))

            tool_uses = [
                block["toolUse"]
                for block in content
                if isinstance(block, Mapping) and "toolUse" in block
            ]
            if turn_callback is not None:
                turn_callback(
                    {
                        "model_invocation": model_invocations,
                        "stop_reason": str(
                            response.get("stopReason", "unknown")
                        ),
                        "tool_use_count": len(tool_uses),
                        "input_tokens": int(usage.get("inputTokens", 0)),
                        "output_tokens": int(usage.get("outputTokens", 0)),
                    }
                )
            if not tool_uses:
                final_response = _response_text(content)
                stop_reason = str(response.get("stopReason", "end_turn"))
                break

            results = []
            for tool_use in tool_uses:
                tool_use_id = tool_use.get("toolUseId")
                tool_name = tool_use.get("name")
                arguments = tool_use.get("input", {})
                if not isinstance(tool_use_id, str) or not tool_use_id:
                    raise BedrockAgentError("Bedrock tool call is missing toolUseId")
                if not isinstance(tool_name, str) or not tool_name:
                    raise BedrockAgentError("Bedrock tool call is missing a name")
                if not isinstance(arguments, Mapping):
                    raise BedrockAgentError(f"Tool input for {tool_name} must be an object")
                execution = runtime.execute(tool_name, arguments)
                result: dict[str, Any] = {
                    "toolUseId": tool_use_id,
                    "content": _result_content(execution.output),
                }
                if execution.is_error:
                    result["status"] = "error"
                results.append({"toolResult": result})
            tool_message = {"role": "user", "content": results}
            messages.append(tool_message)
            episode_messages.append(copy.deepcopy(tool_message))

        wall_clock_ms = (time.perf_counter() - started) * 1000.0
        return AgentRun(
            messages=tuple(messages),
            episode_messages=tuple(episode_messages),
            final_response=final_response,
            stop_reason=stop_reason,
            model_invocations=model_invocations,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_latency_ms=model_latency_ms,
            wall_clock_ms=wall_clock_ms,
        )

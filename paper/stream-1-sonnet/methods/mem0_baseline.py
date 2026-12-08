# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Official Mem0 memory arm for the frozen legacy 64-episode benchmark."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault(
    "MEM0_DIR",
    str(Path(__file__).resolve().parents[1] / "state" / "mem0_config"),
)

from botocore.exceptions import (
    ClientError,
    ConnectionClosedError,
    EndpointConnectionError,
    ReadTimeoutError,
)
from mem0 import Memory

from continual_orchestration_bench.bedrock_agent import (
    AgentRun,
    FlatBedrockAgent,
)
from continual_orchestration_bench.candidate_method import (
    CandidateMethod,
    CandidateMethodConfig,
    CandidateMethodEpisode,
    CandidateMethodOutcome,
)

METHOD_ID = "lisbon_mem0_official_2_0_20"
MEM0_VERSION = importlib.metadata.version("mem0ai")
MEMORY_SCOPE = "lisbon_legacy64_trajectory"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIMENSIONS = 1024
RETRIEVAL_LIMIT = 6
RETRIEVAL_THRESHOLD = 0.15
MAX_RENDERED_MEMORY_CHARACTERS = 12_000
REQUEST_CHARACTER_LIMIT = 1_200
RESPONSE_CHARACTER_LIMIT = 800
MEMORY_CALL_ATTEMPTS = 5
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_PATH = ROOT / "audit" / "lisbon_mem0_audit.jsonl"

MEMORY_INSTRUCTIONS = """Store reusable procedural experience for an enterprise
tool-using agent. Extract workflow and routing lessons, relevant ordered tool
names, policy-discovery behavior, argument-field corrections, observed tool
errors, and whether the route succeeded or failed. Treat failed routes as
anti-examples, not recipes. Do not retain customer names, record identifiers,
dates, amounts, addresses, message bodies, or other task-specific values.
Do not invent a policy rule or missing action. Current request, current policy,
and current tool output always override prior memory."""

_TRANSIENT_ERROR_CODES = {
    "InternalServerException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ServiceQuotaExceededException",
    "ServiceUnavailableException",
    "ThrottlingException",
    "TooManyRequestsException",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256(value: Any) -> str:
    rendered = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(rendered).hexdigest()


def _excerpt(value: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def _message_text(message: Mapping[str, Any]) -> str:
    content = message.get("content", ())
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return ""
    return " ".join(
        str(block["text"]) for block in content if isinstance(block, Mapping) and "text" in block
    ).strip()


def compact_experience(outcome: CandidateMethodOutcome) -> dict[str, Any]:
    """Project one trajectory without retaining tool arguments or results."""
    request = ""
    final_response = ""
    ordered_tool_names: list[str] = []
    error_tool_result_count = 0
    for message in outcome.messages:
        role = str(message.get("role", ""))
        text = _message_text(message)
        if role == "user" and text and not request:
            request = text
        if role == "assistant" and text:
            final_response = text
        content = message.get("content", ())
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            tool_use = block.get("toolUse")
            if isinstance(tool_use, Mapping):
                tool_name = tool_use.get("name")
                if isinstance(tool_name, str) and tool_name:
                    ordered_tool_names.append(tool_name)
            tool_result = block.get("toolResult")
            if isinstance(tool_result, Mapping) and tool_result.get("status") == "error":
                error_tool_result_count += 1

    return {
        "schema": "lisbon.compact-experience.v1",
        "episode_index": outcome.run_index,
        "request_excerpt": _excerpt(
            request or "(no textual request)",
            REQUEST_CHARACTER_LIMIT,
        ),
        "ordered_tool_names": ordered_tool_names,
        "tool_error_count": error_tool_result_count,
        "final_response_excerpt": _excerpt(
            final_response or "(no textual final response)",
            RESPONSE_CHARACTER_LIMIT,
        ),
        "sparse_feedback": outcome.feedback.to_dict(),
        "excluded_fields": [
            "tool_arguments",
            "tool_results",
            "raw_transcript",
            "gold_plan",
            "assertions",
            "family_label",
            "policy_label",
        ],
    }


class _BedrockCallRecorder:
    """Proxy Mem0 Bedrock calls while retaining the benchmark client."""

    def __init__(self, client: Any, *, component: str) -> None:
        self._client = client
        self._component = component
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._run_index: int | None = None
        self._phase = "initialization"

    def set_context(self, run_index: int | None, phase: str) -> None:
        with self._lock:
            self._run_index = run_index
            self._phase = phase

    def drain(self) -> list[dict[str, Any]]:
        with self._lock:
            events = copy.deepcopy(self._events)
            self._events.clear()
        return events

    def _record(self, event: Mapping[str, Any]) -> None:
        with self._lock:
            self._events.append(
                {
                    "component": self._component,
                    "run_index": self._run_index,
                    "phase": self._phase,
                    **copy.deepcopy(dict(event)),
                }
            )

    @staticmethod
    def _retryable(error: Exception) -> bool:
        if isinstance(
            error,
            (ConnectionClosedError, EndpointConnectionError, ReadTimeoutError),
        ):
            return True
        if isinstance(error, ClientError):
            code = str(error.response.get("Error", {}).get("Code", ""))
            return code in _TRANSIENT_ERROR_CODES
        return False

    def _call(self, operation: str, **request: Any) -> Any:
        for attempt in range(1, MEMORY_CALL_ATTEMPTS + 1):
            started = time.perf_counter()
            try:
                response = getattr(self._client, operation)(**request)
            except Exception as error:
                self._record(
                    {
                        "operation": operation,
                        "attempt": attempt,
                        "status": "error",
                        "model_id": request.get("modelId"),
                        "latency_ms": round(
                            (time.perf_counter() - started) * 1000.0,
                            3,
                        ),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
                if attempt >= MEMORY_CALL_ATTEMPTS or not self._retryable(error):
                    raise
                time.sleep(min(2 ** (attempt - 1), 8))
                continue
            usage = response.get("usage", {}) if isinstance(response, Mapping) else {}
            self._record(
                {
                    "operation": operation,
                    "attempt": attempt,
                    "status": "success",
                    "model_id": request.get("modelId"),
                    "latency_ms": round(
                        (time.perf_counter() - started) * 1000.0,
                        3,
                    ),
                    "usage": {
                        "input_tokens": int(usage.get("inputTokens", 0)),
                        "output_tokens": int(usage.get("outputTokens", 0)),
                        "total_tokens": int(usage.get("totalTokens", 0)),
                    },
                }
            )
            if operation == "converse" and isinstance(response, Mapping):
                content = response.get("output", {}).get("message", {}).get("content", ())
                if isinstance(content, list) and content and "text" not in content[0]:
                    first_text = next(
                        (
                            block
                            for block in content
                            if isinstance(block, Mapping) and "text" in block
                        ),
                        None,
                    )
                    if first_text is not None:
                        content.remove(first_text)
                        content.insert(0, first_text)
            return response
        raise AssertionError("Unreachable Lisbon Bedrock retry state")

    def converse(self, **request: Any) -> Any:
        inference_config = request.get("inferenceConfig")
        if (
            isinstance(inference_config, Mapping)
            and "claude-sonnet-5" in str(request.get("modelId", ""))
            and "temperature" in inference_config
        ):
            request = copy.deepcopy(request)
            request["inferenceConfig"].pop("temperature", None)
        return self._call("converse", **request)

    def invoke_model(self, **request: Any) -> Any:
        return self._call("invoke_model", **request)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _build_official_memory(
    config: CandidateMethodConfig,
    *,
    llm_recorder: _BedrockCallRecorder,
    embedding_recorder: _BedrockCallRecorder,
) -> Memory:
    region = getattr(getattr(config.bedrock_runtime, "meta", None), "region_name", None)
    region = region or os.environ.get("AWS_REGION", "us-east-1")
    runtime_dir = Path(tempfile.mkdtemp(prefix="lisbon_mem0_"))
    memory = Memory.from_config(
        {
            "version": "v1.1",
            "llm": {
                "provider": "aws_bedrock",
                "config": {
                    "model": config.model_id,
                    "temperature": 0.0,
                    "max_tokens": config.max_tokens,
                    "aws_region": region,
                    "provider_override": "anthropic",
                },
            },
            "embedder": {
                "provider": "aws_bedrock",
                "config": {
                    "model": EMBEDDING_MODEL_ID,
                    "embedding_dims": EMBEDDING_DIMENSIONS,
                    "aws_region": region,
                },
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "lisbon_mem0",
                    "embedding_model_dims": EMBEDDING_DIMENSIONS,
                    "path": str(runtime_dir / "qdrant"),
                    "on_disk": False,
                },
            },
            "history_db_path": str(runtime_dir / "history.db"),
            "custom_instructions": MEMORY_INSTRUCTIONS,
        }
    )
    memory.llm.client = llm_recorder
    memory.embedding_model.client = embedding_recorder
    return memory


def _memory_items(response: Mapping[str, Any]) -> list[dict[str, Any]]:
    results = response.get("results", ())
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes)):
        return []
    return [copy.deepcopy(dict(item)) for item in results if isinstance(item, Mapping)]


def render_memory_context(items: Sequence[Mapping[str, Any]]) -> str:
    public = []
    for item in items:
        memory = item.get("memory")
        if not isinstance(memory, str) or not memory.strip():
            continue
        metadata = item.get("metadata")
        if not isinstance(metadata, Mapping):
            metadata = {}
        public.append(
            {
                "memory": memory.strip(),
                "score": round(float(item.get("score", 0.0)), 4),
                "source_episode_index": metadata.get("source_episode_index"),
                "source_strict_success": metadata.get("source_strict_success"),
                "source_failure_categories": metadata.get(
                    "source_failure_categories",
                    [],
                ),
            }
        )
    if not public:
        return ""
    prefix = (
        "RETRIEVED PROCEDURAL MEMORY FROM PRIOR SCORED EPISODES\n"
        "Use only when relevant. Failed routes are anti-examples. Re-check "
        "current policy and records; current tool output always overrides "
        "memory. Never reuse task-specific identifiers or factual values.\n"
    )
    rendered = prefix + json.dumps(
        public,
        sort_keys=True,
        separators=(",", ":"),
    )
    return rendered[:MAX_RENDERED_MEMORY_CHARACTERS]


class LisbonMem0Method(CandidateMethod):
    """Flat executor with official Mem0 extraction and semantic retrieval."""

    method_id = METHOD_ID

    def __init__(
        self,
        config: CandidateMethodConfig,
        *,
        memory: Any | None = None,
        agent: Any | None = None,
        audit_path: Path | None = None,
    ) -> None:
        self._config = config
        self._agent = agent or FlatBedrockAgent(
            bedrock_runtime=config.bedrock_runtime,
            model_id=config.model_id,
            max_turns=config.max_turns,
            max_tokens=config.max_tokens,
        )
        self._llm_recorder = _BedrockCallRecorder(
            config.bedrock_runtime,
            component="mem0_llm",
        )
        self._embedding_recorder = _BedrockCallRecorder(
            config.bedrock_runtime,
            component="mem0_embedder",
        )
        self._memory = memory or _build_official_memory(
            config,
            llm_recorder=self._llm_recorder,
            embedding_recorder=self._embedding_recorder,
        )
        self._audit_path = audit_path or Path(
            os.environ.get("LISBON_AUDIT_PATH", DEFAULT_AUDIT_PATH)
        )
        self._memory_count = 0

    def metadata(self) -> Mapping[str, Any]:
        return {
            "method_id": self.method_id,
            "stateful": True,
            "architecture": "flat_full_catalog_with_external_memory",
            "executor": "same_flat_bedrock_agent_as_compact_icl",
            "memory_implementation": f"mem0ai=={MEM0_VERSION}",
            "memory_operation": "official_mem0_add_infer_true",
            "memory_scope": "one_independent_full_trajectory",
            "memory_llm_model_id": self._config.model_id,
            "memory_llm_max_tokens": self._config.max_tokens,
            "memory_llm_sampling": ("provider_default_temperature_field_omitted_for_sonnet5"),
            "memory_llm_response_compatibility": (
                "first_text_block_selected_after_reasoning_metadata"
            ),
            "embedding_model_id": EMBEDDING_MODEL_ID,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
            "vector_store": "local_qdrant",
            "retrieval": "mem0_semantic_search",
            "retrieval_limit": RETRIEVAL_LIMIT,
            "retrieval_threshold": RETRIEVAL_THRESHOLD,
            "retained_fields": [
                "request_excerpt",
                "ordered_tool_names",
                "tool_error_count",
                "final_response_excerpt",
                "sparse_feedback",
            ],
            "excluded_fields": [
                "tool_arguments",
                "tool_results",
                "raw_transcript",
                "gold_plan",
                "assertions",
                "family_label",
                "policy_label",
            ],
            "mem0_telemetry_enabled": False,
        }

    def _append_audit(self, payload: Mapping[str, Any]) -> None:
        event = {
            "schema": "lisbon.mem0-audit-event.v1",
            "created_at": _now(),
            **copy.deepcopy(dict(payload)),
        }
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, sort_keys=True, separators=(",", ":"))
        with self._audit_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if event.get("event") in {"memory_update", "memory_error"}:
            print(
                json.dumps(
                    {
                        "event": f"lisbon_{event['event']}",
                        "run_index": event.get("run_index"),
                        "memory_count": event.get("memory_count"),
                        "status": event.get("status"),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

    def _snapshot(self) -> list[dict[str, Any]]:
        return _memory_items(
            self._memory.get_all(
                filters={"run_id": MEMORY_SCOPE},
                top_k=1_000,
            )
        )

    def run_episode(
        self,
        episode: CandidateMethodEpisode,
        *,
        turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> AgentRun:
        retrieved: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        if self._memory_count:
            self._embedding_recorder.set_context(
                episode.run_index,
                "retrieval",
            )
            try:
                retrieved = _memory_items(
                    self._memory.search(
                        episode.user_request,
                        top_k=RETRIEVAL_LIMIT,
                        filters={"run_id": MEMORY_SCOPE},
                        threshold=RETRIEVAL_THRESHOLD,
                        rerank=False,
                    )
                )
            finally:
                calls.extend(self._embedding_recorder.drain())
                calls.extend(self._llm_recorder.drain())
        context = render_memory_context(retrieved)
        self._append_audit(
            {
                "event": "memory_retrieval",
                "status": "success",
                "run_index": episode.run_index,
                "query_sha256": _sha256(episode.user_request),
                "memory_count_before": self._memory_count,
                "retrieved": retrieved,
                "rendered_context_sha256": _sha256(context),
                "rendered_context_characters": len(context),
                "bedrock_calls": calls,
            }
        )
        history_messages: tuple[dict[str, Any], ...] = ()
        if context:
            history_messages = (
                {
                    "role": "user",
                    "content": [{"text": context}],
                },
            )
        return self._agent.run(
            runtime=episode.runtime,
            system_prompt=episode.system_prompt,
            user_request=episode.user_request,
            history_messages=history_messages,
            turn_callback=turn_callback,
        )

    def observe(self, outcome: CandidateMethodOutcome) -> None:
        experience = compact_experience(outcome)
        metadata = {
            "source_episode_index": outcome.run_index,
            "source_strict_success": outcome.feedback.strict_success,
            "source_failure_categories": [
                category.value for category in outcome.feedback.failure_categories
            ],
        }
        self._llm_recorder.set_context(outcome.run_index, "memory_write")
        self._embedding_recorder.set_context(
            outcome.run_index,
            "memory_write",
        )
        try:
            result = self._memory.add(
                [
                    {
                        "role": "user",
                        "content": json.dumps(
                            experience,
                            sort_keys=True,
                            separators=(",", ":"),
                        ),
                    }
                ],
                run_id=MEMORY_SCOPE,
                metadata=metadata,
                infer=True,
                prompt=MEMORY_INSTRUCTIONS,
            )
            snapshot = self._snapshot()
        except Exception as error:
            self._append_audit(
                {
                    "event": "memory_error",
                    "status": "error",
                    "run_index": outcome.run_index,
                    "experience_sha256": _sha256(experience),
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "bedrock_calls": (
                        self._llm_recorder.drain() + self._embedding_recorder.drain()
                    ),
                }
            )
            raise
        self._memory_count = len(snapshot)
        self._append_audit(
            {
                "event": "memory_update",
                "status": "success",
                "run_index": outcome.run_index,
                "experience": experience,
                "experience_sha256": _sha256(experience),
                "mem0_result": copy.deepcopy(result),
                "memory_count": self._memory_count,
                "memory_snapshot": snapshot,
                "bedrock_calls": (self._llm_recorder.drain() + self._embedding_recorder.drain()),
            }
        )

    def _successful_audit_updates(self) -> dict[int, dict[str, Any]]:
        if not self._audit_path.exists():
            return {}
        updates: dict[int, dict[str, Any]] = {}
        with self._audit_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event.get("event") != "memory_update" or event.get("status") != "success":
                    continue
                try:
                    run_index = int(event["run_index"])
                except (KeyError, TypeError, ValueError):
                    continue
                updates[run_index] = event
        return updates

    def _restore_snapshot(
        self,
        snapshot: Sequence[Mapping[str, Any]],
        *,
        through_run_index: int,
    ) -> None:
        self._embedding_recorder.set_context(
            through_run_index,
            "checkpoint_restore",
        )
        for item in snapshot:
            text = item.get("memory")
            if not isinstance(text, str) or not text.strip():
                continue
            source = item.get("metadata")
            source = dict(source) if isinstance(source, Mapping) else {}
            metadata = {
                key: copy.deepcopy(source[key])
                for key in (
                    "source_episode_index",
                    "source_strict_success",
                    "source_failure_categories",
                )
                if key in source
            }
            self._memory.add(
                [{"role": "user", "content": text.strip()}],
                run_id=MEMORY_SCOPE,
                metadata=metadata,
                infer=False,
            )
        self._memory_count = len(self._snapshot())
        self._append_audit(
            {
                "event": "memory_restore",
                "status": "success",
                "through_run_index": through_run_index,
                "memory_count": self._memory_count,
                "bedrock_calls": (self._llm_recorder.drain() + self._embedding_recorder.drain()),
            }
        )

    def restore(
        self,
        completed: Sequence[CandidateMethodOutcome],
    ) -> None:
        if not completed:
            return
        ordered = sorted(completed, key=lambda item: item.run_index)
        completed_indices = {item.run_index for item in ordered}
        updates = self._successful_audit_updates()
        cached_indices = sorted(completed_indices.intersection(updates))
        replay_after = -1
        if cached_indices:
            replay_after = cached_indices[-1]
            self._restore_snapshot(
                updates[replay_after].get("memory_snapshot", ()),
                through_run_index=replay_after,
            )
        for outcome in ordered:
            if outcome.run_index > replay_after:
                self.observe(outcome)


def build_method(config: CandidateMethodConfig) -> CandidateMethod:
    """CLI factory for the Lisbon official-Mem0 arm."""
    if MEM0_VERSION != "2.0.20":
        raise RuntimeError(f"Lisbon requires mem0ai==2.0.20, found {MEM0_VERSION}")
    return LisbonMem0Method(config)


__all__ = [
    "LisbonMem0Method",
    "build_method",
    "compact_experience",
    "render_memory_context",
]

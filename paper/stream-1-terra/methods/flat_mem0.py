# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Terra-native Mem0 arm adapted from the frozen Lisbon implementation."""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MEM0_TELEMETRY", "false")
os.environ.setdefault("MEM0_DIR", str(ROOT / "state" / "mem0_config"))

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
from mem0 import Memory

from methods.terra_bedrock_converse_llm import (
    register_mem0_provider,
    register_shared_client,
    release_shared_client,
    restore_mem0_provider,
)

METHOD_ID = "flat_mem0"
MEM0_VERSION = importlib.metadata.version("mem0ai")
QDRANT_VERSION = importlib.metadata.version("qdrant-client")
MODEL_ID = "us.openai.gpt-5.6-terra"
EMBEDDING_MODEL_ID = "amazon.titan-embed-text-v2:0"
EMBEDDING_DIMENSIONS = 1024
RETRIEVAL_LIMIT = 6
RETRIEVAL_THRESHOLD = 0.15
MAX_RENDERED_MEMORY_CHARACTERS = 12_000
REQUEST_CHARACTER_LIMIT = 1_200
RESPONSE_CHARACTER_LIMIT = 800

MEMORY_INSTRUCTIONS = """Store reusable procedural experience for an enterprise
tool-using agent. Extract workflow and routing lessons, relevant ordered tool
names, policy-discovery behavior, argument-field corrections, observed tool
errors, and whether the route succeeded or failed. Treat failed routes as
anti-examples, not recipes. Do not retain customer names, record identifiers,
dates, amounts, addresses, message bodies, or other task-specific values.
Do not invent a policy rule or missing action. Current request, current policy,
and current tool output always override prior memory."""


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
    if not isinstance(content, Sequence) or isinstance(
        content,
        (str, bytes),
    ):
        return ""
    return " ".join(
        str(block["text"])
        for block in content
        if isinstance(block, Mapping) and "text" in block
    ).strip()


def compact_experience(
    outcome: CandidateMethodOutcome,
) -> dict[str, Any]:
    """Project an episode without arguments, results, or benchmark secrets."""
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
        if not isinstance(content, Sequence) or isinstance(
            content,
            (str, bytes),
        ):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            tool_use = block.get("toolUse")
            if isinstance(tool_use, Mapping):
                name = tool_use.get("name")
                if isinstance(name, str) and name:
                    ordered_tool_names.append(name)
            tool_result = block.get("toolResult")
            if (
                isinstance(tool_result, Mapping)
                and tool_result.get("status") == "error"
            ):
                error_tool_result_count += 1
    return {
        "schema": "terra56.compact-experience.v1",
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


def _memory_items(response: Mapping[str, Any]) -> list[dict[str, Any]]:
    results = response.get("results", ())
    if not isinstance(results, Sequence) or isinstance(
        results,
        (str, bytes),
    ):
        return []
    return [
        copy.deepcopy(dict(item))
        for item in results
        if isinstance(item, Mapping)
    ]


def render_memory_context(items: Sequence[Mapping[str, Any]]) -> str:
    public: list[dict[str, Any]] = []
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
                "source_episode_index": metadata.get(
                    "source_episode_index"
                ),
                "source_strict_success": metadata.get(
                    "source_strict_success"
                ),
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
    return (
        prefix
        + json.dumps(public, sort_keys=True, separators=(",", ":"))
    )[:MAX_RENDERED_MEMORY_CHARACTERS]


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
            + "\n"
        )
        handle.flush()
        os.fsync(handle.fileno())


def _build_memory(
    config: CandidateMethodConfig,
    *,
    writer_client: Any,
    embedder_client: Any,
    state_root: Path,
) -> tuple[Memory, str, Path]:
    state_root.mkdir(parents=True, exist_ok=True)
    runtime_dir = Path(
        tempfile.mkdtemp(prefix="runtime-", dir=state_root)
    )
    client_key = register_shared_client(writer_client)
    _, previous = register_mem0_provider()
    try:
        memory = Memory.from_config(
            {
                "version": "v1.1",
                "llm": {
                    "provider": "aws_bedrock",
                    "config": {
                        "model": config.model_id,
                        "max_tokens": config.max_tokens,
                        "client_key": client_key,
                    },
                },
                "embedder": {
                    "provider": "aws_bedrock",
                    "config": {
                        "model": EMBEDDING_MODEL_ID,
                        "embedding_dims": EMBEDDING_DIMENSIONS,
                        "aws_region": os.environ.get(
                            "AWS_REGION",
                            "us-east-1",
                        ),
                    },
                },
                "vector_store": {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "terra56_flat_mem0",
                        "embedding_model_dims": EMBEDDING_DIMENSIONS,
                        "path": str(runtime_dir / "qdrant"),
                        "on_disk": False,
                    },
                },
                "history_db_path": str(runtime_dir / "history.db"),
                "custom_instructions": MEMORY_INSTRUCTIONS,
            }
        )
    finally:
        restore_mem0_provider(previous)
    memory.embedding_model.client = embedder_client
    return memory, client_key, runtime_dir


class FlatMem0Method(CandidateMethod):
    """Flat actor with official Mem0 extraction and semantic retrieval."""

    method_id = METHOD_ID

    def __init__(
        self,
        config: CandidateMethodConfig,
        *,
        memory: Any | None = None,
        agent: Any | None = None,
        audit_path: Path | None = None,
        state_root: Path | None = None,
        writer_client: Any | None = None,
        embedder_client: Any | None = None,
    ) -> None:
        if config.model_id != MODEL_ID:
            raise ValueError(
                f"flat_mem0 requires {MODEL_ID}, got {config.model_id}"
            )
        self._config = config
        self._agent = agent or FlatBedrockAgent(
            bedrock_runtime=config.bedrock_runtime,
            model_id=config.model_id,
            max_turns=config.max_turns,
            max_tokens=config.max_tokens,
        )
        self._writer_client = writer_client or getattr(
            config.bedrock_runtime,
            "terra56_mem0_writer_view",
            None,
        )
        self._embedder_client = embedder_client or getattr(
            config.bedrock_runtime,
            "terra56_mem0_embedder_view",
            None,
        )
        if memory is None and (
            self._writer_client is None or self._embedder_client is None
        ):
            raise RuntimeError(
                "flat_mem0 requires shared writer and embedder audit views"
            )
        phase = os.environ.get("TERRA56_PHASE", "test")
        resolved_state = state_root or (
            ROOT / "state" / phase / "flat_mem0"
        )
        self._audit_path = audit_path or (
            ROOT / "audit" / phase / "flat_mem0_memory.jsonl"
        )
        self._client_key: str | None = None
        self._runtime_dir: Path | None = None
        if memory is None:
            built, key, runtime_dir = _build_memory(
                config,
                writer_client=self._writer_client,
                embedder_client=self._embedder_client,
                state_root=resolved_state,
            )
            self._memory = built
            self._client_key = key
            self._runtime_dir = runtime_dir
        else:
            self._memory = memory
        self._memory_count = 0

    def __del__(self) -> None:
        if self._client_key:
            release_shared_client(self._client_key)

    def metadata(self) -> Mapping[str, Any]:
        return {
            "method_id": self.method_id,
            "stateful": True,
            "architecture": "flat_full_catalog_with_external_memory",
            "executor": "frozen_flat_bedrock_agent",
            "memory_implementation": f"mem0ai=={MEM0_VERSION}",
            "qdrant_client": f"qdrant-client=={QDRANT_VERSION}",
            "memory_operation": "official_mem0_add_infer_true",
            "memory_scope": "one_independent_arm_trajectory",
            "memory_llm_provider": "custom_native_bedrock_converse",
            "memory_llm_model_id": self._config.model_id,
            "memory_llm_max_tokens": self._config.max_tokens,
            "memory_llm_reasoning": "provider_default",
            "embedding_model_id": EMBEDDING_MODEL_ID,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
            "vector_store": "embedded_local_qdrant",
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
        _append_jsonl(
            self._audit_path,
            {
                "schema": "terra56.mem0-audit-event.v1",
                "created_at": _now(),
                **copy.deepcopy(dict(payload)),
            },
        )

    def _snapshot(self) -> list[dict[str, Any]]:
        return _memory_items(
            self._memory.get_all(
                filters={"run_id": self._scope},
                top_k=1_000,
            )
        )

    @property
    def _scope(self) -> str:
        phase = os.environ.get("TERRA56_PHASE", "test")
        return f"terra56_legacy64_{phase}_flat_mem0"

    def run_episode(
        self,
        episode: CandidateMethodEpisode,
        *,
        turn_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> AgentRun:
        retrieved: list[dict[str, Any]] = []
        if self._memory_count:
            if self._embedder_client is not None:
                self._embedder_client.set_context(
                    episode.run_index,
                    "memory_retrieval",
                )
            retrieved = _memory_items(
                self._memory.search(
                    episode.user_request,
                    top_k=RETRIEVAL_LIMIT,
                    filters={"run_id": self._scope},
                    threshold=RETRIEVAL_THRESHOLD,
                    rerank=False,
                )
            )
        context = render_memory_context(retrieved)
        self._append_audit(
            {
                "event": "memory_retrieval",
                "status": "success",
                "run_index": episode.run_index,
                "query_sha256": _sha256(episode.user_request),
                "memory_count_before": self._memory_count,
                "retrieved_count": len(retrieved),
                "retrieved_source_episode_indices": [
                    item.get("metadata", {}).get("source_episode_index")
                    for item in retrieved
                    if isinstance(item.get("metadata"), Mapping)
                ],
                "rendered_context_sha256": _sha256(context),
                "rendered_context_characters": len(context),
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
                category.value
                for category in outcome.feedback.failure_categories
            ],
        }
        if self._writer_client is not None:
            self._writer_client.set_context(
                outcome.run_index,
                "memory_write",
            )
        if self._embedder_client is not None:
            self._embedder_client.set_context(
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
                run_id=self._scope,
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
            }
        )

    def _successful_updates(self) -> dict[int, dict[str, Any]]:
        if not self._audit_path.exists():
            return {}
        updates: dict[int, dict[str, Any]] = {}
        with self._audit_path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    event = json.loads(line)
                    run_index = int(event["run_index"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
                if (
                    event.get("event") == "memory_update"
                    and event.get("status") == "success"
                ):
                    updates[run_index] = event
        return updates

    def _restore_snapshot(
        self,
        snapshot: Sequence[Mapping[str, Any]],
        *,
        through_run_index: int,
    ) -> None:
        if self._embedder_client is not None:
            self._embedder_client.set_context(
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
                run_id=self._scope,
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
                "writer_calls_replayed": 0,
            }
        )

    def restore(
        self,
        completed: Sequence[CandidateMethodOutcome],
    ) -> None:
        if not completed:
            return
        ordered = sorted(completed, key=lambda item: item.run_index)
        latest = ordered[-1].run_index
        updates = self._successful_updates()
        if latest not in updates:
            raise RuntimeError(
                "Missing cached Mem0 snapshot for latest completed episode "
                f"{latest}; refusing to repay writer calls"
            )
        self._restore_snapshot(
            updates[latest].get("memory_snapshot", ()),
            through_run_index=latest,
        )


def build_method(config: CandidateMethodConfig) -> CandidateMethod:
    if MEM0_VERSION != "2.0.20":
        raise RuntimeError(
            f"flat_mem0 requires mem0ai==2.0.20, found {MEM0_VERSION}"
        )
    if QDRANT_VERSION != "1.19.0":
        raise RuntimeError(
            "flat_mem0 requires qdrant-client==1.19.0, found "
            f"{QDRANT_VERSION}"
        )
    return FlatMem0Method(config)


__all__ = [
    "FlatMem0Method",
    "build_method",
    "compact_experience",
    "render_memory_context",
]

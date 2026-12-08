# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Audited Bedrock client views for the Terra Mem0 arm.

``flat_mem0.FlatMem0Method`` expects two clients on the runtime client it is
given, named ``terra56_mem0_writer_view`` and ``terra56_mem0_embedder_view``.
The original run supervisor, which is not part of this repository, created
them. This module is a reconstruction of that interface for standalone runs:

* each view wraps one boto3 ``bedrock-runtime`` client and forwards
  ``converse`` and ``invoke_model`` (every other attribute is forwarded
  unchanged);
* ``set_context(run_index, context_phase)`` labels the calls that follow, the
  way the method code calls it;
* every call appends a ``terra56.bedrock-call.v1`` JSONL event with request
  metadata (never prompts or responses), status, latency, and token usage;
* transient Bedrock errors are retried with the original's bounded delays.

Differences from the original supervisor: it also refreshed expired
credentials mid-run and wrote each event to two audit files. Here, credential
errors are not retried (re-run the same command to resume with fresh
credentials) and events go to one file.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:  # fcntl is POSIX only; fall back to unlocked appends elsewhere.
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

try:
    from botocore.exceptions import (
        ClientError,
        ConnectionClosedError,
        EndpointConnectionError,
        ReadTimeoutError,
    )
except ImportError:  # pragma: no cover
    ClientError = ConnectionClosedError = EndpointConnectionError = ReadTimeoutError = ()  # type: ignore[assignment,misc]

ROOT = Path(__file__).resolve().parents[1]
ARM = "flat_mem0"
FOUNDATION_MODEL_ID = "openai.gpt-5.6-terra"
INVOCATION_PROFILE_ID = "us.openai.gpt-5.6-terra"
WRITER_ATTRIBUTE = "terra56_mem0_writer_view"
EMBEDDER_ATTRIBUTE = "terra56_mem0_embedder_view"
AUDIT_SCHEMA = "terra56.bedrock-call.v1"
DEFAULT_RETRY_DELAYS = (1, 2, 4, 8, 16, 32, 60, 120)

TRANSIENT_ERROR_CODES = {
    "InternalServerException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ServiceQuotaExceededException",
    "ServiceUnavailableException",
    "ThrottlingException",
    "TooManyRequestsException",
}


class BedrockAuditRetryExhausted(RuntimeError):
    """Raised when transient errors exhaust the bounded retry budget."""


def default_audit_path(phase: str, arm: str = ARM) -> Path:
    return ROOT / "audit" / phase / f"{arm}.jsonl"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = _canonical_json(value) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def safe_error_code(error: BaseException) -> str | None:
    current: BaseException | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        response = getattr(current, "response", None)
        if isinstance(response, Mapping):
            code = str(response.get("Error", {}).get("Code", ""))
            if code:
                return code
        current = current.__cause__ or current.__context__
    return None


def is_transient_error(error: BaseException) -> bool:
    if isinstance(error, BedrockAuditRetryExhausted):
        return True
    transport_errors = tuple(
        item
        for item in (ConnectionClosedError, EndpointConnectionError, ReadTimeoutError)
        if isinstance(item, type)
    )
    if transport_errors and isinstance(error, transport_errors):
        return True
    return safe_error_code(error) in TRANSIENT_ERROR_CODES


def request_metadata(operation: str, request: Mapping[str, Any]) -> dict[str, Any]:
    """Describe a request without recording its prompt or body."""
    messages = request.get("messages")
    tools = request.get("toolConfig", {}).get("tools", ())
    inference = request.get("inferenceConfig", {})
    return {
        "operation": operation,
        "model_id": request.get("modelId"),
        "foundation_model_id": FOUNDATION_MODEL_ID,
        "invocation_profile_id": INVOCATION_PROFILE_ID,
        "message_count": len(messages) if isinstance(messages, Sequence) else 0,
        "system_block_count": len(request.get("system", ())),
        "tool_count": len(tools) if isinstance(tools, Sequence) else 0,
        "max_tokens": (
            inference.get("maxTokens") if isinstance(inference, Mapping) else None
        ),
        "has_temperature": isinstance(inference, Mapping) and "temperature" in inference,
        "has_top_p": isinstance(inference, Mapping) and "topP" in inference,
        "has_reasoning_override": any(
            key in request
            for key in ("reasoning", "reasoningConfig", "reasoning_effort", "reasoningEffort")
        ),
    }


def usage_payload(response: Any) -> dict[str, Any]:
    raw: Mapping[str, Any] = {}
    if isinstance(response, Mapping):
        candidate = response.get("usage")
        if isinstance(candidate, Mapping):
            raw = candidate
    aliases = {
        "input_tokens": ("inputTokens", "input_tokens"),
        "output_tokens": ("outputTokens", "output_tokens"),
        "total_tokens": ("totalTokens", "total_tokens"),
        "reasoning_tokens": ("reasoningTokens", "reasoning_tokens"),
        "cache_read_input_tokens": ("cacheReadInputTokens", "cache_read_input_tokens"),
        "cache_write_input_tokens": ("cacheWriteInputTokens", "cache_write_input_tokens"),
    }
    normalized: dict[str, int | float | None] = {}
    for target, names in aliases.items():
        value: Any = None
        for name in names:
            if name in raw:
                value = raw[name]
                break
        normalized[target] = value if isinstance(value, (int, float)) else None
    return {
        "returned": {
            str(key): value
            for key, value in raw.items()
            if isinstance(value, (int, float, str, bool)) or value is None
        },
        **normalized,
    }


class AuditedBedrockClientView:
    """Component view over one boto3 client with bounded retries and JSONL audit."""

    def __init__(
        self,
        *,
        client: Any,
        phase: str,
        arm: str,
        component: str,
        execution_id: str,
        audit_paths: Sequence[Path],
        retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
        sleep: Any = time.sleep,
    ) -> None:
        self._client = client
        self.phase = phase
        self.arm = arm
        self.component = component
        self.execution_id = execution_id
        self.audit_paths = tuple(audit_paths)
        self.retry_delays = tuple(retry_delays)
        self.run_index: int | None = None
        self.context_phase = "initialization"
        self._request_ordinal = 0
        self._lock = threading.Lock()
        self._sleep = sleep

    def set_context(self, run_index: int | None, context_phase: str) -> None:
        self.run_index = run_index
        self.context_phase = context_phase

    def _record(self, payload: Mapping[str, Any]) -> None:
        event = {
            "schema": AUDIT_SCHEMA,
            "timestamp": _now(),
            "phase": self.phase,
            "arm": self.arm,
            "run_index": self.run_index,
            "component": self.component,
            "execution_id": self.execution_id,
            "context_phase": self.context_phase,
            **copy.deepcopy(dict(payload)),
        }
        for path in self.audit_paths:
            append_jsonl(path, event)

    def _call(self, operation: str, request: Mapping[str, Any]) -> Any:
        with self._lock:
            self._request_ordinal += 1
            request_ordinal = self._request_ordinal
        metadata = request_metadata(operation, request)
        request_hash = _sha256(metadata)
        maximum_attempts = len(self.retry_delays)
        retry_ordinal = 0
        while True:
            started = time.perf_counter()
            try:
                response = getattr(self._client, operation)(**dict(request))
            except Exception as error:
                latency_ms = (time.perf_counter() - started) * 1000.0
                self._record(
                    {
                        **metadata,
                        "request_metadata_sha256": request_hash,
                        "request_ordinal": request_ordinal,
                        "retry_ordinal": retry_ordinal,
                        "status": "error",
                        "latency_ms": round(latency_ms, 3),
                        "usage": usage_payload({}),
                        "error_type": type(error).__name__,
                        "error_code": safe_error_code(error),
                        "error_message": str(error),
                    }
                )
                if not is_transient_error(error):
                    raise
                if retry_ordinal + 1 >= maximum_attempts:
                    raise BedrockAuditRetryExhausted(
                        f"{operation} exhausted {maximum_attempts} transient "
                        f"attempts for {metadata.get('model_id')}"
                    ) from error
                self._sleep(min(self.retry_delays[retry_ordinal], 300.0))
                retry_ordinal += 1
                continue
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._record(
                {
                    **metadata,
                    "request_metadata_sha256": request_hash,
                    "request_ordinal": request_ordinal,
                    "retry_ordinal": retry_ordinal,
                    "status": "success",
                    "latency_ms": round(latency_ms, 3),
                    "usage": usage_payload(response),
                    "error_type": None,
                    "error_code": None,
                    "error_message": None,
                }
            )
            return response

    def converse(self, **request: Any) -> Any:
        return self._call("converse", request)

    def invoke_model(self, **request: Any) -> Any:
        return self._call("invoke_model", request)

    def __getattr__(self, name: str) -> Any:
        if name == "_client":  # not yet set (for example while copying)
            raise AttributeError(name)
        return getattr(self._client, name)


def attach_views(
    runtime_client: Any,
    *,
    phase: str,
    arm: str = ARM,
    audit_path: Path | None = None,
    retry_delays: Sequence[float] = DEFAULT_RETRY_DELAYS,
    sleep: Any = time.sleep,
) -> tuple[AuditedBedrockClientView, AuditedBedrockClientView]:
    """Create the writer and embedder views and attach them to ``runtime_client``."""
    execution_id = uuid.uuid4().hex
    paths = (audit_path or default_audit_path(phase, arm),)
    views = [
        AuditedBedrockClientView(
            client=runtime_client,
            phase=phase,
            arm=arm,
            component=component,
            execution_id=execution_id,
            audit_paths=paths,
            retry_delays=retry_delays,
            sleep=sleep,
        )
        for component in ("mem0_writer", "mem0_embedder")
    ]
    writer, embedder = views
    setattr(runtime_client, WRITER_ATTRIBUTE, writer)
    setattr(runtime_client, EMBEDDER_ATTRIBUTE, embedder)
    return writer, embedder


__all__ = [
    "ARM",
    "EMBEDDER_ATTRIBUTE",
    "WRITER_ATTRIBUTE",
    "AuditedBedrockClientView",
    "BedrockAuditRetryExhausted",
    "attach_views",
    "default_audit_path",
]

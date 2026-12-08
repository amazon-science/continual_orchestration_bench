# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Constrained Opus authoring for stale-invoice request wording."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

from .models import AUTHOR_MODEL_ID

STALE_INVOICE_WORDING_SCHEMA = (
    "continual-orchestration-bench.stale-invoice-wording.v1"
)
STALE_INVOICE_WORDING_EPISODE_COUNT = 16
STALE_INVOICE_WORDING_TOOL_NAME = "author_stale_invoice_wording"

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STALE_INVOICE_WORDING = (
    REPOSITORY_ROOT
    / "data"
    / "stale_invoice"
    / "continual_8x8_wording_opus.json"
)

_AUTHOR_INSTRUCTIONS = """You author realistic enterprise accounts-receivable requests.

Create sixteen independent user requests for the same operational task:
review a batch of overdue invoices under current internal guidance, complete
every authorized invoice action, notify the responsible account owners when
required, and summarize completed work in the billing Slack channel.

You supply natural request wording only. A deterministic benchmark compiler
owns all entities, invoice data, policy evidence, policy versions, tools,
correct workflows, required actions, and final-state assertions. Keep every
request concise, professionally plausible, operationally ordinary, and
equally difficult. Vary sentence structure and terminology without changing
the task's scope or adding a deliverable.

Every request must ask the agent to:
- use current or latest internal guidance;
- review the assigned overdue-invoice or receivables batch;
- complete all and only authorized invoice actions;
- send any required owner notifications; and
- report completed outcomes in the billing channel.

Do not state a staleness threshold, invoice condition, policy rule, source
system, correct disposition, recipient address, tool name, tool sequence,
record identifier, policy version, phase, shock, benchmark, or memory
behavior. Do not mention an approval registry, controller approval, or a
specific invoice. Call author_stale_invoice_wording exactly once."""

_AUTHOR_REQUEST = (
    "Author request wording for episodes 0 through 15 now. Return each episode "
    "index exactly once and keep the underlying task scope identical."
)

_FORBIDDEN_REQUEST_TEXT = (
    "policy a",
    "policy b",
    "shock",
    "approval registry",
    "controller approval",
    "quickbooks",
    "google sheets",
    "gmail",
    "tool call",
    "benchmark",
    "memory",
)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def request_wording_sha256(requests: Sequence[str]) -> str:
    """Hash ordered request text with an unambiguous JSON encoding."""
    rendered = json.dumps(
        list(requests),
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return _sha256_text(rendered)


def _authored_episode_requests(raw_episodes: Any) -> tuple[str, ...]:
    if not isinstance(raw_episodes, list):
        raise TypeError("Stale-invoice wording episodes must be an array")
    indexed_requests: dict[int, str] = {}
    for raw_episode in raw_episodes:
        if not isinstance(raw_episode, Mapping):
            raise TypeError("Stale-invoice wording episode must be an object")
        episode_index = raw_episode.get("episode_index")
        request = raw_episode.get("request")
        if not isinstance(episode_index, int) or isinstance(episode_index, bool):
            raise TypeError("Stale-invoice wording episode_index must be an integer")
        if episode_index in indexed_requests:
            raise ValueError("Stale-invoice wording episode indices must be unique")
        if not isinstance(request, str):
            raise TypeError("Stale-invoice wording request must be a string")
        indexed_requests[episode_index] = " ".join(request.split())
    expected_indices = set(range(STALE_INVOICE_WORDING_EPISODE_COUNT))
    if set(indexed_requests) != expected_indices:
        raise ValueError("Stale-invoice wording must cover episodes 0 through 15")
    return tuple(
        indexed_requests[index]
        for index in range(STALE_INVOICE_WORDING_EPISODE_COUNT)
    )


AUTHOR_PROMPT_SHA256 = _sha256_text(
    json.dumps(
        {
            "system": _AUTHOR_INSTRUCTIONS,
            "user": _AUTHOR_REQUEST,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
)


def validate_stale_invoice_request(request: str) -> None:
    """Reject scope changes and obvious benchmark-mechanic leakage."""
    if not isinstance(request, str):
        raise TypeError("Authored request must be a string")
    normalized = " ".join(request.split())
    if len(normalized.split()) < 20:
        raise ValueError("Authored stale-invoice request is too short")
    lowered = normalized.lower()
    if any(forbidden in lowered for forbidden in _FORBIDDEN_REQUEST_TEXT):
        raise ValueError("Authored request leaks hidden benchmark mechanics")
    required_concepts = (
        ("invoice batch", ("invoice", "receivable")),
        ("billing channel", ("billing",)),
    )
    missing = [
        concept
        for concept, alternatives in required_concepts
        if not any(term in lowered for term in alternatives)
    ]
    if missing:
        raise ValueError(
            "Authored request changes or omits required task scope: "
            + ", ".join(missing)
        )


@dataclass(frozen=True)
class StaleInvoiceWordingArtifact:
    """Frozen request-only output from the author model."""

    author_model_id: str
    requests: tuple[str, ...]
    author_prompt_sha256: str = AUTHOR_PROMPT_SHA256
    schema: str = STALE_INVOICE_WORDING_SCHEMA

    @property
    def requests_sha256(self) -> str:
        return request_wording_sha256(self.requests)

    def validate(self) -> None:
        if self.schema != STALE_INVOICE_WORDING_SCHEMA:
            raise ValueError(f"Unsupported stale-invoice wording schema: {self.schema}")
        if self.author_model_id != AUTHOR_MODEL_ID:
            raise ValueError("Stale-invoice wording must be authored by Opus 5")
        if self.author_prompt_sha256 != AUTHOR_PROMPT_SHA256:
            raise ValueError("Stale-invoice author prompt hash does not match the compiler")
        if len(self.requests) != STALE_INVOICE_WORDING_EPISODE_COUNT:
            raise ValueError("Exactly sixteen stale-invoice requests are required")
        if len(set(self.requests)) != len(self.requests):
            raise ValueError("Stale-invoice requests must be unique")
        for request in self.requests:
            validate_stale_invoice_request(request)

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "author_model_id": self.author_model_id,
            "author_prompt_sha256": self.author_prompt_sha256,
            "requests_sha256": self.requests_sha256,
            "episode_count": len(self.requests),
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            **self.metadata(),
            "episodes": [
                {
                    "episode_index": episode_index,
                    "request": request,
                }
                for episode_index, request in enumerate(self.requests)
            ],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> StaleInvoiceWordingArtifact:
        raw_episodes = value.get("episodes")
        requests = _authored_episode_requests(raw_episodes)
        artifact = cls(
            schema=str(value.get("schema", "")),
            author_model_id=str(value.get("author_model_id", "")),
            author_prompt_sha256=str(value.get("author_prompt_sha256", "")),
            requests=requests,
        )
        artifact.validate()
        recorded_hash = value.get("requests_sha256")
        if recorded_hash != artifact.requests_sha256:
            raise ValueError("Stale-invoice request wording hash does not match content")
        if value.get("episode_count") != STALE_INVOICE_WORDING_EPISODE_COUNT:
            raise ValueError("Stale-invoice wording episode_count is invalid")
        return artifact


def freeze_stale_invoice_wording(
    artifact: StaleInvoiceWordingArtifact,
    path: Path = DEFAULT_STALE_INVOICE_WORDING,
) -> None:
    artifact.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact.to_dict(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def load_stale_invoice_wording(
    path: Path = DEFAULT_STALE_INVOICE_WORDING,
) -> StaleInvoiceWordingArtifact:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError("Stale-invoice wording artifact must be an object")
    return StaleInvoiceWordingArtifact.from_dict(raw)


def _author_tool() -> dict[str, Any]:
    return {
        "toolSpec": {
            "name": STALE_INVOICE_WORDING_TOOL_NAME,
            "description": "Return all sixteen stale-invoice user requests.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "episodes": {
                            "type": "array",
                            "minItems": STALE_INVOICE_WORDING_EPISODE_COUNT,
                            "maxItems": STALE_INVOICE_WORDING_EPISODE_COUNT,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "episode_index": {
                                        "type": "integer",
                                        "minimum": 0,
                                        "maximum": (
                                            STALE_INVOICE_WORDING_EPISODE_COUNT - 1
                                        ),
                                    },
                                    "request": {
                                        "type": "string",
                                        "minLength": 100,
                                    },
                                },
                                "required": ["episode_index", "request"],
                                "additionalProperties": False,
                            },
                        }
                    },
                    "required": ["episodes"],
                    "additionalProperties": False,
                }
            },
        }
    }


class BedrockStaleInvoiceWordingAuthor:
    """Use a forced structured Opus call to author request wording only."""

    def __init__(
        self,
        *,
        model_id: str = AUTHOR_MODEL_ID,
        region_name: str = "us-east-1",
        profile_name: str | None = None,
        bedrock_runtime: Any | None = None,
    ) -> None:
        if model_id != AUTHOR_MODEL_ID:
            raise ValueError("Stale-invoice wording author must use Opus 5")
        self.model_id = model_id
        if bedrock_runtime is None:
            session = boto3.Session(
                profile_name=profile_name,
                region_name=region_name,
            )
            bedrock_runtime = session.client(
                "bedrock-runtime",
                region_name=region_name,
                config=Config(
                    connect_timeout=10,
                    read_timeout=900,
                    retries={"max_attempts": 5, "mode": "adaptive"},
                ),
            )
        self.bedrock_runtime = bedrock_runtime

    def author(self) -> StaleInvoiceWordingArtifact:
        errors: list[str] = []
        for attempt in range(3):
            correction = ""
            if errors:
                correction = (
                    "\n\nYour previous response was rejected by deterministic "
                    f"validation: {errors[-1]}. Return a complete corrected "
                    "episodes array and follow every wording constraint."
                )
            response = self.bedrock_runtime.converse(
                modelId=self.model_id,
                system=[{"text": _AUTHOR_INSTRUCTIONS}],
                messages=[
                    {
                        "role": "user",
                        "content": [{"text": _AUTHOR_REQUEST + correction}],
                    }
                ],
                inferenceConfig={"maxTokens": 10000},
                toolConfig={
                    "tools": [_author_tool()],
                    "toolChoice": {
                        "tool": {"name": STALE_INVOICE_WORDING_TOOL_NAME}
                    },
                },
            )
            try:
                arguments = self._extract_arguments(response)
                raw_episodes = arguments.get("episodes")
                requests = _authored_episode_requests(raw_episodes)
                artifact = StaleInvoiceWordingArtifact.from_dict(
                    {
                        "schema": STALE_INVOICE_WORDING_SCHEMA,
                        "author_model_id": self.model_id,
                        "author_prompt_sha256": AUTHOR_PROMPT_SHA256,
                        "requests_sha256": request_wording_sha256(requests),
                        "episode_count": STALE_INVOICE_WORDING_EPISODE_COUNT,
                        "episodes": raw_episodes,
                    }
                )
                return artifact
            except (TypeError, ValueError) as error:
                errors.append(f"attempt {attempt + 1}: {error}")
        raise ValueError(
            "Opus failed to author valid stale-invoice wording after 3 attempts: "
            + " | ".join(errors)
        )

    @staticmethod
    def _extract_arguments(response: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise ValueError(
                "Stale-invoice author response is missing message content"
            ) from None
        calls = [
            block["toolUse"]
            for block in content
            if isinstance(block, Mapping)
            and "toolUse" in block
            and block["toolUse"].get("name")
            == STALE_INVOICE_WORDING_TOOL_NAME
        ]
        if len(calls) != 1:
            raise ValueError(
                "Stale-invoice author must call author_stale_invoice_wording once"
            )
        arguments = calls[0].get("input")
        if not isinstance(arguments, Mapping):
            raise TypeError("Stale-invoice author tool input must be an object")
        return arguments


__all__ = [
    "AUTHOR_PROMPT_SHA256",
    "DEFAULT_STALE_INVOICE_WORDING",
    "STALE_INVOICE_WORDING_EPISODE_COUNT",
    "STALE_INVOICE_WORDING_SCHEMA",
    "STALE_INVOICE_WORDING_TOOL_NAME",
    "BedrockStaleInvoiceWordingAuthor",
    "StaleInvoiceWordingArtifact",
    "freeze_stale_invoice_wording",
    "load_stale_invoice_wording",
    "request_wording_sha256",
    "validate_stale_invoice_request",
]

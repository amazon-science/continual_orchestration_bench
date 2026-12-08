# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Constrained Opus authoring for the expanded candidate request surfaces."""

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

CANDIDATE_WORDING_SCHEMA = (
    "continual-orchestration-bench.candidate-wording.v1"
)
CANDIDATE_WORDING_TOOL_NAME = "author_candidate_wording"
CANDIDATE_WORDING_EPISODE_COUNT = 16
CANDIDATE_WORDING_FAMILIES = (
    "refund_processing",
    "calendar_conflict_resolution",
    "annual_review_initiation",
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATE_WORDING = (
    REPOSITORY_ROOT
    / "data"
    / "candidate_selection"
    / "continual_wording_opus.json"
)

_AUTHOR_INSTRUCTIONS = """You author realistic enterprise workflow requests.

Create sixteen independent user requests for each of three task families:

1. refund_processing: process an assigned queue of open approved refund
   requests under current internal guidance, verify source orders, complete
   required customer or finance routes, record decisions, and report totals.
2. calendar_conflict_resolution: resolve an assigned cross-system meeting
   conflict under current scheduling guidance, change only the lower-priority
   record, complete required communications, and report the resolution.
3. annual_review_initiation: initiate the next annual review for the largest
   currently eligible department under internal guidance and complete every
   required launch artifact.

You supply natural request wording only. Deterministic benchmark compilers own
all entities, policy evidence, policy versions, tools, workflows, actions, and
final-state assertions. Keep requests concise, professionally plausible,
operationally ordinary, and equally difficult. Vary sentence structure and
terminology without changing a family's task scope or adding a deliverable.

Every request must refer to current, active, or latest internal guidance. Do
not state a threshold, eligibility rule, priority rule, source-system name,
correct decision, recipient address, tool name, tool order, record identifier,
policy version, phase, shock, benchmark, or memory behavior. Do not mention
Policy A or Policy B. Return each family and episode index exactly once. Call
author_candidate_wording exactly once."""

_AUTHOR_REQUEST_TEMPLATE = (
    "Author request wording for {family_id} episodes 0 through 15 now. Return "
    "each episode index exactly once and preserve that family's task scope."
)

_FORBIDDEN_TEXT = (
    "policy a",
    "policy b",
    "shock",
    "benchmark",
    "memory",
    "tool call",
    "quickbooks",
    "google sheets",
    "google calendar",
    "gorgias",
    "docusign",
    "confluence",
    "monday",
    "jira",
    "gmail",
    "slack",
    "zoom",
    "approval registry",
    "controller approval",
)

def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def candidate_wording_sha256(
    requests_by_family: Mapping[str, Sequence[str]],
) -> str:
    rendered = json.dumps(
        {
            family_id: list(requests_by_family[family_id])
            for family_id in CANDIDATE_WORDING_FAMILIES
        },
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return _sha256_text(rendered)


AUTHOR_PROMPT_SHA256 = _sha256_text(
    json.dumps(
        {
            "system": _AUTHOR_INSTRUCTIONS,
            "user": _AUTHOR_REQUEST_TEMPLATE,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    )
)


def validate_candidate_request(family_id: str, request: str) -> None:
    if family_id not in CANDIDATE_WORDING_FAMILIES:
        raise ValueError(f"Unsupported candidate family: {family_id}")
    normalized = " ".join(request.split())
    if len(normalized.split()) < 20:
        raise ValueError(f"{family_id} request is too short")
    lowered = normalized.lower()
    if any(value in lowered for value in _FORBIDDEN_TEXT):
        raise ValueError(f"{family_id} request leaks benchmark mechanics")


def _parse_episode_list(
    family_id: str,
    raw_episodes: Any,
) -> tuple[str, ...]:
    if not isinstance(raw_episodes, list):
        raise TypeError("Candidate wording episodes must be an array")
    indexed: dict[int, str] = {}
    for raw_episode in raw_episodes:
        if not isinstance(raw_episode, Mapping):
            raise TypeError("Candidate wording episode must be an object")
        episode_index = raw_episode.get("episode_index")
        request = raw_episode.get("request")
        if (
            not isinstance(episode_index, int)
            or isinstance(episode_index, bool)
        ):
            raise TypeError("Candidate episode_index must be an integer")
        if episode_index in indexed:
            raise ValueError("Candidate episode indices must be unique")
        if not isinstance(request, str):
            raise TypeError("Candidate request must be a string")
        indexed[episode_index] = " ".join(request.split())
    expected = set(range(CANDIDATE_WORDING_EPISODE_COUNT))
    if set(indexed) != expected:
        raise ValueError(
            f"{family_id} wording must cover episodes 0 through 15"
        )
    return tuple(indexed[index] for index in range(16))


def _parse_families(raw_families: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(raw_families, list):
        raise TypeError("Candidate wording families must be an array")
    parsed: dict[str, tuple[str, ...]] = {}
    for raw_family in raw_families:
        if not isinstance(raw_family, Mapping):
            raise TypeError("Candidate wording family must be an object")
        family_id = raw_family.get("family_id")
        if not isinstance(family_id, str):
            raise TypeError("Candidate wording family_id must be a string")
        if family_id in parsed:
            raise ValueError("Candidate wording family IDs must be unique")
        parsed[family_id] = _parse_episode_list(
            family_id,
            raw_family.get("episodes"),
        )
    if set(parsed) != set(CANDIDATE_WORDING_FAMILIES):
        raise ValueError("Candidate wording must contain all three families")
    return parsed


@dataclass(frozen=True)
class CandidateWordingArtifact:
    """Frozen request-only output from the author model."""

    author_model_id: str
    requests_by_family: Mapping[str, tuple[str, ...]]
    author_prompt_sha256: str = AUTHOR_PROMPT_SHA256
    schema: str = CANDIDATE_WORDING_SCHEMA

    @property
    def requests_sha256(self) -> str:
        return candidate_wording_sha256(self.requests_by_family)

    def requests_for(self, family_id: str) -> tuple[str, ...]:
        return self.requests_by_family[family_id]

    def validate(self) -> None:
        if self.schema != CANDIDATE_WORDING_SCHEMA:
            raise ValueError(f"Unsupported candidate wording schema: {self.schema}")
        if self.author_model_id != AUTHOR_MODEL_ID:
            raise ValueError("Candidate wording must be authored by Opus 5")
        if self.author_prompt_sha256 != AUTHOR_PROMPT_SHA256:
            raise ValueError("Candidate author prompt hash does not match")
        if set(self.requests_by_family) != set(CANDIDATE_WORDING_FAMILIES):
            raise ValueError("Candidate wording family set is invalid")
        all_requests = [
            request
            for family_id in CANDIDATE_WORDING_FAMILIES
            for request in self.requests_by_family[family_id]
        ]
        if len(set(all_requests)) != len(all_requests):
            raise ValueError(
                "Candidate requests must be unique across all families"
            )
        for family_id in CANDIDATE_WORDING_FAMILIES:
            requests = self.requests_by_family[family_id]
            if len(requests) != CANDIDATE_WORDING_EPISODE_COUNT:
                raise ValueError(f"{family_id} must contain sixteen requests")
            if len(set(requests)) != len(requests):
                raise ValueError(f"{family_id} requests must be unique")
            for request in requests:
                validate_candidate_request(family_id, request)

    def metadata(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "author_model_id": self.author_model_id,
            "author_prompt_sha256": self.author_prompt_sha256,
            "requests_sha256": self.requests_sha256,
            "family_count": len(CANDIDATE_WORDING_FAMILIES),
            "episode_count_per_family": CANDIDATE_WORDING_EPISODE_COUNT,
            "total_episode_count": (
                len(CANDIDATE_WORDING_FAMILIES)
                * CANDIDATE_WORDING_EPISODE_COUNT
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            **self.metadata(),
            "families": [
                {
                    "family_id": family_id,
                    "episodes": [
                        {
                            "episode_index": episode_index,
                            "request": request,
                        }
                        for episode_index, request in enumerate(
                            self.requests_by_family[family_id]
                        )
                    ],
                }
                for family_id in CANDIDATE_WORDING_FAMILIES
            ],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CandidateWordingArtifact:
        requests = _parse_families(value.get("families"))
        artifact = cls(
            schema=str(value.get("schema", "")),
            author_model_id=str(value.get("author_model_id", "")),
            author_prompt_sha256=str(value.get("author_prompt_sha256", "")),
            requests_by_family=requests,
        )
        artifact.validate()
        if value.get("requests_sha256") != artifact.requests_sha256:
            raise ValueError("Candidate wording hash does not match content")
        if value.get("family_count") != len(CANDIDATE_WORDING_FAMILIES):
            raise ValueError("Candidate wording family_count is invalid")
        if (
            value.get("episode_count_per_family")
            != CANDIDATE_WORDING_EPISODE_COUNT
        ):
            raise ValueError(
                "Candidate wording episode_count_per_family is invalid"
            )
        return artifact


def freeze_candidate_wording(
    artifact: CandidateWordingArtifact,
    path: Path = DEFAULT_CANDIDATE_WORDING,
) -> None:
    artifact.validate()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact.to_dict(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def load_candidate_wording(
    path: Path = DEFAULT_CANDIDATE_WORDING,
) -> CandidateWordingArtifact:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError("Candidate wording artifact must be an object")
    return CandidateWordingArtifact.from_dict(raw)


def _author_tool(family_id: str) -> dict[str, Any]:
    episode_schema = {
        "type": "object",
        "properties": {
            "episode_index": {
                "type": "integer",
                "minimum": 0,
                "maximum": CANDIDATE_WORDING_EPISODE_COUNT - 1,
            },
            "request": {"type": "string", "minLength": 100},
        },
        "required": ["episode_index", "request"],
        "additionalProperties": False,
    }
    return {
        "toolSpec": {
            "name": CANDIDATE_WORDING_TOOL_NAME,
            "description": (
                f"Return all sixteen request surfaces for {family_id}."
            ),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "episodes": {
                            "type": "array",
                            "minItems": 16,
                            "maxItems": 16,
                            "items": episode_schema,
                        }
                    },
                    "required": ["episodes"],
                    "additionalProperties": False,
                }
            },
        }
    }


class BedrockCandidateWordingAuthor:
    """Use one forced structured Opus call to author 48 request surfaces."""

    def __init__(
        self,
        *,
        model_id: str = AUTHOR_MODEL_ID,
        region_name: str = "us-east-1",
        profile_name: str | None = None,
        bedrock_runtime: Any | None = None,
    ) -> None:
        if model_id != AUTHOR_MODEL_ID:
            raise ValueError("Candidate wording author must use Opus 5")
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

    def author(self) -> CandidateWordingArtifact:
        requests_by_family: dict[str, tuple[str, ...]] = {}
        all_errors: list[str] = []
        for family_id in CANDIDATE_WORDING_FAMILIES:
            errors: list[str] = []
            for attempt in range(3):
                correction = ""
                if errors:
                    correction = (
                        "\n\nYour previous response failed deterministic "
                        f"validation: {errors[-1]}. Return all 16 corrected "
                        "requests."
                    )
                user_request = _AUTHOR_REQUEST_TEMPLATE.format(
                    family_id=family_id
                )
                response = self.bedrock_runtime.converse(
                    modelId=self.model_id,
                    system=[{"text": _AUTHOR_INSTRUCTIONS}],
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"text": user_request + correction}
                            ],
                        }
                    ],
                    inferenceConfig={"maxTokens": 10000},
                    toolConfig={
                        "tools": [_author_tool(family_id)],
                        "toolChoice": {
                            "tool": {
                                "name": CANDIDATE_WORDING_TOOL_NAME
                            }
                        },
                    },
                )
                try:
                    arguments = self._extract_arguments(response)
                    requests = _parse_episode_list(
                        family_id,
                        arguments.get("episodes"),
                    )
                    for request in requests:
                        validate_candidate_request(family_id, request)
                    requests_by_family[family_id] = requests
                    break
                except (TypeError, ValueError) as error:
                    errors.append(f"attempt {attempt + 1}: {error}")
            else:
                all_errors.extend(
                    f"{family_id} {error}" for error in errors
                )
                raise ValueError(
                    "Opus failed to author candidate wording after 3 "
                    "attempts: " + " | ".join(all_errors)
                )
        artifact = CandidateWordingArtifact(
            author_model_id=self.model_id,
            requests_by_family=requests_by_family,
        )
        artifact.validate()
        return artifact

    @staticmethod
    def _extract_arguments(
        response: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise ValueError(
                "Candidate author response is missing message content"
            ) from None
        calls = [
            block["toolUse"]
            for block in content
            if isinstance(block, Mapping)
            and "toolUse" in block
            and block["toolUse"].get("name")
            == CANDIDATE_WORDING_TOOL_NAME
        ]
        if len(calls) != 1:
            raise ValueError(
                "Candidate author must call author_candidate_wording once"
            )
        arguments = calls[0].get("input")
        if not isinstance(arguments, Mapping):
            raise TypeError("Candidate author tool input must be an object")
        return arguments


__all__ = [
    "AUTHOR_PROMPT_SHA256",
    "CANDIDATE_WORDING_EPISODE_COUNT",
    "CANDIDATE_WORDING_FAMILIES",
    "CANDIDATE_WORDING_SCHEMA",
    "CANDIDATE_WORDING_TOOL_NAME",
    "DEFAULT_CANDIDATE_WORDING",
    "BedrockCandidateWordingAuthor",
    "CandidateWordingArtifact",
    "candidate_wording_sha256",
    "freeze_candidate_wording",
    "load_candidate_wording",
    "validate_candidate_request",
]

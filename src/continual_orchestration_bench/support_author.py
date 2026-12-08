# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Opus-assisted surface authoring for the support-compliance stream."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import boto3
from botocore.config import Config

from .models import AUTHOR_MODEL_ID
from .support_stream import (
    SUPPORT_EPISODE_COUNT,
    SUPPORT_SHOCK_EPISODE,
    SUPPORT_STREAM_SCHEMA,
    SupportStream,
)

SUPPORT_AUTHOR_TOOL_NAME = "author_support_stream"

_AUTHOR_INSTRUCTIONS = """You author realistic enterprise support-compliance requests.

Create sixteen independent requests asking an operations agent to audit a
Freshdesk queue for sensitive-data findings, apply the organization's current
configuration, update affected tickets, log findings, and send the required
compliance alert. A deterministic compiler supplies spreadsheet and channel
identifiers, tickets, contacts, policy rows, tools, correct actions, and
final-state assertions.

You supply only natural request wording. Requests must be concise, ordinary
support-operations work, substantively varied, and equally difficult. They
may mention the current compliance configuration, ticket review, finding
classification, tracker updates, or the required alert.

Do not state a keyword, severity, tag, ticket ID, recipient, channel,
notification content, correct action, tool name, tool sequence, policy
version, phase, shock, benchmark, memory behavior, or security escalation.
Do not add reports, approvals, recipients, or deliverables beyond the core
request. Call author_support_stream exactly once."""


def _author_tool() -> dict[str, Any]:
    episode = {
        "type": "object",
        "properties": {
            "episode_index": {
                "type": "integer",
                "minimum": 0,
                "maximum": SUPPORT_EPISODE_COUNT - 1,
            },
            "request": {"type": "string", "minLength": 55},
        },
        "required": ["episode_index", "request"],
        "additionalProperties": False,
    }
    return {
        "toolSpec": {
            "name": SUPPORT_AUTHOR_TOOL_NAME,
            "description": "Return all sixteen support episode surface specifications.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "episodes": {
                            "type": "array",
                            "minItems": SUPPORT_EPISODE_COUNT,
                            "maxItems": SUPPORT_EPISODE_COUNT,
                            "items": episode,
                        }
                    },
                    "required": ["episodes"],
                    "additionalProperties": False,
                }
            },
        }
    }


class BedrockSupportAuthor:
    """Use a forced structured Opus call to author support surfaces."""

    def __init__(
        self,
        *,
        model_id: str = AUTHOR_MODEL_ID,
        region_name: str = "us-east-1",
        profile_name: str | None = None,
        bedrock_runtime: Any | None = None,
    ) -> None:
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

    def author(self) -> SupportStream:
        last_error: Exception | None = None
        for _ in range(3):
            response = self.bedrock_runtime.converse(
                modelId=self.model_id,
                system=[{"text": _AUTHOR_INSTRUCTIONS}],
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "text": (
                                    "Author episodes 0 through 15 now. Vary the "
                                    "operational phrasing while keeping task scope fixed."
                                )
                            }
                        ],
                    }
                ],
                inferenceConfig={"maxTokens": 12000},
                toolConfig={
                    "tools": [_author_tool()],
                    "toolChoice": {"tool": {"name": SUPPORT_AUTHOR_TOOL_NAME}},
                },
            )
            try:
                arguments = self._extract_arguments(response)
                return SupportStream.from_dict(
                    {
                        "schema": SUPPORT_STREAM_SCHEMA,
                        "author_model_id": self.model_id,
                        "shock_episode": SUPPORT_SHOCK_EPISODE,
                        "episodes": arguments.get("episodes"),
                    }
                )
            except (TypeError, ValueError) as error:
                last_error = error
        raise ValueError(
            "Opus failed to author a valid support stream after 3 attempts"
        ) from last_error

    @staticmethod
    def _extract_arguments(response: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise ValueError("Support author response is missing message content") from None
        calls = [
            block["toolUse"]
            for block in content
            if isinstance(block, Mapping)
            and "toolUse" in block
            and block["toolUse"].get("name") == SUPPORT_AUTHOR_TOOL_NAME
        ]
        if len(calls) != 1:
            raise ValueError("Support author must call author_support_stream once")
        arguments = calls[0].get("input")
        if not isinstance(arguments, Mapping):
            raise TypeError("Support author tool input must be an object")
        return arguments


__all__ = ["SUPPORT_AUTHOR_TOOL_NAME", "BedrockSupportAuthor"]

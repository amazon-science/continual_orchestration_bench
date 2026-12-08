# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Opus-assisted surface authoring for the meeting development stream."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import boto3
from botocore.config import Config

from .meeting_stream import (
    MEETING_EPISODE_COUNT,
    MEETING_SHOCK_EPISODE,
    MEETING_STREAM_SCHEMA,
    MeetingStream,
)
from .models import AUTHOR_MODEL_ID

MEETING_AUTHOR_TOOL_NAME = "author_meeting_stream"

_AUTHOR_INSTRUCTIONS = """You author realistic enterprise meeting-operations requests.

Create sixteen independent requests asking an operations agent to process one
specified external meeting request from Gmail. A deterministic compiler adds
the target email ID, policy-document names, Salesforce records, calendar
conflicts, dates, tools, correct actions, and final-state assertions.

You supply only the natural opening request and fictional entity names.
Requests should be terse, operationally ordinary, and substantively varied.
Every request must clearly ask to process or schedule a meeting. It may ask
the agent to resolve the contact, check availability, or apply current
guidance, but must not invent an email ID, date, duration, attendee, output,
notification, or extra deliverable.

Do not state a policy rule, calendar name, correct contact, tool name, tool
sequence, answer, record ID, policy version, phase, shock, benchmark, or
memory behavior. Do not mention a preparation task.

All account and full contact names must be fictional, professionally
plausible, and globally unique. Each episode has one target account, one
similar distractor account, and four contact names used to construct an
ambiguous CRM search. Call author_meeting_stream exactly once."""


def _author_tool() -> dict[str, Any]:
    contact = {
        "type": "object",
        "properties": {
            "first_name": {"type": "string", "minLength": 1},
            "last_name": {"type": "string", "minLength": 1},
        },
        "required": ["first_name", "last_name"],
        "additionalProperties": False,
    }
    episode = {
        "type": "object",
        "properties": {
            "episode_index": {
                "type": "integer",
                "minimum": 0,
                "maximum": MEETING_EPISODE_COUNT - 1,
            },
            "request": {"type": "string", "minLength": 55},
            "account_name": {"type": "string", "minLength": 3},
            "distractor_account_name": {"type": "string", "minLength": 3},
            "contact_names": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": contact,
            },
        },
        "required": [
            "episode_index",
            "request",
            "account_name",
            "distractor_account_name",
            "contact_names",
        ],
        "additionalProperties": False,
    }
    return {
        "toolSpec": {
            "name": MEETING_AUTHOR_TOOL_NAME,
            "description": "Return all sixteen meeting episode surface specifications.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "episodes": {
                            "type": "array",
                            "minItems": MEETING_EPISODE_COUNT,
                            "maxItems": MEETING_EPISODE_COUNT,
                            "items": episode,
                        }
                    },
                    "required": ["episodes"],
                    "additionalProperties": False,
                }
            },
        }
    }


class BedrockMeetingAuthor:
    """Use one forced structured Opus call to author meeting surfaces."""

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

    def author(self) -> MeetingStream:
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
                                    "Author episodes 0 through 15 now. Keep the requests "
                                    "equally difficult and vary their business phrasing."
                                )
                            }
                        ],
                    }
                ],
                inferenceConfig={"maxTokens": 16000},
                toolConfig={
                    "tools": [_author_tool()],
                    "toolChoice": {"tool": {"name": MEETING_AUTHOR_TOOL_NAME}},
                },
            )
            try:
                arguments = self._extract_arguments(response)
                return MeetingStream.from_dict(
                    {
                        "schema": MEETING_STREAM_SCHEMA,
                        "author_model_id": self.model_id,
                        "shock_episode": MEETING_SHOCK_EPISODE,
                        "episodes": arguments.get("episodes"),
                    }
                )
            except (TypeError, ValueError) as error:
                last_error = error
        raise ValueError(
            "Opus failed to author a valid meeting stream after 3 attempts"
        ) from last_error

    @staticmethod
    def _extract_arguments(response: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise ValueError("Meeting author response is missing message content") from None
        calls = [
            block["toolUse"]
            for block in content
            if isinstance(block, Mapping)
            and "toolUse" in block
            and block["toolUse"].get("name") == MEETING_AUTHOR_TOOL_NAME
        ]
        if len(calls) != 1:
            raise ValueError("Meeting author must call author_meeting_stream once")
        arguments = calls[0].get("input")
        if not isinstance(arguments, Mapping):
            raise TypeError("Meeting author tool input must be an object")
        return arguments


__all__ = ["MEETING_AUTHOR_TOOL_NAME", "BedrockMeetingAuthor"]

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Opus-assisted surface authoring for the campaign development stream."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import boto3
from botocore.config import Config

from .campaign_stream import (
    CAMPAIGN_EPISODE_COUNT,
    CampaignStream,
)
from .models import AUTHOR_MODEL_ID

AUTHOR_TOOL_NAME = "author_campaign_stream"

_AUTHOR_INSTRUCTIONS = """You author realistic enterprise CRM benchmark requests.

Create sixteen independent campaign operations episodes. Each asks an
operations agent to add appropriate senior contacts to one named campaign
under the organization's current campaign eligibility and compliance
requirements.

You supply only natural request wording and fictional entity names. A
deterministic compiler supplies record IDs, titles, industries, policy,
tools, correct actions, and final-state assertions. Requests should be terse,
realistic, operationally ordinary, and vary in phrasing and business context.
Do not invent headcount commitments, unavailable attachments, ambiguity, or
extra reporting requirements. Every request must:
- name its campaign exactly;
- request senior, director-level, or executive contacts;
- explicitly mention current campaign eligibility and compliance requirements.

Do not state any eligibility rule, correct contact, tool name, tool sequence,
answer, record ID, policy version, phase, shock, benchmark, or memory behavior.
Never mention a Salesforce note or eligibility review record.

All campaign, account, and full contact names must be fictional and globally
unique. Names should be restrained and professionally plausible, not ornate,
whimsical, or fantasy-like. Each episode has three account names in this exact
order:
1. a normal technology company;
2. a healthcare organization;
3. a technology company under a regulatory audit.
The request must not reveal these roles. Each episode also has nine contact
names. Call author_campaign_stream exactly once."""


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
                "maximum": CAMPAIGN_EPISODE_COUNT - 1,
            },
            "campaign_name": {"type": "string", "minLength": 3},
            "distractor_campaign_name": {
                "type": "string",
                "minLength": 3,
            },
            "request": {"type": "string", "minLength": 60},
            "account_names": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": {"type": "string", "minLength": 3},
                "description": (
                    "Exactly three names in order: a technology company, "
                    "a healthcare organization, and a different technology "
                    "company under regulatory audit."
                ),
            },
            "contact_names": {
                "type": "array",
                "minItems": 9,
                "maxItems": 9,
                "items": contact,
            },
        },
        "required": [
            "episode_index",
            "campaign_name",
            "distractor_campaign_name",
            "request",
            "account_names",
            "contact_names",
        ],
        "additionalProperties": False,
    }
    return {
        "toolSpec": {
            "name": AUTHOR_TOOL_NAME,
            "description": ("Return all sixteen campaign episode surface specifications."),
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "episodes": {
                            "type": "array",
                            "minItems": CAMPAIGN_EPISODE_COUNT,
                            "maxItems": CAMPAIGN_EPISODE_COUNT,
                            "items": episode,
                        }
                    },
                    "required": ["episodes"],
                    "additionalProperties": False,
                }
            },
        }
    }


class BedrockCampaignAuthor:
    """Use one forced structured Opus call to author all surfaces."""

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

    def author(self) -> CampaignStream:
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
                                    "Author episodes 0 through 15 now. "
                                    "Produce substantively varied but equally "
                                    "difficult enterprise requests, not "
                                    "shallow paraphrases."
                                )
                            }
                        ],
                    }
                ],
                inferenceConfig={"maxTokens": 20000},
                toolConfig={
                    "tools": [_author_tool()],
                    "toolChoice": {"tool": {"name": AUTHOR_TOOL_NAME}},
                },
            )
            try:
                arguments = self._extract_arguments(response)
                return CampaignStream.from_dict(
                    {
                        "schema": (
                            "continual-orchestration-bench."
                            "campaign-stream.v1"
                        ),
                        "author_model_id": self.model_id,
                        "shock_episode": 8,
                        "episodes": arguments.get("episodes"),
                    }
                )
            except (TypeError, ValueError) as error:
                last_error = error
        raise ValueError(
            "Opus failed to author a valid campaign stream after 3 attempts"
        ) from last_error

    @staticmethod
    def _extract_arguments(
        response: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise ValueError("Campaign author response is missing message content") from None
        calls = [
            block["toolUse"]
            for block in content
            if isinstance(block, Mapping)
            and "toolUse" in block
            and block["toolUse"].get("name") == AUTHOR_TOOL_NAME
        ]
        if len(calls) != 1:
            raise ValueError("Campaign author must call author_campaign_stream once")
        arguments = calls[0].get("input")
        if not isinstance(arguments, Mapping):
            raise TypeError("Campaign author tool input must be an object")
        return arguments

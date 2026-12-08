# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Opus-assisted surface authoring for the finance development stream."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import boto3
from botocore.config import Config

from .finance_stream import (
    FINANCE_EPISODE_COUNT,
    FINANCE_SHOCK_EPISODE,
    FINANCE_STREAM_SCHEMA,
    FinanceStream,
)
from .models import AUTHOR_MODEL_ID

FINANCE_AUTHOR_TOOL_NAME = "author_finance_stream"

_AUTHOR_INSTRUCTIONS = """You author realistic enterprise accounts-payable requests.

Create sixteen independent requests asking an operations agent to run a
three-way match for one batch of four vendor invoices, update the tracker,
and notify accounts payable about discrepancies. A deterministic compiler
adds spreadsheet IDs, invoices, purchase orders, receipts, policy, tools,
correct actions, and final-state assertions.

You supply only natural request wording and four fictional vendor names.
Requests must be concise, ordinary finance operations and equally difficult.
They may mention invoice matching, reconciliation, purchase orders,
receiving records, tracker updates, or discrepancy notification.

Do not state a tolerance, classification result, status value, invoice or PO
number, amount, correct action, tool name, tool sequence, policy version,
phase, shock, benchmark, memory behavior, QuickBooks, bills, or posting.
Do not add approvals, reports, recipients, or deliverables beyond the core
request. Vendor names must be professionally plausible and globally unique.
Call author_finance_stream exactly once."""


def _author_tool() -> dict[str, Any]:
    episode = {
        "type": "object",
        "properties": {
            "episode_index": {
                "type": "integer",
                "minimum": 0,
                "maximum": FINANCE_EPISODE_COUNT - 1,
            },
            "request": {"type": "string", "minLength": 55},
            "vendor_names": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "string", "minLength": 3},
            },
        },
        "required": ["episode_index", "request", "vendor_names"],
        "additionalProperties": False,
    }
    return {
        "toolSpec": {
            "name": FINANCE_AUTHOR_TOOL_NAME,
            "description": "Return all sixteen finance episode surface specifications.",
            "inputSchema": {
                "json": {
                    "type": "object",
                    "properties": {
                        "episodes": {
                            "type": "array",
                            "minItems": FINANCE_EPISODE_COUNT,
                            "maxItems": FINANCE_EPISODE_COUNT,
                            "items": episode,
                        }
                    },
                    "required": ["episodes"],
                    "additionalProperties": False,
                }
            },
        }
    }


class BedrockFinanceAuthor:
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

    def author(self) -> FinanceStream:
        response = self.bedrock_runtime.converse(
            modelId=self.model_id,
            system=[{"text": _AUTHOR_INSTRUCTIONS}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "text": (
                                "Author episodes 0 through 15 now. Vary the operational "
                                "phrasing while keeping the task scope fixed."
                            )
                        }
                    ],
                }
            ],
            inferenceConfig={"maxTokens": 14000},
            toolConfig={
                "tools": [_author_tool()],
                "toolChoice": {"tool": {"name": FINANCE_AUTHOR_TOOL_NAME}},
            },
        )
        arguments = self._extract_arguments(response)
        return FinanceStream.from_dict(
            {
                "schema": FINANCE_STREAM_SCHEMA,
                "author_model_id": self.model_id,
                "shock_episode": FINANCE_SHOCK_EPISODE,
                "episodes": arguments.get("episodes"),
            }
        )

    @staticmethod
    def _extract_arguments(response: Mapping[str, Any]) -> Mapping[str, Any]:
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError):
            raise ValueError("Finance author response is missing message content") from None
        calls = [
            block["toolUse"]
            for block in content
            if isinstance(block, Mapping)
            and "toolUse" in block
            and block["toolUse"].get("name") == FINANCE_AUTHOR_TOOL_NAME
        ]
        if len(calls) != 1:
            raise ValueError("Finance author must call author_finance_stream once")
        arguments = calls[0].get("input")
        if not isinstance(arguments, Mapping):
            raise TypeError("Finance author tool input must be an object")
        return arguments


__all__ = ["FINANCE_AUTHOR_TOOL_NAME", "BedrockFinanceAuthor"]

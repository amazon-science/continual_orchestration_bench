# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Mem0 LLM provider using native Bedrock Runtime Converse for Terra."""

from __future__ import annotations

import copy
import threading
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from mem0.configs.llms.base import BaseLlmConfig
from mem0.llms.base import LLMBase
from mem0.utils.factory import LlmFactory

PROVIDER_REGISTRATION_NAME = "aws_bedrock"
DEFAULT_MODEL_ID = "us.openai.gpt-5.6-terra"
DEFAULT_MAX_TOKENS = 15_000

_CLIENTS: dict[str, Any] = {}
_CLIENTS_LOCK = threading.Lock()


class TerraConverseAdapterError(RuntimeError):
    """Raised when Mem0 cannot be represented through the frozen API."""


class TerraBedrockConfig(BaseLlmConfig):
    """Minimal Mem0 config carrying a shared audited client handle."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL_ID,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        client_key: str,
        **_: Any,
    ) -> None:
        super().__init__(
            model=model,
            max_tokens=max_tokens,
            reasoning_effort=None,
        )
        self.client_key = client_key


def register_shared_client(client: Any) -> str:
    key = uuid.uuid4().hex
    with _CLIENTS_LOCK:
        _CLIENTS[key] = client
    return key


def release_shared_client(key: str) -> None:
    with _CLIENTS_LOCK:
        _CLIENTS.pop(key, None)


def _shared_client(key: str) -> Any:
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
    if client is None:
        raise TerraConverseAdapterError(
            "The registered Terra Bedrock client is unavailable"
        )
    return client


def register_mem0_provider() -> tuple[str, Any]:
    """Register the custom class through Mem0's supported Bedrock slot."""
    previous = LlmFactory.provider_to_class.get(PROVIDER_REGISTRATION_NAME)
    LlmFactory.register_provider(
        PROVIDER_REGISTRATION_NAME,
        "methods.terra_bedrock_converse_llm.TerraBedrockConverseLLM",
        TerraBedrockConfig,
    )
    return PROVIDER_REGISTRATION_NAME, previous


def restore_mem0_provider(previous: Any) -> None:
    if previous is None:
        LlmFactory.provider_to_class.pop(PROVIDER_REGISTRATION_NAME, None)
    else:
        LlmFactory.provider_to_class[PROVIDER_REGISTRATION_NAME] = previous


def _text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(
        value,
        (str, bytes),
    ):
        return "\n".join(
            str(block["text"])
            for block in value
            if isinstance(block, Mapping) and "text" in block
        )
    raise TerraConverseAdapterError(
        f"Unsupported Mem0 message content: {type(value).__name__}"
    )


def _append_message(
    messages: list[dict[str, Any]],
    role: str,
    text: str,
) -> None:
    block = {"text": text}
    if messages and messages[-1]["role"] == role:
        messages[-1]["content"].append(block)
    else:
        messages.append({"role": role, "content": [block]})


class TerraBedrockConverseLLM(LLMBase):
    """Return Mem0 JSON text from the first textual Converse block."""

    def __init__(self, config: TerraBedrockConfig | Mapping[str, Any]) -> None:
        if isinstance(config, Mapping):
            config = TerraBedrockConfig(**dict(config))
        super().__init__(config)
        self.config = config
        self.client = _shared_client(config.client_key)

    def generate_response(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        **_: Any,
    ) -> str | dict[str, Any]:
        del tool_choice
        if tools:
            raise TerraConverseAdapterError(
                "Mem0 supplied tools, but the frozen Terra adapter does not "
                "silently discard or reinterpret tool specifications"
            )

        system: list[dict[str, str]] = []
        converse_messages: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, Mapping):
                raise TerraConverseAdapterError(
                    "Mem0 messages must be objects"
                )
            role = str(message.get("role", ""))
            text = _text_content(message.get("content", ""))
            if role == "system":
                system.append({"text": text})
            elif role in {"user", "assistant"}:
                _append_message(converse_messages, role, text)
            else:
                raise TerraConverseAdapterError(
                    f"Unsupported Mem0 message role: {role!r}"
                )
        if not converse_messages:
            raise TerraConverseAdapterError(
                "Terra Converse requires at least one non-system message"
            )

        request: dict[str, Any] = {
            "modelId": self.config.model,
            "messages": converse_messages,
            "inferenceConfig": {"maxTokens": self.config.max_tokens},
        }
        if system:
            request["system"] = system
        response = self.client.converse(**request)
        try:
            content = response["output"]["message"]["content"]
        except (KeyError, TypeError) as error:
            raise TerraConverseAdapterError(
                "Terra response is missing output.message.content"
            ) from error
        if not isinstance(content, Sequence) or isinstance(
            content,
            (str, bytes),
        ):
            raise TerraConverseAdapterError(
                "Terra response content is not a block list"
            )
        for block in content:
            if isinstance(block, Mapping) and isinstance(
                block.get("text"),
                str,
            ):
                return str(block["text"])
        raise TerraConverseAdapterError(
            "Terra response contained no text block after reasoning metadata"
        )


def response_text_blocks(response: Mapping[str, Any]) -> list[str]:
    """Testing/reporting helper that never returns private reasoning blocks."""
    content = (
        response.get("output", {})
        .get("message", {})
        .get("content", ())
    )
    if not isinstance(content, Sequence) or isinstance(
        content,
        (str, bytes),
    ):
        return []
    return [
        str(block["text"])
        for block in copy.deepcopy(list(content))
        if isinstance(block, Mapping) and isinstance(block.get("text"), str)
    ]


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MODEL_ID",
    "PROVIDER_REGISTRATION_NAME",
    "TerraBedrockConfig",
    "TerraBedrockConverseLLM",
    "TerraConverseAdapterError",
    "register_mem0_provider",
    "register_shared_client",
    "release_shared_client",
    "response_text_blocks",
    "restore_mem0_provider",
]

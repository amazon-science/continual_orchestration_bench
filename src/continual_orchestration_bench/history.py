# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Complete-episode FIFO history for the flat ICL arm."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .feedback import EpisodeFeedback

DEFAULT_HISTORY_CHARACTERS_PER_TOKEN = 2.2
DEFAULT_FIXED_OVERHEAD_BUFFER_TOKENS = 5_000


class TokenEstimator(Protocol):
    """Estimate serialized request tokens before a provider call."""

    def estimate(self, value: Any) -> int:
        """Return a conservative positive token estimate."""


class JsonCharacterTokenEstimator:
    """Provider-neutral fallback using serialized characters per token."""

    def __init__(
        self,
        characters_per_token: float = DEFAULT_HISTORY_CHARACTERS_PER_TOKEN,
    ) -> None:
        if characters_per_token <= 0:
            raise ValueError("characters_per_token must be positive")
        self.characters_per_token = characters_per_token

    def estimate(self, value: Any) -> int:
        rendered = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return max(
            1,
            math.ceil(len(rendered) / self.characters_per_token),
        )


def estimate_fixed_overhead_tokens(
    serialized_characters: int,
    *,
    characters_per_token: float = DEFAULT_HISTORY_CHARACTERS_PER_TOKEN,
    buffer_tokens: int = DEFAULT_FIXED_OVERHEAD_BUFFER_TOKENS,
) -> int:
    """Budget fixed request content using the calibrated JSON estimator."""
    if serialized_characters < 0:
        raise ValueError("serialized_characters cannot be negative")
    if characters_per_token <= 0:
        raise ValueError("characters_per_token must be positive")
    if buffer_tokens < 0:
        raise ValueError("buffer_tokens cannot be negative")
    return math.ceil(serialized_characters / characters_per_token) + buffer_tokens


@dataclass(frozen=True)
class EpisodeTranscript:
    """One indivisible raw-history unit."""

    episode_index: int
    messages: tuple[Mapping[str, Any], ...]
    feedback: EpisodeFeedback

    def context_messages(self) -> tuple[dict[str, Any], ...]:
        copied = tuple(dict(message) for message in self.messages)
        feedback_message = {
            "role": "user",
            "content": [{"text": self.feedback.to_model_text()}],
        }
        return copied + (feedback_message,)


@dataclass(frozen=True)
class HistoryUpdate:
    """Observable result of appending one completed episode."""

    retained_episode_ids: tuple[int, ...]
    evicted_episode_ids: tuple[int, ...]
    history_tokens: int
    history_token_budget: int
    appended_episode_retained: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "retained_episode_ids": list(self.retained_episode_ids),
            "evicted_episode_ids": list(self.evicted_episode_ids),
            "history_tokens": self.history_tokens,
            "history_token_budget": self.history_token_budget,
            "appended_episode_retained": self.appended_episode_retained,
        }


class FifoEpisodeHistory:
    """Retain newest complete episodes within a declared context budget."""

    def __init__(
        self,
        *,
        max_context_tokens: int,
        fixed_overhead_tokens: int,
        current_episode_reserve_tokens: int,
        estimator: TokenEstimator | None = None,
    ) -> None:
        for name, value in (
            ("max_context_tokens", max_context_tokens),
            ("fixed_overhead_tokens", fixed_overhead_tokens),
            (
                "current_episode_reserve_tokens",
                current_episode_reserve_tokens,
            ),
        ):
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
        budget = max_context_tokens - fixed_overhead_tokens - current_episode_reserve_tokens
        if budget <= 0:
            raise ValueError("Fixed overhead and current-episode reserve exhaust context")

        self.max_context_tokens = max_context_tokens
        self.fixed_overhead_tokens = fixed_overhead_tokens
        self.current_episode_reserve_tokens = current_episode_reserve_tokens
        self.history_token_budget = budget
        self.estimator = estimator or JsonCharacterTokenEstimator()
        self._episodes: deque[EpisodeTranscript] = deque()
        self._episode_tokens: deque[int] = deque()
        self._history_tokens = 0

    @property
    def retained_episode_ids(self) -> tuple[int, ...]:
        return tuple(episode.episode_index for episode in self._episodes)

    @property
    def history_tokens(self) -> int:
        return self._history_tokens

    def append(self, transcript: EpisodeTranscript) -> HistoryUpdate:
        if transcript.episode_index in self.retained_episode_ids:
            raise ValueError(f"Episode {transcript.episode_index} is already retained")

        transcript_tokens = self.estimator.estimate(transcript.context_messages())
        evicted: list[int] = []

        if transcript_tokens > self.history_token_budget:
            while self._episodes:
                evicted.append(self._episodes.popleft().episode_index)
                self._history_tokens -= self._episode_tokens.popleft()
            return HistoryUpdate(
                retained_episode_ids=(),
                evicted_episode_ids=tuple(evicted),
                history_tokens=0,
                history_token_budget=self.history_token_budget,
                appended_episode_retained=False,
            )

        self._episodes.append(transcript)
        self._episode_tokens.append(transcript_tokens)
        self._history_tokens += transcript_tokens

        while self._history_tokens > self.history_token_budget:
            evicted.append(self._episodes.popleft().episode_index)
            self._history_tokens -= self._episode_tokens.popleft()

        return HistoryUpdate(
            retained_episode_ids=self.retained_episode_ids,
            evicted_episode_ids=tuple(evicted),
            history_tokens=self._history_tokens,
            history_token_budget=self.history_token_budget,
            appended_episode_retained=(transcript.episode_index in self.retained_episode_ids),
        )

    def context_messages(self) -> tuple[dict[str, Any], ...]:
        """Flatten retained complete episodes in chronological order."""
        return tuple(
            message for episode in self._episodes for message in episode.context_messages()
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_context_tokens": self.max_context_tokens,
            "fixed_overhead_tokens": self.fixed_overhead_tokens,
            "current_episode_reserve_tokens": (self.current_episode_reserve_tokens),
            "history_token_budget": self.history_token_budget,
            "history_tokens": self.history_tokens,
            "retained_episode_ids": list(self.retained_episode_ids),
            "retained_episode_count": len(self._episodes),
        }


def transcript_from_messages(
    *,
    episode_index: int,
    messages: Sequence[Mapping[str, Any]],
    feedback: EpisodeFeedback,
) -> EpisodeTranscript:
    """Copy provider-neutral raw messages into an immutable episode block."""
    if not messages:
        raise ValueError("An episode transcript cannot be empty")
    return EpisodeTranscript(
        episode_index=episode_index,
        messages=tuple(dict(message) for message in messages),
        feedback=feedback,
    )


def _text_excerpt(value: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def compact_transcript_from_messages(
    *,
    episode_index: int,
    messages: Sequence[Mapping[str, Any]],
    feedback: EpisodeFeedback,
    request_character_limit: int = 800,
    response_character_limit: int = 400,
) -> EpisodeTranscript:
    """Retain only request/response excerpts, tool names, and sparse feedback."""
    if not messages:
        raise ValueError("An episode transcript cannot be empty")
    if request_character_limit < 1 or response_character_limit < 1:
        raise ValueError("Compact transcript limits must be positive")

    request_text = ""
    final_response = ""
    tool_names: list[str] = []
    for message in messages:
        role = str(message.get("role", ""))
        content = message.get("content", ())
        if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
            continue
        text = " ".join(
            str(block["text"])
            for block in content
            if isinstance(block, Mapping) and "text" in block
        ).strip()
        if role == "user" and text and not request_text:
            request_text = text
        if role == "assistant" and text:
            final_response = text
        if role == "assistant":
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                tool_use = block.get("toolUse")
                if isinstance(tool_use, Mapping):
                    name = tool_use.get("name")
                    if isinstance(name, str) and name:
                        tool_names.append(name)

    memory_request = {
        "type": "past_episode_request",
        "episode_index": episode_index,
        "request_excerpt": _text_excerpt(
            request_text or "(no textual request)",
            request_character_limit,
        ),
    }
    memory_outcome = {
        "type": "past_episode_outcome",
        "episode_index": episode_index,
        "ordered_tool_names": tool_names,
        "final_response_excerpt": _text_excerpt(
            final_response or "(no textual final response)",
            response_character_limit,
        ),
    }
    return EpisodeTranscript(
        episode_index=episode_index,
        messages=(
            {
                "role": "user",
                "content": [
                    {
                        "text": "EXPERIENCE MEMORY: "
                        + json.dumps(
                            memory_request,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "text": "EXPERIENCE MEMORY: "
                        + json.dumps(
                            memory_outcome,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                    }
                ],
            },
        ),
        feedback=feedback,
    )

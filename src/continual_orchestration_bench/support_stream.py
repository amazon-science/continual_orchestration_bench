# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Authored surfaces for the support-compliance continual stream."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORT_STREAM_SCHEMA = "continual-orchestration-bench.support-stream.v1"
SUPPORT_EPISODE_COUNT = 16
SUPPORT_SHOCK_EPISODE = 8
DEFAULT_SUPPORT_STREAM = (
    Path(__file__).resolve().parents[2] / "data" / "support" / "support_stream_opus.json"
)


@dataclass(frozen=True)
class SupportSurface:
    episode_index: int
    request: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SupportSurface:
        surface = cls(
            episode_index=int(value["episode_index"]),
            request=str(value["request"]).strip(),
        )
        validate_support_surface(surface)
        return surface

    def to_dict(self) -> dict[str, Any]:
        validate_support_surface(self)
        return {
            "episode_index": self.episode_index,
            "request": self.request,
        }


@dataclass(frozen=True)
class SupportStream:
    author_model_id: str
    episodes: tuple[SupportSurface, ...]
    schema: str = SUPPORT_STREAM_SCHEMA
    shock_episode: int = SUPPORT_SHOCK_EPISODE

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SupportStream:
        episodes = value.get("episodes")
        if not isinstance(episodes, list):
            raise TypeError("Support stream episodes must be a list")
        stream = cls(
            schema=str(value.get("schema", "")),
            author_model_id=str(value.get("author_model_id", "")),
            shock_episode=int(value.get("shock_episode", -1)),
            episodes=tuple(
                SupportSurface.from_dict(item)
                for item in episodes
                if isinstance(item, Mapping)
            ),
        )
        validate_support_stream(stream)
        return stream

    def to_dict(self) -> dict[str, Any]:
        validate_support_stream(self)
        return {
            "schema": self.schema,
            "author_model_id": self.author_model_id,
            "shock_episode": self.shock_episode,
            "episode_count": len(self.episodes),
            "episodes": [episode.to_dict() for episode in self.episodes],
        }


def validate_support_surface(surface: SupportSurface) -> None:
    if surface.episode_index < 0:
        raise ValueError("Support episode index cannot be negative")
    if len(surface.request.split()) < 10:
        raise ValueError("Support request is too short")
    lowered = surface.request.lower()
    if any(
        term in lowered
        for term in (
            "policy a",
            "policy b",
            "shock",
            "benchmark",
            "security-escalated",
            "security-response",
        )
    ):
        raise ValueError("Support request leaks benchmark mechanics")


def validate_support_stream(stream: SupportStream) -> None:
    if stream.schema != SUPPORT_STREAM_SCHEMA:
        raise ValueError(f"Unsupported support stream schema: {stream.schema}")
    if not stream.author_model_id:
        raise ValueError("Support stream requires an author_model_id")
    if stream.shock_episode != SUPPORT_SHOCK_EPISODE:
        raise ValueError(f"shock_episode must be {SUPPORT_SHOCK_EPISODE}")
    if len(stream.episodes) != SUPPORT_EPISODE_COUNT:
        raise ValueError(f"Support stream requires {SUPPORT_EPISODE_COUNT} episodes")
    if [episode.episode_index for episode in stream.episodes] != list(
        range(SUPPORT_EPISODE_COUNT)
    ):
        raise ValueError("Support episode indices must be contiguous")
    requests: set[str] = set()
    for surface in stream.episodes:
        validate_support_surface(surface)
        if surface.request in requests:
            raise ValueError("Support requests must be unique")
        requests.add(surface.request)


def build_reference_support_stream() -> SupportStream:
    templates = (
        (
            "Audit the current Freshdesk queue for sensitive-data findings using the active "
            "configuration, update affected tickets, log the results, and alert compliance."
        ),
        (
            "Please complete the scheduled compliance review of support tickets, applying the "
            "configured classifications and recording every new finding."
        ),
        (
            "Review the Freshdesk backlog against the current sensitive-data rules, process "
            "tickets that require attention, and send the required compliance summary."
        ),
        (
            "Run the support-queue compliance audit end to end: classify new findings, update "
            "the tracker, and notify the designated alert channel."
        ),
    )
    stream = SupportStream(
        author_model_id="deterministic-reference",
        episodes=tuple(
            SupportSurface(
                episode_index=index,
                request=templates[index % len(templates)] + f" Audit batch {index + 1}.",
            )
            for index in range(SUPPORT_EPISODE_COUNT)
        ),
    )
    validate_support_stream(stream)
    return stream


def load_support_stream(path: Path = DEFAULT_SUPPORT_STREAM) -> SupportStream:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("Support stream JSON must contain an object")
    return SupportStream.from_dict(value)


def freeze_support_stream(stream: SupportStream, path: Path) -> None:
    validate_support_stream(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(stream.to_dict(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "DEFAULT_SUPPORT_STREAM",
    "SUPPORT_EPISODE_COUNT",
    "SUPPORT_SHOCK_EPISODE",
    "SUPPORT_STREAM_SCHEMA",
    "SupportStream",
    "SupportSurface",
    "build_reference_support_stream",
    "freeze_support_stream",
    "load_support_stream",
    "validate_support_stream",
    "validate_support_surface",
]

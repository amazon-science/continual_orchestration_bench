# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Authored surfaces for the meeting continual development stream."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MEETING_STREAM_SCHEMA = "continual-orchestration-bench.meeting-stream.v1"
MEETING_EPISODE_COUNT = 16
MEETING_SHOCK_EPISODE = 8
DEFAULT_MEETING_STREAM = (
    Path(__file__).resolve().parents[2] / "data" / "meeting" / "meeting_stream_opus.json"
)


@dataclass(frozen=True)
class MeetingSurface:
    """Natural-language and entity variation independent of meeting ground truth."""

    episode_index: int
    request: str
    account_name: str
    distractor_account_name: str
    contact_names: tuple[tuple[str, str], ...]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeetingSurface:
        contact_names = value.get("contact_names")
        if not isinstance(contact_names, list) or len(contact_names) != 4:
            raise ValueError("contact_names must contain exactly 4 people")
        parsed_contacts = []
        for contact in contact_names:
            if not isinstance(contact, Mapping):
                raise TypeError("Each contact name must be an object")
            first_name = str(contact.get("first_name", "")).strip()
            last_name = str(contact.get("last_name", "")).strip()
            if not first_name or not last_name:
                raise ValueError("Contact names require first_name and last_name")
            parsed_contacts.append((first_name, last_name))
        surface = cls(
            episode_index=int(value["episode_index"]),
            request=str(value["request"]).strip(),
            account_name=str(value["account_name"]).strip(),
            distractor_account_name=str(value["distractor_account_name"]).strip(),
            contact_names=tuple(parsed_contacts),
        )
        validate_meeting_surface(surface)
        return surface

    def to_dict(self) -> dict[str, Any]:
        validate_meeting_surface(self)
        return {
            "episode_index": self.episode_index,
            "request": self.request,
            "account_name": self.account_name,
            "distractor_account_name": self.distractor_account_name,
            "contact_names": [
                {"first_name": first_name, "last_name": last_name}
                for first_name, last_name in self.contact_names
            ],
        }


@dataclass(frozen=True)
class MeetingStream:
    """Frozen surfaces for eight stable and eight shocked meeting episodes."""

    author_model_id: str
    episodes: tuple[MeetingSurface, ...]
    schema: str = MEETING_STREAM_SCHEMA
    shock_episode: int = MEETING_SHOCK_EPISODE

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeetingStream:
        episodes = value.get("episodes")
        if not isinstance(episodes, list):
            raise TypeError("Meeting stream episodes must be a list")
        stream = cls(
            schema=str(value.get("schema", "")),
            author_model_id=str(value.get("author_model_id", "")),
            shock_episode=int(value.get("shock_episode", -1)),
            episodes=tuple(
                MeetingSurface.from_dict(item)
                for item in episodes
                if isinstance(item, Mapping)
            ),
        )
        validate_meeting_stream(stream)
        return stream

    def to_dict(self) -> dict[str, Any]:
        validate_meeting_stream(self)
        return {
            "schema": self.schema,
            "author_model_id": self.author_model_id,
            "shock_episode": self.shock_episode,
            "episode_count": len(self.episodes),
            "episodes": [episode.to_dict() for episode in self.episodes],
        }


def validate_meeting_surface(surface: MeetingSurface) -> None:
    if surface.episode_index < 0:
        raise ValueError("Meeting episode index cannot be negative")
    if len(surface.request.split()) < 10:
        raise ValueError("Meeting request is too short")
    lowered = surface.request.lower()
    if any(term in lowered for term in ("policy a", "policy b", "shock", "benchmark")):
        raise ValueError("Meeting request leaks benchmark mechanics")
    if (
        not surface.account_name
        or not surface.distractor_account_name
        or surface.account_name == surface.distractor_account_name
    ):
        raise ValueError("Meeting account names must be non-empty and distinct")
    if len(surface.contact_names) != 4 or len(set(surface.contact_names)) != 4:
        raise ValueError("Meeting contact names must contain four distinct people")


def validate_meeting_surfaces(surfaces: tuple[MeetingSurface, ...]) -> None:
    if len(surfaces) != MEETING_EPISODE_COUNT:
        raise ValueError(f"Meeting stream requires {MEETING_EPISODE_COUNT} episodes")
    if [surface.episode_index for surface in surfaces] != list(
        range(MEETING_EPISODE_COUNT)
    ):
        raise ValueError("Meeting episode indices must be contiguous")
    accounts: set[str] = set()
    contacts: set[tuple[str, str]] = set()
    requests: set[str] = set()
    for surface in surfaces:
        validate_meeting_surface(surface)
        episode_accounts = {surface.account_name, surface.distractor_account_name}
        if accounts & episode_accounts:
            raise ValueError("Meeting account names must be globally unique")
        accounts.update(episode_accounts)
        if contacts & set(surface.contact_names):
            raise ValueError("Meeting contact names must be globally unique")
        contacts.update(surface.contact_names)
        if surface.request in requests:
            raise ValueError("Meeting requests must be unique")
        requests.add(surface.request)


def validate_meeting_stream(stream: MeetingStream) -> None:
    if stream.schema != MEETING_STREAM_SCHEMA:
        raise ValueError(f"Unsupported meeting stream schema: {stream.schema}")
    if not stream.author_model_id:
        raise ValueError("Meeting stream requires an author_model_id")
    if stream.shock_episode != MEETING_SHOCK_EPISODE:
        raise ValueError(f"shock_episode must be {MEETING_SHOCK_EPISODE}")
    validate_meeting_surfaces(stream.episodes)


def build_reference_meeting_stream() -> MeetingStream:
    """Return deterministic surfaces for compiler development and tests."""
    account_roots = (
        "Aster Research",
        "Beacon Materials",
        "Cobalt BioSystems",
        "Dovetail Robotics",
        "Echelon Analytics",
        "Fathom Energy",
        "Grove Mobility",
        "Helix Aerospace",
        "Ionis Manufacturing",
        "Juniper Diagnostics",
        "Keystone Networks",
        "Lattice Photonics",
        "Meridian Compute",
        "Northstar Genomics",
        "Orchid Semiconductors",
        "Pioneer Automation",
    )
    distractor_roots = (
        "Arcadia Digital",
        "Bluewater Logic",
        "Crescent Systems",
        "Daybreak Software",
        "Elm Street Data",
        "Frontier Devices",
        "Granite Cloud",
        "Highland Security",
        "Inkwell Platforms",
        "Jetstream Labs",
        "Kinetic Works",
        "Longview Systems",
        "Monarch Software",
        "Noble Infrastructure",
        "Oakline Digital",
        "Praxis Networks",
    )
    first_names = ("Amina", "Julian", "Leila", "Rowan")
    last_names = ("Rahman", "Park", "Costa", "Meyer")
    templates = (
        (
            "Please process the specified external meeting request and schedule it at the first "
            "valid available time after checking the relevant records."
        ),
        (
            "Handle the requested strategic meeting from the indicated email, verify the "
            "correct CRM contact, and create the event at the earliest workable option."
        ),
        (
            "Complete the inbox meeting request using the authoritative duration and CRM "
            "guidance, including the required contact details in the scheduled event."
        ),
        (
            "Set up the external meeting described in the target message after resolving the "
            "right contact and checking the proposed times for conflicts."
        ),
    )
    surfaces = tuple(
        MeetingSurface(
            episode_index=index,
            request=templates[index % len(templates)] + f" This is request batch {index + 1}.",
            account_name=account,
            distractor_account_name=distractor_roots[index],
            contact_names=tuple(
                (first_name, f"{last_names[slot]}{index + 1}")
                for slot, first_name in enumerate(first_names)
            ),
        )
        for index, account in enumerate(account_roots)
    )
    stream = MeetingStream(
        author_model_id="deterministic-reference",
        episodes=surfaces,
    )
    validate_meeting_stream(stream)
    return stream


def build_reference_meeting_surfaces() -> tuple[MeetingSurface, ...]:
    """Return only reference surfaces for compatibility with compiler callers."""
    return build_reference_meeting_stream().episodes


def load_meeting_stream(path: Path = DEFAULT_MEETING_STREAM) -> MeetingStream:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("Meeting stream JSON must contain an object")
    return MeetingStream.from_dict(value)


def freeze_meeting_stream(stream: MeetingStream, path: Path) -> None:
    validate_meeting_stream(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(stream.to_dict(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


__all__ = [
    "DEFAULT_MEETING_STREAM",
    "MEETING_EPISODE_COUNT",
    "MEETING_SHOCK_EPISODE",
    "MEETING_STREAM_SCHEMA",
    "MeetingStream",
    "MeetingSurface",
    "build_reference_meeting_stream",
    "build_reference_meeting_surfaces",
    "freeze_meeting_stream",
    "load_meeting_stream",
    "validate_meeting_stream",
    "validate_meeting_surface",
    "validate_meeting_surfaces",
]

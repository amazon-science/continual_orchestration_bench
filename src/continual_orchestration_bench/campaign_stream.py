# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Authored surfaces for the campaign-only continual development stream."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import AUTHOR_MODEL_ID

CAMPAIGN_STREAM_SCHEMA = "continual-orchestration-bench.campaign-stream.v1"
CAMPAIGN_EPISODE_COUNT = 16
CAMPAIGN_SHOCK_EPISODE = 8
DEFAULT_CAMPAIGN_STREAM = (
    Path(__file__).resolve().parents[2] / "data" / "campaign" / "campaign_stream_opus.json"
)


@dataclass(frozen=True)
class CampaignSurface:
    """Natural-language and entity surface independent of ground truth."""

    episode_index: int
    campaign_name: str
    distractor_campaign_name: str
    request: str
    account_names: tuple[str, str, str]
    contact_names: tuple[tuple[str, str], ...]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CampaignSurface:
        account_names = value.get("account_names")
        if not isinstance(account_names, list) or len(account_names) != 3:
            raise ValueError("account_names must contain exactly 3 names")
        contact_names = value.get("contact_names")
        if not isinstance(contact_names, list) or len(contact_names) != 9:
            raise ValueError("contact_names must contain exactly 9 people")
        parsed_contacts = []
        for contact in contact_names:
            if not isinstance(contact, Mapping):
                raise TypeError("Each contact name must be an object")
            first_name = str(contact.get("first_name", "")).strip()
            last_name = str(contact.get("last_name", "")).strip()
            if not first_name or not last_name:
                raise ValueError("Contact names require first_name and last_name")
            parsed_contacts.append((first_name, last_name))
        return cls(
            episode_index=int(value["episode_index"]),
            campaign_name=str(value["campaign_name"]).strip(),
            distractor_campaign_name=str(value["distractor_campaign_name"]).strip(),
            request=str(value["request"]).strip(),
            account_names=tuple(str(name).strip() for name in account_names),
            contact_names=tuple(parsed_contacts),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "campaign_name": self.campaign_name,
            "distractor_campaign_name": self.distractor_campaign_name,
            "request": self.request,
            "account_names": list(self.account_names),
            "contact_names": [
                {"first_name": first_name, "last_name": last_name}
                for first_name, last_name in self.contact_names
            ],
        }


@dataclass(frozen=True)
class CampaignStream:
    """Frozen surfaces for eight stable and eight shocked episodes."""

    author_model_id: str
    episodes: tuple[CampaignSurface, ...]
    schema: str = CAMPAIGN_STREAM_SCHEMA
    shock_episode: int = CAMPAIGN_SHOCK_EPISODE

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CampaignStream:
        episodes = value.get("episodes")
        if not isinstance(episodes, list):
            raise TypeError("Campaign stream episodes must be a list")
        stream = cls(
            schema=str(value.get("schema", "")),
            author_model_id=str(value.get("author_model_id", "")),
            shock_episode=int(value.get("shock_episode", -1)),
            episodes=tuple(
                CampaignSurface.from_dict(item) for item in episodes if isinstance(item, Mapping)
            ),
        )
        validate_campaign_surfaces(stream)
        return stream

    def to_dict(self) -> dict[str, Any]:
        validate_campaign_surfaces(self)
        return {
            "schema": self.schema,
            "author_model_id": self.author_model_id,
            "shock_episode": self.shock_episode,
            "episode_count": len(self.episodes),
            "episodes": [episode.to_dict() for episode in self.episodes],
        }


def validate_campaign_surfaces(stream: CampaignStream) -> None:
    """Reject duplicate, leaky, or structurally invalid authored surfaces."""
    if stream.schema != CAMPAIGN_STREAM_SCHEMA:
        raise ValueError(f"Unsupported campaign stream schema: {stream.schema}")
    if not stream.author_model_id:
        raise ValueError("Campaign stream requires an author_model_id")
    if stream.shock_episode != CAMPAIGN_SHOCK_EPISODE:
        raise ValueError(f"shock_episode must be {CAMPAIGN_SHOCK_EPISODE}")
    if len(stream.episodes) != CAMPAIGN_EPISODE_COUNT:
        raise ValueError(f"Campaign stream requires {CAMPAIGN_EPISODE_COUNT} episodes")
    if [episode.episode_index for episode in stream.episodes] != list(
        range(CAMPAIGN_EPISODE_COUNT)
    ):
        raise ValueError("Campaign episode indices must be contiguous")

    campaigns: set[str] = set()
    accounts: set[str] = set()
    contacts: set[tuple[str, str]] = set()
    requests: set[str] = set()
    forbidden = (
        "policy a",
        "policy b",
        "shock",
        "benchmark",
        "memory",
        "salesforce note",
        "eligibility review record",
    )
    for episode in stream.episodes:
        if len(episode.request.split()) < 12:
            raise ValueError(f"Episode {episode.episode_index} request is too short")
        lowered = episode.request.lower()
        if any(term in lowered for term in forbidden):
            raise ValueError(f"Episode {episode.episode_index} leaks benchmark mechanics")
        if episode.campaign_name.lower() not in lowered:
            raise ValueError(f"Episode {episode.episode_index} request must name its campaign")
        if not any(term in lowered for term in ("senior", "director", "executive")):
            raise ValueError(f"Episode {episode.episode_index} must request senior contacts")
        if not all(term in lowered for term in ("eligibility", "compliance")):
            raise ValueError(f"Episode {episode.episode_index} must reference current rules")

        episode_campaigns = {
            episode.campaign_name,
            episode.distractor_campaign_name,
        }
        if "" in episode_campaigns or len(episode_campaigns) != 2:
            raise ValueError("Campaign names must be non-empty and distinct")
        if campaigns & episode_campaigns:
            raise ValueError("Campaign names must be globally unique")
        campaigns.update(episode_campaigns)

        if "" in episode.account_names or len(set(episode.account_names)) != 3:
            raise ValueError("Account names must be non-empty and distinct")
        if accounts & set(episode.account_names):
            raise ValueError("Account names must be globally unique")
        accounts.update(episode.account_names)

        if len(set(episode.contact_names)) != 9:
            raise ValueError("Contact names must be distinct within an episode")
        if contacts & set(episode.contact_names):
            raise ValueError("Contact names must be globally unique")
        contacts.update(episode.contact_names)

        if episode.request in requests:
            raise ValueError("Requests must be unique")
        requests.add(episode.request)


def build_reference_campaign_stream() -> CampaignStream:
    """Return deterministic surfaces for tests and offline development."""
    campaign_names = (
        "Platform Reliability Briefing",
        "Data Leadership Roundtable",
        "Cloud Operations Forum",
        "Security Architecture Council",
        "Product Strategy Exchange",
        "Infrastructure Leadership Summit",
        "Enterprise Systems Workshop",
        "Technology Governance Forum",
        "Digital Resilience Briefing",
        "Engineering Leadership Council",
        "Modern Platforms Roundtable",
        "Information Strategy Exchange",
        "Technical Operations Forum",
        "Enterprise Architecture Workshop",
        "Systems Leadership Summit",
        "Applied Technology Council",
    )
    first_names = (
        "Amara",
        "Jonah",
        "Lucia",
        "Mateo",
        "Nadia",
        "Iris",
        "Theo",
        "Mei",
        "Samira",
    )
    last_names = (
        "Singh",
        "Kim",
        "Morales",
        "Reed",
        "Zaytseva",
        "Okafor",
        "Bennett",
        "Tan",
        "Haddad",
    )
    templates = (
        (
            "Please add the appropriate senior contacts to the {campaign}. "
            "Check everyone against our current campaign eligibility and "
            "compliance requirements before making any additions."
        ),
        (
            "Build the senior invite list for the {campaign} and add the "
            "qualifying contacts. Apply the campaign eligibility and "
            "compliance requirements currently in force."
        ),
        (
            "Operations needs the {campaign} populated with eligible senior "
            "contacts today. Verify the current eligibility and compliance "
            "requirements before updating the campaign."
        ),
        (
            "Prepare the {campaign} roster using director-level and more "
            "senior contacts. Add only people who satisfy our current "
            "campaign eligibility and compliance requirements."
        ),
    )
    episodes = []
    for index, campaign_name in enumerate(campaign_names):
        contacts = tuple(
            (
                first_names[slot],
                f"{last_names[slot]}{index + 1}",
            )
            for slot in range(9)
        )
        episodes.append(
            CampaignSurface(
                episode_index=index,
                campaign_name=campaign_name,
                distractor_campaign_name=(f"Customer Advisory Session {index + 1}"),
                request=templates[index % len(templates)].format(campaign=campaign_name),
                account_names=(
                    f"Northstar Systems {index + 1}",
                    f"Harborview Health {index + 1}",
                    f"Apex Dynamics {index + 1}",
                ),
                contact_names=contacts,
            )
        )
    stream = CampaignStream(
        author_model_id="deterministic-reference",
        episodes=tuple(episodes),
    )
    validate_campaign_surfaces(stream)
    return stream


def load_campaign_stream(path: Path = DEFAULT_CAMPAIGN_STREAM) -> CampaignStream:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, Mapping):
        raise TypeError("Campaign stream JSON must contain an object")
    return CampaignStream.from_dict(value)


def freeze_campaign_stream(stream: CampaignStream, path: Path) -> None:
    validate_campaign_surfaces(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(stream.to_dict(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def campaign_stream_metadata(stream: CampaignStream) -> dict[str, Any]:
    return {
        "schema": stream.schema,
        "author_model_id": stream.author_model_id,
        "shock_episode": stream.shock_episode,
        "episode_count": len(stream.episodes),
    }


__all__ = [
    "AUTHOR_MODEL_ID",
    "CAMPAIGN_EPISODE_COUNT",
    "CAMPAIGN_SHOCK_EPISODE",
    "CAMPAIGN_STREAM_SCHEMA",
    "DEFAULT_CAMPAIGN_STREAM",
    "CampaignStream",
    "CampaignSurface",
    "build_reference_campaign_stream",
    "campaign_stream_metadata",
    "freeze_campaign_stream",
    "load_campaign_stream",
    "validate_campaign_surfaces",
]

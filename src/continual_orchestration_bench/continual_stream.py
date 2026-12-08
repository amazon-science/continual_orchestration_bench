# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Four-family surface loading, compilation, and manifest validation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .campaign import (
    CompiledCampaignEpisode,
    compile_campaign_episode,
    validate_campaign_episode,
)
from .campaign_stream import (
    DEFAULT_CAMPAIGN_STREAM,
    CampaignStream,
    build_reference_campaign_stream,
    load_campaign_stream,
    validate_campaign_surfaces,
)
from .families import CAMPAIGN, FINANCE, MEETING, SUPPORT
from .finance import (
    CompiledFinanceEpisode,
    compile_finance_episode,
    validate_finance_episode,
)
from .finance_stream import (
    DEFAULT_FINANCE_STREAM,
    FinanceStream,
    build_reference_finance_stream,
    load_finance_stream,
    validate_finance_stream,
)
from .meeting import (
    CompiledMeetingEpisode,
    compile_meeting_episode,
    validate_meeting_episode,
)
from .meeting_stream import (
    DEFAULT_MEETING_STREAM,
    MeetingStream,
    build_reference_meeting_stream,
    load_meeting_stream,
    validate_meeting_stream,
)
from .models import EpisodeSpec, StreamManifest
from .support import (
    CompiledSupportEpisode,
    compile_support_episode,
    validate_support_episode,
)
from .support_stream import (
    DEFAULT_SUPPORT_STREAM,
    SupportStream,
    build_reference_support_stream,
    load_support_stream,
    validate_support_stream,
)

CompiledEpisode = (
    CompiledCampaignEpisode
    | CompiledMeetingEpisode
    | CompiledFinanceEpisode
    | CompiledSupportEpisode
)


@dataclass(frozen=True)
class FamilyStreams:
    """Frozen natural-language surfaces for every benchmark family."""

    campaign: CampaignStream
    meeting: MeetingStream
    finance: FinanceStream
    support: SupportStream

    @classmethod
    def load(
        cls,
        *,
        campaign_path: Path = DEFAULT_CAMPAIGN_STREAM,
        meeting_path: Path = DEFAULT_MEETING_STREAM,
        finance_path: Path = DEFAULT_FINANCE_STREAM,
        support_path: Path = DEFAULT_SUPPORT_STREAM,
    ) -> FamilyStreams:
        streams = cls(
            campaign=load_campaign_stream(campaign_path),
            meeting=load_meeting_stream(meeting_path),
            finance=load_finance_stream(finance_path),
            support=load_support_stream(support_path),
        )
        streams.validate()
        return streams

    @classmethod
    def reference(cls) -> FamilyStreams:
        streams = cls(
            campaign=build_reference_campaign_stream(),
            meeting=build_reference_meeting_stream(),
            finance=build_reference_finance_stream(),
            support=build_reference_support_stream(),
        )
        streams.validate()
        return streams

    def validate(self) -> None:
        validate_campaign_surfaces(self.campaign)
        validate_meeting_stream(self.meeting)
        validate_finance_stream(self.finance)
        validate_support_stream(self.support)

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            CAMPAIGN: self.campaign.to_dict(),
            MEETING: self.meeting.to_dict(),
            FINANCE: self.finance.to_dict(),
            SUPPORT: self.support.to_dict(),
        }

    def metadata(self) -> dict[str, Any]:
        value = self.to_dict()
        rendered = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return {
            "sha256": hashlib.sha256(rendered).hexdigest(),
            "families": {
                family_id: {
                    "author_model_id": stream["author_model_id"],
                    "episode_count": stream["episode_count"],
                }
                for family_id, stream in value.items()
            },
        }


def compile_manifest_episode(
    spec: EpisodeSpec,
    streams: FamilyStreams,
) -> CompiledEpisode:
    """Compile one global stream entry through its native family compiler."""
    variant_index = spec.family_variant_index
    if spec.family_id == CAMPAIGN:
        return compile_campaign_episode(
            variant_index=variant_index,
            policy_version=spec.policy_version,
            surface=streams.campaign.episodes[variant_index],
        )
    if spec.family_id == MEETING:
        return compile_meeting_episode(
            variant_index=variant_index,
            policy_version=spec.policy_version,
            surface=streams.meeting.episodes[variant_index],
        )
    if spec.family_id == FINANCE:
        return compile_finance_episode(
            variant_index=variant_index,
            policy_version=spec.policy_version,
            surface=streams.finance.episodes[variant_index],
        )
    if spec.family_id == SUPPORT:
        return compile_support_episode(
            variant_index=variant_index,
            policy_version=spec.policy_version,
            surface=streams.support.episodes[variant_index],
        )
    raise ValueError(f"Unknown manifest family: {spec.family_id}")


def compiled_contract_metadata(
    manifest: StreamManifest,
    streams: FamilyStreams,
) -> dict[str, Any]:
    """Hash every compiled task contract to pin code-generated semantics."""
    manifest.validate()
    streams.validate()
    episodes = []
    for spec in manifest.episodes:
        task = compile_manifest_episode(spec, streams).task
        rendered = json.dumps(
            task,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        episodes.append(
            {
                "episode_index": spec.episode_index,
                "family_id": spec.family_id,
                "family_variant_index": spec.family_variant_index,
                "policy_version": spec.policy_version.value,
                "sha256": hashlib.sha256(rendered).hexdigest(),
            }
        )
    aggregate = json.dumps(
        episodes,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "sha256": hashlib.sha256(aggregate).hexdigest(),
        "episode_count": len(episodes),
        "episodes": episodes,
    }


def validate_manifest_stream(
    manifest: StreamManifest,
    streams: FamilyStreams,
) -> dict[str, Any]:
    """Execute gold and mutation checks for the exact scheduled episodes."""
    manifest.validate()
    streams.validate()
    results: list[dict[str, Any]] = []
    for spec in manifest.episodes:
        variant_index = spec.family_variant_index
        if spec.family_id == CAMPAIGN:
            result = validate_campaign_episode(
                variant_index=variant_index,
                policy_version=spec.policy_version,
                surface=streams.campaign.episodes[variant_index],
            )
        elif spec.family_id == MEETING:
            result = validate_meeting_episode(
                variant_index=variant_index,
                policy_version=spec.policy_version,
                surface=streams.meeting.episodes[variant_index],
            )
        elif spec.family_id == FINANCE:
            result = validate_finance_episode(
                variant_index=variant_index,
                policy_version=spec.policy_version,
                surface=streams.finance.episodes[variant_index],
            )
        elif spec.family_id == SUPPORT:
            result = validate_support_episode(
                variant_index=variant_index,
                policy_version=spec.policy_version,
                surface=streams.support.episodes[variant_index],
            )
        else:
            raise ValueError(f"Unknown manifest family: {spec.family_id}")
        results.append(
            {
                "stream_episode": spec.to_dict(),
                "accepted": result["accepted"],
                "gold_score": result["gold_score"],
                "gold_tool_calls": result["gold_tool_calls"],
            }
        )
    return {
        "accepted": all(result["accepted"] for result in results),
        "stream_name": manifest.stream_name,
        "episode_count": len(results),
        "surface_metadata": streams.metadata(),
        "compiled_contract_metadata": compiled_contract_metadata(
            manifest,
            streams,
        ),
        "episodes": results,
    }


__all__ = [
    "CompiledEpisode",
    "FamilyStreams",
    "compile_manifest_episode",
    "compiled_contract_metadata",
    "validate_manifest_stream",
]

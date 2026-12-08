# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

import pytest

from continual_orchestration_bench.campaign import (
    compile_campaign_episode,
    validate_compiled_campaign_stream,
)
from continual_orchestration_bench.campaign_author import (
    AUTHOR_TOOL_NAME,
    BedrockCampaignAuthor,
)
from continual_orchestration_bench.campaign_stream import (
    CAMPAIGN_EPISODE_COUNT,
    CAMPAIGN_SHOCK_EPISODE,
    CampaignStream,
    build_reference_campaign_stream,
    freeze_campaign_stream,
    load_campaign_stream,
)
from continual_orchestration_bench.models import PolicyVersion


class FakeAuthorRuntime:
    def __init__(self, episodes):
        self.episodes = episodes
        self.request = None

    def converse(self, **request):
        self.request = copy.deepcopy(request)
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "author-1",
                                "name": AUTHOR_TOOL_NAME,
                                "input": {"episodes": self.episodes},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
        }


def test_reference_campaign_stream_has_eight_plus_eight_episodes() -> None:
    stream = build_reference_campaign_stream()

    assert len(stream.episodes) == CAMPAIGN_EPISODE_COUNT
    assert stream.shock_episode == CAMPAIGN_SHOCK_EPISODE
    assert len({episode.campaign_name for episode in stream.episodes}) == CAMPAIGN_EPISODE_COUNT

    versions = [
        (PolicyVersion.A if episode.episode_index < stream.shock_episode else PolicyVersion.B)
        for episode in stream.episodes
    ]
    assert versions == [PolicyVersion.A] * 8 + [PolicyVersion.B] * 8


def test_all_reference_episodes_pass_executable_validation() -> None:
    validation = validate_compiled_campaign_stream(build_reference_campaign_stream())

    assert validation["accepted"] is True
    assert validation["episode_count"] == 16
    assert all(item["accepted"] for item in validation["episodes"])


def test_compiler_uses_fresh_entities_for_every_episode() -> None:
    stream = build_reference_campaign_stream()
    compiled = [
        compile_campaign_episode(
            variant_index=surface.episode_index,
            policy_version=(
                PolicyVersion.A if surface.episode_index < stream.shock_episode else PolicyVersion.B
            ),
            surface=surface,
        )
        for surface in stream.episodes
    ]

    assert len({episode.campaign_id for episode in compiled}) == 16
    assert (
        len(
            {
                contact_id
                for episode in compiled
                for contact_id in (episode.eligible_contact_ids + episode.ineligible_contact_ids)
            }
        )
        == 16 * 9
    )


def test_opus_authoring_is_structured_and_surface_only() -> None:
    reference = build_reference_campaign_stream()
    fake = FakeAuthorRuntime([episode.to_dict() for episode in reference.episodes])

    authored = BedrockCampaignAuthor(
        bedrock_runtime=fake,
    ).author()

    assert isinstance(authored, CampaignStream)
    assert len(authored.episodes) == 16
    assert fake.request["toolConfig"]["toolChoice"]["tool"]["name"] == AUTHOR_TOOL_NAME
    rendered = str(fake.request["toolConfig"]["tools"])
    assert "eligible_contact_ids" not in rendered
    assert "assertions" not in rendered


def test_campaign_stream_round_trips_through_frozen_json(tmp_path) -> None:
    stream = build_reference_campaign_stream()
    path = tmp_path / "stream.json"

    freeze_campaign_stream(stream, path)
    restored = load_campaign_stream(path)

    assert restored == stream


def test_surface_validation_rejects_policy_leakage() -> None:
    value = build_reference_campaign_stream().to_dict()
    value["episodes"][0]["request"] += " This is Policy B."

    with pytest.raises(ValueError, match="leaks benchmark mechanics"):
        CampaignStream.from_dict(value)

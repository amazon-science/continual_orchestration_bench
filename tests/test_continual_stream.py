# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.continual_stream import (
    FamilyStreams,
    compile_manifest_episode,
    compiled_contract_metadata,
)
from continual_orchestration_bench.families import (
    CAMPAIGN,
    FINANCE,
    MEETING,
    SUPPORT,
)
from continual_orchestration_bench.models import PolicyVersion
from continual_orchestration_bench.schedule import build_smoke_manifest


def test_every_smoke_entry_compiles_with_its_scheduled_policy() -> None:
    manifest = build_smoke_manifest()
    streams = FamilyStreams.reference()

    compiled = [
        compile_manifest_episode(spec, streams)
        for spec in manifest.episodes
    ]

    assert len(compiled) == 40
    for spec, episode in zip(manifest.episodes, compiled, strict=True):
        assert episode.metadata()["family_id"] == spec.family_id
        assert episode.variant_index == spec.family_variant_index
        assert episode.policy_version == spec.policy_version


def test_first_policy_b_occurrence_is_staggered_by_family() -> None:
    manifest = build_smoke_manifest()
    first_policy_b: dict[str, int] = {}
    for episode in manifest.episodes:
        if episode.policy_version == PolicyVersion.B:
            first_policy_b.setdefault(
                episode.family_id,
                episode.episode_index,
            )

    assert first_policy_b == {
        CAMPAIGN: 10,
        MEETING: 16,
        FINANCE: 26,
        SUPPORT: 35,
    }


def test_surface_metadata_is_stable_and_covers_all_families() -> None:
    streams = FamilyStreams.reference()

    first = streams.metadata()
    second = streams.metadata()

    assert first == second
    assert len(first["sha256"]) == 64
    assert set(first["families"]) == {
        CAMPAIGN,
        MEETING,
        FINANCE,
        SUPPORT,
    }


def test_compiled_contract_hash_pins_all_smoke_episodes() -> None:
    manifest = build_smoke_manifest()
    streams = FamilyStreams.reference()

    first = compiled_contract_metadata(manifest, streams)
    second = compiled_contract_metadata(manifest, streams)

    assert first == second
    assert len(first["sha256"]) == 64
    assert first["episode_count"] == 40
    assert len(first["episodes"]) == 40

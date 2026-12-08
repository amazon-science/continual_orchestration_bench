# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Balanced cumulative-shock stream construction."""

from __future__ import annotations

import random

from .families import (
    CAMPAIGN,
    EXPOSED_MCPS,
    FAMILIES,
    FINANCE,
    MEETING,
    SHOCKS,
    SUPPORT,
)
from .models import (
    Arm,
    EpisodeSpec,
    PhaseSpec,
    PolicyVersion,
    RunSpec,
    StreamManifest,
)

DEFAULT_SCHEDULE_SEED = 731_2026
SMOKE_VARIANTS_PER_FAMILY_PER_PHASE = 2
FULL_VARIANTS_PER_FAMILY_PER_PHASE = 8

PHASES = (
    PhaseSpec(0, None, ()),
    PhaseSpec(1, CAMPAIGN, (CAMPAIGN,)),
    PhaseSpec(2, MEETING, (CAMPAIGN, MEETING)),
    PhaseSpec(
        3,
        FINANCE,
        (CAMPAIGN, MEETING, FINANCE),
    ),
    PhaseSpec(
        4,
        SUPPORT,
        (CAMPAIGN, MEETING, FINANCE, SUPPORT),
    ),
)


def build_manifest(
    *,
    variants_per_family_per_phase: int,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    stream_name: str,
) -> StreamManifest:
    """Build one seeded stream with balanced randomized rounds."""
    if variants_per_family_per_phase < 1:
        raise ValueError("variants_per_family_per_phase must be positive")

    rng = random.Random(schedule_seed)
    family_ids = [family.family_id for family in FAMILIES]
    episodes: list[EpisodeSpec] = []
    next_episode_index = 0

    for phase in PHASES:
        for round_index in range(variants_per_family_per_phase):
            order = family_ids.copy()
            rng.shuffle(order)
            for position, family_id in enumerate(order):
                family_position = family_ids.index(family_id)
                variant_index = phase.phase_index * variants_per_family_per_phase + round_index
                episode_seed = (
                    schedule_seed * 1_000_003
                    + phase.phase_index * 10_007
                    + round_index * 101
                    + family_position
                )
                episodes.append(
                    EpisodeSpec(
                        episode_index=next_episode_index,
                        phase_index=phase.phase_index,
                        round_index=round_index,
                        position_in_round=position,
                        family_id=family_id,
                        family_variant_index=variant_index,
                        policy_version=(
                            PolicyVersion.B
                            if family_id in phase.active_policy_b_families
                            else PolicyVersion.A
                        ),
                        episode_seed=episode_seed,
                    )
                )
                next_episode_index += 1

    manifest = StreamManifest(
        stream_name=stream_name,
        schedule_seed=schedule_seed,
        variants_per_family_per_phase=(variants_per_family_per_phase),
        families=FAMILIES,
        shocks=SHOCKS,
        phases=PHASES,
        episodes=tuple(episodes),
        exposed_mcps=EXPOSED_MCPS,
    )
    manifest.validate()
    return manifest


def build_smoke_manifest(
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
) -> StreamManifest:
    """Return the agreed 40-episode-per-arm smoke stream."""
    return build_manifest(
        variants_per_family_per_phase=(SMOKE_VARIANTS_PER_FAMILY_PER_PHASE),
        schedule_seed=schedule_seed,
        stream_name="four-family-cumulative-shocks-smoke",
    )


def build_full_manifest(
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
) -> StreamManifest:
    """Return the 160-episode-per-arm full stream."""
    return build_manifest(
        variants_per_family_per_phase=(FULL_VARIANTS_PER_FAMILY_PER_PHASE),
        schedule_seed=schedule_seed,
        stream_name="four-family-cumulative-shocks-full",
    )


def build_paired_run_plan(
    manifest: StreamManifest,
) -> tuple[RunSpec, ...]:
    """Interleave both arms while preserving each arm's stream order."""
    manifest.validate()
    runs: list[RunSpec] = []
    for episode in manifest.episodes:
        for arm in Arm:
            runs.append(
                RunSpec(
                    run_index=len(runs),
                    arm=arm,
                    episode_index=episode.episode_index,
                )
            )
    return tuple(runs)

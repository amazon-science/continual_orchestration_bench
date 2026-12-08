# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.families import (
    CAMPAIGN,
    FINANCE,
    MEETING,
    SUPPORT,
)
from continual_orchestration_bench.models import (
    AUTHOR_MODEL_ID,
    EVALUATOR_MODEL_ID,
    Arm,
    PolicyVersion,
)
from continual_orchestration_bench.schedule import (
    build_full_manifest,
    build_paired_run_plan,
    build_smoke_manifest,
)


def test_smoke_is_40_episodes_per_arm_and_80_total_runs() -> None:
    manifest = build_smoke_manifest()
    plan = build_paired_run_plan(manifest)

    assert manifest.episode_count_per_arm == 40
    assert manifest.total_evaluated_runs == 80
    assert len(plan) == 80
    assert sum(run.arm == Arm.FLAT_STATELESS for run in plan) == 40
    assert sum(run.arm == Arm.FLAT_ICL for run in plan) == 40


def test_full_is_160_episodes_per_arm() -> None:
    manifest = build_full_manifest()

    assert manifest.episode_count_per_arm == 160
    assert manifest.total_evaluated_runs == 320


def test_every_smoke_round_contains_each_family_once() -> None:
    manifest = build_smoke_manifest()
    expected = {CAMPAIGN, MEETING, FINANCE, SUPPORT}

    for phase_index in range(5):
        for round_index in range(2):
            actual = {
                episode.family_id
                for episode in manifest.episodes
                if episode.phase_index == phase_index and episode.round_index == round_index
            }
            assert actual == expected


def test_shocks_accumulate_by_phase() -> None:
    manifest = build_smoke_manifest()
    active = {
        0: set(),
        1: {CAMPAIGN},
        2: {CAMPAIGN, MEETING},
        3: {CAMPAIGN, MEETING, FINANCE},
        4: {CAMPAIGN, MEETING, FINANCE, SUPPORT},
    }

    for episode in manifest.episodes:
        expected = (
            PolicyVersion.B if episode.family_id in active[episode.phase_index] else PolicyVersion.A
        )
        assert episode.policy_version == expected


def test_both_arms_receive_identical_episode_order() -> None:
    manifest = build_smoke_manifest()
    plan = build_paired_run_plan(manifest)

    stateless = [run.episode_index for run in plan if run.arm == Arm.FLAT_STATELESS]
    icl = [run.episode_index for run in plan if run.arm == Arm.FLAT_ICL]

    assert stateless == list(range(40))
    assert icl == stateless


def test_models_are_pinned_to_opus_5_and_sonnet_5() -> None:
    manifest = build_smoke_manifest()

    assert manifest.author_model_id == AUTHOR_MODEL_ID
    assert manifest.evaluator_model_id == EVALUATOR_MODEL_ID
    assert AUTHOR_MODEL_ID == "us.anthropic.claude-opus-5"
    assert EVALUATOR_MODEL_ID == "us.anthropic.claude-sonnet-5"


def test_schedule_is_seeded_and_reproducible() -> None:
    first = build_smoke_manifest(schedule_seed=123)
    second = build_smoke_manifest(schedule_seed=123)
    different = build_smoke_manifest(schedule_seed=456)

    first_order = [episode.family_id for episode in first.episodes]
    second_order = [episode.family_id for episode in second.episodes]
    different_order = [episode.family_id for episode in different.episodes]

    assert first_order == second_order
    assert first_order != different_order

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Serializable benchmark protocol models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

MANIFEST_SCHEMA = "continual-orchestration-bench.stream.v1"
AUTHOR_MODEL_ID = "us.anthropic.claude-opus-5"
EVALUATOR_MODEL_ID = "us.anthropic.claude-sonnet-5"


class Arm(str, Enum):
    """The two initial experimental conditions."""

    FLAT_STATELESS = "flat_stateless"
    FLAT_ICL = "flat_icl"


class PolicyVersion(str, Enum):
    """The stable and shocked policy regimes."""

    A = "A"
    B = "B"


@dataclass(frozen=True)
class TaskFamilySpec:
    """One AutomationBench-derived family in the continual stream."""

    family_id: str
    display_name: str
    domain: str
    seed_task_name: str
    core_mcps: tuple[str, ...]
    policy_surface: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "display_name": self.display_name,
            "domain": self.domain,
            "seed_task_name": self.seed_task_name,
            "core_mcps": list(self.core_mcps),
            "policy_surface": self.policy_surface,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class ShockSpec:
    """A machine-readable organizational policy transition."""

    shock_id: str
    family_id: str
    activation_phase: int
    policy_surface_service: str
    policy_surface_change: Mapping[str, Any]
    final_state_requirements: tuple[Mapping[str, Any], ...]
    newly_required_tools: tuple[str, ...]
    prohibited_outcomes: tuple[Mapping[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "shock_id": self.shock_id,
            "family_id": self.family_id,
            "activation_phase": self.activation_phase,
            "policy_surface_service": self.policy_surface_service,
            "policy_surface_change": dict(self.policy_surface_change),
            "final_state_requirements": [
                dict(requirement) for requirement in self.final_state_requirements
            ],
            "newly_required_tools": list(self.newly_required_tools),
            "prohibited_outcomes": [dict(outcome) for outcome in self.prohibited_outcomes],
        }


@dataclass(frozen=True)
class PhaseSpec:
    """One phase in the cumulative shock schedule."""

    phase_index: int
    newly_activated_family: str | None
    active_policy_b_families: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase_index": self.phase_index,
            "newly_activated_family": self.newly_activated_family,
            "active_policy_b_families": list(self.active_policy_b_families),
        }


@dataclass(frozen=True)
class EpisodeSpec:
    """One unique episode location in a frozen continual stream."""

    episode_index: int
    phase_index: int
    round_index: int
    position_in_round: int
    family_id: str
    family_variant_index: int
    policy_version: PolicyVersion
    episode_seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_index": self.episode_index,
            "phase_index": self.phase_index,
            "round_index": self.round_index,
            "position_in_round": self.position_in_round,
            "family_id": self.family_id,
            "family_variant_index": self.family_variant_index,
            "policy_version": self.policy_version.value,
            "episode_seed": self.episode_seed,
        }


@dataclass(frozen=True)
class RunSpec:
    """One model execution in the paired run plan."""

    run_index: int
    arm: Arm
    episode_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_index": self.run_index,
            "arm": self.arm.value,
            "episode_index": self.episode_index,
        }


@dataclass(frozen=True)
class StreamManifest:
    """Frozen schedule and benchmark semantics shared by both arms."""

    stream_name: str
    schedule_seed: int
    variants_per_family_per_phase: int
    families: tuple[TaskFamilySpec, ...]
    shocks: tuple[ShockSpec, ...]
    phases: tuple[PhaseSpec, ...]
    episodes: tuple[EpisodeSpec, ...]
    exposed_mcps: tuple[str, ...]
    author_model_id: str = AUTHOR_MODEL_ID
    evaluator_model_id: str = EVALUATOR_MODEL_ID
    schema: str = MANIFEST_SCHEMA

    @property
    def episode_count_per_arm(self) -> int:
        return len(self.episodes)

    @property
    def total_evaluated_runs(self) -> int:
        return len(self.episodes) * len(Arm)

    def validate(self) -> None:
        if self.schema != MANIFEST_SCHEMA:
            raise ValueError(f"Unsupported manifest schema: {self.schema}")
        if self.author_model_id != AUTHOR_MODEL_ID:
            raise ValueError("The author model must be pinned to Opus 5")
        if self.evaluator_model_id != EVALUATOR_MODEL_ID:
            raise ValueError("The evaluator model must be pinned to Sonnet 5")
        if self.variants_per_family_per_phase < 1:
            raise ValueError("At least one variant per family is required")

        family_ids = tuple(family.family_id for family in self.families)
        if len(family_ids) != len(set(family_ids)):
            raise ValueError("Family identifiers must be unique")
        if len(self.phases) != len(self.shocks) + 1:
            raise ValueError("Expected one baseline phase plus one per shock")
        if [phase.phase_index for phase in self.phases] != list(range(len(self.phases))):
            raise ValueError("Phase indices must be contiguous")
        if [episode.episode_index for episode in self.episodes] != list(range(len(self.episodes))):
            raise ValueError("Episode indices must be contiguous")

        expected_count = len(self.phases) * len(self.families) * self.variants_per_family_per_phase
        if len(self.episodes) != expected_count:
            raise ValueError(f"Expected {expected_count} episodes, got {len(self.episodes)}")

        for phase in self.phases:
            phase_episodes = [
                episode for episode in self.episodes if episode.phase_index == phase.phase_index
            ]
            for round_index in range(self.variants_per_family_per_phase):
                round_families = {
                    episode.family_id
                    for episode in phase_episodes
                    if episode.round_index == round_index
                }
                if round_families != set(family_ids):
                    raise ValueError(
                        f"Phase {phase.phase_index}, round {round_index} "
                        "must contain every family exactly once"
                    )
            for episode in phase_episodes:
                expected_policy = (
                    PolicyVersion.B
                    if episode.family_id in phase.active_policy_b_families
                    else PolicyVersion.A
                )
                if episode.policy_version != expected_policy:
                    raise ValueError(f"Episode {episode.episode_index} has the wrong policy")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema": self.schema,
            "stream_name": self.stream_name,
            "schedule_seed": self.schedule_seed,
            "variants_per_family_per_phase": (self.variants_per_family_per_phase),
            "episode_count_per_arm": self.episode_count_per_arm,
            "total_evaluated_runs": self.total_evaluated_runs,
            "author_model_id": self.author_model_id,
            "evaluator_model_id": self.evaluator_model_id,
            "exposed_mcps": list(self.exposed_mcps),
            "families": [family.to_dict() for family in self.families],
            "shocks": [shock.to_dict() for shock in self.shocks],
            "phases": [phase.to_dict() for phase in self.phases],
            "episodes": [episode.to_dict() for episode in self.episodes],
        }

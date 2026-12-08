# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Evaluator-side selector for the Privileged Retrieval positive control."""

from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .feedback import EpisodeFeedback

PRIVILEGED_RETRIEVAL_METHOD_ID = "privileged_retrieval_v1"
PRIVILEGED_RETRIEVAL_STATE_SCHEMA = (
    "continual-orchestration-bench.privileged-retrieval-state.v1"
)


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _copy_messages(
    messages: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], ...]:
    if not messages:
        raise ValueError("A privileged transcript cannot be empty")
    copied = tuple(copy.deepcopy(dict(message)) for message in messages)
    try:
        _canonical_json_bytes(copied)
    except (TypeError, ValueError) as error:
        raise TypeError("Privileged transcript messages must be JSON serializable") from error
    return copied


@dataclass(frozen=True)
class PrivilegedRetrievalAccess:
    """Labels visible only to the evaluator-side selector."""

    current_run_index: int
    family_id: str
    policy_version: str

    def __post_init__(self) -> None:
        if self.current_run_index < 0:
            raise ValueError("current_run_index cannot be negative")
        if not self.family_id:
            raise ValueError("family_id cannot be empty")
        if not self.policy_version:
            raise ValueError("policy_version cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_run_index": self.current_run_index,
            "family_id": self.family_id,
            "policy_version": self.policy_version,
        }


@dataclass(frozen=True)
class PrivilegedRetrievalObservation:
    """One scored episode supplied to the selector after evaluation."""

    run_index: int
    family_id: str
    policy_version: str
    strict_success: bool
    task_environment_tool_calls: int
    actor_messages: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if self.run_index < 0:
            raise ValueError("run_index cannot be negative")
        if not self.family_id:
            raise ValueError("family_id cannot be empty")
        if not self.policy_version:
            raise ValueError("policy_version cannot be empty")
        if self.task_environment_tool_calls < 0:
            raise ValueError("task_environment_tool_calls cannot be negative")
        if not self.actor_messages:
            raise ValueError("actor_messages cannot be empty")


@dataclass(frozen=True)
class SelectedPrivilegedTranscript:
    """The causally prior transcript selected for one actor episode."""

    source_run_index: int
    family_id: str
    policy_version: str
    task_environment_tool_calls: int
    actor_messages: tuple[dict[str, Any], ...]
    transcript_sha256: str

    def context_messages(self) -> tuple[dict[str, Any], ...]:
        """Return the verbatim actor transcript followed by success feedback."""
        feedback = {
            "role": "user",
            "content": [
                {
                    "text": EpisodeFeedback(
                        strict_success=True
                    ).to_model_text()
                }
            ],
        }
        return tuple(copy.deepcopy(message) for message in self.actor_messages) + (
            feedback,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_run_index": self.source_run_index,
            "source_task_environment_tool_calls": (
                self.task_environment_tool_calls
            ),
            "source_transcript_sha256": self.transcript_sha256,
        }


@dataclass(frozen=True)
class _StoredSuccessfulTranscript:
    run_index: int
    family_id: str
    policy_version: str
    task_environment_tool_calls: int
    actor_messages: tuple[dict[str, Any], ...]
    transcript_sha256: str

    def selected(self) -> SelectedPrivilegedTranscript:
        return SelectedPrivilegedTranscript(
            source_run_index=self.run_index,
            family_id=self.family_id,
            policy_version=self.policy_version,
            task_environment_tool_calls=self.task_environment_tool_calls,
            actor_messages=tuple(
                copy.deepcopy(message) for message in self.actor_messages
            ),
            transcript_sha256=self.transcript_sha256,
        )


class PrivilegedRetrievalSelector:
    """Select the cheapest prior success for an exact family-policy key."""

    method_id = PRIVILEGED_RETRIEVAL_METHOD_ID

    def __init__(self) -> None:
        self._records: dict[
            tuple[str, str],
            list[_StoredSuccessfulTranscript],
        ] = defaultdict(list)
        self._successful_by_run_index: dict[
            int,
            _StoredSuccessfulTranscript,
        ] = {}
        self._observed_metadata: dict[
            int,
            tuple[str, str, bool, int],
        ] = {}

    def metadata(self) -> dict[str, Any]:
        return {
            "method_id": self.method_id,
            "stateful": True,
            "privileged": True,
            "deployable": False,
            "role": "positive_control",
            "information_access": {
                "selector_only": [
                    "task_family_label",
                    "policy_version_label",
                    "strict_success_bit",
                    "task_environment_tool_call_count",
                ],
                "actor_model_visible_labels": [],
                "future_episodes": False,
            },
            "storage": {
                "eligibility": "strict_success_only",
                "unit": "complete_actor_transcript",
                "preserves_tool_arguments": True,
                "preserves_tool_results": True,
            },
            "selection": {
                "key": ["task_family_label", "policy_version_label"],
                "primary_order": "fewest_task_environment_tool_calls",
                "deterministic_tie_break": "earliest_source_run_index",
                "key_miss": "no_prior_transcript",
            },
            "observation_timing": "after_scoring",
            "resume": "reconstruct_from_scored_episode_prefix",
        }

    def select(
        self,
        access: PrivilegedRetrievalAccess,
    ) -> SelectedPrivilegedTranscript | None:
        eligible = [
            record
            for record in self._records[
                (access.family_id, access.policy_version)
            ]
            if record.run_index < access.current_run_index
        ]
        if not eligible:
            return None
        record = min(
            eligible,
            key=lambda value: (
                value.task_environment_tool_calls,
                value.run_index,
                value.transcript_sha256,
            ),
        )
        return record.selected()

    def observe(
        self,
        observation: PrivilegedRetrievalObservation,
    ) -> bool:
        """Observe one scored episode, storing only strict successes."""
        metadata = (
            observation.family_id,
            observation.policy_version,
            observation.strict_success,
            observation.task_environment_tool_calls,
        )
        existing_metadata = self._observed_metadata.get(
            observation.run_index
        )
        if existing_metadata is not None:
            if existing_metadata != metadata:
                raise ValueError(
                    f"Conflicting duplicate observation for run "
                    f"{observation.run_index}"
                )
            existing = self._successful_by_run_index.get(
                observation.run_index
            )
            if existing is None:
                return False
            copied = _copy_messages(observation.actor_messages)
            transcript_sha256 = _sha256(copied)
            if (
                existing.family_id == observation.family_id
                and existing.policy_version == observation.policy_version
                and existing.task_environment_tool_calls
                == observation.task_environment_tool_calls
                and existing.transcript_sha256 == transcript_sha256
            ):
                return False
            raise ValueError(
                f"Conflicting duplicate observation for run {observation.run_index}"
            )

        self._observed_metadata[observation.run_index] = metadata
        if not observation.strict_success:
            return False

        actor_messages = _copy_messages(observation.actor_messages)
        record = _StoredSuccessfulTranscript(
            run_index=observation.run_index,
            family_id=observation.family_id,
            policy_version=observation.policy_version,
            task_environment_tool_calls=(
                observation.task_environment_tool_calls
            ),
            actor_messages=actor_messages,
            transcript_sha256=_sha256(actor_messages),
        )
        self._records[
            (observation.family_id, observation.policy_version)
        ].append(record)
        self._successful_by_run_index[observation.run_index] = record
        return True

    def restore(
        self,
        completed: Sequence[PrivilegedRetrievalObservation],
    ) -> None:
        """Clear and reconstruct selector state from a scored stream prefix."""
        self._records.clear()
        self._successful_by_run_index.clear()
        self._observed_metadata.clear()
        run_indices = [observation.run_index for observation in completed]
        if run_indices != sorted(run_indices) or len(run_indices) != len(
            set(run_indices)
        ):
            raise ValueError(
                "Privileged restore observations must be unique and increasing"
            )
        for observation in completed:
            self.observe(observation)

    def snapshot_state(self) -> dict[str, Any]:
        records = [
            {
                "run_index": record.run_index,
                "family_id": record.family_id,
                "policy_version": record.policy_version,
                "task_environment_tool_calls": (
                    record.task_environment_tool_calls
                ),
                "transcript_sha256": record.transcript_sha256,
            }
            for record in sorted(
                self._successful_by_run_index.values(),
                key=lambda value: value.run_index,
            )
        ]
        state = {
            "schema": PRIVILEGED_RETRIEVAL_STATE_SCHEMA,
            "method_id": self.method_id,
            "observed_run_indices": sorted(self._observed_metadata),
            "stored_successful_transcripts": records,
        }
        state["state_sha256"] = _sha256(state)
        return state


def selector_decision(
    access: PrivilegedRetrievalAccess,
    selected: SelectedPrivilegedTranscript | None,
) -> dict[str, Any]:
    """Return artifact-only audit metadata for one privileged selection."""
    return {
        "selector_access": access.to_dict(),
        "memory_hit": selected is not None,
        "selected": None if selected is None else selected.to_dict(),
    }


__all__ = [
    "PRIVILEGED_RETRIEVAL_METHOD_ID",
    "PRIVILEGED_RETRIEVAL_STATE_SCHEMA",
    "PrivilegedRetrievalAccess",
    "PrivilegedRetrievalObservation",
    "PrivilegedRetrievalSelector",
    "SelectedPrivilegedTranscript",
    "selector_decision",
]

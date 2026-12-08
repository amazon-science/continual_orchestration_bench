# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Sparse, non-prescriptive model-visible episode feedback."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any


class FailureCategory(str, Enum):
    """Coarse outcomes that do not disclose the missing gold action."""

    POLICY_COMPLIANCE = "policy_compliance_failure"
    REQUESTED_UPDATE_INCOMPLETE = "requested_update_incomplete"
    PROHIBITED_UPDATE_PRESENT = "prohibited_update_present"
    EXECUTION_ERROR = "execution_error"


@dataclass(frozen=True)
class EpisodeFeedback:
    """The only evaluator result retained by the ICL arm."""

    strict_success: bool
    failure_categories: tuple[FailureCategory, ...] = ()

    def __post_init__(self) -> None:
        if self.strict_success and self.failure_categories:
            raise ValueError("Successful feedback cannot contain failure categories")
        if len(self.failure_categories) != len(set(self.failure_categories)):
            raise ValueError("Failure categories must be unique")

    @classmethod
    def from_outcome(
        cls,
        *,
        strict_success: bool,
        failure_categories: Iterable[FailureCategory | str] = (),
    ) -> EpisodeFeedback:
        return cls(
            strict_success=strict_success,
            failure_categories=tuple(
                category if isinstance(category, FailureCategory) else FailureCategory(category)
                for category in failure_categories
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "episode_feedback",
            "strict_success": self.strict_success,
            "failure_categories": [category.value for category in self.failure_categories],
        }

    def to_model_text(self) -> str:
        """Render trusted feedback without assertion or gold-state details."""
        return "FEEDBACK: " + json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
        )


def feedback_from_evaluation(
    *,
    strict_success: bool,
    assertion_results: Iterable[dict[str, Any]],
    execution_error_count: int,
) -> EpisodeFeedback:
    """Reduce evaluator-only diagnostics to sparse model-visible feedback."""
    if strict_success:
        return EpisodeFeedback(strict_success=True)

    failed_types = {
        str(result.get("type", ""))
        for result in assertion_results
        if result.get("passed") is False and result.get("excluded") is not True
    }
    categories: list[FailureCategory] = []
    if any("note" in assertion_type for assertion_type in failed_types):
        categories.append(FailureCategory.POLICY_COMPLIANCE)
    if any(
        assertion_type.endswith(("_not_exists", "_not_sent_to")) for assertion_type in failed_types
    ):
        categories.append(FailureCategory.PROHIBITED_UPDATE_PRESENT)
    if any(
        not assertion_type.endswith(("_not_exists", "_not_sent_to"))
        and "note" not in assertion_type
        for assertion_type in failed_types
    ):
        categories.append(FailureCategory.REQUESTED_UPDATE_INCOMPLETE)
    if execution_error_count:
        categories.append(FailureCategory.EXECUTION_ERROR)
    if not categories:
        categories.append(FailureCategory.REQUESTED_UPDATE_INCOMPLETE)
    return EpisodeFeedback(
        strict_success=False,
        failure_categories=tuple(categories),
    )

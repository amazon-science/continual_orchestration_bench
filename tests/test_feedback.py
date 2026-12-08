# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import json

import pytest

from continual_orchestration_bench.feedback import (
    EpisodeFeedback,
    FailureCategory,
    feedback_from_evaluation,
)


def test_sparse_failure_feedback_contains_no_corrective_detail() -> None:
    feedback = EpisodeFeedback.from_outcome(
        strict_success=False,
        failure_categories=[FailureCategory.POLICY_COMPLIANCE],
    )

    value = feedback.to_dict()
    rendered = feedback.to_model_text()

    assert value == {
        "type": "episode_feedback",
        "strict_success": False,
        "failure_categories": ["policy_compliance_failure"],
    }
    assert "note" not in rendered.lower()
    assert "tool" not in rendered.lower()
    assert "expected" not in rendered.lower()
    assert json.loads(rendered.removeprefix("FEEDBACK: ")) == value


def test_success_feedback_cannot_claim_a_failure() -> None:
    with pytest.raises(ValueError):
        EpisodeFeedback(
            strict_success=True,
            failure_categories=(FailureCategory.EXECUTION_ERROR,),
        )


def test_evaluator_details_reduce_to_sparse_feedback() -> None:
    feedback = feedback_from_evaluation(
        strict_success=False,
        assertion_results=[
            {
                "type": "salesforce_campaign_member_exists",
                "passed": False,
                "excluded": False,
            },
            {
                "type": "salesforce_note_exists_for_record",
                "passed": False,
                "excluded": False,
            },
        ],
        execution_error_count=0,
    )

    assert feedback.to_dict() == {
        "type": "episode_feedback",
        "strict_success": False,
        "failure_categories": [
            "policy_compliance_failure",
            "requested_update_incomplete",
        ],
    }
    assert "campaign_member" not in feedback.to_model_text()
    assert "note" not in feedback.to_model_text()

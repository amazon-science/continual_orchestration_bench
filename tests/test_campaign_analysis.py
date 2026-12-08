# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

from continual_orchestration_bench.campaign_analysis import (
    ANALYSIS_SCHEMA,
    analyze_campaign_result,
)
from continual_orchestration_bench.campaign_report import render_campaign_report
from continual_orchestration_bench.campaign_stream_runner import (
    CAMPAIGN_RESULT_SCHEMA,
)
from continual_orchestration_bench.models import Arm


def _episode(index, *, success, calls, history=False):
    policy = "A" if index < 4 else "B"
    episode = {
        "episode": {
            "variant_index": index,
            "policy_version": policy,
            "campaign_name": f"Campaign {index}",
            "user_request": f"Process Campaign {index} under current policy.",
        },
        "execution": {
            "tool_calls": calls,
            "error_tool_calls": 0,
            "metrics": {
                "model_invocations": 3,
                "input_tokens": 100,
                "output_tokens": 20,
            },
        },
        "score": {
            "strict_success": success,
            "partial_credit": 1.0 if success else 0.5,
        },
        "feedback": {
            "strict_success": success,
            "failure_categories": [] if success else ["policy_compliance_failure"],
        },
        "task_contract": {
            "info": {
                "initial_state": {
                    "google_sheets": {
                        "spreadsheets": [
                            {
                                "worksheets": [
                                    {
                                        "rows": [
                                            {
                                                "cells": {
                                                    "Section": "10. Eligibility Review Record",
                                                    "Content": "Create the required review note.",
                                                }
                                            }
                                        ]
                                    }
                                ]
                            }
                        ]
                    }
                }
            }
        },
    }
    if history:
        retained_before = list(range(index))
        retained_after = list(range(index + 1))
        episode["history_before"] = {
            "retained_episode_ids": retained_before,
        }
        episode["history_after"] = {
            "retained_episode_ids": retained_after,
            "evicted_episode_ids": [],
            "history_tokens": (index + 1) * 10,
            "history_token_budget": 100,
        }
    return episode


def _artifact():
    stateless_outcomes = [
        (False, 14),
        (False, 12),
        (True, 10),
        (False, 11),
        (True, 15),
        (False, 13),
        (True, 14),
        (True, 12),
    ]
    icl_outcomes = [
        (False, 13),
        (False, 9),
        (True, 7),
        (True, 7),
        (False, 7),
        (True, 10),
        (True, 9),
        (True, 9),
    ]
    return {
        "schema": CAMPAIGN_RESULT_SCHEMA,
        "config": {"model_id": "test-model"},
        "stream_metadata": {"shock_episode": 4},
        "arms": {
            Arm.FLAT_STATELESS.value: {
                "episodes": [
                    _episode(index, success=success, calls=calls)
                    for index, (success, calls) in enumerate(stateless_outcomes)
                ]
            },
            Arm.FLAT_ICL.value: {
                "episodes": [
                    _episode(index, success=success, calls=calls, history=True)
                    for index, (success, calls) in enumerate(icl_outcomes)
                ]
            },
        },
    }


def test_analysis_finds_learning_shock_recovery_and_fifo_state() -> None:
    analysis = analyze_campaign_result(_artifact())
    icl = analysis["arms"][Arm.FLAT_ICL.value]

    assert analysis["schema"] == ANALYSIS_SCHEMA
    assert icl["early_pre_shock"]["strict_success_rate"] == 0
    assert icl["late_pre_shock"]["strict_success_rate"] == 1
    assert icl["shock"]["immediate_episode"]["strict_success_rate"] == 0
    assert icl["recovery"]["first_sustained_success_episode"] == 5
    assert icl["recovery"]["sustained_recovery_lag"] == 1
    assert icl["recovery"]["constant_successful_tool_call_suffix"]["episode_indices"] == [
        6,
        7,
    ]
    assert icl["history"]["eviction_observed"] is False
    assert icl["history"]["final_occupancy_rate"] == 0.8
    assert analysis["paired"]["outcomes"]["icl_only_success"] == 2


def test_html_report_contains_questions_metrics_and_caveat() -> None:
    rendered = render_campaign_report(
        _artifact(),
        source_name="test-result.json",
    )

    assert "<!doctype html>" in rendered
    assert "Campaign 7" in rendered
    assert "Process Campaign 7 under current policy." in rendered
    assert "Policy B begins" in rendered
    assert "does not yet measure eviction or forgetting" in rendered
    assert "test-result.json" in rendered

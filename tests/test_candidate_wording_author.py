# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

import pytest

from continual_orchestration_bench.annual_review import (
    build_continual_annual_review_surfaces,
)
from continual_orchestration_bench.calendar_conflict import (
    build_continual_calendar_conflict_surfaces,
)
from continual_orchestration_bench.candidate_wording_author import (
    CANDIDATE_WORDING_FAMILIES,
    CANDIDATE_WORDING_TOOL_NAME,
    BedrockCandidateWordingAuthor,
    freeze_candidate_wording,
    load_candidate_wording,
)
from continual_orchestration_bench.cli import build_parser
from continual_orchestration_bench.models import AUTHOR_MODEL_ID
from continual_orchestration_bench.refund_processing import (
    build_continual_refund_surfaces,
)


def _requests() -> dict[str, tuple[str, ...]]:
    templates = {
        "refund_processing": (
            "Using current internal guidance, process refund ticket queue batch "
            "{index}, verify source orders, complete required customer or finance "
            "routes, record every decision, and report final totals."
        ),
        "calendar_conflict_resolution": (
            "Under current internal guidance, resolve assigned meeting conflict "
            "{index}, preserve the winning record, change only the lower-priority "
            "record, complete required communications, and report the resolution."
        ),
        "annual_review_initiation": (
            "Using current internal guidance, initiate annual review {index} for "
            "the largest eligible department, resolve authoritative evidence, "
            "and complete every required cross-system launch artifact and notice."
        ),
    }
    return {
        family_id: tuple(
            templates[family_id].format(index=index)
            for index in range(16)
        )
        for family_id in CANDIDATE_WORDING_FAMILIES
    }


class FakeAuthorRuntime:
    def __init__(self) -> None:
        self.calls = []

    def converse(self, **request):
        self.calls.append(copy.deepcopy(request))
        requests = _requests()
        family_id = CANDIDATE_WORDING_FAMILIES[len(self.calls) - 1]
        episodes = [
            {
                "episode_index": episode_index,
                "request": text,
            }
            for episode_index, text in reversed(
                list(enumerate(requests[family_id]))
            )
        ]
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "candidate-author-1",
                                "name": CANDIDATE_WORDING_TOOL_NAME,
                                "input": {"episodes": episodes},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
        }


def test_candidate_author_is_structured_and_round_trips(tmp_path) -> None:
    fake = FakeAuthorRuntime()
    artifact = BedrockCandidateWordingAuthor(
        bedrock_runtime=fake,
    ).author()

    assert artifact.author_model_id == AUTHOR_MODEL_ID
    assert artifact.requests_by_family == _requests()
    assert len(fake.calls) == 3
    assert all(
        call["toolConfig"]["toolChoice"]["tool"]["name"]
        == CANDIDATE_WORDING_TOOL_NAME
        for call in fake.calls
    )
    path = tmp_path / "candidate-wording.json"
    freeze_candidate_wording(artifact, path)
    assert load_candidate_wording(path) == artifact


def test_candidate_author_rejects_non_opus_model() -> None:
    with pytest.raises(ValueError, match="Opus 5"):
        BedrockCandidateWordingAuthor(
            model_id="not-opus",
            bedrock_runtime=FakeAuthorRuntime(),
        )


def test_candidate_author_cli_requires_paid_call_acknowledgement() -> None:
    args = build_parser().parse_args(["author-candidate-wording"])

    with pytest.raises(SystemExit, match="without --run-bedrock"):
        args.handler(args)


def test_frozen_opus_wording_is_used_by_expanded_compilers() -> None:
    artifact = load_candidate_wording()
    builders = {
        "refund_processing": build_continual_refund_surfaces,
        "calendar_conflict_resolution": (
            build_continual_calendar_conflict_surfaces
        ),
        "annual_review_initiation": (
            build_continual_annual_review_surfaces
        ),
    }

    assert artifact.author_model_id == AUTHOR_MODEL_ID
    for family_id, builder in builders.items():
        assert tuple(
            surface.request for surface in builder()
        ) == artifact.requests_for(family_id)

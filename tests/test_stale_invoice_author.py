# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy
import json

import pytest

from continual_orchestration_bench.cli import build_parser
from continual_orchestration_bench.stale_invoice import (
    build_continual_stale_invoice_surfaces,
    compile_continual_stale_invoice_stream,
    continual_stale_invoice_stream_manifest,
)
from continual_orchestration_bench.stale_invoice_author import (
    DEFAULT_STALE_INVOICE_WORDING,
    STALE_INVOICE_WORDING_TOOL_NAME,
    BedrockStaleInvoiceWordingAuthor,
    freeze_stale_invoice_wording,
    load_stale_invoice_wording,
)


def _requests() -> list[str]:
    team_names = (
        "North",
        "South",
        "East",
        "West",
        "Central",
        "Coastal",
        "Metro",
        "Regional",
        "Enterprise",
        "Commercial",
        "Strategic",
        "Growth",
        "Direct",
        "Partner",
        "National",
        "Field",
    )
    return [
        (
            f"Using the latest internal guidance, review the {team_name} team's "
            "assigned overdue invoice batch, complete all and only authorized "
            "invoice actions, send every required owner notification, and report "
            "completed outcomes in the billing channel."
        )
        for team_name in team_names
    ]


class FakeAuthorRuntime:
    def __init__(self, requests: list[str]) -> None:
        self.requests = requests
        self.calls = []

    def converse(self, **request):
        self.calls.append(copy.deepcopy(request))
        episodes = [
            {"episode_index": index, "request": text}
            for index, text in enumerate(self.requests)
        ]
        episodes.reverse()
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "stale-author-1",
                                "name": STALE_INVOICE_WORDING_TOOL_NAME,
                                "input": {"episodes": episodes},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
        }


def test_opus_authoring_is_structured_request_only_and_round_trips(tmp_path) -> None:
    fake = FakeAuthorRuntime(_requests())
    artifact = BedrockStaleInvoiceWordingAuthor(
        bedrock_runtime=fake,
    ).author()

    assert artifact.requests == tuple(_requests())
    assert len(artifact.requests_sha256) == 64
    assert (
        fake.calls[0]["toolConfig"]["toolChoice"]["tool"]["name"]
        == STALE_INVOICE_WORDING_TOOL_NAME
    )
    rendered_tool = str(fake.calls[0]["toolConfig"]["tools"])
    assert "customer_names" not in rendered_tool
    assert "policy_b_pending_slots" not in rendered_tool
    assert "assertions" not in rendered_tool

    path = tmp_path / "wording.json"
    freeze_stale_invoice_wording(artifact, path)
    assert load_stale_invoice_wording(path) == artifact


def test_authored_wording_cannot_change_compiled_semantics() -> None:
    reference_surfaces = build_continual_stale_invoice_surfaces()
    authored_surfaces = build_continual_stale_invoice_surfaces(_requests())
    reference = compile_continual_stale_invoice_stream(reference_surfaces)
    authored = compile_continual_stale_invoice_stream(authored_surfaces)

    for before, after in zip(reference, authored, strict=True):
        assert before.surface.request != after.surface.request
        assert before.task["info"] == after.task["info"]
        assert before.task["prompt"][0] == after.task["prompt"][0]
        assert before.task["prompt"][-1] != after.task["prompt"][-1]
        assert "all and only authorized invoice actions" in after.user_request
        assert (
            "notify an assigned sales owner only after a successful void"
            in after.user_request
        )
        assert before.invoice_ids == after.invoice_ids
        assert before.doc_numbers == after.doc_numbers
        assert before.expected_void_slots == after.expected_void_slots
        assert before.pending_approval_slots == after.pending_approval_slots
        assert before.expected_gold_tool_calls == after.expected_gold_tool_calls


def test_author_cli_requires_paid_call_acknowledgement() -> None:
    args = build_parser().parse_args(
        ["author-stale-invoice-continual-wording"]
    )

    with pytest.raises(SystemExit, match="without --run-bedrock"):
        args.handler(args)


def test_frozen_opus_wording_and_manifest_match_compiler() -> None:
    artifact = load_stale_invoice_wording()
    manifest_path = DEFAULT_STALE_INVOICE_WORDING.with_name("continual_8x8.json")
    frozen_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert artifact.author_model_id.endswith("claude-opus-5")
    assert frozen_manifest == continual_stale_invoice_stream_manifest()

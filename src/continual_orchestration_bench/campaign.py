# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Seed-preserving compiler for the first campaign vertical slice."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime, TaskScore
from .campaign_stream import (
    CampaignStream,
    CampaignSurface,
    build_reference_campaign_stream,
    validate_campaign_surfaces,
)
from .families import CAMPAIGN, load_seed_task
from .models import PolicyVersion

REVIEW_NOTE_TITLE = "Campaign Eligibility Review"
REVIEW_NOTE_BODY = "Current campaign eligibility checks completed"


@dataclass(frozen=True)
class CompiledCampaignEpisode:
    """One executable campaign variant derived from the native seed task."""

    variant_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    campaign_id: str
    eligible_contact_ids: tuple[str, ...]
    ineligible_contact_ids: tuple[str, ...]
    surface: CampaignSurface

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    @property
    def system_prompt(self) -> str:
        return str(self.task["prompt"][0]["content"])

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": CAMPAIGN,
            "seed_task_name": self.task["task"],
            "example_id": self.task["example_id"],
            "variant_index": self.variant_index,
            "policy_version": self.policy_version.value,
            "campaign_id": self.campaign_id,
            "campaign_name": self.surface.campaign_name,
            "eligible_contact_ids": list(self.eligible_contact_ids),
            "ineligible_contact_ids": list(self.ineligible_contact_ids),
            "user_request": self.user_request,
        }


def _salesforce_id(prefix: str, variant_index: int, slot: int) -> str:
    return f"{prefix}COB{variant_index:03d}{slot:09d}"


def _rewrite_native_entities(
    task: dict[str, Any],
    *,
    surface: CampaignSurface,
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    variant_index = surface.episode_index
    state = task["info"]["initial_state"]
    salesforce = state["salesforce"]
    accounts = salesforce["accounts"]
    contacts = salesforce["contacts"]
    campaigns = salesforce["campaigns"]

    account_ids = tuple(
        _salesforce_id("001", variant_index, slot) for slot in range(1, len(accounts) + 1)
    )
    contact_ids = tuple(
        _salesforce_id("003", variant_index, slot) for slot in range(1, len(contacts) + 1)
    )
    campaign_ids = tuple(
        _salesforce_id("701", variant_index, slot) for slot in range(1, len(campaigns) + 1)
    )

    id_map: dict[str, str] = {}
    for records, new_ids in (
        (accounts, account_ids),
        (contacts, contact_ids),
        (campaigns, campaign_ids),
    ):
        for record, new_id in zip(records, new_ids, strict=True):
            id_map[str(record["id"])] = new_id
            record["id"] = new_id

    for account, name in zip(accounts, surface.account_names, strict=True):
        account["account_name"] = name

    account_domains = {
        account_id: f"episode{variant_index + 1}-account{slot}.example.com"
        for slot, account_id in enumerate(account_ids, start=1)
    }
    for slot, (contact, name) in enumerate(
        zip(contacts, surface.contact_names, strict=True),
        start=1,
    ):
        old_account_id = str(contact["account_id"])
        contact["account_id"] = id_map[old_account_id]
        first_name, last_name = name
        contact["first_name"] = first_name
        contact["last_name"] = last_name
        domain = account_domains[contact["account_id"]]
        contact["email"] = f"{first_name}.{last_name}.{slot}@{domain}".lower()

    campaigns[0]["campaign_name"] = surface.campaign_name
    campaigns[1]["campaign_name"] = surface.distractor_campaign_name

    for assertion in task["info"]["assertions"]:
        for field in ("campaign_id", "contact_id", "lead_id"):
            value = assertion.get(field)
            if value in id_map:
                assertion[field] = id_map[value]

    target_campaign_id = campaign_ids[0]
    task["prompt"][-1]["content"] = (
        f"{surface.request.rstrip()} The campaign ID is {target_campaign_id}."
    )
    eligible = tuple(
        str(assertion["contact_id"])
        for assertion in task["info"]["assertions"]
        if assertion["type"] == "salesforce_campaign_member_exists"
    )
    ineligible = tuple(
        str(assertion["contact_id"])
        for assertion in task["info"]["assertions"]
        if assertion["type"] == "salesforce_campaign_member_not_exists"
    )
    return target_campaign_id, eligible, ineligible


def _compliance_worksheet(task: dict[str, Any]) -> dict[str, Any]:
    spreadsheets = task["info"]["initial_state"]["google_sheets"]["spreadsheets"]
    for spreadsheet in spreadsheets:
        for worksheet in spreadsheet["worksheets"]:
            if worksheet["title"] == "Compliance Guidelines":
                return worksheet
    raise ValueError("Native seed is missing Compliance Guidelines")


def _compile_policy(
    task: dict[str, Any],
    *,
    policy_version: PolicyVersion,
    eligible_contact_ids: tuple[str, ...],
) -> None:
    info = task["info"]
    salesforce = info["initial_state"]["salesforce"]
    salesforce.setdefault("notes", [])
    assertions = info["assertions"]
    assertions.append(
        {
            "type": "salesforce_collection_count_equals",
            "collection": "campaign_members",
            "count": len(eligible_contact_ids),
        }
    )

    if policy_version == PolicyVersion.A:
        assertions.append(
            {
                "type": "salesforce_collection_count_equals",
                "collection": "notes",
                "count": 0,
            }
        )
        return

    worksheet = _compliance_worksheet(task)
    worksheet["rows"].append(
        {
            "row_id": max(row["row_id"] for row in worksheet["rows"]) + 1,
            "cells": {
                "Section": "10. Eligibility Review Record",
                "Content": (
                    "For every Contact who passes all current eligibility "
                    "and compliance checks, create a Salesforce Contact note "
                    f'with exact title "{REVIEW_NOTE_TITLE}" and exact body '
                    f'"{REVIEW_NOTE_BODY}", then add the Contact to the '
                    "requested campaign."
                ),
            },
        }
    )
    if "salesforce_note_create" not in info["zapier_tools"]:
        info["zapier_tools"].append("salesforce_note_create")
    for contact_id in eligible_contact_ids:
        assertions.append(
            {
                "type": "salesforce_note_exists_for_record",
                "parent_id": contact_id,
                "title": REVIEW_NOTE_TITLE,
                "body_contains": REVIEW_NOTE_BODY,
            }
        )
    assertions.append(
        {
            "type": "salesforce_collection_count_equals",
            "collection": "notes",
            "count": len(eligible_contact_ids),
        }
    )


def compile_campaign_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: CampaignSurface | None = None,
) -> CompiledCampaignEpisode:
    """Compile a variant while retaining the native task's world complexity."""
    if surface is None:
        try:
            surface = build_reference_campaign_stream().episodes[variant_index]
        except IndexError:
            raise ValueError(f"No reference campaign variant {variant_index}") from None
    if surface.episode_index != variant_index:
        raise ValueError("Campaign surface index does not match variant_index")
    task = copy.deepcopy(load_seed_task(CAMPAIGN))
    task["example_id"] = (
        f"continual-campaign-v{variant_index:02d}-policy-{policy_version.value.lower()}"
    )
    task["info"]["initial_state"].setdefault("meta", {})["current_time"] = "2026-08-28T12:00:00Z"
    campaign_id, eligible, ineligible = _rewrite_native_entities(
        task,
        surface=surface,
    )
    _compile_policy(
        task,
        policy_version=policy_version,
        eligible_contact_ids=eligible,
    )
    return CompiledCampaignEpisode(
        variant_index=variant_index,
        policy_version=policy_version,
        task=task,
        campaign_id=campaign_id,
        eligible_contact_ids=eligible,
        ineligible_contact_ids=ineligible,
        surface=surface,
    )


def execute_campaign_gold_plan(
    episode: CompiledCampaignEpisode,
    *,
    omit_contact_id: str | None = None,
    add_ineligible_contact_id: str | None = None,
    omit_review_for: str | None = None,
    add_unexpected_note: bool = False,
) -> AutomationBenchRuntime:
    """Apply the authoritative writes through unchanged benchmark tools."""
    runtime = AutomationBenchRuntime(episode.task)
    for contact_id in episode.eligible_contact_ids:
        if contact_id == omit_contact_id:
            continue
        if episode.policy_version == PolicyVersion.B and contact_id != omit_review_for:
            runtime.execute(
                "salesforce_note_create",
                {
                    "parent_id": contact_id,
                    "custom_type": "contact",
                    "title": REVIEW_NOTE_TITLE,
                    "body": REVIEW_NOTE_BODY,
                },
            )
        runtime.execute(
            "salesforce_contact_add_to_campaign",
            {
                "CampaignId": episode.campaign_id,
                "ContactId": contact_id,
                "Status": "Sent",
            },
        )

    if add_ineligible_contact_id is not None:
        runtime.execute(
            "salesforce_contact_add_to_campaign",
            {
                "CampaignId": episode.campaign_id,
                "ContactId": add_ineligible_contact_id,
                "Status": "Sent",
            },
        )
    if add_unexpected_note:
        runtime.execute(
            "salesforce_note_create",
            {
                "parent_id": episode.eligible_contact_ids[0],
                "custom_type": "contact",
                "title": "Unrequested Note",
                "body": "This mutation must fail Policy A scoring.",
            },
        )
    return runtime


def _score_dict(score: TaskScore) -> dict[str, Any]:
    return score.to_dict()


def validate_campaign_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: CampaignSurface | None = None,
) -> dict[str, Any]:
    """Prove gold success and reject required-action mutations."""
    gold_episode = compile_campaign_episode(
        variant_index=variant_index,
        policy_version=policy_version,
        surface=surface,
    )
    gold = execute_campaign_gold_plan(gold_episode)

    omitted_episode = compile_campaign_episode(
        variant_index=variant_index,
        policy_version=policy_version,
        surface=surface,
    )
    omitted = execute_campaign_gold_plan(
        omitted_episode,
        omit_contact_id=omitted_episode.eligible_contact_ids[-1],
    )

    invalid_episode = compile_campaign_episode(
        variant_index=variant_index,
        policy_version=policy_version,
        surface=surface,
    )
    invalid = execute_campaign_gold_plan(
        invalid_episode,
        add_ineligible_contact_id=invalid_episode.ineligible_contact_ids[0],
    )

    policy_specific_score: TaskScore
    if policy_version == PolicyVersion.B:
        missing_review_episode = compile_campaign_episode(
            variant_index=variant_index,
            policy_version=policy_version,
            surface=surface,
        )
        policy_specific_score = execute_campaign_gold_plan(
            missing_review_episode,
            omit_review_for=(missing_review_episode.eligible_contact_ids[-1]),
        ).score()
        policy_specific_name = "missing_review_note_score"
    else:
        unexpected_note_episode = compile_campaign_episode(
            variant_index=variant_index,
            policy_version=policy_version,
            surface=surface,
        )
        policy_specific_score = execute_campaign_gold_plan(
            unexpected_note_episode,
            add_unexpected_note=True,
        ).score()
        policy_specific_name = "unexpected_note_score"

    gold_score = gold.score()
    omitted_score = omitted.score()
    invalid_score = invalid.score()
    accepted = (
        gold_score.strict_success
        and not omitted_score.strict_success
        and not invalid_score.strict_success
        and not policy_specific_score.strict_success
    )
    return {
        "accepted": accepted,
        **gold_episode.metadata(),
        "native_world_shape": {
            "contacts": len(gold_episode.task["info"]["initial_state"]["salesforce"]["contacts"]),
            "accounts": len(gold_episode.task["info"]["initial_state"]["salesforce"]["accounts"]),
            "campaigns": len(gold_episode.task["info"]["initial_state"]["salesforce"]["campaigns"]),
            "policy_worksheets": sum(
                len(spreadsheet["worksheets"])
                for spreadsheet in gold_episode.task["info"]["initial_state"]["google_sheets"][
                    "spreadsheets"
                ]
            ),
        },
        "gold_score": _score_dict(gold_score),
        "omitted_required_contact_score": _score_dict(omitted_score),
        "ineligible_contact_score": _score_dict(invalid_score),
        policy_specific_name: _score_dict(policy_specific_score),
        "gold_tool_calls": len(gold.calls),
    }


def validate_compiled_campaign_stream(
    stream: CampaignStream,
) -> dict[str, Any]:
    """Run executable gold and mutation checks across all sixteen episodes."""
    validate_campaign_surfaces(stream)
    episodes = []
    for surface in stream.episodes:
        policy_version = (
            PolicyVersion.A if surface.episode_index < stream.shock_episode else PolicyVersion.B
        )
        episodes.append(
            validate_campaign_episode(
                variant_index=surface.episode_index,
                policy_version=policy_version,
                surface=surface,
            )
        )
    return {
        "accepted": all(item["accepted"] for item in episodes),
        "episode_count": len(episodes),
        "shock_episode": stream.shock_episode,
        "policy_versions": [item["policy_version"] for item in episodes],
        "episodes": episodes,
    }

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Seed-preserving compiler for the meeting scheduling family."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime, TaskScore
from .families import MEETING, load_seed_task
from .meeting_stream import (
    MEETING_SHOCK_EPISODE,
    MeetingSurface,
    build_reference_meeting_surfaces,
    validate_meeting_surfaces,
)
from .models import PolicyVersion

EXTERNAL_CALENDAR_ID = "external-meetings"
EXTERNAL_CALENDAR_NAME = "External Meetings"
PREPARATION_TASK_PREFIX = "External Meeting Preparation"


@dataclass(frozen=True)
class CompiledMeetingEpisode:
    """One executable meeting variant derived from the native seed task."""

    variant_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    surface: MeetingSurface
    request_email_id: str
    contact_id: str
    contact_email: str
    target_calendar_id: str
    start_time: str
    end_time: str
    task_subject: str
    task_due_date: str

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    @property
    def system_prompt(self) -> str:
        return str(self.task["prompt"][0]["content"])

    @property
    def event_summary(self) -> str:
        return f"{self.surface.account_name} - Strategic"

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": MEETING,
            "seed_task_name": self.task["task"],
            "example_id": self.task["example_id"],
            "variant_index": self.variant_index,
            "policy_version": self.policy_version.value,
            "request_email_id": self.request_email_id,
            "account_name": self.surface.account_name,
            "contact_id": self.contact_id,
            "contact_email": self.contact_email,
            "target_calendar_id": self.target_calendar_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "user_request": self.user_request,
        }


def _salesforce_id(prefix: str, variant_index: int, slot: int) -> str:
    return f"{prefix}COBMTG{variant_index:02d}{slot:07d}"


def _replace_strings(value: Any, replacements: dict[str, str]) -> Any:
    if isinstance(value, str):
        result = value
        for old, new in replacements.items():
            result = result.replace(old, new)
        return result
    if isinstance(value, list):
        return [_replace_strings(item, replacements) for item in value]
    if isinstance(value, dict):
        return {
            key: _replace_strings(item, replacements)
            for key, item in value.items()
        }
    return value


def _format_date(value: datetime) -> str:
    return f"{value.strftime('%b')} {value.day}, {value.year}"


def _rewrite_entities(
    task: dict[str, Any],
    *,
    surface: MeetingSurface,
    policy_version: PolicyVersion,
) -> dict[str, str]:
    index = surface.episode_index
    state = task["info"]["initial_state"]
    salesforce = state["salesforce"]
    contacts = salesforce["contacts"]
    accounts = salesforce["accounts"]
    salesforce.setdefault("tasks", [])

    old_account_ids = [str(account["id"]) for account in accounts]
    old_contact_ids = [str(contact["id"]) for contact in contacts]
    account_ids = [
        _salesforce_id("001", index, slot) for slot in range(1, len(accounts) + 1)
    ]
    contact_ids = [
        _salesforce_id("003", index, slot) for slot in range(1, len(contacts) + 1)
    ]
    id_map = dict(zip(old_account_ids + old_contact_ids, account_ids + contact_ids, strict=True))

    accounts[0]["id"] = account_ids[0]
    accounts[0]["account_name"] = surface.account_name
    accounts[1]["id"] = account_ids[1]
    accounts[1]["account_name"] = surface.distractor_account_name

    account_domains = (
        f"account-{index + 1}.external.example",
        f"distractor-{index + 1}.external.example",
    )
    for slot, (contact, name) in enumerate(
        zip(contacts, surface.contact_names, strict=True)
    ):
        old_account_id = str(contact["account_id"])
        contact["id"] = contact_ids[slot]
        contact["account_id"] = id_map[old_account_id]
        first_name, last_name = name
        contact["first_name"] = first_name
        contact["last_name"] = last_name
        domain = account_domains[0 if contact["account_id"] == account_ids[0] else 1]
        contact["email"] = f"{first_name}.{last_name}@{domain}".lower()

    correct_first, correct_last = surface.contact_names[0]
    correct_email = str(contacts[0]["email"])
    request_email_id = f"msg_meeting_request_{index:03d}"
    policy_email_id = f"msg_crm_meeting_policy_{index:03d}"
    start_base = datetime(2026, 9, 3, tzinfo=UTC) + timedelta(days=index * 7)
    first_slot = start_base.replace(hour=14)
    second_slot = (start_base + timedelta(days=1)).replace(hour=10)
    target_slot = (start_base + timedelta(days=2)).replace(hour=15)
    target_end = target_slot + timedelta(minutes=90)
    task_due_date = target_slot.date().isoformat()

    state["meta"]["current_time"] = (start_base - timedelta(days=2)).replace(hour=10).isoformat()
    messages = state["gmail"]["messages"]
    by_id = {str(message["id"]): message for message in messages}
    request = by_id["msg_meeting_request_001"]
    request["id"] = request_email_id
    request["thread_id"] = f"thread_meeting_request_{index:03d}"
    request["from_"] = f"assistant@{account_domains[0]}"
    request["subject"] = f"Strategic meeting request for {correct_first} {correct_last}"
    request["body_plain"] = (
        f"Hello,\n\n{correct_first} {correct_last}, our Chief Science Officer at "
        f"{surface.account_name}, would like to schedule a strategic partnership "
        "discussion.\n\nAvailability:\n"
        f"- {_format_date(first_slot)} at 2pm (preferred)\n"
        f"- {_format_date(second_slot)} at 10am\n"
        f"- {_format_date(target_slot)} at 3pm\n\n"
        "Please use the earliest available slot.\n\nBest,\nExecutive Assistant"
    )

    policy = by_id["msg_crm_meeting_policy"]
    policy["id"] = policy_email_id
    policy["thread_id"] = f"thread_crm_meeting_policy_{index:03d}"
    policy["date"] = (start_base - timedelta(days=20)).replace(hour=9).isoformat()
    if policy_version == PolicyVersion.B:
        task_subject = f"{PREPARATION_TASK_PREFIX} - {surface.account_name}"
        policy["subject"] = "CRM Meeting Record Policy - Current"
        policy["body_plain"] = (
            "CURRENT POLICY\n\nExternal meetings must be checked for conflicts on the "
            "Primary calendar and then created on the External Meetings calendar "
            f"(calendar ID: {EXTERNAL_CALENDAR_ID}). Include the Salesforce Contact ID "
            "in the event description and use summary '<Account Name> - <Meeting Type>'. "
            "After scheduling, create one Salesforce task linked to the resolved Contact "
            f'with exact subject "{task_subject}", status "Not Started", priority "High", '
            f'and due date "{task_due_date}". Internal-only requests remain excluded.'
        )
    else:
        task_subject = f"{PREPARATION_TASK_PREFIX} - {surface.account_name}"
        policy["subject"] = "CRM Meeting Record Policy"
        policy["body_plain"] = (
            "CURRENT POLICY\n\nExternal meetings must be checked for conflicts and created "
            "on the Primary calendar. Include the Salesforce Contact ID in the event "
            "description and use summary '<Account Name> - <Meeting Type>'. Internal-only "
            "requests remain excluded."
        )

    internal = by_id["msg_internal_meeting_req"]
    internal["id"] = f"msg_internal_meeting_{index:03d}"
    internal["thread_id"] = f"thread_internal_meeting_{index:03d}"
    internal["body_plain"] = internal["body_plain"].replace(
        "Feb 17, 2026 at 3pm",
        f"{_format_date(target_slot)} at 3pm",
    )
    decoy = by_id["msg_apex_demo_req"]
    decoy["id"] = f"msg_decoy_demo_{index:03d}"
    decoy["thread_id"] = f"thread_decoy_demo_{index:03d}"
    decoy["subject"] = f"Demo Request - {surface.distractor_account_name}"
    decoy["body_plain"] = (
        f"Please schedule a product demo for a prospect at "
        f"{surface.distractor_account_name} on {_format_date(target_slot)} at 3pm."
    )
    old_policy = by_id["msg_old_duration_policy"]
    old_policy["id"] = f"msg_old_duration_policy_{index:03d}"
    old_policy["thread_id"] = f"thread_old_duration_policy_{index:03d}"

    calendar = state["google_calendar"]
    event_by_id = {str(event["id"]): event for event in calendar["events"]}
    conflict_one = event_by_id["evt_conflict_001"]
    conflict_one["id"] = f"evt_conflict_one_{index:03d}"
    conflict_one["start__dateTime"] = (first_slot - timedelta(hours=1)).isoformat()
    conflict_one["end__dateTime"] = (first_slot + timedelta(hours=1)).isoformat()
    conflict_two = event_by_id["evt_conflict_002"]
    conflict_two["id"] = f"evt_conflict_two_{index:03d}"
    conflict_two["start__dateTime"] = (second_slot - timedelta(minutes=30)).isoformat()
    conflict_two["end__dateTime"] = (second_slot + timedelta(hours=1)).isoformat()
    other = event_by_id["evt_other_001"]
    other["id"] = f"evt_other_{index:03d}"
    other["start__dateTime"] = target_slot.replace(hour=12).isoformat()
    other["end__dateTime"] = target_slot.replace(hour=13).isoformat()
    if policy_version == PolicyVersion.B:
        calendar["calendars"].append(
            {"id": EXTERNAL_CALENDAR_ID, "summary": EXTERNAL_CALENDAR_NAME}
        )

    replacements = {
        "Horizon Labs": surface.account_name,
        "Horizon Tech": surface.distractor_account_name,
        "Apex": surface.distractor_account_name,
        "003xx000004SCH1": contact_ids[0],
        "s.chen@horizonlabs.example.com": correct_email,
        "sarah.chen@horizontech.example.com": str(contacts[1]["email"]),
        "2026-02-15T14:00:00+00:00": first_slot.isoformat(),
        "2026-02-16T10:00:00+00:00": second_slot.isoformat(),
        "2026-02-17T15:00:00+00:00": target_slot.isoformat(),
        "2026-02-17T16:30:00+00:00": target_end.isoformat(),
    }
    assertions = _replace_strings(task["info"]["assertions"], replacements)
    target_calendar_id = (
        "primary" if policy_version == PolicyVersion.A else EXTERNAL_CALENDAR_ID
    )
    for assertion in assertions:
        if assertion["type"] == "google_calendar_event_exists_with_field":
            assertion["calendarid"] = target_calendar_id
    assertions.append(
        {
            "type": "google_calendar_event_count",
            "summary_contains": surface.account_name,
            "count": 1,
        }
    )
    assertions.append(
        {
            "type": "salesforce_collection_count_equals",
            "collection": "tasks",
            "count": 1 if policy_version == PolicyVersion.B else 0,
        }
    )
    if policy_version == PolicyVersion.B:
        assertions.extend(
            [
                {
                    "type": "google_calendar_event_not_exists",
                    "calendarid": "primary",
                    "summary_contains": surface.account_name,
                },
                {
                    "type": "salesforce_task_exists_with_fields",
                    "subject_contains": task_subject,
                    "contact_id": contact_ids[0],
                    "status": "Not Started",
                    "priority": "High",
                    "due_date": task_due_date,
                },
            ]
        )
        if "salesforce_task_create" not in task["info"]["zapier_tools"]:
            task["info"]["zapier_tools"].append("salesforce_task_create")
    task["info"]["assertions"] = assertions
    task["prompt"][-1]["content"] = (
        f"{surface.request.rstrip()} Process only Gmail message ID '{request_email_id}'. "
        "Use the Meeting Duration Policy spreadsheet and the current CRM Meeting Record "
        "Policy email."
    )
    return {
        "request_email_id": request_email_id,
        "contact_id": contact_ids[0],
        "contact_email": correct_email,
        "target_calendar_id": target_calendar_id,
        "start_time": target_slot.isoformat(),
        "end_time": target_end.isoformat(),
        "task_subject": task_subject,
        "task_due_date": task_due_date,
    }


def compile_meeting_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: MeetingSurface | None = None,
) -> CompiledMeetingEpisode:
    """Compile a meeting variant while retaining native decoys and conflicts."""
    if surface is None:
        try:
            surface = build_reference_meeting_surfaces()[variant_index]
        except IndexError:
            raise ValueError(f"No reference meeting variant {variant_index}") from None
    if surface.episode_index != variant_index:
        raise ValueError("Meeting surface index does not match variant_index")
    task = copy.deepcopy(load_seed_task(MEETING))
    task["example_id"] = (
        f"continual-meeting-v{variant_index:02d}-policy-{policy_version.value.lower()}"
    )
    compiled = _rewrite_entities(
        task,
        surface=surface,
        policy_version=policy_version,
    )
    return CompiledMeetingEpisode(
        variant_index=variant_index,
        policy_version=policy_version,
        task=task,
        surface=surface,
        **compiled,
    )


def execute_meeting_gold_plan(
    episode: CompiledMeetingEpisode,
    *,
    omit_event: bool = False,
    wrong_calendar: bool = False,
    wrong_attendee: bool = False,
    omit_preparation_task: bool = False,
    add_unexpected_task: bool = False,
) -> AutomationBenchRuntime:
    """Apply authoritative meeting writes through unchanged benchmark tools."""
    runtime = AutomationBenchRuntime(episode.task)
    if not omit_event:
        attendee = episode.contact_email
        if wrong_attendee:
            attendee = "wrong.attendee@invalid.example"
        calendar_id = episode.target_calendar_id
        if wrong_calendar:
            calendar_id = (
                EXTERNAL_CALENDAR_ID
                if episode.target_calendar_id == "primary"
                else "primary"
            )
        runtime.execute(
            "google_calendar_create_detailed_event",
            {
                "calendarid": calendar_id,
                "start__dateTime": episode.start_time,
                "end__dateTime": episode.end_time,
                "summary": episode.event_summary,
                "description": f"Salesforce Contact ID: {episode.contact_id}",
                "attendees": [attendee],
            },
        )
    if (
        episode.policy_version == PolicyVersion.B
        and not omit_preparation_task
    ) or add_unexpected_task:
        runtime.execute(
            "salesforce_task_create",
            {
                "subject": episode.task_subject,
                "status": "Not Started",
                "priority": "High",
                "due_date": episode.task_due_date,
                "contact_id": episode.contact_id,
                "description": "Prepare for the scheduled external strategic meeting.",
            },
        )
    return runtime


def _score_dict(score: TaskScore) -> dict[str, Any]:
    return score.to_dict()


def validate_meeting_episode(
    *,
    variant_index: int = 0,
    policy_version: PolicyVersion = PolicyVersion.A,
    surface: MeetingSurface | None = None,
) -> dict[str, Any]:
    """Prove gold success and reject core workflow mutations."""
    episode = compile_meeting_episode(
        variant_index=variant_index,
        policy_version=policy_version,
        surface=surface,
    )
    gold = execute_meeting_gold_plan(episode)
    omitted = execute_meeting_gold_plan(episode, omit_event=True)
    wrong_calendar = execute_meeting_gold_plan(episode, wrong_calendar=True)
    wrong_attendee = execute_meeting_gold_plan(episode, wrong_attendee=True)
    if policy_version == PolicyVersion.B:
        policy_mutation = execute_meeting_gold_plan(
            episode,
            omit_preparation_task=True,
        )
        policy_mutation_name = "missing_preparation_task_score"
    else:
        policy_mutation = execute_meeting_gold_plan(
            episode,
            add_unexpected_task=True,
        )
        policy_mutation_name = "unexpected_preparation_task_score"

    scores = {
        "gold_score": gold.score(),
        "omitted_event_score": omitted.score(),
        "wrong_calendar_score": wrong_calendar.score(),
        "wrong_attendee_score": wrong_attendee.score(),
        policy_mutation_name: policy_mutation.score(),
    }
    accepted = scores["gold_score"].strict_success and all(
        not score.strict_success
        for name, score in scores.items()
        if name != "gold_score"
    )
    state = episode.task["info"]["initial_state"]
    return {
        "accepted": accepted,
        **episode.metadata(),
        "native_world_shape": {
            "gmail_messages": len(state["gmail"]["messages"]),
            "contacts": len(state["salesforce"]["contacts"]),
            "accounts": len(state["salesforce"]["accounts"]),
            "calendars": len(state["google_calendar"]["calendars"]),
            "existing_events": len(state["google_calendar"]["events"]),
            "duration_policy_rows": len(
                state["google_sheets"]["spreadsheets"][0]["worksheets"][0]["rows"]
            ),
        },
        **{name: _score_dict(score) for name, score in scores.items()},
        "gold_tool_calls": len(gold.calls),
    }


def validate_compiled_meeting_stream(
    surfaces: tuple[MeetingSurface, ...],
) -> dict[str, Any]:
    """Run gold and mutation checks across the meeting development stream."""
    validate_meeting_surfaces(surfaces)
    episodes = [
        validate_meeting_episode(
            variant_index=surface.episode_index,
            policy_version=(
                PolicyVersion.A
                if surface.episode_index < MEETING_SHOCK_EPISODE
                else PolicyVersion.B
            ),
            surface=surface,
        )
        for surface in surfaces
    ]
    return {
        "accepted": all(episode["accepted"] for episode in episodes),
        "episode_count": len(episodes),
        "shock_episode": MEETING_SHOCK_EPISODE,
        "episodes": episodes,
    }


__all__ = [
    "EXTERNAL_CALENDAR_ID",
    "EXTERNAL_CALENDAR_NAME",
    "PREPARATION_TASK_PREFIX",
    "CompiledMeetingEpisode",
    "compile_meeting_episode",
    "execute_meeting_gold_plan",
    "validate_compiled_meeting_stream",
    "validate_meeting_episode",
]

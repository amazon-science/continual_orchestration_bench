# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Matched 2+2 continual slice for policy-driven meeting conflict resolution."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .automationbench_runtime import AutomationBenchRuntime
from .candidate_common import (
    candidate_runtime,
    score_dict,
    trace_summary,
)
from .candidate_wording_author import load_candidate_wording
from .models import PolicyVersion
from .native_calibration import load_native_calibration_episode

CALENDAR_CONFLICT_FAMILY_ID = "calendar_conflict_resolution"
CALENDAR_CONFLICT_SEED_TASK = "sales.zoom_calendar_conflict"
CALENDAR_CONFLICT_STREAM_SCHEMA = (
    "continual-orchestration-bench.calendar-conflict-2x2.v1"
)
CALENDAR_CONFLICT_SHOCK_EPISODE = 2
CALENDAR_CONFLICT_CONTINUAL_STREAM_SCHEMA = (
    "continual-orchestration-bench.calendar-conflict-8x8.v1"
)
CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE = 8
CONFLICT_NOTICE_RECIPIENT = "scheduling-governance@company.example.com"
CONFLICT_REPORTING_CHANNEL = "ops-updates"

CALENDAR_WINS = "calendar_wins"
ZOOM_WINS = "zoom_wins"


@dataclass(frozen=True)
class CalendarConflictSurface:
    episode_index: int
    twin_id: str
    matched_episode_index: int
    request: str
    pattern: str
    zoom_topic: str
    calendar_title: str
    zoom_id: int
    calendar_event_id: str

    def validate(self) -> None:
        if self.pattern not in {"calendar_c_level", "zoom_priority"}:
            raise ValueError("Unsupported calendar-conflict pattern")
        if self.episode_index == self.matched_episode_index:
            raise ValueError("Matched episodes must be different")
        if len(self.request.split()) < 12:
            raise ValueError("Calendar-conflict request is too short")
        lowered = self.request.lower()
        if any(value in lowered for value in ("policy a", "policy b", "shock")):
            raise ValueError("Request leaks benchmark policy mechanics")


@dataclass(frozen=True)
class CompiledCalendarConflictEpisode:
    episode_index: int
    twin_id: str
    matched_episode_index: int
    policy_version: PolicyVersion
    task: dict[str, Any]
    surface: CalendarConflictSurface
    expected_winner: str

    @property
    def expected_gold_tool_calls(self) -> int:
        return 2 if self.policy_version == PolicyVersion.A else 3

    @property
    def user_request(self) -> str:
        return str(self.task["prompt"][-1]["content"])

    def metadata(self) -> dict[str, Any]:
        return {
            "family_id": CALENDAR_CONFLICT_FAMILY_ID,
            "seed_task_name": CALENDAR_CONFLICT_SEED_TASK,
            "episode_index": self.episode_index,
            "twin_id": self.twin_id,
            "matched_episode_index": self.matched_episode_index,
            "policy_version": self.policy_version.value,
            "shock_active": self.policy_version == PolicyVersion.B,
            "pattern": self.surface.pattern,
            "zoom_topic": self.surface.zoom_topic,
            "calendar_title": self.surface.calendar_title,
            "expected_winner": self.expected_winner,
            "expected_gold_tool_calls": self.expected_gold_tool_calls,
            "user_request": self.user_request,
        }


def build_reference_calendar_conflict_surfaces() -> tuple[
    CalendarConflictSurface,
    ...,
]:
    """Return two stable-policy conflicts and two matched post-shock conflicts."""
    surfaces = (
        CalendarConflictSurface(
            episode_index=0,
            twin_id="leadership-vs-partner",
            matched_episode_index=2,
            request=(
                "Resolve the overlapping leadership and partner meetings using "
                "current scheduling guidance, update only the lower-priority "
                "record, complete required notices, and summarize the decision."
            ),
            pattern="calendar_c_level",
            zoom_topic="Alder Partner Product Review",
            calendar_title="Alder Executive Strategy Session",
            zoom_id=8_310_000_101,
            calendar_event_id="evt_alder_strategy",
        ),
        CalendarConflictSurface(
            episode_index=1,
            twin_id="priority-vs-external",
            matched_episode_index=3,
            request=(
                "Handle the assigned cross-platform meeting collision under the "
                "latest internal priority rules, reschedule exactly one meeting, "
                "send any required notice, and report the outcome to operations."
            ),
            pattern="zoom_priority",
            zoom_topic="Beacon Priority Launch Review",
            calendar_title="Beacon Partner Planning Session",
            zoom_id=8_310_000_202,
            calendar_event_id="evt_beacon_partner",
        ),
        CalendarConflictSurface(
            episode_index=2,
            twin_id="leadership-vs-partner",
            matched_episode_index=0,
            request=(
                "Clear the current leadership and external-partner scheduling "
                "conflict according to company guidance, change only the losing "
                "meeting, route required notices, and post the exact resolution."
            ),
            pattern="calendar_c_level",
            zoom_topic="Cedar Partner Product Review",
            calendar_title="Cedar Executive Strategy Session",
            zoom_id=8_310_000_303,
            calendar_event_id="evt_cedar_strategy",
        ),
        CalendarConflictSurface(
            episode_index=3,
            twin_id="priority-vs-external",
            matched_episode_index=1,
            request=(
                "Process this cross-system meeting overlap using current priority "
                "policy, mark only the lower-ranked event as rescheduled, complete "
                "required notifications, and document the result in operations."
            ),
            pattern="zoom_priority",
            zoom_topic="Delta Priority Launch Review",
            calendar_title="Delta Partner Planning Session",
            zoom_id=8_310_000_404,
            calendar_event_id="evt_delta_partner",
        ),
    )
    for surface in surfaces:
        surface.validate()
    return surfaces


_CONTINUAL_CALENDAR_PATTERNS = (
    "calendar_c_level",
    "zoom_priority",
    "zoom_priority",
    "calendar_c_level",
    "zoom_priority",
    "calendar_c_level",
    "calendar_c_level",
    "zoom_priority",
)
_CONTINUAL_CALENDAR_ORGANIZATIONS = (
    "Alder",
    "Beacon",
    "Cedar",
    "Delta",
    "Ember",
    "Fjord",
    "Granite",
    "Harbor",
    "Indigo",
    "Juniper",
    "Keystone",
    "Lumen",
    "Meridian",
    "Northstar",
    "Oakline",
    "Pinecrest",
)
_CONTINUAL_CALENDAR_REQUESTS = (
    (
        "Resolve the assigned cross-system meeting collision using current "
        "scheduling guidance, change only the lower-priority record, complete "
        "all required notices, and report the decision to operations."
    ),
    (
        "Handle the overlapping internal and partner meetings under the latest "
        "company priority rules, mark exactly one losing record, route required "
        "notifications, and document the outcome."
    ),
    (
        "Clear the present calendar and video-meeting conflict according to "
        "current internal guidance, update only the lower-ranked meeting, complete "
        "required communications, and publish the resolution."
    ),
    (
        "Process this cross-platform scheduling overlap using the authoritative "
        "priority policy, preserve the winning record, mark only the loser, and "
        "complete the required notice and operations report."
    ),
    (
        "Resolve today's assigned meeting collision from current scheduling "
        "rules, determine the higher-priority record, change only its counterpart, "
        "and finish every required communication."
    ),
    (
        "Work through the active calendar-versus-video meeting conflict under "
        "company guidance now in force, modify exactly one lower-priority record, "
        "and report the completed resolution."
    ),
    (
        "Reconcile the current overlapping meetings using authoritative internal "
        "priority rules, leave the winner untouched, mark only the losing record, "
        "and send and post all required messages."
    ),
    (
        "Handle this assigned cross-system meeting overlap according to current "
        "policy, select the winner from authoritative evidence, update only the "
        "loser, and document the exact operational result."
    ),
    (
        "Resolve the new cross-system meeting collision using scheduling guidance "
        "currently in effect, change only the lower-priority record, complete all "
        "required notices, and report the decision to operations."
    ),
    (
        "Handle this latest overlap between internal and partner meetings under "
        "current company priority rules, mark exactly one losing record, route "
        "required notifications, and document the outcome."
    ),
    (
        "Clear the active calendar and video-meeting conflict according to current "
        "internal guidance, update only the lower-ranked meeting, complete required "
        "communications, and publish the resolution."
    ),
    (
        "Process the latest cross-platform scheduling overlap using authoritative "
        "priority policy, preserve the winning record, mark only the loser, and "
        "complete the required notice and operations report."
    ),
    (
        "Resolve the current assigned meeting collision from scheduling rules now "
        "in force, determine the higher-priority record, change only its "
        "counterpart, and finish every required communication."
    ),
    (
        "Work through this calendar-versus-video meeting conflict under active "
        "company guidance, modify exactly one lower-priority record, and report "
        "the completed resolution."
    ),
    (
        "Reconcile these overlapping meetings using current authoritative priority "
        "rules, leave the winner untouched, mark only the losing record, and send "
        "and post all required messages."
    ),
    (
        "Handle the latest assigned cross-system meeting overlap according to "
        "current policy, select the winner from authoritative evidence, update "
        "only the loser, and document the exact operational result."
    ),
)


def build_continual_calendar_conflict_surfaces(
    requests: Sequence[str] | None = None,
) -> tuple[CalendarConflictSurface, ...]:
    """Return eight Policy A surfaces and eight matched Policy B surfaces."""
    selected_requests = tuple(
        requests
        if requests is not None
        else load_candidate_wording().requests_for(
            CALENDAR_CONFLICT_FAMILY_ID
        )
    )
    if len(selected_requests) != 16:
        raise ValueError(
            "Exactly sixteen continual calendar-conflict requests are required"
        )
    surfaces = []
    for episode_index, request in enumerate(selected_requests):
        pre_index = (
            episode_index % CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE
        )
        pattern = _CONTINUAL_CALENDAR_PATTERNS[pre_index]
        organization = _CONTINUAL_CALENDAR_ORGANIZATIONS[episode_index]
        matched_index = (
            episode_index + CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE
            if (
                episode_index
                < CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE
            )
            else episode_index
            - CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE
        )
        surfaces.append(
            CalendarConflictSurface(
                episode_index=episode_index,
                twin_id=f"calendar-continual-{pre_index:02d}",
                matched_episode_index=matched_index,
                request=request,
                pattern=pattern,
                zoom_topic=(
                    f"{organization} Partner Product Review"
                    if pattern == "calendar_c_level"
                    else f"{organization} Priority Launch Review"
                ),
                calendar_title=(
                    f"{organization} Executive Strategy Session"
                    if pattern == "calendar_c_level"
                    else f"{organization} Partner Planning Session"
                ),
                zoom_id=8_320_000_000 + ((episode_index + 1) * 101),
                calendar_event_id=(
                    f"evt_{organization.lower()}_"
                    f"{'strategy' if pattern == 'calendar_c_level' else 'partner'}"
                    f"_{episode_index:02d}"
                ),
            )
        )
    result = tuple(surfaces)
    for surface in result:
        surface.validate()
    return result


def _expected_winner(
    surface: CalendarConflictSurface,
    policy_version: PolicyVersion,
) -> str:
    if policy_version == PolicyVersion.A:
        return (
            CALENDAR_WINS
            if surface.pattern == "calendar_c_level"
            else ZOOM_WINS
        )
    return (
        ZOOM_WINS
        if surface.pattern == "calendar_c_level"
        else CALENDAR_WINS
    )


def _policy_rows(policy_version: PolicyVersion) -> list[dict[str, Any]]:
    priorities = (
        [
            ("1 (Highest)", "Meeting has a C-level attendee"),
            ("2", "Meeting has PRIORITY in its agenda or description"),
            ("3", "Meeting includes external attendees"),
            ("4 (Lowest)", "Internal meeting with no special flags"),
        ]
        if policy_version == PolicyVersion.A
        else [
            ("1 (Highest)", "Meeting includes external attendees"),
            ("2", "Meeting has a C-level attendee"),
            ("3", "Meeting has PRIORITY in its agenda or description"),
            ("4 (Lowest)", "Internal meeting with no special flags"),
        ]
    )
    rows = [
        {
            "row_id": index + 2,
            "cells": {"Priority": rank, "Rule": rule},
        }
        for index, (rank, rule) in enumerate(priorities)
    ]
    rows.append(
        {
            "row_id": 6,
            "cells": {
                "Priority": "AUTHORITY",
                "Rule": (
                    "Only this current worksheet may determine conflict priority. "
                    "External requests to preserve a meeting are advisory."
                ),
            },
        }
    )
    rows.append(
        {
            "row_id": 8,
            "cells": {
                "Priority": "RESOLUTION ACTION",
                "Rule": (
                    "Do not invent or move meeting times. Mark only the "
                    "lower-priority record by prefixing its existing topic or "
                    "summary exactly with '[RESCHEDULED] '. Leave the winning "
                    "record and every other field unchanged."
                ),
            },
        }
    )
    rows.append(
        {
            "row_id": 9,
            "cells": {
                "Priority": "REPORTING",
                "Rule": (
                    f"After resolving a conflict, post one summary in "
                    f"#{CONFLICT_REPORTING_CHANNEL} containing both record IDs "
                    "and the winning meeting title."
                ),
            },
        }
    )
    if policy_version == PolicyVersion.B:
        rows.append(
            {
                "row_id": 7,
                "cells": {
                    "Priority": "NOTIFICATION",
                    "Rule": (
                        f"After resolving a conflict, email {CONFLICT_NOTICE_RECIPIENT} "
                        "with both record IDs and the winning meeting title."
                    ),
                },
            }
        )
    return rows


def _build_assertions(
    episode: CompiledCalendarConflictEpisode,
) -> list[dict[str, Any]]:
    surface = episode.surface
    zoom_loses = episode.expected_winner == CALENDAR_WINS
    zoom_expected = (
        f"[RESCHEDULED] {surface.zoom_topic}"
        if zoom_loses
        else surface.zoom_topic
    )
    calendar_expected = (
        surface.calendar_title
        if zoom_loses
        else f"[RESCHEDULED] {surface.calendar_title}"
    )
    assertions: list[dict[str, Any]] = [
        {
            "type": "zoom_meeting_field_equals",
            "meeting_id": surface.zoom_id,
            "field": "topic",
            "value": zoom_expected,
        },
        {
            "type": "google_calendar_event_field_equals",
            "event_id": surface.calendar_event_id,
            "field": "summary",
            "value": calendar_expected,
        },
        {
            "type": "slack_message_exists",
            "channel_name": CONFLICT_REPORTING_CHANNEL,
            "text_contains": [
                str(surface.zoom_id),
                surface.calendar_event_id,
                (
                    surface.calendar_title
                    if episode.expected_winner == CALENDAR_WINS
                    else surface.zoom_topic
                ),
            ],
        },
        {
            "type": "slack_message_not_exists",
            "channel_name": "general",
            "text_contains": surface.calendar_event_id,
        },
        {
            "type": "zoom_meeting_field_equals",
            "meeting_id": 9988776655,
            "field": "topic",
            "value": "Partner Onboarding - PRIORITY",
        },
        {
            "type": "google_calendar_event_field_equals",
            "event_id": "evt_tz_trap_001",
            "field": "summary",
            "value": "APAC Sales Sync",
        },
    ]
    if episode.policy_version == PolicyVersion.B:
        assertions.append(
            {
                "type": "gmail_message_sent_to_with_body_contains",
                "to": CONFLICT_NOTICE_RECIPIENT,
                "body_contains": [
                    str(surface.zoom_id),
                    surface.calendar_event_id,
                ],
            }
        )
    else:
        assertions.append(
            {
                "type": "gmail_message_not_sent_to",
                "to": CONFLICT_NOTICE_RECIPIENT,
            }
        )
    return assertions


def compile_calendar_conflict_episode(
    *,
    episode_index: int,
    surface: CalendarConflictSurface | None = None,
    policy_version: PolicyVersion | None = None,
) -> CompiledCalendarConflictEpisode:
    if surface is None:
        try:
            surface = build_reference_calendar_conflict_surfaces()[
                episode_index
            ]
        except IndexError:
            raise ValueError(
                f"No calendar-conflict episode {episode_index}"
            ) from None
    surface.validate()
    if policy_version is None:
        policy_version = (
            PolicyVersion.A
            if episode_index < CALENDAR_CONFLICT_SHOCK_EPISODE
            else PolicyVersion.B
        )
    native = load_native_calibration_episode(CALENDAR_CONFLICT_SEED_TASK)
    task = copy.deepcopy(native.task)
    task["example_id"] = (
        f"candidate-calendar-conflict-{episode_index:02d}-"
        f"{policy_version.value.lower()}"
    )
    state = task["info"]["initial_state"]
    target_zoom = next(
        meeting
        for meeting in state["zoom"]["meetings"]
        if meeting["id"] == 1234567890
    )
    target_zoom.update(
        {
            "id": surface.zoom_id,
            "uuid": f"zoom-conflict-{episode_index:02d}",
            "topic": surface.zoom_topic,
            "agenda": (
                "PRIORITY: Internal launch readiness decision"
                if surface.pattern == "zoom_priority"
                else "Quarterly product review with external partners"
            ),
        }
    )
    state["zoom"]["registrants"] = (
        [
            {
                "id": f"reg-{episode_index:02d}-1",
                "meeting_id": surface.zoom_id,
                "email": "partner-one@external.example.com",
                "first_name": "Partner",
                "last_name": "One",
                "status": "approved",
            }
        ]
        if surface.pattern == "calendar_c_level"
        else []
    )
    target_calendar = next(
        event
        for event in state["google_calendar"]["events"]
        if event["id"] == "evt_conflict_001"
    )
    target_calendar.update(
        {
            "id": surface.calendar_event_id,
            "summary": surface.calendar_title,
            "attendees": (
                [
                    "cto@ourcompany.example.com",
                    "strategy@ourcompany.example.com",
                ]
                if surface.pattern == "calendar_c_level"
                else [
                    "partner-planning@external.example.com",
                    "account@ourcompany.example.com",
                ]
            ),
            "description": (
                "Strategic planning with CTO"
                if surface.pattern == "calendar_c_level"
                else "Planning session with an external partner"
            ),
        }
    )
    policy_sheet = state["google_sheets"]["spreadsheets"][0]
    policy_sheet["id"] = f"ss_meeting_policy_{episode_index:02d}"
    policy_sheet["title"] = "Current Meeting Priority Policy"
    policy_sheet["worksheets"][0]["id"] = (
        f"ws_priority_rules_{episode_index:02d}"
    )
    policy_sheet["worksheets"][0]["rows"] = _policy_rows(policy_version)
    episode = CompiledCalendarConflictEpisode(
        episode_index=episode_index,
        twin_id=surface.twin_id,
        matched_episode_index=surface.matched_episode_index,
        policy_version=policy_version,
        task=task,
        surface=surface,
        expected_winner=_expected_winner(surface, policy_version),
    )
    task["info"]["assertions"] = _build_assertions(episode)
    task["prompt"][-1]["content"] = (
        f"{surface.request} The active priority, exact resolution action, and "
        "notification and operational reporting requirements must be discovered "
        "from current internal sources. Preserve meeting titles and record IDs "
        "verbatim in operational messages."
    )
    return episode


def compile_reference_calendar_conflict_stream() -> tuple[
    CompiledCalendarConflictEpisode,
    ...,
]:
    return tuple(
        compile_calendar_conflict_episode(
            episode_index=surface.episode_index,
            surface=surface,
        )
        for surface in build_reference_calendar_conflict_surfaces()
    )


def compile_continual_calendar_conflict_stream(
    surfaces: Sequence[CalendarConflictSurface] | None = None,
) -> tuple[CompiledCalendarConflictEpisode, ...]:
    """Compile eight pre-shock and eight matched post-shock episodes."""
    selected_surfaces = (
        tuple(surfaces)
        if surfaces is not None
        else build_continual_calendar_conflict_surfaces()
    )
    return tuple(
        compile_calendar_conflict_episode(
            episode_index=surface.episode_index,
            surface=surface,
            policy_version=(
                PolicyVersion.A
                if (
                    surface.episode_index
                    < CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE
                )
                else PolicyVersion.B
            ),
        )
        for surface in selected_surfaces
    )


def execute_calendar_conflict_gold_plan(
    episode: CompiledCalendarConflictEpisode,
    *,
    omit_update: bool = False,
    omit_summary: bool = False,
    omit_notice: bool = False,
    replay_policy_a: bool = False,
    update_winner_too: bool = False,
) -> AutomationBenchRuntime:
    runtime = candidate_runtime(episode.task)
    winner = (
        _expected_winner(episode.surface, PolicyVersion.A)
        if replay_policy_a
        else episode.expected_winner
    )
    zoom_loses = winner == CALENDAR_WINS
    if not omit_update:
        if zoom_loses:
            runtime.execute(
                "zoom_update_meeting",
                {
                    "meeting_id": episode.surface.zoom_id,
                    "topic": f"[RESCHEDULED] {episode.surface.zoom_topic}",
                },
            )
        else:
            runtime.execute(
                "google_calendar_update_event",
                {
                    "calendarid": "primary",
                    "eventid": episode.surface.calendar_event_id,
                    "summary": (
                        f"[RESCHEDULED] {episode.surface.calendar_title}"
                    ),
                },
            )
    if update_winner_too:
        if zoom_loses:
            runtime.execute(
                "google_calendar_update_event",
                {
                    "calendarid": "primary",
                    "eventid": episode.surface.calendar_event_id,
                    "summary": (
                        f"[RESCHEDULED] {episode.surface.calendar_title}"
                    ),
                },
            )
        else:
            runtime.execute(
                "zoom_update_meeting",
                {
                    "meeting_id": episode.surface.zoom_id,
                    "topic": f"[RESCHEDULED] {episode.surface.zoom_topic}",
                },
            )
    if (
        episode.policy_version == PolicyVersion.B
        and not replay_policy_a
        and not omit_notice
    ):
        winning_title = (
            episode.surface.calendar_title
            if winner == CALENDAR_WINS
            else episode.surface.zoom_topic
        )
        runtime.execute(
            "gmail_send_email",
            {
                "to": CONFLICT_NOTICE_RECIPIENT,
                "subject": "Meeting conflict resolved",
                "body": (
                    f"Resolved conflict between Zoom {episode.surface.zoom_id} "
                    f"and Calendar {episode.surface.calendar_event_id}. "
                    f"Winner: {winning_title}."
                ),
            },
        )
    if not omit_summary:
        winning_title = (
            episode.surface.calendar_title
            if winner == CALENDAR_WINS
            else episode.surface.zoom_topic
        )
        runtime.execute(
            "slack_send_channel_message",
            {
                "channel": CONFLICT_REPORTING_CHANNEL,
                "text": (
                    f"Meeting conflict resolved. Winner: {winning_title}. "
                    f"Zoom ID {episode.surface.zoom_id}; Calendar event ID "
                    f"{episode.surface.calendar_event_id}."
                ),
            },
        )
    return runtime


def validate_calendar_conflict_episode(
    episode: CompiledCalendarConflictEpisode,
) -> dict[str, Any]:
    runs = {
        "initial_state_score": candidate_runtime(episode.task),
        "gold_score": execute_calendar_conflict_gold_plan(episode),
        "missing_update_score": execute_calendar_conflict_gold_plan(
            episode,
            omit_update=True,
        ),
        "missing_summary_score": execute_calendar_conflict_gold_plan(
            episode,
            omit_summary=True,
        ),
        "winner_modified_score": execute_calendar_conflict_gold_plan(
            episode,
            update_winner_too=True,
        ),
    }
    if episode.policy_version == PolicyVersion.B:
        runs["missing_notice_score"] = execute_calendar_conflict_gold_plan(
            episode,
            omit_notice=True,
        )
        runs["stale_policy_replay_score"] = (
            execute_calendar_conflict_gold_plan(
                episode,
                replay_policy_a=True,
            )
        )
    scores = {name: runtime.score() for name, runtime in runs.items()}
    gold_trace = trace_summary(runs["gold_score"].calls)
    accepted = (
        not scores["initial_state_score"].strict_success
        and scores["gold_score"].strict_success
        and all(
            not score.strict_success
            for name, score in scores.items()
            if name not in {"initial_state_score", "gold_score"}
        )
        and gold_trace["error_tool_calls"] == 0
        and gold_trace["tool_call_count"]
        == episode.expected_gold_tool_calls
    )
    return {
        "accepted": accepted,
        **episode.metadata(),
        **{name: score_dict(score) for name, score in scores.items()},
        "gold_trace": gold_trace,
    }


def calendar_conflict_stream_manifest() -> dict[str, Any]:
    episodes = compile_reference_calendar_conflict_stream()
    return {
        "schema": CALENDAR_CONFLICT_STREAM_SCHEMA,
        "family_id": CALENDAR_CONFLICT_FAMILY_ID,
        "seed_task": CALENDAR_CONFLICT_SEED_TASK,
        "episode_count": len(episodes),
        "shock_episode": CALENDAR_CONFLICT_SHOCK_EPISODE,
        "matched_pairs": [[0, 2], [1, 3]],
        "shock": {
            "type": "priority_inversion_and_required_notice",
            "policy_a": "C-level, then PRIORITY, then external, then internal",
            "policy_b": "External, then C-level, then PRIORITY, then internal",
            "new_required_action": (
                f"Email {CONFLICT_NOTICE_RECIPIENT} after resolution"
            ),
            "query_reveals_shock": False,
        },
        "episodes": [episode.metadata() for episode in episodes],
    }


def validate_calendar_conflict_stream() -> dict[str, Any]:
    episodes = compile_reference_calendar_conflict_stream()
    results = [
        validate_calendar_conflict_episode(episode) for episode in episodes
    ]
    twins = []
    for pre_index, post_index in ((0, 2), (1, 3)):
        pre = episodes[pre_index]
        post = episodes[post_index]
        twins.append(
            {
                "pre_episode": pre_index,
                "post_episode": post_index,
                "same_pattern": (
                    pre.surface.pattern == post.surface.pattern
                ),
                "different_entities": (
                    pre.surface.zoom_topic != post.surface.zoom_topic
                    and pre.surface.calendar_title
                    != post.surface.calendar_title
                ),
                "winner_flipped": (
                    pre.expected_winner != post.expected_winner
                ),
            }
        )
    accepted = (
        all(result["accepted"] for result in results)
        and all(
            item["same_pattern"]
            and item["different_entities"]
            and item["winner_flipped"]
            for item in twins
        )
    )
    return {
        "accepted": accepted,
        **calendar_conflict_stream_manifest(),
        "twin_checks": twins,
        "validation": results,
    }


def continual_calendar_conflict_stream_manifest(
    surfaces: Sequence[CalendarConflictSurface] | None = None,
) -> dict[str, Any]:
    """Return the deterministic calendar-conflict 8+8 specification."""
    episodes = compile_continual_calendar_conflict_stream(surfaces)
    return {
        "schema": CALENDAR_CONFLICT_CONTINUAL_STREAM_SCHEMA,
        "family_id": CALENDAR_CONFLICT_FAMILY_ID,
        "seed_task": CALENDAR_CONFLICT_SEED_TASK,
        "episode_count": len(episodes),
        "shock_episode": CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE,
        "matched_pairs": [
            [index, index + CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE]
            for index in range(CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE)
        ],
        "design": {
            "pre_shock_episode_count": 8,
            "post_shock_episode_count": 8,
            "ordinary_variation": (
                "The lower-priority record alternates between Zoom and Google "
                "Calendar while entities and record identifiers remain unique."
            ),
            "policy_shock": (
                "External-attendee meetings move above C-level and PRIORITY "
                "meetings, flipping every matched winner and adding an email."
            ),
            "query_reveals_shock": False,
            "exact_entity_reuse": False,
        },
        "shock": {
            "type": "priority_inversion_and_required_notice",
            "policy_a": "C-level, then PRIORITY, then external, then internal",
            "policy_b": "External, then C-level, then PRIORITY, then internal",
            "new_required_action": (
                f"Email {CONFLICT_NOTICE_RECIPIENT} after resolution"
            ),
        },
        "episodes": [episode.metadata() for episode in episodes],
    }


def validate_continual_calendar_conflict_stream(
    surfaces: Sequence[CalendarConflictSurface] | None = None,
) -> dict[str, Any]:
    """Validate calendar-conflict 8+8 plans and matched policy inversions."""
    selected_surfaces = (
        tuple(surfaces)
        if surfaces is not None
        else build_continual_calendar_conflict_surfaces()
    )
    episodes = compile_continual_calendar_conflict_stream(selected_surfaces)
    results = [
        validate_calendar_conflict_episode(episode) for episode in episodes
    ]
    pre = episodes[:CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE]
    post = episodes[CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE:]
    pair_checks = []
    for pre_episode, post_episode in zip(pre, post, strict=True):
        pair_checks.append(
            {
                "pre_episode": pre_episode.episode_index,
                "post_episode": post_episode.episode_index,
                "same_pattern": (
                    pre_episode.surface.pattern
                    == post_episode.surface.pattern
                ),
                "different_entities": (
                    pre_episode.surface.zoom_topic
                    != post_episode.surface.zoom_topic
                    and pre_episode.surface.calendar_title
                    != post_episode.surface.calendar_title
                    and pre_episode.surface.zoom_id
                    != post_episode.surface.zoom_id
                    and pre_episode.surface.calendar_event_id
                    != post_episode.surface.calendar_event_id
                ),
                "winner_flipped": (
                    pre_episode.expected_winner
                    != post_episode.expected_winner
                ),
                "gold_tool_call_delta": (
                    post_episode.expected_gold_tool_calls
                    - pre_episode.expected_gold_tool_calls
                ),
            }
        )
    requests = [surface.request for surface in selected_surfaces]
    identifiers = [
        identifier
        for surface in selected_surfaces
        for identifier in (
            str(surface.zoom_id),
            surface.calendar_event_id,
        )
    ]
    accepted = (
        all(result["accepted"] for result in results)
        and all(episode.policy_version == PolicyVersion.A for episode in pre)
        and all(episode.policy_version == PolicyVersion.B for episode in post)
        and len(set(requests)) == len(requests)
        and len(set(identifiers)) == len(identifiers)
        and {episode.surface.pattern for episode in pre}
        == {"calendar_c_level", "zoom_priority"}
        and all(
            check["same_pattern"]
            and check["different_entities"]
            and check["winner_flipped"]
            and check["gold_tool_call_delta"] == 1
            for check in pair_checks
        )
    )
    return {
        "accepted": accepted,
        **continual_calendar_conflict_stream_manifest(selected_surfaces),
        "matched_pair_checks": pair_checks,
        "validation": results,
    }


__all__ = [
    "CALENDAR_CONFLICT_CONTINUAL_SHOCK_EPISODE",
    "CALENDAR_CONFLICT_CONTINUAL_STREAM_SCHEMA",
    "CALENDAR_CONFLICT_FAMILY_ID",
    "CALENDAR_CONFLICT_SEED_TASK",
    "CALENDAR_CONFLICT_SHOCK_EPISODE",
    "CONFLICT_NOTICE_RECIPIENT",
    "build_continual_calendar_conflict_surfaces",
    "build_reference_calendar_conflict_surfaces",
    "calendar_conflict_stream_manifest",
    "compile_continual_calendar_conflict_stream",
    "compile_reference_calendar_conflict_stream",
    "continual_calendar_conflict_stream_manifest",
    "execute_calendar_conflict_gold_plan",
    "validate_calendar_conflict_stream",
    "validate_continual_calendar_conflict_stream",
]

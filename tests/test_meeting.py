# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

import copy

from continual_orchestration_bench.meeting import (
    EXTERNAL_CALENDAR_ID,
    compile_meeting_episode,
    validate_compiled_meeting_stream,
    validate_meeting_episode,
)
from continual_orchestration_bench.meeting_author import (
    MEETING_AUTHOR_TOOL_NAME,
    BedrockMeetingAuthor,
)
from continual_orchestration_bench.meeting_stream import (
    MeetingStream,
    build_reference_meeting_stream,
    build_reference_meeting_surfaces,
    freeze_meeting_stream,
    load_meeting_stream,
)
from continual_orchestration_bench.models import PolicyVersion


class FakeAuthorRuntime:
    def __init__(self, episodes):
        self.episodes = episodes
        self.request = None

    def converse(self, **request):
        self.request = copy.deepcopy(request)
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "toolUse": {
                                "toolUseId": "meeting-author-1",
                                "name": MEETING_AUTHOR_TOOL_NAME,
                                "input": {"episodes": self.episodes},
                            }
                        }
                    ],
                }
            },
            "stopReason": "tool_use",
        }


def test_policy_a_preserves_native_meeting_complexity() -> None:
    episode = compile_meeting_episode(policy_version=PolicyVersion.A)
    state = episode.task["info"]["initial_state"]

    assert len(state["gmail"]["messages"]) == 5
    assert len(state["salesforce"]["contacts"]) == 4
    assert len(state["salesforce"]["accounts"]) == 2
    assert len(state["google_calendar"]["events"]) == 3
    assert episode.target_calendar_id == "primary"
    assert "salesforce_task_create" not in episode.task["info"]["zapier_tools"]


def test_policy_b_is_discoverable_and_changes_required_writes() -> None:
    episode = compile_meeting_episode(
        variant_index=8,
        policy_version=PolicyVersion.B,
    )
    state = episode.task["info"]["initial_state"]
    policy = next(
        message
        for message in state["gmail"]["messages"]
        if message["subject"] == "CRM Meeting Record Policy - Current"
    )

    assert EXTERNAL_CALENDAR_ID in policy["body_plain"]
    assert episode.task_subject in policy["body_plain"]
    assert episode.task_due_date in policy["body_plain"]
    assert episode.target_calendar_id == EXTERNAL_CALENDAR_ID
    assert "salesforce_task_create" in episode.task["info"]["zapier_tools"]


def test_meeting_gold_and_mutations_are_separated_by_final_state() -> None:
    for policy in PolicyVersion:
        validation = validate_meeting_episode(
            variant_index=0 if policy == PolicyVersion.A else 8,
            policy_version=policy,
        )

        assert validation["accepted"] is True
        assert validation["gold_score"]["strict_success"] is True
        assert validation["omitted_event_score"]["strict_success"] is False
        assert validation["wrong_calendar_score"]["strict_success"] is False
        assert validation["wrong_attendee_score"]["strict_success"] is False
        assert validation["gold_tool_calls"] == (
            1 if policy == PolicyVersion.A else 2
        )


def test_all_reference_meeting_episodes_pass_executable_validation() -> None:
    validation = validate_compiled_meeting_stream(
        build_reference_meeting_surfaces()
    )

    assert validation["accepted"] is True
    assert validation["episode_count"] == 16
    assert all(episode["accepted"] for episode in validation["episodes"])


def test_meeting_variants_use_fresh_entities_dates_and_message_ids() -> None:
    surfaces = build_reference_meeting_surfaces()
    compiled = [
        compile_meeting_episode(
            variant_index=surface.episode_index,
            policy_version=(
                PolicyVersion.A
                if surface.episode_index < 8
                else PolicyVersion.B
            ),
            surface=surface,
        )
        for surface in surfaces
    ]

    assert len({episode.contact_id for episode in compiled}) == 16
    assert len({episode.contact_email for episode in compiled}) == 16
    assert len({episode.request_email_id for episode in compiled}) == 16
    assert len({episode.start_time for episode in compiled}) == 16


def test_meeting_stream_round_trip_and_structured_authoring(tmp_path) -> None:
    reference = build_reference_meeting_stream()
    fake = FakeAuthorRuntime(
        [episode.to_dict() for episode in reference.episodes]
    )

    authored = BedrockMeetingAuthor(bedrock_runtime=fake).author()

    assert isinstance(authored, MeetingStream)
    assert len(authored.episodes) == 16
    assert (
        fake.request["toolConfig"]["toolChoice"]["tool"]["name"]
        == MEETING_AUTHOR_TOOL_NAME
    )
    rendered = str(fake.request["toolConfig"]["tools"])
    assert "start_time" not in rendered
    assert "contact_id" not in rendered

    path = tmp_path / "meeting.json"
    freeze_meeting_stream(authored, path)
    assert load_meeting_stream(path) == authored

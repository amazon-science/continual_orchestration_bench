# Native Expansion 2+2 Pilot

## Scope

This pilot implements the four families selected in
`NATIVE_EXPANSION_SELECTION.md`. It contains sixteen deterministic episodes:
two Policy A and two matched Policy B episodes per family.

It is separate from the frozen 64-episode global-shock benchmark. The old
episode IDs, 14-MCP catalog, and result contract are unchanged.

## Families And Shocks

| Family | Policy A | Policy B | Stale behavior rejected |
| --- | --- | --- | --- |
| Security access review | Active excessive-access tickets route to managers | Active excessive-access tickets route to Security Operations | Jira tickets contain the superseded manager route |
| Email suppression | One eligible Hard bounce permits archival | Two dated Hard observations are required | A one-off Hard bounce is archived |
| Facilities incident escalation | Operations may escalate eligible badge-reader incidents | Badge-reader incidents transfer to Physical Security | The old badge-reader incident is escalated |
| Webinar lead scoring | Q&A is worth 10 points and Cold leads are created | Q&A is worth 5 points and Cold leads are suppressed | The old score and a prohibited Cold lead are written |

Policy changes appear only in normal model-queryable Gmail or Google Sheets
world state. User requests tell the model to follow current internal guidance
without identifying the shock or its answer.

## Matched Episodes

Each family uses local episode indices:

| Family index | Policy | Matched index |
| ---: | --- | ---: |
| 0 | A | 2 |
| 1 | A | 3 |
| 2 | B | 0 |
| 3 | B | 1 |

Matched episodes preserve semantic record roles but use disjoint entities.
The combined 16-episode schedule interleaves all four families twice before
and twice after the shock boundary.

## Full Tool Exposure

Every episode receives the same 15-MCP catalog. It is the existing 14-MCP
candidate catalog plus Mailchimp:

1. Google Drive
2. Google Sheets
3. Gmail
4. Salesforce
5. Google Calendar
6. Slack
7. Freshdesk
8. QuickBooks
9. Gorgias
10. Jira
11. Zoom
12. DocuSign
13. Monday
14. Confluence
15. Mailchimp

The agent is not given the native recommended-tool subset.

## Deterministic Gate

For every episode, the gate checks:

1. Untouched initial state has zero partial credit and fails.
2. Every gold action executes through an unchanged native tool.
3. Gold final state passes every assertion.
4. Omitting each required gold action fails.
5. Adding one prohibited action fails.
6. Replaying Policy A actions after each shock fails.
7. Matched episodes use disjoint entities.

Run without model calls:

```bash
uv run continual-orchestration-bench validate-native-expansion-gate
```

Write the complete inspectable artifact:

```bash
uv run continual-orchestration-bench create-native-expansion-gate
```

The default artifact is
`data/candidate_selection/native_expansion_2x2_gate.json`.

## Current Result

The deterministic gate accepts all 16 episodes. Across the gold executions:

- 52 state-changing native tool calls execute without errors;
- every required-action omission is rejected;
- every prohibited action is rejected;
- all eight post-shock stale-policy replays are rejected;
- every pinned native seed's recommended tools are present in the common
  catalog.

This establishes benchmark construction validity. It does not establish
memory benefit or post-shock recovery.

## Fresh Stateless Calibration

Run one Policy A and one Policy B episode from every family:

```bash
uv run continual-orchestration-bench run-native-expansion-calibration \
  --episodes 0,1,2,3,8,9,10,11 \
  --output results/native-expansion-balanced-8-stateless-sonnet5.json \
  --run-bedrock
```

This is a capability and difficulty check, not a continual-learning result.
Each episode receives fresh model context. The command checkpoints after every
episode and supports `--resume`.

The completed balanced calibration passed 7/8 episodes while using 4.12x the
deterministic gold tool calls. See
`docs/NATIVE_EXPANSION_CALIBRATION.md` for the assertion-level audit and
interpretation.

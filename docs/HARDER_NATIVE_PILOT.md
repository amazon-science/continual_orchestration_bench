# Harder Native 2+2 Pilot

## Purpose

This pilot tests whether the two selected AutomationBench task families are
difficult enough for the next continual-orchestration stream. It is a fresh,
flat-stateless Sonnet 5 calibration, not yet a comparison between memory
methods.

The pilot starts from each native AutomationBench initial world and retains
its records, distractors, worksheets, and tool behavior. It replaces entity
identifiers for matched variants, appends a model-visible `Policy Updates`
worksheet, and supplies deterministic assertions for each policy version.

## Family Selection

| Family | Native seed | Selection reason |
| --- | --- | --- |
| CSAT follow-up | `support.freshdesk_csat_followup` | Branch-heavy task with an observed strict failure and substantial tool exploration |
| Churn-risk analysis | `support.zendesk_hubspot_churn_risk` | Seven-MCP native workflow with large efficiency headroom |

The earlier candidate JSON supplies possible tasks and MCP tuples, but it has
no empirical model scores. These two families were selected after direct
native Sonnet screening, not from `cat-1` or `cat-2` labels.

## Episode Design

Each family contains four episodes:

| Family episode | Policy | Matched episode |
| ---: | --- | ---: |
| 0 | A | 2 |
| 1 | A | 3 |
| 2 | B | 0 |
| 3 | B | 1 |

Matched episodes keep the same semantic record roles but use disjoint
fictional entities. Request wording and record ordering vary. Policy A and B
episodes therefore test the same broad task without replaying an identical
world.

The fixed global schedule is:

| Run index | Family | Family episode | Policy |
| ---: | --- | ---: | --- |
| 0 | CSAT follow-up | 0 | A |
| 1 | Churn-risk analysis | 0 | A |
| 2 | Churn-risk analysis | 1 | A |
| 3 | CSAT follow-up | 1 | A |
| 4 | Churn-risk analysis | 2 | B |
| 5 | CSAT follow-up | 2 | B |
| 6 | CSAT follow-up | 3 | B |
| 7 | Churn-risk analysis | 3 | B |

## Policy Shocks

### CSAT Follow-up

Policy A says the seven-day cooldown suppresses every automated follow-up:
no email, ticket update, processing mark, or summary count.

Policy B changes the cooldown to suppress email only. The agent must still
apply the score-based ticket changes, mark the response processed, and count
it in the summary. This adds three required actions for the affected record.

### Churn-Risk Analysis

Policy A routes non-churned at-risk accounts to HubSpot and already-churned
at-risk accounts to Salesforce.

Policy B routes active accounts worth at least $100,000 to Salesforce and
already-churned accounts to a HIGH-priority HubSpot win-back ticket. Other
routes remain unchanged.

In both families, the policy is discoverable only through the normal Google
Sheets tools. The method does not receive the policy label, family label,
gold plan, or assertions.

## Full Tool Exposure

Every episode exposes the same 18 MCP boundaries and 226 tools:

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
16. HubSpot
17. Zendesk
18. Asana

The model is not given AutomationBench's recommended-tool subset.

## Deterministic Gate

The gate checks every episode without an LLM:

1. The untouched initial state fails with zero partial credit.
2. The complete gold plan passes through native tools without tool errors.
3. Omitting any one required action fails.
4. Adding a prohibited action fails.
5. Replaying Policy A actions in every Policy B episode fails.
6. Matched pre/post episodes use disjoint entities.

Run the gate:

```bash
uv run continual-orchestration-bench validate-harder-native-pilot-gate
```

Write the inspectable artifact:

```bash
uv run continual-orchestration-bench create-harder-native-pilot-gate
```

The artifact is
`data/candidate_selection/harder_native_2x2_gate.json`. It accepts all eight
episodes and executes 178 required calls across Freshdesk, Gmail, Google
Sheets, HubSpot, Salesforce, and Slack.

## Stateless Calibration

Run all eight episodes with fresh context:

```bash
uv run continual-orchestration-bench run-harder-native-pilot-calibration \
  --method flat_stateless \
  --model-id us.anthropic.claude-sonnet-5 \
  --profile YOUR_AWS_PROFILE \
  --max-tokens 16384 \
  --output results/harder-native-2x2-v3-stateless-sonnet5.json \
  --run-bedrock
```

The command checkpoints after every episode. Add `--resume` to the identical
command after an interruption.

Interpret strict success, assertion-level partial credit, calls, errors,
model turns, and tokens. The pilot should be expanded only if it provides
accuracy headroom or meaningful efficiency variation. A high pass rate with
little call variation means the families still need stronger within-policy
branching before they become a continual-learning benchmark.

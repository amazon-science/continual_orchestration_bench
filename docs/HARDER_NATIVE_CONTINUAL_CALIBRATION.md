# Harder Native Continual Calibration

## Setup

We ran fresh-context `us.anthropic.claude-sonnet-5` on one Policy A and one
Policy B episode from both harder-native task families.

| Setting | Value |
| --- | --- |
| Method | `flat_stateless` |
| Run indices | `0,1,16,17` |
| Families | CSAT follow-up and churn-risk analysis |
| Tool exposure | 226 tools across 18 MCPs |
| Maximum output tokens | 16,384 |
| Evaluator | `harder-native-continual-8x8.v2` |

The canonical run artifact is not included in this repository. Users can
regenerate it with the commands in [Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations).

## Audited Result

| Run | Family | Policy | Strict | Partial | Calls | Gold | Inflation | Turns |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | CSAT follow-up | A | Yes | 1.000 | 40 | 31 | 1.29x | 8 |
| 1 | Churn-risk analysis | A | Yes | 1.000 | 26 | 12 | 2.17x | 10 |
| 16 | CSAT follow-up | B | No | 0.923 | 42 | 34 | 1.24x | 9 |
| 17 | Churn-risk analysis | B | Yes | 1.000 | 27 | 12 | 2.25x | 11 |

Aggregate:

- strict success: 75% (3/4);
- mean assertion partial credit: 98.08%;
- actual tool calls: 135;
- deterministic gold calls: 89;
- aggregate call inflation: 1.52x;
- mean model invocations: 9.5;
- tool execution errors: 0.

This slice has both accuracy and efficiency headroom. Churn is strictly
correct but uses more than twice the deterministic write plan. CSAT Policy B
fails despite 92.3% partial credit.

## Genuine Failure

In Policy B CSAT, the model saw two rows for the same ticket. One duplicate
row was already processed, so it incorrectly treated the separate unprocessed
Medium response as complete. It omitted the Freshdesk note, sheet processing
mark, and one Medium count in Slack.

This is not an exact stale Policy A replay. The model correctly applied the
new cooldown rule to the affected Low response. The failure is cross-record
identity reconciliation, which is a useful source of task difficulty.

## Evaluator Audit

The first smoke exposed three specification problems:

1. Churn ticket assertions required an unrequested exact description phrase.
2. Churn Slack assertions required `Salesforce tasks` although the
   model-visible configuration says `SF tasks`.
3. CSAT Policy A did not explicitly say whether a cooldown response should
   remain `Processed=No`.

Evaluator v2 removes the two formatting constraints and explicitly states the
Policy A processing behavior in the worksheet. The two unchanged churn
executions rescore to strict success. Policy A CSAT was rerun against the
clarified visible policy and passed. Policy B CSAT's visible world did not
change and its genuine failure remains.

The canonical artifact records both `evaluation_history` and
`execution_merge_history`; it does not silently replace the original
execution.

## Interpretation

Four fresh-context episodes cannot measure continual learning or shock
recovery. They only calibrate task validity and difficulty.

The next experiment should run all 32 episodes for:

1. `flat_stateless`;
2. `compact_icl`.

Compare early versus late Policy A, immediate Policy B, recovery lag,
actual-to-gold call inflation, and exact stale-policy failures. A shock claim
requires a stateful method's trajectory, not the stateless pre/post difference
in this calibration.

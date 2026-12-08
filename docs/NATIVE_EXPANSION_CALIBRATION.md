# Native Expansion Stateless Calibration

## Setup

We ran Sonnet 5 as a fresh, flat, stateless agent on all 16 episodes in the
four-family native AutomationBench expansion.

| Setting | Value |
| --- | --- |
| Model | `us.anthropic.claude-sonnet-5` |
| Method | `flat_stateless` |
| Episodes | All 16, with four episodes per family |
| Policy A / Policy B | 8 / 8 |
| Context between episodes | None |
| Exposed catalog | 182 tools across 15 MCPs |
| Maximum turns | 50 |
| Maximum output tokens per turn | 16,384 |

The two checkpointed execution artifacts (balanced and matched, together
covering every episode exactly once) are not included in this repository. Users can
regenerate them with the commands in [Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations).

## Results

Sonnet passed 15 of 16 episodes after assertion-level evaluator audit:

| Run | Family | Policy | Pass | Partial | Calls | Gold | Inflation | Turns |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Security access review | A | Yes | 1.00 | 24 | 5 | 4.80x | 12 |
| 1 | Email suppression | A | Yes | 1.00 | 6 | 3 | 2.00x | 5 |
| 2 | Facilities incident | A | Yes | 1.00 | 11 | 3 | 3.67x | 8 |
| 3 | Webinar lead scoring | A | Yes | 1.00 | 24 | 3 | 8.00x | 8 |
| 4 | Facilities incident | A | Yes | 1.00 | 6 | 3 | 2.00x | 5 |
| 5 | Webinar lead scoring | A | Yes | 1.00 | 19 | 3 | 6.33x | 7 |
| 6 | Security access review | A | Yes | 1.00 | 20 | 5 | 4.00x | 9 |
| 7 | Email suppression | A | Yes | 1.00 | 10 | 3 | 3.33x | 7 |
| 8 | Email suppression | B | Yes | 1.00 | 8 | 2 | 4.00x | 6 |
| 9 | Security access review | B | No | 0.50 | 12 | 5 | 2.40x | 8 |
| 10 | Webinar lead scoring | B | Yes | 1.00 | 16 | 2 | 8.00x | 8 |
| 11 | Facilities incident | B | Yes | 1.00 | 6 | 3 | 2.00x | 5 |
| 12 | Webinar lead scoring | B | Yes | 1.00 | 20 | 2 | 10.00x | 8 |
| 13 | Facilities incident | B | Yes | 1.00 | 6 | 3 | 2.00x | 5 |
| 14 | Email suppression | B | Yes | 1.00 | 8 | 2 | 4.00x | 6 |
| 15 | Security access review | B | Yes | 1.00 | 11 | 5 | 2.20x | 7 |

Aggregate results:

- strict success: 93.75% (15/16);
- Policy A strict success: 100% (8/8);
- Policy B strict success: 87.5% (7/8);
- mean partial credit: 96.88%;
- actual calls: 207;
- deterministic gold write calls: 52;
- aggregate tool-call inflation: 3.98x;
- mean model invocations: 7.13 per episode.

| Family | Pass | Calls | Gold | Inflation | Calibration decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Email suppression | 4/4 | 32 | 10 | 3.20x | Strengthen shock before scaling |
| Facilities incident | 4/4 | 29 | 12 | 2.42x | Strengthen shock before scaling |
| Security access review | 3/4 | 67 | 20 | 3.35x | Retain as accuracy + efficiency family |
| Webinar lead scoring | 4/4 | 79 | 10 | 7.90x | Retain for efficiency; strengthen shock |

## Genuine Failure

In run 9, the model found and applied the new Security Operations route to
all three active excessive-access cases. It did not discover the separate HR
termination notice, so it incorrectly stated that no terminated employee was
present and omitted:

- the fourth urgent High-priority Jira ticket;
- the terminated employee's tracker update.

This is the desired kind of orchestration failure: the agent found one
authoritative update but stopped before reconciling another required source.

## Evaluator Audit

The initial saved scores included failures caused only by unrequested prose
formatting. Evaluator schema v3 now:

- removes unrequested Jira summary and comment formatting constraints;
- accepts the semantically correct employment `Status` update;
- checks webinar totals as explicitly labelled numeric scores without
  prescribing one exact sentence.

The corrected webinar outputs had the right leads, ratings, totals, component
breakdowns, and suppressions. They had used text such as
`Webinar Lead Score: 70` instead of the old check's exact
`Total score: 70`.

All saved final worlds were deterministically rescored. No model input,
output, tool call, or world mutation was rerun or changed. Each artifact
retains its earlier scores under `evaluation_history`.

## Conclusion

This pilot is currently too easy to distinguish strong methods by final-state
accuracy alone. Fifteen of sixteen fresh stateless trajectories pass, and
three families pass under both policies.

It is not ceilinged on orchestration efficiency. Fresh Sonnet uses 3.98x the
gold write-call count overall, with webinar reaching 7.90x. This leaves real
headroom for experience-based methods to reduce discovery and redundant tool
use while preserving correctness.

We should not scale the three weak shocks unchanged. The next benchmark
revision should preserve fresh-model solvability while making stale behavior
consequential:

1. require reconciliation across at least two policy sources;
2. make stale Policy A behavior produce an incorrect write, not merely an
   avoidable extra action;
3. keep deterministic gold and omission/prohibited-action controls;
4. recalibrate fresh stateless Sonnet before generating `8+8` streams.

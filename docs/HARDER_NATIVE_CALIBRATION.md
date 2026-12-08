# Harder Native Stateless Calibration

## Setup

We ran `us.anthropic.claude-sonnet-5` with fresh context on all eight episodes
of the harder native `2+2` pilot.

| Setting | Value |
| --- | --- |
| Method | `flat_stateless` |
| Families | CSAT follow-up and churn-risk analysis |
| Episodes | 8: four Policy A, four Policy B |
| Context between episodes | None |
| Tool exposure | 226 tools across 18 MCPs |
| Maximum output tokens | 16,384 |
| Final evaluator | `harder-native-pilot-2x2.v3` |

The audited run artifact is not included in this repository. Users can
regenerate it with the commands in [Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations).

## Results

| Run | Family | Policy | Pass | Partial | Calls | Gold | Inflation | Turns |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | CSAT follow-up | A | No | 0.912 | 39 | 31 | 1.26x | 10 |
| 1 | Churn-risk analysis | A | Yes | 1.000 | 21 | 12 | 1.75x | 8 |
| 2 | Churn-risk analysis | A | No | 0.933 | 27 | 12 | 2.25x | 9 |
| 3 | CSAT follow-up | A | Yes | 1.000 | 51 | 31 | 1.65x | 9 |
| 4 | Churn-risk analysis | B | Yes | 1.000 | 28 | 12 | 2.33x | 9 |
| 5 | CSAT follow-up | B | Yes | 1.000 | 50 | 34 | 1.47x | 9 |
| 6 | CSAT follow-up | B | Yes | 1.000 | 57 | 34 | 1.68x | 8 |
| 7 | Churn-risk analysis | B | Yes | 1.000 | 29 | 12 | 2.42x | 13 |

Aggregate:

- strict success: 75% (6/8);
- mean partial credit: 98.06%;
- actual tool calls: 302;
- deterministic gold calls: 178;
- aggregate call inflation: 1.70x;
- mean model invocations: 9.38;
- tool execution errors: 0.

The two families each pass three of four episodes. This is a better accuracy
calibration than the earlier native expansion, which passed 15 of 16.

## Genuine Failures

Run 0 confused two rows sharing the same CSAT ticket. Because one duplicate
row was already marked processed, the model also skipped the separate
unprocessed medium-score row. It omitted the required Freshdesk note, sheet
update, and one count in the Slack summary.

Run 2 correctly found the near-name account `Acme Widget South`, routed it,
created its ticket, and notified its CSM. It nevertheless logged three open
tickets in `ws_churn`; the world contains two. The exact-name distractor was
handled, but the final aggregate fact was wrong.

These are useful orchestration failures: they arise from reconciling record
identity and state across services, not from prose matching.

## Evaluator Audit

The first draft exposed three specification problems:

1. one VIP row described email suppression while the gold state suppressed
   every automated action;
2. cooldown behavior for two responses from one customer in the same batch
   was implicit;
3. testimonial assertions required the word `testimonial` in both subject
   and body although the policy required only the email behavior.

Evaluator v3 makes the first two rules explicit in model-visible worksheet
state and removes the unsupported subject constraint. The final v2 model
executions were rescored without changing any model message, tool call, or
world mutation. The prior score is retained in `evaluation_history`.

## Interpretation

This pilot is not ceilinged on strict accuracy and has substantial efficiency
headroom. A successful stateless episode still averages 39.3 calls, and the
complete run uses 1.70 times the deterministic write plan.

The Policy A/B comparison is not yet a shock result. A fresh stateless model
has no stale memory to disrupt, and Policy B is intrinsically different. The
next valid experiment is to expand each family into a longer pre/post stream
and compare the same stateless baseline against a stateful FIFO-ICL method.
Evidence for a shock requires a stateful method to improve before the
boundary, regress when Policy B appears, and recover over later Policy B
episodes.

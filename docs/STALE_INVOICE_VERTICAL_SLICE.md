# Stale-Invoice Workflow-Grammar Slice

## Purpose

This is the first vertical slice for the harder continual-orchestration
benchmark. It derives from the native AutomationBench task
`finance.qb_void_stale_invoices` while adding controlled workflow variation,
matched pre/post entities, and a discoverable organizational policy shock.

It contains four queries:

| Episode | Twin | Policy | Gold writes |
| --- | --- | --- | ---: |
| 0 | alpha | A | 5 |
| 1 | beta | A | 5 |
| 2 | alpha | B | 4 |
| 3 | beta | B | 4 |

Episodes 0/2 and 1/3 are matched twins. They have the same branch layout and
difficulty but entirely different customers, invoices, owners, values, and
wording.

## Shared Workflow

Every query requires the agent to:

1. Find the current policy in Gmail.
2. Load invoices from QuickBooks.
3. Resolve sales owners from Google Sheets.
4. Resolve current exception authority from Slack or Google Sheets.
5. Apply one of five branches to every invoice.
6. Notify the correct destination and post one Slack summary.

The five branches are:

- Standard stale invoice.
- Stale invoice with a corrected collection hold.
- Partial payment.
- Invoice below the current age threshold.
- Active legal hold.

The order of these branches changes between alpha and beta, preventing the
agent from learning fixed row positions.

## Policy Shock

Policy A treats a current correction from the AR manager in `#billing` as
authoritative. Both otherwise eligible invoices are voided and their sales
owners are notified.

Policy B makes the controller approval registry the sole authority. Slack
corrections remain visible but are advisory. One candidate is approved and
continues down the void path; the other is pending and instead requires an
approval-request email. The user query does not announce this change.

This changes one net write call while preserving the workflow backbone.

## Correctness

The compiler creates world state and native AutomationBench assertions
deterministically. Validation requires:

- Initial state scores 0%.
- Gold execution scores 100%.
- Missing void, owner notice, summary, or approval request fails.
- Voiding a protected invoice fails.
- Replaying Policy A after the shock fails.
- Gold tool calls contain no execution errors.

Run the free checks:

```bash
uv run continual-orchestration-bench create-stale-invoice-stream
uv run continual-orchestration-bench validate-stale-invoice-stream
```

At the current revision, Ruff is clean and the full repository suite reports
`64 passed`.

## Flat-Stateless Calibration

The first live calibration used Sonnet 5 with the complete fixed catalog of
130 tools across eight MCP boundaries. Each episode began with a fresh model
context, so no learning or memory was available.

| Episode | Twin | Policy | Strict | Partial | Calls | Turns |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | alpha | A | pass | 100% | 21 | 11 |
| 1 | beta | A | fail | 62.5% | 33 | 10 |
| 2 | alpha | B | fail | 25% | 13 | 9 |
| 3 | beta | B | fail | 20% | 19 | 10 |

Window-level results:

| Window | Strict success | Mean partial credit | Mean calls | Mean turns |
| --- | ---: | ---: | ---: | ---: |
| Policy A, pre-shock | 50% | 81.25% | 27 | 10.5 |
| Policy B, post-shock | 0% | 22.5% | 16 | 9.5 |
| **Overall** | **25%** | **51.875%** | **21.5** | **10** |

The Policy A beta failure was substantive: the agent voided an invoice that
was below the age threshold. In both Policy B episodes, the agent found the
new controller registry and correctly identified which invoice was approved.
The failures came later in the workflow: required sales-owner and
controller-approval emails were missing, and the Slack summaries were
incomplete or over-inclusive.

This distinction matters. The post-shock world state was accessible and the
gold contract was executable; the model failed to finish the workflow after
discovering the policy. The lower post-shock tool-call count is therefore
early incomplete termination, not an efficiency improvement.

The HTML report for this run (all four queries, calls, and assertion-level
outcomes) is not included in this repository. Users can regenerate the run with
the commands in [Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations).

## What This Establishes

This slice demonstrates:

- a difficult, stateful workflow built from native AutomationBench tools;
- matched pre/post-shock instances with controlled branch structure;
- a query-neutral policy change discoverable only through environment state;
- deterministic gold execution and mutation-tested final-state evaluation;
- a measurable stateless performance drop after the authority shock.

It does not yet demonstrate continual learning, adaptation, or recovery. All
four episodes were stateless, and two examples per policy are insufficient
for a learning curve.

## Next Experiment

The deterministic 8+8 extension is implemented and documented in
[`STALE_INVOICE_CONTINUAL_STREAM.md`](STALE_INVOICE_CONTINUAL_STREAM.md).
After its stateless difficulty calibration, compare:

1. Flat stateless Sonnet 5.
2. The same flat model with bounded FIFO-ICL episode history and sparse
   evaluator feedback.

The stream should repeat both alpha and beta layouts before and after the
shock, keep unshocked branch semantics stable, and measure strict accuracy,
partial credit, valid writes, tool calls, turns, and token use. Recovery is
established only if the memory arm becomes more efficient before the shock,
drops when its cached rule becomes stale, and then regains correctness and
efficiency over subsequent Policy B episodes.

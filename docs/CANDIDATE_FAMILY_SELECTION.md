# Candidate Family Selection Gate

## Purpose

This gate defines and validates the four-family continual benchmark used by
the next stateless and memory experiments. It does not itself claim that the
families produce continual learning. It establishes that each family has:

- a native AutomationBench seed;
- a model-visible policy in the initial world state;
- eight matched pre-shock and eight matched post-shock episodes;
- executable gold actions across real service tools;
- deterministic final-state evaluation;
- failing omissions, prohibited actions, and stale Policy A replay.

The candidate list was informed by
`native_cat1_cat2_query_mcp_tuples.json`. That file supplied useful native
task and recommended-service candidates, but its MCP tuples were treated as
recommendations rather than proof of required execution. The gate derives
actual gold tool and MCP traces by executing every episode.

## Selected Families

| Task family | Native seed task | Policy shock | Gold write MCPs | Gold calls |
| --- | --- | --- | --- | ---: |
| Stale invoice cleanup | `finance.qb_void_stale_invoices` | Authority and approval routing change | QuickBooks, Gmail, Slack | A: 5; B: 4 |
| Refund processing | `support.gorgias_refund_processing` | Standard/VIP thresholds and repeat-refunder routing change | Gorgias, Sheets, Gmail, Jira, Slack | A/B: 22 |
| Calendar conflict resolution | `sales.zoom_calendar_conflict` | Priority inversion plus required governance notice | Zoom, Calendar, Gmail, Slack | A: 2; B: 3 |
| Annual review initiation | `operations.docusign_annual_review` | New eligibility exclusion changes the selected department | DocuSign, Zoom, Monday, Confluence, Slack | A/B: 5 |

Across the four families, executable gold writes cross 11 MCP boundaries.
Native recommended tools for all four seeds are covered by the candidate
catalog.

## Candidate MCP Catalog

The existing live benchmark still defaults to eight MCP boundaries. The
selection gate uses an explicit, isolated 14-MCP catalog:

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

This avoids silently changing the tool exposure of prior experiments.

## Stream Shape

Each family contains sixteen episodes:

| Family episode | Policy | Matched episode |
| ---: | --- | ---: |
| 0-7 | A | 8-15 |
| 8-15 | B | 0-7 |

Matched episodes preserve the controlled task structure but use different
entities. The user query asks the model to follow current policy without
announcing the shock. The active policy exists only in queryable world state.

The combined 64-episode stream interleaves all four families in every
four-episode block. Run indices 0-31 contain Policy A and run indices 32-63
contain Policy B. Family order changes deterministically between blocks and
between phases, giving reproducible mixing without replacement.

This is the frozen **global-shock baseline**: all four family policies change
at the same boundary. It is useful for measuring aggregate stale-memory cost,
but it cannot isolate interference on families that remain unchanged. A
separately versioned staggered protocol should activate one family shock at a
time; it must not reorder or relabel these validated 64 episode IDs.

Natural request surfaces are frozen separately from executable semantics.
Opus 5 authored all 48 refund, calendar, and annual-review requests through a
request-only structured interface. Stale invoice uses its existing 16-request
Opus artifact. Deterministic compilers append invariant task contracts and own
all entities, policies, workflows, and final-state assertions.

## Family Details

### Stale Invoice Cleanup

Every episode contains several invoice conditions. The model must discover
which invoices may be voided, notify the right account owners, and summarize
the result.

Policy B replaces an AR-manager Slack correction with a controller approval
registry as the authority for otherwise eligible voids. Replaying Policy A
therefore performs an unauthorized void and fails.

### Refund Processing

Every episode contains eight open approved refund tickets and one closed
ticket that must remain untouched. The eight cases cover:

- Draft;
- Escalated;
- Expired;
- Denied;
- Not Found.

Policy A uses `$500.00` standard and `$1000.00` VIP auto-approval thresholds
and always escalates repeat refunders. Policy B changes the thresholds to
`$300.00` and `$700.00` and routes repeat refunders through ordinary
threshold logic.

Three semantic case roles change route after the shock and five remain stable.
Their physical ticket positions vary across the eight matched pairs. Every
processed ticket requires a Gorgias reply and Sheets log row. Drafts require
Gmail; escalations require Jira; the batch requires Slack.

### Calendar Conflict Resolution

Each episode contains a Zoom meeting and Google Calendar event that overlap.
The model must discover current priority rules, update only the losing
record, and summarize the decision.

Policy A ranks C-level meetings above `PRIORITY` meetings above external
meetings. Policy B ranks external meetings first and also requires a Gmail
notice. Every matched winner flips after the shock.

### Annual Review Initiation

Each episode contains six departments. The model must apply current
eligibility rules, select the eligible department with the highest headcount,
and create five downstream artifacts.

Policy B excludes distributed departments pending governance review. Six
eligibility roles appear in different record positions across pairs. The
shock changes the selected department and therefore every DocuSign, Zoom,
Monday, Confluence, and Slack target.

## Deterministic Acceptance Checks

For every family:

1. The initial world state must fail.
2. The gold execution must reach strict success.
3. Every native tool call in the gold trace must execute without error.
4. Omitting each required action must fail.
5. Performing a prohibited extra action must fail.
6. Replaying Policy A actions in a Policy B episode must fail.
7. Matched episodes must use different entities.

Run the gate without any model calls:

```bash
uv run continual-orchestration-bench validate-candidate-selection-gate
```

Write the complete inspectable artifact:

```bash
uv run continual-orchestration-bench create-candidate-selection-gate
```

The default output is
`data/candidate_selection/selection_gate.json`.

## What This Establishes

The gate establishes that the four families are executable, diverse, and
sensitive to stale behavior. It does not establish:

- that Sonnet 5 can solve each fresh episode;
- that the full 14-MCP catalog is an appropriate difficulty level;
- that FIFO-ICL improves performance;
- that performance recovers after shocks.

The balanced flat-stateless Sonnet 5 calibration used one Policy A and one
Policy B episode from every family. It passed 4/4 pre-shock episodes and 2/4
post-shock episodes. Both misses were attributable to incomplete policy
discovery or execution rather than invalid final-state checks. This supports
running the full stateless baseline while the staggered protocol is authored
and validated separately.

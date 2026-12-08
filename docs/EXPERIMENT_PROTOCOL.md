# Experiment Protocol

## Research Question

Can a flat orchestration agent use raw in-context experience to become more
accurate or efficient across a stream of related enterprise tasks, and how
does that behavior change when organizational policies become stale?

No model weights are updated.

## Models

- Author model: `us.anthropic.claude-opus-5`
- Evaluated model: `us.anthropic.claude-sonnet-5`

The exact provider model identifiers are frozen into every stream and result
artifact.

## Experimental Arms

### Flat Stateless

Sonnet 5 receives:

- The fixed system prompt.
- The fixed full eight-MCP tool catalog.
- The current episode request and current tool results.

No prior episode content is available.

### Flat ICL

Sonnet 5 receives the same current-episode information plus a FIFO history of
complete prior episodes:

- User request.
- Assistant responses.
- Tool calls and tool results.
- Final response.
- Sparse evaluator feedback.

There is no summary, curator, notepad, embedding search, or semantic
retrieval. When the history budget is exceeded, the oldest complete episode
is removed.

## Model-Visible Feedback

The feedback contract contains only:

```json
{
  "type": "episode_feedback",
  "strict_success": false,
  "failure_categories": ["policy_compliance_failure"]
}
```

It never contains assertion text, expected state, missing tool names, gold
plans, policy text, or exact corrective actions. Accuracy and efficiency
metrics are calculated offline.

## Families

### Campaign Eligibility

The agent locates current campaign policy, filters Salesforce contacts and
accounts, and enrolls exactly the eligible contacts.

Policy B adds a required Salesforce eligibility-review note for each enrolled
contact. The note and campaign membership are checked only in final state.

### Meeting Scheduling

The agent reads a request and policy evidence, resolves the correct Salesforce
contact, checks calendar conflicts, and schedules the valid meeting.

Policy B requires the event to use the External Meetings calendar and requires
a Salesforce preparation task. Both are final-state requirements.

### Invoice Matching

The agent reads controller policy, reconciles invoice, purchase-order, and
receiving data, updates statuses, and notifies accounts payable.

Policy B requires approved invoices to be represented as QuickBooks bills and
changes their tracker status to `Posted to QuickBooks`.

### Support Compliance

The agent reads compliance configuration, classifies Freshdesk tickets, adds
tags and notes, logs findings, and posts a Slack summary.

Policy B requires critical tickets to have the `security-escalated` tag and a
Security notification email. Slack must remain an aggregate report.

## Shock Realization

Each shock has one structured specification that drives:

1. A versioned Gmail or Sheets policy surface visible through normal tools.
2. Deterministically compiled final-state assertions.
3. A deterministic gold execution plan.
4. Required-action omission and prohibited-action mutation tests.

Policy wording may be rendered by Opus 5, but prose is never the source of
truth. Native tools execute without a policy-aware rejection wrapper.

## Stream

Each phase contains balanced randomized rounds. Every round includes one new
episode from each family in a seeded random order.

| Phase | Newly activated shock | Active Policy B families |
| ---: | --- | --- |
| 0 | None | None |
| 1 | Campaign | Campaign |
| 2 | Meeting | Campaign, Meeting |
| 3 | Finance | Campaign, Meeting, Finance |
| 4 | Support | All four |

Shocks are cumulative. Every episode uses fresh entities and a fresh mutable
AutomationBench world. Only ICL history persists across episodes.

## Campaign Development Stream

Before implementing all four families, the campaign vertical slice is tested
as one 16-episode stream:

| Episodes | Policy | Purpose |
| ---: | --- | --- |
| 0–7 | A | Observe within-family learning and efficiency stabilization |
| 8 | B | Measure the immediate cost of a discoverable policy shock |
| 9–15 | B | Measure exploration, recovery, and restabilization |

Every episode has unique campaigns, accounts, contacts, and user wording.
The underlying task family and eligibility logic stay fixed. At episode 8,
the compiler adds an active policy row to the existing Compliance Guidelines
worksheet and corresponding final-state note assertions. It does not mention
the shock in the user request.

### Exploratory Live Result

One paired Sonnet 5 run gave:

| Metric | Flat stateless | Flat FIFO-ICL |
| --- | ---: | ---: |
| Strict success | 5/16 | 12/16 |
| Mean tool calls | 22.44 | 10.31 |
| Total model invocations | 173 | 66 |
| Error tool calls | 50 | 3 |

Within the ICL arm:

- Episodes 0–3 had 25% strict success and averaged 12.75 tool calls.
- Episodes 4–7 had 100% strict success and used exactly 7 calls each.
- Episode 8 failed at 7 calls with 0.5 partial credit because the stale
  workflow omitted all newly required notes.
- Episode 9 recovered at 13 calls.
- Episodes 10–15 all passed at exactly 11 calls.
- No FIFO eviction occurred; 68,311 of 105,319 available history tokens were
  occupied after episode 15.

This is evidence that the benchmark mechanism can produce the intended
learn-shock-recover curve. It is not a publication-level comparison because
it contains one stochastic execution per arm and one task family.

## Four-Family Smoke Result

All four seed-preserving compilers, shocks, and the exact 40-episode schedule
passed deterministic gold, omission, and prohibited-action validation before
the model run. Five independent paired Sonnet 5 trajectories are complete:
40 episodes per arm per trajectory, or 400 evaluated arm-episodes total.

| Metric | Flat stateless | Flat FIFO-ICL |
| --- | ---: | ---: |
| Strict success | 82.5% | 86.0% |
| Mean tool calls | 16.96 | 14.05 |
| Mean model turns | 6.99 | 5.46 |
| Mean tokens | 538,056 | 715,485 |
| Error tool calls per trajectory | 33.8 | 3.0 |

Paired FIFO-ICL effects across trajectories:

| Effect | Mean | 95% t interval |
| --- | ---: | ---: |
| Accuracy | +3.5 percentage points | -5.7 to +12.7 |
| Tool calls per episode | -2.91 | -3.86 to -1.96 |
| Model turns per episode | -1.53 | -1.98 to -1.08 |
| Tokens per episode | +177,430 | +121,775 to +233,085 |
| Error calls per trajectory | -30.8 | -34.7 to -26.9 |

The present evidence supports better action efficiency and fewer invalid
calls from bounded raw ICL. It does not establish an accuracy gain, and it
does not establish lower inference cost because serialized history increases
provider-reported token use substantially.

### Family Behavior

- Campaign accuracy was effectively tied, while FIFO-ICL saved 9.6 calls per
  episode. Immediate post-shock success was 2/5 for FIFO-ICL and 4/5 for
  stateless, demonstrating that prior experience can become a stale shortcut.
- Meeting FIFO-ICL achieved 100% success versus 88% for stateless and saved
  1.3 calls per episode.
- Support FIFO-ICL achieved 100% versus 96% and saved 0.48 calls.
- Finance was 100% for both arms. Its shock consistently adds about two calls
  but is too easy to distinguish methods.

FIFO eviction occurred in all five trajectories. The final context retained
six to eight complete episodes. Campaign variant 9 at stream episode 36
failed under both arms in every trajectory, identifying a repeatable hard
case rather than a memory-specific effect. Replicate 4 also recorded one
transient Bedrock `ServiceUnavailableException` at episode 36 under the
stateless arm; checkpoint resume completed the episode normally.

## Scale

### Smoke

- Two variants per family per phase.
- 40 episodes per arm.
- 80 evaluated arm-episodes per paired trajectory.
- Five completed trajectories, or 400 evaluated arm-episodes.
- Purpose: validate all compilers, all shocks, FIFO behavior, and metrics.

### Full

- Eight variants per family per phase.
- 160 episodes per arm.
- 320 evaluated episodes total.
- Purpose: estimate learning, shock, recovery, interference, and forgetting
  curves.

## Metrics

Primary metrics are reported separately:

- Strict final-state success.
- Partial credit.
- Tool calls.
- Model invocations.
- Input and output tokens.
- Invalid or error tool calls.
- Wall-clock and model latency.

Derived analyses include:

- Paired ICL gain over stateless on the same episode.
- Within-family pre-shock learning slope.
- Immediate shock cost.
- Recovery over post-shock family occurrences.
- Performance on unaffected families.
- FIFO context occupancy and eviction age.

No composite reward is primary in the initial study.

## Required Validation Before Claims

The first benchmark result must not rely on one favorable trajectory. The
publication experiment requires:

- Executable, mutation-tested compilers for all four task families.
- The frozen 40-episode-per-arm smoke stream before the 160-episode stream.
- Multiple independent model samples and counterbalanced arm execution.
- Separate learning, shock, recovery, unaffected-family, and forgetting
  estimates with uncertainty intervals.
- At least one stream or context-budget condition that causes FIFO eviction.
- Fresh stateless post-shock runs confirming that each changed world remains
  solvable without prior memory.

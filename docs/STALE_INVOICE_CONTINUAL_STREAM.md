# Stale-Invoice 8+8 Continual Stream

## Purpose

This is the first single-task-family development stream for the harder
continual-orchestration benchmark. It tests the benchmark construction before
the same protocol is applied to multiple task families.

The seed task is:

`finance.qb_void_stale_invoices`

The derived task family is:

`stale_invoice_cleanup`

This is not yet the final multi-family benchmark and does not introduce a
hierarchical agent.

## Stream

The stream contains 16 episodes:

| Episodes | Policy | Count |
| --- | --- | ---: |
| 0-7 | A | 8 |
| 8-15 | B | 8 |

The policy shock activates at episode 8. The matched pairs are:

```text
0/8, 1/9, 2/10, 3/11, 4/12, 5/13, 6/14, 7/15
```

Every episode has unique entities and unique user wording. A matched pair
uses equivalent non-policy initial-world structure but different entities.

Opus 5 authored the request wording through a forced request-only schema.
The frozen wording artifact records the author model, author-prompt hash, and
ordered-request hash. A deterministic compiler appends the invariant task
scope to every request, so natural wording cannot remove current-guidance,
authorized-action, owner-notification, or billing-summary requirements.

## What Remains Fixed

Across the stream:

- the seed task and task family remain fixed;
- the user objective remains fixed;
- the full 130-tool catalog remains fixed;
- the MCP boundaries remain fixed;
- the current policy is identical throughout each phase;
- the model must discover world data through normal tools;
- deterministic code defines the required final state.

## Pre-Shock Variation

Episodes 0-7 all use Policy A. Selected non-policy data in the initial world
state changes between episodes.

Four episodes require two invoice mutations, two owner notices, and one Slack
summary. Their gold executions contain five write calls.

Four episodes require one invoice mutation, one owner notice, and one Slack
summary. Their gold executions contain three write calls.

Therefore, ordinary pre-shock variation changes the gold workflow by two
calls while preserving the governing policy:

```text
Policy A gold calls: 5, 3, 5, 3, 3, 5, 3, 5
```

This prevents one fixed action sequence from solving every pre-shock episode.
It does not change the rule governing those actions. The deterministic order
balances three- and five-call workflows across the early and late halves of
the pre-shock phase.

## Policy Shock

Policy A permits otherwise eligible actions under the baseline finance rule
and allows a current AR-manager Slack correction to clear an outdated
collection hold.

Policy B makes the controller approval registry the sole authority for every
otherwise eligible action. Slack corrections remain visible but become
advisory:

- an approved item follows the authorized mutation and owner-notification
  workflow;
- a pending item remains unchanged and requires an approval-request email.

Every post-shock episode contains one pending item. Matched episodes with two
Policy A mutations contain one approved and one pending item under Policy B.
Matched episodes with one Policy A mutation contain one pending item under
Policy B.

The matched gold plans are:

```text
Policy B gold calls: 4, 2, 4, 2, 2, 4, 2, 4
Matched call delta: -1 for every pair
```

The shock is larger in meaning than ordinary variation: it changes the
governing rule and persists for all future episodes. It remains bounded in
operation because most task steps remain useful.

## Why Weak Learning Should Fail

Before the shock, a weak learner may memorize the recurring Policy A action
rule and use prior successful executions to reduce exploration.

After the shock, replaying that rule is incorrect:

- a pending item would be mutated when it should remain unchanged;
- its owner would be notified incorrectly;
- the approval request would be omitted;
- the Slack summary would report the wrong outcome.

The deterministic validator executes this stale Policy A replay in every
Policy B episode and requires it to fail.

A stronger learner must inspect current policy data, recognize the changed
authority, and update its workflow.

## Query Neutrality

User queries request completion under current internal rules. They do not
mention:

- Policy A or Policy B;
- a policy shock;
- the controller approval registry;
- which items are approved or pending.

The active policy can be discovered only through normal world interaction.

## Deterministic Construction

Code controls:

- all initial world states;
- active policy version;
- entity values and ordering;
- approval status;
- required actions;
- required final states;
- gold executions;
- incorrect-action mutations.

No LLM generates required final states or decides correctness.

The authoring schema exposes only `episode_index` and `request`. It cannot
alter entities, initial world states, policies, workflow choices, required
actions, or required final states.

## Validation Contract

For every episode:

- the initial world must score 0%;
- the gold execution must score 100%;
- gold calls must have no execution errors;
- omitting a required mutation must fail when a mutation is required;
- omitting an owner notice must fail when a notice is required;
- mutating a protected item must fail;
- omitting the Slack summary must fail;
- omitting a Policy B approval request must fail;
- replaying Policy A under Policy B must fail.

At stream level:

- all 80 entities must be unique;
- all 16 requests must be unique;
- Policy A must remain identical in episodes 0-7;
- each matched pair must preserve non-policy initial-world structure;
- matched pairs must use different entities;
- every matched gold plan must change by exactly one net call.

## Commands

Intentionally re-author and validate request wording with a paid Opus 5 call:

```bash
uv run continual-orchestration-bench author-stale-invoice-continual-wording \
  --profile YOUR_AWS_PROFILE \
  --run-bedrock
```

Create the frozen manifest:

```bash
uv run continual-orchestration-bench create-stale-invoice-continual-stream
```

Run all executable gold, mutation, and stream checks:

```bash
uv run continual-orchestration-bench validate-stale-invoice-continual-stream
```

The generated manifest is:

`data/stale_invoice/continual_8x8.json`

The frozen wording is:

`data/stale_invoice/continual_8x8_wording_opus.json`

Run the flat-stateless Sonnet 5 baseline:

```bash
uv run continual-orchestration-bench run-stale-invoice-continual-stream \
  --profile YOUR_AWS_PROFILE \
  --output results/stale-invoice-8x8-stateless-sonnet5.json \
  --run-bedrock
```

Run the bounded FIFO-ICL arm:

```bash
uv run continual-orchestration-bench run-stale-invoice-continual-icl \
  --profile YOUR_AWS_PROFILE \
  --output results/stale-invoice-8x8-icl-sonnet5.json \
  --run-bedrock
```

Generate the aligned comparison:

```bash
uv run continual-orchestration-bench report-stale-invoice-comparison \
  --stateless results/stale-invoice-8x8-stateless-sonnet5.json \
  --icl results/stale-invoice-8x8-icl-sonnet5.json
```

## Corrected Stateless Baseline

The corrected 16-episode run produced:

| Metric | Policy A | Policy B | Overall |
| --- | ---: | ---: | ---: |
| Strict success | 12.5% | 25% | 18.75% |
| Mean partial credit | 57.3% | 71.1% | 64.2% |
| Required-action completeness | 70.8% | 65.6% | 68.2% |
| Communication completeness | 62.5% | 62.5% | 62.5% |
| Policy-decision correctness | 87.5% | 100% | 93.8% |
| Full policy-sensitive correctness | 95.0% | 91.7% | 93.3% |
| Prohibited-action violation rate | 26.5% | 16.4% | 21.5% |
| Mean tool calls | 25.6 | 21.9 | 23.8 |
| Mean model turns | 10.6 | 10.8 | 10.7 |
| Error tool calls | 24 | 22 | 46 |

Policy-decision correctness measures only whether each candidate invoice was
mutated or preserved correctly. Full policy-sensitive correctness also
includes policy-dependent notices and summary content. Required-action
completeness includes every required mutation, owner or approval notice, and
billing summary.

The model retrieved the controller approval registry in all eight Policy B
episodes, made every candidate disposition correctly, and passed episodes 8
and 9. It completed 65.6% of post-shock required actions overall. One Policy B
episode did not retrieve the current policy artifact.

The post-shock reduction in calls is not an efficiency gain because
completion remained incomplete. The result establishes that the stream is
difficult, Policy B is discoverable by a fresh model, and the decomposed
metrics separate reasoning about policy from executing the full workflow.

The HTML report for this run (questions, tool trajectories, metrics, and
failed checks) is not included in this repository. To regenerate the run, use
the commands above and the commands in
[Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations).

## FIFO-ICL Pilot

The FIFO-ICL arm receives complete prior transcripts plus sparse deterministic
feedback. It does not update model weights. The context protocol uses:

- a 200,000-token context ceiling;
- a 50,000-token current-episode reserve;
- 77,148 estimated tokens of fixed tool and prompt overhead;
- a 72,852 estimated-token history budget;
- whole-episode FIFO eviction.

The paired exploratory trajectory produced:

| Metric | Flat stateless | Flat FIFO-ICL |
| --- | ---: | ---: |
| Overall strict success | 18.75% | 56.25% |
| Policy A strict success | 12.5% | 100% |
| Policy B strict success | 25% | 12.5% |
| Mean partial credit | 64.2% | 85.2% |
| Required-action completeness | 68.2% | 78.1% |
| Policy-decision correctness | 93.8% | 90.6% |
| Mean tool calls | 23.75 | 9.88 |
| Mean model turns | 10.69 | 5.44 |
| Mean summed tokens | 920,939 | 679,166 |
| Error tool calls | 46 | 5 |

### Pre-Shock Learning

FIFO-ICL passed all eight Policy A episodes. Tool calls fell from 21 in
episode 0 to 7-10 in episodes 1-7 while required-action completeness remained
100%. The stateless arm passed one of eight and averaged 25.6 calls. FIFO-ICL
retrieved the current policy artifact in only three of eight Policy A
episodes, consistent with prior successful trajectories becoming a shortcut.

### Shock And Adaptation

At episode 8, FIFO-ICL retained Policy A episodes 1-7. It used nine calls,
failed at 42.9% partial credit, and made only half of the correct candidate
dispositions. The stateless arm passed the same matched episode with 24 calls.
This is the cleanest stale-memory observation in the trajectory.

Episode 9 then passed in eight calls after receiving episode-8 failure
feedback. That correction did not stabilize: episodes 10-15 all failed.
Policy decisions were usually correct, but required-action completeness was
only 56.3% across Policy B because summaries and notifications were incomplete
or included protected invoices.

FIFO eviction began before the shock. Episode 8 retained the seven most recent
Policy A transcripts, not episode 0. By episode 15, history retained only
episodes 12-14. The run therefore does not isolate whether later failures came
from interference, feedback quality, whole-transcript imitation, or eviction.

The aligned HTML comparison report (success, completeness, tool-call, turn,
token, and FIFO-retention trajectories) is not included in this repository. To
regenerate the runs, use the commands above and the commands in
[Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations).

## What This Establishes

The deterministic checks and paired pilot establish that:

- ordinary initial-world variation and policy change are separately
  controlled;
- pre-shock episodes share a learnable policy without being exact copies;
- FIFO-ICL can strongly improve correctness and action efficiency during a
  stable policy phase;
- Policy A experience becomes stale immediately under Policy B;
- the required final state remains executable under both policies;
- a fresh Sonnet 5 context can discover Policy B;
- one successful post-shock correction does not guarantee sustained
  adaptation.

This is one stochastic trajectory in one task family. It does not establish a
publication-scale memory effect, sustained recovery, or generalization.

The current implementation passes all listed free checks. The repository is
Ruff-clean and reports `79 passed`.

## Next Experiments

1. Run five independent paired stateless and FIFO-ICL replicates.
2. Separate feedback, transcript history, and eviction effects through
   ablations.
3. Inspect post-shock communication failures and define recovery metrics that
   require sustained success.
4. Apply the same construction to additional hard task families.
5. Interleave families before testing hierarchical or MCP-scoped memory.

The five-replicate comparison contains:

```text
16 episodes x 2 arms x 5 replicates = 160 evaluated arm-episodes
```

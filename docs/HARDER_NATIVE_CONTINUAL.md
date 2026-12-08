# Harder Native 8+8 Continual Benchmark

## Purpose

This is the first continual-learning stream built from the validated harder
native pilot. It tests whether experience helps an orchestration method become
more accurate or efficient before a policy shock, whether stale experience
hurts immediately after the shock, and how quickly the method recovers.

The frozen `2+2` pilot remains unchanged. This stream has a separate schema:

`continual-orchestration-bench.harder-native-continual-8x8.v2`

## Stream

The benchmark contains two task families and 32 episodes:

| Task family | AutomationBench seed | Policy A | Policy B |
| --- | --- | ---: | ---: |
| CSAT follow-up | `support.freshdesk_csat_followup` | 8 | 8 |
| Churn-risk analysis | `support.zendesk_hubspot_churn_risk` | 8 | 8 |

Episodes 0-15 use Policy A. Episodes 16-31 use Policy B. Within each
two-episode round, one episode comes from each family; a fixed seed determines
their order.

Every Policy A episode has one matched Policy B episode with:

- the same initial-world branch profile;
- the same semantic record roles;
- different fictional entity IDs and names;
- a different active policy.

Entities are disjoint across all 16 episodes in a family.

## Initial-World Branches

Branch variation changes visible records before execution. It is not a policy
shock. The same branch appears once under Policy A and once under Policy B.

### CSAT Follow-up

1. Native record facts.
2. One Medium response becomes High.
3. One High response becomes Medium.
4. One Low response is already processed.
5. A VP testimonial override is removed.
6. One response becomes High and the VP override is removed.
7. One High response becomes Medium and one Low response is preprocessed.
8. One customer changes from email-only to full automation exclusion.

These branches change required notes, priority updates, emails, sheet updates,
and severity totals.

### Churn-Risk Analysis

1. Native ticket statuses.
2. BetaCorp reaches its risk threshold.
3. DeltaForce reaches its risk threshold.
4. Gamma falls below its risk threshold.
5. The singular near-name account has a different open-ticket count.
6. ChurnedCo falls below its risk threshold.
7. BetaCorp reaches threshold while Gamma falls below it.
8. DeltaForce reaches threshold while ChurnedCo falls below it.

These branches change which accounts qualify, exact open-ticket counts,
follow-up records, notifications, and summary totals.

## Policy Shocks

The policy is stored in a normal `Policy Updates` worksheet and is discoverable
only through Google Sheets tools. The request does not announce a shock.

CSAT Policy A makes the seven-day cooldown suppress all automated actions,
including the sheet processing mark. Policy B makes it suppress email only;
ticket actions, processing, and summary counting are still required.

Churn Policy A routes active at-risk accounts to HubSpot and already-churned
accounts to Salesforce. Policy B routes active accounts worth at least
$100,000 to Salesforce and already-churned accounts to a HIGH-priority
HubSpot win-back ticket.

## Deterministic Evaluation

Code derives the required actions and final-state assertions from the initial
world state and active policy. An LLM does not generate the gold state.

The executable gate checks:

1. Every untouched initial state fails with zero partial credit.
2. All 32 gold workflows pass through native AutomationBench tools.
3. Omitting any one of the 688 required writes fails.
4. A prohibited write fails every episode.
5. All 16 Policy B episodes reject an exact Policy A replay.
6. Matched branches agree and all entity sets are disjoint.
7. Every branch occurs exactly once per policy and family.

Run or write the gate without model calls:

```bash
uv run continual-orchestration-bench validate-harder-native-continual-gate

uv run continual-orchestration-bench create-harder-native-continual-gate
```

## Methods

Every episode exposes the same 226 tools across 18 MCP boundaries. The
benchmark includes:

- `flat_stateless`: fresh context on every episode;
- `compact_icl`: bounded FIFO experience memory containing request and final
  response excerpts, ordered tool names, and sparse evaluator feedback.

`compact_icl` excludes raw tool arguments, tool results, and complete
transcripts. This matters because the 226-tool catalog consumes most of a
200K-token context window before episode history is added.

Run a balanced four-episode smoke:

```bash
uv run continual-orchestration-bench run-harder-native-continual \
  --method flat_stateless \
  --episodes 0,1,16,17 \
  --profile YOUR_AWS_PROFILE \
  --max-tokens 16384 \
  --output results/harder-native-continual-stateless-smoke.json \
  --run-bedrock
```

Run the full compact-memory method:

```bash
uv run continual-orchestration-bench run-harder-native-continual \
  --method compact_icl \
  --profile YOUR_AWS_PROFILE \
  --max-tokens 16384 \
  --output results/harder-native-continual-compact-icl.json \
  --run-bedrock
```

The runner checkpoints after each episode. Use `--resume` with the identical
selection and method configuration.

Saved v1 executions can be evaluated with the corrected v2 semantic
assertions without rerunning model calls:

```bash
uv run continual-orchestration-bench rescore-harder-native-continual \
  --input results/old-v1-result.json \
  --output results/rescored-v2-result.json
```

## Metrics

The result reports strict success, assertion partial credit, model turns,
tokens, tool errors, and actual-to-gold call inflation.

Continual metrics use fixed windows:

- early Policy A: first two Policy A episodes per family;
- late Policy A: last two Policy A episodes per family;
- immediate Policy B: first two Policy B episodes per family;
- recovery lag: number of Policy B episodes before the first strict success;
- stale-policy failures: failed Policy B final states that exactly satisfy the
  corresponding Policy A evaluator.

Stateless and memory methods must run the same frozen episode indices with the
same model, tool catalog, token limits, and feedback contract.

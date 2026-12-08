# Canonical 128-Episode Benchmark

## Purpose

The canonical method-comparison benchmark gives every task family the same
continual-learning structure:

- eight Policy A episodes;
- eight Policy B episodes;
- sixteen episodes per family;
- one persistent method instance across the full stream.

Policy restoration and matched no-shock controls are optional benchmark-level
extensions. They are not part of the canonical score.

## Task Families

The benchmark contains eight families:

| Task family | Source |
| --- | --- |
| `stale_invoice_cleanup` | Native AutomationBench seed expansion |
| `refund_processing` | Native AutomationBench seed expansion |
| `calendar_conflict_resolution` | Native AutomationBench seed expansion |
| `annual_review_initiation` | Native AutomationBench seed expansion |
| `csat_followup` | Harder native AutomationBench family |
| `churn_risk_analysis` | Harder native AutomationBench family |
| `event_registration_consent` | Deterministic Lucy-manifest reconstruction |
| `gdpr_scoped_authority` | Deterministic Lucy-manifest reconstruction |

The Lucy-derived executable files referenced by the shared manifest were not
available. The last two families are deterministic reconstructions of its
scenario and policy design, not byte-for-byte imports.

## Stream

The first 64 episodes use Policy A. The next 64 use Policy B. Within each
phase, episodes are organized into eight rounds. Every round contains exactly
one episode from every family in a deterministic randomized order.

This produces:

```text
8 families x (8 Policy A + 8 Policy B) = 128 episodes
```

Each Policy A episode has a matched Policy B episode with the same family
branch profile but different entities. Requests vary naturally within the
family and do not reveal benchmark policy labels.

## Evaluation

Every episode has a deterministic initial world state, discoverable policy,
gold action sequence, and final-state assertions. The gate verifies:

- the untouched initial world fails;
- the gold plan reaches strict success;
- omitting each required action fails;
- adding the prohibited action fails;
- replaying Policy A behavior under Policy B fails;
- matched branch profiles remain balanced;
- episode entities remain disjoint where required;
- all requested tools exist in the fixed 18-MCP, 226-tool catalog.

## Commands

Validate without model calls:

```bash
uv run continual-orchestration-bench validate-benchmark-gate
```

Run a balanced 16-episode smoke:

```bash
uv run continual-orchestration-bench run-benchmark \
  --episodes 0,1,2,3,4,5,6,7,64,65,66,67,68,69,70,71 \
  --method flat_stateless \
  --profile YOUR_AWS_PROFILE \
  --output results/unified-balanced-16.json \
  --run-bedrock
```

Omit `--episodes` to run all 128 episodes. Use the same command with
`--method compact_icl` or a custom method entry point for comparisons.

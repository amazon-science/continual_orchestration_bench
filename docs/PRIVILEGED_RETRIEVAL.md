# Privileged Retrieval Positive Control

## Status

Privileged Retrieval is implemented as an explicitly privileged positive
control. It is not an ordinary `CandidateMethod`, a deployable retrieval
system, or an upper bound.

The local source, Git history, stashes, benchmark bundles, and known
experiment packages were searched before implementation. No original
Privileged Retrieval runner or raw trajectory artifact was found.
The implementation therefore reproduces the paper-described behavior, but it
does not by itself reproduce the paper's numerical results.

## Information Boundary

The ordinary `CandidateMethod` contract is unchanged. Ordinary methods still
receive only:

- the current stream index;
- the current system prompt and request;
- the restricted task-tool runtime;
- their own scored transcript and sparse feedback after the episode.

The dedicated Privileged Retrieval runner adds an evaluator-side selector.
Only that selector receives:

- the task-family label;
- the policy-version label;
- the strict-success bit after scoring;
- the task-environment tool-call count.

The actor receives only a selected prior transcript. Family and policy labels
are never rendered into actor messages.

## Selector Contract

For the current `(task family, policy version)` pair, the selector:

1. considers only strict-successful, causally prior episodes;
2. preserves the complete actor transcript, including tool arguments and
   tool results;
3. selects the transcript with the fewest task-environment tool calls;
4. breaks a call-count tie in favor of the earlier source run index;
5. inserts the transcript verbatim, followed by successful sparse feedback,
   before the current request;
6. inserts no history on a key miss.

Policy A transcripts remain stored after the shock but are ineligible for a
Policy B lookup. The first Policy B occurrence for every family is therefore
a cold start.

## Checkpoint and Resume

The dedicated runner writes artifacts atomically. For every episode it:

1. runs and scores the actor;
2. checkpoints the complete scored result with its observation marked
   pending;
3. applies the post-score selector observation;
4. checkpoints the resulting selector-state digest.

On resume, completed episodes must form the exact selected stream prefix. The
runner replays each recorded selector decision, reconstructs selector state
from the scored episodes, applies any pending observation once, and skips the
already checkpointed actor execution.

## No-Model Verification

From `experiments/continual_orchestration_bench`:

```bash
uv run ruff check src tests examples

uv run pytest -q tests/test_privileged_retrieval.py
```

The offline replay fixture is:

`tests/fixtures/privileged_retrieval_selector_replay.json`

It covers family and policy isolation, failed-episode exclusion, minimum-call
selection, deterministic ties, Policy B cold start, and later Policy B
acquisition. The fixture is synthetic and must not be described as an
original Privileged Retrieval trajectory.

## Paid Smoke Command

Do not run this command without explicit authorization for paid Bedrock
execution. The selected legacy indices contain the first two occurrences of
every family under Policy A and Policy B. This tests initial misses, possible
same-policy hits, and the Policy B reset on the frozen paper stream:

```bash
uv run continual-orchestration-bench run-privileged-retrieval \
    --benchmark legacy64 \
    --episodes 0,1,2,3,4,5,6,7,32,33,34,35,36,37,38,39 \
    --model-id us.anthropic.claude-sonnet-5 \
    --profile YOUR_AWS_PROFILE \
    --max-turns 50 \
    --max-tokens 15000 \
    --output results/legacy64-privileged-retrieval-smoke.json \
    --run-bedrock
```

Resume the identical command with `--resume`.

Omit `--episodes` only for an explicitly authorized full 64-episode
numerical comparison. Use `--benchmark canonical128` for a fresh canonical
eight-family trajectory; legacy and canonical artifacts must not be combined
into one ranking.

## Artifact Metadata

The result records:

- `privileged: true`, `deployable: false`, and `role: positive_control`;
- the selector-only information access;
- the exact deterministic selection rule;
- each episode's family-policy key and hit/miss;
- selected source run index, source call count, and transcript digest;
- whether the post-score observation was applied and stored;
- a reconstructable selector-state digest after every episode.

## Canonical Freeze

The implementation was frozen locally on October 23, 2026 after paid Sonnet 5
validation against the paper's legacy 64-episode stream.

| Metric | Paper | Frozen validation |
| --- | ---: | ---: |
| Strict success | 52/64 | 52/64 |
| Mean reward | 0.71 | 0.7189 |
| Calls/reference on successes | 1.16x | 1.1504x |
| Tool errors | 25 | 38 |

The behavioral audit found:

- 45/45 memory-hit episodes passed;
- only strict-successful transcripts were stored;
- every retrieval used the exact family-policy key;
- all multi-candidate selections chose the fewest-call transcript;
- all minimum-call ties chose the earlier source episode;
- no future access, label leakage, or transcript truncation;
- completed-run resume made zero model calls and preserved the checkpoint
  byte-for-byte.

The raw paid-run evidence from this validation (checkpoint, selector audit,
run logs) is not part of this repository. Users can regenerate result
trajectories with the commands in
[Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations). The committed implementation, tests,
replay fixture, and documentation define the canonical Privileged Retrieval
positive control. Numerical differences at family level are treated as
stochastic trajectory variation; the selector and information-boundary
contract are frozen.

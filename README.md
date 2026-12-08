# Continual Orchestration Bench

Code, frozen benchmark data, and reproduction scripts for the paper
**Benchmarking Continual Learning in Orchestration Agents**.

> This code is being released solely for academic and scientific reproducibility purposes, in support of the methods and findings described in the associated publication. Pull requests are not being accepted in order to maintain the code exactly as it was used in the paper.

The per-episode result trajectories from the paper's Claude Sonnet 5 runs are
included in `paper/results/`. GPT-5.6 Terra ships as code only; to regenerate
its trajectories on Amazon Bedrock, follow
[Reproducing the paper's ablations](#reproducing-the-papers-ablations).

## Data and license

**Licenses**

| Path | License |
|---|---|
| Code (everything except `data/` and `paper/results/`) | CC-BY-NC-4.0 (`LICENSE`) |
| Dataset: `data/` and `paper/results/` | CC BY-NC-ND 4.0 (`data/LICENSE`, `paper/results/LICENSE`) |
| Portions of `data/` derived from AutomationBench (task families, world schemas, seed tasks) | MIT, Zapier, Inc. (`THIRD-PARTY-LICENSES`) |

The dataset must not be used to train AI models.

The dataset covers the 128 benchmark episodes and the Claude Sonnet 5 result
trajectories with their Mem0 audit logs. All companies, people, and records are
fictitious. GPT-5.6 Terra is code only, with no result files. The Stream 1
Privileged Retrieval trajectory is a re-run with the released runner. See
[`data/NOTICE.md`](data/NOTICE.md) for details. Third-party notices, including
AutomationBench (MIT), are in [`THIRD-PARTY-LICENSES`](THIRD-PARTY-LICENSES).

## What the benchmark measures

Enterprise orchestration agents often receive the same kind of request again
and again. An agent that learns from earlier requests can finish later ones
faster and more reliably. Meanwhile, the teams that own each service can change
the rules governing a workflow without notifying the agent.

Continual Orchestration Bench presents an agent with an ordered stream of
similar requests over simulated enterprise services. It grades every request
on the resulting service state. Partway through the stream it changes the
written organizational policy (a *shock*), which the agent must discover
through its tools. The agent's own retained experience is the only thing that
persists across episodes; every episode starts from a fresh world.

The benchmark builds on [AutomationBench](https://github.com/zapier/AutomationBench)
(pinned to revision `4a8e1061`). It reuses AutomationBench's mutable worlds,
native tools, and final-state assertion engine. Each task family expands one or
more AutomationBench seed tasks into eight matched Policy A/B episode pairs.

**Scoring.** An episode is a strict success only if every hidden assertion
passes on the final world. Reward combines correctness with tool-call
efficiency against a hand-engineered per-family reference workflow:
`r = success * min(1, reference_calls / calls)`. Gain is a method's reward minus
the same model's Stateless reward on the same episode.

## The two paper streams

The paper evaluates two 64-episode streams. Each runs 32 Policy A episodes,
then 32 matched Policy B episodes after the shock. The paper reports runs of
each, including the Privileged Retrieval positive control. The Sonnet 5 run
trajectories are included in `paper/results/`. The Terra run is code only (see
[Reproducing the paper's ablations](#reproducing-the-papers-ablations)).

| Stream | Task families | Tool catalog | Paper runs |
| --- | --- | --- | --- |
| `stream-1` | Stale invoice cleanup, refund processing, calendar conflict, annual review | 171 tools, 14 services | Sonnet 5: Stateless, Compact-ICL, Mem0, Privileged Retrieval. GPT-5.6 Terra: Stateless, Compact-ICL, Full-ICL, Mem0, Privileged Retrieval |
| `stream-2` | CSAT follow-up, churn-risk analysis, event-registration consent, GDPR scoped authority | 226 tools, 18 services | Sonnet 5: Stateless, Compact-ICL, Mem0, Privileged Retrieval |

The two streams use different tool catalogs, so compare methods within a
stream, not across streams. Each paper run is one trajectory per method.

| Family | Stable objective | Policy B change |
| --- | --- | --- |
| Stale invoice cleanup | Void stale invoices and notify owners | A controller approval registry becomes the sole authority for voids |
| Refund processing | Process approved refund tickets | Refund thresholds are lowered and repeat-refunder routing changes |
| Calendar conflict | Resolve a meeting conflict | The meeting-priority order flips and an email notice is added |
| Annual review | Start an annual review for an eligible department | Distributed-workforce departments become ineligible |
| CSAT follow-up | Process customer-satisfaction responses | The cooldown suppresses email only, not all automated processing |
| Churn-risk analysis | Identify at-risk accounts and route follow-up | High-value accounts move to Salesforce; churned accounts get win-back tasks |
| Event registration consent | Synchronize qualified registrants across systems | Marketing actions require recorded consent |
| GDPR scoped authority | Process erasure requests subject to legal holds | A signed scoped hold overrides workbook authority |

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- Validation needs no model calls and no AWS credentials.
- Model runs use the Amazon Bedrock Converse API. You need AWS credentials with
  `bedrock:InvokeModel` for the evaluated model (default
  `us.anthropic.claude-sonnet-5` in `us-east-1`). The Mem0 baseline also needs
  `amazon.titan-embed-text-v2:0`.

## Install

```bash
git clone https://github.com/amazon-science/continual_orchestration_bench.git
cd continual_orchestration_bench
uv sync --frozen               # benchmark, Stateless, Compact-ICL, Privileged Retrieval
uv sync --frozen --extra mem0  # adds mem0ai==2.0.20 for the Mem0 baseline
```

The lockfile reproduces the exact package versions used for the paper's runs.
Run all commands from the repository root.

## Validate the benchmark (no model calls)

```bash
uv run --frozen ruff check src tests examples
uv run --frozen pytest -q
uv run --frozen continual-orchestration-bench validate-benchmark-gate
```

The gate compiles all 128 episodes of both streams' families and runs their
gold workflows through native AutomationBench tools. Each gold workflow must
satisfy every assertion. Every targeted omission, every prohibited action, and
every replay of Policy A behavior under Policy B must fail.

The compiled episodes are also frozen as plain JSON in
[`data/compiled/`](data/compiled), so you can inspect every request, initial
world, and hidden assertion without running the code:
`stream-1.json` holds the 64 Stream 1 episodes, and `canonical-128.json` holds
all 128 episodes and lists the Stream 2 subset. The test suite checks that these
files match what the compilers produce
(`uv run --frozen python scripts/export_compiled_episodes.py --check`).

## Evaluate your method against the paper

**1. Write a method factory.** A method is an object created once per
trajectory. It runs each episode and observes only its own transcript plus
sparse feedback afterwards: a strict-success bit and, on failure, coarse
failure categories. It never sees assertions, gold actions, or future
episodes. See [`docs/RUNNING_METHODS.md`](docs/RUNNING_METHODS.md) for the
interface and fair-comparison rules, and
[`examples/methods/fifo_icl.py`](examples/methods/fifo_icl.py) for a complete
example.

**2. Run it on the paper's exact setup.** The stream, catalog, base model, 50
model turns, and 15,000 output tokens are fixed by the script. These commands
make paid Bedrock calls; set `AWS_PROFILE` to choose credentials.

```bash
paper/stream-1-sonnet/run_arm.sh my_package.my_method:build_method
paper/stream-2-sonnet/run_arm.sh my_package.my_method:build_method
```

Your module must be importable, either installed or on `PYTHONPATH`. The
repository root is added automatically, so the bundled example runs as
`paper/stream-1-sonnet/run_arm.sh examples.methods.fifo_icl:build_method`.
Runs checkpoint after every episode; rerun the identical command to resume.
Episodes within a trajectory always run serially, because each method's
retained experience conditions the next episode.

**3. Compare with the paper's reference runs.** Run the paper's arms yourself
(see [Reproducing the paper's ablations](#reproducing-the-papers-ablations)),
then add your method as an extra column:

```bash
uv run --frozen python paper/reproduce_tables.py --study stream-1-sonnet \
  --arm MyMethod=paper/stream-1-sonnet/raw/custom-my_package-my_method-build_method.json
```

Your method appears next to the arms you have run (Stateless, Compact-ICL, Mem0,
Privileged), scored identically, including its gain over the same model's
Stateless baseline. Stateless is required. For stream-2, use
`--study stream-2-sonnet`; the output is under
`paper/stream-2-sonnet/runs/custom-.../raw/result.json`.

To evaluate a different base model, set `MODEL_ID`. Gain and the Privileged
Retrieval comparison are only meaningful against Stateless and Privileged
Retrieval runs of that same model, which the same script produces:

```bash
MODEL_ID=<bedrock-model-id> paper/stream-1-sonnet/run_arm.sh stateless
MODEL_ID=<bedrock-model-id> paper/stream-1-sonnet/run_arm.sh privileged
```

## Reproducing the paper's ablations

This section is written to be followed step by step by a person or by a coding
agent. The Sonnet 5 trajectories are included in `paper/results/`, and
`paper/reproduce_tables.py` tabulates them by default with no model calls. The
GPT-5.6 Terra trajectories are not included. You regenerate any arm by running
the arms below, then compute the tables from your own output with
`paper/reproduce_tables.py --results-dir`.

Model runs are stochastic and the paper reports one trajectory per method. A
rerun evaluates exactly the same episodes, tools, and grading, but it will not
match every value in the paper.

> **Cost warning.** Every command below makes paid Amazon Bedrock calls. The
> paper's Sonnet 5 runs used roughly 0.75 to 1.1 million actor tokens per
> episode (the per-episode token figures in `paper/reproduce_tables.py`), so a
> 64-episode arm is on the order of 50 to 70 million tokens. Agents should ask
> the user before starting any run. Each run script is resumable (see below).

### 1. Prerequisites

- Python 3.13 and [uv](https://docs.astral.sh/uv/).
- AWS credentials with Amazon Bedrock access in region `us-east-1` (the paper's
  region). The identity needs `bedrock:InvokeModel` (the code calls the Bedrock
  Converse API). Model access must be enabled for each model you run:

  | Use | Bedrock model ID | Default in |
  | --- | --- | --- |
  | Sonnet 5 runs (stream-1 and stream-2) | `us.anthropic.claude-sonnet-5` | `paper/stream-1-sonnet/run_arm.sh`, `paper/stream-2-sonnet/run_arm.sh` |
  | GPT-5.6 Terra run (stream-1) | `us.openai.gpt-5.6-terra` | `paper/stream-1-terra/run_arm.sh` |
  | Mem0 embeddings (Sonnet and Terra Mem0 arms) | `amazon.titan-embed-text-v2:0` | `paper/stream-1-sonnet/methods/mem0_baseline.py`, `paper/stream-1-terra/methods/flat_mem0.py` |

  The Mem0 memory-writer calls use the same base model as the run
  (`MODEL_ID`).
- Choose credentials with the standard AWS chain, or set `AWS_PROFILE`. The run
  scripts pass it as `--profile`. Set `BEDROCK_REGION` to change the region
  (default `us-east-1`) and `MODEL_ID` to change the model.
- Install from the repository root. The Mem0 arms need the optional
  `mem0` extra (`mem0ai==2.0.20`), so install it if you will run them:

```bash
uv sync --frozen --extra mem0   # use `uv sync --frozen` if you skip Mem0
```

Run every command from the repository root.

### 2. Check the setup without model calls

```bash
uv run --frozen pytest -q
uv run --frozen continual-orchestration-bench validate-benchmark-gate
```

Optionally confirm that the AWS identity works before spending money:

```bash
aws sts get-caller-identity ${AWS_PROFILE:+--profile "$AWS_PROFILE"}
```

### 3. Run the arms

Each `run_arm.sh` takes one arm name. Each arm starts from empty method state
and runs its episodes in stream order, writing a checkpoint after every episode.
To resume after an interruption, rerun the identical command. Arms are
independent, so you can run different arms concurrently. Never parallelize the
episodes inside one arm.

The paper's setup is fixed by the scripts: 64 episodes (32 Policy A, then 32
matched Policy B), 50 model turns, and 15,000 output tokens per turn.

#### 3a. Sonnet 5, stream 1 (Tables 3 and 6)

64 episodes over stale invoice cleanup, refund processing, calendar conflict,
and annual review, with the 171-tool catalog.

```bash
export AWS_PROFILE=...                      # optional
paper/stream-1-sonnet/run_arm.sh stateless
paper/stream-1-sonnet/run_arm.sh compact_icl
paper/stream-1-sonnet/run_arm.sh mem0
paper/stream-1-sonnet/run_arm.sh privileged
```

| Arm | Output (relative to repository root) |
| --- | --- |
| `stateless` | `paper/stream-1-sonnet/raw/flat_stateless.json` |
| `compact_icl` | `paper/stream-1-sonnet/raw/compact_icl.json` |
| `mem0` | `paper/stream-1-sonnet/raw/mem0.json`, audit log `paper/stream-1-sonnet/audit/mem0_audit.jsonl`, Mem0 state `paper/stream-1-sonnet/state/` |
| `privileged` | `paper/stream-1-sonnet/raw/privileged_retrieval.json` |

#### 3b. Sonnet 5, stream 2 (Tables 3 and 7)

64 episodes over CSAT follow-up, churn-risk analysis, event-registration
consent, and GDPR scoped authority, drawn from the canonical 128-episode stream
(the script fixes the episode indices), with the 226-tool catalog.

```bash
paper/stream-2-sonnet/run_arm.sh stateless
paper/stream-2-sonnet/run_arm.sh compact_icl
paper/stream-2-sonnet/run_arm.sh mem0
paper/stream-2-sonnet/run_arm.sh privileged
```

| Arm | Output |
| --- | --- |
| `stateless` | `paper/stream-2-sonnet/runs/stateless/raw/result.json` |
| `compact_icl` | `paper/stream-2-sonnet/runs/compact_icl/raw/result.json` |
| `mem0` | `paper/stream-2-sonnet/runs/mem0/raw/result.json`, audit log `paper/stream-2-sonnet/runs/mem0/audit/mem0_audit.jsonl` |
| `privileged` | `paper/stream-2-sonnet/runs/privileged/raw/result.json` |

#### 3c. GPT-5.6 Terra, stream 1 (Appendix F, Table 9)

The same 64 stream-1 episodes and 171-tool catalog as 3a, with
`us.openai.gpt-5.6-terra` as the base model.

```bash
paper/stream-1-terra/run_arm.sh stateless
paper/stream-1-terra/run_arm.sh compact_icl
paper/stream-1-terra/run_arm.sh full_icl
paper/stream-1-terra/run_arm.sh mem0          # needs `uv sync --frozen --extra mem0`
paper/stream-1-terra/run_arm.sh privileged
```

| Arm | Output |
| --- | --- |
| `stateless` | `paper/stream-1-terra/raw/flat.json` |
| `compact_icl` | `paper/stream-1-terra/raw/composite_icl.json` |
| `full_icl` | `paper/stream-1-terra/raw/flat_icl.json` (the bundled FIFO-ICL example) |
| `mem0` | `paper/stream-1-terra/raw/flat_mem0.json`; Bedrock call audit `paper/stream-1-terra/audit/full/flat_mem0.jsonl`, memory audit `paper/stream-1-terra/audit/full/flat_mem0_memory.jsonl`, Mem0 state `paper/stream-1-terra/state/` (runs through `paper/stream-1-terra/mem0_terra.py`) |
| `privileged` | `paper/stream-1-terra/raw/privileged_retrieval.json` (runs through `paper/stream-1-terra/privileged_terra.py`) |

The Terra `mem0` arm runs through a reconstructed adapter for Bedrock call
auditing (`paper/stream-1-terra/methods/mem0_views.py`), so its audit logs may
differ in format from the paper's original run, while the memory method code
(`paper/stream-1-terra/methods/flat_mem0.py`) is unchanged. `TERRA56_PHASE`
(default `full`) names the `audit/` and `state/` subdirectory.

#### Which arms apply where

| Arm | Stream-1 Sonnet | Stream-2 Sonnet | Stream-1 Terra |
| --- | :---: | :---: | :---: |
| `stateless` | yes | yes | yes |
| `compact_icl` | yes | yes | yes |
| `full_icl` | no | no | yes |
| `mem0` | yes | yes | yes |
| `privileged` (Privileged Retrieval) | yes | yes | yes |

Gain is a method's reward minus the same model's Stateless reward on the same
episode, so always run `stateless` for any study whose tables you want.

#### Cheap smoke test (optional)

Before a full run, check your credentials on a few episodes. This runs 8
episodes (Policy A and B) of stream 1 with the Stateless arm:

```bash
uv run --frozen continual-orchestration-bench run-candidate-capability \
  --method flat_stateless \
  --episodes 0,1,2,3,32,33,34,35 \
  --model-id us.anthropic.claude-sonnet-5 --region us-east-1 \
  --max-turns 50 --max-tokens 15000 \
  --output results/smoke-stateless.json --run-bedrock
```

Add `--profile YOUR_AWS_PROFILE` if you use a named profile. Do not point
`reproduce_tables.py` at a partial run; it expects the full 64 episodes.

### 4. Check and tabulate the results (no model calls)

After the runs finish, check that each result file's episodes regenerate
exactly from this repository and that the recorded final worlds re-grade to the
recorded scores:

```bash
uv run --frozen python paper/verify_benchmark_replication.py \
  paper/stream-1-sonnet/raw/*.json \
  paper/stream-2-sonnet/runs/*/raw/result.json \
  paper/stream-1-terra/raw/*.json
```

Pass only files that exist (the shipped Sonnet files are under
`paper/results/`). Then compute each study's table. Each value is
printed next to the paper's number and flagged with `*` when it differs at the
printed precision. Because model runs are stochastic, expect differences.

```bash
# Your own runs (the layout the run scripts write):
uv run --frozen python paper/reproduce_tables.py --study stream-1-sonnet \
  --results-dir paper/stream-1-sonnet
uv run --frozen python paper/reproduce_tables.py --study stream-2-sonnet \
  --results-dir paper/stream-2-sonnet
uv run --frozen python paper/reproduce_tables.py --study stream-1-terra
```

To tabulate the shipped Sonnet 5 trajectories instead, omit `--results-dir`:

```bash
uv run --frozen python paper/reproduce_tables.py --study stream-1-sonnet
uv run --frozen python paper/reproduce_tables.py --study stream-2-sonnet
```

For the Sonnet studies, `reproduce_tables.py` reads the shipped files in
`paper/results/<study>/` by default. `stream-1-terra` reads the directory its
run script writes to (`paper/stream-1-terra/`). Use `--results-dir DIR` to read
the same layout from another location, and `--arm NAME=PATH` to point at a specific file for an arm or to add
your own method as an extra column. `Stateless` is required. If it is missing,
the script exits with status 2 and a message pointing to this section. Arms
whose files are missing are skipped.

The detailed per-study analyzers regenerate the learning, shock, and recovery
summaries:

```bash
mkdir -p paper/stream-1-sonnet/analysis paper/stream-1-sonnet/reports
uv run --frozen python paper/stream-1-sonnet/scripts/analyze.py   # Stateless, Compact-ICL, Mem0
uv run --frozen python paper/stream-2-sonnet/scripts/analyze.py   # all four arms; writes paper/stream-2-sonnet/analysis/
```

See [`paper/README.md`](paper/README.md) for the table-to-study mapping, method
code locations, and how your own method plugs into the same setup.

## Privileged Retrieval positive control

Privileged Retrieval uses evaluator-side family and policy labels to supply
the cheapest prior strict-successful transcript for the same family and
policy. Those labels are never shown to the agent. It shows how much correctly
selected prior experience can help. It is not a deployable method and not an
upper bound. It runs through a dedicated runner and cannot be loaded as an
ordinary method. See [`docs/PRIVILEGED_RETRIEVAL.md`](docs/PRIVILEGED_RETRIEVAL.md).

## The full 128-episode stream

All eight families also form one canonical 128-episode stream: 64 Policy A
episodes, then 64 Policy B episodes. It passes the same validation gate, but
the paper reports no trajectories on it, so there are no reference runs.
Run it with:

```bash
uv run --frozen continual-orchestration-bench run-benchmark \
  --method compact_icl \
  --output results/compact-icl-128.json \
  --run-bedrock
```

Add `--episodes 0,1,2,3,4,5,6,7,64,65,66,67,68,69,70,71` for a cheap smoke test
with one Policy A and one Policy B episode per family.

## CLI names

The CLI keeps the identifiers recorded in the paper's run artifacts. Stream-1 is
`run-candidate-capability` and `run-privileged-retrieval --benchmark legacy64`.
Stream-2 is `run-benchmark` and `run-privileged-retrieval --benchmark canonical128`,
restricted to the stream-2 episode indices listed in
[`paper/stream-2-sonnet/run_arm.sh`](paper/stream-2-sonnet/run_arm.sh).

## What this repository contains

Appendix H of the paper lists two release components.

| Paper (Appendix H) | Where |
| --- | --- |
| Eight family compilers, policy records, assertions | `src/continual_orchestration_bench/` |
| All 128 compiled episodes and the fixed tool catalogs | `data/compiled/` |
| Validation cases and no-model validation commands | `validate-benchmark-gate`, `tests/` |
| Per-family reference call counts used for reward (Appendix D) | `paper/reproduce_tables.py` |
| Method interface | `docs/RUNNING_METHODS.md`, `src/continual_orchestration_bench/candidate_method.py` |
| Every reported method implementation, including Privileged Retrieval | `src/` (built-in arms and the Privileged Retrieval runner), `paper/*/methods/` |
| Analysis commands | `paper/reproduce_tables.py`, `paper/verify_benchmark_replication.py`, `paper/*/scripts/analyze.py` |
| Per-episode Sonnet 5 trajectories and Mem0 audit logs | `paper/results/` (see `paper/results/README.md`). Terra is code only: regenerate with the commands in [Reproducing the paper's ablations](#reproducing-the-papers-ablations). |

## Reproduce the paper

[`paper/README.md`](paper/README.md) maps every reported table to its stream,
method code, run command, and output location. It also documents offline checks
that you can run on the result files you generate:

- the episodes inside a result file regenerate exactly from this repository;
- their final worlds re-grade to the recorded scores;
- the paper's tables recompute from the raw artifacts.

## Repository layout

```text
src/continual_orchestration_bench/  benchmark compilers, runtime, runners, CLI
data/                               frozen requests, manifests, gates
data/compiled/                      all compiled episodes as plain JSON
tests/                              offline test suite (no model calls)
scripts/                            export and check data/compiled/
examples/methods/                   example method plug-in (FIFO-ICL)
paper/                              run scripts, method adapters, and checks for each paper study
paper/results/                      Sonnet 5 result trajectories and checksums (Terra: code only)
docs/                               benchmark construction, protocol, method interface
results/                            default output directory for runs (empty)
```

[`docs/UNIFIED_BENCHMARK.md`](docs/UNIFIED_BENCHMARK.md) describes the
canonical 128-episode stream. [`docs/EXPERIMENT_PROTOCOL.md`](docs/EXPERIMENT_PROTOCOL.md)
and [`docs/EXTENDING.md`](docs/EXTENDING.md) cover the protocol and how to add
families. The remaining documents record how the families were selected and
calibrated during development. They use the internal name "legacy" for
stream-1.

## Citation

```bibtex
@inproceedings{continual-orchestration-bench,
  title     = {Benchmarking Continual Learning in Orchestration Agents},
  author    = {Rajesh, Shreyas and Tiwari, Srijan and Taws, Jonathan and
               Mombaerts, Laurent and Gargano, Jacopo Pio},
  booktitle = {TODO: NeurIPS 2026 workshop},
  year      = {2026},
  url       = {https://openreview.net/forum?id=6DlB6OTiN0}
}
```

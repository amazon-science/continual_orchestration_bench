# Reproducing the paper

Each study in the paper uses one frozen stream, one fixed tool catalog, and
one trajectory per method. Model trajectories are stochastic. A rerun will not
reproduce the paper's values exactly, but it evaluates exactly the same
episodes, tools, and grading.

The Claude Sonnet 5 trajectories are included in `results/` (see
[`results/README.md`](results/README.md)). GPT-5.6 Terra ships as code only.
Generate your own trajectories, or the Terra ones on Amazon Bedrock, by following
[Reproducing the paper's ablations](../README.md#reproducing-the-papers-ablations)
in the top-level README, which has the full step-by-step instructions.

| Study | Paper | Stream | Catalog | Base model | Arms |
| --- | --- | --- | --- | --- | --- |
| [`stream-1-sonnet/`](stream-1-sonnet) | Tables 3, 6; Figures 2, 3 | stream-1: stale invoice, refund, calendar, annual review | 171 tools, sha256 `aa52595a` | `us.anthropic.claude-sonnet-5` | Stateless, Compact-ICL, Mem0, Privileged Retrieval |
| [`stream-1-terra/`](stream-1-terra) | Appendix F: Table 9; Figures 4, 5 | stream-1 | 171 tools, sha256 `aa52595a` | `us.openai.gpt-5.6-terra` | Stateless, Compact-ICL, Full-ICL, Mem0, Privileged Retrieval |
| [`stream-2-sonnet/`](stream-2-sonnet) | Tables 3, 7 | stream-2: CSAT, churn, event registration, GDPR (64 episodes from the canonical 128-episode stream, schema v5) | 226 tools, sha256 `c1f18e06` | `us.anthropic.claude-sonnet-5` | Stateless, Compact-ICL, Mem0, Privileged Retrieval |

All studies use 50 model turns and 15,000 output tokens per turn. The Mem0
baseline uses Amazon Titan Text Embeddings v2, the six most similar notes, and
a 0.15 similarity threshold.

## Run the arms (paid model calls)

```bash
uv sync --frozen --extra mem0
export AWS_PROFILE=...        # optional; otherwise the default AWS chain
paper/stream-1-sonnet/run_arm.sh stateless   # also: compact_icl, mem0, privileged
paper/stream-2-sonnet/run_arm.sh stateless   # also: compact_icl, mem0, privileged
paper/stream-1-terra/run_arm.sh stateless    # also: compact_icl, full_icl, mem0, privileged
```

Each script also accepts `module:function` to run your own method on the same
setup. Each arm starts from empty method state, runs its episodes strictly in
stream order, checkpoints after each episode, and resumes when rerun with the
identical command. Arms are independent and can run concurrently. Never
parallelize episodes inside one stateful arm.

Output locations:

| Study | Where the run script writes |
| --- | --- |
| `stream-1-sonnet` | `paper/stream-1-sonnet/raw/{flat_stateless,compact_icl,mem0,privileged_retrieval}.json`; Mem0 audit in `paper/stream-1-sonnet/audit/` |
| `stream-2-sonnet` | `paper/stream-2-sonnet/runs/<arm>/raw/result.json`; Mem0 audit in `paper/stream-2-sonnet/runs/mem0/audit/` |
| `stream-1-terra` | `paper/stream-1-terra/raw/{flat,composite_icl,flat_icl,flat_mem0,privileged_retrieval}.json`; Mem0 audit in `paper/stream-1-terra/audit/<phase>/` |

These directories are ignored by Git, so reruns never overwrite tracked files.

## Offline checks (no model calls)

These run on the result files you generate:

```bash
# 1. Every episode inside an artifact regenerates exactly from this repository:
#    episode metadata, request, initial world, and hidden assertions. Each
#    recorded final world re-grades to its recorded strict success and
#    partial credit. The tool-catalog hash is also recomputed.
uv run --frozen python paper/verify_benchmark_replication.py \
  paper/stream-1-sonnet/raw/*.json

# 2. Recompute a study's table from raw artifacts. Each value prints next to
#    the paper's number and is flagged if it differs at the printed precision.
uv run --frozen python paper/reproduce_tables.py --study stream-1-sonnet
uv run --frozen python paper/reproduce_tables.py --study stream-1-terra
uv run --frozen python paper/reproduce_tables.py --study stream-2-sonnet
```

For the two Sonnet studies, `reproduce_tables.py` reads the shipped files in
`paper/results/<study>/` by default (pass `--results-dir paper/<study>` for
your own runs). `stream-1-terra` reads the directory its run script writes to.
`--results-dir DIR` reads the same layout from another location. `--arm
NAME=PATH` replaces a reported arm with a specific file, or adds your own
method as an extra column scored the same way. `Stateless` is required to compute gain; if
it is missing, the script exits with a message pointing to the README
instructions.

Calls/reference is computed on strict successes in two ways, and the paper
uses both. Stream 1 (Tables 3 and 6) and Terra (Table 9) average
`calls / reference_calls` per episode (`calls_ref`). Stream 2 (Tables 3 and 7)
divides total calls by total reference calls (`calls_ref_pooled`). The script
prints both for every study and compares each against the definition the paper
used.

`stream-1-sonnet/scripts/analyze.py` and `stream-2-sonnet/scripts/analyze.py`
regenerate those studies' detailed learning, shock, and recovery summaries.
`stream-1-sonnet/scripts/analyze.py` needs `paper/stream-1-sonnet/analysis/`
and `paper/stream-1-sonnet/reports/` to exist.

## Privileged Retrieval note

The paper's Privileged Retrieval values come from trajectories that were not
retained. Reruns with the runner in this repository follow the same selector
contract (see [`../docs/PRIVILEGED_RETRIEVAL.md`](../docs/PRIVILEGED_RETRIEVAL.md))
but are separate stochastic runs, so their numbers can differ from the paper's.
The shipped Stream 1 Sonnet Privileged Retrieval file in `results/` is such a
re-run. It reproduces the paper's 52/64 strict success, but some per-family
values differ from Table 6 (for example stale invoice 6/16 against the paper's
7/16). `reproduce_tables.py` marks these values with `+`.
GPT-5.6 Terra returns redacted reasoning as raw bytes, which the runner in `src/`
cannot store as JSON. The Terra arm therefore wraps the agent with
`stream-1-terra/privileged_terra.py`, which stores those bytes as base64 and
restores them on replay. The runner itself is unchanged. The model identifier is
an undated cross-region profile, so the model served may change over time.

## Method code

- **Stateless** and **Compact-ICL** are built into the benchmark
  (`flat_stateless`, `compact_icl`).
- **Mem0** (`stream-1-sonnet/methods/mem0_baseline.py`) is identical to
  the adapter used for the paper apart from the added license header (the
  original file's sha256 was `837db811...`, which stream-2's `metadata()` still
  records as a provenance label).
  `stream-2-sonnet/methods/mem0_baseline.py` loads that same file unchanged
  with a separate memory scope. Run artifacts record the internal run
  labels `lisbon` and `manchester` in method IDs and audit schemas. These are
  kept as-is so resume and provenance checks still match.
- **Full-ICL** (Terra appendix) wraps the bundled FIFO-ICL example
  (`stream-1-terra/methods/flat_icl.py`).
- **Terra Mem0** (`stream-1-terra/methods/flat_mem0.py`) is the paper's
  method code, unchanged. The original runs called the same
  `run_candidate_capability()` entry point through a supervisor that injected
  audited Bedrock client views for the memory writer and embedder. That
  supervisor is not part of this repository. `stream-1-terra/run_arm.sh mem0`
  runs `stream-1-terra/mem0_terra.py`, which attaches a reconstruction of those
  views (`stream-1-terra/methods/mem0_views.py`). The memory method is the same,
  but the call-audit log may differ in format from the original run's.
- **Privileged Retrieval** is the dedicated `run-privileged-retrieval` runner
  in `src/`. For Terra, `stream-1-terra/run_arm.sh privileged` runs it through
  `stream-1-terra/privileged_terra.py` (see the Privileged Retrieval note above).

## Preliminary study

The appendix's preliminary smoke study covers campaign eligibility, meeting
scheduling, invoice matching, and support compliance. It uses five paired
Stateless and FIFO-ICL trajectories of 40 episodes each over a 130-tool
catalog, with 8,192 output tokens. The suite defaults match that setup:

```bash
uv run --frozen continual-orchestration-bench validate-smoke-stream   # no model calls
uv run --frozen continual-orchestration-bench run-smoke-suite --run-bedrock
uv run --frozen continual-orchestration-bench aggregate-smoke-results \
  --input results/four-family-smoke-replicate-0{0,1,2,3,4}.json
```

Even and odd replicate IDs reverse the per-episode arm order. The original
per-replicate and aggregate reports are not included in this release. The
protocol is in
[`../docs/EXPERIMENT_PROTOCOL.md`](../docs/EXPERIMENT_PROTOCOL.md).

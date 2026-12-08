# Running a New Method

The candidate benchmark owns episode construction, the fixed MCP catalog,
native tool execution, final-state scoring, checkpointing, and result
serialization. A method owns only agent behavior and any memory it carries
between episodes.

## Fast Path

From the package directory, validate the benchmark without model calls:

```bash
uv sync --frozen
uv run pytest -q
uv run continual-orchestration-bench validate-benchmark-gate
```

Run the 16-episode balanced calibration:

```bash
uv run continual-orchestration-bench run-benchmark \
  --episodes 0,1,2,3,4,5,6,7,64,65,66,67,68,69,70,71 \
  --profile YOUR_AWS_PROFILE \
  --output results/my-method-smoke.json \
  --run-bedrock
```

Omitting `--episodes` runs all 128 episodes. Add `--resume` to the identical
command after an interruption.

The canonical stream has eight families, eight Policy A and eight Policy B
episodes per family, and a fixed 18-MCP, 226-tool catalog. The same method
instance processes the full stream.

The older branch-aware harder native component remains available:

```bash
uv run continual-orchestration-bench run-harder-native-continual \
  --method my_package.my_method:build_method \
  --profile YOUR_AWS_PROFILE \
  --output results/my-method-harder-native-continual.json \
  --run-bedrock
```

That stream has 32 episodes and exposes a fixed 18-MCP, 226-tool catalog.

The optional paired derived protocol must be run as two independent commands
so method memory cannot cross between the shock and no-shock conditions:

```bash
uv run continual-orchestration-bench run-derived-shock-continual \
  --experiment-arm shock \
  --method my_package.my_method:build_method \
  --profile YOUR_AWS_PROFILE \
  --output results/my-method-derived-shock.json \
  --run-bedrock

uv run continual-orchestration-bench run-derived-shock-continual \
  --experiment-arm no_shock \
  --method my_package.my_method:build_method \
  --profile YOUR_AWS_PROFILE \
  --output results/my-method-derived-control.json \
  --run-bedrock
```

Use the same model, method configuration, and episode selection for both
commands. Compare matched positions across the two result files.

## Method Contract

Implement `CandidateMethod` and expose a factory that accepts
`CandidateMethodConfig`:

```python
from continual_orchestration_bench import CandidateMethod


class MyMethod(CandidateMethod):
    method_id = "my_method_v1"

    def __init__(self, config):
        self.config = config

    def metadata(self):
        return {
            "method_id": self.method_id,
            "stateful": True,
            "memory": "describe the method here",
        }

    def run_episode(self, episode, *, turn_callback=None):
        # Use episode.system_prompt, episode.user_request, and
        # episode.runtime.execute(tool_name, arguments).
        # Return continual_orchestration_bench.bedrock_agent.AgentRun.
        raise NotImplementedError

    def observe(self, outcome):
        # Retain outcome.messages and outcome.feedback if the method learns
        # between episodes.
        pass


def build_method(config):
    return MyMethod(config)
```

Run it by import path:

```bash
uv run continual-orchestration-bench run-benchmark \
  --method my_package.my_method:build_method \
  --profile YOUR_AWS_PROFILE \
  --output results/my-method.json \
  --run-bedrock
```

The repository includes a complete bounded FIFO example:

```bash
uv run continual-orchestration-bench run-candidate-capability \
  --method examples.methods.fifo_icl:build_method \
  --episodes 0,1,2,3,32,33,34,35 \
  --profile YOUR_AWS_PROFILE \
  --output results/fifo-icl-smoke.json \
  --run-bedrock
```

For the 226-tool harder-native stream, use the built-in compact-memory
baseline. It retains ordered tool names and short request/response excerpts,
but not raw tool arguments, results, or complete transcripts:

```bash
uv run continual-orchestration-bench run-harder-native-continual \
  --method compact_icl \
  --episodes 0,1,16,17 \
  --profile YOUR_AWS_PROFILE \
  --output results/compact-icl-smoke.json \
  --run-bedrock
```

The same method object persists across the ordered stream. On `--resume`, the
harness calls `restore()` with completed transcripts and sparse feedback
before running the remaining episodes.

## Information Boundary

A method receives:

- the current stream index;
- the system prompt and user request;
- a tool-only runtime exposing the benchmark's frozen catalog;
- after completion, its own transcript and sparse evaluator feedback.

It does not receive family labels, policy-version labels, assertions, the
gold plan, expected state, or evaluator diagnostics. Do not inspect benchmark
source files or result-only task contracts from method code.

The harness records method metadata in the result and rejects checkpoint
resume if that metadata changes. Include every behaviorally relevant setting,
such as model, routing policy, memory budget, retrieval strategy, or
sub-agent topology, in `metadata()`.

## Fair Comparison Rules

- Keep the model and benchmark tool catalog fixed unless the condition explicitly
  studies either one.
- Do not use final-state assertions, gold traces, or future episodes.
- Carry information between episodes only through the declared method.
- Consume only `CandidateMethodOutcome.feedback` as evaluator feedback.
- Use a new `method_id` when behaviorally relevant settings change.
- Run paired methods over exactly the same frozen episode indices.

## Result Artifact

Each JSON result contains:

- the frozen stream and tool-catalog hash;
- method metadata and model configuration;
- every user request, tool trace, and final response;
- strict success and partial credit;
- calls, model turns, tokens, errors, and latency;
- pre-shock, post-shock, and per-family summaries.

The harder-native continual result additionally reports actual-to-gold call
inflation, early-versus-late Policy A change, immediate shock change, recovery
lag, and exact stale-policy replay failures.

Raw result files are ignored by Git because they can be large. Preserve
publication runs in a dedicated artifact store and commit only compact
analyses or reports.

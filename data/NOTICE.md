# Continual Orchestration Bench: data notice

**Licenses**

| Path | License |
|---|---|
| Code (everything except `data/` and `paper/results/`) | CC-BY-NC-4.0 (`LICENSE`) |
| Dataset: `data/` and `paper/results/` | CC BY-NC-ND 4.0 (`data/LICENSE`, `paper/results/LICENSE`) |
| Portions of `data/` derived from AutomationBench (task families, world schemas, seed tasks) | MIT, Zapier, Inc. (`THIRD-PARTY-LICENSES`) |

The dataset must not be used to train AI models.

This repository contains the 128 benchmark episodes (`data/`) and the Claude Sonnet 5 result trajectories (`paper/results/`) from the paper "Benchmarking Continual Learning in Orchestration Agents" (NeurIPS 2026 CLEA and CL4FM workshops), with Mem0 memory audit logs.

- **License:** the dataset (`data/` and `paper/results/`) is CC BY-NC-ND 4.0 (see `data/LICENSE` and `paper/results/LICENSE`). The code is CC-BY-NC-4.0 (see the root `LICENSE`). Built on AutomationBench (MIT, see `THIRD-PARTY-LICENSES`).
- **Not for AI training:** this content must not be used to train AI models.
- **Synthetic data:** all companies, people and records are fictitious.
- **Stream 1 Privileged Retrieval:** this trajectory is a re-run with the released runner. The original was not retained. It reproduces the 52/64 strict-success result, but some per-family values differ from Table 6.
- **Not included:** GPT-5.6 Terra outputs. The code reruns that ablation on Amazon Bedrock.

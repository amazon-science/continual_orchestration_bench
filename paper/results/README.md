# Result trajectories (Claude Sonnet 5)

This directory holds the per-episode result trajectories from the paper's
Claude Sonnet 5 runs, with the Mem0 memory audit logs. They are byte-identical
to the files behind the paper, except the Stream 1 Privileged Retrieval file
(see below). `CHECKSUMS.sha256` lists the sha256 of each file. Verify them from
this directory:

```bash
shasum -a 256 -c CHECKSUMS.sha256
```

## Files

| File | Contents |
| --- | --- |
| `stream-1-sonnet/raw/flat_stateless.json` | Stream 1, Stateless arm, 64 episodes |
| `stream-1-sonnet/raw/compact_icl.json` | Stream 1, Compact-ICL arm |
| `stream-1-sonnet/raw/mem0.json` | Stream 1, Mem0 arm |
| `stream-1-sonnet/raw/privileged_retrieval.json` | Stream 1, Privileged Retrieval arm (a re-run, see below) |
| `stream-1-sonnet/audit/mem0_audit.jsonl` | Stream 1 Mem0 memory-writer and embedder call audit log |
| `stream-2-sonnet/runs/stateless/raw/result.json` | Stream 2, Stateless arm, 64 episodes |
| `stream-2-sonnet/runs/compact_icl/raw/result.json` | Stream 2, Compact-ICL arm |
| `stream-2-sonnet/runs/mem0/raw/result.json` | Stream 2, Mem0 arm |
| `stream-2-sonnet/runs/privileged/raw/result.json` | Stream 2, Privileged Retrieval arm |
| `stream-2-sonnet/runs/mem0/audit/mem0_audit.jsonl` | Stream 2 Mem0 call audit log |

`paper/reproduce_tables.py` reads these files by default for
`--study stream-1-sonnet` and `--study stream-2-sonnet`.

## License and use

The data in this directory is released under CC BY-NC-ND 4.0 (see `LICENSE` in
this directory). The code in this repository is CC-BY-NC-4.0 (see
`../../LICENSE`). The data must not be used to train AI models. All companies,
people, and records are fictitious. See
[`../../data/NOTICE.md`](../../data/NOTICE.md).

## Stream 1 Privileged Retrieval is a re-run

The original Stream 1 Sonnet Privileged Retrieval trajectory was not retained.
`stream-1-sonnet/raw/privileged_retrieval.json` is a re-run with the released
runner. It reproduces the paper's 52/64 strict success, but some per-family
values differ from Table 6 (for example stale invoice 6/16 against the paper's
7/16). `reproduce_tables.py` marks these differences with `+`. The other nine
files are the original trajectories.

## Not included

GPT-5.6 Terra ships as code only, and there are no Terra result files. To
regenerate that ablation on Amazon Bedrock, follow
[Reproducing the paper's ablations](../../README.md#reproducing-the-papers-ablations).
Your own run output goes next to each study (`paper/<study>/raw/` or
`paper/stream-2-sonnet/runs/`), which Git ignores.

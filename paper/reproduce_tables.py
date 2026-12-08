# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Recompute the paper's result tables from raw result artifacts. No model calls.

Usage:
    uv run --frozen python paper/reproduce_tables.py --study stream-1-sonnet
    uv run --frozen python paper/reproduce_tables.py --study stream-1-terra
    uv run --frozen python paper/reproduce_tables.py --study stream-2-sonnet
    uv run --frozen python paper/reproduce_tables.py --study stream-1-sonnet \\
        --results-dir path/to/paper/stream-1-sonnet \\
        --arm MyMethod=paper/stream-1-sonnet/raw/custom-my_package-my_method-build_method.json

The Claude Sonnet 5 trajectories for both Sonnet studies are included in
paper/results/ (see paper/results/README.md). GPT-5.6 Terra ships as code only:
generate its trajectories with the run scripts (see "Reproducing the paper's
ablations" in the top-level README.md). By default:
  * stream-1-sonnet: paper/results/stream-1-sonnet/ (shipped files)
  * stream-2-sonnet: paper/results/stream-2-sonnet/ (shipped files)
  * stream-1-terra:  paper/stream-1-terra/raw/ (what its run script writes)
Use ``--results-dir`` to read the same layout from another directory, for
example your own run output under paper/stream-1-sonnet/ or
paper/stream-2-sonnet/. The shipped Stream 1 Privileged Retrieval file is a
re-run with the released runner (marked ``+``; see STREAM1_RERUN_NOTE). Use
``--arm NAME=PATH`` to point at a specific file for an arm, or to add your own
method as an extra column. Every reported value is printed next to the paper's printed number and
is flagged when it differs at the printed precision. Model runs are stochastic,
so a fresh rerun is not expected to match every value. Extra columns are scored
identically, including gain over Stateless.

Metric definitions (paper Section 4.1):
  * strict success: every hidden assertion passes on the final world state;
  * reward r_t = y_t * min(1, c_ref / c_t) with the per-family operational
    reference call count c_ref;
  * calls/reference on strict successes. The paper's Stream 1 values (Tables 3
    and 6) and Terra values (Table 9) average c_t / c_ref per episode
    (``calls_ref``). Its Stream 2 values (Tables 3 and 7) divide total calls by
    total c_ref (``calls_ref_pooled``). Both are printed for every study;
  * gain: reward minus Stateless reward on the same episode; normalized gain
    divides mean gain by the Stateless headroom 1 - mean Stateless reward;
  * tokens/episode: actor input plus output tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import mean
from typing import Any

HERE = Path(__file__).resolve().parent
README_SECTION = "README.md, section 'Reproducing the paper's ablations'"

# Operational reference call counts (paper Appendix D and Tables 4 and 5).
STREAM1_REFERENCE = {
    "refund_processing": {"A": 28, "B": 28},
    "calendar_conflict_resolution": {"A": 7, "B": 8},
    "annual_review_initiation": {"A": 10, "B": 10},
}
STREAM2_READ_OVERHEAD = {
    "csat_followup": {"A": 8, "B": 8},
    "churn_risk_analysis": {"A": 8, "B": 8},
    "event_registration_consent": {"A": 3, "B": 3},
    "gdpr_scoped_authority": {"A": 7, "B": 8},
}

STREAM1_RERUN_NOTE = (
    "Privileged (stream-1): the released trajectory is a re-run with the shipped "
    "runner. The trajectory behind the printed values was not retained, so its "
    "differences are expected and disclosed in paper/results/README.md and "
    "paper/README.md."
)

# Values as printed in the camera-ready paper.
STUDIES: dict[str, dict[str, Any]] = {
    "stream-1-sonnet": {
        "title": "Stream 1, Sonnet 5 (Tables 3 and 6)",
        "arms": {
            "Stateless": "raw/flat_stateless.json",
            "Compact-ICL": "raw/compact_icl.json",
            "Mem0": "raw/mem0.json",
            "Privileged": "raw/privileged_retrieval.json",
        },
        "paper": {
            "Stateless": {
                "success": 43,
                "calls_ref": 2.04,
                "reward": 0.38,
                "tool_errors": 67,
                "tokens": 1_050_375,
            },
            "Compact-ICL": {
                "success": 54,
                "calls_ref": 1.68,
                "reward": 0.54,
                "gain": 0.16,
                "norm_gain": 0.26,
                "tool_errors": 53,
                "tokens": 951_500,
            },
            "Mem0": {
                "success": 46,
                "calls_ref": 1.51,
                "reward": 0.49,
                "gain": 0.11,
                "norm_gain": 0.18,
                "tool_errors": 4,
                "tokens": 859_701,
            },
            "Privileged": {
                "success": 52,
                "calls_ref": 1.16,
                "reward": 0.71,
                "gain": 0.33,
                "norm_gain": 0.53,
                "tool_errors": 25,
                "tokens": 750_456,
            },
        },
        "paper_family": {
            "stale_invoice_cleanup": {
                "success": [1, 10, 0, 7],
                "calls_ref": [2.40, 2.32, None, 1.11],
            },
            "refund_processing": {
                "success": [15, 12, 14, 16],
                "calls_ref": [1.35, 1.23, 1.29, 1.19],
            },
            "calendar_conflict_resolution": {
                "success": [16, 16, 16, 14],
                "calls_ref": [2.84, 1.53, 1.54, 1.28],
            },
            "annual_review_initiation": {
                "success": [11, 16, 16, 15],
                "calls_ref": [1.79, 1.76, 1.66, 1.03],
            },
        },
        "family_calls_ref": "calls_ref",
        "known_rerun_arms": {"Privileged": STREAM1_RERUN_NOTE},
        "default_results_dir": "results/stream-1-sonnet",
        "metrics": (
            "success",
            "calls_ref",
            "calls_ref_pooled",
            "reward",
            "gain",
            "norm_gain",
            "tool_errors",
            "tokens",
        ),
        "precision": {
            "calls_ref": 2,
            "calls_ref_pooled": 2,
            "reward": 2,
            "gain": 2,
            "norm_gain": 2,
        },
    },
    "stream-1-terra": {
        "title": "Stream 1, GPT-5.6 Terra: model-sensitivity appendix (Table 9)",
        "arms": {
            "Stateless": "raw/flat.json",
            "Compact-ICL": "raw/composite_icl.json",
            "Full-ICL": "raw/flat_icl.json",
            "Mem0": "raw/flat_mem0.json",
            "Privileged": "raw/privileged_retrieval.json",
        },
        "paper": {
            "Stateless": {"success": 55, "calls_ref": 2.20, "reward": 0.452},
            "Compact-ICL": {
                "success": 57,
                "calls_ref": 2.32,
                "reward": 0.443,
                "gain": -0.008,
                "norm_gain": -0.015,
            },
            "Full-ICL": {
                "success": 55,
                "calls_ref": 1.50,
                "reward": 0.613,
                "gain": 0.162,
                "norm_gain": 0.295,
            },
            "Mem0": {
                "success": 56,
                "calls_ref": 2.20,
                "reward": 0.443,
                "gain": -0.008,
                "norm_gain": -0.015,
            },
            "Privileged": {
                "success": 61,
                "calls_ref": 1.41,
                "reward": 0.770,
                "gain": 0.318,
                "norm_gain": 0.580,
            },
        },
        # Terra artifacts record actor tokens outside execution.metrics, and
        # Table 9 reports neither tokens nor tool errors.
        "metrics": ("success", "calls_ref", "calls_ref_pooled", "reward", "gain", "norm_gain"),
        "precision": {
            "calls_ref": 2,
            "calls_ref_pooled": 2,
            "reward": 3,
            "gain": 3,
            "norm_gain": 3,
        },
    },
    "stream-2-sonnet": {
        "title": "Stream 2, Sonnet 5 (Tables 3 and 7)",
        "arms": {
            "Stateless": "runs/stateless/raw/result.json",
            "Compact-ICL": "runs/compact_icl/raw/result.json",
            "Mem0": "runs/mem0/raw/result.json",
            "Privileged": "runs/privileged/raw/result.json",
        },
        "paper": {
            "Stateless": {
                "success": 48,
                "calls_ref_pooled": 1.43,
                "reward": 0.52,
                "tool_errors": 18,
                "tokens": 1_114_984,
            },
            "Compact-ICL": {
                "success": 54,
                "calls_ref_pooled": 1.31,
                "reward": 0.66,
                "norm_gain": 0.30,
                "tool_errors": 17,
                "tokens": 1_077_874,
            },
            "Mem0": {
                "success": 51,
                "calls_ref_pooled": 1.38,
                "reward": 0.58,
                "norm_gain": 0.14,
                "tool_errors": 13,
                "tokens": 1_007_668,
            },
            "Privileged": {
                "success": 57,
                "calls_ref_pooled": 1.15,
                "reward": 0.76,
                "norm_gain": 0.51,
                "tool_errors": 13,
                "tokens": 905_632,
            },
        },
        "paper_family": {
            "csat_followup": {"success": [8, 9, 6, 12], "calls_ref": [1.29, 1.16, 1.45, 1.01]},
            "churn_risk_analysis": {
                "success": [11, 15, 13, 13],
                "calls_ref": [1.33, 1.16, 1.24, 1.06],
            },
            "event_registration_consent": {
                "success": [16, 16, 16, 16],
                "calls_ref": [1.61, 1.21, 1.41, 1.23],
            },
            "gdpr_scoped_authority": {
                "success": [13, 14, 16, 16],
                "calls_ref": [1.57, 1.71, 1.43, 1.37],
            },
        },
        "family_calls_ref": "calls_ref_pooled",
        "default_results_dir": "results/stream-2-sonnet",
        "metrics": (
            "success",
            "calls_ref",
            "calls_ref_pooled",
            "reward",
            "gain",
            "norm_gain",
            "tool_errors",
            "tokens",
        ),
        "precision": {
            "calls_ref": 2,
            "calls_ref_pooled": 2,
            "reward": 2,
            "gain": 3,
            "norm_gain": 2,
        },
    },
}


def reference_calls(record: Mapping[str, Any]) -> int:
    episode = record["episode"]
    family = episode["family_id"]
    policy = episode["policy_version"]
    writes = int(episode["expected_gold_tool_calls"])
    if family in STREAM2_READ_OVERHEAD:
        return writes + STREAM2_READ_OVERHEAD[family][policy]
    if family in STREAM1_REFERENCE:
        return STREAM1_REFERENCE[family][policy]
    if family == "stale_invoice_cleanup":
        if policy == "A":
            return writes + 5
        voids = bool(episode.get("expected_void_slots"))
        pending = bool(episode.get("pending_approval_slots"))
        if pending and not voids:
            return 5
        if pending and voids:
            return 9
        raise ValueError(f"Unexpected Policy B stale-invoice case at run {record['run_index']}")
    raise ValueError(f"No operational reference for family {family!r}")


def tool_calls(record: Mapping[str, Any]) -> int:
    recorded = int(record["execution"]["tool_calls"])
    if recorded != len(record["execution"]["tool_trace"]):
        raise ValueError(f"Run {record['run_index']} call count does not match its trace")
    return recorded


def reward(record: Mapping[str, Any]) -> float:
    if not record["score"]["strict_success"]:
        return 0.0
    return min(1.0, reference_calls(record) / tool_calls(record))


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    successes = [item for item in records if item["score"]["strict_success"]]
    return {
        "episodes": len(records),
        "success": len(successes),
        "calls_ref": (
            mean(tool_calls(item) / reference_calls(item) for item in successes)
            if successes
            else None
        ),
        "calls_ref_pooled": (
            sum(tool_calls(item) for item in successes)
            / sum(reference_calls(item) for item in successes)
            if successes
            else None
        ),
        "reward": mean(reward(item) for item in records),
        "tool_errors": sum(int(item["execution"]["error_tool_calls"]) for item in records),
        "tokens": mean(
            int(item["execution"]["metrics"]["input_tokens"])
            + int(item["execution"]["metrics"]["output_tokens"])
            for item in records
        ),
    }


def _fmt(value: Any, digits: int) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def _same(value: Any, paper: Any, digits: int) -> bool:
    if value is None or paper is None:
        return value is None and paper is None
    if isinstance(paper, int):
        return value == paper
    return round(value, digits) == round(paper, digits)


class _Tally:
    """Count differences, separating disclosed re-run arms from unexpected ones."""

    def __init__(self, known: Mapping[str, str]) -> None:
        self.known = known
        self.unexpected = 0
        self.disclosed = 0

    def mark(self, arm: str, shown: str, paper: Any, digits: int) -> str:
        if arm in self.known:
            self.disclosed += 1
            return f"{shown} (paper {_fmt(paper, digits)}) +"
        self.unexpected += 1
        return f"{shown} (paper {_fmt(paper, digits)}) *"


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", choices=sorted(STUDIES), required=True)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Directory holding the study's run output, in the layout its run script "
        "writes (default: the shipped files in paper/results/<study>/ for the Sonnet "
        "studies, paper/<study>/ for stream-1-terra).",
    )
    parser.add_argument("--arm", action="append", default=[], metavar="NAME=PATH")
    args = parser.parse_args(argv)
    study = STUDIES[args.study]
    results_dir = (
        args.results_dir
        if args.results_dir is not None
        else HERE / study.get("default_results_dir", args.study)
    )
    paths = {name: results_dir / rel for name, rel in study["arms"].items()}
    for item in args.arm:
        name, _, path = item.partition("=")
        if not name or not path:
            parser.error(f"Expected NAME=PATH, got {item!r}")
        paths[name] = Path(path)  # a reported arm, or an extra column

    records: dict[str, list[dict[str, Any]]] = {}
    for name, path in paths.items():
        if path.is_file():
            artifact = json.loads(path.read_text(encoding="utf-8"))
            records[name] = sorted(artifact["episodes"], key=lambda item: item["run_index"])
        else:
            print(f"skip {name}: {path} not found")
    if "Stateless" not in records:
        print(
            f"error: no Stateless result found for study {args.study!r} under {results_dir}.\n"
            "No Stateless trajectory was found there. Generate one "
            f"first by following the {README_SECTION}, or point to your own output with "
            "--results-dir or --arm Stateless=PATH. Stateless is required to compute gain.",
            file=sys.stderr,
        )
        return 2

    baseline = {item["run_index"]: reward(item) for item in records["Stateless"]}
    headroom = 1.0 - mean(baseline.values())
    precision = study["precision"]
    tally = _Tally(study.get("known_rerun_arms", {}))
    print(f"\n{study['title']}\n")
    header = ("metric", *records)
    rows: dict[str, list[str]] = {}
    for name, items in records.items():
        if sorted(baseline) != [item["run_index"] for item in items]:
            raise ValueError(f"{name} is not aligned with Stateless by run index")
        summary = summarize(items)
        if name != "Stateless":
            gains = [reward(item) - baseline[item["run_index"]] for item in items]
            summary["gain"] = mean(gains)
            summary["norm_gain"] = mean(gains) / headroom
        expected = study["paper"].get(name, {})
        for metric in study["metrics"]:
            if metric not in summary:
                rows.setdefault(metric, []).append("-")
                continue
            value = summary[metric]
            digits = precision.get(metric, 0)
            if metric == "tokens":
                value = round(value)
            shown = f"{value}/{summary['episodes']}" if metric == "success" else _fmt(value, digits)
            if metric in expected and not _same(value, expected[metric], digits):
                shown = tally.mark(name, shown, expected[metric], digits)
            rows.setdefault(metric, []).append(shown)

    widths = [max(len(header[0]), 16)] + [max(len(h), 24) for h in header[1:]]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    for metric, values in rows.items():
        print("  ".join(v.ljust(w) for v, w in zip((metric, *values), widths)))

    family_expected = study.get("paper_family")
    if family_expected:
        reported = list(study["arms"])
        columns = [*reported, *(name for name in records if name not in reported)]
        calls_metric = study["family_calls_ref"]
        for metric in ("success", calls_metric):
            print(f"\nBy family: {metric}")
            print("  ".join(["family".ljust(30), *(name.ljust(22) for name in columns)]))
            for family, paper_values in family_expected.items():
                cells = []
                for name in columns:
                    if name not in records:
                        cells.append("-")
                        continue
                    items = [i for i in records[name] if i["episode"]["family_id"] == family]
                    summary = summarize(items)
                    paper = (
                        paper_values["success" if metric == "success" else "calls_ref"][
                            reported.index(name)
                        ]
                        if name in reported
                        else None
                    )
                    if metric == "success":
                        value = summary["success"]
                        cell = f"{value}/{len(items)}"
                        digits = 0
                    else:
                        value = summary[metric]
                        digits = 2
                        cell = _fmt(value, digits)
                    if name in reported and not _same(value, paper, digits):
                        cell = tally.mark(name, cell, paper, digits)
                    cells.append(cell)
                print("  ".join([family.ljust(30), *(c.ljust(22) for c in cells)]))

    print()
    if tally.unexpected:
        print(f"{tally.unexpected} value(s) differ from the paper (marked *). Model runs are stochastic, so differences are expected in a fresh rerun.")
    if tally.disclosed:
        print(f"{tally.disclosed} value(s) differ for a disclosed re-run (marked +).")
        for note in tally.known.values():
            print(f"  {note}")
    if not tally.unexpected and not tally.disclosed:
        print("All reproduced values match the paper.")
    elif not tally.unexpected:
        print("All other reproduced values match the paper.")
    return 1 if tally.unexpected else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

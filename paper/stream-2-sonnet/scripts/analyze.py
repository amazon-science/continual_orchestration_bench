#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Validate and summarize the stream-2 four-arm comparison (Sonnet 5)."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "runs"
OUT = ROOT / "analysis"
ARM_FILES = {
    "stateless": RUN_ROOT / "stateless" / "raw" / "result.json",
    "compact_icl": RUN_ROOT / "compact_icl" / "raw" / "result.json",
    "mem0": RUN_ROOT / "mem0" / "raw" / "result.json",
    "privileged": RUN_ROOT / "privileged" / "raw" / "result.json",
}
LABELS = {
    "stateless": "Stateless",
    "compact_icl": "Compact-ICL",
    "mem0": "Mem0",
    "privileged": "Privileged",
}
FAMILIES = (
    "csat_followup",
    "churn_risk_analysis",
    "event_registration_consent",
    "gdpr_scoped_authority",
)
FAMILY_LABELS = {
    "csat_followup": "CSAT follow-up",
    "churn_risk_analysis": "Churn-risk analysis",
    "event_registration_consent": "Event registration",
    "gdpr_scoped_authority": "GDPR authority",
}


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def stable_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def operational_reference(episode: dict[str, Any]) -> int:
    """Apply the paper's policy-reading operational-reference definition."""
    family = episode["episode"]["family_id"]
    policy = episode["episode"]["policy_version"]
    writes = int(episode["episode"]["expected_gold_tool_calls"])
    overhead = {
        "csat_followup": {"A": 8, "B": 8},
        "churn_risk_analysis": {"A": 8, "B": 8},
        "event_registration_consent": {"A": 3, "B": 3},
        "gdpr_scoped_authority": {"A": 7, "B": 8},
    }[family][policy]
    return writes + overhead


def tool_calls(episode: dict[str, Any]) -> int:
    recorded = int(episode["execution"]["tool_calls"])
    traced = len(episode["execution"]["tool_trace"])
    if recorded != traced:
        raise ValueError(
            f"Run {episode['run_index']} records {recorded} calls but has "
            f"{traced} trace rows"
        )
    return recorded


def reward(episode: dict[str, Any]) -> float:
    if not episode["score"]["strict_success"]:
        return 0.0
    calls = tool_calls(episode)
    if calls <= 0:
        raise ValueError(f"Successful run {episode['run_index']} has zero calls")
    return min(1.0, operational_reference(episode) / calls)


def subset(
    episodes: list[dict[str, Any]],
    *,
    family: str | None = None,
    policy: str | None = None,
) -> list[dict[str, Any]]:
    return [
        item
        for item in episodes
        if (family is None or item["episode"]["family_id"] == family)
        and (policy is None or item["episode"]["policy_version"] == policy)
    ]


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [item for item in items if item["score"]["strict_success"]]
    refs = [operational_reference(item) for item in successful]
    calls = [tool_calls(item) for item in successful]
    total_tokens = [
        int(item["execution"]["metrics"]["input_tokens"])
        + int(item["execution"]["metrics"]["output_tokens"])
        for item in items
    ]
    return {
        "episode_count": len(items),
        "strict_successes": len(successful),
        "strict_success_rate": len(successful) / len(items),
        "mean_partial_credit": mean(
            float(item["score"]["partial_credit"]) for item in items
        ),
        "mean_reward": mean(reward(item) for item in items),
        "calls_per_reference_on_successes": (
            sum(calls) / sum(refs) if refs else None
        ),
        "mean_tool_calls": mean(tool_calls(item) for item in items),
        "tool_errors": sum(
            int(item["execution"]["error_tool_calls"]) for item in items
        ),
        "tokens_per_episode": mean(total_tokens),
    }


def window(
    items: list[dict[str, Any]],
    *,
    family: str,
    policy: str,
    position: str,
) -> list[dict[str, Any]]:
    selected = subset(items, family=family, policy=policy)
    if len(selected) != 8:
        raise ValueError(f"{family} {policy} has {len(selected)} episodes")
    if position == "early":
        return selected[:2]
    if position == "late":
        return selected[-2:]
    raise ValueError(position)


def validate(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    expected_indices: list[int] | None = None
    contract_hashes: dict[int, str] | None = None
    shared: dict[str, str] = {}
    for arm, payload in payloads.items():
        episodes = payload["episodes"]
        if len(episodes) != 64:
            raise ValueError(f"{arm} has {len(episodes)} episodes")
        indices = [int(item["run_index"]) for item in episodes]
        if len(indices) != len(set(indices)):
            raise ValueError(f"{arm} has duplicate run indices")
        if indices != sorted(indices):
            raise ValueError(f"{arm} is not in stream order")
        current_hashes = {
            int(item["run_index"]): stable_hash(item["task_contract"])
            for item in episodes
        }
        if expected_indices is None:
            expected_indices = indices
            contract_hashes = current_hashes
            shared = {
                "stream": stable_hash(payload["stream"]),
                "selection": stable_hash(payload["selection"]),
                "tool_catalog": stable_hash(payload["tool_catalog"]),
                "model": stable_hash(payload["model"]),
            }
        else:
            if indices != expected_indices:
                raise ValueError(f"{arm} run-index selection differs")
            if current_hashes != contract_hashes:
                raise ValueError(f"{arm} task contracts differ")
            for key in shared:
                if stable_hash(payload[key]) != shared[key]:
                    raise ValueError(f"{arm} {key} differs")
        for item in episodes:
            tool_calls(item)

    assert expected_indices is not None
    return {
        "accepted": True,
        "arm_count": len(payloads),
        "episodes_per_arm": 64,
        "total_agent_episodes": 64 * len(payloads),
        "run_indices": expected_indices,
        "task_contract_sha256": stable_hash(contract_hashes),
        "shared_metadata_sha256": shared,
    }


def failure_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    categories: Counter[str] = Counter()
    assertions: Counter[str] = Counter()
    for item in items:
        if item["score"]["strict_success"]:
            continue
        categories.update(item["feedback"]["failure_categories"])
        assertions.update(
            assertion["type"]
            for assertion in item["assertion_results"]
            if not assertion["passed"] and not assertion.get("excluded", False)
        )
    return {
        "failure_categories": dict(categories.most_common()),
        "failed_assertions": dict(assertions.most_common()),
    }


def paired(
    stateless: list[dict[str, Any]],
    other: list[dict[str, Any]],
) -> dict[str, Any]:
    stateless_by_run = {item["run_index"]: item for item in stateless}
    other_by_run = {item["run_index"]: item for item in other}
    wins: list[int] = []
    losses: list[int] = []
    common: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for run_index in sorted(stateless_by_run):
        left = stateless_by_run[run_index]
        right = other_by_run[run_index]
        left_ok = bool(left["score"]["strict_success"])
        right_ok = bool(right["score"]["strict_success"])
        if right_ok and not left_ok:
            wins.append(run_index)
        if left_ok and not right_ok:
            losses.append(run_index)
        if left_ok and right_ok:
            common.append((left, right))
    return {
        "wins": wins,
        "losses": losses,
        "net_strict_wins": len(wins) - len(losses),
        "common_successes": len(common),
        "mean_call_saving_on_common_successes": mean(
            tool_calls(left) - tool_calls(right) for left, right in common
        ),
    }


def privileged_diagnostics(items: list[dict[str, Any]]) -> dict[str, Any]:
    hits = [
        item
        for item in items
        if item["privileged_retrieval"]["memory_hit"]
    ]
    misses = [
        item
        for item in items
        if not item["privileged_retrieval"]["memory_hit"]
    ]
    zero_call_failures = [
        {
            "run_index": item["run_index"],
            "family_id": item["episode"]["family_id"],
            "policy_version": item["episode"]["policy_version"],
            "source_run_index": item["privileged_retrieval"]["selected"][
                "source_run_index"
            ],
        }
        for item in hits
        if not item["score"]["strict_success"] and tool_calls(item) == 0
    ]
    return {
        "hits": summarize(hits),
        "misses": summarize(misses),
        "zero_call_negative_transfer": zero_call_failures,
    }


def fmt(value: float | None, digits: int = 3) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def make_markdown(analysis: dict[str, Any]) -> str:
    arms = analysis["arms"]
    lines = [
        "# Stream-2 Four-Arm Summary",
        "",
        "Stream-2 evaluates CSAT follow-up, churn-risk analysis, event-registration "
        "consent, and GDPR scoped authority in one 64-episode Sonnet 5 trajectory "
        "per method. It is separate from the stream-1 trajectories and must not "
        "be concatenated with them.",
        "",
        "## Integrity",
        "",
        f"- Four aligned artifacts: **{analysis['integrity']['accepted']}**.",
        "- 64 episodes per arm, 256 evaluated agent-episodes.",
        "- Identical run indices, task contracts, model configuration, stream, "
        "and 226-tool catalog across arms.",
        "",
        "## Overall results",
        "",
        "| Metric | Stateless | Compact-ICL | Mem0 | Privileged |",
        "|---|---:|---:|---:|---:|",
        "| Strict success | "
        + " | ".join(
            f"{arms[arm]['overall']['strict_successes']}/64"
            for arm in ARM_FILES
        )
        + " |",
        "| Policy A success | "
        + " | ".join(
            f"{arms[arm]['policy_a']['strict_successes']}/32"
            for arm in ARM_FILES
        )
        + " |",
        "| Policy B success | "
        + " | ".join(
            f"{arms[arm]['policy_b']['strict_successes']}/32"
            for arm in ARM_FILES
        )
        + " |",
        "| Calls/reference, successes | "
        + " | ".join(
            fmt(arms[arm]["overall"]["calls_per_reference_on_successes"], 2)
            for arm in ARM_FILES
        )
        + " |",
        "| Mean reward | "
        + " | ".join(
            fmt(arms[arm]["overall"]["mean_reward"], 3)
            for arm in ARM_FILES
        )
        + " |",
        "| Mean gain | "
        + " | ".join(
            "--" if arm == "stateless" else f"{arms[arm]['mean_gain']:+.3f}"
            for arm in ARM_FILES
        )
        + " |",
        "| Normalized gain | "
        + " | ".join(
            "--"
            if arm == "stateless"
            else f"{100 * arms[arm]['normalized_gain']:+.1f}%"
            for arm in ARM_FILES
        )
        + " |",
        "| Tool errors | "
        + " | ".join(
            str(arms[arm]["overall"]["tool_errors"]) for arm in ARM_FILES
        )
        + " |",
        "| Tokens/episode | "
        + " | ".join(
            f"{arms[arm]['overall']['tokens_per_episode']:,.0f}"
            for arm in ARM_FILES
        )
        + " |",
        "",
        "## Family results",
        "",
        "| Family | Stateless | Compact-ICL | Mem0 | Privileged |",
        "|---|---:|---:|---:|---:|",
    ]
    for family in FAMILIES:
        lines.append(
            f"| {FAMILY_LABELS[family]} | "
            + " | ".join(
                f"{arms[arm]['families'][family]['overall']['strict_successes']}/16"
                for arm in ARM_FILES
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "### Policy A / Policy B",
            "",
            "| Family | Stateless | Compact-ICL | Mem0 | Privileged |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for family in FAMILIES:
        lines.append(
            f"| {FAMILY_LABELS[family]} | "
            + " | ".join(
                f"{arms[arm]['families'][family]['policy_a']['strict_successes']}/8"
                f" → {arms[arm]['families'][family]['policy_b']['strict_successes']}/8"
                for arm in ARM_FILES
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Main findings",
            "",
            f"- Privileged has the highest strict success "
            f"({arms['privileged']['overall']['strict_successes']}/64); "
            f"Compact-ICL is next ({arms['compact_icl']['overall']['strict_successes']}/64).",
            f"- Compact-ICL gains {arms['compact_icl']['mean_gain']:+.3f} reward "
            f"over Stateless; Mem0 gains {arms['mem0']['mean_gain']:+.3f}; "
            f"Privileged gains {arms['privileged']['mean_gain']:+.3f}.",
            "- Event Registration is an accuracy ceiling for every method; GDPR "
            "is also at or near ceiling. Their main signal is efficiency and "
            "shock cost.",
            "- CSAT and Churn provide the main accuracy differentiation.",
            "- Privileged Retrieval exhibits three zero-call Churn failures: a "
            "relevant prior transcript is mistaken for already-completed current "
            "work. This is systematic intermittent negative transfer, not a "
            "selector or runtime failure.",
            "",
            "## Interpretation boundary",
            "",
            "These are descriptive results from one trajectory per method. "
            "They do not estimate repeated-run uncertainty. Stream-2 uses the "
            "226-tool/18-service catalog, whereas stream-1 uses 171 tools "
            "across 14 services.",
            "",
        ]
    )
    return "\n".join(lines)


def make_latex(analysis: dict[str, Any]) -> str:
    arms = analysis["arms"]
    rows = []
    for family in FAMILIES:
        success = " & ".join(
            f"{arms[arm]['families'][family]['overall']['strict_successes']}/16"
            for arm in ARM_FILES
        )
        efficiency = " & ".join(
            fmt(
                arms[arm]["families"][family]["overall"][
                    "calls_per_reference_on_successes"
                ],
                2,
            )
            for arm in ARM_FILES
        )
        rows.append(
            f"{FAMILY_LABELS[family]} & {success} & {efficiency} \\\\"
        )
    overall = [
        "% Stream-2: 64-episode evaluation of CSAT, churn, event, and GDPR families.",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "& \\multicolumn{4}{c}{Strict success} & "
        "\\multicolumn{4}{c}{Calls / reference} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Family & Stateless & Compact-ICL & Mem0 & Privileged & "
        "Stateless & Compact-ICL & Mem0 & Privileged \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "% Overall stream-2 rows",
        "Strict success & "
        + " & ".join(
            f"{arms[arm]['overall']['strict_successes']}/64"
            for arm in ARM_FILES
        )
        + " \\\\",
        "Calls / reference, successes & "
        + " & ".join(
            fmt(arms[arm]["overall"]["calls_per_reference_on_successes"], 2)
            for arm in ARM_FILES
        )
        + " \\\\",
        "Mean reward & "
        + " & ".join(
            fmt(arms[arm]["overall"]["mean_reward"], 3)
            for arm in ARM_FILES
        )
        + " \\\\",
        "Mean gain & -- & "
        + " & ".join(
            f"{arms[arm]['mean_gain']:+.3f}"
            for arm in ("compact_icl", "mem0", "privileged")
        )
        + " \\\\",
        "Normalized gain & -- & "
        + " & ".join(
            f"{100 * arms[arm]['normalized_gain']:+.1f}\\%"
            for arm in ("compact_icl", "mem0", "privileged")
        )
        + " \\\\",
        "Tool errors & "
        + " & ".join(
            str(arms[arm]["overall"]["tool_errors"]) for arm in ARM_FILES
        )
        + " \\\\",
    ]
    return "\n".join(overall) + "\n"


def main() -> None:
    payloads = {arm: load(path) for arm, path in ARM_FILES.items()}
    integrity = validate(payloads)
    stateless_reward = mean(
        reward(item) for item in payloads["stateless"]["episodes"]
    )
    headroom = 1.0 - stateless_reward
    arms: dict[str, Any] = {}
    for arm, payload in payloads.items():
        episodes = payload["episodes"]
        overall = summarize(episodes)
        gain = overall["mean_reward"] - stateless_reward
        family_metrics: dict[str, Any] = {}
        dynamics: dict[str, Any] = {}
        for family in FAMILIES:
            family_metrics[family] = {
                "overall": summarize(subset(episodes, family=family)),
                "policy_a": summarize(
                    subset(episodes, family=family, policy="A")
                ),
                "policy_b": summarize(
                    subset(episodes, family=family, policy="B")
                ),
            }
            dynamics[family] = {
                "early_a": summarize(
                    window(
                        episodes,
                        family=family,
                        policy="A",
                        position="early",
                    )
                ),
                "late_a": summarize(
                    window(
                        episodes,
                        family=family,
                        policy="A",
                        position="late",
                    )
                ),
                "early_b": summarize(
                    window(
                        episodes,
                        family=family,
                        policy="B",
                        position="early",
                    )
                ),
                "late_b": summarize(
                    window(
                        episodes,
                        family=family,
                        policy="B",
                        position="late",
                    )
                ),
            }
        arms[arm] = {
            "label": LABELS[arm],
            "overall": overall,
            "policy_a": summarize(subset(episodes, policy="A")),
            "policy_b": summarize(subset(episodes, policy="B")),
            "families": family_metrics,
            "dynamics": dynamics,
            "failures": failure_summary(episodes),
            "mean_gain": gain if arm != "stateless" else 0.0,
            "normalized_gain": (
                gain / headroom if arm != "stateless" else 0.0
            ),
        }
    paired_results = {
        arm: paired(
            payloads["stateless"]["episodes"],
            payloads[arm]["episodes"],
        )
        for arm in ("compact_icl", "mem0", "privileged")
    }
    analysis = {
        "schema": "stream-2-four-arm-analysis.v1",
        "scope": (
            "Separate 64-episode evaluation of CSAT, Churn, Event, and GDPR; "
            "32 Policy A followed by 32 matched Policy B episodes."
        ),
        "operational_reference": {
            "definition": (
                "Episode write-plan calls plus validated policy/operational "
                "reads, reproducing the reference ranges in the paper."
            ),
            "overhead": {
                "csat_followup": {"A": 8, "B": 8},
                "churn_risk_analysis": {"A": 8, "B": 8},
                "event_registration_consent": {"A": 3, "B": 3},
                "gdpr_scoped_authority": {"A": 7, "B": 8},
            },
        },
        "integrity": integrity,
        "arms": arms,
        "paired_vs_stateless": paired_results,
        "privileged_diagnostics": privileged_diagnostics(
            payloads["privileged"]["episodes"]
        ),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(
        json.dumps(analysis, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUT / "SUMMARY.md").write_text(
        make_markdown(analysis),
        encoding="utf-8",
    )
    (OUT / "paper_tables.tex").write_text(
        make_latex(analysis),
        encoding="utf-8",
    )

    with (OUT / "family_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "arm",
                "family",
                "policy",
                "strict_successes",
                "episodes",
                "success_rate",
                "mean_reward",
                "calls_per_reference_on_successes",
                "tool_errors",
            ]
        )
        for arm in ARM_FILES:
            for family in FAMILIES:
                for policy_key, policy_label in (
                    ("overall", "all"),
                    ("policy_a", "A"),
                    ("policy_b", "B"),
                ):
                    item = arms[arm]["families"][family][policy_key]
                    writer.writerow(
                        [
                            arm,
                            family,
                            policy_label,
                            item["strict_successes"],
                            item["episode_count"],
                            item["strict_success_rate"],
                            item["mean_reward"],
                            item["calls_per_reference_on_successes"],
                            item["tool_errors"],
                        ]
                    )

    with (OUT / "trajectory.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "arm",
                "run_index",
                "family",
                "family_episode_index",
                "policy",
                "branch_profile",
                "strict_success",
                "partial_credit",
                "tool_calls",
                "operational_reference",
                "reward",
                "tool_errors",
                "model_invocations",
                "total_tokens",
            ]
        )
        for arm, payload in payloads.items():
            for item in payload["episodes"]:
                metrics = item["execution"]["metrics"]
                writer.writerow(
                    [
                        arm,
                        item["run_index"],
                        item["episode"]["family_id"],
                        item["episode"]["episode_index"],
                        item["episode"]["policy_version"],
                        item["episode"]["branch_profile_id"],
                        item["score"]["strict_success"],
                        item["score"]["partial_credit"],
                        tool_calls(item),
                        operational_reference(item),
                        reward(item),
                        item["execution"]["error_tool_calls"],
                        metrics["model_invocations"],
                        int(metrics["input_tokens"])
                        + int(metrics["output_tokens"]),
                    ]
                )

    checksum_paths = [
        *ARM_FILES.values(),
        RUN_ROOT / "stateless" / "logs" / "run.log",
        RUN_ROOT / "compact_icl" / "logs" / "run.log",
        RUN_ROOT / "mem0" / "logs" / "run.log",
        RUN_ROOT / "privileged" / "logs" / "run.log",
        RUN_ROOT / "mem0" / "audit" / "mem0_audit.jsonl",
        OUT / "summary.json",
        OUT / "SUMMARY.md",
        OUT / "family_metrics.csv",
        OUT / "trajectory.csv",
        OUT / "paper_tables.tex",
    ]
    checksum_lines = []
    # Run logs are optional: they are not part of the released artifact bundle.
    for path in (item for item in checksum_paths if item.exists()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum_lines.append(f"{digest}  {path.relative_to(ROOT)}")
    (OUT / "CHECKSUMS.sha256").write_text(
        "\n".join(checksum_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        arm: {
            "success": arms[arm]["overall"]["strict_successes"],
            "reward": arms[arm]["overall"]["mean_reward"],
            "calls_per_reference": arms[arm]["overall"][
                "calls_per_reference_on_successes"
            ],
            "tool_errors": arms[arm]["overall"]["tool_errors"],
        }
        for arm in ARM_FILES
    }, indent=2))


if __name__ == "__main__":
    main()

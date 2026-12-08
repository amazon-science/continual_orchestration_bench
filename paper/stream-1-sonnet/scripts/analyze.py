#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Reproduce the stream-1 three-arm comparison (Stateless, Compact-ICL, Mem0)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1]
ARM_FILES = {
    "flat": ROOT / "raw" / "flat_stateless.json",
    "compact_icl": ROOT / "raw" / "compact_icl.json",
    "mem0": ROOT / "raw" / "mem0.json",
}
LABELS = {
    "flat": "Flat",
    "compact_icl": "Compact ICL",
    "mem0": "Mem0",
}


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def rate(episodes: list[dict]) -> float:
    return sum(bool(item["score"]["strict_success"]) for item in episodes) / len(episodes)


def subset(
    episodes: list[dict],
    *,
    policy: str | None = None,
    family: str | None = None,
) -> list[dict]:
    return [
        item
        for item in episodes
        if (policy is None or item["episode"]["policy_version"] == policy)
        and (family is None or item["episode"]["family_id"] == family)
    ]


def summarize_arm(payload: dict) -> dict:
    episodes = payload["episodes"]
    policy_a = subset(episodes, policy="A")
    policy_b = subset(episodes, policy="B")
    stale_a = subset(episodes, policy="A", family="stale_invoice_cleanup")
    stale_b = subset(episodes, policy="B", family="stale_invoice_cleanup")
    failures = [item for item in episodes if not item["score"]["strict_success"]]
    failure_categories: Counter[str] = Counter()
    failed_assertions: Counter[str] = Counter()
    for item in failures:
        failure_categories.update(item["feedback"]["failure_categories"])
        failed_assertions.update(
            assertion["type"]
            for assertion in item["assertion_results"]
            if not assertion["passed"] and not assertion.get("excluded", False)
        )
    stale_b_successes = [
        item["run_index"] for item in stale_b if item["score"]["strict_success"]
    ]
    return {
        "episode_count": len(episodes),
        "strict_successes": sum(item["score"]["strict_success"] for item in episodes),
        "strict_success_rate": rate(episodes),
        "policy_a_success_rate": rate(policy_a),
        "policy_b_success_rate": rate(policy_b),
        "mean_partial_credit": mean(item["score"]["partial_credit"] for item in episodes),
        "mean_tool_calls": mean(len(item["execution"]["tool_trace"]) for item in episodes),
        "mean_model_invocations": mean(
            item["execution"]["metrics"]["model_invocations"] for item in episodes
        ),
        "total_tool_errors": sum(item["execution"]["error_tool_calls"] for item in episodes),
        "early_to_late_a_success": [rate(policy_a[:8]), rate(policy_a[-8:])],
        "early_to_late_a_errors": [
            sum(item["execution"]["error_tool_calls"] for item in policy_a[:8]),
            sum(item["execution"]["error_tool_calls"] for item in policy_a[-8:]),
        ],
        "stale_a_early_to_late_success": [rate(stale_a[:2]), rate(stale_a[-2:])],
        "stale_b_success_runs": stale_b_successes,
        "stale_b_first_recovery_run": stale_b_successes[0] if stale_b_successes else None,
        "failure_categories": dict(failure_categories.most_common()),
        "failed_assertions": dict(failed_assertions.most_common()),
    }


def paired_metrics(payloads: dict[str, dict], left: str, right: str) -> dict:
    left_episodes = payloads[left]["episodes"]
    right_episodes = payloads[right]["episodes"]
    wins: list[int] = []
    losses: list[int] = []
    common_success: list[tuple[dict, dict]] = []
    for left_item, right_item in zip(left_episodes, right_episodes):
        left_ok = bool(left_item["score"]["strict_success"])
        right_ok = bool(right_item["score"]["strict_success"])
        if right_ok and not left_ok:
            wins.append(left_item["run_index"])
        if left_ok and not right_ok:
            losses.append(left_item["run_index"])
        if left_ok and right_ok:
            common_success.append((left_item, right_item))

    left_calls = [len(item[0]["execution"]["tool_trace"]) for item in common_success]
    right_calls = [len(item[1]["execution"]["tool_trace"]) for item in common_success]
    left_turns = [
        item[0]["execution"]["metrics"]["model_invocations"] for item in common_success
    ]
    right_turns = [
        item[1]["execution"]["metrics"]["model_invocations"] for item in common_success
    ]
    return {
        "left": left,
        "right": right,
        "right_wins": wins,
        "right_losses": losses,
        "net_strict_wins": len(wins) - len(losses),
        "common_strict_successes": len(common_success),
        "common_success_tool_calls": {
            "left_mean": mean(left_calls),
            "right_mean": mean(right_calls),
            "left_median": median(left_calls),
            "right_median": median(right_calls),
            "mean_saving": mean(left_calls) - mean(right_calls),
        },
        "common_success_model_invocations": {
            "left_mean": mean(left_turns),
            "right_mean": mean(right_turns),
        },
        "common_success_tool_errors": {
            "left": sum(item[0]["execution"]["error_tool_calls"] for item in common_success),
            "right": sum(item[1]["execution"]["error_tool_calls"] for item in common_success),
        },
    }


def audit_mem0() -> dict:
    event_counts: Counter[str] = Counter()
    call_counts: Counter[str] = Counter()
    call_statuses: Counter[str] = Counter()
    path = ROOT / "audit" / "mem0_audit.jsonl"
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            event_counts[event["event"]] += 1
            for call in event.get("bedrock_calls", []):
                component = str(call.get("component", "unknown"))
                call_counts[component] += 1
                call_statuses[f"{component}:{call.get('status', 'unknown')}"] += 1
    return {
        "events": dict(event_counts),
        "bedrock_calls": dict(call_counts),
        "bedrock_call_statuses": dict(call_statuses),
    }


def fmt_pct(value: float) -> str:
    return f"{value * 100 + 1e-9:.1f}%"


def make_report(metrics: dict) -> str:
    arms = metrics["arms"]
    family_rows = metrics["by_family_policy"]
    lines = [
        "# Stream-1 Three-Arm Memory Comparison",
        "",
        "All arms use the same frozen 64-episode, four-family A-to-B stream, "
        "Sonnet 5 actor, 171-tool catalog, 50-turn limit, and 15,000 output-token limit.",
        "",
        "## Primary Table",
        "",
        "| Memory signal | Flat | Compact ICL | Mem0 |",
        "|---|---:|---:|---:|",
        "| Overall strict success | "
        + " | ".join(
            f"{arms[name]['strict_successes']}/64 ({fmt_pct(arms[name]['strict_success_rate'])})"
            for name in ARM_FILES
        )
        + " |",
        "| Policy A strict success | "
        + " | ".join(fmt_pct(arms[name]["policy_a_success_rate"]) for name in ARM_FILES)
        + " |",
        "| Policy B strict success | "
        + " | ".join(fmt_pct(arms[name]["policy_b_success_rate"]) for name in ARM_FILES)
        + " |",
        "| Early -> late A success (first/last 8 stream episodes) | "
        + " | ".join(
            " -> ".join(fmt_pct(value) for value in arms[name]["early_to_late_a_success"])
            for name in ARM_FILES
        )
        + " |",
        "| Stale-invoice early -> late A (first/last 2 family episodes) | "
        + " | ".join(
            " -> ".join(
                fmt_pct(value) for value in arms[name]["stale_a_early_to_late_success"]
            )
            for name in ARM_FILES
        )
        + " |",
        "| Mean tool calls | "
        + " | ".join(f"{arms[name]['mean_tool_calls']:.1f}" for name in ARM_FILES)
        + " |",
        "| Mean model turns | "
        + " | ".join(f"{arms[name]['mean_model_invocations']:.1f}" for name in ARM_FILES)
        + " |",
        "| Early -> late A tool errors | "
        + " | ".join(
            f"{arms[name]['early_to_late_a_errors'][0]} -> "
            f"{arms[name]['early_to_late_a_errors'][1]}"
            for name in ARM_FILES
        )
        + " |",
        "| Stale-invoice Policy B first strict recovery | "
        + " | ".join(
            (
                f"run {arms[name]['stale_b_first_recovery_run']}"
                if arms[name]["stale_b_first_recovery_run"] is not None
                else "none"
            )
            for name in ARM_FILES
        )
        + " |",
        "",
        "## Family Results",
        "",
        "| Family | Policy | Flat | Compact ICL | Mem0 |",
        "|---|:---:|---:|---:|---:|",
    ]
    for row in family_rows:
        lines.append(
            f"| {row['family']} | {row['policy']} | "
            + " | ".join(f"{row[name]}/8" for name in ARM_FILES)
            + " |"
        )

    lines.extend(
        [
            "",
            "## Paired Evidence",
            "",
            "| Comparison | Strict wins-losses | Common-success episodes | "
            "Mean calls (left -> right) | Median calls (left -> right) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for pair in metrics["paired"]:
        calls = pair["common_success_tool_calls"]
        lines.append(
            f"| {LABELS[pair['left']]} -> {LABELS[pair['right']]} | "
            f"{len(pair['right_wins'])}-{len(pair['right_losses'])} | "
            f"{pair['common_strict_successes']} | "
            f"{calls['left_mean']:.2f} -> {calls['right_mean']:.2f} | "
            f"{calls['left_median']:.1f} -> {calls['right_median']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Pointed Findings",
            "",
            "- **Compact ICL contains the strongest learning signal.** It gains 14 strict "
            "episodes and loses 3 versus Flat. Nine episodes succeed only under Compact "
            "ICL; every one is stale-invoice.",
            "- **Stale invoice is the discriminating family.** Flat scores 1/16, Compact "
            "ICL 10/16, and Mem0 0/16. Compact ICL moves from 0/2 to 2/2 across Policy A "
            "and recovers after the first Policy B stale-invoice failure.",
            "- **Mem0 improves easy route reuse, not conditional policy reasoning.** It "
            "matches Compact ICL at 16/16 annual-review and 16/16 calendar, but never "
            "solves stale invoice.",
            "- **Mem0's extraction is lossy.** Its audit shows failed stale-invoice routes "
            "being converted into plausible procedural narratives and retrieved repeatedly. "
            "Sparse failure labels do not identify the exact authorization, alternate-route, "
            "or Slack-scoping condition that failed.",
            "- **Compact ICL has negative transfer on refunds after the shock.** Flat is "
            "8/8 on Policy B refunds; Compact ICL is 5/8. Each miss is near-complete "
            "execution rather than infrastructure failure.",
            "- **Memory strongly improves routing efficiency.** On episodes where both "
            "methods strictly succeed, Compact ICL saves 5.12 calls versus Flat and Mem0 "
            "saves 4.53. Calendar drives much of this gain.",
            "- **Few tool errors do not imply correctness.** Mem0 has only four tool errors "
            "but misses all 16 stale-invoice tasks. Exact policy decisions dominate API-call "
            "cleanliness.",
            "- **Evidence limitation:** this is one trajectory per arm. The temporal and "
            "paired structure is suggestive, but repeated trajectories are required for "
            "causal confidence.",
            "",
            "## Mem0 Infrastructure Audit",
            "",
            f"- Memory retrieval events: {metrics['mem0_audit']['events'].get('memory_retrieval', 0)}",
            f"- Memory update events: {metrics['mem0_audit']['events'].get('memory_update', 0)}",
            f"- Mem0 writer calls: {metrics['mem0_audit']['bedrock_calls'].get('mem0_llm', 0)}",
            f"- Embedding calls: {metrics['mem0_audit']['bedrock_calls'].get('mem0_embedder', 0)}",
            f"- Failed memory-layer Bedrock calls: "
            f"{sum(count for key, count in metrics['mem0_audit']['bedrock_call_statuses'].items() if key.endswith(':error'))}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    payloads = {name: load_json(path) for name, path in ARM_FILES.items()}
    reference = payloads["flat"]["episodes"]
    for name, payload in payloads.items():
        episodes = payload["episodes"]
        if len(episodes) != 64:
            raise ValueError(f"{name}: expected 64 episodes, found {len(episodes)}")
        for expected, actual in zip(reference, episodes):
            identity = ("run_index", "family_id", "episode_index", "policy_version", "twin_id")
            expected_id = (
                expected["run_index"],
                *(expected["episode"][key] for key in identity[1:]),
            )
            actual_id = (
                actual["run_index"],
                *(actual["episode"][key] for key in identity[1:]),
            )
            if expected_id != actual_id:
                raise ValueError(f"{name}: episode mismatch {expected_id} != {actual_id}")

    family_rows = []
    families = sorted(
        {item["episode"]["family_id"] for item in payloads["flat"]["episodes"]}
    )
    for family in families:
        for policy in ("A", "B"):
            row: dict[str, str | int] = {"family": family, "policy": policy}
            for name, payload in payloads.items():
                episodes = subset(payload["episodes"], policy=policy, family=family)
                row[name] = sum(item["score"]["strict_success"] for item in episodes)
            family_rows.append(row)

    metrics = {
        "schema": "stream-1-three-arm-analysis.v1",
        "episode_alignment_validated": True,
        "arms": {
            name: summarize_arm(payload) for name, payload in payloads.items()
        },
        "by_family_policy": family_rows,
        "paired": [
            paired_metrics(payloads, "flat", "compact_icl"),
            paired_metrics(payloads, "flat", "mem0"),
            paired_metrics(payloads, "mem0", "compact_icl"),
        ],
        "mem0_audit": audit_mem0(),
    }
    analysis_path = ROOT / "analysis" / "metrics.json"
    report_path = ROOT / "reports" / "THREE_ARM_COMPARISON.md"
    analysis_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(make_report(metrics), encoding="utf-8")
    print(f"Wrote {analysis_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()

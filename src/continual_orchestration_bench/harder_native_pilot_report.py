# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone HTML report for the harder-native pilot calibration."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _percent(value: Any) -> str:
    return "n/a" if value is None else f"{100 * float(value):.1f}%"


def _number(value: Any, digits: int = 1) -> str:
    return "n/a" if value is None else f"{float(value):,.{digits}f}"


def _phase_gold(
    episodes: Sequence[Mapping[str, Any]],
    policy_version: str,
) -> int:
    return sum(
        int(item["episode"]["expected_gold_tool_calls"])
        for item in episodes
        if item["episode"]["policy_version"] == policy_version
    )


def _phase_actual(
    episodes: Sequence[Mapping[str, Any]],
    policy_version: str,
) -> int:
    return sum(
        int(item["execution"]["tool_calls"])
        for item in episodes
        if item["episode"]["policy_version"] == policy_version
    )


def _failed_checks(item: Mapping[str, Any]) -> str:
    failed = [
        result
        for result in item["assertion_results"]
        if not result["passed"]
    ]
    if not failed:
        return "None"
    return "<br>".join(
        (
            f"<strong>{html.escape(str(result['type']))}</strong>: "
            f"<code>{html.escape(json.dumps(result.get('params', {}), sort_keys=True))}</code>"
        )
        for result in failed
    )


def _episode_rows(artifact: Mapping[str, Any]) -> str:
    rows = []
    for item in artifact["episodes"]:
        episode = item["episode"]
        execution = item["execution"]
        metrics = execution["metrics"]
        passed = bool(item["score"]["strict_success"])
        actual = int(execution["tool_calls"])
        gold = int(episode["expected_gold_tool_calls"])
        rows.append(
            "<tr>"
            f"<td>{int(item['run_index'])}</td>"
            f"<td><strong>{html.escape(str(episode['family_id']))}</strong>"
            f"<br><span>family episode {episode['episode_index']}</span></td>"
            f"<td>{html.escape(str(episode['policy_version']))}</td>"
            f"<td class=\"{'pass' if passed else 'fail'}\">"
            f"{'PASS' if passed else 'FAIL'}"
            f"<br><span>{_percent(item['score']['partial_credit'])} partial</span></td>"
            f"<td>{actual} / {gold}<br><span>{actual / gold:.2f}x gold</span></td>"
            f"<td>{metrics['model_invocations']}<br><span>"
            f"{int(metrics['input_tokens']) + int(metrics['output_tokens']):,} tokens"
            "</span></td>"
            "<td><details><summary>Inspect</summary>"
            f"<p><strong>Request</strong><br>{html.escape(str(episode['user_request']))}</p>"
            f"<p><strong>Failed checks</strong><br>{_failed_checks(item)}</p>"
            "</details></td>"
            "</tr>"
        )
    return "".join(rows)


def _trajectory(artifact: Mapping[str, Any]) -> str:
    episodes = artifact["episodes"]
    max_calls = max(
        max(
            int(item["execution"]["tool_calls"]),
            int(item["episode"]["expected_gold_tool_calls"]),
        )
        for item in episodes
    )
    rows = []
    for item in episodes:
        actual = int(item["execution"]["tool_calls"])
        gold = int(item["episode"]["expected_gold_tool_calls"])
        passed = bool(item["score"]["strict_success"])
        rows.append(
            "<div class=\"trajectory-row\">"
            f"<div class=\"trajectory-label\">{item['run_index']} · "
            f"{html.escape(str(item['episode']['family_id']))} · "
            f"Policy {html.escape(str(item['episode']['policy_version']))}</div>"
            "<div class=\"bars\">"
            f"<div class=\"bar actual {'ok' if passed else 'miss'}\" "
            f"style=\"width:{100 * actual / max_calls:.2f}%\">"
            f"<span>{actual} actual</span></div>"
            f"<div class=\"bar gold\" style=\"width:{100 * gold / max_calls:.2f}%\">"
            f"<span>{gold} gold</span></div>"
            "</div></div>"
        )
    return "".join(rows)


def render_harder_native_pilot_report(
    artifact: Mapping[str, Any],
    *,
    source_name: str,
) -> str:
    episodes = artifact["episodes"]
    summary = artifact["summary"]
    actual_total = sum(int(item["execution"]["tool_calls"]) for item in episodes)
    gold_total = sum(
        int(item["episode"]["expected_gold_tool_calls"])
        for item in episodes
    )
    pre_actual = _phase_actual(episodes, "A")
    pre_gold = _phase_gold(episodes, "A")
    post_actual = _phase_actual(episodes, "B")
    post_gold = _phase_gold(episodes, "B")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harder Native 2+2 Calibration</title>
<style>
:root {{ color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }}
body {{ margin: 0; color: #18211d; background: #f3f5f3; }}
main {{ max-width: 1220px; margin: 0 auto; padding: 30px 22px 54px; }}
h1 {{ margin: 0 0 8px; font-size: 29px; letter-spacing: 0; }}
h2 {{ margin: 30px 0 12px; font-size: 20px; letter-spacing: 0; }}
p {{ line-height: 1.55; }}
.subtle, td span {{ color: #5d6862; font-size: 13px; }}
.metrics {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1px; background: #cbd2ce; border: 1px solid #cbd2ce; margin: 22px 0; }}
.metric {{ background: white; padding: 15px; min-height: 72px; }}
.metric strong {{ display: block; font-size: 24px; margin-top: 6px; }}
.notice {{ border-left: 4px solid #9b6a18; background: #fffaf0; padding: 12px 15px; }}
.phase-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
.phase {{ background: white; border: 1px solid #d7dcd9; padding: 15px; }}
.phase h3 {{ margin: 0 0 10px; font-size: 16px; }}
.phase dl {{ display: grid; grid-template-columns: 1fr auto; gap: 7px 18px; margin: 0; }}
.phase dt, .phase dd {{ margin: 0; }}
.trajectory {{ background: white; border: 1px solid #d7dcd9; padding: 15px; }}
.trajectory-row {{ display: grid; grid-template-columns: 235px 1fr; gap: 12px;
  align-items: center; margin: 10px 0; }}
.trajectory-label {{ font-size: 13px; color: #46514b; overflow-wrap: anywhere; }}
.bars {{ display: grid; gap: 3px; }}
.bar {{ min-width: 54px; height: 20px; color: white; font-size: 12px;
  line-height: 20px; padding: 0 6px; box-sizing: border-box; white-space: nowrap; }}
.bar.ok {{ background: #21734f; }}
.bar.miss {{ background: #ad4937; }}
.bar.gold {{ background: #53616b; }}
table {{ width: 100%; border-collapse: collapse; background: white; font-size: 14px; }}
th, td {{ padding: 12px 11px; text-align: left; vertical-align: top;
  border-bottom: 1px solid #dce1de; }}
th {{ background: #263d34; color: white; font-weight: 600; }}
.pass {{ color: #146c43; font-weight: 700; }}
.fail {{ color: #a33a2b; font-weight: 700; }}
details {{ max-width: 390px; }}
summary {{ cursor: pointer; color: #285b49; }}
details p {{ color: #29342f; font-size: 13px; white-space: pre-wrap; }}
code {{ font-size: 12px; overflow-wrap: anywhere; }}
@media (max-width: 820px) {{
  main {{ padding: 20px 12px 40px; }}
  .metrics, .phase-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .trajectory-row {{ grid-template-columns: 1fr; }}
  table {{ display: block; overflow-x: auto; }}
}}
</style>
</head>
<body>
<main>
<h1>Harder Native 2+2 Calibration</h1>
<p>Fresh flat-stateless Sonnet 5 on two matched AutomationBench-derived task
families. Every episode receives the same 18-MCP, 226-tool catalog and no
history from earlier episodes.</p>
<p class="subtle">Schema: <code>{html.escape(str(artifact['schema']))}</code> ·
Source: <code>{html.escape(source_name)}</code></p>
<section class="metrics">
  <div class="metric"><span>Strict accuracy</span><strong>{_percent(summary['overall']['strict_success_rate'])}</strong></div>
  <div class="metric"><span>Mean partial credit</span><strong>{_percent(summary['overall']['mean_partial_credit'])}</strong></div>
  <div class="metric"><span>Actual / gold calls</span><strong>{actual_total} / {gold_total}</strong></div>
  <div class="metric"><span>Call inflation</span><strong>{actual_total / gold_total:.2f}x</strong></div>
</section>
<p class="notice"><strong>Interpretation boundary:</strong> this run validates
difficulty and solvability. Because the method is stateless, phase differences
do not measure shock adaptation or stale-memory recovery.</p>
<h2>Phase Summary</h2>
<section class="phase-grid">
  <div class="phase"><h3>Policy A</h3><dl>
    <dt>Strict accuracy</dt><dd>{_percent(summary['pre_shock']['strict_success_rate'])}</dd>
    <dt>Mean calls</dt><dd>{_number(summary['pre_shock']['mean_tool_calls'])}</dd>
    <dt>Actual / gold calls</dt><dd>{pre_actual} / {pre_gold}</dd>
    <dt>Call inflation</dt><dd>{pre_actual / pre_gold:.2f}x</dd>
  </dl></div>
  <div class="phase"><h3>Policy B</h3><dl>
    <dt>Strict accuracy</dt><dd>{_percent(summary['post_shock']['strict_success_rate'])}</dd>
    <dt>Mean calls</dt><dd>{_number(summary['post_shock']['mean_tool_calls'])}</dd>
    <dt>Actual / gold calls</dt><dd>{post_actual} / {post_gold}</dd>
    <dt>Call inflation</dt><dd>{post_actual / post_gold:.2f}x</dd>
  </dl></div>
</section>
<h2>Episode Trajectory</h2>
<section class="trajectory">{_trajectory(artifact)}</section>
<h2>Episode Audit</h2>
<table>
<thead><tr><th>Run</th><th>Family</th><th>Policy</th><th>Result</th>
<th>Calls A/G</th><th>Model use</th><th>Details</th></tr></thead>
<tbody>{_episode_rows(artifact)}</tbody>
</table>
</main>
</body>
</html>
"""


def write_harder_native_pilot_report(
    artifact: Mapping[str, Any],
    output: Path,
    *,
    source_name: str,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_harder_native_pilot_report(
            artifact,
            source_name=source_name,
        ),
        encoding="utf-8",
    )
    return output


__all__ = [
    "render_harder_native_pilot_report",
    "write_harder_native_pilot_report",
]

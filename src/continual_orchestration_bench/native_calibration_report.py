# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone HTML report for a hard native stateless calibration."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _percent(value: Any) -> str:
    return "n/a" if value is None else f"{100 * float(value):.1f}%"


def _number(value: Any, digits: int = 1) -> str:
    return "n/a" if value is None else f"{float(value):,.{digits}f}"


def _episode_rows(artifact: Mapping[str, Any]) -> str:
    rows = []
    for item in artifact["episodes"]:
        episode = item["episode"]
        execution = item["execution"]
        metrics = execution["metrics"]
        passed = bool(item["score"]["strict_success"])
        failed = [
            result for result in item["assertion_results"] if not result["passed"]
        ]
        failed_types: dict[str, int] = {}
        for result in failed:
            name = str(result["type"])
            failed_types[name] = failed_types.get(name, 0) + 1
        failures = ", ".join(
            f"{html.escape(name)} ({count})"
            for name, count in sorted(failed_types.items())
        )
        tool_names = ", ".join(
            html.escape(str(trace["tool_name"]))
            for trace in execution["tool_trace"]
        )
        request = html.escape(str(episode["user_request"]))
        rows.append(
            "<tr>"
            f"<td>{int(item['episode_index']) + 1}</td>"
            f"<td><strong>{html.escape(str(episode['task_name']))}</strong>"
            f"<br><span>{html.escape(str(episode['domain']))} · "
            f"{len(episode['mcp_boundaries'])} MCPs · "
            f"{episode['assertion_count']} assertions</span></td>"
            f"<td class=\"{'pass' if passed else 'fail'}\">"
            f"{'PASS' if passed else 'FAIL'}"
            f"<br><span>{_percent(item['score']['partial_credit'])} partial</span></td>"
            f"<td>{execution['tool_calls']}<br><span>"
            f"{execution['error_tool_calls']} errors</span></td>"
            f"<td>{metrics['model_invocations']}<br><span>"
            f"{int(metrics['input_tokens']) + int(metrics['output_tokens']):,} tokens"
            "</span></td>"
            "<td><details><summary>Question and diagnostics</summary>"
            f"<p>{request}</p><p><strong>Failed checks:</strong> "
            f"{failures or 'None'}</p><p><strong>Tool trace:</strong> "
            f"{tool_names or 'No tools called'}</p></details></td>"
            "</tr>"
        )
    return "".join(rows)


def render_hard_native_report(
    artifact: Mapping[str, Any],
    *,
    source_name: str,
) -> str:
    summary = artifact["summary"]
    task_count = len(artifact["task_names"])
    complete_count = len(artifact["episodes"])
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hard Native Calibration</title>
<style>
:root {{ color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; }}
body {{ margin: 0; color: #17201c; background: #f4f6f4; }}
main {{ max-width: 1240px; margin: 0 auto; padding: 32px 24px 56px; }}
h1 {{ margin: 0 0 8px; font-size: 30px; letter-spacing: 0; }}
p {{ line-height: 1.55; }}
.subtle, td span {{ color: #5d6862; font-size: 13px; }}
.metrics {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 1px; background: #ccd3ce; border: 1px solid #ccd3ce; margin: 24px 0; }}
.metric {{ background: white; padding: 16px; min-height: 74px; }}
.metric strong {{ display: block; font-size: 25px; margin-top: 6px; }}
table {{ width: 100%; border-collapse: collapse; background: white; font-size: 14px; }}
th, td {{ padding: 13px 12px; text-align: left; vertical-align: top;
  border-bottom: 1px solid #dce1de; }}
th {{ background: #263d34; color: white; font-weight: 600; }}
.pass {{ color: #146c43; font-weight: 700; }}
.fail {{ color: #a33a2b; font-weight: 700; }}
details {{ max-width: 410px; }}
summary {{ cursor: pointer; color: #285b49; }}
details p {{ color: #29342f; font-size: 13px; white-space: pre-wrap; }}
code {{ font-size: 12px; }}
@media (max-width: 800px) {{
  main {{ padding: 20px 12px 40px; }}
  .metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  table {{ display: block; overflow-x: auto; }}
}}
</style>
</head>
<body>
<main>
<h1>Hard Native Stateless Calibration</h1>
<p>This is a difficulty gate, not a memory experiment. One fresh Sonnet 5 agent
receives each native AutomationBench task with the same fixed 130-tool catalog
and no history from prior episodes.</p>
<p class="subtle">Slice: {html.escape(str(artifact['slice_id']))} ·
AutomationBench: <code>{html.escape(str(artifact['automationbench_revision']))}</code> ·
Source: <code>{html.escape(source_name)}</code></p>
<section class="metrics">
  <div class="metric"><span>Completed</span><strong>{complete_count}/{task_count}</strong></div>
  <div class="metric"><span>Strict accuracy</span><strong>{_percent(summary['strict_success_rate'])}</strong></div>
  <div class="metric"><span>Mean tool calls</span><strong>{_number(summary['mean_tool_calls'])}</strong></div>
  <div class="metric"><span>Mean partial credit</span><strong>{_percent(summary['mean_partial_credit'])}</strong></div>
</section>
<table>
<thead><tr><th>#</th><th>Native task</th><th>Result</th><th>Calls</th>
<th>Model use</th><th>Episode details</th></tr></thead>
<tbody>{_episode_rows(artifact)}</tbody>
</table>
</main>
</body>
</html>
"""


def write_hard_native_report(
    artifact: Mapping[str, Any],
    output: Path,
    *,
    source_name: str,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_hard_native_report(artifact, source_name=source_name),
        encoding="utf-8",
    )
    return output


def load_and_write_hard_native_report(source: Path, output: Path) -> Path:
    artifact = json.loads(source.read_text(encoding="utf-8"))
    return write_hard_native_report(
        artifact,
        output,
        source_name=str(source),
    )

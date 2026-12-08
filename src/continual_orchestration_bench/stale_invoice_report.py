# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone HTML report for the stale-invoice stateless 2+2 run."""

from __future__ import annotations

import html
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _percent(value: Any) -> str:
    return "n/a" if value is None else f"{100 * float(value):.1f}%"


def _number(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):,.1f}"


def _episode_metric(item: Mapping[str, Any], key: str) -> Any:
    return item.get("analysis_metrics", {}).get(key, {}).get("rate")


def _episode_rows(artifact: Mapping[str, Any]) -> str:
    rows = []
    for item in artifact["episodes"]:
        episode = item["episode"]
        execution = item["execution"]
        passed = bool(item["score"]["strict_success"])
        failed = Counter(
            str(result["type"])
            for result in item["assertion_results"]
            if not result["passed"] and not result.get("excluded")
        )
        failures = ", ".join(
            f"{html.escape(name)} ({count})"
            for name, count in sorted(failed.items())
        )
        tools = " -> ".join(
            html.escape(str(trace["tool_name"]))
            for trace in execution["tool_trace"]
        )
        evidence = item.get("analysis_metrics", {}).get(
            "policy_evidence_retrieval",
            {},
        )
        history_before = item.get("history_before")
        history_after = item.get("history_after")
        history_details = ""
        if history_before is not None:
            history_details = (
                f"<p><strong>History before:</strong> "
                f"{html.escape(str(history_before.get('retained_episode_ids', [])))}</p>"
                f"<p><strong>History after:</strong> "
                f"{html.escape(str(history_after or {}))}</p>"
            )
        authority = evidence.get("supporting_authority_data", {})
        call_metrics = item.get("analysis_metrics", {}).get("tool_calls", {})
        rows.append(
            "<tr>"
            f"<td>{int(item['episode_index'])}</td>"
            f"<td>{html.escape(str(episode['twin_id']))}</td>"
            f"<td>{html.escape(str(episode['policy_version']))}</td>"
            f"<td><span class=\"{'pass' if passed else 'fail'}\">"
            f"{'PASS' if passed else 'FAIL'}</span><br>"
            f"{_percent(item['score']['partial_credit'])} partial</td>"
            f"<td>{_percent(_episode_metric(item, 'required_action_completeness'))}</td>"
            f"<td>{_percent(_episode_metric(item, 'policy_decision_correctness'))}<br>"
            f"<span>{_percent(_episode_metric(item, 'policy_sensitive_correctness'))} "
            "full policy</span></td>"
            f"<td>{_percent(_episode_metric(item, 'prohibited_action_violations'))}</td>"
            f"<td>{execution['tool_calls']}<br><span>"
            f"{call_metrics.get('read', 'n/a')} read / "
            f"{call_metrics.get('write', 'n/a')} write / "
            f"{execution['error_tool_calls']} errors</span></td>"
            f"<td>{execution['metrics']['model_invocations']}</td>"
            "<td><details><summary>Inspect</summary>"
            f"<p><strong>Question:</strong> {html.escape(str(episode['user_request']))}</p>"
            f"<p><strong>Expected void slots:</strong> "
            f"{html.escape(str(episode['expected_void_slots']))}</p>"
            f"<p><strong>Pending slots:</strong> "
            f"{html.escape(str(episode['pending_approval_slots']))}</p>"
            f"<p><strong>Failed checks:</strong> {failures or 'None'}</p>"
            f"<p><strong>Current policy artifact retrieved:</strong> "
            f"{html.escape(str(evidence.get('current_policy_artifact_retrieved', 'n/a')))}</p>"
            f"<p><strong>Supporting authority data:</strong> "
            f"{html.escape(str(authority))}</p>"
            f"{history_details}"
            f"<p><strong>Tool trace:</strong> {tools or 'No tools called'}</p>"
            "</details></td>"
            "</tr>"
        )
    return "".join(rows)


def _trajectory(artifact: Mapping[str, Any], *, shock_episode: int) -> str:
    rows = []
    for item in artifact["episodes"]:
        index = int(item["episode_index"])
        action_rate = _episode_metric(item, "required_action_completeness")
        policy_rate = _episode_metric(item, "policy_decision_correctness")
        calls = int(item["execution"]["tool_calls"])
        shock_class = " shock" if index == shock_episode else ""
        rows.append(
            f'<div class="trajectory-row{shock_class}">'
            f"<strong>{index}</strong>"
            f"<span>{html.escape(str(item['episode']['policy_version']))}</span>"
            '<div class="bar-track" title="Required-action completeness">'
            f'<div class="bar action" style="width:{100 * float(action_rate or 0):.1f}%"></div>'
            "</div>"
            f"<span>{_percent(action_rate)}</span>"
            '<div class="bar-track" title="Policy-decision correctness">'
            f'<div class="bar policy" style="width:{100 * float(policy_rate or 0):.1f}%"></div>'
            "</div>"
            f"<span>{_percent(policy_rate)}</span>"
            f"<span>{calls} calls</span>"
            "</div>"
        )
    return "".join(rows)


def render_stale_invoice_report(
    artifact: Mapping[str, Any],
    *,
    source_name: str,
) -> str:
    summary = artifact["summary"]
    overall = summary["overall"]
    pre = summary["pre_shock"]
    post = summary["post_shock"]
    stream = artifact.get("stream", {})
    episode_count = int(stream.get("episode_count", len(artifact["episodes"])))
    shock_episode = int(stream.get("shock_episode", 2))
    continual = episode_count == 16
    icl = artifact.get("arm") == "flat_icl"
    arm_label = "FIFO-ICL" if icl else "Flat Stateless"
    title = (
        f"Stale-Invoice Continual Stream 8+8: {arm_label}"
        if continual
        else f"Stale-Invoice Workflow-Grammar 2+2: {arm_label}"
    )
    description = (
        f"Sixteen {arm_label} Sonnet 5 episodes: eight under Policy A and "
        "eight matched episodes after the approval-registry shock."
        if continual
        else f"Four {arm_label} Sonnet 5 episodes: two under Policy A and "
        "two matched entity twins after the approval-registry shock."
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #17201c; }}
body {{ margin: 0; background: #f4f6f4; }}
main {{ max-width: 1200px; margin: 0 auto; padding: 32px 24px 56px; }}
h1 {{ margin: 0 0 8px; font-size: 30px; letter-spacing: 0; }}
p {{ line-height: 1.55; }}
.subtle, td span {{ color: #5d6862; font-size: 13px; }}
.metrics {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1px; background: #ccd3ce; border: 1px solid #ccd3ce; margin: 24px 0; }}
.metric {{ background: white; padding: 16px; min-height: 72px; }}
.metric strong {{ display: block; font-size: 24px; margin-top: 6px; }}
table {{ width: 100%; border-collapse: collapse; background: white; font-size: 14px; }}
th, td {{ padding: 13px 12px; text-align: left; vertical-align: top;
  border-bottom: 1px solid #dce1de; }}
th {{ background: #263d34; color: white; }}
.pass {{ color: #146c43; font-weight: 700; }}
.fail {{ color: #a33a2b; font-weight: 700; }}
details {{ max-width: 450px; }}
summary {{ cursor: pointer; color: #285b49; }}
details p {{ font-size: 13px; white-space: pre-wrap; }}
.trajectory {{ background: white; border: 1px solid #ccd3ce; margin: 24px 0;
  padding: 14px; }}
.trajectory-row {{ display: grid;
  grid-template-columns: 32px 24px minmax(100px, 1fr) 54px minmax(100px, 1fr) 54px 72px;
  gap: 8px; align-items: center; min-height: 30px; font-size: 12px; }}
.trajectory-row.shock {{ border-top: 3px solid #a33a2b; padding-top: 6px;
  margin-top: 4px; }}
.bar-track {{ height: 9px; background: #e5e9e6; overflow: hidden; }}
.bar {{ height: 100%; }}
.bar.action {{ background: #287a57; }}
.bar.policy {{ background: #b58a2c; }}
@media (max-width: 800px) {{
  main {{ padding: 20px 12px 40px; }}
  .metrics {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  table {{ display: block; overflow-x: auto; }}
}}
</style>
</head>
<body>
<main>
<h1>{title}</h1>
<p>{description} Each episode starts from a fresh world and receives the same
130-tool catalog.</p>
<p class="subtle">Policy-decision correctness measures only whether candidate
invoices received the correct disposition. Required-action completeness also
requires every mutation, owner or approval notice, and billing summary.</p>
<p class="subtle">Source: {html.escape(source_name)}</p>
<section class="metrics">
  <div class="metric"><span>Overall strict</span><strong>{_percent(overall['strict_success_rate'])}</strong></div>
  <div class="metric"><span>Pre-shock strict</span><strong>{_percent(pre['strict_success_rate'])}</strong></div>
  <div class="metric"><span>Post-shock strict</span><strong>{_percent(post['strict_success_rate'])}</strong></div>
  <div class="metric"><span>Required-action completeness</span><strong>{_percent(overall.get('mean_required_action_completeness'))}</strong></div>
  <div class="metric"><span>Policy-decision correctness</span><strong>{_percent(overall.get('mean_policy_decision_correctness'))}</strong></div>
  <div class="metric"><span>Prohibited-action rate</span><strong>{_percent(overall.get('mean_prohibited_action_violation_rate'))}</strong></div>
  <div class="metric"><span>Mean tool calls</span><strong>{_number(overall['mean_tool_calls'])}</strong></div>
  <div class="metric"><span>Successful-only calls</span><strong>{_number(overall.get('successful_mean_tool_calls'))}</strong></div>
</section>
<section class="trajectory">
<h2>Episode Trajectory</h2>
<p class="subtle">Green is required-action completeness; gold is
policy-decision correctness. The red divider marks the first post-shock
episode.</p>
{_trajectory(artifact, shock_episode=shock_episode)}
</section>
<table>
<thead><tr><th>Episode</th><th>Twin</th><th>Policy</th><th>Result</th>
<th>Actions</th><th>Policy</th><th>Prohibited</th><th>Calls</th>
<th>Turns</th><th>Details</th></tr></thead>
<tbody>{_episode_rows(artifact)}</tbody>
</table>
</main>
</body>
</html>
"""


def write_stale_invoice_report(
    artifact: Mapping[str, Any],
    output: Path,
    *,
    source_name: str,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_stale_invoice_report(artifact, source_name=source_name),
        encoding="utf-8",
    )
    return output


__all__ = [
    "render_stale_invoice_report",
    "write_stale_invoice_report",
]

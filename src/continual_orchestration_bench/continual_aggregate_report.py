# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone HTML report for aggregated continual smoke replicates."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from .continual_aggregate import CONTINUAL_AGGREGATE_SCHEMA
from .models import Arm


def _percent(value: Any, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    number = float(value) * 100
    prefix = "+" if signed and number > 0 else ""
    return f"{prefix}{number:.1f}%"


def _number(value: Any, digits: int = 1, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    prefix = "+" if signed and number > 0 else ""
    return f"{prefix}{number:,.{digits}f}"


def _interval(
    estimate: Mapping[str, Any],
    *,
    percent: bool = False,
    signed: bool = False,
) -> str:
    formatter = _percent if percent else _number
    center = formatter(estimate["mean"], signed=signed)
    if estimate["ci95_low"] is None:
        return center
    low = formatter(estimate["ci95_low"])
    high = formatter(estimate["ci95_high"])
    return f"{center} [{low}, {high}]"


def _replicate_svg(aggregate: Mapping[str, Any]) -> str:
    width = 760
    height = 300
    left = 48
    right = 18
    top = 24
    bottom = 44
    plot_width = width - left - right
    plot_height = height - top - bottom
    replicates = aggregate["replicates"]
    group_width = plot_width / max(1, len(replicates))
    bar_width = min(34, group_width * 0.32)

    def y(value: float) -> float:
        return top + plot_height * (1 - value)

    chunks = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Success rate by independent replicate">'
        )
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        tick_y = y(tick)
        chunks.append(
            f'<line class="grid" x1="{left}" y1="{tick_y:.1f}" '
            f'x2="{width - right}" y2="{tick_y:.1f}"/>'
        )
        chunks.append(
            f'<text class="axis-label" x="{left - 9}" '
            f'y="{tick_y + 4:.1f}" text-anchor="end">'
            f"{tick * 100:.0f}%</text>"
        )
    for position, replicate in enumerate(replicates):
        center = left + (position + 0.5) * group_width
        stateless = float(replicate["stateless_success_rate"])
        icl = float(replicate["icl_success_rate"])
        for offset, value, css_class, label in (
            (-bar_width, stateless, "stateless", "Stateless"),
            (0, icl, "icl", "FIFO-ICL"),
        ):
            bar_x = center + offset
            bar_y = y(value)
            chunks.append(
                f'<rect class="bar {css_class}" x="{bar_x:.1f}" '
                f'y="{bar_y:.1f}" width="{bar_width:.1f}" '
                f'height="{top + plot_height - bar_y:.1f}">'
                f'<title>Replicate {replicate["replicate_id"]}, {label}: '
                f'{value * 100:.1f}%</title></rect>'
            )
        chunks.append(
            f'<text class="axis-label" x="{center:.1f}" y="{height - 16}" '
            f'text-anchor="middle">R{replicate["replicate_id"]}</text>'
        )
    chunks.append("</svg>")
    return "".join(chunks)


def _replicate_rows(aggregate: Mapping[str, Any]) -> str:
    return "".join(
        "<tr>"
        f'<td>{replicate["replicate_id"]}</td>'
        f'<td>{_percent(replicate["stateless_success_rate"])}</td>'
        f'<td>{_percent(replicate["icl_success_rate"])}</td>'
        f'<td>{_percent(replicate["icl_success_gain"], signed=True)}</td>'
        f'<td>{_number(replicate["icl_tool_call_delta"], signed=True)}</td>'
        f'<td>{_number(replicate["icl_total_token_delta"], digits=0, signed=True)}</td>'
        f'<td>{"Yes" if replicate["fifo_eviction_observed"] else "No"}</td>'
        "</tr>"
        for replicate in aggregate["replicates"]
    )


def _phase_svg(
    aggregate: Mapping[str, Any],
    *,
    metric: str,
    accuracy: bool,
) -> str:
    width = 900
    height = 340
    left = 58
    right = 22
    top = 43
    bottom = 66
    plot_width = width - left - right
    plot_height = height - top - bottom
    phases = aggregate["phases"]
    family_names = {
        None: "Baseline",
        "campaign_eligibility": "Campaign shock",
        "meeting_scheduling": "Meeting shock",
        "invoice_matching": "Finance shock",
        "support_compliance": "Support shock",
    }
    observed_highs = [
        float(phase["arms"][arm.value][metric]["ci95_high"])
        for phase in phases
        for arm in Arm
        if phase["arms"][arm.value][metric]["ci95_high"] is not None
    ]
    if not observed_highs:
        observed_highs = [
            float(phase["arms"][arm.value][metric]["mean"])
            for phase in phases
            for arm in Arm
        ]
    y_max = 1.0 if accuracy else max(5.0, math.ceil(max(observed_highs) / 5) * 5)

    def x(position: int) -> float:
        if len(phases) == 1:
            return left + plot_width / 2
        return left + plot_width * position / (len(phases) - 1)

    def y(value: float) -> float:
        clipped = max(0.0, min(y_max, value))
        return top + plot_height * (1 - clipped / y_max)

    tick_count = 4 if accuracy else max(1, int(y_max / 5))
    chunks = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{"Strict success" if accuracy else "Tool calls"} '
            'before and after cumulative policy shocks">'
        )
    ]
    for tick_index in range(tick_count + 1):
        tick = y_max * tick_index / tick_count
        tick_y = y(tick)
        label = f"{tick * 100:.0f}%" if accuracy else f"{tick:.0f}"
        chunks.append(
            f'<line class="grid" x1="{left}" y1="{tick_y:.1f}" '
            f'x2="{width - right}" y2="{tick_y:.1f}"/>'
        )
        chunks.append(
            f'<text class="axis-label" x="{left - 9}" '
            f'y="{tick_y + 4:.1f}" text-anchor="end">{label}</text>'
        )
    for position, phase in enumerate(phases):
        point_x = x(position)
        family_id = phase["newly_shocked_family"]
        label = family_names.get(family_id, str(family_id))
        if position > 0:
            boundary_x = (x(position - 1) + point_x) / 2
            chunks.append(
                f'<line class="shock-line" x1="{boundary_x:.1f}" y1="{top}" '
                f'x2="{boundary_x:.1f}" y2="{top + plot_height}"/>'
            )
        chunks.append(
            f'<text class="phase-label" x="{point_x:.1f}" '
            f'y="{height - 37}" text-anchor="middle">{escape(label)}</text>'
        )
        episode_indices = phase["episode_indices"]
        episode_label = (
            f"Episodes {episode_indices[0]}-{episode_indices[-1]}"
            if episode_indices
            else "No episodes"
        )
        chunks.append(
            f'<text class="axis-label" x="{point_x:.1f}" '
            f'y="{height - 20}" text-anchor="middle">{episode_label}</text>'
        )
    for arm, css_class, label in (
        (Arm.FLAT_STATELESS, "stateless", "Flat stateless"),
        (Arm.FLAT_ICL, "icl", "FIFO-ICL"),
    ):
        points = [
            (
                x(position),
                y(float(phase["arms"][arm.value][metric]["mean"])),
            )
            for position, phase in enumerate(phases)
        ]
        chunks.append(
            f'<polyline class="series {css_class}" points="'
            + " ".join(f"{point_x:.1f},{point_y:.1f}" for point_x, point_y in points)
            + '"/>'
        )
        for position, phase in enumerate(phases):
            estimate = phase["arms"][arm.value][metric]
            point_x, point_y = points[position]
            low = estimate["ci95_low"]
            high = estimate["ci95_high"]
            if low is not None and high is not None:
                low_y = y(float(low))
                high_y = y(float(high))
                chunks.extend(
                    [
                        (
                            f'<line class="error {css_class}" x1="{point_x:.1f}" '
                            f'y1="{high_y:.1f}" x2="{point_x:.1f}" '
                            f'y2="{low_y:.1f}"/>'
                        ),
                        (
                            f'<line class="error {css_class}" '
                            f'x1="{point_x - 5:.1f}" y1="{high_y:.1f}" '
                            f'x2="{point_x + 5:.1f}" y2="{high_y:.1f}"/>'
                        ),
                        (
                            f'<line class="error {css_class}" '
                            f'x1="{point_x - 5:.1f}" y1="{low_y:.1f}" '
                            f'x2="{point_x + 5:.1f}" y2="{low_y:.1f}"/>'
                        ),
                    ]
                )
            formatted = (
                _percent(estimate["mean"])
                if accuracy
                else _number(estimate["mean"])
            )
            chunks.append(
                f'<circle class="point {css_class}" cx="{point_x:.1f}" '
                f'cy="{point_y:.1f}" r="5"><title>{label}, '
                f'{family_names.get(phase["newly_shocked_family"])} phase: '
                f"{formatted}</title></circle>"
            )
    chunks.append("</svg>")
    return "".join(chunks)


def _family_rows(aggregate: Mapping[str, Any]) -> str:
    names = {
        "campaign_eligibility": "Campaign eligibility",
        "meeting_scheduling": "Meeting scheduling",
        "invoice_matching": "Invoice matching",
        "support_compliance": "Support compliance",
    }
    rows = []
    for family_id, family in aggregate["families"].items():
        icl = family["arms"][Arm.FLAT_ICL.value]
        rows.append(
            "<tr>"
            f"<td><strong>{escape(names.get(family_id, family_id))}</strong></td>"
            f'<td>{_interval(family["paired_icl_success_gain"], percent=True, signed=True)}</td>'
            f'<td>{_interval(family["paired_icl_tool_call_delta"], signed=True)}</td>'
            f'<td>{_interval(icl["pre_shock_success_rate"], percent=True)}</td>'
            f'<td>{_interval(icl["immediate_shock_success_rate"], percent=True)}</td>'
            f'<td>{_interval(icl["post_shock_success_rate"], percent=True)}</td>'
            f'<td>{_interval(icl["recovery_occurrence_lag"])}</td>'
            "</tr>"
        )
    return "".join(rows)


def _readout(aggregate: Mapping[str, Any]) -> str:
    paired = aggregate["paired"]
    success = paired["icl_strict_success_gain"]
    calls = paired["icl_mean_tool_call_delta"]
    turns = paired["icl_mean_model_invocation_delta"]
    tokens = paired["icl_mean_total_token_delta"]
    retained = aggregate["fifo"]["final_retained_episode_count"]
    accuracy_conclusive = (
        success["ci95_low"] is not None and success["ci95_low"] > 0
    ) or (
        success["ci95_high"] is not None and success["ci95_high"] < 0
    )
    accuracy_text = (
        "The paired accuracy interval excludes zero."
        if accuracy_conclusive
        else "The paired accuracy interval crosses zero, so these replicates "
        "do not establish an accuracy difference."
    )
    items = [
        (
            "FIFO-ICL changed mean tool use by "
            f"{_interval(calls, signed=True)} calls and model use by "
            f"{_interval(turns, signed=True)} turns per episode."
        ),
        accuracy_text,
        (
            "FIFO-ICL changed provider-reported usage by "
            f"{_interval(tokens, signed=True)} tokens per episode. Fewer "
            "actions therefore do not imply lower total inference cost."
        ),
        (
            "FIFO eviction occurred in "
            f"{_percent(aggregate['fifo']['eviction_observed_rate']['mean'])} "
            "of trajectories; the final context retained a mean of "
            f"{_number(retained['mean'])} complete episodes."
        ),
        (
            "Family averages are heterogeneous. Inspect the individual "
            "trajectory reports before attributing the aggregate effect to "
            "uniform learning."
        ),
    ]
    return "".join(f"<li>{escape(item)}</li>" for item in items)


def render_continual_aggregate_report(
    aggregate: Mapping[str, Any],
) -> str:
    """Render a self-contained report across independent replicates."""
    if aggregate.get("schema") != CONTINUAL_AGGREGATE_SCHEMA:
        raise ValueError("Unsupported continual aggregate schema")
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    stateless = aggregate["arms"][Arm.FLAT_STATELESS.value]
    icl = aggregate["arms"][Arm.FLAT_ICL.value]
    paired = aggregate["paired"]
    limits = "".join(
        f"<li>{escape(str(value))}</li>"
        for value in aggregate["interpretation_limits"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Continual-Orchestration Smoke Aggregate</title>
<style>
:root {{
  color-scheme: light;
  --ink: #18201c;
  --muted: #5d6761;
  --line: #d8dfda;
  --soft: #f3f6f4;
  --paper: #fff;
  --green: #16784a;
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #edf1ee; color: var(--ink); font: 14px/1.5 ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; letter-spacing: 0; }}
main {{ max-width: 1120px; min-height: 100vh; margin: 0 auto; background: var(--paper); }}
header {{ padding: 40px 46px 32px; border-bottom: 1px solid var(--line); }}
h1 {{ margin: 0 0 8px; font-size: 30px; line-height: 1.2; letter-spacing: 0; }}
h2 {{ margin: 0 0 17px; font-size: 20px; letter-spacing: 0; }}
h3 {{ margin: 0 0 10px; font-size: 15px; letter-spacing: 0; }}
p {{ margin: 0; }}
.subtitle {{ max-width: 800px; color: var(--muted); font-size: 16px; }}
.meta {{ margin-top: 14px; color: var(--muted); font-size: 12px; }}
section {{ padding: 30px 46px; border-bottom: 1px solid var(--line); }}
.metrics {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); border: 1px solid var(--line); }}
.metric {{ min-height: 110px; padding: 17px; border-right: 1px solid var(--line); }}
.metric:nth-child(3n) {{ border-right: 0; }}
.metric:nth-child(n+4) {{ border-top: 1px solid var(--line); }}
.metric-label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
.metric-value {{ display: block; margin-top: 7px; font-size: 22px; font-weight: 750; }}
.metric-note {{ display: block; margin-top: 6px; color: var(--muted); font-size: 11px; }}
.chart {{ border: 1px solid var(--line); padding: 10px 12px 6px; }}
.chart-grid {{ display: grid; gap: 22px; }}
.chart-note {{ max-width: 850px; margin-bottom: 22px; color: var(--muted); }}
svg {{ display: block; width: 100%; height: auto; }}
.grid {{ stroke: #dfe5e1; stroke-width: 1; }}
.axis-label {{ fill: var(--muted); font-size: 11px; }}
.bar.stateless {{ fill: #68746d; }}
.bar.icl {{ fill: var(--green); }}
.series {{ fill: none; stroke-width: 3; }}
.series.stateless, .error.stateless {{ stroke: #68746d; }}
.series.icl, .error.icl {{ stroke: var(--green); }}
.error {{ stroke-width: 1.5; }}
.point {{ stroke: var(--paper); stroke-width: 2; }}
.point.stateless {{ fill: #68746d; }}
.point.icl {{ fill: var(--green); }}
.shock-line {{ stroke: #aeb8b2; stroke-width: 1; stroke-dasharray: 5 5; }}
.phase-label {{ fill: var(--ink); font-size: 12px; font-weight: 650; }}
.legend {{ display: flex; gap: 18px; margin-top: 9px; color: var(--muted); font-size: 12px; }}
.legend span::before {{ content: ""; display: inline-block; width: 14px; height: 10px; margin-right: 6px; vertical-align: middle; background: #68746d; }}
.legend .icl::before {{ background: var(--green); }}
.table-scroll {{ overflow-x: auto; border: 1px solid var(--line); }}
table {{ width: 100%; min-width: 820px; border-collapse: collapse; }}
th {{ padding: 10px 11px; background: var(--soft); color: var(--muted); text-align: left; font-size: 10px; text-transform: uppercase; border-bottom: 1px solid var(--line); }}
td {{ padding: 12px 11px; border-bottom: 1px solid var(--line); vertical-align: top; }}
tbody tr:last-child td {{ border-bottom: 0; }}
.limits {{ background: #f8faf8; }}
.limits ul, .readout {{ margin: 0; padding-left: 18px; }}
.limits ul {{ color: var(--muted); }}
.limits li, .readout li {{ margin: 5px 0; }}
footer {{ padding: 22px 46px 32px; color: var(--muted); font-size: 12px; }}
@media (max-width: 800px) {{
  header, section, footer {{ padding-left: 21px; padding-right: 21px; }}
  .metrics {{ grid-template-columns: 1fr 1fr; }}
}}
</style>
</head>
<body>
<main>
<header>
  <h1>Continual-orchestration smoke aggregate</h1>
  <p class="subtitle">{aggregate["replicate_count"]} independent paired
  trajectories over the same 40-episode four-family stream, with arm order
  counterbalanced by replicate.</p>
  <p class="meta">Model: {escape(str(aggregate["model_id"]))} · Generated
  {generated}</p>
</header>
<section>
  <h2>Aggregate result</h2>
  <div class="metrics">
    <div class="metric"><span class="metric-label">Stateless success</span><span class="metric-value">{_interval(stateless["strict_success_rate"], percent=True)}</span><span class="metric-note">mean and 95% t interval</span></div>
    <div class="metric"><span class="metric-label">FIFO-ICL success</span><span class="metric-value">{_interval(icl["strict_success_rate"], percent=True)}</span><span class="metric-note">mean and 95% t interval</span></div>
    <div class="metric"><span class="metric-label">Paired ICL gain</span><span class="metric-value">{_interval(paired["icl_strict_success_gain"], percent=True, signed=True)}</span><span class="metric-note">percentage-point difference</span></div>
    <div class="metric"><span class="metric-label">Tool-call difference</span><span class="metric-value">{_interval(paired["icl_mean_tool_call_delta"], signed=True)}</span><span class="metric-note">ICL minus stateless per episode</span></div>
    <div class="metric"><span class="metric-label">Model-turn difference</span><span class="metric-value">{_interval(paired["icl_mean_model_invocation_delta"], signed=True)}</span><span class="metric-note">ICL minus stateless per episode</span></div>
    <div class="metric"><span class="metric-label">Token difference</span><span class="metric-value">{_interval(paired["icl_mean_total_token_delta"], signed=True)}</span><span class="metric-note">provider-reported tokens per episode</span></div>
  </div>
</section>
<section>
  <h2>Readout</h2>
  <ul class="readout">{_readout(aggregate)}</ul>
</section>
<section>
  <h2>Accuracy and tool use across shocks</h2>
  <p class="chart-note">Each phase contains eight balanced episodes per arm.
  Points are replicate means and error bars are 95% t intervals across
  independent trajectories. Each dashed boundary activates the shock named
  at the next point; shocks remain active in later phases.</p>
  <div class="chart-grid">
    <div>
      <h3>Strict final-state success</h3>
      <div class="chart">{_phase_svg(aggregate, metric="strict_success_rate", accuracy=True)}</div>
    </div>
    <div>
      <h3>Mean tool calls per episode</h3>
      <div class="chart">{_phase_svg(aggregate, metric="mean_tool_calls", accuracy=False)}</div>
    </div>
  </div>
  <div class="legend"><span>Flat stateless</span><span class="icl">Flat FIFO-ICL</span></div>
</section>
<section>
  <h2>Replicate success rates</h2>
  <div class="chart">{_replicate_svg(aggregate)}</div>
  <div class="legend"><span>Flat stateless</span><span class="icl">Flat FIFO-ICL</span></div>
</section>
<section>
  <h2>Independent trajectories</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Replicate</th><th>Stateless success</th><th>ICL success</th><th>ICL gain</th><th>ICL call delta</th><th>ICL token delta</th><th>FIFO eviction</th></tr></thead>
      <tbody>{_replicate_rows(aggregate)}</tbody>
    </table>
  </div>
</section>
<section>
  <h2>Family and shock estimates</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Family</th><th>Paired ICL success gain</th><th>Paired ICL call delta</th><th>ICL pre-shock</th><th>Immediate shock</th><th>ICL post-shock</th><th>Recovery lag</th></tr></thead>
      <tbody>{_family_rows(aggregate)}</tbody>
    </table>
  </div>
</section>
<section class="limits">
  <h2>Interpretation limits</h2>
  <ul>{limits}</ul>
</section>
<footer>Continual Orchestration Bench · aggregate smoke experiment</footer>
</main>
</body>
</html>
"""


def write_continual_aggregate_report(
    aggregate: Mapping[str, Any],
    output: Path,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_continual_aggregate_report(aggregate),
        encoding="utf-8",
    )
    return output


__all__ = [
    "render_continual_aggregate_report",
    "write_continual_aggregate_report",
]

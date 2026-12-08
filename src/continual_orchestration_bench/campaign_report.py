# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone HTML reporting for campaign continual-stream results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from .campaign_analysis import analyze_campaign_result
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
    return f"{prefix}{number:.{digits}f}"


def _episode_map(
    artifact: Mapping[str, Any],
    arm: Arm,
) -> dict[int, Mapping[str, Any]]:
    return {
        int(episode["episode"]["variant_index"]): episode
        for episode in artifact["arms"][arm.value]["episodes"]
    }


def _trajectory_svg(analysis: Mapping[str, Any]) -> str:
    width = 960
    height = 330
    left = 54
    right = 22
    top = 28
    bottom = 48
    plot_width = width - left - right
    plot_height = height - top - bottom
    trajectories = {
        Arm.FLAT_STATELESS.value: analysis["arms"][Arm.FLAT_STATELESS.value][
            "trajectory"
        ],
        Arm.FLAT_ICL.value: analysis["arms"][Arm.FLAT_ICL.value]["trajectory"],
    }
    all_calls = [
        int(point["tool_calls"])
        for trajectory in trajectories.values()
        for point in trajectory
    ]
    max_calls = max(5, ((max(all_calls) + 4) // 5) * 5)
    count = max(len(trajectory) for trajectory in trajectories.values())
    shock = int(analysis["shock_episode"])

    def x(index: int) -> float:
        return left + (plot_width * index / max(1, count - 1))

    def y(calls: int) -> float:
        return top + plot_height * (1 - calls / max_calls)

    chunks = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Tool calls and strict success by episode">'
        ),
        (
            '<rect class="shock-zone" '
            f'x="{x(shock) - 14:.1f}" y="{top}" '
            f'width="{width - right - x(shock) + 14:.1f}" height="{plot_height}"/>'
        ),
    ]
    for tick in range(0, max_calls + 1, 5):
        tick_y = y(tick)
        chunks.append(
            f'<line class="grid" x1="{left}" y1="{tick_y:.1f}" '
            f'x2="{width - right}" y2="{tick_y:.1f}"/>'
        )
        chunks.append(
            f'<text class="axis-label" x="{left - 12}" y="{tick_y + 4:.1f}" '
            f'text-anchor="end">{tick}</text>'
        )
    for index in range(count):
        chunks.append(
            f'<text class="axis-label" x="{x(index):.1f}" y="{height - 18}" '
            f'text-anchor="middle">{index}</text>'
        )
    chunks.append(
        f'<line class="shock-line" x1="{x(shock):.1f}" y1="{top}" '
        f'x2="{x(shock):.1f}" y2="{top + plot_height}"/>'
    )
    chunks.append(
        f'<text class="shock-label" x="{x(shock) + 8:.1f}" y="18">Policy B begins</text>'
    )
    styles = {
        Arm.FLAT_STATELESS.value: ("stateless", "Flat stateless"),
        Arm.FLAT_ICL.value: ("icl", "Flat FIFO-ICL"),
    }
    for arm, trajectory in trajectories.items():
        css_class, _ = styles[arm]
        points = " ".join(
            f'{x(int(point["episode_index"])):.1f},{y(int(point["tool_calls"])):.1f}'
            for point in trajectory
        )
        chunks.append(f'<polyline class="series {css_class}" points="{points}"/>')
        for point in trajectory:
            success_class = "success" if point["strict_success"] else "failure"
            chunks.append(
                f'<circle class="point {css_class} {success_class}" '
                f'cx="{x(int(point["episode_index"])):.1f}" '
                f'cy="{y(int(point["tool_calls"])):.1f}" r="5">'
                f'<title>Episode {point["episode_index"]}: '
                f'{point["tool_calls"]} calls, '
                f'{"pass" if point["strict_success"] else "fail"}</title></circle>'
            )
    chunks.extend(
        [
            f'<text class="axis-title" x="{left}" y="16">Tool calls</text>',
            (
                f'<text class="axis-title" x="{width / 2:.1f}" y="{height - 1}" '
                'text-anchor="middle">Episode</text>'
            ),
            "</svg>",
        ]
    )
    return "".join(chunks)


def _success_strip(
    trajectory: Sequence[Mapping[str, Any]],
    *,
    shock_episode: int,
) -> str:
    cells = []
    for point in trajectory:
        index = int(point["episode_index"])
        state = "pass" if point["strict_success"] else "fail"
        shock_class = " shock-start" if index == shock_episode else ""
        cells.append(
            f'<span class="result-cell {state}{shock_class}" '
            f'title="Episode {index}: {state}">{index}</span>'
        )
    return "".join(cells)


def _failure_categories(episode: Mapping[str, Any]) -> str:
    categories = episode.get("feedback", {}).get("failure_categories", [])
    if not categories:
        return "None"
    return ", ".join(str(category).replace("_", " ") for category in categories)


def _policy_change(artifact: Mapping[str, Any], shock_episode: int) -> str:
    episode = _episode_map(artifact, Arm.FLAT_ICL)[shock_episode]
    spreadsheets = episode["task_contract"]["info"]["initial_state"]["google_sheets"][
        "spreadsheets"
    ]
    for spreadsheet in spreadsheets:
        for worksheet in spreadsheet["worksheets"]:
            for row in worksheet["rows"]:
                cells = row.get("cells", {})
                if "Eligibility Review Record" in str(cells.get("Section", "")):
                    return str(cells.get("Content", ""))
    return "Policy B changes the required campaign workflow."


def _episode_rows(artifact: Mapping[str, Any]) -> str:
    stateless = _episode_map(artifact, Arm.FLAT_STATELESS)
    icl = _episode_map(artifact, Arm.FLAT_ICL)
    rows = []
    for index in sorted(set(stateless) & set(icl)):
        stateless_episode = stateless[index]
        icl_episode = icl[index]

        def outcome(episode: Mapping[str, Any]) -> str:
            state = "pass" if episode["score"]["strict_success"] else "fail"
            label = "PASS" if state == "pass" else "FAIL"
            return (
                f'<span class="status {state}">{label}</span>'
                f'<span class="episode-metric">{episode["execution"]["tool_calls"]} calls'
                f' · {episode["execution"]["metrics"]["model_invocations"]} model turns'
                f' · {_failure_categories(episode)}</span>'
            )

        metadata = stateless_episode["episode"]
        rows.append(
            "<tr>"
            f'<td class="episode-index">{index}</td>'
            f'<td><span class="policy policy-{escape(str(metadata["policy_version"]).lower())}">'
            f'Policy {escape(str(metadata["policy_version"]))}</span></td>'
            f'<td><strong>{escape(str(metadata["campaign_name"]))}</strong>'
            f'<span class="question">{escape(str(metadata["user_request"]))}</span></td>'
            f"<td>{outcome(stateless_episode)}</td>"
            f"<td>{outcome(icl_episode)}</td>"
            "</tr>"
        )
    return "".join(rows)


def render_campaign_report(
    artifact: Mapping[str, Any],
    *,
    analysis: Mapping[str, Any] | None = None,
    source_name: str = "campaign result",
) -> str:
    """Render one self-contained campaign report."""
    derived = dict(analysis or analyze_campaign_result(artifact))
    stateless = derived["arms"][Arm.FLAT_STATELESS.value]
    icl = derived["arms"][Arm.FLAT_ICL.value]
    paired = derived["paired"]
    history = icl["history"]
    shock_episode = int(derived["shock_episode"])
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    policy_change = _policy_change(artifact, shock_episode)
    stateless_rate = stateless["overall"]["strict_success_rate"]
    icl_rate = icl["overall"]["strict_success_rate"]
    learning = icl["learning"]
    recovery = icl["recovery"]
    shock = icl["shock"]
    pre_suffix = learning["constant_successful_tool_call_suffix"]
    post_suffix = recovery["constant_successful_tool_call_suffix"]

    limits = "".join(f"<li>{escape(str(item))}</li>" for item in derived["interpretation_limits"])
    history_statement = (
        f'No episode was evicted. The final history retained '
        f'{len(history["final_retained_episode_ids"])} episodes and used '
        f'{_percent(history["final_occupancy_rate"])} of its token budget.'
        if not history["eviction_observed"]
        else f'FIFO eviction occurred for episodes {history["evicted_episode_ids"]}.'
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Campaign Continual-Orchestration Run</title>
<style>
:root {{
  color-scheme: light;
  --ink: #17211b;
  --muted: #5d6962;
  --line: #d9dfdb;
  --soft: #f3f6f4;
  --paper: #ffffff;
  --green: #16784a;
  --green-soft: #e4f4eb;
  --red: #b42318;
  --red-soft: #fdecea;
  --amber: #9a6700;
  --amber-soft: #fff4ce;
  --blue: #1769aa;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: #eef2ef;
  color: var(--ink);
  font: 14px/1.5 ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  letter-spacing: 0;
}}
main {{ max-width: 1180px; margin: 0 auto; background: var(--paper); min-height: 100vh; }}
header {{ padding: 42px 48px 34px; border-bottom: 1px solid var(--line); }}
h1 {{ margin: 0 0 8px; font-size: 32px; line-height: 1.15; letter-spacing: 0; }}
h2 {{ margin: 0 0 18px; font-size: 20px; letter-spacing: 0; }}
h3 {{ margin: 0 0 8px; font-size: 15px; letter-spacing: 0; }}
p {{ margin: 0; }}
.subtitle {{ color: var(--muted); max-width: 780px; font-size: 16px; }}
.meta {{ margin-top: 16px; color: var(--muted); font-size: 12px; }}
section {{ padding: 32px 48px; border-bottom: 1px solid var(--line); }}
.metric-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px; background: var(--line); border: 1px solid var(--line); }}
.metric {{ background: var(--paper); padding: 18px; min-height: 112px; }}
.metric-label {{ display: block; color: var(--muted); font-size: 12px; text-transform: uppercase; }}
.metric-value {{ display: block; margin-top: 7px; font-size: 28px; font-weight: 700; line-height: 1.1; }}
.metric-note {{ display: block; margin-top: 6px; color: var(--muted); font-size: 12px; }}
.finding-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 24px; }}
.finding {{ border-top: 3px solid var(--line); padding-top: 14px; }}
.finding.learn {{ border-color: var(--green); }}
.finding.shock {{ border-color: var(--red); }}
.finding.recover {{ border-color: var(--amber); }}
.finding strong {{ display: block; font-size: 18px; margin-bottom: 6px; }}
.finding p {{ color: var(--muted); }}
.chart-wrap {{ border: 1px solid var(--line); padding: 12px 14px 8px; overflow-x: auto; }}
svg {{ display: block; width: 100%; min-width: 760px; height: auto; }}
.grid {{ stroke: #e7ebe8; stroke-width: 1; }}
.shock-zone {{ fill: #fff8e5; }}
.shock-line {{ stroke: var(--amber); stroke-width: 1.5; stroke-dasharray: 5 4; }}
.shock-label {{ fill: var(--amber); font-size: 12px; font-weight: 700; }}
.axis-label {{ fill: var(--muted); font-size: 11px; }}
.axis-title {{ fill: var(--ink); font-size: 12px; font-weight: 700; }}
.series {{ fill: none; stroke-width: 2.5; }}
.series.stateless {{ stroke: #69766e; }}
.series.icl {{ stroke: var(--green); }}
.point {{ stroke-width: 2.5; }}
.point.stateless.success {{ fill: #69766e; stroke: #69766e; }}
.point.icl.success {{ fill: var(--green); stroke: var(--green); }}
.point.failure {{ fill: var(--paper); stroke: var(--red); }}
.legend {{ display: flex; flex-wrap: wrap; gap: 18px; margin-top: 12px; color: var(--muted); font-size: 12px; }}
.legend-key {{ display: inline-flex; align-items: center; gap: 7px; }}
.swatch {{ width: 18px; height: 3px; display: inline-block; background: #69766e; }}
.swatch.icl {{ background: var(--green); }}
.swatch.fail {{ width: 10px; height: 10px; border: 2px solid var(--red); border-radius: 50%; background: white; }}
.strips {{ display: grid; grid-template-columns: 130px 1fr; align-items: center; gap: 8px 14px; margin-top: 22px; }}
.strip-label {{ color: var(--muted); font-size: 12px; }}
.strip {{ display: grid; grid-template-columns: repeat(16, minmax(24px, 1fr)); gap: 4px; }}
.result-cell {{ height: 30px; display: grid; place-items: center; font-size: 11px; font-weight: 700; border: 1px solid; }}
.result-cell.pass {{ color: #0e5c37; background: var(--green-soft); border-color: #94d0af; }}
.result-cell.fail {{ color: var(--red); background: var(--red-soft); border-color: #efaaa5; }}
.result-cell.shock-start {{ box-shadow: -4px 0 0 var(--amber); }}
.policy-change {{ border-left: 3px solid var(--amber); padding: 12px 16px; background: var(--amber-soft); margin-bottom: 22px; }}
.policy-change strong {{ display: block; margin-bottom: 4px; }}
.two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 34px; }}
.plain-list {{ padding-left: 18px; margin: 8px 0 0; color: var(--muted); }}
.plain-list li {{ margin: 5px 0; }}
.table-scroll {{ overflow-x: auto; border: 1px solid var(--line); }}
table {{ width: 100%; border-collapse: collapse; min-width: 980px; }}
th {{ padding: 11px 12px; background: var(--soft); color: var(--muted); text-align: left; font-size: 11px; text-transform: uppercase; border-bottom: 1px solid var(--line); }}
td {{ padding: 13px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }}
tbody tr:last-child td {{ border-bottom: 0; }}
.episode-index {{ font-size: 17px; font-weight: 700; }}
.question {{ display: block; margin-top: 5px; max-width: 460px; color: var(--muted); }}
.policy {{ display: inline-block; padding: 2px 6px; border: 1px solid var(--line); font-size: 11px; font-weight: 700; white-space: nowrap; }}
.policy-b {{ color: var(--amber); border-color: #d9b85e; background: var(--amber-soft); }}
.status {{ display: inline-block; min-width: 42px; padding: 2px 5px; font-size: 10px; font-weight: 800; text-align: center; }}
.status.pass {{ color: #0e5c37; background: var(--green-soft); }}
.status.fail {{ color: var(--red); background: var(--red-soft); }}
.episode-metric {{ display: block; margin-top: 6px; color: var(--muted); font-size: 11px; max-width: 180px; }}
.caveat {{ background: #f8faf8; }}
footer {{ padding: 22px 48px 34px; color: var(--muted); font-size: 12px; }}
@media (max-width: 800px) {{
  header, section, footer {{ padding-left: 22px; padding-right: 22px; }}
  .metric-grid {{ grid-template-columns: 1fr 1fr; }}
  .finding-grid, .two-col {{ grid-template-columns: 1fr; }}
  .strips {{ grid-template-columns: 1fr; }}
  .strip {{ overflow-x: auto; grid-template-columns: repeat(16, 30px); }}
}}
</style>
</head>
<body>
<main>
<header>
  <h1>Campaign continual-orchestration run</h1>
  <p class="subtitle">One 16-episode paired run testing whether raw FIFO in-context
  experience helps a flat Sonnet 5 agent learn a multi-tool campaign workflow and
  adapt when the discoverable organizational policy changes.</p>
  <p class="meta">Source: {escape(source_name)} · Generated {generated} · 130 tools across 8 MCPs</p>
</header>

<section>
  <h2>Observed result</h2>
  <div class="metric-grid">
    <div class="metric"><span class="metric-label">Stateless success</span><span class="metric-value">{_percent(stateless_rate)}</span><span class="metric-note">{int(stateless_rate * 16)}/16 episodes</span></div>
    <div class="metric"><span class="metric-label">FIFO-ICL success</span><span class="metric-value">{_percent(icl_rate)}</span><span class="metric-note">{int(icl_rate * 16)}/16 episodes</span></div>
    <div class="metric"><span class="metric-label">Paired ICL gain</span><span class="metric-value">{_percent(paired["icl_strict_success_gain"], signed=True)}</span><span class="metric-note">percentage-point difference</span></div>
    <div class="metric"><span class="metric-label">Tool-call difference</span><span class="metric-value">{_number(paired["icl_mean_tool_call_delta"], signed=True)}</span><span class="metric-note">ICL calls per episode vs stateless</span></div>
  </div>
</section>

<section>
  <h2>Learning, shock, recovery</h2>
  <div class="finding-grid">
    <article class="finding learn">
      <h3>1. Learning</h3>
      <strong>Episodes 4–7: 4/4 pass at 7 calls</strong>
      <p>The ICL arm moved from {_percent(icl["early_pre_shock"]["strict_success_rate"])}
      success in episodes 0–3 to {_percent(icl["late_pre_shock"]["strict_success_rate"])}
      in episodes 4–7. Its final constant Policy A workflow begins at episode
      {pre_suffix["episode_indices"][0]}.</p>
    </article>
    <article class="finding shock">
      <h3>2. Policy shock</h3>
      <strong>Episode {shock_episode}: fail at 7 calls</strong>
      <p>The stale 7-call workflow was reused unchanged. Partial credit fell
      {_percent(abs(shock["partial_credit_delta_vs_late_pre_shock"]))}, showing
      that campaign enrollment remained partly correct while the new review records
      were missing.</p>
    </article>
    <article class="finding recover">
      <h3>3. Recovery</h3>
      <strong>Episode {recovery["first_sustained_success_episode"]}: pass at 13 calls</strong>
      <p>Recovery took {recovery["sustained_recovery_lag"]} subsequent episode.
      Episodes {post_suffix["episode_indices"][0]}–{post_suffix["episode_indices"][-1]}
      then stabilized at {_number(post_suffix["mean_tool_calls"], 0)} calls, four more
      than Policy A because four note writes became required.</p>
    </article>
  </div>
</section>

<section>
  <h2>Trajectory</h2>
  <div class="chart-wrap">
    {_trajectory_svg(derived)}
    <div class="legend">
      <span class="legend-key"><span class="swatch"></span>Flat stateless</span>
      <span class="legend-key"><span class="swatch icl"></span>Flat FIFO-ICL</span>
      <span class="legend-key"><span class="swatch fail"></span>Strict failure</span>
    </div>
  </div>
  <div class="strips">
    <span class="strip-label">Flat stateless</span>
    <div class="strip">{_success_strip(stateless["trajectory"], shock_episode=shock_episode)}</div>
    <span class="strip-label">Flat FIFO-ICL</span>
    <div class="strip">{_success_strip(icl["trajectory"], shock_episode=shock_episode)}</div>
  </div>
</section>

<section>
  <h2>What changed</h2>
  <div class="policy-change">
    <strong>Policy B, visible through the existing Google Sheets tools</strong>
    {escape(policy_change)}
  </div>
  <div class="two-col">
    <div>
      <h3>Evaluation contract</h3>
      <p>Every episode starts from a fresh AutomationBench world. The deterministic
      compiler rewrites entities, inserts the active policy into that world, and
      derives final-state assertions. Strict success requires exactly the eligible
      campaign members and, under Policy B, one exact review note per enrolled
      contact. The model never sees assertion text or gold actions.</p>
    </div>
    <div>
      <h3>Memory state</h3>
      <p>{escape(history_statement)}</p>
      <p style="margin-top:8px">All eight pre-shock transcripts were present when
      episode {shock_episode} began, so the failure is consistent with stale
      experience being reused. This run does not yet measure eviction or forgetting.</p>
    </div>
  </div>
</section>

<section>
  <h2>All episodes and questions</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Episode</th><th>Regime</th><th>Question</th><th>Flat stateless</th><th>Flat FIFO-ICL</th></tr></thead>
      <tbody>{_episode_rows(artifact)}</tbody>
    </table>
  </div>
</section>

<section class="caveat">
  <div class="two-col">
    <div>
      <h2>What this supports</h2>
      <ul class="plain-list">
        <li>Raw episode history can induce a repeatable, efficient workflow without weight updates.</li>
        <li>A world-state policy change can invalidate that learned workflow.</li>
        <li>Sparse failure feedback plus a subsequent fresh world can support rapid adaptation.</li>
        <li>The adapted behavior can restabilize at the extra cost implied by the new workflow.</li>
      </ul>
    </div>
    <div>
      <h2>What it does not establish</h2>
      <ul class="plain-list">{limits}</ul>
    </div>
  </div>
</section>

<footer>Continual Orchestration Bench · campaign vertical slice · exploratory live run</footer>
</main>
</body>
</html>
"""


def write_campaign_report(
    artifact: Mapping[str, Any],
    output: Path,
    *,
    analysis: Mapping[str, Any] | None = None,
    source_name: str = "campaign result",
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_campaign_report(
            artifact,
            analysis=analysis,
            source_name=source_name,
        ),
        encoding="utf-8",
    )
    return output


__all__ = ["render_campaign_report", "write_campaign_report"]

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone HTML report for one four-family continual smoke replicate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from .continual_analysis import analyze_continual_result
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
        int(episode["stream_episode"]["episode_index"]): episode
        for episode in artifact["arms"][arm.value]["episodes"]
    }


def _trajectory_svg(analysis: Mapping[str, Any]) -> str:
    width = 1120
    height = 350
    left = 54
    right = 22
    top = 36
    bottom = 52
    plot_width = width - left - right
    plot_height = height - top - bottom
    trajectories = {
        Arm.FLAT_STATELESS.value: analysis["arms"][
            Arm.FLAT_STATELESS.value
        ]["trajectory"],
        Arm.FLAT_ICL.value: analysis["arms"][Arm.FLAT_ICL.value][
            "trajectory"
        ],
    }
    all_calls = [
        int(point["tool_calls"])
        for trajectory in trajectories.values()
        for point in trajectory
    ]
    max_calls = max(5, ((max(all_calls) + 4) // 5) * 5)
    count = max(len(trajectory) for trajectory in trajectories.values())

    def x(index: int) -> float:
        return left + (plot_width * index / max(1, count - 1))

    def y(calls: int) -> float:
        return top + plot_height * (1 - calls / max_calls)

    chunks = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Tool calls and strict success by stream episode">'
        )
    ]
    phase_width = plot_width / 5
    for phase in range(5):
        chunks.append(
            f'<rect class="phase phase-{phase % 2}" '
            f'x="{left + phase * phase_width:.1f}" y="{top}" '
            f'width="{phase_width:.1f}" height="{plot_height}"/>'
        )
        chunks.append(
            f'<text class="phase-label" '
            f'x="{left + (phase + 0.5) * phase_width:.1f}" y="20" '
            f'text-anchor="middle">Phase {phase}</text>'
        )
    for tick in range(0, max_calls + 1, 5):
        tick_y = y(tick)
        chunks.append(
            f'<line class="grid" x1="{left}" y1="{tick_y:.1f}" '
            f'x2="{width - right}" y2="{tick_y:.1f}"/>'
        )
        chunks.append(
            f'<text class="axis-label" x="{left - 10}" '
            f'y="{tick_y + 4:.1f}" text-anchor="end">{tick}</text>'
        )
    for boundary in (8, 16, 24, 32):
        boundary_x = x(boundary)
        chunks.append(
            f'<line class="phase-line" x1="{boundary_x:.1f}" y1="{top}" '
            f'x2="{boundary_x:.1f}" y2="{top + plot_height}"/>'
        )
    for index in range(0, count, 2):
        chunks.append(
            f'<text class="axis-label" x="{x(index):.1f}" '
            f'y="{height - 20}" text-anchor="middle">{index}</text>'
        )
    styles = {
        Arm.FLAT_STATELESS.value: "stateless",
        Arm.FLAT_ICL.value: "icl",
    }
    for arm, trajectory in trajectories.items():
        css_class = styles[arm]
        points = " ".join(
            f'{x(int(point["episode_index"])):.1f},'
            f'{y(int(point["tool_calls"])):.1f}'
            for point in trajectory
        )
        chunks.append(
            f'<polyline class="series {css_class}" points="{points}"/>'
        )
        for point in trajectory:
            state = "success" if point["strict_success"] else "failure"
            chunks.append(
                f'<circle class="point {css_class} {state}" '
                f'cx="{x(int(point["episode_index"])):.1f}" '
                f'cy="{y(int(point["tool_calls"])):.1f}" r="4.5">'
                f'<title>Episode {point["episode_index"]}, '
                f'{escape(str(point["family_id"]))}: '
                f'{point["tool_calls"]} calls, '
                f'{"pass" if point["strict_success"] else "fail"}</title>'
                "</circle>"
            )
    chunks.extend(
        [
            f'<text class="axis-title" x="{left}" y="33">Tool calls</text>',
            (
                f'<text class="axis-title" x="{width / 2:.1f}" '
                f'y="{height - 1}" text-anchor="middle">Global episode</text>'
            ),
            "</svg>",
        ]
    )
    return "".join(chunks)


def _success_strip(
    trajectory: Sequence[Mapping[str, Any]],
) -> str:
    cells = []
    for point in trajectory:
        state = "pass" if point["strict_success"] else "fail"
        index = int(point["episode_index"])
        cells.append(
            f'<span class="result-cell {state}" '
            f'title="Episode {index}, {escape(str(point["family_id"]))}: '
            f'{state}, {point["tool_calls"]} calls">{index}</span>'
        )
    return "".join(cells)


def _failure_categories(episode: Mapping[str, Any]) -> str:
    categories = episode.get("feedback", {}).get("failure_categories", [])
    return (
        "None"
        if not categories
        else ", ".join(
            str(category).replace("_", " ") for category in categories
        )
    )


def _outcome(episode: Mapping[str, Any]) -> str:
    state = "pass" if episode["score"]["strict_success"] else "fail"
    label = "PASS" if state == "pass" else "FAIL"
    return (
        f'<span class="status {state}">{label}</span>'
        f'<span class="episode-metric">'
        f'{episode["execution"]["tool_calls"]} calls · '
        f'{episode["execution"]["metrics"]["model_invocations"]} turns · '
        f'{_failure_categories(episode)}</span>'
    )


def _episode_rows(
    artifact: Mapping[str, Any],
    family_names: Mapping[str, str],
) -> str:
    stateless = _episode_map(artifact, Arm.FLAT_STATELESS)
    icl = _episode_map(artifact, Arm.FLAT_ICL)
    rows = []
    for index in sorted(set(stateless) & set(icl)):
        first = stateless[index]
        second = icl[index]
        spec = first["stream_episode"]
        metadata = first["episode"]
        rows.append(
            "<tr>"
            f'<td class="episode-index">{index}</td>'
            f'<td>{spec["phase_index"]}</td>'
            f'<td><strong>{escape(family_names[str(spec["family_id"])])}'
            "</strong>"
            f'<span class="variant">Variant '
            f'{spec["family_variant_index"]} · Policy '
            f'{escape(str(spec["policy_version"]))}</span></td>'
            f'<td class="question">{escape(str(metadata["user_request"]))}</td>'
            f"<td>{_outcome(first)}</td>"
            f"<td>{_outcome(second)}</td>"
            "</tr>"
        )
    return "".join(rows)


def _family_rows(
    analysis: Mapping[str, Any],
    family_names: Mapping[str, str],
) -> str:
    stateless = analysis["arms"][Arm.FLAT_STATELESS.value]["by_family"]
    icl = analysis["arms"][Arm.FLAT_ICL.value]["by_family"]
    paired = analysis["paired"]["by_family"]
    rows = []
    for family_id, display_name in family_names.items():
        stateless_family = stateless[family_id]
        icl_family = icl[family_id]
        immediate = icl_family["shock"]["immediate_episode"]
        immediate_state = (
            "n/a"
            if not immediate["episode_count"]
            else (
                "PASS"
                if immediate["strict_success_rate"] == 1
                else "FAIL"
            )
        )
        rows.append(
            "<tr>"
            f"<td><strong>{escape(display_name)}</strong></td>"
            f'<td>{_percent(stateless_family["overall"]["strict_success_rate"])}'
            f' · {_number(stateless_family["overall"]["mean_tool_calls"])} calls</td>'
            f'<td>{_percent(icl_family["pre_shock"]["strict_success_rate"])}'
            f' · {_number(icl_family["pre_shock"]["mean_tool_calls"])} calls</td>'
            f'<td>{immediate_state} · '
            f'{_number(immediate["mean_tool_calls"])} calls</td>'
            f'<td>{_percent(icl_family["post_shock"]["strict_success_rate"])}'
            f' · {_number(icl_family["post_shock"]["mean_tool_calls"])} calls</td>'
            f'<td>{icl_family["recovery"]["occurrence_lag_after_shock"]}</td>'
            f'<td>{_percent(paired[family_id]["icl_strict_success_gain"], signed=True)}'
            f' · {_number(paired[family_id]["icl_mean_tool_call_delta"], signed=True)} calls</td>'
            "</tr>"
        )
    return "".join(rows)


def render_continual_report(
    artifact: Mapping[str, Any],
    *,
    analysis: Mapping[str, Any] | None = None,
    source_name: str = "four-family result",
) -> str:
    """Render one self-contained four-family smoke report."""
    derived = dict(analysis or analyze_continual_result(artifact))
    stateless = derived["arms"][Arm.FLAT_STATELESS.value]
    icl = derived["arms"][Arm.FLAT_ICL.value]
    paired = derived["paired"]
    history = icl["history"]
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    family_names = {
        str(family["family_id"]): str(family["display_name"])
        for family in artifact["manifest"]["families"]
    }
    episode_count = int(derived["episode_count_per_arm"])
    stateless_rate = stateless["overall"]["strict_success_rate"]
    icl_rate = icl["overall"]["strict_success_rate"]
    limits = "".join(
        f"<li>{escape(str(item))}</li>"
        for item in derived["interpretation_limits"]
    )
    history_statement = (
        "No FIFO eviction occurred."
        if not history["eviction_observed"]
        else (
            f'FIFO evicted {len(history["evicted_episode_ids"])} unique '
            f'episodes across {len(history["evictions"])} updates.'
        )
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Four-Family Continual-Orchestration Smoke Run</title>
<style>
:root {{
  color-scheme: light;
  --ink: #18201c;
  --muted: #5d6761;
  --line: #d8dfda;
  --soft: #f3f6f4;
  --paper: #fff;
  --green: #16784a;
  --green-soft: #e5f4ec;
  --red: #b42318;
  --red-soft: #fdecea;
  --amber: #946200;
  --blue: #1769aa;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: #edf1ee;
  color: var(--ink);
  font: 14px/1.5 ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  letter-spacing: 0;
}}
main {{ max-width: 1240px; margin: 0 auto; background: var(--paper); min-height: 100vh; }}
header {{ padding: 40px 46px 32px; border-bottom: 1px solid var(--line); }}
h1 {{ margin: 0 0 8px; font-size: 30px; line-height: 1.2; letter-spacing: 0; }}
h2 {{ margin: 0 0 17px; font-size: 20px; letter-spacing: 0; }}
p {{ margin: 0; }}
.subtitle {{ max-width: 850px; color: var(--muted); font-size: 16px; }}
.meta {{ margin-top: 15px; color: var(--muted); font-size: 12px; }}
section {{ padding: 30px 46px; border-bottom: 1px solid var(--line); }}
.metrics {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border: 1px solid var(--line); }}
.metric {{ padding: 17px; border-right: 1px solid var(--line); min-height: 100px; }}
.metric:last-child {{ border-right: 0; }}
.metric-label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
.metric-value {{ display: block; margin-top: 6px; font-size: 27px; font-weight: 750; }}
.metric-note {{ display: block; margin-top: 5px; color: var(--muted); font-size: 12px; }}
.chart-wrap {{ border: 1px solid var(--line); padding: 10px 12px 8px; overflow-x: auto; }}
svg {{ width: 100%; min-width: 850px; height: auto; display: block; }}
.phase-0 {{ fill: #f7f9f8; }}
.phase-1 {{ fill: #eef3f0; }}
.phase-label {{ fill: var(--muted); font-size: 11px; font-weight: 700; }}
.grid {{ stroke: #dfe5e1; stroke-width: 1; }}
.phase-line {{ stroke: #9ca8a1; stroke-width: 1; stroke-dasharray: 4 4; }}
.axis-label {{ fill: var(--muted); font-size: 10px; }}
.axis-title {{ fill: var(--ink); font-size: 11px; font-weight: 700; }}
.series {{ fill: none; stroke-width: 2.3; }}
.series.stateless {{ stroke: #68746d; }}
.series.icl {{ stroke: var(--green); }}
.point {{ stroke-width: 2.2; }}
.point.stateless.success {{ fill: #68746d; stroke: #68746d; }}
.point.icl.success {{ fill: var(--green); stroke: var(--green); }}
.point.failure {{ fill: white; stroke: var(--red); }}
.legend {{ display: flex; gap: 18px; margin-top: 10px; color: var(--muted); font-size: 12px; }}
.legend span::before {{ content: ""; display: inline-block; width: 18px; height: 3px; margin-right: 7px; vertical-align: middle; background: #68746d; }}
.legend .icl::before {{ background: var(--green); }}
.strips {{ display: grid; grid-template-columns: 120px 1fr; gap: 8px 12px; margin-top: 20px; align-items: center; }}
.strip-label {{ color: var(--muted); font-size: 12px; }}
.strip {{ display: grid; grid-template-columns: repeat(40, minmax(18px, 1fr)); gap: 2px; }}
.result-cell {{ min-width: 18px; height: 26px; display: grid; place-items: center; border: 1px solid; font-size: 9px; font-weight: 700; }}
.result-cell.pass {{ color: #0d5b36; background: var(--green-soft); border-color: #9acfb2; }}
.result-cell.fail {{ color: var(--red); background: var(--red-soft); border-color: #edaaa5; }}
.table-scroll {{ overflow-x: auto; border: 1px solid var(--line); }}
table {{ width: 100%; border-collapse: collapse; min-width: 1040px; }}
th {{ padding: 10px 11px; background: var(--soft); color: var(--muted); text-align: left; font-size: 10px; text-transform: uppercase; border-bottom: 1px solid var(--line); }}
td {{ padding: 12px 11px; border-bottom: 1px solid var(--line); vertical-align: top; }}
tbody tr:last-child td {{ border-bottom: 0; }}
.episode-index {{ font-size: 16px; font-weight: 750; }}
.variant, .episode-metric {{ display: block; margin-top: 4px; color: var(--muted); font-size: 11px; }}
.question {{ min-width: 320px; max-width: 470px; color: var(--muted); }}
.status {{ display: inline-block; min-width: 42px; padding: 2px 5px; text-align: center; font-size: 10px; font-weight: 800; }}
.status.pass {{ color: #0d5b36; background: var(--green-soft); }}
.status.fail {{ color: var(--red); background: var(--red-soft); }}
.history {{ border-left: 3px solid var(--blue); padding: 12px 15px; background: #f1f6fa; }}
.history strong {{ display: block; margin-bottom: 4px; }}
.caveats {{ background: #f8faf8; }}
.caveats ul {{ margin: 0; padding-left: 18px; color: var(--muted); }}
.caveats li {{ margin: 5px 0; }}
footer {{ padding: 22px 46px 32px; color: var(--muted); font-size: 12px; }}
@media (max-width: 820px) {{
  header, section, footer {{ padding-left: 21px; padding-right: 21px; }}
  .metrics {{ grid-template-columns: 1fr 1fr; }}
  .metric:nth-child(2) {{ border-right: 0; }}
  .metric:nth-child(-n+2) {{ border-bottom: 1px solid var(--line); }}
  .strips {{ grid-template-columns: 1fr; }}
  .strip {{ overflow-x: auto; grid-template-columns: repeat(40, 25px); }}
}}
</style>
</head>
<body>
<main>
<header>
  <h1>Four-family continual-orchestration smoke run</h1>
  <p class="subtitle">One paired 40-episode stream across campaign, meeting,
  finance, and support workflows, with cumulative world-state policy shocks
  and a fixed catalog of 130 tools across 8 MCPs.</p>
  <p class="meta">Replicate {derived["replicate_id"]} · Source:
  {escape(source_name)} · Generated {generated}</p>
</header>
<section>
  <h2>Observed result</h2>
  <div class="metrics">
    <div class="metric"><span class="metric-label">Stateless success</span><span class="metric-value">{_percent(stateless_rate)}</span><span class="metric-note">{round(stateless_rate * episode_count)}/{episode_count} episodes</span></div>
    <div class="metric"><span class="metric-label">FIFO-ICL success</span><span class="metric-value">{_percent(icl_rate)}</span><span class="metric-note">{round(icl_rate * episode_count)}/{episode_count} episodes</span></div>
    <div class="metric"><span class="metric-label">Paired ICL gain</span><span class="metric-value">{_percent(paired["icl_strict_success_gain"], signed=True)}</span><span class="metric-note">percentage-point difference</span></div>
    <div class="metric"><span class="metric-label">Tool-call difference</span><span class="metric-value">{_number(paired["icl_mean_tool_call_delta"], signed=True)}</span><span class="metric-note">ICL minus stateless per episode</span></div>
  </div>
</section>
<section>
  <h2>Trajectory</h2>
  <div class="chart-wrap">
    {_trajectory_svg(derived)}
    <div class="legend"><span>Flat stateless</span><span class="icl">Flat FIFO-ICL</span></div>
  </div>
  <div class="strips">
    <span class="strip-label">Flat stateless</span>
    <div class="strip">{_success_strip(stateless["trajectory"])}</div>
    <span class="strip-label">Flat FIFO-ICL</span>
    <div class="strip">{_success_strip(icl["trajectory"])}</div>
  </div>
</section>
<section>
  <h2>Family-level learning and shocks</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Family</th><th>Stateless overall</th><th>ICL pre-shock</th><th>ICL first shock</th><th>ICL post-shock</th><th>Recovery occurrence</th><th>Paired ICL delta</th></tr></thead>
      <tbody>{_family_rows(derived, family_names)}</tbody>
    </table>
  </div>
</section>
<section>
  <h2>FIFO state</h2>
  <div class="history">
    <strong>{escape(history_statement)}</strong>
    Final occupancy was {_percent(history["final_occupancy_rate"])} with
    {len(history["final_retained_episode_ids"])} retained episodes.
    Evicted IDs: {escape(str(history["evicted_episode_ids"]))}.
  </div>
</section>
<section>
  <h2>All episodes and questions</h2>
  <div class="table-scroll">
    <table>
      <thead><tr><th>Episode</th><th>Phase</th><th>Family</th><th>Question</th><th>Flat stateless</th><th>Flat FIFO-ICL</th></tr></thead>
      <tbody>{_episode_rows(artifact, family_names)}</tbody>
    </table>
  </div>
</section>
<section class="caveats">
  <h2>Interpretation limits</h2>
  <ul>{limits}</ul>
</section>
<footer>Continual Orchestration Bench · four-family smoke experiment</footer>
</main>
</body>
</html>
"""


def write_continual_report(
    artifact: Mapping[str, Any],
    output: Path,
    *,
    analysis: Mapping[str, Any] | None = None,
    source_name: str = "four-family result",
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_continual_report(
            artifact,
            analysis=analysis,
            source_name=source_name,
        ),
        encoding="utf-8",
    )
    return output


__all__ = ["render_continual_report", "write_continual_report"]

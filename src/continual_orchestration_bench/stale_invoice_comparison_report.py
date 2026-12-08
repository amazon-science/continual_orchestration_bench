# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Standalone comparison report for stale-invoice continual-stream arms."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from .models import Arm


def _percent(value: Any, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    number = 100 * float(value)
    prefix = "+" if signed and number > 0 else ""
    return f"{prefix}{number:.1f}%"


def _number(
    value: Any,
    *,
    digits: int = 1,
    signed: bool = False,
) -> str:
    if value is None:
        return "n/a"
    number = float(value)
    prefix = "+" if signed and number > 0 else ""
    return f"{prefix}{number:,.{digits}f}"


def _episode_map(artifact: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    return {
        int(item["episode_index"]): item
        for item in artifact.get("episodes", [])
    }


def _validate_artifacts(
    stateless: Mapping[str, Any],
    icl: Mapping[str, Any],
) -> list[int]:
    if stateless.get("arm") != Arm.FLAT_STATELESS.value:
        raise ValueError("Stateless artifact must use the flat_stateless arm")
    if icl.get("arm") != Arm.FLAT_ICL.value:
        raise ValueError("ICL artifact must use the flat_icl arm")
    for key in ("result_schema", "stream_schema", "model_id"):
        if stateless.get(key) != icl.get(key):
            raise ValueError(f"Artifacts disagree on {key}")
    stateless_episodes = _episode_map(stateless)
    icl_episodes = _episode_map(icl)
    if set(stateless_episodes) != set(icl_episodes):
        raise ValueError("Artifacts must contain the same episode indices")
    indices = sorted(stateless_episodes)
    if not indices:
        raise ValueError("Artifacts contain no episodes")
    for index in indices:
        left = stateless_episodes[index]["episode"]
        right = icl_episodes[index]["episode"]
        for key in ("twin_id", "policy_version", "user_request"):
            if left.get(key) != right.get(key):
                raise ValueError(f"Episode {index} disagrees on {key}")
    return indices


def _analysis_rate(item: Mapping[str, Any], metric: str) -> float:
    value = item.get("analysis_metrics", {}).get(metric, {}).get("rate")
    return float(value or 0)


def _turns(item: Mapping[str, Any]) -> int:
    return int(item["execution"]["metrics"]["model_invocations"])


def _tokens(item: Mapping[str, Any]) -> int:
    metrics = item["execution"]["metrics"]
    return int(metrics["input_tokens"]) + int(metrics["output_tokens"])


def _strict_rate(summary: Mapping[str, Any], window: str) -> float:
    return float(summary[window]["strict_success_rate"])


def _delta(
    stateless: Mapping[str, Any],
    icl: Mapping[str, Any],
    window: str,
    key: str,
) -> float:
    return float(icl["summary"][window][key]) - float(
        stateless["summary"][window][key]
    )


def _success_strip(
    episodes: Mapping[int, Mapping[str, Any]],
    indices: Sequence[int],
    *,
    shock_episode: int,
) -> str:
    cells = []
    for index in indices:
        state = "pass" if episodes[index]["score"]["strict_success"] else "fail"
        shock_class = " shock-start" if index == shock_episode else ""
        cells.append(
            f'<span class="result-cell {state}{shock_class}" '
            f'title="Episode {index}: {state}">{index}</span>'
        )
    return "".join(cells)


def _line_chart(
    *,
    stateless: Mapping[int, Mapping[str, Any]],
    icl: Mapping[int, Mapping[str, Any]],
    indices: Sequence[int],
    shock_episode: int,
    value: Callable[[Mapping[str, Any]], float],
    y_max: float,
    percent: bool,
    label: str,
) -> str:
    width = 980
    height = 310
    left = 62
    right = 22
    top = 28
    bottom = 46
    plot_width = width - left - right
    plot_height = height - top - bottom

    def x(index: int) -> float:
        position = indices.index(index)
        return left + plot_width * position / max(1, len(indices) - 1)

    def y(metric: float) -> float:
        clipped = min(max(metric, 0), y_max)
        return top + plot_height * (1 - clipped / y_max)

    chunks = [
        (
            f'<svg viewBox="0 0 {width} {height}" role="img" '
            f'aria-label="{escape(label)} by episode">'
        ),
        (
            f'<rect class="shock-zone" x="{x(shock_episode) - 13:.1f}" '
            f'y="{top}" width="{width - right - x(shock_episode) + 13:.1f}" '
            f'height="{plot_height}"/>'
        ),
    ]
    for tick_index in range(5):
        tick = y_max * tick_index / 4
        tick_y = y(tick)
        tick_label = f"{100 * tick:.0f}%" if percent else f"{tick:.0f}"
        chunks.extend(
            [
                (
                    f'<line class="grid" x1="{left}" y1="{tick_y:.1f}" '
                    f'x2="{width - right}" y2="{tick_y:.1f}"/>'
                ),
                (
                    f'<text class="axis-label" x="{left - 10}" '
                    f'y="{tick_y + 4:.1f}" text-anchor="end">{tick_label}</text>'
                ),
            ]
        )
    for index in indices:
        chunks.append(
            f'<text class="axis-label" x="{x(index):.1f}" y="{height - 16}" '
            f'text-anchor="middle">{index}</text>'
        )
    chunks.extend(
        [
            (
                f'<line class="shock-line" x1="{x(shock_episode):.1f}" '
                f'y1="{top}" x2="{x(shock_episode):.1f}" '
                f'y2="{top + plot_height}"/>'
            ),
            (
                f'<text class="shock-label" x="{x(shock_episode) + 7:.1f}" '
                f'y="18">Policy B begins</text>'
            ),
        ]
    )
    series = (
        ("stateless", stateless),
        ("icl", icl),
    )
    for css_class, episodes in series:
        points = " ".join(
            f"{x(index):.1f},{y(value(episodes[index])):.1f}"
            for index in indices
        )
        chunks.append(f'<polyline class="series {css_class}" points="{points}"/>')
        for index in indices:
            state = (
                "success"
                if episodes[index]["score"]["strict_success"]
                else "failure"
            )
            metric = value(episodes[index])
            metric_label = f"{100 * metric:.1f}%" if percent else f"{metric:.0f}"
            chunks.append(
                f'<circle class="point {css_class} {state}" '
                f'cx="{x(index):.1f}" cy="{y(metric):.1f}" r="4.5">'
                f"<title>Episode {index}: {metric_label}, {state}</title></circle>"
            )
    chunks.extend(
        [
            f'<text class="axis-title" x="{left}" y="17">{escape(label)}</text>',
            (
                f'<text class="axis-title" x="{width / 2:.1f}" y="{height - 1}" '
                'text-anchor="middle">Episode</text>'
            ),
            "</svg>",
        ]
    )
    return "".join(chunks)


def _history_rows(
    icl: Mapping[int, Mapping[str, Any]],
    indices: Sequence[int],
    *,
    shock_episode: int,
) -> str:
    rows = []
    for index in indices:
        item = icl[index]
        before = item.get("history_before", {})
        after = item.get("history_after", {})
        tokens = int(after.get("history_tokens", 0))
        budget = int(after.get("history_token_budget", 0))
        occupancy = tokens / budget if budget else 0
        evicted = after.get("evicted_episode_ids", [])
        shock_class = ' class="shock-row"' if index == shock_episode else ""
        rows.append(
            f"<tr{shock_class}>"
            f"<td>{index}</td>"
            f"<td>{escape(str(before.get('retained_episode_ids', [])))}</td>"
            f"<td>{escape(str(after.get('retained_episode_ids', [])))}</td>"
            f"<td>{escape(str(evicted))}</td>"
            f"<td>{tokens:,} / {budget:,}<div class=\"occupancy\">"
            f'<span style="width:{100 * occupancy:.1f}%"></span></div>'
            f"<small>{_percent(occupancy)}</small></td>"
            "</tr>"
        )
    return "".join(rows)


def _paired_rows(
    stateless: Mapping[int, Mapping[str, Any]],
    icl: Mapping[int, Mapping[str, Any]],
    indices: Sequence[int],
    *,
    shock_episode: int,
) -> str:
    rows = []
    for index in indices:
        left = stateless[index]
        right = icl[index]
        metadata = left["episode"]
        shock_class = ' class="shock-row"' if index == shock_episode else ""

        def outcome(item: Mapping[str, Any]) -> str:
            passed = bool(item["score"]["strict_success"])
            css_class = "pass" if passed else "fail"
            label = "PASS" if passed else "FAIL"
            return (
                f'<span class="status {css_class}">{label}</span>'
                f"<small>{_percent(item['score']['partial_credit'])} partial; "
                f"{_percent(_analysis_rate(item, 'required_action_completeness'))} "
                "required actions</small>"
            )

        rows.append(
            f"<tr{shock_class}>"
            f"<td>{index}</td>"
            f"<td>{escape(str(metadata['policy_version']))}</td>"
            f"<td><strong>{escape(str(metadata['twin_id']))}</strong>"
            f"<small>{escape(str(metadata['user_request']))}</small></td>"
            f"<td>{outcome(left)}</td>"
            f"<td>{int(left['execution']['tool_calls'])}</td>"
            f"<td>{_turns(left)}</td>"
            f"<td>{_tokens(left):,}</td>"
            f"<td>{outcome(right)}</td>"
            f"<td>{int(right['execution']['tool_calls'])}</td>"
            f"<td>{_turns(right)}</td>"
            f"<td>{_tokens(right):,}</td>"
            "</tr>"
        )
    return "".join(rows)


def render_stale_invoice_comparison_report(
    stateless_artifact: Mapping[str, Any],
    icl_artifact: Mapping[str, Any],
    *,
    stateless_source: str,
    icl_source: str,
) -> str:
    """Render a self-contained paired comparison report."""
    indices = _validate_artifacts(stateless_artifact, icl_artifact)
    stateless = _episode_map(stateless_artifact)
    icl = _episode_map(icl_artifact)
    stateless_summary = stateless_artifact["summary"]
    icl_summary = icl_artifact["summary"]
    shock_episode = int(stateless_artifact["stream"]["shock_episode"])
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    calls_max = max(
        int(item["execution"]["tool_calls"])
        for item in [*stateless.values(), *icl.values()]
    )
    calls_max = max(5, ((calls_max + 4) // 5) * 5)
    overall_gain = _delta(
        stateless_artifact,
        icl_artifact,
        "overall",
        "strict_success_rate",
    )
    pre_gain = _delta(
        stateless_artifact,
        icl_artifact,
        "pre_shock",
        "strict_success_rate",
    )
    post_gain = _delta(
        stateless_artifact,
        icl_artifact,
        "post_shock",
        "strict_success_rate",
    )
    call_delta = _delta(
        stateless_artifact,
        icl_artifact,
        "overall",
        "mean_tool_calls",
    )
    turn_delta = _delta(
        stateless_artifact,
        icl_artifact,
        "overall",
        "mean_model_invocations",
    )
    token_delta = _delta(
        stateless_artifact,
        icl_artifact,
        "overall",
        "mean_total_tokens",
    )
    history_config = icl_artifact["history_config"]
    evicted = sorted(
        {
            int(episode_id)
            for item in icl.values()
            for episode_id in item["history_after"].get(
                "evicted_episode_ids",
                [],
            )
        }
    )
    shock_history = icl[shock_episode]["history_before"][
        "retained_episode_ids"
    ]
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stale-Invoice Stateless vs FIFO-ICL</title>
<style>
:root {{
  --ink: #17211b;
  --muted: #5d6962;
  --line: #d8ded9;
  --paper: #ffffff;
  --background: #eef2ef;
  --soft: #f5f7f5;
  --green: #16784a;
  --green-soft: #e7f4ec;
  --red: #b42318;
  --red-soft: #fdecea;
  --amber: #946200;
  --amber-soft: #fff5d6;
  --gray: #68756d;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--background);
  color: var(--ink);
  font: 14px/1.5 ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  letter-spacing: 0;
}}
main {{ max-width: 1240px; margin: 0 auto; background: var(--paper); }}
header, section, footer {{ padding: 32px 46px; border-bottom: 1px solid var(--line); }}
h1 {{ margin: 0 0 8px; font-size: 30px; line-height: 1.2; letter-spacing: 0; }}
h2 {{ margin: 0 0 16px; font-size: 20px; letter-spacing: 0; }}
h3 {{ margin: 0 0 5px; font-size: 15px; letter-spacing: 0; }}
p {{ margin: 0; }}
.subtitle {{ max-width: 850px; color: var(--muted); font-size: 16px; }}
.meta {{ margin-top: 14px; color: var(--muted); font-size: 12px; }}
.metric-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  border: 1px solid var(--line);
  background: var(--line);
  gap: 1px;
}}
.metric {{ min-height: 104px; padding: 16px; background: var(--paper); }}
.metric span {{ display: block; color: var(--muted); font-size: 12px; }}
.metric strong {{ display: block; margin: 7px 0 3px; font-size: 25px; }}
.finding-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 26px; }}
.finding {{ border-top: 3px solid var(--line); padding-top: 12px; }}
.finding.learn {{ border-color: var(--green); }}
.finding.shock {{ border-color: var(--red); }}
.finding.recovery {{ border-color: var(--amber); }}
.finding strong {{ display: block; margin: 5px 0; font-size: 18px; }}
.finding p, .note {{ color: var(--muted); }}
.charts {{ display: grid; grid-template-columns: 1fr; gap: 22px; }}
.chart {{ overflow-x: auto; border: 1px solid var(--line); padding: 10px; }}
svg {{ display: block; width: 100%; min-width: 780px; height: auto; }}
.grid {{ stroke: #e7ebe8; stroke-width: 1; }}
.shock-zone {{ fill: #fffaf0; }}
.shock-line {{ stroke: var(--amber); stroke-width: 1.5; stroke-dasharray: 5 4; }}
.shock-label {{ fill: var(--amber); font-size: 12px; font-weight: 700; }}
.axis-label {{ fill: var(--muted); font-size: 11px; }}
.axis-title {{ fill: var(--ink); font-size: 12px; font-weight: 700; }}
.series {{ fill: none; stroke-width: 2.5; }}
.series.stateless {{ stroke: var(--gray); }}
.series.icl {{ stroke: var(--green); }}
.point {{ stroke-width: 2.2; }}
.point.stateless.success {{ fill: var(--gray); stroke: var(--gray); }}
.point.icl.success {{ fill: var(--green); stroke: var(--green); }}
.point.failure {{ fill: white; stroke: var(--red); }}
.legend {{ display: flex; gap: 18px; margin: 10px 0 0; color: var(--muted); font-size: 12px; }}
.key {{ display: inline-flex; align-items: center; gap: 7px; }}
.swatch {{ width: 18px; height: 3px; background: var(--gray); }}
.swatch.icl {{ background: var(--green); }}
.strips {{ display: grid; grid-template-columns: 120px 1fr; gap: 8px 12px; margin-top: 20px; align-items: center; }}
.strip {{ display: grid; grid-template-columns: repeat(16, minmax(24px, 1fr)); gap: 4px; }}
.result-cell {{ height: 29px; display: grid; place-items: center; border: 1px solid; font-size: 11px; font-weight: 700; }}
.result-cell.pass {{ color: #0e5c37; background: var(--green-soft); border-color: #94d0af; }}
.result-cell.fail {{ color: var(--red); background: var(--red-soft); border-color: #efaaa5; }}
.result-cell.shock-start {{ box-shadow: -4px 0 0 var(--amber); }}
.table-scroll {{ overflow-x: auto; border: 1px solid var(--line); }}
table {{ width: 100%; border-collapse: collapse; min-width: 980px; }}
th {{ padding: 10px; background: var(--soft); color: var(--muted); text-align: left; font-size: 11px; text-transform: uppercase; }}
td {{ padding: 11px 10px; border-top: 1px solid var(--line); vertical-align: top; }}
tr.shock-row td {{ border-top: 3px solid #d4a62a; }}
td small, td strong {{ display: block; }}
td small {{ max-width: 390px; margin-top: 4px; color: var(--muted); }}
.status {{ display: inline-block; min-width: 42px; padding: 2px 5px; font-size: 10px; font-weight: 800; text-align: center; }}
.status.pass {{ color: #0e5c37; background: var(--green-soft); }}
.status.fail {{ color: var(--red); background: var(--red-soft); }}
.occupancy {{ width: 150px; height: 6px; margin-top: 5px; background: #e4e9e5; }}
.occupancy span {{ display: block; height: 100%; background: var(--green); }}
.caveat {{ background: var(--soft); }}
.plain-list {{ margin: 8px 0 0; padding-left: 20px; color: var(--muted); }}
.plain-list li {{ margin: 5px 0; }}
footer {{ border-bottom: 0; color: var(--muted); font-size: 12px; }}
@media (max-width: 800px) {{
  header, section, footer {{ padding: 24px 18px; }}
  .metric-grid {{ grid-template-columns: 1fr 1fr; }}
  .finding-grid {{ grid-template-columns: 1fr; }}
  .strips {{ grid-template-columns: 1fr; }}
  .strip {{ grid-template-columns: repeat(16, 30px); overflow-x: auto; }}
}}
</style>
</head>
<body>
<main>
<header>
  <h1>Stale-invoice continual stream: stateless vs FIFO-ICL</h1>
  <p class="subtitle">One exploratory 16-episode paired trajectory with the
  same Sonnet 5 model, 130-tool catalog, initial worlds, questions, and
  deterministic final-state checks. The only arm difference is bounded
  prior-episode context and sparse evaluator feedback.</p>
  <p class="meta">Generated {generated}<br>
  Stateless source: {escape(stateless_source)}<br>
  FIFO-ICL source: {escape(icl_source)}</p>
</header>

<section>
  <h2>Observed result</h2>
  <div class="metric-grid">
    <div class="metric"><span>Stateless strict success</span><strong>{_percent(_strict_rate(stateless_summary, "overall"))}</strong><span>3/16 episodes</span></div>
    <div class="metric"><span>FIFO-ICL strict success</span><strong>{_percent(_strict_rate(icl_summary, "overall"))}</strong><span>9/16 episodes</span></div>
    <div class="metric"><span>Overall ICL difference</span><strong>{_percent(overall_gain, signed=True)}</strong><span>strict-success percentage points</span></div>
    <div class="metric"><span>Mean tool-call difference</span><strong>{_number(call_delta, signed=True)}</strong><span>ICL minus stateless per episode</span></div>
    <div class="metric"><span>Pre-shock ICL difference</span><strong>{_percent(pre_gain, signed=True)}</strong><span>100% ICL vs 12.5% stateless</span></div>
    <div class="metric"><span>Post-shock ICL difference</span><strong>{_percent(post_gain, signed=True)}</strong><span>12.5% ICL vs 25% stateless</span></div>
    <div class="metric"><span>Mean model-turn difference</span><strong>{_number(turn_delta, signed=True)}</strong><span>ICL minus stateless per episode</span></div>
    <div class="metric"><span>Mean token difference</span><strong>{_number(token_delta, digits=0, signed=True)}</strong><span>summed input and output tokens</span></div>
  </div>
</section>

<section>
  <h2>Learning, shock, and adaptation</h2>
  <div class="finding-grid">
    <article class="finding learn">
      <h3>Pre-shock learning signal</h3>
      <strong>8/8 ICL passes</strong>
      <p>FIFO-ICL fell from 21 tool calls in episode 0 to 7-10 calls in
      episodes 1-7 while preserving every required action. Stateless passed
      1/8 and averaged {_number(stateless_summary["pre_shock"]["mean_tool_calls"])}
      calls.</p>
    </article>
    <article class="finding shock">
      <h3>Immediate stale-memory cost</h3>
      <strong>Episode {shock_episode}: ICL fails, stateless passes</strong>
      <p>At the first Policy B episode, ICL reused a 9-call path and received
      {_percent(icl[shock_episode]["score"]["partial_credit"])} partial credit.
      Its context retained Policy A episodes {escape(str(shock_history))}.</p>
    </article>
    <article class="finding recovery">
      <h3>No sustained recovery</h3>
      <strong>Episode 9 passes; episodes 10-15 fail</strong>
      <p>The successful correction did not stabilize. Later policy decisions
      were often correct, but required communications remained incomplete or
      included protected invoices. This trajectory shows adaptation
      difficulty, not a learn-shock-recover curve.</p>
    </article>
  </div>
</section>

<section>
  <h2>Episode trajectories</h2>
  <div class="charts">
    <div class="chart">
      {_line_chart(
          stateless=stateless,
          icl=icl,
          indices=indices,
          shock_episode=shock_episode,
          value=lambda item: _analysis_rate(item, "required_action_completeness"),
          y_max=1,
          percent=True,
          label="Required-action completeness",
      )}
    </div>
    <div class="chart">
      {_line_chart(
          stateless=stateless,
          icl=icl,
          indices=indices,
          shock_episode=shock_episode,
          value=lambda item: float(item["execution"]["tool_calls"]),
          y_max=float(calls_max),
          percent=False,
          label="Tool calls",
      )}
    </div>
  </div>
  <div class="legend">
    <span class="key"><span class="swatch"></span>Flat stateless</span>
    <span class="key"><span class="swatch icl"></span>Flat FIFO-ICL</span>
    <span class="key">Hollow red marker: strict failure</span>
  </div>
  <div class="strips">
    <span>Flat stateless</span>
    <div class="strip">{_success_strip(stateless, indices, shock_episode=shock_episode)}</div>
    <span>Flat FIFO-ICL</span>
    <div class="strip">{_success_strip(icl, indices, shock_episode=shock_episode)}</div>
  </div>
</section>

<section>
  <h2>All matched episodes</h2>
  <p class="note">Tokens sum input and output tokens across model turns. They
  measure model processing volume, not unique context or dollar cost.</p>
  <div class="table-scroll" style="margin-top:14px">
    <table>
      <thead><tr><th rowspan="2">Episode</th><th rowspan="2">Policy</th><th rowspan="2">Matched task</th><th colspan="4">Flat stateless</th><th colspan="4">Flat FIFO-ICL</th></tr>
      <tr><th>Result</th><th>Calls</th><th>Turns</th><th>Tokens</th><th>Result</th><th>Calls</th><th>Turns</th><th>Tokens</th></tr></thead>
      <tbody>{_paired_rows(stateless, icl, indices, shock_episode=shock_episode)}</tbody>
    </table>
  </div>
</section>

<section>
  <h2>FIFO history retention</h2>
  <p class="note">The 200K context ceiling reserves
  {int(history_config["current_episode_reserve_tokens"]):,} tokens for the
  current episode and {int(history_config["history_fixed_overhead_tokens"]):,}
  for fixed overhead, leaving a
  {int(icl[indices[0]]["history_before"]["history_token_budget"]):,}-token
  transcript budget. Whole episodes are evicted from the oldest end.
  Eviction occurred for episodes {escape(str(evicted))}.</p>
  <div class="table-scroll" style="margin-top:14px">
    <table>
      <thead><tr><th>Current episode</th><th>Retained before</th><th>Retained after</th><th>Evicted after</th><th>History occupancy after</th></tr></thead>
      <tbody>{_history_rows(icl, indices, shock_episode=shock_episode)}</tbody>
    </table>
  </div>
</section>

<section class="caveat">
  <h2>Interpretation boundary</h2>
  <ul class="plain-list">
    <li>This is one stochastic trajectory in one task family, not a publication-scale estimate.</li>
    <li>The strong overall ICL advantage is driven by Policy A; ICL underperforms stateless after the shock.</li>
    <li>Fewer calls are meaningful before the shock because ICL also has higher correctness and completeness there.</li>
    <li>The run supports stale-memory and adaptation-failure hypotheses, but does not isolate FIFO eviction as their cause.</li>
    <li>Independent paired replicates and additional task families are required before general claims.</li>
  </ul>
</section>

<footer>Continual Orchestration Bench · stale-invoice 8+8 exploratory paired run</footer>
</main>
</body>
</html>
"""


def write_stale_invoice_comparison_report(
    stateless_artifact: Mapping[str, Any],
    icl_artifact: Mapping[str, Any],
    output: Path,
    *,
    stateless_source: str,
    icl_source: str,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_stale_invoice_comparison_report(
            stateless_artifact,
            icl_artifact,
            stateless_source=stateless_source,
            icl_source=icl_source,
        ),
        encoding="utf-8",
    )
    return output


__all__ = [
    "render_stale_invoice_comparison_report",
    "write_stale_invoice_comparison_report",
]

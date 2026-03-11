from __future__ import annotations

import json
from pathlib import Path

from takediff.models import AlignmentPoint, Segment


COLORS = {
    "same": "#2e8b57",
    "uncertain": "#d4a017",
    "changed": "#c0392b",
}


def write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_outputs(
    out_dir: Path,
    summary: dict,
    segments: list[Segment],
    alignment_points: list[AlignmentPoint],
    evaluation: dict | None,
    diagnostics: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "segments.json", [segment.to_dict() for segment in segments])
    write_json(out_dir / "alignment_path.json", [point.to_dict() for point in alignment_points])
    write_json(out_dir / "diagnostics.json", diagnostics)
    if evaluation is not None:
        write_json(out_dir / "evaluation.json", evaluation)
    (out_dir / "report.html").write_text(
        build_html(summary, segments, evaluation, diagnostics),
        encoding="utf-8",
    )


def build_html(summary: dict, segments: list[Segment], evaluation: dict | None, diagnostics: dict) -> str:
    total_duration = max((segment.new_end for segment in segments), default=1.0)
    timeline = []
    table_rows = []
    for segment in segments:
        width = ((segment.new_end - segment.new_start) / total_duration) * 100.0
        timeline.append(
            f'<div class="bar {segment.label}" style="width:{width:.4f}%;" title="{segment.label} {segment.new_start:.1f}-{segment.new_end:.1f}s"></div>'
        )
        if segment.label != "same":
            table_rows.append(
                "<tr>"
                f"<td>{format_seconds(segment.new_start)}</td>"
                f"<td>{format_seconds(segment.new_end)}</td>"
                f"<td>{segment.label}</td>"
                f"<td>{segment.score:.3f}</td>"
                f"<td>{', '.join(segment.reason)}</td>"
                "</tr>"
            )
    evaluation_html = ""
    if evaluation is not None:
        items = "".join(
            f"<li>{format_seconds(item['old_start'])}-{format_seconds(item['old_end'])} -> "
            f"{format_seconds(item['projected_new_start'])}-{format_seconds(item['projected_new_end'])}: "
            f"{'matched' if item['matched'] else 'missed'}</li>"
            for item in evaluation["required_changed_intervals"]
        )
        evaluation_html = f"<section><h2>Evaluation</h2><ul>{items}</ul></section>"
    diagnostics_summary = diagnostics["summary"]
    suspicious_rows = "".join(
        "<tr>"
        f"<td>{format_seconds(item['new_start'])}</td>"
        f"<td>{format_seconds(item['new_end'])}</td>"
        f"<td>{item['max_score']:.3f}</td>"
        f"<td>{item['max_instability']:.3f}</td>"
        f"<td>{item['mean_offset_sec']:.2f}s</td>"
        f"<td>{item['max_abs_offset_delta_sec']:.2f}s</td>"
        "</tr>"
        for item in diagnostics["suspicious_regions"]
    )
    alignment_svg = build_alignment_svg(diagnostics["alignment_curve"])
    score_svg = build_trace_svg(
        diagnostics["decision_trace"],
        key="score",
        color="#c0392b",
        y_max=1.0,
    )
    instability_svg = build_trace_svg(
        diagnostics["decision_trace"],
        key="instability",
        color="#d4a017",
        y_max=max(1.0, diagnostics_summary["max_instability"]),
    )
    offset_svg = build_trace_svg(
        diagnostics["decision_trace"],
        key="offset_sec",
        color="#1f618d",
        y_max=max(1.0, diagnostics_summary["max_abs_offset_sec"]),
        symmetric=True,
    )
    offset_delta_svg = build_trace_svg(
        diagnostics["decision_trace"],
        key="offset_delta_sec",
        color="#7d3c98",
        y_max=max(1.0, diagnostics_summary["max_abs_offset_delta_sec"]),
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>takediff report</title>
  <style>
    :root {{
      --same: {COLORS['same']};
      --uncertain: {COLORS['uncertain']};
      --changed: {COLORS['changed']};
      --ink: #182028;
      --paper: #f6f2e8;
      --panel: #fffdf7;
    }}
    body {{ font-family: Georgia, serif; margin: 24px; background: linear-gradient(180deg, #efe6d0, #f9f7f2); color: var(--ink); }}
    .timeline {{ display: flex; height: 48px; border: 1px solid #c9bea7; overflow: hidden; background: var(--panel); }}
    .bar.same {{ background: var(--same); }}
    .bar.uncertain {{ background: var(--uncertain); }}
    .bar.changed {{ background: var(--changed); }}
    .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 16px 0 24px; }}
    .card {{ background: rgba(255,255,255,0.75); padding: 12px; border: 1px solid #d8ccb4; }}
    table {{ width: 100%; border-collapse: collapse; background: rgba(255,255,255,0.8); }}
    th, td {{ border-bottom: 1px solid #ddd2bc; padding: 8px; text-align: left; }}
    .chart {{ background: rgba(255,255,255,0.8); border: 1px solid #d8ccb4; padding: 8px; margin: 12px 0 20px; }}
    .chart svg {{ width: 100%; height: auto; display: block; }}
  </style>
</head>
<body>
  <h1>takediff report</h1>
  <div class="timeline">{''.join(timeline)}</div>
  <section class="summary">
    <div class="card"><strong>Old duration</strong><br>{summary['old_duration_sec']:.2f}s</div>
    <div class="card"><strong>New duration</strong><br>{summary['new_duration_sec']:.2f}s</div>
    <div class="card"><strong>Same ratio</strong><br>{summary['same_ratio']:.3f}</div>
    <div class="card"><strong>Changed ratio</strong><br>{summary['changed_ratio']:.3f}</div>
    <div class="card"><strong>Uncertain ratio</strong><br>{summary['uncertain_ratio']:.3f}</div>
    <div class="card"><strong>Max abs offset</strong><br>{diagnostics_summary['max_abs_offset_sec']:.2f}s</div>
    <div class="card"><strong>Max offset delta</strong><br>{diagnostics_summary['max_abs_offset_delta_sec']:.2f}s</div>
    <div class="card"><strong>P95 instability</strong><br>{diagnostics_summary['p95_instability']:.3f}</div>
  </section>
  {evaluation_html}
  <section>
    <h2>Diagnostics</h2>
    <div class="chart"><h3>Alignment curve</h3>{alignment_svg}</div>
    <div class="chart"><h3>Distance score over new timeline</h3>{score_svg}</div>
    <div class="chart"><h3>Alignment instability over new timeline</h3>{instability_svg}</div>
    <div class="chart"><h3>Old-new offset over new timeline</h3>{offset_svg}</div>
    <div class="chart"><h3>Offset delta over new timeline</h3>{offset_delta_svg}</div>
    <table>
      <thead><tr><th>Start</th><th>End</th><th>Max score</th><th>Max instability</th><th>Mean offset</th><th>Max offset delta</th></tr></thead>
      <tbody>{suspicious_rows}</tbody>
    </table>
  </section>
  <section>
    <h2>Non-same segments</h2>
    <table>
      <thead><tr><th>Start</th><th>End</th><th>Label</th><th>Score</th><th>Reason</th></tr></thead>
      <tbody>{''.join(table_rows)}</tbody>
    </table>
  </section>
</body>
</html>"""


def format_seconds(value: float) -> str:
    total = int(round(value))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes}:{seconds:02d}"


def build_alignment_svg(points: list[dict], width: int = 960, height: int = 220) -> str:
    if not points:
        return "<p>No alignment points.</p>"
    max_new = max(point["new_time"] for point in points) or 1.0
    max_old = max(point["old_time"] for point in points) or 1.0
    coords = " ".join(
        f"{(point['new_time'] / max_new) * width:.1f},{height - (point['old_time'] / max_old) * height:.1f}"
        for point in points
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
        f'<polyline fill="none" stroke="#1f618d" stroke-width="2" points="{coords}" />'
        "</svg>"
    )


def build_trace_svg(
    points: list[dict],
    key: str,
    color: str,
    y_max: float,
    width: int = 960,
    height: int = 220,
    symmetric: bool = False,
) -> str:
    if not points:
        return "<p>No trace data.</p>"
    max_x = max(point["new_time"] for point in points) or 1.0
    if symmetric:
        limit = max(y_max, 1e-6)
        y_min = -limit
        y_max = limit
    else:
        y_min = 0.0
        y_max = max(y_max, 1e-6)
    coords = []
    for point in points:
        value = point[key]
        norm = (value - y_min) / max(y_max - y_min, 1e-6)
        coords.append(f"{(point['new_time'] / max_x) * width:.1f},{height - norm * height:.1f}")
    baseline = ""
    if symmetric:
        zero_y = height - ((0.0 - y_min) / max(y_max - y_min, 1e-6)) * height
        baseline = f'<line x1="0" y1="{zero_y:.1f}" x2="{width}" y2="{zero_y:.1f}" stroke="#999" stroke-dasharray="4 4" />'
    return (
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">'
        f"{baseline}"
        f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(coords)}" />'
        "</svg>"
    )

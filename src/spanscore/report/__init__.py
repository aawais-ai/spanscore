"""Self-contained HTML report.

One file, no CDN, no external requests: inline CSS, inline SVG histograms,
pure-CSS trace waterfalls, light and dark via ``prefers-color-scheme``. The
renderer builds a plain view-model first so the template stays logic-free.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from spanscore.gate import GateConfig, GateReport, evaluate_gate
from spanscore.results import ResultSet
from spanscore.trace.model import Span, Trace

_HISTOGRAM_BINS = 10


def render_report(
    results: ResultSet,
    *,
    baseline: ResultSet | None = None,
    gate_config: GateConfig | None = None,
    traces: dict[str, Trace] | None = None,
) -> str:
    """Render results (optionally vs. a baseline, with traces) to HTML."""
    env = Environment(
        loader=FileSystemLoader(Path(__file__).parent),
        autoescape=select_autoescape(["html", "j2"]),
    )
    gate_report: GateReport | None = None
    if baseline is not None:
        config = gate_config or GateConfig(
            metrics=dict.fromkeys(results.metrics, __default_metric_gate())
        )
        gate_report = evaluate_gate(baseline, results, config)

    return env.get_template("template.html.j2").render(
        results=results,
        summaries=[_summary_view(results, m) for m in results.metrics],
        baseline=baseline,
        gate=gate_report,
        cases=[_case_view(results, case_id, traces or {}) for case_id in _case_ids(results)],
    )


def write_report(path: str | Path, results: ResultSet, **kwargs: Any) -> None:
    Path(path).write_text(render_report(results, **kwargs))


def __default_metric_gate() -> Any:
    from spanscore.gate import MetricGate

    return MetricGate()


def _case_ids(results: ResultSet) -> list[str]:
    return [r.case_id for r in results.results]


def _summary_view(results: ResultSet, metric: str) -> dict[str, Any]:
    summary = results.summary(metric)
    values = list(results.values(metric).values())
    return {
        "metric": metric,
        "summary": summary,
        "histogram": _histogram_svg(values) if values else None,
    }


def _histogram_svg(values: list[float], width: int = 160, height: int = 40) -> str:
    """Tiny inline SVG histogram over [0, 1]."""
    bins = [0] * _HISTOGRAM_BINS
    for v in values:
        index = min(int(max(v, 0.0) * _HISTOGRAM_BINS), _HISTOGRAM_BINS - 1)
        bins[index] += 1
    peak = max(bins) or 1
    bar_w = width / _HISTOGRAM_BINS
    bars = []
    for i, count in enumerate(bins):
        bar_h = (count / peak) * (height - 2)
        bars.append(
            f'<rect x="{i * bar_w + 1:.1f}" y="{height - bar_h:.1f}" '
            f'width="{bar_w - 2:.1f}" height="{bar_h:.1f}" rx="1"/>'
        )
    return (
        f'<svg class="hist" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">{"".join(bars)}</svg>'
    )


def _case_view(results: ResultSet, case_id: str, traces: dict[str, Trace]) -> dict[str, Any]:
    result = next(r for r in results.results if r.case_id == case_id)
    trace = traces.get(case_id)
    return {
        "result": result,
        "waterfall": _waterfall_view(trace) if trace is not None else None,
    }


def _waterfall_view(trace: Trace) -> list[dict[str, Any]]:
    if not trace.spans:
        return []
    t0 = min(s.start_time_unix_nano for s in trace.spans)
    t1 = max(s.end_time_unix_nano for s in trace.spans)
    total = max(t1 - t0, 1)
    rows = []
    for span in trace.spans:
        left = (span.start_time_unix_nano - t0) / total * 100
        width = max((span.end_time_unix_nano - span.start_time_unix_nano) / total * 100, 0.5)
        rows.append(
            {
                "name": span.name,
                "kind": _span_kind(span),
                "error": span.status.value == "ERROR",
                "left": f"{left:.2f}",
                "width": f"{width:.2f}",
                "duration_ms": f"{span.duration_ms:.1f}",
                "depth": _depth(trace, span),
            }
        )
    return rows


def _span_kind(span: Span) -> str:
    if span.is_llm:
        return "llm"
    if span.is_tool:
        return "tool"
    if span.is_retrieval:
        return "retrieval"
    return "other"


def _depth(trace: Trace, span: Span) -> int:
    by_id = {s.span_id: s for s in trace.spans}
    depth, current = 0, span
    while current.parent_span_id and current.parent_span_id in by_id and depth < 10:
        current = by_id[current.parent_span_id]
        depth += 1
    return depth

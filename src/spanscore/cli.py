"""Typer CLI.

Suites are plain Python files exposing a ``suite`` object — no YAML dialect
to learn, and everything a suite can do in code it can do from the CLI.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import NoReturn

import typer
from rich.console import Console
from rich.table import Table

from spanscore import __version__
from spanscore.gate import GateConfig, GateReport, evaluate_gate
from spanscore.report import write_report
from spanscore.results import ResultSet
from spanscore.runner import Suite, run_suite, score_traces
from spanscore.trace.ingest import load_traces
from spanscore.trace.model import Trace

app = typer.Typer(
    name="spanscore",
    help="Score AI agents and RAG pipelines from their OpenTelemetry traces.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
console = Console()


@app.callback()
def _version_callback() -> None:
    """spanscore v{version}."""


_version_callback.__doc__ = f"spanscore v{__version__}"


@app.command()
def run(
    suite_path: Path = typer.Argument(..., help="Python file exposing a `suite` object."),
    output: Path = typer.Option(Path("results.json"), "--output", "-o"),
    report: Path | None = typer.Option(None, help="Also write an HTML report here."),
    traces_out: Path | None = typer.Option(None, help="Also dump recorded traces (flat JSON)."),
) -> None:
    """Task mode: execute the suite's task over its dataset and score it."""
    suite = _load_suite(suite_path)
    if suite.task is None:
        _fail(f"{suite_path} defines no task — use `spanscore score` for trace mode")
    results = asyncio.run(run_suite(suite))
    _finish(results, output, report, traces_out=traces_out)


@app.command()
def score(
    suite_path: Path = typer.Argument(..., help="Python file exposing a `suite` object."),
    trace_files: list[Path] = typer.Argument(..., help="OTLP-JSON or flat-JSON trace files."),
    output: Path = typer.Option(Path("results.json"), "--output", "-o"),
    report: Path | None = typer.Option(None, help="Also write an HTML report here."),
) -> None:
    """Trace mode: score already-recorded traces without running any code."""
    suite = _load_suite(suite_path)
    traces = load_traces(*trace_files)
    console.print(f"loaded [bold]{len(traces)}[/] traces from {len(trace_files)} file(s)")
    results = asyncio.run(score_traces(suite, traces))
    _finish(results, output, report, traces=traces)


@app.command()
def gate(
    results_path: Path = typer.Argument(...),
    baseline: Path = typer.Option(..., "--baseline", "-b"),
    config: Path | None = typer.Option(None, "--config", "-c", help="gate.toml"),
) -> None:
    """Compare results against a baseline; exit 1 on a blocking regression."""
    candidate = ResultSet.load(results_path)
    base = ResultSet.load(baseline)
    if config is not None:
        gate_config = GateConfig.from_toml(config)
    else:
        from spanscore.gate import MetricGate

        gate_config = GateConfig(metrics={m: MetricGate() for m in candidate.metrics})
        console.print("[dim]no gate.toml given; gating every metric with defaults[/]")
    report = evaluate_gate(base, candidate, gate_config)
    _print_gate(report)
    if report.blocked:
        raise typer.Exit(1)


@app.command()
def calibrate(
    results_path: Path = typer.Argument(...),
    labels: Path = typer.Argument(..., help="CSV with case_id,human_score columns."),
    metric: str = typer.Option("answer_correctness", "--metric", "-m"),
) -> None:
    """Measure judge/human agreement for a judge-backed metric."""
    from spanscore.judge.calibrate import calibrate as run_calibration

    results = ResultSet.load(results_path)
    human = _read_labels(labels)
    judge_scores, human_scores = [], []
    for result in results.results:
        if result.case_id not in human:
            continue
        for score in result.scores:
            if score.metric == metric and score.value is not None:
                # Compare on the rubric's own scale when the evaluator kept it.
                level = score.details.get("rubric_level", score.value)
                judge_scores.append(float(level))
                human_scores.append(human[result.case_id])
    if not judge_scores:
        _fail(f"no overlap between labels and non-skipped '{metric}' scores")
    report = run_calibration(judge_scores, human_scores)
    console.print(report.summary())
    if report.confusion:
        table = Table(title="confusion (rows=human, cols=judge)")
        table.add_column("")
        for level in report.levels:
            table.add_column(f"{level:g}", justify="right")
        for level, row in zip(report.levels, report.confusion, strict=True):
            table.add_row(f"{level:g}", *[str(c) for c in row])
        console.print(table)


@app.command()
def report(
    results_path: Path = typer.Argument(...),
    output: Path = typer.Option(Path("report.html"), "--output", "-o"),
    baseline: Path | None = typer.Option(None, "--baseline", "-b"),
    config: Path | None = typer.Option(None, "--config", "-c", help="gate.toml for the diff view"),
    trace_files: list[Path] = typer.Option([], "--traces", help="Trace files for waterfalls."),
) -> None:
    """Render results to a self-contained HTML report."""
    results = ResultSet.load(results_path)
    write_report(
        output,
        results,
        baseline=ResultSet.load(baseline) if baseline else None,
        gate_config=GateConfig.from_toml(config) if config else None,
        traces=_traces_by_case(load_traces(*trace_files)) if trace_files else None,
    )
    console.print(f"wrote [bold]{output}[/]")


@app.command()
def init(
    directory: Path = typer.Argument(Path("evals"), help="Directory to scaffold."),
) -> None:
    """Scaffold an example suite you can run immediately (no API key needed)."""
    from spanscore._scaffold import write_scaffold

    created = write_scaffold(directory)
    for path in created:
        console.print(f"created [bold]{path}[/]")
    console.print(f"\ntry it:\n  spanscore run {directory}/suite.py --report report.html")


def _load_suite(path: Path) -> Suite:
    if not path.exists():
        _fail(f"{path} does not exist")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        _fail(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    suite = getattr(module, "suite", None)
    if not isinstance(suite, Suite):
        _fail(f"{path} must define a module-level `suite = Suite(...)`")
    return suite


def _finish(
    results: ResultSet,
    output: Path,
    report_path: Path | None,
    *,
    traces: list[Trace] | None = None,
    traces_out: Path | None = None,
) -> None:
    results.save(output)
    _print_summaries(results)
    console.print(f"wrote [bold]{output}[/]")
    if traces_out is not None and traces is not None:
        payload = [span.model_dump(mode="json") for t in traces for span in t.spans]
        traces_out.write_text(json.dumps(payload, indent=2))
        console.print(f"wrote [bold]{traces_out}[/]")
    if report_path is not None:
        write_report(
            report_path,
            results,
            traces=_traces_by_case(traces) if traces else None,
        )
        console.print(f"wrote [bold]{report_path}[/]")
    errors = [r for r in results.results if r.error]
    if errors:
        console.print(f"[yellow]{len(errors)} case(s) errored during the task[/]")


def _traces_by_case(traces: list[Trace] | None) -> dict[str, Trace]:
    from spanscore.runner import _case_id_of

    if not traces:
        return {}
    return {cid: t for t in traces if (cid := _case_id_of(t)) is not None}


def _print_summaries(results: ResultSet) -> None:
    table = Table(title=f"{results.system} · {len(results.results)} cases")
    table.add_column("metric")
    table.add_column("mean", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("n", justify="right")
    table.add_column("skipped", justify="right")
    for summary in results.summaries():
        table.add_row(
            summary.metric,
            f"{summary.mean:.3f}",
            f"[{summary.ci_low:.3f}, {summary.ci_high:.3f}]",
            str(summary.n),
            str(summary.skipped) if summary.skipped else "-",
        )
    console.print(table)


def _print_gate(report: GateReport) -> None:
    style = {"pass": "green", "warn": "yellow", "block": "red"}
    table = Table(title="gate")
    table.add_column("metric")
    table.add_column("verdict")
    table.add_column("Δ", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("n", justify="right")
    table.add_column("detail")
    for v in report.verdicts:
        table.add_row(
            v.metric,
            f"[{style[v.verdict.value]}]{v.verdict.value}[/]",
            f"{v.delta:+.4f}" if v.delta is not None else "—",
            f"[{v.ci_low:+.4f}, {v.ci_high:+.4f}]" if v.ci_low is not None else "—",
            str(v.n),
            v.reason,
        )
    console.print(table)


def _read_labels(path: Path) -> dict[str, float]:
    """Read a case_id,human_score CSV into a mapping."""
    import csv

    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not {"case_id", "human_score"} <= set(reader.fieldnames):
            _fail(f"{path} must have 'case_id' and 'human_score' columns")
        return {row["case_id"]: float(row["human_score"]) for row in reader}


def _fail(message: str) -> NoReturn:
    console.print(f"[red]error:[/] {message}")
    raise typer.Exit(2)


if __name__ == "__main__":
    app()

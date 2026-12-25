"""Typer CLI. Shares the scoring engine with the Python API; no duplicate logic.

Commands import ``OntologyEvaluator`` inside the function body on purpose: a
top-level import pulls in torch and transformers, which makes ``wiseowl --help``
take seconds instead of milliseconds.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer

from .config import load_settings
from .exceptions import WiseOwlError
from .models import DISCLAIMER

app = typer.Typer(
    name="wiseowl",
    help="Evaluate ontological descriptiveness and semantic correctness "
    "(reproduction of arXiv:2604.12025).",
    no_args_is_help=True,
    add_completion=False,
)

_METRIC_TITLES = {
    "well_described": "Well-Described",
    "well_defined": "Well-Defined",
    "connection": "Connection",
    "hierarchical_breadth": "Hierarchical Breadth",
}


def _configure_logging(verbose: bool, json_logs: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = (
        '{"level":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}'
        if json_logs
        else "%(levelname)-8s %(name)s: %(message)s"
    )
    logging.basicConfig(level=level, format=fmt, stream=sys.stderr, force=True)


def _echo_scores(result) -> None:  # type: ignore[no-untyped-def]
    typer.echo("")
    for key, title in _METRIC_TITLES.items():
        metric = result.metrics.get(key)
        if metric is None:  # pragma: no cover
            continue
        if metric.score is None:
            typer.secho(f"  {title:<22} unavailable  ({metric.reason})", fg="yellow")
        else:
            typer.echo(f"  {title:<22} {metric.score:>6.2f}")
    overall = result.overall_score
    typer.echo("  " + "-" * 30)
    if overall is None:
        typer.secho(f"  {'Overall':<22} unavailable", fg="yellow")
    else:
        typer.secho(f"  {'Overall':<22} {overall:>6.2f}", bold=True)
    typer.echo("")


@app.command()
def evaluate(
    ontology: Annotated[Path, typer.Argument(help="Ontology file to score.")],
    profile: Annotated[str, typer.Option(help="Profile name or YAML path.")] = "paper_faithful",
    device: Annotated[str, typer.Option(help="auto | cpu | cuda | mps")] = "auto",
    output: Annotated[Path | None, typer.Option(help="Directory for the run bundle.")] = None,
    metric: Annotated[list[str] | None, typer.Option(help="Run only these metrics.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON to stdout.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
    json_logs: Annotated[bool, typer.Option("--json-logs", help="Structured logs.")] = False,
) -> None:
    """Score one ontology against the four metrics."""
    _configure_logging(verbose, json_logs)
    from .evaluator import OntologyEvaluator

    try:
        evaluator = OntologyEvaluator(profile, device=device)
        if json_out:
            # stdout must stay pure JSON - no progress bar, no banner.
            result = evaluator.evaluate(ontology, metrics=metric or None)
        else:
            with typer.progressbar(length=3, label="evaluating") as bar:
                bar.update(1)
                result = evaluator.evaluate(ontology, metrics=metric or None)
                bar.update(2)
    except WiseOwlError as exc:
        typer.secho(f"error: {exc}", fg="red", err=True)
        raise typer.Exit(1) from exc

    if json_out:
        from .reporting import result_json

        typer.echo(result_json(result))
    else:
        _echo_scores(result)
        typer.secho(DISCLAIMER, dim=True)

    if output is not None:
        base = evaluator.save_run(result, output)
        typer.echo(f"run bundle: {base}")


@app.command()
def inspect(
    ontology: Annotated[Path, typer.Argument(help="Ontology file to describe.")],
    profile: Annotated[str, typer.Option()] = "paper_faithful",
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Report graph statistics without scoring."""
    _configure_logging(verbose, False)
    from .evaluator import OntologyEvaluator

    try:
        evaluator = OntologyEvaluator(profile)
        loaded = evaluator.load(ontology)
        index = evaluator.index(loaded)
    except WiseOwlError as exc:
        typer.secho(f"error: {exc}", fg="red", err=True)
        raise typer.Exit(1) from exc

    stats = evaluator.stats(loaded, index)
    typer.echo("")
    for field, value in stats.model_dump().items():
        if field == "namespaces":
            typer.echo(f"  {'namespaces':<22} {len(value)}")
            continue
        typer.echo(f"  {field:<22} {value}")
    if loaded.warnings:
        typer.echo("")
        for warning in loaded.warnings:
            typer.secho(f"  warning: {warning}", fg="yellow")
    typer.echo("")


@app.command()
def compare(
    first: Annotated[Path, typer.Argument()],
    second: Annotated[Path, typer.Argument()],
    profile: Annotated[str, typer.Option()] = "paper_faithful",
    device: Annotated[str, typer.Option()] = "auto",
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Score two ontologies and show the per-metric difference."""
    _configure_logging(verbose, False)
    from .evaluator import METRIC_ORDER, OntologyEvaluator

    evaluator = OntologyEvaluator(profile, device=device)
    try:
        a = evaluator.evaluate(first)
        b = evaluator.evaluate(second)
    except WiseOwlError as exc:
        typer.secho(f"error: {exc}", fg="red", err=True)
        raise typer.Exit(1) from exc

    typer.echo(f"\n  {'Metric':<22} {first.name:>12} {second.name:>12} {'delta':>9}")
    typer.echo("  " + "-" * 58)
    for key in METRIC_ORDER:
        sa, sb = a.metrics[key].score, b.metrics[key].score
        delta = "n/a" if sa is None or sb is None else f"{sb - sa:+.2f}"
        typer.echo(
            f"  {_METRIC_TITLES[key]:<22} "
            f"{'n/a' if sa is None else f'{sa:.2f}':>12} "
            f"{'n/a' if sb is None else f'{sb:.2f}':>12} {delta:>9}"
        )
    oa, ob = a.overall_score, b.overall_score
    delta = "n/a" if oa is None or ob is None else f"{ob - oa:+.2f}"
    typer.secho(
        f"  {'Overall':<22} {'n/a' if oa is None else f'{oa:.2f}':>12} "
        f"{'n/a' if ob is None else f'{ob:.2f}':>12} {delta:>9}\n",
        bold=True,
    )


@app.command("validate-config")
def validate_config(
    path: Annotated[Path, typer.Argument(help="Profile YAML to validate.")],
) -> None:
    """Load a profile and report whether it is valid and paper-faithful."""
    try:
        settings = load_settings(path)
    except WiseOwlError as exc:
        typer.secho(f"invalid: {exc}", fg="red", err=True)
        raise typer.Exit(1) from exc
    typer.secho(f"valid: {path}", fg="green")
    typer.echo(f"  profile        {settings.profile}")
    typer.echo(f"  config hash    {settings.config_hash()}")
    typer.echo(f"  paper-faithful {settings.is_paper_faithful}")
    if not settings.is_paper_faithful:
        typer.secho(
            "  note: results from this profile are not comparable to the paper's Table I.",
            fg="yellow",
        )


@app.command()
def benchmark(
    all_: Annotated[bool, typer.Option("--all", help="Run every benchmark ontology.")] = False,
    ontology: Annotated[str | None, typer.Option(help="Benchmark key, e.g. po.")] = None,
    data_dir: Annotated[Path, typer.Option(help="Where ontology artifacts live.")] = Path(
        "benchmarks/data"
    ),
    output: Annotated[Path, typer.Option(help="Where to write the report.")] = Path("reports"),
    profile: Annotated[str, typer.Option()] = "paper_faithful",
    device: Annotated[str, typer.Option()] = "auto",
    download: Annotated[bool, typer.Option(help="Fetch missing artifacts.")] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Reproduce Table I and compare observed against published scores."""
    _configure_logging(verbose, False)
    from .benchmarking import BENCHMARKS, run_benchmarks

    if not all_ and not ontology:
        typer.secho("pass --all or --ontology <key>", fg="red", err=True)
        typer.echo(f"available: {', '.join(BENCHMARKS)}")
        raise typer.Exit(2)
    keys: list[str] = list(BENCHMARKS) if all_ else [str(ontology)]
    unknown = [k for k in keys if k not in BENCHMARKS]
    if unknown:
        typer.secho(f"unknown benchmark(s): {unknown}", fg="red", err=True)
        typer.echo(f"available: {', '.join(BENCHMARKS)}")
        raise typer.Exit(2)

    output.mkdir(parents=True, exist_ok=True)
    report = run_benchmarks(
        keys,
        data_dir=data_dir,
        profile=profile,
        device=device,
        download=download,
        manifest_path=Path("benchmarks") / "manifest.json",
    )
    (output / "benchmark_comparison.md").write_text(report.to_markdown(), encoding="utf-8")
    (output / "benchmark_comparison.json").write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    typer.echo(report.to_markdown())
    typer.echo(f"written: {output / 'benchmark_comparison.md'}")


@app.command()
def serve(
    port: Annotated[int, typer.Option(help="Port for the Streamlit server.")] = 8501,
) -> None:
    """Launch the Streamlit interface."""
    app_path = Path(__file__).resolve().parents[2] / "app" / "streamlit_app.py"
    if not app_path.exists():  # pragma: no cover
        typer.secho(f"app not found: {app_path}", fg="red", err=True)
        raise typer.Exit(1)
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(port)],
        check=False,
    )


@app.command()
def schema() -> None:
    """Print the JSON schema for evaluation results."""
    from .models import EvaluationResult

    typer.echo(json.dumps(EvaluationResult.json_schema(), indent=2, sort_keys=True))


if __name__ == "__main__":  # pragma: no cover
    app()

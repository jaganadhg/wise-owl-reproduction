"""Report rendering, recommendations and run artifacts."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import yaml

from .config import Settings
from .models import DISCLAIMER, EvaluationResult

__all__ = [
    "donut",
    "entities_csv",
    "metrics_csv",
    "recommendations",
    "render_markdown",
    "result_json",
    "write_run_artifacts",
]

_TITLES = {
    "well_described": "Well-Described",
    "well_defined": "Well-Defined",
    "connection": "Connection",
    "hierarchical_breadth": "Hierarchical Breadth",
}


def _fmt(score: float | None) -> str:
    return "unavailable" if score is None else f"{score:.2f}"


def _emit(text: str, path: str | Path | None) -> str:
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def result_json(result: EvaluationResult, path: str | Path | None = None, indent: int = 2) -> str:
    return _emit(json.dumps(result.to_dict(), indent=indent, sort_keys=True, default=str), path)


def metrics_csv(result: EvaluationResult, path: str | Path | None = None) -> str:
    """One row per metric plus an ``overall`` row. Full precision, not display precision."""
    rows = [
        {
            "metric": name,
            "score": "" if m.score is None else f"{m.score:.6f}",
            "status": m.status.value,
            "reason": m.reason or "",
        }
        for name, m in result.metrics.items()
    ]
    overall = result.overall_score
    rows.append(
        {
            "metric": "overall",
            "score": "" if overall is None else f"{overall:.6f}",
            "status": "ok" if overall is not None else "unavailable",
            "reason": "",
        }
    )
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=["metric", "score", "status", "reason"])
    writer.writeheader()
    writer.writerows(rows)
    return _emit(buf.getvalue(), path)


def recommendations(result: EvaluationResult) -> list[str]:
    """Actionable notes derived from the metric details.

    These are engineering observations about the graph, not claims from the
    paper, and not statements about logical or factual correctness.
    """
    out: list[str] = []
    metrics = result.metrics

    desc = metrics.get("well_described")
    if desc and desc.score is not None and desc.score < 10:
        missing = desc.details.get("undocumented_count", 0)
        out.append(
            f"{missing} entities carry no qualifying descriptive annotation. "
            "Adding rdfs:label or skos:prefLabel to those raises Well-Described."
        )

    defi = metrics.get("well_defined")
    if defi and defi.score is not None:
        no_def = len(defi.details.get("missing_definitions", ()))
        if no_def:
            out.append(
                f"{no_def} entities have no definition text and therefore score 0 "
                "on Well-Defined; the denominator still counts them."
            )
        short = sum(
            1 for e in defi.details.get("entities", []) if "short_definition" in e.get("flags", ())
        )
        if short:
            out.append(
                f"{short} definitions are shorter than the completeness target, "
                "capping their adequacy component."
            )

    conn = metrics.get("connection")
    if conn and conn.score is not None:
        isolated = conn.details.get("isolated_count", 0)
        if isolated:
            out.append(
                f"{isolated} entities take part in no object-property relationship. "
                "Coverage carries 70% of the Connection score, so this dominates it."
            )
        if conn.components.get("diversity", 1.0) < 0.5:
            out.append(
                "Predicate diversity is low: most entities use fewer than five "
                "distinct object properties."
            )

    hier = metrics.get("hierarchical_breadth")
    if hier and hier.score is not None:
        if hier.components.get("depth_norm", 1.0) < 1.0:
            out.append(
                f"Maximum hierarchy depth is {hier.components.get('max_depth', 0):.0f} "
                "against a target of 5."
            )
        if hier.details.get("cycle_count", 0):
            out.append(
                f"{hier.details['cycle_count']} subclass cycle(s) detected; these were "
                "condensed before depth was measured and usually indicate a modelling error."
            )
        heuristic = hier.details.get("heuristic_edges", 0)
        if heuristic:
            out.append(
                f"{heuristic} of the hierarchy edges are heuristic (restriction fillers, "
                "equivalence or intersection), not asserted rdfs:subClassOf axioms."
            )
    return out


def render_markdown(result: EvaluationResult, path: str | Path | None = None) -> str:
    m, s, man = result.metrics, result.stats, result.manifest
    lines = [
        "# WiseOWL Evaluation Report",
        "",
        f"**Ontology:** `{man.source_path}`  ",
        f"**Ontology IRI:** {s.ontology_iri or '_not declared_'}  ",
        f"**Version IRI:** {s.version_iri or '_not declared_'}  ",
        f"**SHA-256:** `{man.ontology_sha256}`  ",
        f"**Profile:** `{man.profile}` (config `{man.config_hash}`)  ",
        f"**Run:** `{man.run_id}` at {man.timestamp}",
        "",
        "## Scores",
        "",
        "| Metric | Score | Status |",
        "|---|---|---|",
    ]
    for key in ("well_described", "well_defined", "connection", "hierarchical_breadth"):
        metric = m.get(key)
        if metric is None:  # pragma: no cover
            continue
        lines.append(f"| {_TITLES[key]} | {_fmt(metric.score)} | {metric.status.value} |")
    lines += [
        f"| **Overall** | **{_fmt(result.overall_score)}** | |",
        "",
        "## Graph statistics",
        "",
        "| Quantity | Count |",
        "|---|---|",
        f"| Triples | {s.triples} |",
        f"| Classes | {s.classes} |",
        f"| Individuals | {s.individuals} |",
        f"| Entities (N) | {s.entities} |",
        f"| Object properties | {s.object_properties} |",
        f"| Annotation properties | {s.annotation_properties} |",
        f"| Annotation triples | {s.annotations} |",
        f"| Restrictions | {s.restrictions} |",
        f"| Hierarchy edges | {s.hierarchy_edges} |",
        "",
        "## Metric components",
        "",
    ]
    for key in ("well_described", "well_defined", "connection", "hierarchical_breadth"):
        metric = m.get(key)
        if metric is None or not metric.components:  # pragma: no cover
            continue
        lines.append(f"### {_TITLES[key]}")
        lines.append("")
        for name, value in metric.components.items():
            lines.append(f"- `{name}` = {value:.6g}")
        if metric.reason:
            lines.append(f"- _note:_ {metric.reason}")
        lines.append("")

    notes = recommendations(result)
    if notes:
        lines += ["## Observations", ""]
        lines += [f"- {n}" for n in notes]
        lines.append("")

    lines += [
        "## Reproduction metadata",
        "",
        f"- Embedding model: `{man.embedding_model}` "
        f"(revision `{man.embedding_model_revision}`, pooling `{man.pooling}`)",
        f"- Stopword list: `{man.stopword_version}`",
        f"- Device: `{man.device}` | seed `{man.seed}` | batch size `{man.batch_size}`",
        f"- Normalization: `{man.normalization}`",
        f"- Python {man.python_version} | git `{man.git_commit}`",
        f"- Dependencies: {', '.join(f'{k}=={v}' for k, v in man.dependency_versions.items())}",
        f"- Duration: {man.duration_s:.2f} s"
        + (f" | peak RSS {man.peak_memory_mb:.0f} MB" if man.peak_memory_mb else ""),
        f"- Stage timings: {', '.join(f'{k}={v:.2f}s' for k, v in man.stage_timings.items())}",
        "",
        "---",
        "",
        f"> {DISCLAIMER}",
        "",
        "Scores reproduce the methodology of arXiv:2604.12025. This is an "
        "independent reimplementation; see `docs/reproduction_assumptions.md` for "
        "the implementation decisions the paper does not specify.",
        "",
    ]
    return _emit("\n".join(lines), path)


_ENTITY_FIELDS = [
    "iri",
    "described",
    "described_predicates",
    "label",
    "definition",
    "cosine",
    "relevance",
    "token_count",
    "meaningful_token_count",
    "completeness",
    "quality",
    "adequacy",
    "well_defined_score",
    "flags",
    "incoming",
    "outgoing",
    "degree",
    "distinct_predicates",
]


def entities_csv(result: EvaluationResult, path: str | Path | None = None) -> str:
    """One row per entity, joining the per-entity evidence from all metrics."""
    rows: dict[str, dict[str, Any]] = {}

    def slot(iri: str) -> dict[str, Any]:
        return rows.setdefault(iri, {"iri": iri})

    def metric_entities(name: str) -> list[dict[str, Any]]:
        metric = result.metrics.get(name)
        return list(metric.details.get("entities", [])) if metric is not None else []

    for e in metric_entities("well_described"):
        r = slot(e["iri"])
        r["described"] = e["described"]
        r["described_predicates"] = "|".join(e.get("predicates", ()))
    for e in metric_entities("well_defined"):
        r = slot(e["iri"])
        r.update(
            label=e.get("label"),
            definition=(e.get("definition") or "").replace("\n", " "),
            cosine=e.get("cosine"),
            relevance=e.get("relevance"),
            token_count=e.get("token_count"),
            meaningful_token_count=e.get("meaningful_token_count"),
            completeness=e.get("completeness"),
            quality=e.get("quality"),
            adequacy=e.get("adequacy"),
            well_defined_score=e.get("score"),
            flags="|".join(e.get("flags", ())),
        )
    for e in metric_entities("connection"):
        r = slot(e["iri"])
        r.update(
            incoming=e.get("incoming"),
            outgoing=e.get("outgoing"),
            degree=e.get("degree"),
            distinct_predicates=e.get("distinct_predicates"),
        )

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=_ENTITY_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for iri in sorted(rows):
        writer.writerow(rows[iri])
    text = buf.getvalue()
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


# Run artifacts (spec section 20)
def write_run_artifacts(result: EvaluationResult, base: str | Path, settings: Settings) -> None:
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.yaml").write_text(
        yaml.safe_dump(settings.model_dump(mode="json"), sort_keys=True), encoding="utf-8"
    )
    (base / "manifest.json").write_text(
        json.dumps(result.manifest.model_dump(mode="json"), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (base / "metrics.json").write_text(
        json.dumps(
            {
                "overall_score": result.overall_score,
                "metrics": {
                    k: {"score": v.score, "status": v.status.value, "components": v.components}
                    for k, v in result.metrics.items()
                },
                "stats": result.stats.model_dump(mode="json"),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    entities_csv(result, base / "entities.csv")
    (base / "diagnostics.json").write_text(
        json.dumps(
            {
                k: {dk: dv for dk, dv in v.details.items() if dk != "entities"}
                for k, v in result.metrics.items()
            },
            indent=2,
            sort_keys=True,
            default=str,
        ),
        encoding="utf-8",
    )
    (base / "report.md").write_text(render_markdown(result), encoding="utf-8")


# Visualization (Plotly; imported lazily so the engine stays UI-free)
def donut(score: float | None, title: str, maximum: float = 10.0):  # type: ignore[no-untyped-def]
    """One metric donut, as in the paper's interface (Section III)."""
    import plotly.graph_objects as go

    value = 0.0 if score is None else score
    remainder = max(maximum - value, 0.0)
    fig = go.Figure(
        go.Pie(
            values=[value, remainder],
            hole=0.68,
            sort=False,
            textinfo="none",
            marker={"colors": ["#2E86AB", "#E8E8E8"]},
            hovertemplate="%{value:.2f}<extra></extra>",
        )
    )
    label = "n/a" if score is None else f"{score:.2f}"
    fig.update_layout(
        title={"text": title, "x": 0.5, "xanchor": "center"},
        annotations=[{"text": label, "showarrow": False, "font": {"size": 26}}],
        showlegend=False,
        margin={"l": 10, "r": 10, "t": 48, "b": 10},
        height=260,
    )
    return fig

"""Table I reproduction.

Published scores live here **only** for comparison. No scoring code reads them,
and no parameter is ever tuned per ontology - both would invalidate the
reproduction. See ``docs/reproduction_assumptions.md``.

The paper gives no download URL, release tag or checksum for five of the six
ontologies, so ``source_url`` below is this project's best identification of the
artifact, not the paper's. Every manifest entry records whether the URL came
from the paper.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import METRIC_ORDER, OntologyEvaluator
from .exceptions import WiseOwlError
from .ingestion import sha256_file

log = logging.getLogger(__name__)

__all__ = ["BENCHMARKS", "PUBLISHED", "BenchmarkReport", "build_manifest", "run_benchmarks"]

# Table I (paper Section IV). Comparison targets only.
PUBLISHED: dict[str, dict[str, float]] = {
    "po": {
        "well_described": 9.97,
        "well_defined": 6.07,
        "connection": 7.39,
        "hierarchical_breadth": 10.00,
        "overall": 8.36,
    },
    "go": {
        "well_described": 10.00,
        "well_defined": 6.29,
        "connection": 7.45,
        "hierarchical_breadth": 10.00,
        "overall": 8.43,
    },
    "sio": {
        "well_described": 10.00,
        "well_defined": 5.72,
        "connection": 2.21,
        "hierarchical_breadth": 10.00,
        "overall": 6.98,
    },
    "foodon": {
        "well_described": 10.00,
        "well_defined": 5.13,
        "connection": 2.48,
        "hierarchical_breadth": 10.00,
        "overall": 6.90,
    },
    "dc": {
        "well_described": 9.17,
        "well_defined": 5.71,
        "connection": 0.00,
        "hierarchical_breadth": 6.00,
        "overall": 5.22,
    },
    "goodrelations": {
        "well_described": 9.29,
        "well_defined": 6.09,
        "connection": 3.87,
        "hierarchical_breadth": 8.00,
        "overall": 6.81,
    },
}


@dataclass(frozen=True, slots=True)
class BenchmarkOntology:
    key: str
    name: str
    source_url: str
    url_from_paper: bool
    license: str
    filename: str
    release: str | None = None
    notes: str = ""


BENCHMARKS: dict[str, BenchmarkOntology] = {
    "po": BenchmarkOntology(
        key="po",
        name="Plant Ontology",
        source_url="http://purl.obolibrary.org/obo/po.owl",
        url_from_paper=False,
        license="CC BY 4.0",
        filename="po.owl",
        notes="The paper cites a Wikipedia page for PO, not an ontology artifact. "
        "This is the canonical OBO Foundry PURL; the release the authors used is unknown.",
    ),
    "go": BenchmarkOntology(
        key="go",
        name="Gene Ontology",
        source_url="http://purl.obolibrary.org/obo/go.owl",
        url_from_paper=False,
        license="CC BY 4.0",
        filename="go.owl",
        notes="The paper cites geneontology.org documentation pages, not a release file. "
        "go.owl (not go-basic.obo) is assumed; the two differ substantially.",
    ),
    "sio": BenchmarkOntology(
        key="sio",
        name="Semanticscience Integrated Ontology",
        source_url="https://raw.githubusercontent.com/micheldumontier/semanticscience/"
        "master/ontology/sio/release/sio-release.owl",
        url_from_paper=True,
        license="CC BY 4.0",
        filename="sio-release.owl",
        notes="The only ontology artifact URL the paper gives. It tracks master, "
        "so the content has almost certainly changed since publication.",
    ),
    "foodon": BenchmarkOntology(
        key="foodon",
        name="Food Ontology",
        source_url="http://purl.obolibrary.org/obo/foodon.owl",
        url_from_paper=False,
        license="CC BY 3.0",
        filename="foodon.owl",
    ),
    "dc": BenchmarkOntology(
        key="dc",
        name="Dublin Core",
        source_url="https://www.dublincore.org/specifications/dublin-core/dcmi-terms/"
        "dublin_core_terms.ttl",
        url_from_paper=False,
        license="CC BY 4.0",
        filename="dublin_core_terms.ttl",
        notes="The paper says only 'DC'. DCMI Metadata Terms is assumed; the legacy "
        "DC Elements 1.1 vocabulary is a different artifact and would score differently.",
    ),
    "goodrelations": BenchmarkOntology(
        key="goodrelations",
        name="GoodRelations",
        source_url="http://purl.org/goodrelations/v1.owl",
        url_from_paper=False,
        license="CC BY 3.0",
        filename="goodrelations-v1.owl",
    ),
}

# Project-defined investigation thresholds (spec section 16). NOT the paper's.
CLOSE_AGREEMENT = 0.10
INVESTIGATE = 0.50


def classify(delta: float) -> str:
    if delta <= CLOSE_AGREEMENT:
        return "close agreement"
    if delta <= INVESTIGATE:
        return "investigate"
    return "material discrepancy"


@dataclass(slots=True)
class BenchmarkRun:
    key: str
    name: str
    status: str
    observed: dict[str, float | None] = field(default_factory=dict)
    published: dict[str, float] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0
    peak_memory_mb: float | None = None
    error: str | None = None

    def deltas(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for metric, published in self.published.items():
            obs = self.observed.get(metric)
            out[metric] = None if obs is None else abs(obs - published)
        return out


@dataclass(slots=True)
class BenchmarkReport:
    runs: list[BenchmarkRun]

    # aggregate statistics
    def per_metric_stats(self) -> dict[str, dict[str, float | None]]:

        stats: dict[str, dict[str, float | None]] = {}
        for metric in (*METRIC_ORDER, "overall"):
            errors: list[float] = []
            for r in self.runs:
                observed = r.observed.get(metric)
                if r.status != "ok" or observed is None or metric not in r.published:
                    continue
                errors.append(abs(observed - r.published[metric]))
            if not errors:
                stats[metric] = {"mae": None, "rmse": None, "max_abs_dev": None, "n": 0}
                continue
            arr = np.asarray(errors, dtype=float)
            stats[metric] = {
                "mae": float(arr.mean()),
                "rmse": float(np.sqrt((arr**2).mean())),
                "max_abs_dev": float(arr.max()),
                "n": len(errors),
            }
        return stats

    def ranking_agreement(self) -> float | None:
        """Spearman rank correlation of overall scores, published vs observed."""

        pairs: list[tuple[float, float]] = []
        for r in self.runs:
            observed = r.observed.get("overall")
            if r.status == "ok" and observed is not None:
                pairs.append((r.published["overall"], observed))
        if len(pairs) < 2:
            return None
        pub, obs = (np.asarray(x, dtype=float) for x in zip(*pairs, strict=True))

        def ranks(values: Any) -> Any:
            order = values.argsort()
            out = np.empty_like(order, dtype=float)
            out[order] = np.arange(len(values), dtype=float)
            return out

        rp, ro = ranks(pub), ranks(obs)
        if rp.std() == 0 or ro.std() == 0:  # pragma: no cover
            return None
        return float(np.corrcoef(rp, ro)[0, 1])

    # rendering
    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": [
                {
                    "key": r.key,
                    "name": r.name,
                    "status": r.status,
                    "observed": r.observed,
                    "published": r.published,
                    "deltas": r.deltas(),
                    "manifest": r.manifest,
                    "duration_s": r.duration_s,
                    "peak_memory_mb": r.peak_memory_mb,
                    "error": r.error,
                }
                for r in self.runs
            ],
            "per_metric_stats": self.per_metric_stats(),
            "ranking_agreement_spearman": self.ranking_agreement(),
            "thresholds": {
                "close_agreement": CLOSE_AGREEMENT,
                "investigate": INVESTIGATE,
                "note": "Project-defined engineering thresholds, not claims by the authors.",
            },
        }

    def to_markdown(self) -> str:
        lines = [
            "# Benchmark Comparison - Table I Reproduction",
            "",
            "Published values are from Table I of arXiv:2604.12025. Thresholds "
            "(<=0.10 close, <=0.50 investigate, >0.50 material) are this project's "
            "evaluation criteria, not claims made by the authors.",
            "",
            "| Ontology | Metric | Published | Observed | Absolute delta | Status |",
            "|---|---|---|---|---|---|",
        ]
        for run in self.runs:
            if run.status != "ok":
                lines.append(
                    f"| {run.name} | - | - | - | - | **{run.status}**: {run.error or ''} |"
                )
                continue
            for metric in (*METRIC_ORDER, "overall"):
                published = run.published.get(metric)
                observed = run.observed.get(metric)
                if published is None:  # pragma: no cover
                    continue
                if observed is None:
                    lines.append(
                        f"| {run.name} | {metric} | {published:.2f} | unavailable | - | "
                        "metric unavailable |"
                    )
                    continue
                delta = abs(observed - published)
                lines.append(
                    f"| {run.name} | {metric} | {published:.2f} | {observed:.2f} | "
                    f"{delta:.2f} | {classify(delta)} |"
                )

        lines += [
            "",
            "## Aggregate error",
            "",
            "| Metric | MAE | RMSE | Max abs dev | n |",
            "|---|---|---|---|---|",
        ]
        for metric, st in self.per_metric_stats().items():
            if st["mae"] is None:
                lines.append(f"| {metric} | - | - | - | 0 |")
            else:
                lines.append(
                    f"| {metric} | {st['mae']:.3f} | {st['rmse']:.3f} | "
                    f"{st['max_abs_dev']:.3f} | {st['n']} |"
                )

        agreement = self.ranking_agreement()
        lines += [
            "",
            f"**Ranking agreement (Spearman, overall score):** "
            f"{'n/a' if agreement is None else f'{agreement:.3f}'}",
            "",
            "## Runtime",
            "",
            "| Ontology | Triples | Entities | Duration (s) | Peak RSS (MB) |",
            "|---|---|---|---|---|",
        ]
        for run in self.runs:
            triples = run.manifest.get("triple_count", "-")
            entities = run.manifest.get("entity_count", "-")
            mem = run.peak_memory_mb
            lines.append(
                f"| {run.name} | {triples} | {entities} | {run.duration_s:.1f} | "
                f"{'-' if mem is None else f'{mem:.0f}'} |"
            )
        lines.append("")
        return "\n".join(lines)


def build_manifest(
    spec: BenchmarkOntology,
    path: Path,
    *,
    triples: int | None = None,
    entities: int | None = None,
    serialization: str | None = None,
    version_iri: str | None = None,
) -> dict[str, Any]:
    """Provenance for one benchmark artifact (spec section 16)."""
    return {
        "key": spec.key,
        "name": spec.name,
        "source_url": spec.source_url,
        "source_url_from_paper": spec.url_from_paper,
        "release_identifier": spec.release,
        "retrieved_at": (
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(path.stat().st_mtime))
            if path.exists()
            else None
        ),
        "sha256": sha256_file(path) if path.exists() else None,
        "serialization": serialization,
        "file_size_bytes": path.stat().st_size if path.exists() else None,
        "triple_count": triples,
        "entity_count": entities,
        "version_iri": version_iri,
        "license": spec.license,
        "import_policy": "owl:imports NOT resolved (B-GEN-03)",
        "version_note": spec.notes
        or "The paper states no release identifier; version drift is unquantified.",
    }


def download_artifact(spec: BenchmarkOntology, dest: Path) -> Path:
    """Fetch one artifact. Explicit opt-in only (``--download``)."""
    import urllib.request

    dest.mkdir(parents=True, exist_ok=True)
    target = dest / spec.filename
    if target.exists():
        return target
    log.info("downloading %s from %s", spec.name, spec.source_url)
    with urllib.request.urlopen(spec.source_url, timeout=600) as resp:
        target.write_bytes(resp.read())
    return target


def run_benchmarks(
    keys: list[str],
    *,
    data_dir: Path,
    profile: str = "paper_faithful",
    device: str = "auto",
    download: bool = False,
    manifest_path: Path | None = None,
) -> BenchmarkReport:
    """Score each benchmark ontology with one shared evaluator (model loaded once)."""
    evaluator = OntologyEvaluator(profile, device=device)
    runs: list[BenchmarkRun] = []
    manifests: dict[str, Any] = {}

    for key in keys:
        spec = BENCHMARKS[key]
        path = data_dir / spec.filename
        run = BenchmarkRun(key=key, name=spec.name, status="ok", published=PUBLISHED[key])
        try:
            if not path.exists():
                if not download:
                    raise FileNotFoundError(
                        f"{path} is missing. Re-run with --download, or fetch "
                        f"{spec.source_url} yourself. Never substitute a different variant."
                    )
                path = download_artifact(spec, data_dir)
            started = time.perf_counter()
            result = evaluator.evaluate(path)
            run.duration_s = time.perf_counter() - started
            run.peak_memory_mb = result.manifest.peak_memory_mb
            run.observed = {k: result.metrics[k].score for k in METRIC_ORDER}
            run.observed["overall"] = result.overall_score
            run.manifest = build_manifest(
                spec,
                path,
                triples=result.stats.triples,
                entities=result.stats.entities,
                serialization=result.stats.serialization,
                version_iri=result.stats.version_iri,
            )
        except (WiseOwlError, OSError) as exc:
            run.status = "failed"
            run.error = str(exc)
            run.manifest = build_manifest(spec, path)
            log.error("benchmark %s failed: %s", key, exc)
        manifests[key] = run.manifest
        runs.append(run)

    if manifest_path is not None:
        _merge_manifest(manifest_path, manifests)
    return BenchmarkReport(runs=runs)


def _merge_manifest(path: Path, entries: dict[str, Any]) -> None:
    """Add these entries to the manifest, keeping entries for other ontologies.

    A single-ontology run must not erase the provenance of the other five.
    """
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            loaded = None
        if isinstance(loaded, dict):
            existing = loaded
    existing.update(entries)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8")

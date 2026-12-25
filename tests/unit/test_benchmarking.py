from __future__ import annotations

import json
from pathlib import Path

import pytest

from wiseowl.benchmarking import (
    BENCHMARKS,
    PUBLISHED,
    BenchmarkReport,
    BenchmarkRun,
    _merge_manifest,
    classify,
    run_benchmarks,
)
from wiseowl.evaluator import METRIC_ORDER


def test_published_table_matches_the_paper():
    """Five of six published averages equal round(mean(four), 2).

    GO does not: mean(10.00, 6.29, 7.45, 10.00) = 8.435, which rounds to 8.44,
    but Table I prints 8.43. The inconsistency is in the published table, not
    here, and is recorded in reports/reproduction_gap_analysis.md. The test
    pins it so a silent edit to PUBLISHED cannot hide it.
    """
    assert set(PUBLISHED) == {"po", "go", "sio", "foodon", "dc", "goodrelations"}
    mismatched = []
    for key, row in PUBLISHED.items():
        mean = sum(row[m] for m in METRIC_ORDER) / 4
        if abs(round(mean, 2) - row["overall"]) > 1e-9:
            mismatched.append((key, round(mean, 2), row["overall"]))
    assert mismatched == [("go", 8.44, 8.43)]


def test_every_benchmark_has_a_spec_and_license():
    assert set(BENCHMARKS) == set(PUBLISHED)
    for spec in BENCHMARKS.values():
        assert spec.source_url.startswith("http")
        assert spec.license


def test_only_sio_url_comes_from_the_paper():
    """Honesty check: four of six URLs are this project's identification."""
    from_paper = {k for k, v in BENCHMARKS.items() if v.url_from_paper}
    assert from_paper == {"sio"}


def test_thresholds_are_project_defined():
    assert classify(0.05) == "close agreement"
    assert classify(0.10) == "close agreement"
    assert classify(0.30) == "investigate"
    assert classify(0.51) == "material discrepancy"


def test_missing_artifact_fails_loudly_without_substituting(tmp_path):
    report = run_benchmarks(["dc"], data_dir=tmp_path, device="cpu")
    run = report.runs[0]
    assert run.status == "failed"
    assert "Never substitute a different variant" in run.error
    assert report.ranking_agreement() is None


def test_manifest_is_written(tmp_path):
    manifest = tmp_path / "manifest.json"
    run_benchmarks(["dc"], data_dir=tmp_path, device="cpu", manifest_path=manifest)
    data = json.loads(manifest.read_text())
    assert data["dc"]["source_url_from_paper"] is False
    assert "version_note" in data["dc"]


def test_report_statistics_on_synthetic_runs():
    runs = [
        BenchmarkRun(
            key=k,
            name=k,
            status="ok",
            published=PUBLISHED[k],
            observed={**PUBLISHED[k]},
        )
        for k in ("po", "go", "dc")
    ]
    runs[0].observed["connection"] = PUBLISHED["po"]["connection"] + 0.4
    report = BenchmarkReport(runs=runs)
    stats = report.per_metric_stats()
    assert stats["connection"]["max_abs_dev"] == pytest.approx(0.4)
    assert stats["connection"]["mae"] == pytest.approx(0.4 / 3)
    assert stats["well_described"]["mae"] == pytest.approx(0.0)
    assert report.ranking_agreement() == pytest.approx(1.0)

    md = report.to_markdown()
    assert "| po | connection | 7.39 | 7.79 | 0.40 | investigate |" in md
    assert "not claims made by the authors" in md


def test_manifest_keeps_entries_for_ontologies_not_in_this_run(tmp_path):
    """Running one ontology must not erase the provenance of the others."""
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"sio": {"sha256": "aaa"}, "po": {"sha256": "bbb"}}))

    _merge_manifest(path, {"po": {"sha256": "ccc"}, "foodon": {"sha256": "ddd"}})

    merged = json.loads(path.read_text())
    assert merged["sio"]["sha256"] == "aaa", "untouched ontology was dropped"
    assert merged["po"]["sha256"] == "ccc", "re-run ontology was not updated"
    assert merged["foodon"]["sha256"] == "ddd"


def test_no_scoring_module_can_reach_the_published_table():
    """CLAUDE.md non-negotiable 2: scoring code must not read Table I.

    Guarded here rather than left to review, because the leak that matters is a
    one-line import added years from now by someone chasing a gap.
    """
    src = Path(__file__).resolve().parents[2] / "src" / "wiseowl"
    allowed = {"benchmarking.py"}
    offenders = [
        path.relative_to(src).as_posix()
        for path in src.rglob("*.py")
        if path.name not in allowed and "PUBLISHED" in path.read_text()
    ]
    assert offenders == [], f"published scores reachable from {offenders}"

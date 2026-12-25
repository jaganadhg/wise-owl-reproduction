from __future__ import annotations

import csv
import io
import json

import pytest
from tests.conftest import FIXTURES, MockEmbedder

from wiseowl import OntologyEvaluator
from wiseowl.models import DISCLAIMER
from wiseowl.reporting import (
    entities_csv,
    metrics_csv,
    recommendations,
    render_markdown,
    result_json,
)


@pytest.fixture
def result():
    return OntologyEvaluator(device="cpu", embedder=MockEmbedder()).evaluate(
        FIXTURES / "restrictions.ttl"
    )


def test_markdown_carries_the_disclaimer(result):
    text = render_markdown(result)
    assert DISCLAIMER in text
    assert "independent reimplementation" in text


def test_markdown_shows_two_decimals(result):
    assert "| Connection | 7.69 |" in render_markdown(result)


def test_json_export_includes_overall_and_disclaimer(result, tmp_path):
    path = tmp_path / "r.json"
    data = json.loads(result_json(result, path))
    assert data["disclaimer"] == DISCLAIMER
    assert data["overall_score"] == pytest.approx(result.overall_score)
    assert path.exists()


def test_csv_export_lists_every_metric(result):
    rows = list(csv.DictReader(io.StringIO(metrics_csv(result))))
    assert [r["metric"] for r in rows] == [
        "well_described",
        "well_defined",
        "connection",
        "hierarchical_breadth",
        "overall",
    ]


def test_entities_csv_joins_all_metric_evidence(result):
    rows = list(csv.DictReader(io.StringIO(entities_csv(result))))
    assert len(rows) == result.stats.entities
    assert {"iri", "described", "label", "degree", "adequacy"} <= set(rows[0])


def test_markdown_file_written(result, tmp_path):
    path = tmp_path / "r.md"
    render_markdown(result, path)
    assert path.read_text().startswith("# WiseOWL Evaluation Report")


def test_recommendations_mention_heuristic_edges(result):
    notes = recommendations(result)
    assert any("heuristic" in n for n in notes)


def test_recommendations_flag_isolated_entities():
    res = OntologyEvaluator(device="cpu", embedder=MockEmbedder()).evaluate(
        FIXTURES / "disconnected.ttl"
    )
    assert any("no object-property relationship" in n for n in recommendations(res))


def test_duration_survives_a_missing_memory_reading(result):
    """peak_memory_mb is None on platforms without ru_maxrss; duration must stay."""
    stripped = result.model_copy(
        update={"manifest": result.manifest.model_copy(update={"peak_memory_mb": None})}
    )
    text = render_markdown(stripped)
    assert "- Duration:" in text
    assert "peak RSS" not in text

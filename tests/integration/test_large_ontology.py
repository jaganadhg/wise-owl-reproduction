"""Specification test case 28: a large synthetic ontology must score end to end."""

from __future__ import annotations

import pytest
from tests.conftest import MockEmbedder, graph_to_loaded

from wiseowl import OntologyEvaluator
from wiseowl.extraction import GraphIndex
from wiseowl.metrics import connection, hierarchical_breadth, well_described

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def large_graph():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from profile_performance import synthesize

    return synthesize(20_000)


def test_large_ontology_scores_without_blowing_up(large_graph, settings):
    index = GraphIndex.build(graph_to_loaded(large_graph), settings)
    assert index.n == 20_000 + 2_000  # classes + every tenth individual

    desc = well_described.evaluate(index, settings)
    assert desc.score == pytest.approx(10.0)

    conn = connection.evaluate(index, settings)
    assert 0.0 < conn.score <= 10.0

    hier = hierarchical_breadth.evaluate(index, settings)
    assert hier.components["max_depth"] >= 5
    assert hier.score == 10.0


def test_large_ontology_round_trip_through_the_evaluator(large_graph, tmp_path):
    path = tmp_path / "large.ttl"
    path.write_text(large_graph.serialize(format="turtle"), encoding="utf-8")
    result = OntologyEvaluator(device="cpu", embedder=MockEmbedder()).evaluate(path)
    assert result.overall_score is not None
    assert result.stats.triples > 100_000
    # No stage may dominate pathologically; extraction is the graph-bound one.
    assert result.manifest.stage_timings["extraction"] < result.manifest.duration_s

from __future__ import annotations

import json

import pytest
from tests.conftest import FIXTURES, MockEmbedder

from wiseowl import OntologyEvaluator
from wiseowl.models import EvaluationResult, MetricStatus


@pytest.fixture
def evaluator():
    return OntologyEvaluator(device="cpu", embedder=MockEmbedder())


def test_overall_is_the_mean_of_four(evaluator):
    result = evaluator.evaluate(FIXTURES / "fully_documented.ttl")
    scores = [result.metrics[k].score for k in result.metrics]
    assert result.overall_score == pytest.approx(sum(scores) / 4)


def test_empty_ontology_reports_unavailable_everywhere(evaluator):
    result = evaluator.evaluate(FIXTURES / "empty.ttl")
    assert all(m.status is MetricStatus.UNAVAILABLE for m in result.metrics.values())
    assert result.overall_score is None


def test_single_metric_run_marks_the_others_unavailable(evaluator):
    result = evaluator.evaluate(FIXTURES / "two_connected.ttl", metrics=["connection"])
    assert result.metrics["connection"].score is not None
    assert result.metrics["well_defined"].reason == "not requested in this run"
    assert result.overall_score is None  # never invent a mean from a partial run


def test_unknown_metric_rejected(evaluator):
    with pytest.raises(ValueError, match="unknown metric"):
        evaluator.evaluate(FIXTURES / "empty.ttl", metrics=["nope"])


def test_bert_is_not_loaded_when_nothing_needs_embedding(evaluator):
    """Spec section 19: never load the model per entity, or at all if unused."""
    evaluator._embedder = None
    result = evaluator.evaluate(FIXTURES / "labels_no_definitions.ttl")
    assert evaluator._embedder is None
    assert result.well_defined == 0.0


def test_mock_embedder_is_used_not_bert(evaluator):
    evaluator.evaluate(FIXTURES / "fully_documented.ttl")
    assert evaluator._embedder.calls > 0
    assert evaluator._embedder.name == "mock"


def test_manifest_records_reproduction_metadata(evaluator):
    man = evaluator.evaluate(FIXTURES / "fully_documented.ttl").manifest
    assert man.ontology_sha256 and len(man.ontology_sha256) == 64
    assert man.config_hash and man.profile == "paper_faithful"
    assert man.stopword_version == "en_v1"
    assert man.device == "cpu"
    assert man.python_version
    assert "rdflib" in man.dependency_versions
    assert set(man.stage_timings) >= {"ingestion", "extraction", "well_described"}
    assert man.peak_memory_mb and man.peak_memory_mb > 0


def test_stats_are_recorded(evaluator):
    stats = evaluator.evaluate(FIXTURES / "restrictions.ttl").stats
    assert stats.triples == 7
    assert stats.classes == 2
    assert stats.restrictions == 1
    assert stats.hierarchy_edges == 1
    assert stats.serialization == "turtle"


def test_provenance_is_exported(evaluator):
    result = evaluator.evaluate(FIXTURES / "individuals.ttl")
    kinds = {p.iri.rsplit("#", 1)[-1]: p.kind for p in result.provenance if p.included}
    assert kinds["Pun"] == "both"


def test_metric_failure_is_unavailable_not_zero(evaluator, monkeypatch):
    """Spec section 12: execution failures must never masquerade as a 0 score."""
    from wiseowl.metrics import connection

    def boom(*_args, **_kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(connection, "evaluate", boom)
    result = evaluator.evaluate(FIXTURES / "two_connected.ttl")
    assert result.metrics["connection"].status is MetricStatus.UNAVAILABLE
    assert "synthetic failure" in result.metrics["connection"].reason
    assert result.overall_score is None


def test_non_paper_faithful_profile_is_flagged(caplog):
    OntologyEvaluator("experimental", device="cpu", embedder=MockEmbedder())
    assert any("not paper-faithful" in r.message for r in caplog.records)


def test_run_bundle_written(evaluator, tmp_path):
    result = evaluator.evaluate(FIXTURES / "fully_documented.ttl", run_dir=tmp_path)
    base = tmp_path / result.manifest.run_id
    expected = {
        "config.yaml",
        "manifest.json",
        "metrics.json",
        "entities.csv",
        "diagnostics.json",
        "report.md",
    }
    assert {p.name for p in base.iterdir()} == expected
    assert json.loads((base / "metrics.json").read_text())["overall_score"] is not None


def test_json_schema_is_machine_readable():
    schema = EvaluationResult.json_schema()
    assert schema["type"] == "object"
    assert "metrics" in schema["properties"]

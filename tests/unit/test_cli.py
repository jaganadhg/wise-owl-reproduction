from __future__ import annotations

import json

import pytest
from tests.conftest import FIXTURES, MockEmbedder
from typer.testing import CliRunner

from wiseowl.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_bert(monkeypatch):
    """Keep the CLI tests fast: never load the real model."""
    import wiseowl.evaluator as ev

    monkeypatch.setattr(ev.OntologyEvaluator, "embedder", property(lambda self: MockEmbedder()))


def test_evaluate_prints_four_scores_and_overall():
    res = runner.invoke(app, ["evaluate", str(FIXTURES / "restrictions.ttl"), "--device", "cpu"])
    assert res.exit_code == 0, res.output
    for title in ("Well-Described", "Well-Defined", "Connection", "Hierarchical Breadth"):
        assert title in res.output
    assert "Overall" in res.output
    assert "not evidence of logical consistency" in res.output


def test_evaluate_json_output():
    res = runner.invoke(
        app, ["evaluate", str(FIXTURES / "two_connected.ttl"), "--json", "--device", "cpu"]
    )
    assert res.exit_code == 0
    data = json.loads(res.output)
    assert data["metrics"]["connection"]["score"] == pytest.approx(7.689065, abs=1e-5)


def test_evaluate_writes_a_run_bundle(tmp_path):
    res = runner.invoke(
        app,
        [
            "evaluate",
            str(FIXTURES / "fully_documented.ttl"),
            "--output",
            str(tmp_path),
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0
    runs = list(tmp_path.iterdir())
    assert len(runs) == 1
    assert (runs[0] / "report.md").exists()


def test_evaluate_reports_malformed_rdf_cleanly():
    res = runner.invoke(app, ["evaluate", str(FIXTURES / "malformed.ttl")])
    assert res.exit_code == 1
    assert "error:" in res.output


def test_inspect():
    res = runner.invoke(app, ["inspect", str(FIXTURES / "restrictions.ttl")])
    assert res.exit_code == 0
    assert "restrictions" in res.output
    assert "triples" in res.output


def test_compare_shows_deltas():
    res = runner.invoke(
        app,
        [
            "compare",
            str(FIXTURES / "disconnected.ttl"),
            str(FIXTURES / "two_connected.ttl"),
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0
    assert "delta" in res.output
    assert "+7.69" in res.output


def test_validate_config_accepts_the_baseline():
    res = runner.invoke(app, ["validate-config", "configs/paper_faithful.yaml"])
    assert res.exit_code == 0
    assert "paper-faithful True" in res.output


def test_validate_config_warns_on_experimental():
    res = runner.invoke(app, ["validate-config", "configs/experimental.yaml"])
    assert res.exit_code == 0
    assert "not comparable to the paper" in res.output


def test_validate_config_rejects_bad_yaml(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("profile: x\npredicates: nope.yaml\n")
    res = runner.invoke(app, ["validate-config", str(bad)])
    assert res.exit_code == 1
    assert "invalid" in res.output


def test_benchmark_requires_a_target():
    res = runner.invoke(app, ["benchmark"])
    assert res.exit_code == 2
    assert "available:" in res.output


def test_benchmark_rejects_unknown_key():
    res = runner.invoke(app, ["benchmark", "--ontology", "nope"])
    assert res.exit_code == 2


def test_schema_command_emits_json():
    res = runner.invoke(app, ["schema"])
    assert res.exit_code == 0
    assert json.loads(res.output)["type"] == "object"

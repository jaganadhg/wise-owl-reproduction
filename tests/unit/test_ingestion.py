from __future__ import annotations

import gzip

import pytest
from tests.conftest import FIXTURES

from wiseowl.exceptions import IngestionError, UnsupportedFormatError
from wiseowl.ingestion import detect_format, load_graph, to_turtle


def test_turtle_detected_by_content():
    assert detect_format(FIXTURES / "fully_documented.ttl") == "turtle"


def test_rdfxml_detected_by_content(tmp_path):
    # .owl must NOT be assumed to be RDF/XML - content decides.
    p = tmp_path / "onto.owl"
    p.write_text(
        '<?xml version="1.0"?><rdf:RDF '
        'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"></rdf:RDF>'
    )
    assert detect_format(p) == "xml"


def test_owl_extension_holding_turtle(tmp_path):
    p = tmp_path / "onto.owl"
    p.write_text("@prefix : <http://e.org/> .\n:A a <http://www.w3.org/2002/07/owl#Class> .\n")
    assert detect_format(p) == "turtle"
    assert load_graph(p).triples == 1


def test_ntriples_detected(tmp_path):
    p = tmp_path / "onto.nt"
    p.write_text("<http://e.org/A> <http://e.org/p> <http://e.org/B> .\n")
    assert detect_format(p) == "nt"


def test_jsonld_with_local_context(tmp_path):
    p = tmp_path / "onto.jsonld"
    p.write_text(
        '{"@context": {"ex": "http://e.org/"}, "@id": "ex:A", '
        '"@type": "http://www.w3.org/2002/07/owl#Class"}'
    )
    assert detect_format(p) == "json-ld"
    assert load_graph(p).triples == 1


def test_gzip_turtle(tmp_path):
    p = tmp_path / "onto.ttl.gz"
    with gzip.open(p, "wt") as fh:
        fh.write("@prefix : <http://e.org/> .\n:A a <http://www.w3.org/2002/07/owl#Class> .\n")
    assert load_graph(p).triples == 1


@pytest.mark.parametrize(
    "text",
    [
        "Prefix(:=<http://e.org/>)\nOntology(<http://e.org/o>\n  Declaration(Class(:A))\n)",
        "Ontology: <http://e.org/o>\n\nClass: A\n",
        "format-version: 1.2\n\n[Term]\nid: GO:0000001\n",
    ],
    ids=["functional", "manchester", "obo"],
)
def test_unsupported_syntaxes_diagnose_clearly(tmp_path, text):
    p = tmp_path / "onto.owl"
    p.write_text(text)
    with pytest.raises(UnsupportedFormatError) as exc:
        detect_format(p)
    assert "convert" in str(exc.value).lower()


def test_malformed_rdf_raises():
    with pytest.raises(IngestionError, match="failed to parse"):
        load_graph(FIXTURES / "malformed.ttl")


def test_missing_file_raises(tmp_path):
    with pytest.raises(IngestionError, match="not found"):
        load_graph(tmp_path / "nope.ttl")


def test_empty_graph_warns_not_raises():
    loaded = load_graph(FIXTURES / "empty.ttl")
    assert loaded.triples == 0
    assert any("no triples" in w for w in loaded.warnings)


def test_empty_graph_strict_raises():
    with pytest.raises(IngestionError):
        load_graph(FIXTURES / "empty.ttl", strict=True)


def test_imports_not_resolved_by_default(tmp_path):
    p = tmp_path / "onto.ttl"
    p.write_text(
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .\n"
        "<http://e.org/o> a owl:Ontology ; owl:imports <http://example.invalid/x.owl> .\n"
    )
    loaded = load_graph(p)
    assert loaded.imports == ("http://example.invalid/x.owl",)
    assert loaded.unresolved_imports == loaded.imports
    assert any("NOT resolved" in w for w in loaded.warnings)


def test_language_tags_and_typed_literals_preserved():
    loaded = load_graph(FIXTURES / "multilingual.ttl")
    langs = {o.language for _s, _p, o in loaded.graph if hasattr(o, "language") and o.language}
    assert {"en", "nl", "ja", "de"} <= langs


def test_to_turtle_roundtrips():
    loaded = load_graph(FIXTURES / "fully_documented.ttl")
    text = to_turtle(loaded)
    assert "@prefix" in text

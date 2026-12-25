"""Property-based invariants (Hypothesis).

These assert the laws the methodology must obey for *any* input graph, not just
the hand-picked fixtures.
"""

from __future__ import annotations

import random

from hypothesis import HealthCheck, given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st
from rdflib import OWL, RDF, RDFS, Graph, Literal, URIRef
from tests.conftest import EX, MockEmbedder, graph_to_loaded

from wiseowl.extraction import GraphIndex
from wiseowl.metrics import connection, hierarchical_breadth, well_defined, well_described
from wiseowl.models import MetricStatus

PROFILE = hyp_settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

names = st.integers(min_value=0, max_value=12).map(lambda i: f"C{i}")
predicates = st.integers(min_value=0, max_value=6).map(lambda i: f"p{i}")


@st.composite
def ontologies(draw):
    """Random small ontologies: classes, subclass edges, object properties, labels."""
    classes = draw(st.lists(names, min_size=1, max_size=12, unique=True))
    subclass = draw(
        st.lists(st.tuples(st.sampled_from(classes), st.sampled_from(classes)), max_size=16)
    )
    relations = draw(
        st.lists(
            st.tuples(st.sampled_from(classes), predicates, st.sampled_from(classes)),
            max_size=16,
        )
    )
    labelled = draw(st.lists(st.sampled_from(classes), max_size=12, unique=True))
    defined = draw(st.lists(st.sampled_from(classes), max_size=12, unique=True))
    return classes, subclass, relations, labelled, defined


def build(spec, *, shuffle: bool = False, duplicate: bool = False) -> Graph:
    classes, subclass, relations, labelled, defined = spec
    triples = []
    for c in classes:
        triples.append((URIRef(EX + c), RDF.type, OWL.Class))
    for child, parent in subclass:
        triples.append((URIRef(EX + child), RDFS.subClassOf, URIRef(EX + parent)))
    for p in {p for _s, p, _o in relations}:
        triples.append((URIRef(EX + p), RDF.type, OWL.ObjectProperty))
    for s, p, o in relations:
        triples.append((URIRef(EX + s), URIRef(EX + p), URIRef(EX + o)))
    for c in labelled:
        triples.append((URIRef(EX + c), RDFS.label, Literal(f"Label {c}")))
    for c in defined:
        triples.append((URIRef(EX + c), RDFS.comment, Literal(f"A definition of {c} for tests.")))
    if duplicate:
        triples = triples + triples
    if shuffle:
        random.Random(1234).shuffle(triples)
    g = Graph()
    for t in triples:
        g.add(t)
    return g


def score_all(graph: Graph, settings, embedder=None):
    idx = GraphIndex.build(graph_to_loaded(graph), settings)
    return {
        "well_described": well_described.evaluate(idx, settings),
        "well_defined": well_defined.evaluate(idx, settings, embedder or MockEmbedder()),
        "connection": connection.evaluate(idx, settings),
        "hierarchical_breadth": hierarchical_breadth.evaluate(idx, settings),
    }


@PROFILE
@given(spec=ontologies())
def test_all_scores_within_zero_to_ten(spec, settings):
    for name, result in score_all(build(spec), settings).items():
        if result.status is MetricStatus.UNAVAILABLE:
            assert result.score is None, name
            continue
        assert 0.0 <= result.score <= 10.0, (name, result.score)


@PROFILE
@given(spec=ontologies())
def test_evaluation_is_deterministic(spec, settings):
    graph = build(spec)
    first = {k: v.score for k, v in score_all(graph, settings).items()}
    second = {k: v.score for k, v in score_all(graph, settings).items()}
    assert first == second


@PROFILE
@given(spec=ontologies())
def test_duplicate_triples_do_not_change_scores(spec, settings):
    plain = {k: v.score for k, v in score_all(build(spec), settings).items()}
    doubled = {k: v.score for k, v in score_all(build(spec, duplicate=True), settings).items()}
    assert plain == doubled


@PROFILE
@given(spec=ontologies())
def test_triple_order_does_not_change_scores(spec, settings):
    plain = {k: v.score for k, v in score_all(build(spec), settings).items()}
    shuffled = {k: v.score for k, v in score_all(build(spec, shuffle=True), settings).items()}
    assert plain == shuffled


@PROFILE
@given(spec=ontologies())
def test_serialization_roundtrip_does_not_change_scores(spec, settings):
    graph = build(spec)
    reparsed = Graph()
    reparsed.parse(data=graph.serialize(format="turtle"), format="turtle")
    before = {k: v.score for k, v in score_all(graph, settings).items()}
    after = {k: v.score for k, v in score_all(reparsed, settings).items()}
    assert before == after


@PROFILE
@given(spec=ontologies())
def test_hierarchy_terminates_on_any_graph_including_cycles(spec, settings):
    """Cyclic subclass graphs must terminate, never recurse, never raise."""
    result = hierarchical_breadth.evaluate(
        GraphIndex.build(graph_to_loaded(build(spec)), settings), settings
    )
    assert result.components["max_depth"] >= 0
    assert result.details["cycle_count"] >= 0


@PROFILE
@given(spec=ontologies())
def test_missing_data_never_raises(spec, settings):
    """Entities with no label, no definition and no links must score, not crash."""
    classes, subclass, relations, _labelled, _defined = spec
    stripped = (classes, subclass, relations, [], [])
    results = score_all(build(stripped), settings)
    assert results["well_defined"].score == 0.0
    assert results["well_described"].score == 0.0


@PROFILE
@given(
    cosines=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False), min_size=1, max_size=40
    )
)
def test_normalized_relevance_is_a_probability(cosines, settings):
    import numpy as np

    out = well_defined.normalize_relevance(np.asarray(cosines), settings.well_defined.normalization)
    assert np.all(np.isfinite(out))
    assert np.all(out >= 0.0) and np.all(out <= 1.0)


@PROFILE
@given(text=st.text(max_size=300))
def test_adequacy_components_are_bounded(text, settings):
    adq = well_defined.adequacy(text, settings.well_defined.adequacy)
    assert 0.0 <= adq.completeness <= 1.0
    assert 0.0 <= adq.quality <= 1.0
    assert 0.0 <= adq.adequacy <= 1.0
    assert adq.meaningful_token_count <= adq.token_count

from __future__ import annotations

from wiseowl.extraction import local_name

EX = "http://example.org/onto#"


def test_empty_ontology_has_no_entities(index):
    assert index("empty").n == 0


def test_single_class(index):
    idx = index("one_undocumented_class")
    assert idx.n == 1
    assert idx.entities == (EX + "Alpha",)


def test_subclassof_endpoints_admitted(index):
    """[A] Both endpoints of rdfs:subClassOf join C, declared or not."""
    idx = index("subclass_chain")
    assert idx.n == 6


def test_individuals_require_a_class_in_C(index):
    """B-ENT-02: owl:NamedIndividual alone does not admit an individual."""
    idx = index("individuals")
    assert EX + "car1" in idx.individuals
    assert EX + "orphan" not in idx.entities
    excluded = {p.iri for p in idx.provenance if not p.included}
    assert EX + "orphan" in excluded


def test_punning_counted_once(index):
    """B-ENT-03: a resource that is both class and individual appears once in E."""
    idx = index("individuals")
    pun = EX + "Pun"
    assert pun in idx.classes and pun in idx.individuals
    assert idx.entities.count(pun) == 1
    assert next(p.kind for p in idx.provenance if p.iri == pun) == "both"


def test_blank_nodes_excluded(index):
    """B-ENT-01: anonymous class expressions are structure, not entities."""
    idx = index("anonymous_classes")
    assert idx.n == 3
    assert all(e.startswith("http") for e in idx.entities)


def test_skos_concepts_admitted(index):
    assert index("skos_concepts").n == 2


def test_entities_sorted_deterministically(index):
    idx = index("ten_of_seven_documented")
    assert list(idx.entities) == sorted(idx.entities)


def test_provenance_explains_inclusion(index):
    idx = index("subclass_chain")
    prov = {p.iri: p for p in idx.provenance if p.included}
    assert "rdf:type owl:Class" in prov[EX + "L0"].reasons


def test_restriction_edge_extracted(index):
    idx = index("restrictions")
    assert len(idx.restrictions) == 1
    edge = idx.restrictions[0]
    assert edge.owner == EX + "Whole"
    assert edge.filler == EX + "Part"
    assert edge.kind == "someValuesFrom"


def test_self_subclass_edge_removed(index):
    assert index("self_subclass").hierarchy == ()


def test_equivalent_class_makes_a_two_cycle(index):
    edges = index("equivalent_classes").hierarchy
    assert {(e.parent, e.child) for e in edges} == {
        (EX + "Alpha", EX + "First"),
        (EX + "First", EX + "Alpha"),
    }
    assert all(e.provenance == "equivalent_class" for e in edges)


def test_intersection_members_become_parents(index):
    edges = index("intersection").hierarchy
    assert {(e.parent, e.child) for e in edges} == {
        (EX + "Alpha", EX + "Hybrid"),
        (EX + "Beta", EX + "Hybrid"),
    }


def test_heuristic_edges_are_tagged(index):
    edges = index("restrictions").hierarchy
    assert [e.provenance for e in edges] == ["restriction"]


def test_duplicate_triples_collapse(index):
    """B-CONN-03: RDF graphs are sets."""
    a, b = index("duplicate_triples"), index("two_connected")
    assert a.n == b.n == 2


def test_label_priority_prefers_skos(index):
    idx = index("fully_documented")
    assert idx.preferred_label(EX + "Beta") == "Beta"


def test_label_falls_back_to_local_name(index):
    """B-DEF-01."""
    assert index("definitions_no_labels").preferred_label(EX + "Alpha") == "Alpha"


def test_language_preference(index):
    idx = index("multilingual")
    assert idx.preferred_label(EX + "Alpha") == "Alpha"
    # No English available -> fall back to what exists.
    assert idx.preferred_label(EX + "Beta") == "Beta"


def test_definition_concatenation_is_deterministic(index):
    idx = index("multiple_annotations")
    text = idx.definition_text(EX + "Alpha")
    # skos:definition precedes rdfs:comment in the configured order (B-DEF-03).
    assert text == "The first letter. First."
    assert idx.definition_text(EX + "Alpha") == text


def test_label_alone_is_not_a_definition(index):
    assert index("labels_no_definitions").definition_text(EX + "Alpha") == ""


def test_object_property_discovery(index):
    idx = index("two_connected")
    assert idx.object_properties == frozenset({EX + "relatesTo"})


def test_structural_predicates_excluded(index):
    """rdf:type, rdfs:subClassOf and restriction machinery never become P_obj."""
    props = index("restrictions").object_properties
    assert props == frozenset({EX + "hasPart"})


def test_local_name():
    assert local_name("http://e.org/onto#Alpha") == "Alpha"
    assert local_name("http://e.org/onto/Alpha") == "Alpha"
    assert local_name("Alpha") == "Alpha"

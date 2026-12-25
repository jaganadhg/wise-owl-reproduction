"""Per-metric unit tests covering the specification's required cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wiseowl.config import NormalizationSettings
from wiseowl.metrics import connection, hierarchical_breadth, well_defined, well_described
from wiseowl.models import MetricStatus

EX = "http://example.org/onto#"


# ==========================================================================
# Metric 1 - Well-Described
# ==========================================================================
class TestWellDescribed:
    def test_empty_ontology_is_unavailable_not_zero(self, index, settings):
        """B-GEN-01: no silent division by zero, no silent zero score."""
        result = well_described.evaluate(index("empty"), settings)
        assert result.status is MetricStatus.UNAVAILABLE
        assert result.score is None
        assert "N = 0" in (result.reason or "")

    def test_one_undocumented_class(self, index, settings):
        result = well_described.evaluate(index("one_undocumented_class"), settings)
        assert result.score == 0.0
        assert result.details["undocumented_entities"] == (EX + "Alpha",)

    def test_fully_documented(self, index, settings):
        assert well_described.evaluate(index("fully_documented"), settings).score == 10.0

    def test_labels_without_definitions_still_described(self, index, settings):
        assert well_described.evaluate(index("labels_no_definitions"), settings).score == 10.0

    def test_definitions_without_labels_still_described(self, index, settings):
        assert well_described.evaluate(index("definitions_no_labels"), settings).score == 10.0

    def test_multiple_annotations_do_not_raise_the_score(self, index, settings):
        """[A] isDescribed is Boolean."""
        result = well_described.evaluate(index("multiple_annotations"), settings)
        assert result.score == 10.0
        assert result.components["documented"] == 1

    def test_custom_annotation_property(self, index, settings):
        """[A] predicates declared owl:AnnotationProperty qualify."""
        result = well_described.evaluate(index("custom_annotation"), settings)
        assert result.score == 5.0  # Alpha described, Beta not
        assert EX + "houseNote" in result.details["declared_annotation_properties"]

    def test_skosxl_literal_form_resolved(self, index, settings):
        """[A] SKOS-XL text lives on skosxl:literalForm; a label with none is empty."""
        result = well_described.evaluate(index("skosxl"), settings)
        assert result.score == 5.0  # Alpha has a literalForm, Beta's label has none
        assert result.details["undocumented_entities"] == (EX + "Beta",)

    def test_multilingual_counts_once(self, index, settings):
        assert well_described.evaluate(index("multilingual"), settings).score == 10.0

    def test_empty_literals_do_not_count(self, index, settings):
        """B-DESC-02: Alpha/Beta have labels, so both are still described."""
        result = well_described.evaluate(index("missing_definition"), settings)
        preds = {e["iri"]: e["predicates"] for e in result.details["entities"]}
        assert not any("definition" in p for p in preds[EX + "Alpha"])

    def test_predicate_coverage_reported(self, index, settings):
        result = well_described.evaluate(index("ten_of_seven_documented"), settings)
        assert (
            result.details["predicate_coverage"]["http://www.w3.org/2000/01/rdf-schema#label"] == 7
        )


# ==========================================================================
# Metric 2 - Well-Defined
# ==========================================================================
class TestWellDefined:
    def test_empty_ontology_unavailable(self, index, settings):
        result = well_defined.evaluate(index("empty"), settings)
        assert result.status is MetricStatus.UNAVAILABLE

    def test_cross_encoder_backend_replaces_the_cosine(self, index, settings):
        """Category C: a backend exposing score_pairs is used instead of encode.

        Pinned because the two paths are not interchangeable: a cross-encoder
        returns one score per pair and has no vector to take a cosine of, so a
        silent fall-through to `encode` would raise far from here, or worse,
        score with whatever `encode` happened to return.
        """

        class FakeCrossEncoder:
            name = "fake-cross-encoder"
            pooling = None

            def __init__(self):
                self.seen: list[tuple[str, str]] = []

            def score_pairs(self, left, right):
                self.seen = list(zip(left, right, strict=True))
                # Ascending, so normalization has a spread to work with.
                return np.arange(len(left), dtype=np.float64)

            def encode(self, texts):  # must never be reached
                raise AssertionError("cross-encoder path must not call encode()")

        backend = FakeCrossEncoder()
        result = well_defined.evaluate(index("fully_documented"), settings, backend)
        assert result.status is MetricStatus.OK
        assert backend.seen, "score_pairs was never called"
        for label, definition in backend.seen:
            assert label and definition

    def test_tokenizer_drops_punctuation(self):
        assert well_defined.tokenize("A well-formed, user's text.") == [
            "a",
            "well-formed",
            "user's",
            "text",
        ]

    def test_adequacy_saturates_at_target_length(self, settings):
        cfg = settings.well_defined.adequacy
        short = well_defined.adequacy("one two three", cfg)
        long = well_defined.adequacy(" ".join(f"w{i}" for i in range(50)), cfg)
        assert short.completeness == pytest.approx(0.3)
        assert long.completeness == 1.0

    def test_adequacy_quality_is_non_stopword_ratio(self, settings):
        cfg = settings.well_defined.adequacy
        adq = well_defined.adequacy("the of and apple", cfg)
        assert adq.token_count == 4
        assert adq.meaningful_token_count == 1
        assert adq.quality == pytest.approx(0.25)
        assert adq.adequacy == pytest.approx(0.5 * 0.4 + 0.5 * 0.25)

    def test_adequacy_of_empty_text_is_zero(self, settings):
        adq = well_defined.adequacy("   ", settings.well_defined.adequacy)
        assert (adq.completeness, adq.quality, adq.adequacy) == (0.0, 0.0, 0.0)

    def test_zero_variance_cosines_give_half(self, settings):
        """B-DEF-07."""
        out = well_defined.normalize_relevance(
            np.array([0.42, 0.42, 0.42]), settings.well_defined.normalization
        )
        assert out == pytest.approx([0.5, 0.5, 0.5])

    def test_normalization_is_numerically_stable(self):
        cfg = NormalizationSettings()
        out = well_defined.normalize_relevance(np.array([-1.0, 1.0]), cfg)
        assert np.all(np.isfinite(out))
        assert out.min() > 0.0 and out.max() < 1.0

    def test_cosine_rows_handles_zero_vectors(self):
        a = np.array([[0.0, 0.0], [1.0, 0.0]])
        b = np.array([[1.0, 0.0], [1.0, 0.0]])
        assert well_defined.cosine_rows(a, b) == pytest.approx([0.0, 1.0])

    def test_missing_definition_scores_zero_but_counts_in_N(self, index, settings):
        result = well_defined.evaluate(index("labels_no_definitions"), settings)
        assert result.score == 0.0
        assert result.components["total"] == 2
        assert len(result.details["missing_definitions"]) == 2

    def test_entity_without_label_still_scored_via_fallback(self, index, settings, mock_embedder):
        """B-DEF-01: the local-name fallback makes every defined entity eligible."""
        result = well_defined.evaluate(index("definitions_no_labels"), settings, mock_embedder)
        assert result.details["normalization_population"] == 2
        assert result.score > 0

    def test_no_embedder_is_unavailable_not_zero(self, index, settings):
        result = well_defined.evaluate(index("fully_documented"), settings, None)
        assert result.status is MetricStatus.UNAVAILABLE
        assert "embedding backend" in (result.reason or "")

    def test_combine_scores_requires_entities(self):
        with pytest.raises(ValueError, match="at least one"):
            well_defined.combine_scores([])

    def test_diagnostics_are_returned(self, index, settings, mock_embedder):
        result = well_defined.evaluate(index("fully_documented"), settings, mock_embedder)
        row = result.details["entities"][0]
        assert set(row) >= {
            "label",
            "definition",
            "cosine",
            "relevance",
            "token_count",
            "meaningful_token_count",
            "completeness",
            "adequacy",
            "score",
            "flags",
        }


# ==========================================================================
# Metric 3 - Connection
# ==========================================================================
class TestConnection:
    def test_empty_ontology_unavailable(self, index, settings):
        assert connection.evaluate(index("empty"), settings).status is MetricStatus.UNAVAILABLE

    def test_disconnected_entities_score_zero(self, index, settings):
        result = connection.evaluate(index("disconnected"), settings)
        assert result.score == 0.0
        assert result.components["coverage"] == 0.0
        assert len(result.details["isolated_entities"]) == 3

    def test_repeated_predicate_does_not_raise_diversity(self, index, settings):
        result = connection.evaluate(index("repeated_predicates"), settings)
        # A: out=3 -> 1 distinct predicate; B/C/D: in=1 -> 1 distinct predicate
        rows = {e["iri"]: e for e in result.details["entities"]}
        assert rows[EX + "A"]["degree"] == 3
        assert rows[EX + "A"]["distinct_predicates"] == 1
        assert result.components["diversity"] == pytest.approx(0.2)

    def test_six_predicates_saturate_diversity(self, index, settings):
        rows = {
            e["iri"]: e
            for e in connection.evaluate(index("six_predicates"), settings).details["entities"]
        }
        assert rows[EX + "Hub"]["distinct_predicates"] == 6
        assert rows[EX + "Hub"]["diversity_term"] == 1.0

    def test_eleven_links_saturate_richness(self, index, settings):
        rows = {
            e["iri"]: e
            for e in connection.evaluate(index("eleven_links"), settings).details["entities"]
        }
        assert rows[EX + "Hub"]["degree"] == 11
        assert rows[EX + "Hub"]["richness_term"] == 1.0
        # degree 10 is the exact saturation point of log_11(d+1)
        assert min(math.log1p(10) / math.log(11), 1.0) == pytest.approx(1.0)

    def test_restriction_derived_relationship_counted_once(self, index, settings):
        """B-CONN-05: one logical edge, not one per structural RDF triple."""
        result = connection.evaluate(index("restrictions"), settings)
        assert result.details["restriction_derived_relationships"] == 1
        rows = {e["iri"]: e for e in result.details["entities"]}
        assert rows[EX + "Whole"]["outgoing"] == 1
        assert rows[EX + "Part"]["incoming"] == 1
        assert result.components["coverage"] == 1.0

    def test_duplicate_triples_do_not_change_the_score(self, index, settings):
        a = connection.evaluate(index("duplicate_triples"), settings)
        b = connection.evaluate(index("two_connected"), settings)
        assert a.score == pytest.approx(b.score)

    def test_annotation_predicates_never_count_as_connections(self, index, settings):
        result = connection.evaluate(index("fully_documented"), settings)
        assert result.score == 0.0
        assert result.details["object_property_count"] == 0


# ==========================================================================
# Metric 4 - Hierarchical Breadth
# ==========================================================================
class TestHierarchy:
    def test_no_hierarchy_scores_zero_with_a_reason(self, index, settings):
        result = hierarchical_breadth.evaluate(index("disconnected"), settings)
        assert result.score == 0.0
        assert result.reason == "no hierarchy edges found"

    def test_subclass_chain_depth_in_edges(self, index, settings):
        """B-HIER-01: six nodes in a chain = depth 5 edges."""
        result = hierarchical_breadth.evaluate(index("subclass_chain"), settings)
        assert result.components["max_depth"] == 5
        assert result.components["mean_breadth"] == pytest.approx(1.0)
        # depth_norm 1.0, breadth_norm 1/3 -> raw 6.667 -> half-up 7
        assert result.score == 7.0
        assert result.details["root_count"] == 1
        assert result.details["leaf_count"] == 1

    def test_depth_in_nodes_is_one_more(self, index, settings):
        nodes = settings.model_copy(
            update={"hierarchy": settings.hierarchy.model_copy(update={"depth_unit": "nodes"})}
        )
        result = hierarchical_breadth.evaluate(index("subclass_chain"), nodes)
        assert result.components["max_depth"] == 6

    def test_multiple_inheritance(self, index, settings):
        result = hierarchical_breadth.evaluate(index("multiple_inheritance"), settings)
        assert result.components["max_depth"] == 2
        # Top->{A,B}, A->{C}, B->{C}: mean children = (2+1+1)/3
        assert result.components["mean_breadth"] == pytest.approx(4 / 3)
        assert result.details["root_count"] == 1

    def test_circular_hierarchy_terminates_and_condenses(self, index, settings):
        """B-HIER-02: one SCC contributes one level."""
        result = hierarchical_breadth.evaluate(index("circular_hierarchy"), settings)
        assert result.details["cycle_count"] == 1
        assert result.components["max_depth"] == 0
        assert result.components["mean_breadth"] == pytest.approx(1.0)
        assert result.details["root_count"] == 0

    def test_self_subclass_leaves_no_hierarchy(self, index, settings):
        result = hierarchical_breadth.evaluate(index("self_subclass"), settings)
        assert result.components["max_depth"] == 0
        assert result.details["cycle_count"] == 0

    def test_restriction_edges_are_separated_from_asserted_ones(self, index, settings):
        """B-HIER-03."""
        result = hierarchical_breadth.evaluate(index("restrictions"), settings)
        assert result.details["direct_subclass_edges"] == 0
        assert result.details["heuristic_edges"] == 1
        assert result.details["edge_provenance"]["restriction"] == 1

    def test_heuristic_edges_can_be_switched_off(self, index, settings):
        off = settings.model_copy(
            update={
                "hierarchy": settings.hierarchy.model_copy(
                    update={"include_heuristic_edges": False}
                )
            }
        )
        from tests.conftest import FIXTURES

        from wiseowl.extraction import GraphIndex
        from wiseowl.ingestion import load_graph

        idx = GraphIndex.build(load_graph(FIXTURES / "restrictions.ttl"), off)
        assert hierarchical_breadth.evaluate(idx, off).components["max_depth"] == 0

    def test_rounding_is_half_up(self, balanced_index, settings):
        """B-HIER-06: raw 5.0 must round to 5, not to 4 (banker's)."""
        # depth 1, breadth 3 -> depth_norm 0.2, breadth_norm 1.0 -> raw 6.0
        result = hierarchical_breadth.evaluate(balanced_index(1, 3), settings)
        assert result.components["raw_score"] == pytest.approx(6.0)
        assert result.score == 6.0

    def test_disconnected_components_counted(self, index, settings):
        result = hierarchical_breadth.evaluate(index("intersection"), settings)
        assert result.details["connected_components"] == 1

    def test_scores_stay_in_range(self, balanced_index, settings):
        result = hierarchical_breadth.evaluate(balanced_index(6, 4), settings)
        assert result.components["max_depth"] == 6
        assert result.components["mean_breadth"] == pytest.approx(4.0)
        assert result.score == 10.0


def test_row_scores_match_combine_scores(index, settings, mock_embedder):
    """The per-row arithmetic in evaluate() must agree with combine_scores.

    evaluate() inlines the weighting so each DefinedEntity is built once; this
    pins that copy to the authoritative implementation.
    """
    result = well_defined.evaluate(index("fully_documented"), settings, mock_embedder)
    rows = result.details["entities"]
    expected = well_defined.combine_scores(
        [
            well_defined.EntityScores(
                relevance=r["relevance"],
                adequacy=r["adequacy"],
                has_definition=r["definition"] is not None,
            )
            for r in rows
        ],
        relevance_weight=settings.well_defined.relevance_weight,
        adequacy_weight=settings.well_defined.adequacy_weight,
    )
    assert [r["score"] for r in rows] == pytest.approx(list(expected.per_entity))
    assert result.score == pytest.approx(expected.score)


def test_external_targets_flag_filters_both_directions(index, settings):
    """B-CONN-04 is about edges crossing the entity-set boundary, either way.

    Filtering only outgoing edges would leave an entity "connected" purely by a
    link from a non-entity subject, which is the shape that produced D-1.
    """
    local = settings.model_copy(
        update={
            "connection": settings.connection.model_copy(update={"count_external_targets": False})
        }
    )
    idx = index("external_targets")
    rows = connection.evaluate(idx, local).details["entities"]
    for row in rows:
        assert row["incoming"] == 0, f"{row['iri']} kept an edge from a non-entity subject"

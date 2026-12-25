from __future__ import annotations

import pytest

from wiseowl.config import expand_curie, load_settings
from wiseowl.exceptions import ConfigError


def test_paper_faithful_profile_is_paper_faithful():
    assert load_settings("paper_faithful").is_paper_faithful


def test_experimental_profile_is_not():
    assert not load_settings("experimental").is_paper_faithful


def test_swapping_the_embedding_model_is_not_paper_faithful():
    """The paper names bert-base-uncased [A], so another model is category C.

    Guarded because the swap is a one-line override that otherwise leaves the
    profile name, and therefore every report header, claiming fidelity.
    """
    swapped = load_settings(
        "paper_faithful", overrides={"well_defined.model": "thenlper/gte-small"}
    )
    assert swapped.well_defined.model == "thenlper/gte-small"
    assert not swapped.is_paper_faithful


def test_cross_encoder_relevance_is_not_paper_faithful():
    """The paper compares two embeddings; a cross-encoder is a different method.

    Guarded alongside the model check so neither route can quietly produce a
    report header that still claims fidelity.
    """
    swapped = load_settings(
        "paper_faithful",
        overrides={"well_defined.cross_encoder": "cross-encoder/ms-marco-MiniLM-L-4-v2"},
    )
    assert not swapped.is_paper_faithful


def test_zero_shot_relevance_is_not_paper_faithful():
    """A classifier answering a written question is not the paper's cosine."""
    swapped = load_settings(
        "paper_faithful",
        overrides={
            "well_defined.zero_shot_model": "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
        },
    )
    assert not swapped.is_paper_faithful


def test_varying_pooling_stays_paper_faithful():
    """Pooling is unspecified (B-DEF-04), so changing it is a category B ablation."""
    assert load_settings(
        "paper_faithful", overrides={"well_defined.pooling": "cls"}
    ).is_paper_faithful


def test_paper_constants_match_the_paper(settings):
    assert settings.well_defined.relevance_weight == 0.4
    assert settings.well_defined.adequacy_weight == 0.6
    assert settings.well_defined.model == "bert-base-uncased"
    assert settings.well_defined.batch_size == 64
    assert settings.well_defined.max_length == 128
    assert settings.connection.coverage_weight == 0.7
    assert settings.connection.diversity_weight == 0.2
    assert settings.connection.richness_weight == 0.1
    assert settings.connection.diversity_target == 5
    assert settings.connection.richness_log_base == 11
    assert settings.hierarchy.target_depth == 5
    assert settings.hierarchy.target_breadth == 3


def test_config_hash_is_stable_and_sensitive():
    a = load_settings("paper_faithful")
    b = load_settings("paper_faithful")
    c = load_settings("paper_faithful", overrides={"hierarchy.target_depth": 7})
    assert a.config_hash() == b.config_hash()
    assert a.config_hash() != c.config_hash()


def test_unknown_key_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("profile: x\npredicates: predicates.yaml\nnonsense: 1\n")
    with pytest.raises(ConfigError):
        load_settings(bad)


def test_missing_profile_raises():
    with pytest.raises(ConfigError, match="not found"):
        load_settings("does-not-exist")


def test_curie_expansion():
    ns = {"rdfs": "http://www.w3.org/2000/01/rdf-schema#"}
    assert expand_curie("rdfs:label", ns) == "http://www.w3.org/2000/01/rdf-schema#label"
    assert expand_curie("http://e.org/x", ns) == "http://e.org/x"
    with pytest.raises(ConfigError):
        expand_curie("nope:x", ns)


def test_paper_named_predicates_are_marked(settings):
    paper = settings.predicates.paper_described_iris
    assert "http://www.w3.org/2000/01/rdf-schema#label" in paper
    assert "http://purl.obolibrary.org/obo/IAO_0000115" not in paper  # B-DESC-01


def test_annotation_predicates_are_excluded_from_connection(settings):
    excluded = settings.predicates.connection_excluded
    assert "http://www.w3.org/2000/01/rdf-schema#label" in excluded
    assert "http://www.w3.org/1999/02/22-rdf-syntax-ns#type" in excluded
    assert "http://www.w3.org/2000/01/rdf-schema#subClassOf" in excluded
    assert "http://www.w3.org/2002/07/owl#someValuesFrom" in excluded


def test_profile_accepted_by_name_and_by_path(tmp_path):
    by_name = load_settings("paper_faithful")
    by_path = load_settings("configs/paper_faithful.yaml")
    assert by_name.config_hash() == by_path.config_hash()


def test_relative_path_is_not_silently_rewritten_to_configs():
    """A path that does not exist must fail, not fall back to configs/<name>."""
    with pytest.raises(ConfigError, match="not found"):
        load_settings("nowhere/paper_faithful.yaml")


@pytest.mark.parametrize(
    "override",
    [
        {"ingestion.reasoning": "owlrl"},
        {"experimental.sentence_model": "all-MiniLM-L6-v2"},
        {"experimental.adaptive_targets": True},
    ],
)
def test_unimplemented_extensions_are_rejected(override):
    """These are schema-only extension points; accepting one would be a silent no-op."""
    with pytest.raises(ConfigError, match="not implemented"):
        load_settings("paper_faithful", overrides=override)


def test_remote_imports_are_a_separate_switch_from_follow_imports():
    """Resolving owl:imports must not by itself authorise network fetches."""
    s = load_settings("paper_faithful", overrides={"ingestion.follow_imports": True})
    assert s.ingestion.follow_imports is True
    assert s.ingestion.allow_remote_imports is False

"""Real bert-base-uncased integration tests. Marked slow; excluded from `make test`."""

from __future__ import annotations

import numpy as np
import pytest
from tests.conftest import FIXTURES

from wiseowl import OntologyEvaluator
from wiseowl.embeddings import BertBackend

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def backend():
    return BertBackend(device="cpu")


def test_model_metadata(backend):
    assert backend.name == "bert-base-uncased"
    assert backend.pooling == "mean"
    assert backend.batch_size == 64
    assert backend.max_length == 128


def test_encoding_shape_and_determinism(backend):
    texts = ["plant leaf", "A leaf is a lateral outgrowth of a plant stem."]
    first = backend.encode(texts)
    second = backend.encode(texts)
    assert first.shape == (2, 768)
    assert np.allclose(first, second)


def test_mask_aware_mean_pooling_ignores_padding(backend):
    """Padding must not dilute the mean: a short text's vector is batch-invariant."""
    alone = backend.encode(["leaf"])
    padded = backend.encode(["leaf", "a much longer sentence about plant anatomy here"])
    assert np.allclose(alone[0], padded[0], atol=1e-5)


def test_cls_pooling_differs_from_mean():
    cls = BertBackend(device="cpu", pooling="cls")
    mean = BertBackend(device="cpu", pooling="mean")
    text = ["a leaf of a plant"]
    assert not np.allclose(cls.encode(text), mean.encode(text), atol=1e-3)


def test_end_to_end_real_model():
    result = OntologyEvaluator(device="cpu").evaluate(FIXTURES / "fully_documented.ttl")
    assert result.overall_score is not None
    assert 0 <= result.well_defined <= 10
    wd = result.metrics["well_defined"]
    assert wd.details["embedding_model"] == "bert-base-uncased"
    assert wd.details["normalization_population"] == 2
    assert all(abs(c) <= 1.0 for c in wd.details["raw_cosines"])


def test_caching_does_not_change_the_normalization_population():
    """B-DEF-06: the cache is an inference optimisation only."""
    cached = OntologyEvaluator(device="cpu", overrides={"runtime.cache_embeddings": True})
    uncached = OntologyEvaluator(device="cpu", overrides={"runtime.cache_embeddings": False})
    a = cached.evaluate(FIXTURES / "multilingual.ttl")
    b = uncached.evaluate(FIXTURES / "multilingual.ttl")
    assert a.well_defined == pytest.approx(b.well_defined, abs=1e-6)

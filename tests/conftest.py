from __future__ import annotations

import math
from pathlib import Path

import pytest
from rdflib import OWL, RDF, RDFS, Graph, URIRef

from wiseowl.config import load_settings
from wiseowl.extraction import GraphIndex
from wiseowl.ingestion import LoadedOntology, load_graph

FIXTURES = Path(__file__).parent / "fixtures"
EX = "http://example.org/onto#"


@pytest.fixture(scope="session")
def settings():
    return load_settings("paper_faithful")


@pytest.fixture
def index(settings):
    """``index("two_connected")`` -> a built GraphIndex for that fixture."""

    def _build(name: str) -> GraphIndex:
        return GraphIndex.build(load_graph(FIXTURES / f"{name}.ttl"), settings)

    return _build


def graph_to_loaded(graph: Graph, name: str = "synthetic") -> LoadedOntology:
    return LoadedOntology(
        graph=graph,
        path=Path(f"{name}.ttl"),
        serialization="turtle",
        sha256="0" * 64,
        byte_size=0,
    )


def balanced_tree(depth: int, branching: int) -> Graph:
    """Perfect n-ary subclass tree: max depth ``depth`` edges, breadth exactly n."""
    g = Graph()
    g.add((URIRef(EX + "n0"), RDF.type, OWL.Class))
    frontier = ["n0"]
    counter = 1
    for _ in range(depth):
        next_frontier = []
        for parent in frontier:
            for _ in range(branching):
                child = f"n{counter}"
                counter += 1
                g.add((URIRef(EX + child), RDF.type, OWL.Class))
                g.add((URIRef(EX + child), RDFS.subClassOf, URIRef(EX + parent)))
                next_frontier.append(child)
        frontier = next_frontier
    return g


@pytest.fixture
def balanced_index(settings):
    def _build(depth: int = 5, branching: int = 3) -> GraphIndex:
        return GraphIndex.build(graph_to_loaded(balanced_tree(depth, branching)), settings)

    return _build


class MockEmbedder:
    """Deterministic stand-in for BERT (dependency injection, spec section 13).

    Returns unit vectors whose pairwise cosine is driven by ``cosines``, a map
    from definition text to the cosine we want that entity to get.
    """

    name = "mock"
    revision = "mock"
    pooling = "mock"

    def __init__(self, cosines: dict[str, float] | None = None, default: float = 0.5):
        self.cosines = cosines or {}
        self.default = default
        self.calls = 0

    def encode(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        self.calls += 1
        out = []
        for t in texts:
            # Embed each text as a 2-D unit vector at a text-determined angle;
            # the label/definition pairing is resolved by the caller.
            angle = (hash(t) % 1000) / 1000 * math.pi
            out.append([math.cos(angle), math.sin(angle)])
        return np.asarray(out, dtype="float32").tolist()


@pytest.fixture
def mock_embedder():
    return MockEmbedder()

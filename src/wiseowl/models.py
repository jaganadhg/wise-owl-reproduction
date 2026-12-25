"""Typed result objects (Pydantic v2).

Scores are kept at full float precision; rounding to two decimals happens only
at presentation. ``S_hier`` is the single exception - the paper's formula
rounds inside the computation.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "ConnectedEntity",
    "DefinedEntity",
    "DescribedEntity",
    "EntityProvenance",
    "EvaluationResult",
    "GraphStats",
    "HierarchyEdge",
    "MetricResult",
    "MetricStatus",
    "RunManifest",
]


class MetricStatus(StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# Per-entity evidence
class EntityProvenance(_Base):
    """Why a resource was admitted to, or kept out of, the entity set E."""

    iri: str
    kind: Literal["class", "individual", "both"]
    included: bool
    reasons: tuple[str, ...]


class DescribedEntity(_Base):
    iri: str
    described: bool
    predicates: tuple[str, ...] = ()


class DefinedEntity(_Base):
    iri: str
    label: str | None
    definition: str | None
    cosine: float | None = None
    relevance: float | None = None
    token_count: int = 0
    meaningful_token_count: int = 0
    completeness: float = 0.0
    quality: float = 0.0
    adequacy: float = 0.0
    score: float = 0.0
    flags: tuple[str, ...] = ()


class ConnectedEntity(_Base):
    iri: str
    incoming: int
    outgoing: int
    degree: int
    distinct_predicates: int
    predicates: tuple[str, ...] = ()
    diversity_term: float = 0.0
    richness_term: float = 0.0


class HierarchyEdge(_Base):
    parent: str
    child: str
    provenance: Literal["subclass", "restriction", "equivalent_class", "intersection"]


class MetricResult(_Base):
    """One metric. ``score`` is ``None`` iff ``status`` is ``unavailable``."""

    name: str
    score: float | None
    status: MetricStatus = MetricStatus.OK
    reason: str | None = None
    components: dict[str, float] = Field(default_factory=dict)
    details: dict[str, Any] = Field(default_factory=dict)
    duration_s: float = 0.0

    @property
    def value(self) -> float:
        if self.score is None:
            raise ValueError(f"{self.name} is unavailable: {self.reason}")
        return self.score


# Run-level
class GraphStats(_Base):
    triples: int = 0
    classes: int = 0
    individuals: int = 0
    entities: int = 0
    object_properties: int = 0
    datatype_properties: int = 0
    annotation_properties: int = 0
    annotations: int = 0
    restrictions: int = 0
    hierarchy_edges: int = 0
    namespaces: dict[str, str] = Field(default_factory=dict)
    ontology_iri: str | None = None
    version_iri: str | None = None
    serialization: str | None = None


class RunManifest(_Base):
    """Everything needed to reproduce a run (spec section 20)."""

    run_id: str
    timestamp: str
    source_path: str
    ontology_sha256: str | None = None
    ontology_version: str | None = None
    git_commit: str | None = None
    python_version: str = ""
    dependency_versions: dict[str, str] = Field(default_factory=dict)
    profile: str = "paper_faithful"
    config_hash: str = ""
    embedding_model: str | None = None
    embedding_model_revision: str | None = None
    pooling: str | None = None
    stopword_version: str | None = None
    seed: int = 0
    device: str = "cpu"
    hardware: dict[str, str] = Field(default_factory=dict)
    batch_size: int | None = None
    normalization: dict[str, Any] = Field(default_factory=dict)
    duration_s: float = 0.0
    peak_memory_mb: float | None = None
    stage_timings: dict[str, float] = Field(default_factory=dict)


DISCLAIMER = (
    "WiseOWL scores measure internal descriptiveness and structure of the RDF/OWL "
    "graph. They are not evidence of logical consistency, factual correctness, or "
    "fitness for any particular business use case."
)


class EvaluationResult(_Base):
    metrics: dict[str, MetricResult]
    stats: GraphStats
    manifest: RunManifest
    provenance: tuple[EntityProvenance, ...] = ()

    # convenience accessors (public API, spec section 13)
    def _score(self, key: str) -> float | None:
        return self.metrics[key].score

    @property
    def well_described(self) -> float | None:
        return self._score("well_described")

    @property
    def well_defined(self) -> float | None:
        return self._score("well_defined")

    @property
    def connection(self) -> float | None:
        return self._score("connection")

    @property
    def hierarchical_breadth(self) -> float | None:
        return self._score("hierarchical_breadth")

    @property
    def overall_score(self) -> float | None:
        """Mean of the four metrics; ``None`` if any is unavailable."""
        scores = [m.score for m in self.metrics.values()]
        if any(s is None for s in scores) or len(scores) != 4:
            return None
        return sum(s for s in scores if s is not None) / 4

    def to_dict(self) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        d["overall_score"] = self.overall_score
        d["disclaimer"] = DISCLAIMER
        return d

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """Machine-readable schema for evaluation results (spec section 13)."""
        return EvaluationResult.model_json_schema()

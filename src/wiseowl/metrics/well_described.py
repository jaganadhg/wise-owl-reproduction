"""Metric 1 - Well-Described (paper Section II-A).

    isDescribed(e) = 1 if a qualifying descriptive annotation exists, else 0
    S_desc = 10 * sum(isDescribed(e)) / N

Boolean per entity: a hundred annotations score the same as one.
"""

from __future__ import annotations

import time
from collections import Counter

from ..config import Settings
from ..extraction import GraphIndex
from ..models import DescribedEntity, MetricResult
from .base import clamp_score, unavailable

NAME = "well_described"


def evaluate(index: GraphIndex, settings: Settings) -> MetricResult:
    started = time.perf_counter()
    n = index.n
    if n == 0:
        return unavailable(NAME, "entity set is empty (N = 0)")

    rows: list[DescribedEntity] = []
    predicate_counts: Counter[str] = Counter()
    documented = 0

    by_entity = index.described_predicates_by_entity()
    for iri in index.entities:
        preds = by_entity.get(iri, ())
        described = bool(preds)
        documented += described  # [A] Boolean, not a count of annotations
        predicate_counts.update(preds)
        rows.append(DescribedEntity(iri=iri, described=described, predicates=preds))

    score = clamp_score(10.0 * documented / n)
    undocumented = tuple(r.iri for r in rows if not r.described)
    paper_named = settings.predicates.paper_described_iris

    return MetricResult(
        name=NAME,
        score=score,
        components={
            "documented": float(documented),
            "total": float(n),
            "coverage": documented / n,
        },
        details={
            "undocumented_entities": undocumented,
            "undocumented_count": len(undocumented),
            "predicate_coverage": dict(predicate_counts.most_common()),
            "predicate_coverage_paper_named": {
                p: c for p, c in predicate_counts.items() if p in paper_named
            },
            "declared_annotation_properties": sorted(index.declared_annotation_properties),
            "entities": [r.model_dump() for r in rows],
        },
        duration_s=time.perf_counter() - started,
    )

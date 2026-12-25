"""Metric 3 - Connection (paper Section II-C).

    Cov  = |{e : degree(e) >= 1}| / N
    Div  = mean_e( min(distinct_predicates(e) / 5, 1) )
    Rich = mean_e( min(log_11(degree(e) + 1), 1) )
    S_conn = 10 * (0.7*Cov + 0.2*Div + 0.1*Rich)

Saturation is applied per entity, before averaging.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict

from rdflib import Literal, URIRef

from ..config import Settings
from ..extraction import GraphIndex
from ..models import ConnectedEntity, MetricResult
from .base import clamp_score, unavailable

NAME = "connection"


def evaluate(index: GraphIndex, settings: Settings) -> MetricResult:
    started = time.perf_counter()
    n = index.n
    if n == 0:
        return unavailable(NAME, "entity set is empty (N = 0)")

    cfg = settings.connection
    p_obj = index.object_properties
    graph = index.graph

    incoming: dict[str, int] = defaultdict(int)
    outgoing: dict[str, int] = defaultdict(int)
    preds_per_entity: dict[str, set[str]] = defaultdict(set)
    predicate_distribution: Counter[str] = Counter()
    self_loops = 0

    # direct triples
    for iri in index.entities:
        node = URIRef(iri)
        for p, o in graph.predicate_objects(node):
            key = str(p)
            if key not in p_obj or isinstance(o, Literal):
                continue
            if not cfg.count_external_targets and not index.is_entity(str(o)):
                continue
            outgoing[iri] += 1
            preds_per_entity[iri].add(key)
            predicate_distribution[key] += 1
            if str(o) == iri:
                self_loops += 1
                if not cfg.count_self_loops_twice:  # pragma: no cover - non-baseline
                    outgoing[iri] -= 1
        for s, p in graph.subject_predicates(node):
            key = str(p)
            if key not in p_obj:
                continue
            # Same filter as the outgoing side: B-CONN-04 is about edges to and
            # from entities outside E, so it has to apply in both directions.
            if not cfg.count_external_targets and not index.is_entity(str(s)):
                continue
            incoming[iri] += 1
            preds_per_entity[iri].add(key)

    # restriction-derived relationships [A]
    restriction_edges = 0
    if cfg.include_restrictions:
        for edge in index.restrictions:
            if edge.prop not in p_obj or edge.filler_is_literal:
                continue
            restriction_edges += 1
            outgoing[edge.owner] += 1
            preds_per_entity[edge.owner].add(edge.prop)
            predicate_distribution[edge.prop] += 1
            if index.is_entity(edge.filler):
                incoming[edge.filler] += 1
                preds_per_entity[edge.filler].add(edge.prop)

    # components
    log_base = math.log(cfg.richness_log_base)
    rows: list[ConnectedEntity] = []
    connected = 0
    div_sum = 0.0
    rich_sum = 0.0

    for iri in index.entities:
        inc, out = incoming[iri], outgoing[iri]
        degree = inc + out
        preds = tuple(sorted(preds_per_entity[iri]))
        div_term = min(len(preds) / cfg.diversity_target, 1.0)
        rich_term = min(math.log1p(degree) / log_base, 1.0)
        div_sum += div_term
        rich_sum += rich_term
        connected += degree >= 1
        rows.append(
            ConnectedEntity(
                iri=iri,
                incoming=inc,
                outgoing=out,
                degree=degree,
                distinct_predicates=len(preds),
                predicates=preds,
                diversity_term=div_term,
                richness_term=rich_term,
            )
        )

    coverage = connected / n
    diversity = div_sum / n
    richness = rich_sum / n
    score = clamp_score(
        10.0
        * (
            cfg.coverage_weight * coverage
            + cfg.diversity_weight * diversity
            + cfg.richness_weight * richness
        )
    )

    isolated = tuple(r.iri for r in rows if r.degree == 0)
    return MetricResult(
        name=NAME,
        score=score,
        components={
            "coverage": coverage,
            "diversity": diversity,
            "richness": richness,
            "connected_entities": float(connected),
            "total": float(n),
        },
        details={
            "isolated_entities": isolated,
            "isolated_count": len(isolated),
            "object_properties": sorted(p_obj),
            "object_property_count": len(p_obj),
            "declared_object_properties": sorted(index.declared_object_properties),
            "predicate_distribution": dict(predicate_distribution.most_common()),
            "restriction_derived_relationships": restriction_edges,
            "self_loops": self_loops,
            "entities": [r.model_dump() for r in rows],
        },
        duration_s=time.perf_counter() - started,
    )

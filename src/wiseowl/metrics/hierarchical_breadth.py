"""Metric 4 - Hierarchical Breadth (paper Section II-D).

    depth_norm   = min(max_depth / 5, 1)
    breadth_norm = min(mean_breadth / 3, 1)
    S_hier       = round(10*depth_norm/2 + 10*breadth_norm/2)

Depth is counted in **edges** (B-HIER-01): a root sits at depth 0. Cycles are
handled by condensing strongly connected components and taking the longest path
in the resulting DAG (B-HIER-02), so each cycle contributes one level.

All traversal is iterative - deep hierarchies must not blow the Python stack.
"""

from __future__ import annotations

import time
from collections import defaultdict

from ..config import Settings
from ..extraction import GraphIndex
from ..graphs import (
    Adjacency,
    longest_path_edges,
    strongly_connected_components,
    weakly_connected_components,
)
from ..models import MetricResult
from .base import clamp_score, unavailable

NAME = "hierarchical_breadth"
#: Parents exported in ``details["adjacency"]`` for the UI.
_ADJACENCY_CAP = 50_000


def max_depth(adj: Adjacency, nodes: list[str]) -> tuple[int, int]:
    """Return ``(depth_in_edges, cycle_count)``.

    Cycles are handled by SCC condensation (B-HIER-02). The alternative, a
    longest simple path with a per-path visited set, is exponential.
    """
    if not nodes:
        return 0, 0
    components = strongly_connected_components(adj, nodes)
    cycles = sum(1 for c in components if len(c) > 1)
    # Condense: each SCC becomes one node, contributing one level (B-HIER-02).
    rep: dict[str, str] = {}
    for component in components:
        head = component[0]
        for node in component:
            rep[node] = head
    condensed: Adjacency = defaultdict(set)
    for node, children in adj.items():
        for child in children:
            a, b = rep[node], rep[child]
            if a != b:
                condensed[a].add(b)
    heads = sorted({rep[n] for n in nodes})
    return longest_path_edges(condensed, heads), cycles


def evaluate(index: GraphIndex, settings: Settings) -> MetricResult:
    started = time.perf_counter()
    if index.n == 0:
        return unavailable(NAME, "entity set is empty (N = 0)")
    cfg = settings.hierarchy
    edges = index.hierarchy

    adj: Adjacency = defaultdict(set)
    has_parent: set[str] = set()
    nodes: set[str] = set()
    for edge in edges:
        adj[edge.parent].add(edge.child)
        has_parent.add(edge.child)
        nodes.update((edge.parent, edge.child))
    node_list = sorted(nodes)

    depth_edges, cycles = max_depth(adj, node_list)
    depth = depth_edges if cfg.depth_unit == "edges" else depth_edges + 1

    parents = [p for p in node_list if adj.get(p)]
    # [A] mean direct children per parent; leaves are excluded by construction.
    mean_breadth = (sum(len(adj[p]) for p in parents) / len(parents)) if parents else 0.0

    if cfg.normalization == "saturating":  # B-HIER-05
        depth_norm = min(depth / cfg.target_depth, 1.0)
        breadth_norm = min(mean_breadth / cfg.target_breadth, 1.0)
    else:  # pragma: no cover - non-baseline path
        depth_norm = depth / cfg.target_depth
        breadth_norm = mean_breadth / cfg.target_breadth

    raw = 10.0 * depth_norm / 2 + 10.0 * breadth_norm / 2
    if cfg.rounding == "half_up":  # B-HIER-06
        score = float(int(raw + 0.5))
    elif cfg.rounding == "bankers":  # pragma: no cover - non-baseline path
        score = float(round(raw))
    else:  # pragma: no cover - non-baseline path
        score = raw
    score = clamp_score(score)

    roots = tuple(p for p in node_list if p not in has_parent)
    leaves = tuple(node for node in node_list if not adj.get(node))
    direct_edges = sum(1 for e in edges if e.provenance == "subclass")

    result = MetricResult(
        name=NAME,
        score=score,
        components={
            "max_depth": float(depth),
            "mean_breadth": mean_breadth,
            "depth_norm": depth_norm,
            "breadth_norm": breadth_norm,
            "raw_score": raw,
        },
        details={
            "depth_unit": cfg.depth_unit,
            "root_count": len(roots),
            "leaf_count": len(leaves),
            "cycle_count": cycles,
            "connected_components": weakly_connected_components(adj, node_list),
            "parent_count": len(parents),
            "direct_subclass_edges": direct_edges,
            "heuristic_edges": len(edges) - direct_edges,
            "edge_provenance": {
                prov: sum(1 for e in edges if e.provenance == prov)
                for prov in ("subclass", "restriction", "equivalent_class", "intersection")
            },
            "roots": roots[:1000],
            "branching_factors": {p: len(adj[p]) for p in parents},
            # Parent -> children, for bounded subgraph exploration in the UI.
            # Capped so a very large ontology cannot blow up the result payload.
            "adjacency": {p: sorted(adj[p]) for p in parents[:_ADJACENCY_CAP]},
            "adjacency_truncated": len(parents) > _ADJACENCY_CAP,
        },
        duration_s=time.perf_counter() - started,
    )
    if not edges and index.n > 0:
        # Still a valid score (0), but say why it is 0.
        result = result.model_copy(update={"reason": "no hierarchy edges found"})
    return result

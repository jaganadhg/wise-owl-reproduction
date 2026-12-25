"""Iterative graph algorithms.

Separate from the metrics because none of this is paper-specific: it is the
plumbing the hierarchy metric is built on. Everything here is iterative so that
deep hierarchies cannot exhaust the Python stack; there is a 20,000-node chain
test. Nothing builds a dense matrix.
"""

from __future__ import annotations

from collections import defaultdict

__all__ = [
    "Adjacency",
    "longest_path_edges",
    "strongly_connected_components",
    "weakly_connected_components",
]

Adjacency = dict[str, set[str]]


def strongly_connected_components(adj: Adjacency, nodes: list[str]) -> list[list[str]]:
    """Iterative Kosaraju. Returns components in reverse topological order."""
    order: list[str] = []
    visited: set[str] = set()
    for start in nodes:
        if start in visited:
            continue
        stack: list[tuple[str, bool]] = [(start, False)]
        while stack:
            node, processed = stack.pop()
            if processed:
                order.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for nxt in adj.get(node, ()):
                if nxt not in visited:
                    stack.append((nxt, False))

    rev: Adjacency = defaultdict(set)
    for node, children in adj.items():
        for child in children:
            rev[child].add(node)

    assigned: set[str] = set()
    components: list[list[str]] = []
    for node in reversed(order):
        if node in assigned:
            continue
        component: list[str] = []
        stack2 = [node]
        assigned.add(node)
        while stack2:
            cur = stack2.pop()
            component.append(cur)
            for prev in rev.get(cur, ()):
                if prev not in assigned:
                    assigned.add(prev)
                    stack2.append(prev)
        components.append(sorted(component))
    return components


def longest_path_edges(adj: Adjacency, nodes: list[str]) -> int:
    """Longest path length, in edges, over a DAG. Kahn topological order + DP."""
    indegree: dict[str, int] = {node: 0 for node in nodes}
    for node in nodes:
        for child in adj.get(node, ()):
            indegree[child] = indegree.get(child, 0) + 1
    queue = [node for node in nodes if indegree[node] == 0]
    dist: dict[str, int] = {node: 0 for node in nodes}
    seen = 0
    while queue:
        node = queue.pop()
        seen += 1
        for child in adj.get(node, ()):
            if dist[child] < dist[node] + 1:
                dist[child] = dist[node] + 1
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if seen != len(nodes):  # pragma: no cover - condensation is always acyclic
        raise AssertionError("longest_path_edges requires a DAG")
    return max(dist.values(), default=0)


def weakly_connected_components(adj: Adjacency, nodes: list[str]) -> int:
    undirected: Adjacency = defaultdict(set)
    for node, children in adj.items():
        for child in children:
            undirected[node].add(child)
            undirected[child].add(node)
    seen: set[str] = set()
    count = 0
    for start in nodes:
        if start in seen:
            continue
        count += 1
        stack = [start]
        seen.add(start)
        while stack:
            cur = stack.pop()
            for nxt in undirected.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
    return count

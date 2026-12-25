"""Graph algorithms, exercised without any ontology."""

from wiseowl.graphs import (
    longest_path_edges,
    strongly_connected_components,
    weakly_connected_components,
)
from wiseowl.metrics.hierarchical_breadth import max_depth


def test_scc_finds_the_cycle():
    adj = {"a": {"b"}, "b": {"c"}, "c": {"a"}, "d": {"a"}}
    comps = strongly_connected_components(adj, ["a", "b", "c", "d"])
    assert sorted(len(c) for c in comps) == [1, 3]


def test_longest_path_on_a_dag():
    adj = {"a": {"b"}, "b": {"c"}, "c": {"d"}}
    assert longest_path_edges(adj, ["a", "b", "c", "d"]) == 3


def test_weakly_connected_components_ignores_direction():
    adj = {"a": {"b"}, "c": {"d"}}
    assert weakly_connected_components(adj, ["a", "b", "c", "d"]) == 2


def test_max_depth_on_deep_chain_does_not_recurse():
    """Spec section 19: iterative traversal, no stack overflow."""
    n = 20_000
    adj = {f"n{i}": {f"n{i + 1}"} for i in range(n - 1)}
    depth, cycles = max_depth(adj, [f"n{i}" for i in range(n)])
    assert (depth, cycles) == (n - 1, 0)

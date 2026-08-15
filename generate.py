"""Generate graph instances used in experiments for Densest k-Subgraph."""

from __future__ import annotations

from typing import Iterable

import networkx as nx


def planted_dense_subgraph(
    n: int,
    k: int,
    background_probability: float,
    planted_probability: float,
    *,
    seed: int | None = None,
) -> nx.Graph:
    """Return a graph with a uniformly chosen planted dense subgraph of size ``k``.

    Each edge within the planted set is included independently with probability
    ``planted_probability``. All other edges are included independently with
    ``background_probability``. Choosing ``planted_probability=1`` recovers a
    planted clique.

    Args:
        n: Number of vertices.
        k: Size of the hidden clique, satisfying ``0 <= k <= n``.
        background_probability: Probability of an edge not entirely in the plant.
        planted_probability: Probability of an edge entirely in the plant.
        seed: Optional seed controlling the graph and planted vertex set.
    """
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= n")
    if not 0.0 <= background_probability <= 1.0:
        raise ValueError("background_probability must be in [0, 1]")
    if not 0.0 <= planted_probability <= 1.0:
        raise ValueError("planted_probability must be in [0, 1]")

    rng = nx.utils.create_random_state(seed)
    planted_vertices = frozenset(rng.choice(n, size=k, replace=False).tolist())
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    for left, right in _pairs(range(n)):
        probability = (
            planted_probability
            if left in planted_vertices and right in planted_vertices
            else background_probability
        )
        if rng.random_sample() < probability:
            graph.add_edge(left, right)

    graph.graph.update(
        model="planted_dense_subgraph",
        n=n,
        k=k,
        background_probability=background_probability,
        planted_probability=planted_probability,
        seed=seed,
        planted_set=planted_vertices,
    )
    nx.set_node_attributes(
        graph, {vertex: vertex in planted_vertices for vertex in graph.nodes}, "is_planted"
    )
    return graph


def _pairs(vertices: Iterable[int]) -> Iterable[tuple[int, int]]:
    """Yield all unordered pairs in ``vertices`` without requiring NumPy."""
    ordered = sorted(vertices)
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            yield left, right


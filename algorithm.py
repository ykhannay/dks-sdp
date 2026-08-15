"""SDP rounding procedure from Algorithm 1 of Khanna and Louis (2020)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import networkx as nx

from solver import DksSdpSolution


@dataclass(frozen=True)
class RecoveryResult:
    """Intermediate and final vertex sets returned by Algorithm 1."""

    candidate_set: frozenset[Hashable]
    recovered_set: frozenset[Hashable]
    alpha: float
    norm_threshold: float


def recover_dense_set(
    graph: nx.Graph,
    solution: DksSdpSolution,
    k: int,
    eta: float,
    *,
    regular_model: bool = False,
    weight: str = "weight",
) -> RecoveryResult:
    """Recover a set of ``k`` vertices using Algorithm 1 from the paper.

    The procedure first selects ``T = {i : <X_i, X_i> > 1 - alpha * eta}``
    from the SDP Gram matrix.  It then pads ``T`` deterministically if needed,
    or repeatedly removes the minimum weighted-degree vertex until ``k`` remain.

    ``eta`` is the model-dependent error bound in the paper, not a quantity
    inferred from an arbitrary input graph.  Use ``regular_model=True`` for
    DkSExpReg/DkSReg (and a clique, whose planted subgraph is regular).
    """
    if graph.is_directed() or graph.is_multigraph():
        raise TypeError("graph must be an undirected NetworkX Graph")
    if solution.status != "optimal" or solution.gram is None:
        raise ValueError("an optimal SDP solution with a Gram matrix is required")
    if not 0 <= k <= graph.number_of_nodes():
        raise ValueError("k must satisfy 0 <= k <= number of graph vertices")
    if len(solution.nodes) != graph.number_of_nodes() or set(solution.nodes) != set(graph.nodes):
        raise ValueError("solution.nodes must contain every graph node exactly once")

    alpha = 2 / eta**0.5 if regular_model else 1 / (3 * eta) ** 0.5
    if not (alpha > 1 and alpha * eta < 1):
        raise ValueError(
            "eta is outside Algorithm 1's required range for the selected model"
        )

    n = len(solution.nodes)
    if solution.gram.shape != (n + 1, n + 1):
        raise ValueError("solution.gram must represent (X_1, ..., X_n, I)")

    threshold = 1 - alpha * eta
    candidate = {
        node
        for index, node in enumerate(solution.nodes)
        if solution.gram[index, index] > threshold
    }
    recovered = set(candidate)

    # Algorithm 1 says to add arbitrary vertices. Node order gives this
    # implementation deterministic behavior without changing that step.
    if len(recovered) < k:
        for node in solution.nodes:
            if len(recovered) == k:
                break
            recovered.add(node)

    node_index = {node: index for index, node in enumerate(solution.nodes)}
    while len(recovered) > k:
        minimum = min(
            recovered,
            key=lambda node: (_weighted_degree(graph, node, recovered, weight), node_index[node]),
        )
        recovered.remove(minimum)

    return RecoveryResult(frozenset(candidate), frozenset(recovered), alpha, threshold)


def _weighted_degree(
    graph: nx.Graph, node: Hashable, vertices: set[Hashable], weight: str
) -> float:
    """Return the edge-weight sum from ``node`` to the current vertex set."""
    return sum(
        float(data.get(weight, 1.0))
        for neighbor, data in graph[node].items()
        if neighbor in vertices and neighbor != node
    )

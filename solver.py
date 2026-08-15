"""CVXOPT implementation of SDP 1.11 from Khanna and Louis (2020).

This module solves only the SDP relaxation for Densest k-Subgraph. It does
not include the rounding and recovery algorithms from the paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Iterable

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class DksSdpSolution:
    """The result of solving SDP 1.11.

    ``gram`` is the Gram matrix of ``(X_1, ..., X_n, I)``. Its final row and
    column correspond to the unit vector ``I`` in the paper.
    """

    status: str
    objective: float | None
    gram: np.ndarray | None
    nodes: tuple[Hashable, ...]
    raw_result: dict[str, Any]


def solve_dks_sdp(
    graph: nx.Graph,
    k: int,
    *,
    weight: str = "weight",
    nodes: Iterable[Hashable] | None = None,
    verbose: bool = False,
    **solver_options: Any,
) -> DksSdpSolution:
    r"""Solve the paper's basic Densest k-Subgraph SDP (SDP 1.11).

    The objective is ``sum_{\{i,j\} in E} w_ij <X_i, X_j>``. This is equal
    to the paper's ``1/2 sum_{i,j} A_ij <X_i, X_j>`` for an undirected graph.

    To make the formulation numerically friendlier, the solver eliminates the
    anchor vector ``I``. The remaining Gram matrix ``Y`` satisfies
    ``Y 1 = k diag(Y)``, an equivalent form of SDP 1.11; ``I`` is restored in
    the returned Gram matrix.
    """
    if graph.is_directed() or graph.is_multigraph():
        raise TypeError("graph must be an undirected NetworkX Graph")

    node_order = tuple(graph.nodes if nodes is None else nodes)
    if len(node_order) != graph.number_of_nodes() or set(node_order) != set(graph.nodes):
        raise ValueError("nodes must contain every graph node exactly once")
    n = len(node_order)
    if not 0 <= k <= n:
        raise ValueError("k must satisfy 0 <= k <= number of graph vertices")

    node_index = {node: index for index, node in enumerate(node_order)}
    edge_weights: list[tuple[int, int, float]] = []
    for left, right, data in graph.edges(data=True):
        if left == right:
            continue
        edge_weight = float(data.get(weight, 1.0))
        if edge_weight < 0:
            raise ValueError("SDP 1.11 assumes non-negative edge weights")
        edge_weights.append((node_index[left], node_index[right], edge_weight))

    if n == 0 or k == 0:
        gram = np.zeros((n + 1, n + 1))
        gram[n, n] = 1.0
        return DksSdpSolution("optimal", 0.0, gram, node_order, {"backend": "cvxopt"})

    try:
        from cvxopt import matrix, solvers, spmatrix
    except ImportError as error:
        raise ImportError("solve_dks_sdp requires cvxopt; install it with `pip install cvxopt`.") from error

    # Variables are lower-triangular entries of the Gram matrix of X_1, ..., X_n.
    # CVXOPT reads semidefinite matrices in column-major order and ignores
    # their strictly upper-triangular entries.
    variable_index = {
        (row, column): index
        for index, (row, column) in enumerate(
            ((row, column) for column in range(n) for row in range(column, n))
        )
    }
    variable_count = len(variable_index)

    def variable(row: int, column: int) -> int:
        return variable_index[(max(row, column), min(row, column))]

    objective = np.zeros(variable_count)
    for left, right, edge_weight in edge_weights:
        objective[variable(left, right)] -= edge_weight  # CVXOPT minimizes.

    inequality_rows: list[dict[int, float]] = []
    inequality_bounds: list[float] = []

    def add_inequality(coefficients: dict[int, float], bound: float = 0.0) -> None:
        inequality_rows.append(coefficients)
        inequality_bounds.append(bound)

    for left in range(n):
        add_inequality({variable(left, left): 1.0}, bound=1.0)
        for right in range(left + 1, n):
            pair = variable(left, right)
            add_inequality({pair: -1.0})
            add_inequality({pair: 1.0, variable(left, left): -1.0})
            add_inequality({pair: 1.0, variable(right, right): -1.0})

    equality_rows: list[dict[int, float]] = []
    equality_values: list[float] = []
    equality_rows.append({variable(index, index): 1.0 for index in range(n)})
    equality_values.append(float(k))
    for left in range(n):
        row = {variable(left, right): 1.0 for right in range(n)}
        diagonal = variable(left, left)
        row[diagonal] = row[diagonal] - k
        equality_rows.append(row)
        equality_values.append(0.0)

    def sparse_rows(rows: list[dict[int, float]]) -> Any:
        values: list[float] = []
        row_indices: list[int] = []
        column_indices: list[int] = []
        for row_index, row in enumerate(rows):
            for column_index, value in row.items():
                if value:
                    values.append(value)
                    row_indices.append(row_index)
                    column_indices.append(column_index)
        return spmatrix(values, row_indices, column_indices, (len(rows), variable_count))

    psd_rows = [row + n * column for column in range(n) for row in range(column, n)]
    psd_constraint = spmatrix(
        [-1.0] * variable_count,
        psd_rows,
        list(range(variable_count)),
        (n * n, variable_count),
    )

    option_keys = {"show_progress", *solver_options}
    prior_options = {key: solvers.options.get(key) for key in option_keys}
    try:
        solvers.options["show_progress"] = verbose
        solvers.options.update(solver_options)
        result = solvers.sdp(
            matrix(objective),
            Gl=sparse_rows(inequality_rows),
            hl=matrix(inequality_bounds),
            Gs=[psd_constraint],
            hs=[matrix(0.0, (n, n))],
            A=sparse_rows(equality_rows),
            b=matrix(equality_values),
        )
    finally:
        for key, value in prior_options.items():
            if value is None:
                solvers.options.pop(key, None)
            else:
                solvers.options[key] = value

    primal = result.get("x")
    if primal is None or result["status"] != "optimal":
        return DksSdpSolution(result["status"], None, None, node_order, result)

    reduced_gram = np.zeros((n, n))
    for (row, column), index in variable_index.items():
        reduced_gram[row, column] = reduced_gram[column, row] = primal[index]

    gram = np.zeros((n + 1, n + 1))
    gram[:n, :n] = reduced_gram
    for index in range(n):
        gram[index, n] = gram[n, index] = reduced_gram[index, index]
    gram[n, n] = 1.0
    value = sum(edge_weight * reduced_gram[left, right] for left, right, edge_weight in edge_weights)
    return DksSdpSolution("optimal", float(value), gram, node_order, result)

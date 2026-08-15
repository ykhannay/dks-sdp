"""Run the planted-clique experiment: generate, solve, recover, and score."""

from __future__ import annotations

from pathlib import Path

from algorithm import recover_dense_set
from generate import planted_dense_subgraph
from solver import solve_dks_sdp
from visualize import plot_recovery_heatmap


def main() -> None:
    print("Planted dense-subgraph SDP recovery")
    n = _read_int("Number of vertices n", default=40)
    k = _read_int("Planted subgraph size k", default=8)
    probability = _read_float("Background edge probability p", default=0.05)
    planted_probability = _read_float("Planted-subgraph edge probability q", default=0.8)
    eta = _read_float("Algorithm 1 error parameter eta", default=0.05)
    seed = _read_int("Random seed", default=0)
    if k <= 0:
        raise ValueError("k must be positive")

    graph = planted_dense_subgraph(n, k, probability, planted_probability, seed=seed)
    solution = solve_dks_sdp(graph, k)
    if solution.status != "optimal":
        raise RuntimeError(f"SDP did not solve to optimality: {solution.status}")

    recovery = recover_dense_set(graph, solution, k, eta)
    planted = set(graph.graph["planted_set"])
    recovered = set(recovery.recovered_set)
    overlap = len(planted & recovered)

    print(f"SDP objective: {solution.objective:.6f}")
    print(f"Candidate set size: {len(recovery.candidate_set)}")
    print(f"Recovered {overlap}/{k} planted vertices")
    print(f"Recovery accuracy: {overlap / k:.2%}")
    print(f"Exact recovery: {planted == recovered}")
    plot_path = plot_recovery_heatmap(
        graph, planted, recovered, output_path=Path("output") / "recovery_heatmap.png"
    )
    print(f"Saved recovery heatmap: {plot_path}")


def _read_int(prompt: str, *, default: int) -> int:
    value = input(f"{prompt} [{default}]: ").strip()
    return default if not value else int(value)


def _read_float(prompt: str, *, default: float) -> float:
    value = input(f"{prompt} [{default}]: ").strip()
    return default if not value else float(value)


if __name__ == "__main__":
    main()

"""Matplotlib visualizations for planted Densest k-Subgraph experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Hashable, Iterable

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import networkx as nx


def plot_recovery_heatmap(
    graph: nx.Graph,
    planted_set: Iterable[Hashable],
    recovered_set: Iterable[Hashable],
    *,
    weight: str = "weight",
    output_path: str | Path = Path("output") / "recovery_heatmap.png",
) -> Path:
    """Show adjacency structure and the recovery outcome in one heatmap.

    Vertices are ordered as true positives, false positives, false negatives,
    and true negatives. The green outline encloses the recovered vertex set.
    The figure is saved to ``output_path`` without opening a plot window.
    """
    planted = set(planted_set)
    recovered = set(recovered_set)
    if not planted <= set(graph.nodes) or not recovered <= set(graph.nodes):
        raise ValueError("planted_set and recovered_set must contain graph nodes")

    categories = (
        ("true positive", planted & recovered, "#2ca02c"),
        ("false positive", recovered - planted, "#d62728"),
        ("false negative", planted - recovered, "#ff7f0e"),
        ("true negative", set(graph.nodes) - planted - recovered, "#7f7f7f"),
    )
    node_order = [node for _, vertices, _ in categories for node in graph.nodes if node in vertices]
    adjacency = nx.to_numpy_array(graph, nodelist=node_order, weight=weight)

    figure, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    image = axis.imshow(adjacency, cmap="Blues", interpolation="nearest")
    figure.colorbar(image, ax=axis, label="Edge weight", shrink=0.8)

    offset = 0
    labels: list[str] = []
    centers: list[float] = []
    legend_handles: list[Patch] = []
    for label, vertices, color in categories:
        count = len(vertices)
        if count:
            labels.append(f"{label}\n({count})")
            centers.append(offset + (count - 1) / 2)
            legend_handles.append(Patch(color=color, label=label))
        offset += count
        if offset < len(node_order):
            axis.axhline(offset - 0.5, color="white", linewidth=1)
            axis.axvline(offset - 0.5, color="white", linewidth=1)

    recovered_count = len(recovered)
    if recovered_count:
        axis.add_patch(
            Rectangle(
                (-0.5, -0.5),
                recovered_count,
                recovered_count,
                fill=False,
                edgecolor="#00cc66",
                linewidth=2.5,
                label="recovered set",
            )
        )
        legend_handles.append(Patch(facecolor="none", edgecolor="#00cc66", label="recovered set"))

    axis.set_xticks(centers, labels, rotation=35, ha="right")
    axis.set_yticks(centers, labels)
    axis.set_title("Adjacency matrix after SDP recovery")
    axis.set_xlabel("Vertices grouped by recovery outcome")
    axis.set_ylabel("Vertices grouped by recovery outcome")
    axis.legend(handles=legend_handles, loc="upper left", bbox_to_anchor=(1.02, 1))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return destination

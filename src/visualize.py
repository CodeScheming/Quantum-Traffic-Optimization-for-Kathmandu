from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import networkx as nx

Edge = Tuple[str, str]


def _positions(graph: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
    return {node: (data["lon"], data["lat"]) for node, data in graph.nodes(data=True)}


def plot_congestion_comparison(
    graph: nx.DiGraph,
    baseline_congestion: Dict[Edge, float],
    optimized_congestion: Dict[Edge, float],
    output_path: Path,
) -> None:
    pos = _positions(graph)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)
    fig.suptitle("Kathmandu Traffic Congestion: Baseline vs Quantum-Inspired", fontsize=13)

    for ax, title, congestion_data in [
        (axes[0], "Baseline (Fixed Signal Splits)", baseline_congestion),
        (axes[1], "Quantum-Inspired Optimization", optimized_congestion),
    ]:
        edge_list = list(graph.edges())
        edge_colors = [congestion_data.get(edge, 0.0) for edge in edge_list]

        nx.draw_networkx_nodes(graph, pos=pos, ax=ax, node_size=420, node_color="#f4f1de")
        nx.draw_networkx_labels(
            graph,
            pos=pos,
            ax=ax,
            labels={n: graph.nodes[n]["name"] for n in graph.nodes()},
            font_size=8,
        )

        edges = nx.draw_networkx_edges(
            graph,
            pos=pos,
            ax=ax,
            edgelist=edge_list,
            edge_color=edge_colors,
            edge_cmap=plt.cm.inferno,
            width=2.2,
            arrows=False,
            edge_vmin=0.0,
            edge_vmax=max(2.0, max(edge_colors) if edge_colors else 1.0),
        )

        ax.set_title(title)
        ax.set_axis_off()
        plt.colorbar(edges, ax=ax, label="v/c ratio")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_time_slice_robustness(summary_rows: Iterable[dict], output_path: Path) -> None:
    frame = pd.DataFrame.from_records(summary_rows)
    if frame.empty:
        return

    pivot = frame.pivot(index="plan", columns="period", values="avg_travel_time_min")
    pivot = pivot.loc[[plan for plan in ["baseline", "am_optimized", "pm_optimized", "robust"] if plan in pivot.index]]

    ax = pivot.plot(kind="bar", figsize=(11, 6), rot=0, color=["#264653", "#e76f51"])
    ax.set_title("AM/PM Robustness: Average Travel Time by Plan")
    ax.set_xlabel("Plan")
    ax.set_ylabel("Average travel time (min)")
    ax.legend(title="Period")
    ax.grid(axis="y", alpha=0.25)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

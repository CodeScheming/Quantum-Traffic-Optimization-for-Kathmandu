from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import networkx as nx
import numpy as np
import pandas as pd

Edge = Tuple[str, str]
ODPair = Tuple[str, str]


@dataclass
class EvaluationResult:
    objective: float
    avg_travel_time_min: float
    total_delay_min: float
    max_congestion_ratio: float
    edge_flows: Dict[Edge, float]
    edge_times: Dict[Edge, float]
    edge_congestion: Dict[Edge, float]


def load_kathmandu_network(data_dir: Path) -> nx.DiGraph:
    nodes_df = pd.read_csv(data_dir / "kathmandu_nodes.csv")
    edges_df = pd.read_csv(data_dir / "kathmandu_edges.csv")

    graph = nx.DiGraph()

    for row in nodes_df.itertuples(index=False):
        graph.add_node(
            row.id,
            name=row.name,
            lat=float(row.lat),
            lon=float(row.lon),
            zone=row.zone,
        )

    for row in edges_df.itertuples(index=False):
        free_flow_min = 60.0 * float(row.distance_km) / float(row.free_speed_kmph)
        graph.add_edge(
            row.source,
            row.target,
            distance_km=float(row.distance_km),
            free_speed_kmph=float(row.free_speed_kmph),
            free_flow_min=free_flow_min,
            capacity_vph=float(row.capacity_vph),
        )

    return graph


def create_peak_hour_demands() -> Dict[ODPair, float]:
    return {
        ("KTM01", "KTM07"): 620,
        ("KTM01", "KTM04"): 500,
        ("KTM07", "KTM03"): 540,
        ("KTM06", "KTM03"): 450,
        ("KTM08", "KTM05"): 520,
        ("KTM10", "KTM06"): 410,
        ("KTM09", "KTM01"): 390,
        ("KTM03", "KTM07"): 460,
        ("KTM02", "KTM08"): 430,
        ("KTM05", "KTM10"): 350,
    }


def _initial_edge_times(graph: nx.DiGraph) -> Dict[Edge, float]:
    return {(u, v): float(data["free_flow_min"]) for u, v, data in graph.edges(data=True)}


def _assign_flows(
    graph: nx.DiGraph,
    od_demands: Mapping[ODPair, float],
    edge_times: Mapping[Edge, float],
) -> Dict[Edge, float]:
    flows = {(u, v): 0.0 for u, v in graph.edges()}

    def weight(u: str, v: str, data: Mapping[str, float]) -> float:
        return edge_times[(u, v)]

    for (origin, destination), demand in od_demands.items():
        path = nx.shortest_path(graph, source=origin, target=destination, weight=weight)
        for start, end in zip(path[:-1], path[1:]):
            flows[(start, end)] += float(demand)

    return flows


def _compute_congested_times(
    graph: nx.DiGraph,
    edge_flows: Mapping[Edge, float],
    split_factors: Mapping[str, float],
) -> Tuple[Dict[Edge, float], Dict[Edge, float]]:
    edge_times: Dict[Edge, float] = {}
    edge_congestion: Dict[Edge, float] = {}

    for u, v, data in graph.edges(data=True):
        edge = (u, v)
        flow = float(edge_flows[edge])
        effective_capacity = float(data["capacity_vph"]) * float(split_factors.get(u, 0.5))
        vc_ratio = flow / max(effective_capacity, 1e-6)

        # BPR travel time function with high-order penalty as v/c approaches saturation.
        travel_time = float(data["free_flow_min"]) * (1.0 + 0.15 * (vc_ratio**4))
        edge_times[edge] = travel_time
        edge_congestion[edge] = vc_ratio

    return edge_times, edge_congestion


def evaluate_plan(
    graph: nx.DiGraph,
    od_demands: Mapping[ODPair, float],
    split_factors: Mapping[str, float],
    msa_iterations: int = 7,
) -> EvaluationResult:
    edge_times = _initial_edge_times(graph)
    edge_flows = {(u, v): 0.0 for u, v in graph.edges()}
    edge_congestion = {(u, v): 0.0 for u, v in graph.edges()}

    for iteration in range(msa_iterations):
        all_or_nothing_flows = _assign_flows(graph, od_demands, edge_times)
        congested_times, congested_ratios = _compute_congested_times(
            graph, all_or_nothing_flows, split_factors
        )

        step = 1.0 / float(iteration + 1)
        for edge in edge_times:
            edge_times[edge] = (1.0 - step) * edge_times[edge] + step * congested_times[edge]
            edge_flows[edge] = (1.0 - step) * edge_flows[edge] + step * all_or_nothing_flows[edge]
            edge_congestion[edge] = (1.0 - step) * edge_congestion[edge] + step * congested_ratios[edge]

    total_demand = sum(float(v) for v in od_demands.values())
    total_travel_time = sum(edge_flows[e] * edge_times[e] for e in edge_flows)
    total_delay = sum(
        edge_flows[(u, v)] * (edge_times[(u, v)] - float(data["free_flow_min"]))
        for u, v, data in graph.edges(data=True)
    )
    avg_travel_time = total_travel_time / max(total_demand, 1e-6)
    max_congestion = max(edge_congestion.values()) if edge_congestion else 0.0

    objective = avg_travel_time + 0.01 * total_delay + 2.0 * max_congestion

    return EvaluationResult(
        objective=objective,
        avg_travel_time_min=avg_travel_time,
        total_delay_min=total_delay,
        max_congestion_ratio=max_congestion,
        edge_flows=edge_flows,
        edge_times=edge_times,
        edge_congestion=edge_congestion,
    )


def quantum_inspired_optimize(
    graph: nx.DiGraph,
    od_demands: Mapping[ODPair, float],
    steps: int = 500,
    seed: int = 7,
) -> Tuple[Dict[str, float], EvaluationResult]:
    rng = np.random.default_rng(seed)
    split_levels = np.array([0.35, 0.50, 0.65], dtype=float)
    nodes: List[str] = list(sorted(graph.nodes()))

    state = np.full(shape=len(nodes), fill_value=1, dtype=int)
    cache: Dict[Tuple[int, ...], EvaluationResult] = {}

    def evaluate_state(state_vec: np.ndarray) -> EvaluationResult:
        key = tuple(int(x) for x in state_vec)
        if key not in cache:
            split_map = {nodes[i]: float(split_levels[state_vec[i]]) for i in range(len(nodes))}
            cache[key] = evaluate_plan(graph, od_demands, split_map)
        return cache[key]

    current_result = evaluate_state(state)
    best_state = state.copy()
    best_result = current_result

    start_temp = 2.5
    end_temp = 0.02

    for step in range(steps):
        progress = step / max(steps - 1, 1)
        temperature = start_temp * ((end_temp / start_temp) ** progress)

        candidate = state.copy()
        node_idx = int(rng.integers(0, len(nodes)))
        new_level = int(rng.integers(0, len(split_levels)))
        while new_level == candidate[node_idx]:
            new_level = int(rng.integers(0, len(split_levels)))
        candidate[node_idx] = new_level

        candidate_result = evaluate_state(candidate)
        delta = candidate_result.objective - current_result.objective
        if delta < 0 or rng.random() < np.exp(-delta / max(temperature, 1e-9)):
            state = candidate
            current_result = candidate_result

        if current_result.objective < best_result.objective:
            best_state = state.copy()
            best_result = current_result

    best_splits = {nodes[i]: float(split_levels[best_state[i]]) for i in range(len(nodes))}
    return best_splits, best_result


def path_comparison_table(
    graph: nx.DiGraph,
    od_pairs: Iterable[ODPair],
    baseline_times: Mapping[Edge, float],
    optimized_times: Mapping[Edge, float],
) -> pd.DataFrame:
    records = []

    def weighted_path_and_time(
        origin: str,
        destination: str,
        times: Mapping[Edge, float],
    ) -> Tuple[List[str], float]:
        path = nx.shortest_path(
            graph,
            source=origin,
            target=destination,
            weight=lambda u, v, data: times[(u, v)],
        )
        travel_time = sum(times[(u, v)] for u, v in zip(path[:-1], path[1:]))
        return path, travel_time

    free_flow = _initial_edge_times(graph)

    for origin, destination in od_pairs:
        free_path, free_time = weighted_path_and_time(origin, destination, free_flow)
        base_path, base_time = weighted_path_and_time(origin, destination, baseline_times)
        opt_path, opt_time = weighted_path_and_time(origin, destination, optimized_times)

        records.append(
            {
                "origin": origin,
                "destination": destination,
                "free_flow_min": round(free_time, 2),
                "baseline_min": round(base_time, 2),
                "optimized_min": round(opt_time, 2),
                "improvement_pct_vs_baseline": round(
                    100.0 * (base_time - opt_time) / max(base_time, 1e-6), 2
                ),
                "baseline_path": " -> ".join(base_path),
                "optimized_path": " -> ".join(opt_path),
                "free_flow_path": " -> ".join(free_path),
            }
        )

    return pd.DataFrame.from_records(records)

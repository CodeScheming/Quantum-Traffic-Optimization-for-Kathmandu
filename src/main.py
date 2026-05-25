from __future__ import annotations

from pathlib import Path

import pandas as pd

from traffic_model import (
    create_peak_hour_demands,
    evaluate_plan,
    load_kathmandu_network,
    path_comparison_table,
    quantum_inspired_optimize,
)
from visualize import plot_congestion_comparison


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)

    graph = load_kathmandu_network(data_dir)
    od_demands = create_peak_hour_demands()

    baseline_splits = {node: 0.50 for node in graph.nodes()}
    baseline_result = evaluate_plan(graph, od_demands, baseline_splits)

    optimized_splits, optimized_result = quantum_inspired_optimize(graph, od_demands, steps=650)

    summary_df = pd.DataFrame(
        [
            {
                "scenario": "baseline_fixed",
                "objective": round(baseline_result.objective, 3),
                "avg_travel_time_min": round(baseline_result.avg_travel_time_min, 3),
                "total_delay_min": round(baseline_result.total_delay_min, 3),
                "max_congestion_ratio": round(baseline_result.max_congestion_ratio, 3),
            },
            {
                "scenario": "quantum_inspired",
                "objective": round(optimized_result.objective, 3),
                "avg_travel_time_min": round(optimized_result.avg_travel_time_min, 3),
                "total_delay_min": round(optimized_result.total_delay_min, 3),
                "max_congestion_ratio": round(optimized_result.max_congestion_ratio, 3),
            },
        ]
    )
    summary_path = output_dir / "metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    sample_pairs = list(od_demands.keys())[:6]
    comparison_df = path_comparison_table(
        graph,
        sample_pairs,
        baseline_times=baseline_result.edge_times,
        optimized_times=optimized_result.edge_times,
    )
    comparison_path = output_dir / "path_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    split_df = pd.DataFrame(
        [{"node": k, "optimized_split_factor": v} for k, v in sorted(optimized_splits.items())]
    )
    split_path = output_dir / "optimized_signal_splits.csv"
    split_df.to_csv(split_path, index=False)

    figure_path = output_dir / "congestion_comparison.png"
    plot_congestion_comparison(
        graph,
        baseline_congestion=baseline_result.edge_congestion,
        optimized_congestion=optimized_result.edge_congestion,
        output_path=figure_path,
    )

    baseline_avg = baseline_result.avg_travel_time_min
    optimized_avg = optimized_result.avg_travel_time_min
    improvement = 100.0 * (baseline_avg - optimized_avg) / max(baseline_avg, 1e-6)

    print("Quantum Traffic Optimization for Kathmandu")
    print("-" * 48)
    print(summary_df.to_string(index=False))
    print(f"\\nAverage travel-time improvement: {improvement:.2f}%")
    print(f"Metrics CSV: {summary_path}")
    print(f"Path comparison CSV: {comparison_path}")
    print(f"Signal splits CSV: {split_path}")
    print(f"Visualization: {figure_path}")


if __name__ == "__main__":
    main()

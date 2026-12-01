from __future__ import annotations

from pathlib import Path

import pandas as pd

from traffic_model import (
    average_demand_profiles,
    create_peak_hour_demands,
    create_time_sliced_demands,
    evaluate_plan,
    load_kathmandu_network,
    path_comparison_table,
    quantum_inspired_optimize,
)
from visualize import plot_congestion_comparison, plot_time_slice_robustness


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)

    graph = load_kathmandu_network(data_dir)
    peak_demands = create_peak_hour_demands()
    time_sliced_demands = create_time_sliced_demands()
    combined_demands = average_demand_profiles(time_sliced_demands.values())

    baseline_splits = {node: 0.50 for node in graph.nodes()}
    baseline_results = {
        period: evaluate_plan(graph, demands, baseline_splits)
        for period, demands in time_sliced_demands.items()
    }

    am_splits, am_result = quantum_inspired_optimize(graph, time_sliced_demands["AM"], steps=650)
    pm_splits, pm_result = quantum_inspired_optimize(graph, time_sliced_demands["PM"], steps=650)
    robust_splits, robust_result = quantum_inspired_optimize(graph, combined_demands, steps=650)

    plan_definitions = {
        "baseline": baseline_splits,
        "am_optimized": am_splits,
        "pm_optimized": pm_splits,
        "robust": robust_splits,
    }

    summary_rows = []
    for period, demands in time_sliced_demands.items():
        for plan_name, split_factors in plan_definitions.items():
            result = evaluate_plan(graph, demands, split_factors)
            summary_rows.append(
                {
                    "period": period,
                    "plan": plan_name,
                    "objective": round(result.objective, 3),
                    "avg_travel_time_min": round(result.avg_travel_time_min, 3),
                    "total_delay_min": round(result.total_delay_min, 3),
                    "max_congestion_ratio": round(result.max_congestion_ratio, 3),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "time_slice_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    robustness_rows = []
    for plan_name in ["baseline", "am_optimized", "pm_optimized", "robust"]:
        plan_df = summary_df[summary_df["plan"] == plan_name]
        best_objective = float(plan_df["objective"].min())
        worst_objective = float(plan_df["objective"].max())
        mean_objective = float(plan_df["objective"].mean())
        robustness_rows.append(
            {
                "plan": plan_name,
                "mean_objective": round(mean_objective, 3),
                "objective_range_pct": round(
                    100.0 * (worst_objective - best_objective) / max(best_objective, 1e-6), 2
                ),
            }
        )

    robustness_df = pd.DataFrame(robustness_rows)
    robustness_path = output_dir / "robustness_summary.csv"
    robustness_df.to_csv(robustness_path, index=False)

    sample_pairs = list(peak_demands.keys())[:6]
    am_comparison_df = path_comparison_table(
        graph,
        sample_pairs,
        baseline_times=baseline_results["AM"].edge_times,
        optimized_times=am_result.edge_times,
    )
    am_comparison_path = output_dir / "path_comparison_am.csv"
    am_comparison_df.to_csv(am_comparison_path, index=False)

    pm_comparison_df = path_comparison_table(
        graph,
        sample_pairs,
        baseline_times=baseline_results["PM"].edge_times,
        optimized_times=pm_result.edge_times,
    )
    pm_comparison_path = output_dir / "path_comparison_pm.csv"
    pm_comparison_df.to_csv(pm_comparison_path, index=False)

    am_split_df = pd.DataFrame(
        [{"node": k, "optimized_split_factor": v} for k, v in sorted(am_splits.items())]
    )
    am_split_path = output_dir / "optimized_signal_splits_am.csv"
    am_split_df.to_csv(am_split_path, index=False)

    pm_split_df = pd.DataFrame(
        [{"node": k, "optimized_split_factor": v} for k, v in sorted(pm_splits.items())]
    )
    pm_split_path = output_dir / "optimized_signal_splits_pm.csv"
    pm_split_df.to_csv(pm_split_path, index=False)

    robust_split_df = pd.DataFrame(
        [{"node": k, "optimized_split_factor": v} for k, v in sorted(robust_splits.items())]
    )
    robust_split_path = output_dir / "optimized_signal_splits_robust.csv"
    robust_split_df.to_csv(robust_split_path, index=False)

    figure_path = output_dir / "congestion_comparison.png"
    plot_congestion_comparison(
        graph,
        baseline_congestion=baseline_results["AM"].edge_congestion,
        optimized_congestion=am_result.edge_congestion,
        output_path=figure_path,
    )

    robustness_figure_path = output_dir / "robustness_comparison.png"
    plot_time_slice_robustness(summary_rows, robustness_figure_path)

    am_baseline_avg = baseline_results["AM"].avg_travel_time_min
    am_optimized_avg = am_result.avg_travel_time_min
    pm_baseline_avg = baseline_results["PM"].avg_travel_time_min
    pm_optimized_avg = pm_result.avg_travel_time_min
    am_improvement = 100.0 * (am_baseline_avg - am_optimized_avg) / max(am_baseline_avg, 1e-6)
    pm_improvement = 100.0 * (pm_baseline_avg - pm_optimized_avg) / max(pm_baseline_avg, 1e-6)

    print("Quantum Traffic Optimization for Kathmandu")
    print("-" * 48)
    print(summary_df.to_string(index=False))
    print("\nRobustness summary:")
    print(robustness_df.to_string(index=False))
    print(f"\nAM improvement vs baseline: {am_improvement:.2f}%")
    print(f"PM improvement vs baseline: {pm_improvement:.2f}%")
    print(f"Time-sliced metrics CSV: {summary_path}")
    print(f"Robustness CSV: {robustness_path}")
    print(f"AM path comparison CSV: {am_comparison_path}")
    print(f"PM path comparison CSV: {pm_comparison_path}")
    print(f"AM signal splits CSV: {am_split_path}")
    print(f"PM signal splits CSV: {pm_split_path}")
    print(f"Robust signal splits CSV: {robust_split_path}")
    print(f"Visualization: {figure_path}")
    print(f"Robustness visualization: {robustness_figure_path}")


if __name__ == "__main__":
    main()

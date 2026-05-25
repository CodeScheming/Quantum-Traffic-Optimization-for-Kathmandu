# Quantum Traffic Optimization for Kathmandu

A practical prototype for testing **quantum-inspired optimization** on urban traffic in Nepal.

## What this project does

- Optimizes traffic-light split factors across intersections.
- Routes vehicles over a Kathmandu-inspired road network.
- Simulates congestion using a flow assignment model.
- Compares shortest paths under free-flow, baseline, and optimized conditions.
- Produces map-style visual output and CSV summaries.

## Research angle

**Quantum-inspired optimization for urban mobility in Nepal**

This MVP uses simulated annealing as a quantum-inspired search method over discrete signal timing states. The same formulation can later be mapped to QUBO/Ising for execution on specialized solvers.

## Project structure

- `data/kathmandu_nodes.csv`: node metadata and coordinates.
- `data/kathmandu_edges.csv`: road links, speeds, and capacities.
- `src/traffic_model.py`: simulation and optimization logic.
- `src/visualize.py`: congestion comparison figure generation.
- `src/main.py`: end-to-end experiment runner.
- `outputs/`: generated results after running.

## Model summary

1. Build directed network of Kathmandu intersections and road links.
2. Load peak-hour origin-destination demand.
3. Baseline case: fixed signal split factor of 0.50 at each node.
4. Optimization case: choose split from {0.35, 0.50, 0.65} for each node.
5. Evaluate each plan with iterative assignment + BPR congestion function.
6. Objective combines:
   - average travel time,
   - total delay,
   - max congestion ratio.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

## Outputs

After running, check `outputs/` for:

- `metrics.csv`: scenario-level metrics.
- `path_comparison.csv`: shortest-path comparison for sample ODs.
- `optimized_signal_splits.csv`: best split factor per node.
- `congestion_comparison.png`: baseline vs optimized congestion map.

## Next improvements

- Add time-dependent demand (AM/PM wave patterns).
- Calibrate capacities with real Kathmandu traffic counts.
- Add agent-based vehicle simulation loop.
- Integrate OpenStreetMap network extraction.
- Export QUBO matrix to run on external quantum tools.

# Kathmandu traffic optimization

Run:  pip install -r requirements.txt && cd src && python main.py
(main.py reads ../data/kathmandu_nodes.csv + kathmandu_edges.csv, writes ../outputs/)

## data/
- kathmandu_nodes.csv / kathmandu_edges.csv : expanded network, 22 nodes, 78 directed edges (used by main.py)
- kathmandu_nodes_updated.csv / kathmandu_edges_updated.csv : original 10-node network with corrected coordinates
- kathmandu_traffic_synthetic.csv : SIMULATED hourly volume/speed, 120 days (not measured data)

## What is real vs estimated
- Node coordinates: corrected from memory of known junction locations (~100-200 m accuracy). Verify on a map.
- Edge distance_km: estimated = straight-line x 1.15 (ring road) or 1.3 (city streets). Not surveyed.
- Speeds / capacities: class-based values (ring road 45 km/h & 2000 vph, arterial 30 & 1500, core 20 & 1000) following a published Kathmandu Valley study. Not per-link measurements.
- Demands in traffic_model.py are illustrative.

## Code changes vs original
- Signal split now trades off green time between a node's main outgoing edge and its other approaches
  (0.5 = neutral). Before, 0.65 at every node always won, so AM/PM/robust plans were identical.
- Demands added for the 12 new nodes; MSA iterations 7 -> 20; fixed literal "\n" prints.
- src/generate_synthetic_data.py regenerates the expanded network + synthetic series (expects the *_updated.csv files in its working directory).

# Autonomous Delivery Agent under Uncertainty and Competition

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c` (grid 35×35, adversary `interceptor`, slip 0.25, depth 5, twists `wind_drift` + `teleport_tunnels`). Third twist: *limited carrying capacity* (K=2) — **approved and integrated**.

## Abstract
We build an autonomous delivery agent for a unique generated grid city under slip uncertainty and an interceptor rival. All core algorithms (BFS, UCS, DLS, IDS, Greedy, A*, Minimax, Alpha-Beta) are implemented from scratch. We design an admissible MST-based heuristic and a four-feature evaluation function, integrate an LLM dispatcher with a validation layer, and reproduce every result with one command.

## I. Introduction
Problem, uniqueness (instance + twists + own heuristic/eval), and contributions.

## II. Part A — World Model and Agent Formalisation
PEAS, environment classification, agent type. See `report/partA_world_model.md`. Vectorised cost map ≈22× faster than a pure-Python loop (`artifacts/partA_benchmark.txt`).

## III. Part B — Route Planning
From-scratch planners; own MST heuristic (admissible; empirically inconsistent → A* reopens); capacity K=2 (2 depot loads, optimal 239); comparison vs baselines; greedy gap 117%; IDS memory study. See `report/partB_analysis.md`, `artifacts/partB.txt`.

## IV. Part C — The Rival Agent
Reduced pursuit-evasion game; Minimax ≡ Alpha-Beta; pruning savings grow with depth (4.8%→76%); slip/replanning extra cost; weight tuning; 30 games win 86.7% (95% CI 70.3–94.7). See `report/partC_analysis.md`, `artifacts/partC*.txt`.

## V. Part D — LLM Dispatcher
Tools `plan_route`/`simulate`/`twist_info`; 20 requests; validation lifts success 70%→75%; error taxonomy; traces mapped to Sense–Reason–Act. See `report/partD_analysis.md`, `report/partD_traces.md`.

## VI. Part E — Integration, UI and Evaluation
Streamlit UI; `run_all.py`; 30 scenarios/config (A* 253.8±23.7, 3587 nodes; UCS 259.9; Greedy 545.3); ablation (position component cuts nodes 3758→3265); failure analysis. See `report/partE_analysis.md`.

## VII. Ethics and Reflection (half page)
Autonomous delivery and an LLM dispatcher can affect people: a wrong route may delay medicine/food, a misread dispatcher request may send a courier into a blocked or unsafe area, and the rival's interference could cause collisions or missed deliveries. Our safeguards: (1) a validation layer that rejects/corrects invalid LLM arguments before any action; (2) deterministic, seeded, reproducible planning so results are auditable; (3) the agent re-plans after every slip rather than trusting a stale plan; (4) full name/CMS stamping on every output for accountability; (5) a human-in-the-loop UI that lets an operator inspect and override the plan. We do not deploy the agent in the real world; this is a research simulation.

## VIII. Conclusion
Summary and future work (approve third twist; richer rival; real LLM).

## References
[1] Russell & Norvig, AIMA. [2] Instructor OEL spec and `oel_instance.py`.

---
*Every figure/table/console log/UI screen carries the stamp above (G1). All numbers regenerate from the CMS IDs via `oel_instance.py` and `python run_all.py`.*
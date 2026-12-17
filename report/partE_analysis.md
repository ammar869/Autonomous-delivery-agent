# Part E — Evaluation

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c`. 30 seeded scenarios per configuration.

## E3. Scenarios (mean ± 95% CI)

| config | success | cost (mean ± 95% CI) | nodes |
|---|---|---|---|
| astar | 96.7% | 253.8 ± 23.7 | 3587 |
| ucs | 100.0% | 259.9 ± 23.3 | 11248 |
| greedy | 100.0% | 545.3 ± 67.3 | 2214 |

## Ablation (heuristic with/without position component)

- full nodes 3265 vs ablated 3758
- full cost 258.7 vs ablated 255.7

## Failure analysis

- failures 1/90 (1.1%), reasons {'node_cap_exceeded': 1}

Failures are dominated by the node cap on hard scenarios; the LLM dispatcher error taxonomy is in `report/partD_analysis.md`.
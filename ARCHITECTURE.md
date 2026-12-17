# ARCHITECTURE — Autonomous Delivery Agent under Uncertainty and Competition

> Modular Python architecture. Every module maps to a requirement ID from REQUIREMENTS.md.
> No instance values, twists, or results are hard-coded; all instance data flows from an
> `Instance` object produced by the instructor's `oel_instance.py` (X1).

---

## 1. Design Principles

1. **Instance-driven**: a single `Instance` dataclass is the source of truth; every component consumes it. Enables the viva live-change (G3) by re-instantiating and re-planning.
2. **From-scratch algorithms** isolated in `planning/` and `rival/` with **no** banned imports (G4). A CI-style test greps for banned modules.
3. **Determinism & reproducibility**: all randomness via a seeded `numpy Generator` derived from CMS IDs (G2, G8).
4. **Explainability**: every algorithm returns a `SearchResult` / `GameResult` carrying nodes expanded, path, cost, and (for LLM) full Thought/Action/Observation trace (D5).
5. **Stamping at the boundary**: a `stamp()` wrapper is applied in `run_all.py`, UI, and every figure/table writer (G1).

---

## 2. Package Layout

```
autonomous_delivery_agent/
  __init__.py
  config/
    instance.py          # Instance dataclass + loader adapter around oel_instance.py (X1)
    stamp.py             # wraps oel_instance.stamp(); asserts non-empty
    seeds.py             # derive per-scenario seeds from CMS IDs (E3)
  world/
    grid.py              # NumPy grid, terrain, obstacles (A1)
    costmap.py           # vectorised cost-map build + pure-Python baseline (A1,A2)
    state.py             # DeliveryState: pos, delivered frozenset, fuel, budget, time (B2)
    dynamics.py          # transition model: slip, wind, one-way, tolls, fog, fuel (U2,C3)
    twists.py            # twist feature flags -> state/cost/transition hooks (U2)
  planning/
    node.py              # search node + priority queue wrapper
    bfs.py  ucs.py  dls.py  ids.py  greedy.py  astar.py   # from scratch (B1)
    delivery_problem.py  # build search problem from Instance + DeliveryState (B2)
    heuristics.py        # own h + 2 baselines (B3,B4); admissibility/consistency tests
    compare.py           # nodes/time/peak-mem/cost comparison harness (B4,B5,B6)
  rival/
    game.py              # reduced game: local window / junction graph (C1)
    minimax.py           # from scratch (C2)
    alphabeta.py         # from scratch + own move ordering (C2)
    evaluation.py        # own eval fn, >=4 weighted features (C4)
    move_ordering.py     # own ordering heuristic (C2)
    rival_policy.py      # chaser / blocker / interceptor using search depth (U1)
    replan.py            # slip handling + replanning loop (C3)
  llm/
    agent.py             # LangChain/equivalent agent (D1)
    tools.py             # plan_route, simulate, custom twist tool (D1)
    validation.py        # argument validation vs Instance (D4)
    requests.py          # 20 NL dispatcher requests (D2)
    trace.py             # Thought/Action/Observation capture + Sense-Reason-Act map (D5)
  experiments/
    scenarios.py         # seeded scenario generator, >=30/config (E3)
    metrics.py           # mean, 95% CI, win/draw/loss (C5,E3)
    ablation.py          # heuristic component ablation (E3)
    failure.py           # failure analysis + LLM error log (D3,E3)
    runner.py            # orchestrates all experiments -> tables/figures
  ui/
    app.py               # Streamlit (or pygame/tkinter) UI (E1)
  run_all.py             # single entry point (E2,G8)
  report/                # IEEE report source + generated figures/tables
  tests/                 # unit + property tests per algorithm
requirements.txt
README.md
```

---

## 3. Key Abstractions (interfaces)

### 3.1 `Instance` (config/instance.py) — `[FROM oel_instance.py]`
Fields: `grid_size`, `terrain_cost_table`, `obstacle_density`, `start`, `stops[4..6]`,
`rival_type ∈ {chaser,blocker,interceptor}`, `slip_prob ∈ [0.10,0.30]`, `rival_depth ∈ [3,6]`,
`twists: [Twist, Twist]`, `third_twist`, `members[(name,cms)]`, `seed`.
`Instance.stamp()` → G1 line. **No defaults invented**; missing file = hard error (X1).

### 3.2 `DeliveryState` (world/state.py) — B2
`(pos, delivered: frozenset[int], fuel, budget, time_step)`. Hashable for closed sets.
Twist fields added conditionally (fuel/budget/time) so state space genuinely changes (U2).

### 3.3 Search algorithm contract (planning/*)
```
def search(problem, limit=None) -> SearchResult(path, cost, nodes_expanded, peak_memory, complete)
```
Uniform signature so `compare.py`, LLM `plan_route`, and UI all call the same interface.
- DLS/IDS accept `depth_limit`; IDS accepts `memory_limit` (node cap) for B6.
- All use a shared `Node`/`Frontier`; **no** networkx/simpleai/AIMA imports (G4).

### 3.4 Heuristics (planning/heuristics.py) — B3,B4
- `h_own(state)`: **candidate** = MST over {current pos} ∪ {remaining stops} with edge weights = min-cost path distance (admissible: any delivery tour contains a spanning tree; MST ≤ tour). *Proposal — finalize after X1/X2.*
- `h_manhattan_scaled`: Manhattan × min terrain cost (baseline).
- `h_farthest`: distance to farthest undelivered stop (baseline).
- `test_admissible()` / `test_consistency()`: empirical checks on the instance (B3).

### 3.5 Rival game (rival/*) — C1,C2
`ReducedGame` built from a local window / junction graph. `minimax(state,depth)` and
`alphabeta(state,depth,alpha,beta)` from scratch; `move_ordering` orders moves by own eval.
`node_counts_by_depth()` → table for C2.

### 3.6 Evaluation function (rival/evaluation.py) — C4
Weighted sum of **≥4 features** (proposal): parcels delivered Δ, distance-to-nearest-undelivered,
rival threat/proximity, remaining fuel/budget. `tune_weights()` grid search (C4).

### 3.7 LLM layer (llm/*) — D1–D5
`tools.py`: `plan_route`, `simulate`, `custom_twist_tool`. `validation.py` checks args vs
`Instance` before execution. `trace.py` records Thought/Action/Observation and maps to
Sense–Reason–Act.

---

## 4. Data Flow

```
oel_instance.py ──► Instance ──► world (grid/costmap/dynamics)
                                   │
                 ┌─────────────────┼───────────────────────────┐
                 ▼                 ▼                           ▼
          planning (B)        rival (C)                  llm (D)
                 │                 │                           │
                 └────────► experiments (E) ◄──────────────────┘
                                   │
                            run_all.py ──► tables/figures (stamped) ──► report (IEEE)
                                   │
                                 ui/app.py (stamped)
```

---

## 5. Cross-Cutting Concerns

- **Stamping (G1):** `stamp.py` wraps `oel_instance.stamp()`; `run_all.py` and UI assert it is non-empty before writing any artifact.
- **Reproducibility (G8/E3):** `seeds.py` derives scenario seeds from CMS IDs; all RNG is `np.random.default_rng(seed)`.
- **Live change (G3):** `Instance` is immutable-ish; a parameter override path re-runs `planning`/`rival` in-process; target < 5 min (cache cost map, warm-start heuristics).
- **Prohibited-import guard (G4):** `tests/test_no_banned_imports.py` scans source for banned modules.
- **Performance (A2, C3, G3):** vectorised cost map; A* with consistent h; alpha-beta with ordering; bounded replanning.

---

## 6. Proposed Heuristic & Evaluation (non-textbook) — for approval

- **Heuristic (Part B):** MST-based admissible heuristic over current position + remaining stops (see 3.4). Distinct from textbook Manhattan; stronger than both baselines.
- **Evaluation (Part C):** 4-feature weighted sum (see 3.6) with grid-searched weights.
- Both are **proposals**; final forms depend on X1 (instance) and X2 (third twist).

---

## 7. Per-Algorithm Contract (inputs / outputs / invariants / complexity / tests)

| Algorithm | Inputs | Outputs | Invariants | Complexity | Test strategy |
|-----------|--------|---------|-----------|-----------|---------------|
| BFS | problem, (limit) | path, cost, nodes, mem | shortest in **unweighted**; FIFO; no revisit via closed set | O(V+E), mem O(b^d) | unit on tiny hand grid; compare vs brute force |
| UCS | problem | optimal-cost path | priority = g; non-neg costs; closed set safe | O((V+E)logV) | vs Dijkstra-free brute force on small grid |
| DLS | problem, depth_limit | path/cutoff | no revisit on current path (path set) | O(b^d) | cycle test; depth-limit cutoff test |
| IDS | problem, memory_limit | optimal path | iterative deepening; path-set cycle check | O(b^d) time, O(bd) mem | compare to BFS/UCS cost; memory-cap behavior (B6) |
| Greedy | problem, h | path (not optimal) | priority = h; may be suboptimal | O((V+E)logV) | show suboptimal case vs A* |
| A* | problem, h | optimal path | h admissible ⇒ optimal; closed set with reopen if inconsistent | O(b^d) worst | admissible ⇒ optimal vs UCS; consistency empirical (B3) |
| Minimax | game, depth | best value+move | full-width; deterministic | O(b^d) | vs brute force on tiny game |
| Alpha-Beta | game, depth, α,β | best value+move | returns same value as Minimax; prunes | O(b^{d/2}) best | equality vs Minimax; node-count < Minimax (C2) |

All algorithms live in `planning/` and `rival/` and are implemented **from scratch** (G4).
# DEVELOPMENT ROADMAP — Autonomous Delivery Agent

> Sequence is driven by **technical dependencies**, not by Part order. Each phase lists the
> requirement IDs it satisfies, its dependencies, and its exit criterion (definition of done).
> No instance values, twists, or results are assumed; X1–X4 from REQUIREMENTS.md gate Phase 0.

---

## Phase 0 — Prerequisites & Unblocking (gates everything)

- Obtain `oel_instance.py` and the **3 members' CMS IDs** (X1).
- Confirm **group size 3–4** (X3).
- Decide **UI framework** (Streamlit recommended for speed of E1) and **LLM provider** (hosted vs local) (X4).
- Draft **third twist** paragraph; submit for instructor approval (X2/U3).
- **Exit:** `Instance` loads; `stamp()` prints names+IDs; third twist approved or explicitly deferred.

## Phase 1 — World Model (Part A) · deps: Phase 0
- `world/grid.py`, `world/costmap.py` (vectorised + pure-Python baseline), `world/state.py`, `world/dynamics.py`, `world/twists.py`.
- PEAS + environment classification + agent-type write-up (A3–A5).
- **Exit:** A1–A5 done; speed-up benchmark (A2) recorded; cost map visual (stamped).

## Phase 2 — Search Core (Part B algorithms) · deps: Phase 1
- `planning/node.py`, `bfs/ucs/dls/ids/greedy/astar.py`, `delivery_problem.py`.
- **Exit:** B1, B2 done; all six planners pass `tests/` on tiny grids; `test_no_banned_imports` green.

## Phase 3 — Heuristics & Comparison (Part B analysis) · deps: Phase 2
- `heuristics.py` (own h + 2 baselines), admissibility proof + empirical consistency (B3), `compare.py` (B4), inadmissible-variant gap (B5), IDS memory-limit study (B6).
- **Exit:** B3–B6 tables/figures produced (stamped); own h proven admissible & consistent on instance.

## Phase 4 — Rival Game (Part C core) · deps: Phase 1 (uses dynamics/state)
- `rival/game.py`, `minimax.py`, `alphabeta.py`, `move_ordering.py`, `evaluation.py`, `rival_policy.py`.
- **Exit:** C1, C2 done; node-count-by-depth table + pruning % (stamped); alpha-beta value == minimax.

## Phase 5 — Uncertainty & Replanning (Part C analysis) · deps: Phase 4
- `rival/replan.py`: slip application, replan-after-slip, frequency/extra-cost metrics (C3); weight tuning grid search (C4); ≥30 games + CIs (C5).
- **Exit:** C3–C5 done; win/draw/loss with 95% CI (stamped).

## Phase 6 — LLM Dispatcher (Part D) · deps: Phase 2 (plan_route), Phase 1 (simulate), Phase 1 twist (custom tool)
- `llm/agent.py`, `tools.py`, `validation.py`, `requests.py` (20 requests), `trace.py`.
- **Exit:** D1–D5 done; LLM-vs-direct comparison table; validation improvement shown; ≥2 ToA/Observation traces mapped to Sense–Reason–Act.

## Phase 7 — Experiment Harness (Part E) · deps: Phases 3,5,6
- `experiments/scenarios.py` (≥30/config, CMS-seeded), `metrics.py` (mean + 95% CI), `ablation.py`, `failure.py`, `runner.py`.
- **Exit:** E3 done; ablation + failure analysis (stamped).

## Phase 8 — UI (Part E) · deps: Phases 2,4 (route + rival), Phase 0 (params)
- `ui/app.py`: grid, route, rival, algorithm chooser, parameter editor, on-screen stamp.
- **Exit:** E1 done; changing a parameter re-plans live.

## Phase 9 — Integration & Reproducibility (Part E) · deps: all
- `run_all.py` reproduces every table/figure (E2/G8); `README.md`, `requirements.txt`.
- **Exit:** single command regenerates report artifacts; clean run from scratch.

## Phase 10 — Report, Viva Prep, Hardening · deps: Phase 9
- IEEE 8–10 page report (DL2); ethics/reflection half-page (E4); viva live-change drill (G3, <5 min); `tests/` full pass.
- **Exit:** all deliverables DL1–DL4 ready; live-change rerun < 5 min verified.

---

## Dependency Graph (condensed)

```
Phase0
  ├─► Phase1 ─► Phase2 ─► Phase3 ─┐
  │        └────────► Phase4 ─► Phase5 ─┤
  │        └──────────────────────────► Phase6
  └─► (Phase3,5,6) ─► Phase7
        (Phase2,4,0) ─► Phase8
              all ─► Phase9 ─► Phase10
```

## Critical Path
`Phase0 → Phase1 → Phase2 → Phase3 → Phase7 → Phase9 → Phase10`.
Phase 4/5 (rival) and Phase 6 (LLM) run in parallel after Phase 1/2 and feed Phase 7.

## Parallelization (for a 3–4 member group)
- Member A: Phases 1–3 (world + planning).
- Member B: Phases 4–5 (rival).
- Member C: Phase 6 (LLM) + Phase 8 (UI).
- Member D (if 4): Phases 7/9/10 (experiments, integration, report).
- **Rule:** every member must be able to explain **all** parts (G6) — cross-review each PR.

## Risk Gates (see VIVA_PREPARATION.md for mitigations)
- X1 unresolved ⇒ Phase 0 blocks all; do not fabricate instance.
- X2 unresolved ⇒ state-space design (Phases 1–5) incomplete; keep twist hooks abstract.
- Performance (G3) ⇒ verify <5 min rerun at Phase 9/10.
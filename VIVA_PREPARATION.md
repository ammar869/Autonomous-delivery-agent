# VIVA PREPARATION — Autonomous Delivery Agent

> The viva tests **individual understanding of the whole system** (G6), a **live parameter
> change with <5 min rerun** (G3), and **authenticity** (instructor regenerates the instance
> from CMS IDs and cross-checks numbers, §6). This file lists likely questions, required
> justifications, risks, and mitigations. No results or instance values are invented.

---

## 1. Authenticity & Integrity (R3, §6)

- Every member can explain **every line** of the submission (G6).
- All numbers regenerable from CMS IDs via `oel_instance.py`; identical numbers across groups = copying.
- No banned library calls for BFS/UCS/DLS/IDS/Greedy/A*/Minimax/Alpha-Beta (G4); `tests/test_no_banned_imports.py` proves it.
- AI-assistant use is allowed but must be explainable; keep a short note of what was AI-assisted.

## 2. Live-Change Drill (G3) — must pass < 5 min

- Be ready to change **one** of: slip probability, a stop location, a twist flag.
- Steps: edit param → re-instantiate `Instance` → re-run affected planner/rival → show stamped output.
- Optimizations that make this fast: cached vectorised cost map, warm-started heuristics, bounded replanning.
- Rehearse at Phase 9/10; record the measured rerun time.

## 3. Core Conceptual Questions (with required justification)

| Topic | Likely question | What you must be able to justify |
|-------|-----------------|----------------------------------|
| PEAS (A3) | Give PEAS for your instance incl. both twists | Performance measure, Environment, Actuators, Sensors — tied to twists |
| Env classification (A4) | Observable? Deterministic? Episodic? Static? Discrete? Single/multi-agent? | Each axis justified **with reference to twists** (e.g. fog ⇒ partially observable; slip ⇒ stochastic) |
| Agent type (A5) | Goal- vs utility-based; why reflex fails | Reflex fails due to long-horizon delivery + uncertainty + competition |
| Admissibility (B3) | **Why is your heuristic admissible?** | Own h never overestimates; proof + consistency test = 0 violations |
| Consistency (B3) | Empirical consistency result | h(n) ≤ c(n,n') + h(n') on instance; report violations |
| Inadmissible variant (B5) | Show a faster-but-worse plan + gap | Weighted A*/greedy example with measured cost gap |
| IDS memory (B6) | IDS vs A* under memory limit; avoid path revisits | Path-set cycle check; O(bd) memory vs A* memory |
| Minimax/Alpha-Beta (C2) | Node counts by depth; why pruning % varies | Move ordering effect; alpha-beta value == minimax |
| Slip vs determinism (C3) | What breaks if slip = 0.5 | Replan frequency ↑, extra cost ↑, deterministic assumption more wrong; admissibility unaffected (costs ≥ 0) |
| Evaluation (C4) | Justify ≥4 features + weights; tuning | Each feature's role; grid-search evidence |
| LLM (D3/D4) | Why did the LLM fail on request 14 | Wrong tool / invented args / ignored constraint; validation layer effect |
| Sense–Reason–Act (D5) | Map trace to Lab 3 cycle | Thought=Reason, Action=Act, Observation=Sense |

## 4. Twists-Specific Questions (U2)

- For **each** assigned twist: how does it change **state space / cost function / transition model**? (not just UI)
- For the **third twist**: state the rule, its approval status, and its formal effect.
- "What if two twists interact?" — describe combined transition/cost handling.

## 5. Uniqueness / Anti-Plagiarism (U1–U5, R3)

- Regenerate instance live from CMS IDs; show names/IDs/key numbers match the report.
- Explain why your heuristic/eval differ from textbook (U4/G9).
- Show `stamp()` on screen, console, figures, tables (G1).

## 6. Implementation & Originality (weight 30)

- Walk through one from-scratch algorithm line by line (e.g. A* with closed-set reopen rule).
- Show the banned-import guard test passing.
- Explain twist integration points in `world/twists.py` and `world/dynamics.py`.

## 7. Model Selection & Training (weight 20)

- Justify heuristic choice over baselines (nodes/time/memory/cost trade-off).
- Justify evaluation features + weights; show tuning evidence.
- Justify LLM tool design + validation layer.

## 8. Deployment & UI (weight 15)

- Demo: choose algorithm, change a parameter, show route + rival + stamp.
- Run `python run_all.py` to reproduce a table/figure on demand.

## 9. Documentation & Reporting (weight 15)

- IEEE 8–10 pages; experiments with 95% CI; ablation; failure analysis; ethics half-page.

---

## 10. Risk Register & Mitigations

| Risk | Impact | Mitigation |
|------|--------|-----------|
| X1 `oel_instance.py`/CMS IDs missing | Cannot generate instance or numbers | Obtain before Phase 0; never fabricate |
| X2 third twist unapproved | State-space design incomplete | Keep twist hooks abstract; finalize after approval |
| Live change > 5 min | Fails G3 | Cache cost map, warm-start, bounded replan; rehearse |
| Slip = 0.5 at viva | Replanning explodes | Cap replan budget; show graceful degradation; admissibility unaffected |
| LLM nondeterminism | Reproducibility doubts | Seed/cache LLM calls; log full traces; validation layer |
| Member can't explain a part | R4 individual penalty | Cross-review every PR; each member presents all parts |
| Banned import slips in | R3 plagiarism | CI grep test; code review |
| Group of 5 | Negative marking | Confirm 3–4 members (X3) |
| Identical numbers to another group | Copying flag | Unique instance + own h/eval + seeded scenarios |

## 11. Pre-Viva Checklist

- [ ] `run_all.py` reproduces all tables/figures from clean checkout.
- [ ] Live-change rerun measured < 5 min.
- [ ] `stamp()` on every artifact.
- [ ] Banned-import test green.
- [ ] Each member can present every part.
- [ ] Third twist approval recorded (or explicitly deferred with instructor note).
- [ ] Report IEEE 8–10 pages with CIs, ablation, failure analysis, ethics.
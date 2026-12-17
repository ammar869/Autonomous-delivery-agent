# Part B — Route Planning: Heuristic Design and Comparison

Ammar Hassan (534672) | Alyan Khan (534664) | Abdul Mohiz (534658)

Instance `79d1e83c`, grid 35×35.

## B3. Own heuristic and admissibility proof

**Own heuristic (MST).** For a state with current cell `p` and remaining stops `R`, build the complete graph on `{p} ∪ R` whose edge weights are the exact cheapest-path costs between cells (from-scratch Dijkstra). `h(n)` = total weight of a minimum spanning tree of that graph.

**Admissibility proof.** Any feasible continuation that delivers all of `R` induces, on `{p} ∪ R`, a connected spanning walk; the edges it traverses form a connected spanning subgraph, which contains a spanning tree. Its cost is at least the weight of a *minimum* spanning tree, so `MST ≤ true remaining cost`. Hence `h` never overestimates and is admissible. `h(goal)=0`.

**Consistency (empirical).** MST is admissible but, as the check below shows, **not** consistent on this instance. A* therefore relies on **reopening** states when a cheaper `g` is found (implemented via the `best_g` map), which preserves optimality even with an inconsistent-but-admissible heuristic. Consistency is heuristic-dependent; see the per-heuristic violation counts below.

## B4. Comparison vs baselines (A*)

```
algorithm                  cost    nodes         ms      memKB  ok
------------------------------------------------------------------
A*(zero)                  239.0    11739     701.81     3228.2 True
A*(manhattan_scaled)      239.0    10422     671.01     2695.5 True
A*(farthest)              239.0     3162     239.29     1003.4 True
A*(mst)                   239.0     2562     263.81      711.7 True
```

Baselines: `manhattan_scaled` = Manhattan-to-nearest × min terrain cost; `farthest` = exact distance to farthest remaining stop; `zero` = UCS.

## B3 (empirical). Consistency

- `mst`: edges checked 15359, violations 3103 (consistent=False), h(goal)=0: True.
- `manhattan_scaled`: edges checked 15359, violations 5 (consistent=False), h(goal)=0: True.
- `farthest`: edges checked 15359, violations 0 (consistent=True), h(goal)=0: True.

## B5. Inadmissible-but-faster variant

Greedy best-first expands 1915 nodes (vs A* 2562) but returns cost 519.0 vs optimal 239.0 — a gap of 280.0 (117.15%). This is the faster-but-worse plan.

## B6. IDS under a memory/work limit vs A*

Full instance. Cap = 150000 node expansions.

- A*: complete=True, nodes=2562, peak mem 723.1 KB, cost=239.0
- IDS: complete=False, nodes=150016, peak mem 42.7 KB, cost=inf

IDS uses O(bd) memory and avoids revisiting states on the current path via a path set (cycle check) in DLS; A* stores a global frontier/closed set and thus uses more memory but finds the goal in one pass. On the full-depth instance IDS is **work-capped** (it re-explores from scratch at each depth and is exponential in solution depth), so it uses tiny memory but does not finish within the cap; on small grids (see tests) IDS completes with the optimal cost. This is the classic time/memory trade-off between IDS and A*.

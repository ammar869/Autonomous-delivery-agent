"""Part B runner (B3-B6): heuristic comparison, consistency, gap, IDS memory.

Run: python run_partB.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.setrecursionlimit(100000)

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.planning.compare import (
    compare_heuristics,
    inadmissible_gap,
    ids_memory_vs_astar,
)
from autonomous_delivery_agent.planning.analysis import (
    empirical_consistency,
    h_at_goal_is_zero,
)
from autonomous_delivery_agent.planning.heuristics import HeuristicContext, make_heuristic

OUT = Path("artifacts")
REPORT = Path("report")


def _table(rows) -> str:
    head = f"{'algorithm':22s} {'cost':>8s} {'nodes':>8s} {'ms':>10s} {'memKB':>10s} {'ok':>3s}"
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r.algorithm:22s} {r.cost:8.1f} {r.nodes_expanded:8d} "
                     f"{r.runtime_ms:10.2f} {r.peak_mem_kb:10.1f} {str(r.complete):>3s}")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    inst = load_instance()
    ctx = HeuristicContext(inst)

    # B4: comparison
    rows = compare_heuristics(inst)
    b4 = _table(rows)

    # B3: consistency + h(goal)=0
    cons = {}
    for name in ["mst", "manhattan_scaled", "farthest"]:
        h = make_heuristic(name, ctx)
        c = empirical_consistency(inst, h)
        c["h_goal_zero"] = h_at_goal_is_zero(inst, h)
        cons[name] = c

    # B5: inadmissible-but-faster gap
    gap = inadmissible_gap(inst)

    # B6: IDS memory vs A* on the full instance (IDS is work-capped)
    mem = ids_memory_vs_astar(inst, cap=150000)

    out = []
    out.append(stamp())
    out.append(f"instance_id={inst.instance_id} grid_size={inst.grid_size}")
    out.append("")
    out.append("B4. A* heuristic comparison (nodes / runtime / peak mem / cost)")
    out.append(b4)
    out.append("")
    out.append("B3. Empirical consistency (violations should be 0) and h(goal)=0")
    for name, c in cons.items():
        out.append(f"  {name:18s} edges={c['edges_checked']} violations={c['violations']} "
                   f"consistent={c['consistent']} h(goal)=0:{c['h_goal_zero']}")
    out.append("")
    out.append("B5. Inadmissible-but-faster (greedy best-first) vs optimal A*")
    out.append(f"  optimal_cost={gap['optimal_cost']:.1f} greedy_cost={gap['greedy_cost']:.1f} "
               f"gap={gap['gap']:.1f} ({gap['gap_pct']:.2f}%) "
               f"nodes opt={gap['optimal_nodes']} greedy={gap['greedy_nodes']}")
    out.append("")
    out.append("B6. IDS under node/memory cap vs A* (full instance)")
    out.append(f"  cap={mem['cap']}")
    out.append(f"  A*  complete={mem['astar']['complete']} nodes={mem['astar']['nodes']} "
               f"ms={mem['astar']['ms']:.1f} memKB={mem['astar']['mem_kb']:.1f} cost={mem['astar']['cost']}")
    out.append(f"  IDS complete={mem['ids']['complete']} nodes={mem['ids']['nodes']} "
               f"ms={mem['ids']['ms']:.1f} memKB={mem['ids']['mem_kb']:.1f} cost={mem['ids']['cost']}")
    text = "\n".join(out)
    print(text)

    (OUT / "partB.txt").write_text(text, encoding="utf-8")
    (OUT / "partB.json").write_text(json.dumps(
        {"stamp": stamp(), "B4": [r.__dict__ for r in rows], "B3": cons,
         "B5": gap, "B6": mem}, indent=2), encoding="utf-8")

    _write_report(inst, rows, cons, gap, mem)


def _write_report(inst, rows, cons, gap, mem) -> None:
    md = []
    md.append("# Part B — Route Planning: Heuristic Design and Comparison\n")
    md.append(stamp())
    md.append(f"\nInstance `{inst.instance_id}`, grid {inst.grid_size}×{inst.grid_size}.\n")
    md.append("## B3. Own heuristic and admissibility proof\n")
    md.append("**Own heuristic (MST).** For a state with current cell `p` and remaining "
              "stops `R`, build the complete graph on `{p} ∪ R` whose edge weights are the "
              "exact cheapest-path costs between cells (from-scratch Dijkstra). "
              "`h(n)` = total weight of a minimum spanning tree of that graph.\n")
    md.append("**Admissibility proof.** Any feasible continuation that delivers all of `R` "
              "induces, on `{p} ∪ R`, a connected spanning walk; the edges it traverses form a "
              "connected spanning subgraph, which contains a spanning tree. Its cost is at least "
              "the weight of a *minimum* spanning tree, so `MST ≤ true remaining cost`. Hence "
              "`h` never overestimates and is admissible. `h(goal)=0`.\n")
    md.append("**Consistency (empirical).** MST is admissible but, as the check below shows, "
              "**not** consistent on this instance. A* therefore relies on **reopening** states "
              "when a cheaper `g` is found (implemented via the `best_g` map), which preserves "
              "optimality even with an inconsistent-but-admissible heuristic. Consistency is "
              "heuristic-dependent; see the per-heuristic violation counts below.\n")
    md.append("## B4. Comparison vs baselines (A*)\n")
    md.append("```\n" + _table(rows) + "\n```\n")
    md.append("Baselines: `manhattan_scaled` = Manhattan-to-nearest × min terrain cost; "
              "`farthest` = exact distance to farthest remaining stop; `zero` = UCS.\n")
    md.append("## B3 (empirical). Consistency\n")
    for name, c in cons.items():
        md.append(f"- `{name}`: edges checked {c['edges_checked']}, violations "
                  f"{c['violations']} (consistent={c['consistent']}), h(goal)=0: {c['h_goal_zero']}.")
    md.append("\n## B5. Inadmissible-but-faster variant\n")
    md.append(f"Greedy best-first expands {gap['greedy_nodes']} nodes (vs A* {gap['optimal_nodes']}) "
              f"but returns cost {gap['greedy_cost']:.1f} vs optimal {gap['optimal_cost']:.1f} — a gap "
              f"of {gap['gap']:.1f} ({gap['gap_pct']:.2f}%). This is the faster-but-worse plan.\n")
    md.append("## B6. IDS under a memory/work limit vs A*\n")
    md.append(f"Full instance. Cap = {mem['cap']} node expansions.\n")
    md.append(f"- A*: complete={mem['astar']['complete']}, nodes={mem['astar']['nodes']}, "
              f"peak mem {mem['astar']['mem_kb']:.1f} KB, cost={mem['astar']['cost']}")
    md.append(f"- IDS: complete={mem['ids']['complete']}, nodes={mem['ids']['nodes']}, "
              f"peak mem {mem['ids']['mem_kb']:.1f} KB, cost={mem['ids']['cost']}")
    md.append("\nIDS uses O(bd) memory and avoids revisiting states on the current path via a "
              "path set (cycle check) in DLS; A* stores a global frontier/closed set and thus "
              "uses more memory but finds the goal in one pass. On the full-depth instance IDS "
              "is **work-capped** (it re-explores from scratch at each depth and is exponential "
              "in solution depth), so it uses tiny memory but does not finish within the cap; on "
              "small grids (see tests) IDS completes with the optimal cost. This is the classic "
              "time/memory trade-off between IDS and A*.\n")
    (REPORT / "partB_analysis.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
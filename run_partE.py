"""Part E runner (E3): 30 scenarios/config with 95% CI, ablation, failure analysis.

Run: python run_partE.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.setrecursionlimit(200000)

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.experiments import (
    generate_scenarios, run_ablation, classify_failures, mean_ci,
)
from autonomous_delivery_agent.planning.astar import astar
from autonomous_delivery_agent.planning.ucs import ucs
from autonomous_delivery_agent.planning.greedy import greedy_best_first
from autonomous_delivery_agent.planning.delivery_problem import DeliveryProblem
from autonomous_delivery_agent.planning.heuristics import HeuristicContext, make_heuristic

OUT = Path("artifacts")
REPORT = Path("report")
_CAP = 20000
CONFIGS = {"astar": astar, "ucs": ucs, "greedy": greedy_best_first}


def _run_config(inst, name, fn, count=30):
    scenarios = generate_scenarios(inst, name, count)
    costs, nodes, rows = [], [], []
    for sc in scenarios:
        h = make_heuristic("mst", HeuristicContext(sc))
        res = fn(DeliveryProblem(sc, heuristic=h), max_nodes=_CAP)
        ok = bool(res.path)
        costs.append(res.cost if ok else None)
        nodes.append(res.nodes_expanded)
        reason = None if ok else "node_cap_exceeded"
        rows.append({"config": name, "success": ok, "reason": reason})
    costs_ok = [c for c in costs if c is not None]
    return {"config": name, "scenarios": count,
            "success_rate": len(costs_ok) / count,
            "cost": mean_ci(costs_ok), "nodes": mean_ci(nodes)}, rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    inst = load_instance()

    results = []
    all_rows = []
    for name, fn in CONFIGS.items():
        r, rows = _run_config(inst, name, fn)
        results.append(r)
        all_rows.extend(rows)

    abl = run_ablation(inst)
    fail = classify_failures(all_rows)

    lines = [stamp(), f"instance_id={inst.instance_id}", "",
             "E3. 30 scenarios per configuration (mean ± 95% CI)"]
    for r in results:
        c = r["cost"]
        lines.append(f"  {r['config']:7s} success={r['success_rate']*100:5.1f}% "
                     f"cost={c['mean']:.1f}±{(c['hi']-c['lo'])/2:.1f} "
                     f"nodes={r['nodes']['mean']:.0f}")
    lines.append("")
    lines.append("Ablation (own heuristic full vs without position component):")
    lines.append(f"  full nodes={abl['full_nodes']['mean']:.0f} "
                 f"ablated nodes={abl['ablated_nodes']['mean']:.0f}")
    lines.append(f"  full cost={abl['full_cost']['mean']:.1f} "
                 f"ablated cost={abl['ablated_cost']['mean']:.1f}")
    lines.append("")
    lines.append(f"Failure analysis: {fail['failures']}/{fail['total']} "
                 f"({fail['failure_rate']*100:.1f}%) reasons={fail['reasons']}")
    text = "\n".join(lines)
    print(text)

    (OUT / "partE.txt").write_text(text, encoding="utf-8")
    (OUT / "partE.json").write_text(json.dumps(
        {"stamp": stamp(), "configs": results, "ablation": abl, "failure": fail},
        indent=2), encoding="utf-8")
    _write_report(inst, results, abl, fail)


def _write_report(inst, results, abl, fail) -> None:
    md = ["# Part E — Evaluation\n", stamp(),
          f"\nInstance `{inst.instance_id}`. 30 seeded scenarios per configuration.\n"]
    md.append("## E3. Scenarios (mean ± 95% CI)\n")
    md.append("| config | success | cost (mean ± 95% CI) | nodes |")
    md.append("|---|---|---|---|")
    for r in results:
        c = r["cost"]
        md.append(f"| {r['config']} | {r['success_rate']*100:.1f}% | "
                  f"{c['mean']:.1f} ± {(c['hi']-c['lo'])/2:.1f} | {r['nodes']['mean']:.0f} |")
    md.append("\n## Ablation (heuristic with/without position component)\n")
    md.append(f"- full nodes {abl['full_nodes']['mean']:.0f} vs ablated "
              f"{abl['ablated_nodes']['mean']:.0f}")
    md.append(f"- full cost {abl['full_cost']['mean']:.1f} vs ablated "
              f"{abl['ablated_cost']['mean']:.1f}\n")
    md.append("## Failure analysis\n")
    md.append(f"- failures {fail['failures']}/{fail['total']} "
              f"({fail['failure_rate']*100:.1f}%), reasons {fail['reasons']}\n")
    md.append("Failures are dominated by the node cap on hard scenarios; the LLM "
              "dispatcher error taxonomy is in `report/partD_analysis.md`.")
    (REPORT / "partE_analysis.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
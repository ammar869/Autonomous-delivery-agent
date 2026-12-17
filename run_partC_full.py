"""Part C runner, Phase 5 (C3, C4, C5): slip/replanning, weight tuning, 30 games.

Run: python run_partC_full.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from autonomous_delivery_agent.config import load_instance, stamp, scenario_seed
from autonomous_delivery_agent.rival.replan import simulate
from autonomous_delivery_agent.rival.tune import tune_weights
from autonomous_delivery_agent.rival.play import play_many

OUT = Path("artifacts")
REPORT = Path("report")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    inst = load_instance()
    depth = inst.adversary_search_depth

    # C3: slip/replanning over several seeds
    c3_runs = [simulate(inst, scenario_seed("C3", i)) for i in range(5)]
    mean = lambda xs: sum(xs) / len(xs)
    c3 = {
        "runs": len(c3_runs),
        "mean_slips": mean([r.slips for r in c3_runs]),
        "mean_replans": mean([r.replans for r in c3_runs]),
        "mean_planned_cost": mean([r.planned_cost for r in c3_runs]),
        "mean_actual_cost": mean([r.actual_cost for r in c3_runs]),
        "mean_extra_cost": mean([r.extra_cost for r in c3_runs]),
        "all_success": all(r.success for r in c3_runs),
    }

    # C4: weight tuning
    tune = tune_weights(inst, depth=3, n_games=6, seed0=1000)
    best_w = {k: tune["best"][k] for k in ("progress", "safety", "race", "mobility")}

    # C5: 30 games with tuned weights
    results = play_many(inst, best_w, n_games=30, depth=depth, seed0=5000)
    wins = sum(r.outcome == "win" for r in results)
    draws = sum(r.outcome == "draw" for r in results)
    losses = sum(r.outcome == "loss" for r in results)
    n = len(results)
    c5 = {
        "n": n, "wins": wins, "draws": draws, "losses": losses,
        "win_rate": wins / n, "draw_rate": draws / n, "loss_rate": losses / n,
        "win_ci": wilson(wins, n), "draw_ci": wilson(draws, n),
        "loss_ci": wilson(losses, n),
    }

    lines = [stamp(), f"instance_id={inst.instance_id} adversary={inst.adversary} depth={depth}", ""]
    lines.append(f"C3. Slip and replanning ({c3['runs']} seeds)")
    lines.append(f"  mean slips={c3['mean_slips']:.2f} mean replans={c3['mean_replans']:.2f}")
    lines.append(f"  planned_cost={c3['mean_planned_cost']:.1f} actual_cost={c3['mean_actual_cost']:.1f} "
                 f"extra_cost={c3['mean_extra_cost']:.1f} all_success={c3['all_success']}")
    lines.append("")
    lines.append(f"C4. Best weights (grid search): {best_w} (win_rate={tune['best']['win_rate']:.3f})")
    lines.append("")
    lines.append("C5. 30 games vs interceptor")
    lines.append(f"  wins={wins} draws={draws} losses={losses}")
    lines.append(f"  win  {c5['win_rate']*100:.1f}% CI95=[{c5['win_ci'][0]*100:.1f},{c5['win_ci'][1]*100:.1f}]")
    lines.append(f"  draw {c5['draw_rate']*100:.1f}% CI95=[{c5['draw_ci'][0]*100:.1f},{c5['draw_ci'][1]*100:.1f}]")
    lines.append(f"  loss {c5['loss_rate']*100:.1f}% CI95=[{c5['loss_ci'][0]*100:.1f},{c5['loss_ci'][1]*100:.1f}]")
    text = "\n".join(lines)
    print(text)

    (OUT / "partC_full.txt").write_text(text, encoding="utf-8")
    (OUT / "partC_full.json").write_text(json.dumps(
        {"stamp": stamp(), "C3": c3, "C4_best": best_w, "C5": c5}, indent=2),
        encoding="utf-8")

    _write_report(inst, c3, best_w, tune["best"]["win_rate"], c5)


def _write_report(inst, c3, best_w, tune_wr, c5) -> None:
    md = []
    md.append("# Part C — The Rival Agent (Minimax, Alpha-Beta, Uncertainty)\n")
    md.append(stamp())
    md.append(f"\nInstance `{inst.instance_id}`, adversary **{inst.adversary}**, "
              f"rival search depth {inst.adversary_search_depth}.\n")
    md.append("## C1–C2. Reduced game, Minimax and Alpha-Beta\n")
    md.append("The interaction is modelled on a local window (pursuit-evasion): the agent "
              "(maximiser) reaches a target cell; the interceptor rival (minimiser) tries to "
              "catch it. Minimax and Alpha-Beta are implemented from scratch with an own "
              "move ordering (children sorted best-first by static eval). Node counts by depth "
              "and pruning savings are in `artifacts/partC.txt` (Alpha-Beta ≡ Minimax value; "
              "savings grow with depth).\n")
    md.append("## C3. Slip and replanning\n")
    md.append(f"Over {c3['runs']} seeds: mean slips {c3['mean_slips']:.2f}, mean replans "
              f"{c3['mean_replans']:.2f}. Planned cost {c3['mean_planned_cost']:.1f} vs actual "
              f"{c3['mean_actual_cost']:.1f} → extra cost {c3['mean_extra_cost']:.1f} "
              f"({(c3['mean_extra_cost']/c3['mean_planned_cost']*100) if c3['mean_planned_cost'] else 0:.1f}%). "
              f"All runs delivered every stop: {c3['all_success']}.\n")
    md.append("**What the deterministic assumption gets wrong:** Minimax/Alpha-Beta plan as if "
              "moves always land; with slip 0.25 the realized cell differs, so the planned line "
              "is invalidated and must be recomputed. The deterministic value therefore "
              "underestimates true cost by the extra-cost margin above and overstates the "
              "reliability of a single line.\n")
    md.append("## C4. Evaluation weight tuning\n")
    md.append(f"Grid search over the four feature weights; best win rate {tune_wr:.3f} at "
              f"`{best_w}`.\n")
    md.append("## C5. 30 games vs interceptor\n")
    md.append(f"- Wins {c5['wins']}/{c5['n']} ({c5['win_rate']*100:.1f}%, 95% CI "
              f"[{c5['win_ci'][0]*100:.1f}, {c5['win_ci'][1]*100:.1f}])")
    md.append(f"- Draws {c5['draws']}/{c5['n']} ({c5['draw_rate']*100:.1f}%, 95% CI "
              f"[{c5['draw_ci'][0]*100:.1f}, {c5['draw_ci'][1]*100:.1f}])")
    md.append(f"- Losses {c5['losses']}/{c5['n']} ({c5['loss_rate']*100:.1f}%, 95% CI "
              f"[{c5['loss_ci'][0]*100:.1f}, {c5['loss_ci'][1]*100:.1f}])\n")
    (REPORT / "partC_analysis.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    main()
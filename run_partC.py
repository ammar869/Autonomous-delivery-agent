"""Part C runner, Phase 4 (C1, C2): reduced game + Minimax vs Alpha-Beta.

Reports node counts for depths 2..rival depth and % saved by pruning.
Run: python run_partC.py
"""
from __future__ import annotations

import json
from pathlib import Path

from autonomous_delivery_agent.config import load_instance, stamp
from autonomous_delivery_agent.rival import (
    build_reduced_game,
    minimax,
    alphabeta_root,
    Evaluation,
    DEFAULT_WEIGHTS,
)

OUT = Path("artifacts")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    inst = load_instance()
    game = build_reduced_game(inst)
    ev = Evaluation(DEFAULT_WEIGHTS)
    eval_state = lambda s: ev(game, s)

    lines = [stamp(),
             f"instance_id={inst.instance_id} adversary={inst.adversary} "
             f"rival_depth={inst.adversary_search_depth}",
             f"reduced game: window radius={game.radius} cells={len(game.cells)} "
             f"target={game.target} rival_start={game.rival_start} max_depth={game.max_depth}",
             "",
             f"{'depth':>5s} {'minimax_nodes':>14s} {'alphabeta_nodes':>16s} "
             f"{'saved%':>8s} {'values_equal':>12s}"]

    rows = []
    for depth in range(2, inst.adversary_search_depth + 1):
        c_mm = [0]
        mm_val, _ = minimax(game, game.start, depth, eval_state, c_mm)
        ab_val, _, ab_nodes = alphabeta_root(game, game.start, depth, eval_state)
        saved = (1 - ab_nodes / c_mm[0]) * 100.0 if c_mm[0] else 0.0
        eq = abs(mm_val - ab_val) < 1e-9
        rows.append({"depth": depth, "minimax_nodes": c_mm[0],
                     "alphabeta_nodes": ab_nodes, "saved_pct": saved,
                     "minimax_value": mm_val, "alphabeta_value": ab_val,
                     "values_equal": eq})
        lines.append(f"{depth:5d} {c_mm[0]:14d} {ab_nodes:16d} {saved:8.2f} {str(eq):>12s}")

    text = "\n".join(lines)
    print(text)
    (OUT / "partC.txt").write_text(text, encoding="utf-8")
    (OUT / "partC.json").write_text(json.dumps(
        {"stamp": stamp(), "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
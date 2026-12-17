"""Grid-search tuning of evaluation weights (C4).

Each candidate weight vector is scored by the agent's win rate over a set of games
in the reduced game. Returns the best weights and the full table.
"""
from __future__ import annotations

import itertools

import numpy as np

from ..config.instance import Instance
from .play import play_many


def tune_weights(inst: Instance, depth: int, n_games: int = 12,
                 seed0: int = 1000) -> dict:
    # small grid over the four feature weights
    grid = [0.0, 0.5, 1.0]
    best = None
    rows = []
    for prog, safe, race, mob in itertools.product(grid, repeat=4):
        if prog == 0.0:
            continue  # progress must matter
        w = {"progress": prog, "safety": safe, "race": race, "mobility": mob}
        res = play_many(inst, w, n_games, depth, seed0)
        wins = sum(r.outcome == "win" for r in res)
        wr = wins / len(res)
        rows.append({**w, "win_rate": wr})
        if best is None or wr > best["win_rate"]:
            best = {**w, "win_rate": wr}
    return {"best": best, "rows": rows}
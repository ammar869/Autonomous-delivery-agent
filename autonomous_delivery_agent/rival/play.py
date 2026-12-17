"""Play games in the reduced game (C5) and weight tuning (C4).

Games are varied by seeded tie-breaking and a small probability of an imperfect
rival move, so 30 games produce a distribution rather than one repeated line.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.instance import Instance
from .alphabeta import alphabeta
from .evaluation import Evaluation, DEFAULT_WEIGHTS
from .game import build_reduced_game
from .move_ordering import order_moves


@dataclass
class GameResult:
    outcome: str  # "win" | "draw" | "loss"
    plies: int


def _child_values(game, state, depth, eval_state):
    counter = [0]
    maximizing = state.turn == 0
    out = []
    for child in order_moves(game, state, eval_state):
        val = alphabeta(game, child, depth - 1, float("-inf"), float("inf"),
                        eval_state, counter)
        out.append((child, val))
    return out


def play_game(game, eval_state, depth: int, rng: np.random.Generator,
              rival_noise: float = 0.10) -> GameResult:
    state = game.start
    plies = 0
    while not game.terminal(state) and plies < game.max_depth:
        maximizing = state.turn == 0
        vals = _child_values(game, state, depth, eval_state)
        if not vals:
            break
        if not maximizing and rng.random() < rival_noise:
            child = vals[int(rng.integers(len(vals)))][0]  # imperfect rival
        elif maximizing:
            best = max(v for _, v in vals)
            top = [c for c, v in vals if abs(v - best) < 1e-9]
            child = top[int(rng.integers(len(top)))]
        else:
            best = min(v for _, v in vals)
            top = [c for c, v in vals if abs(v - best) < 1e-9]
            child = top[int(rng.integers(len(top)))]
        state = child
        plies += 1
    if game.is_win(state):
        return GameResult("win", plies)
    if game.is_loss(state):
        return GameResult("loss", plies)
    return GameResult("draw", plies)


def play_many(inst: Instance, weights: dict, n_games: int, depth: int,
              seed0: int = 0, rival_noise: float = 0.10) -> list[GameResult]:
    """Play ``n_games`` with the rival's start varied per game (seeded).

    Varying the interceptor's starting distance produces a genuine win/draw/loss
    distribution rather than one repeated deterministic line.
    """
    from .game import GameState
    game = build_reduced_game(inst)
    ev = Evaluation(weights)
    eval_state = lambda s: ev(game, s)
    candidates = [c for c in game.cells if c not in (game.center, game.target)]
    results = []
    for i in range(n_games):
        rng = np.random.default_rng(seed0 + i)
        rival_start = candidates[int(rng.integers(len(candidates)))]
        game.rival_start = rival_start
        game.start = GameState(game.center, rival_start, 0, 0)
        results.append(play_game(game, eval_state, depth, rng, rival_noise))
    return results


def win_rate(inst: Instance, weights: dict, n_games: int, depth: int,
             seed0: int = 0) -> float:
    res = play_many(inst, weights, n_games, depth, seed0)
    return sum(r.outcome == "win" for r in res) / len(res)
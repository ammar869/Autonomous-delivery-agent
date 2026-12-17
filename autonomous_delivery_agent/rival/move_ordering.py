"""Own move ordering (C2): order children by static evaluation, best-first.

For the maximiser (agent) we try highest-eval moves first; for the minimiser
(rival) lowest-eval first. This improves alpha-beta pruning.
"""
from __future__ import annotations


def order_moves(game, state, eval_fn):
    """Return child states ordered best-first for the side to move."""
    maximizing = state.turn == 0
    children = [game.apply(state, p) for p in game.legal_moves(state)]
    children.sort(key=eval_fn, reverse=maximizing)
    return children
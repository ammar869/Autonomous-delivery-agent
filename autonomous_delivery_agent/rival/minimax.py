"""Minimax (C2) — from scratch. Agent maximises, rival minimises."""
from __future__ import annotations

from .move_ordering import order_moves


def minimax(game, state, depth, eval_state, counter) -> tuple[float, object]:
    """Return (value, best_move) for the side to move at ``state``."""
    counter[0] += 1
    if depth == 0 or game.terminal(state):
        return eval_state(state), None
    maximizing = state.turn == 0
    best_move = None
    best_val = float("-inf") if maximizing else float("inf")
    for child in order_moves(game, state, eval_state):
        val, _ = minimax(game, child, depth - 1, eval_state, counter)
        move = child.agent if maximizing else child.rival
        if (maximizing and val > best_val) or (not maximizing and val < best_val):
            best_val, best_move = val, move
    return best_val, best_move
"""Alpha-Beta pruning (C2) — from scratch, with own move ordering.

Returns the same value as Minimax but prunes branches. The root wrapper reports
the best move and node count.
"""
from __future__ import annotations

from .move_ordering import order_moves


def alphabeta(game, state, depth, alpha, beta, eval_state, counter) -> float:
    counter[0] += 1
    if depth == 0 or game.terminal(state):
        return eval_state(state)
    maximizing = state.turn == 0
    if maximizing:
        value = float("-inf")
        for child in order_moves(game, state, eval_state):
            value = max(value, alphabeta(game, child, depth - 1, alpha, beta,
                                         eval_state, counter))
            alpha = max(alpha, value)
            if alpha >= beta:
                break  # beta cutoff
        return value
    value = float("inf")
    for child in order_moves(game, state, eval_state):
        value = min(value, alphabeta(game, child, depth - 1, alpha, beta,
                                     eval_state, counter))
        beta = min(beta, value)
        if alpha >= beta:
            break  # alpha cutoff
    return value


def alphabeta_root(game, state, depth, eval_state):
    """Return (value, best_move, nodes)."""
    counter = [0]
    maximizing = state.turn == 0
    best_val = float("-inf") if maximizing else float("inf")
    best_move = None
    for child in order_moves(game, state, eval_state):
        val = alphabeta(game, child, depth - 1, float("-inf"), float("inf"),
                        eval_state, counter)
        move = child.agent if maximizing else child.rival
        if (maximizing and val > best_val) or (not maximizing and val < best_val):
            best_val, best_move = val, move
    return best_val, best_move, counter[0]
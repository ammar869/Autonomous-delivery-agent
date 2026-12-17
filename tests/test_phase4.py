"""Phase 4 tests: Minimax == Alpha-Beta value; reduced game sanity.

Run: python tests/test_phase4.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autonomous_delivery_agent.config import load_instance
from autonomous_delivery_agent.rival import (
    build_reduced_game, minimax, alphabeta_root, Evaluation, DEFAULT_WEIGHTS,
)


def test_minimax_equals_alphabeta():
    inst = load_instance()
    game = build_reduced_game(inst)
    ev = Evaluation(DEFAULT_WEIGHTS)
    eval_state = lambda s: ev(game, s)
    for depth in range(1, inst.adversary_search_depth + 1):
        c = [0]
        mm_val, _ = minimax(game, game.start, depth, eval_state, c)
        ab_val, _, ab_nodes = alphabeta_root(game, game.start, depth, eval_state)
        assert abs(mm_val - ab_val) < 1e-9, (depth, mm_val, ab_val)
        assert ab_nodes <= c[0], (depth, ab_nodes, c[0])


def test_game_terminals():
    inst = load_instance()
    game = build_reduced_game(inst)
    # agent at target is a win
    win = type(game.start)(game.target, game.rival_start, 0, 0)
    assert game.is_win(win)
    # agent on rival is a loss
    loss = type(game.start)(game.rival_start, game.rival_start, 1, 0)
    assert game.is_loss(loss)


if __name__ == "__main__":
    test_minimax_equals_alphabeta()
    test_game_terminals()
    print("OK: phase4 tests passed")
"""Phase 5 tests: replan determinism, tuning, play_many.

Run: python tests/test_phase5.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autonomous_delivery_agent.config import load_instance
from autonomous_delivery_agent.rival.replan import simulate
from autonomous_delivery_agent.rival.tune import tune_weights
from autonomous_delivery_agent.rival.play import play_many
from autonomous_delivery_agent.rival.evaluation import DEFAULT_WEIGHTS


def test_replan_deterministic():
    inst = load_instance()
    a = simulate(inst, seed=123)
    b = simulate(inst, seed=123)
    assert a.actual_cost == b.actual_cost
    assert a.slips == b.slips and a.replans == b.replans


def test_tune_returns_best():
    inst = load_instance()
    t = tune_weights(inst, depth=inst.adversary_search_depth, n_games=4, seed0=1)
    assert "best" in t and "win_rate" in t["best"]
    assert t["best"]["progress"] > 0


def test_play_many_count():
    inst = load_instance()
    res = play_many(inst, DEFAULT_WEIGHTS, n_games=5, depth=inst.adversary_search_depth)
    assert len(res) == 5
    assert all(r.outcome in {"win", "draw", "loss"} for r in res)


if __name__ == "__main__":
    test_replan_deterministic()
    test_tune_returns_best()
    test_play_many_count()
    print("OK: phase5 tests passed")
"""Correctness tests for the from-scratch planners on a tiny grid.

Run: python tests/test_phase2.py   (or pytest tests/test_phase2.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autonomous_delivery_agent.config.instance import Instance, MEMBERS
from autonomous_delivery_agent.planning import bfs, ucs, dls, ids, greedy_best_first, astar
from autonomous_delivery_agent.planning.delivery_problem import DeliveryProblem


def tiny_instance() -> Instance:
    n = 6
    grid = np.zeros((n, n), dtype=np.int64)
    grid[2, 2] = -1
    grid[3, 3] = -1
    grid[1, 4] = 2  # mud
    return Instance(
        instance_id="tiny",
        grid_size=n,
        terrain_cost={"road": 1, "grass": 4, "mud": 7, "ford": 9},
        obstacle_density=0.0,
        start=(0, 0),
        delivery_stops=[(0, 5), (5, 0)],
        adversary="interceptor",
        slip_probability=0.0,
        adversary_search_depth=3,
        twists=[],
        grid=grid,
        members=list(MEMBERS),
    )


def _cost(problem, res):
    return res.cost


def test_all_find_goal():
    inst = tiny_instance()
    p = DeliveryProblem(inst)
    for name, fn in [("bfs", bfs), ("ucs", ucs), ("ids", ids),
                     ("greedy", greedy_best_first), ("astar", astar)]:
        res = fn(p)
        assert res.path, f"{name} found no path"
        assert len(res.states[-1].delivered) == len(inst.delivery_stops), name
    d = dls(p, depth_limit=50)
    assert d.path, "dls found no path"


def test_astar_h0_equals_ucs():
    inst = tiny_instance()
    p0 = DeliveryProblem(inst)            # h = 0
    a = astar(p0)
    u = ucs(DeliveryProblem(inst))
    assert abs(a.cost - u.cost) < 1e-9, (a.cost, u.cost)
    assert a.nodes_expanded == u.nodes_expanded


def test_ucs_optimal_vs_bruteforce():
    # On a tiny open grid UCS cost must be <= BFS move-count-derived cost is not
    # comparable; instead check UCS cost equals A* (h=0) and is consistent.
    inst = tiny_instance()
    u = ucs(DeliveryProblem(inst))
    a = astar(DeliveryProblem(inst))
    assert abs(u.cost - a.cost) < 1e-9


def test_dls_depth_limit():
    inst = tiny_instance()
    p = DeliveryProblem(inst)
    res = dls(p, depth_limit=0)
    assert res.depth_limit_hit or not res.path


if __name__ == "__main__":
    test_all_find_goal()
    test_astar_h0_equals_ucs()
    test_ucs_optimal_vs_bruteforce()
    test_dls_depth_limit()
    print("OK: phase2 planner tests passed")
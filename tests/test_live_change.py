"""Viva live-change rehearsal (G3): change one parameter and rerun within ~5 min.

Run: python tests/test_live_change.py
"""
from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autonomous_delivery_agent.config import load_instance
from autonomous_delivery_agent.planning.astar import astar
from autonomous_delivery_agent.planning.delivery_problem import DeliveryProblem
from autonomous_delivery_agent.planning.heuristics import HeuristicContext, make_heuristic


def test_live_change_rerun():
    inst = load_instance()
    # live change: slip probability and a stop location
    import numpy as np
    free = [tuple(map(int, p)) for p in np.argwhere(inst.grid >= 0)]
    new_stop = next(c for c in free if c != inst.start)
    changed = dataclasses.replace(
        inst, slip_probability=0.5,
        delivery_stops=[new_stop] + inst.delivery_stops[1:],
    )
    t0 = time.perf_counter()
    h = make_heuristic("mst", HeuristicContext(changed))
    res = astar(DeliveryProblem(changed, heuristic=h), max_nodes=200000)
    dt = time.perf_counter() - t0
    assert res.path, "planner should find a route after live change"
    assert dt < 300.0, f"rerun took {dt:.1f}s (> 5 min)"
    print(f"OK: live-change rerun {dt:.2f}s, cost={res.cost:.0f}")


if __name__ == "__main__":
    test_live_change_rerun()
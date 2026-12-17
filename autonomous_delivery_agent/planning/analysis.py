"""Empirical analysis of heuristics (B3): consistency and admissibility checks."""
from __future__ import annotations

from collections import deque

import numpy as np

from ..config.instance import Instance
from ..world.state import DeliveryState
from .delivery_problem import DeliveryProblem


def empirical_consistency(
    inst: Instance,
    heuristic,
    max_expand: int = 4000,
) -> dict:
    """Check h(n) <= c(n,n') + h(n') over reachable edges from the start.

    Consistency (with h(goal)=0) implies admissibility. Returns counts.
    """
    prob = DeliveryProblem(inst, heuristic=heuristic)
    start = prob.start
    seen = {start}
    q = deque([start])
    expanded = 0
    violations = 0
    checked = 0
    worst = 0.0
    while q and expanded < max_expand:
        n = q.popleft()
        expanded += 1
        hn = prob.h(n)
        for a, nxt, cost in prob.neighbors(n):
            checked += 1
            rhs = cost + prob.h(nxt)
            if hn > rhs + 1e-9:
                violations += 1
                worst = max(worst, hn - rhs)
            if nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    return {
        "expanded": expanded,
        "edges_checked": checked,
        "violations": violations,
        "worst_violation": worst,
        "consistent": violations == 0,
    }


def h_at_goal_is_zero(inst: Instance, heuristic) -> bool:
    prob = DeliveryProblem(inst, heuristic=heuristic)
    goal = DeliveryState(pos=inst.delivery_stops[0],
                         delivered=frozenset(range(len(inst.delivery_stops))))
    return abs(prob.h(goal)) < 1e-9
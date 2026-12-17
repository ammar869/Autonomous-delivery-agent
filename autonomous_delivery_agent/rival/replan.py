"""Slip handling and replanning (C3).

The simulator applies the slip probability; the agent replans after every slip.
Minimax/Alpha-Beta (Part C) assume deterministic moves, so we quantify what that
assumption gets wrong: extra cost and replan frequency under slip.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.instance import Instance
from ..world.costmap import INF
from ..world.dynamics import step
from ..world.state import DeliveryState
from ..world import twists
from ..planning.heuristics import HeuristicContext, make_heuristic
from ..planning.delivery_problem import LOAD_ACTION


@dataclass
class ReplanResult:
    planned_cost: float
    actual_cost: float
    extra_cost: float
    slips: int
    replans: int
    steps: int
    delivered: int
    success: bool


def _plan_from(problem, state):
    problem.start = state
    from ..planning.astar import astar
    return astar(problem)


def simulate(inst: Instance, seed: int, max_steps: int = 800) -> ReplanResult:
    from ..planning.delivery_problem import DeliveryProblem
    h = make_heuristic("mst", HeuristicContext(inst))
    problem = DeliveryProblem(inst, heuristic=h)
    rng = np.random.default_rng(seed)

    initial = _plan_from(problem, problem.start)
    planned_cost = initial.cost
    queue = list(initial.path)
    state = problem.start
    delivered = set(state.delivered)

    actual = 0.0
    slips = 0
    replans = 0
    steps = 0
    last_progress = 0

    while len(delivered) < problem.n_stops and steps < max_steps:
        if steps - last_progress > 200:  # no delivery progress -> stop
            break
        if not queue:
            res = _plan_from(problem, state)
            queue = list(res.path)
            if not queue:
                break
        a = queue.pop(0)
        if a == LOAD_ACTION:
            # load at depot (third twist): no movement, no cost
            load = twists.load_list(inst, delivered, set(state.cargo))
            newcargo = state.cargo | set(load)
            state = DeliveryState(state.pos, frozenset(delivered), state.fuel,
                                  state.budget, state.time_step, newcargo)
            problem.start = state
            steps += 1
            continue
        nxt, slipped, cost = step(inst, problem.costmap, state, a, rng, apply_slip=True)
        steps += 1
        illegal = cost >= INF
        if illegal:
            # slip pushed into blocked/out of bounds: stay, count as slip, replan
            slipped = True
            nxt = state
            cost = 0
        actual += cost
        # deliver only if carrying the matching stop's parcel (third twist)
        idx = problem.stop_index.get(nxt.pos)
        newcargo = state.cargo
        if idx is not None and idx not in delivered and idx in state.cargo:
            delivered.add(idx)
            newcargo = state.cargo - {idx}
            last_progress = steps
        state = DeliveryState(nxt.pos, frozenset(delivered), nxt.fuel, nxt.budget,
                              nxt.time_step, newcargo)
        problem.start = state
        if slipped:
            slips += 1
            replans += 1
            res = _plan_from(problem, state)
            queue = list(res.path)

    success = len(delivered) == problem.n_stops
    return ReplanResult(planned_cost, actual, actual - planned_cost, slips, replans,
                        steps, len(delivered), success)
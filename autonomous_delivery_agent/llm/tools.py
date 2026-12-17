"""Dispatcher tools (D1): plan_route, simulate, and a twist-specific tool.

All tools are deterministic and call the from-scratch Part B planners / world model.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ..config.instance import Instance
from ..planning.astar import astar
from ..planning.bfs import bfs
from ..planning.ucs import ucs
from ..planning.ids import ids
from ..planning.dls import dls
from ..planning.greedy import greedy_best_first
from ..planning.delivery_problem import DeliveryProblem
from ..planning.heuristics import HeuristicContext, make_heuristic
from ..world.costmap import INF
from ..world.dynamics import step, ACTIONS

ALLOWED_ALGOS = {"bfs", "ucs", "dls", "ids", "greedy", "astar"}

_CAP = 20000
_PLANNERS = {
    "bfs": lambda p: bfs(p, max_nodes=_CAP),
    "ucs": lambda p: ucs(p, max_nodes=_CAP),
    "ids": lambda p: ids(p, max_nodes=_CAP),
    "dls": lambda p: dls(p, depth_limit=p.inst.grid_size * p.inst.grid_size, max_nodes=_CAP),
    "greedy": lambda p: greedy_best_first(p, max_nodes=_CAP),
    "astar": lambda p: astar(p, max_nodes=_CAP),
}


def plan_route(inst: Instance, algorithm: str = "astar", avoid_mud: bool = False,
               max_fuel: float | None = None) -> dict:
    """Plan a delivery route (tool). Returns a dict result."""
    work = inst
    if avoid_mud:
        tc = dict(inst.terrain_cost)
        tc["mud"] = 50  # soft avoidance: make mud expensive
        work = dataclasses.replace(inst, terrain_cost=tc)
    h = make_heuristic("mst", HeuristicContext(work))
    prob = DeliveryProblem(work, heuristic=h)
    res = _PLANNERS[algorithm](prob)
    success = bool(res.path)
    reason = None
    if success and max_fuel is not None and res.cost > max_fuel:
        success = False
        reason = f"cost {res.cost:.0f} exceeds fuel {max_fuel}"
    return {
        "tool": "plan_route",
        "algorithm": algorithm,
        "avoid_mud": avoid_mud,
        "max_fuel": max_fuel,
        "success": success,
        "cost": res.cost,
        "nodes": res.nodes_expanded,
        "reason": reason,
    }


def simulate(inst: Instance, state, action: int) -> dict:
    """Step the world once (tool)."""
    from ..world.costmap import build_cost_map_vectorised
    costmap = build_cost_map_vectorised(inst.grid, inst.terrain_cost)
    rng = np.random.default_rng(0)
    nxt, slipped, cost = step(inst, costmap, state, action, rng, apply_slip=False)
    return {"tool": "simulate", "action": ACTIONS[action], "slipped": slipped,
            "cost": cost, "pos": nxt.pos, "success": True}


def twist_info(inst: Instance, cell) -> dict:
    """Custom twist tool: report twist effects on a cell (teleport/wind)."""
    r, c = cell
    in_bounds = 0 <= r < inst.grid_size and 0 <= c < inst.grid_size
    return {
        "tool": "twist_info",
        "cell": [r, c],
        "in_bounds": in_bounds,
        "twists": inst.twists,
        "teleport": "teleport_tunnels" in inst.twists,
        "wind": "wind_drift" in inst.twists,
        "success": in_bounds,
    }
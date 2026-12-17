"""Ablation study (E3): own heuristic with and without the position component."""
from __future__ import annotations

import numpy as np

from ..config.instance import Instance
from ..planning.astar import astar
from ..planning.delivery_problem import DeliveryProblem
from ..planning.heuristics import HeuristicContext
from .metrics import mean_ci
from .scenarios import generate_scenarios

_CAP = 20000


def run_ablation(inst: Instance, count: int = 30) -> dict:
    scenarios = generate_scenarios(inst, "ablation", count)
    full_nodes, abl_nodes, full_cost, abl_cost = [], [], [], []
    for sc in scenarios:
        ctx = HeuristicContext(sc)
        rf = astar(DeliveryProblem(sc, heuristic=lambda p, s: ctx.h_mst(s)), max_nodes=_CAP)
        ra = astar(DeliveryProblem(sc, heuristic=lambda p, s: ctx.h_mst_no_pos(s)),
                   max_nodes=_CAP)
        full_nodes.append(rf.nodes_expanded)
        abl_nodes.append(ra.nodes_expanded)
        if rf.path:
            full_cost.append(rf.cost)
        if ra.path:
            abl_cost.append(ra.cost)
    return {
        "scenarios": count,
        "full_nodes": mean_ci(full_nodes),
        "ablated_nodes": mean_ci(abl_nodes),
        "full_cost": mean_ci(full_cost),
        "ablated_cost": mean_ci(abl_cost),
    }
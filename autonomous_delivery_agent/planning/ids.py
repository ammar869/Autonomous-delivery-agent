"""Iterative Deepening Search (B1) — from scratch.

Repeatedly runs DLS with increasing depth limits. Optimal in number of moves and
uses O(bd) memory. ``max_nodes`` caps total work across iterations (used in B6 to
compare against A* under a memory/work limit). Cycle avoidance on the current path
is inherited from DLS.
"""
from __future__ import annotations

from .delivery_problem import DeliveryProblem
from .dls import dls
from .node import SearchResult


def ids(problem: DeliveryProblem, max_depth: int | None = None,
        max_nodes: int | None = None) -> SearchResult:
    if max_depth is None:
        max_depth = problem.inst.grid_size ** 2  # upper bound on simple-path length
    total_expanded = 0
    for depth in range(max_depth + 1):
        remaining = None if max_nodes is None else max(0, max_nodes - total_expanded)
        res = dls(problem, depth, max_nodes=remaining)
        total_expanded += res.nodes_expanded
        if res.path:
            res.nodes_expanded = total_expanded
            return res
        if max_nodes is not None and total_expanded >= max_nodes:
            return SearchResult(complete=False, nodes_expanded=total_expanded,
                                cost=float("inf"))
    return SearchResult(complete=True, nodes_expanded=total_expanded,
                        cost=float("inf"))
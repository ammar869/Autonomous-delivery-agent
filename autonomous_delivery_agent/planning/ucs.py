"""Uniform-Cost Search (B1) — from scratch (Dijkstra with non-negative costs).

Optimal in total cost. Uses a binary-heap frontier keyed on g and a g-score map
that permits reopening a state when a cheaper path is found.
"""
from __future__ import annotations

import heapq
import itertools

from .delivery_problem import DeliveryProblem
from .node import Node, SearchResult, reconstruct


def ucs(problem: DeliveryProblem, max_nodes: int | None = None) -> SearchResult:
    counter = itertools.count()
    start = problem.start
    frontier = [(0.0, next(counter), Node(state=start, g=0.0))]
    best_g = {start: 0.0}
    expanded = 0
    peak = 1

    while frontier:
        g, _, node = heapq.heappop(frontier)
        if g > best_g.get(node.state, float("inf")):
            continue  # stale entry
        expanded += 1
        if max_nodes is not None and expanded > max_nodes:
            return SearchResult(complete=False, nodes_expanded=expanded,
                                peak_frontier=peak)
        if problem.is_goal(node.state):
            actions, states = reconstruct(node)
            return SearchResult(actions, states, node.g, expanded, peak, True)

        for a, nxt, cost in problem.neighbors(node.state):
            ng = node.g + cost
            if ng < best_g.get(nxt, float("inf")):
                best_g[nxt] = ng
                heapq.heappush(frontier, (ng, next(counter),
                                          Node(state=nxt, g=ng, parent=node, action=a)))
        peak = max(peak, len(frontier))

    return SearchResult(complete=True, nodes_expanded=expanded, peak_frontier=peak,
                        cost=float("inf"))
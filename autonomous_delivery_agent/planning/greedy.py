"""Greedy Best-First Search (B1) — from scratch.

Orders the frontier by h only. Fast but NOT optimal (used in B5 to show a
faster-but-worse plan vs A*).
"""
from __future__ import annotations

import heapq
import itertools

from .delivery_problem import DeliveryProblem
from .node import Node, SearchResult, reconstruct


def greedy_best_first(problem: DeliveryProblem, max_nodes: int | None = None) -> SearchResult:
    counter = itertools.count()
    start = problem.start
    h0 = problem.h(start)
    frontier = [(h0, next(counter), Node(state=start, g=0.0, h=h0))]
    closed: set = set()
    expanded = 0
    peak = 1

    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.state in closed:
            continue
        closed.add(node.state)
        expanded += 1
        if max_nodes is not None and expanded > max_nodes:
            return SearchResult(complete=False, nodes_expanded=expanded,
                                peak_frontier=peak)
        if problem.is_goal(node.state):
            actions, states = reconstruct(node)
            return SearchResult(actions, states, node.g, expanded, peak, True)

        for a, nxt, cost in problem.neighbors(node.state):
            if nxt in closed:
                continue
            hn = problem.h(nxt)
            heapq.heappush(frontier, (hn, next(counter),
                                      Node(state=nxt, g=node.g + cost, h=hn,
                                           parent=node, action=a)))
        peak = max(peak, len(frontier))

    return SearchResult(complete=True, nodes_expanded=expanded, peak_frontier=peak,
                        cost=float("inf"))
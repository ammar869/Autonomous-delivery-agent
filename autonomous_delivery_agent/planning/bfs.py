"""Breadth-First Search (B1) — from scratch.

Optimal in number of moves (unweighted). Uses a FIFO frontier and a closed set.
``node.g`` accumulates true step cost for reporting.
"""
from __future__ import annotations

from collections import deque

from .delivery_problem import DeliveryProblem
from .node import Node, SearchResult, reconstruct


def bfs(problem: DeliveryProblem, max_nodes: int | None = None) -> SearchResult:
    start = problem.start
    frontier: deque[Node] = deque([Node(state=start, g=0.0)])
    closed: set = {start}
    expanded = 0
    peak = 1

    while frontier:
        node = frontier.popleft()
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
            closed.add(nxt)
            frontier.append(Node(state=nxt, g=node.g + cost, parent=node, action=a))
        peak = max(peak, len(frontier))

    return SearchResult(complete=True, nodes_expanded=expanded, peak_frontier=peak,
                        cost=float("inf"))
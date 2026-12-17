"""Depth-Limited Search (B1) — from scratch.

DFS bounded by a depth limit. Revisiting a state on the current path is prevented
with a path set (cycle check). Returns ``depth_limit_hit=True`` if it was cut off.
Depth is tracked separately from path cost.
"""
from __future__ import annotations

from .delivery_problem import DeliveryProblem
from .node import Node, SearchResult, reconstruct


def dls(problem: DeliveryProblem, depth_limit: int, max_nodes: int | None = None) -> SearchResult:
    expanded = 0
    cutoff = False

    def recurse(node: Node, depth: int, path: frozenset) -> Node | None:
        nonlocal expanded, cutoff
        expanded += 1
        if max_nodes is not None and expanded > max_nodes:
            cutoff = True
            return None
        if problem.is_goal(node.state):
            return node
        if depth >= depth_limit:
            cutoff = True
            return None
        for a, nxt, cost in problem.neighbors(node.state):
            if nxt in path:
                continue  # avoid revisiting states on the current path
            child = Node(state=nxt, g=node.g + cost, parent=node, action=a)
            res = recurse(child, depth + 1, path | {nxt})
            if res is not None:
                return res
        return None

    goal = recurse(Node(state=problem.start, g=0.0), 0, frozenset({problem.start}))
    if goal is not None:
        actions, states = reconstruct(goal)
        return SearchResult(actions, states, goal.g, expanded, 0, True,
                            depth_limit_hit=False)
    return SearchResult(complete=True, nodes_expanded=expanded, cost=float("inf"),
                        depth_limit_hit=cutoff)
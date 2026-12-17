"""Comparison harness (B4, B5, B6): nodes, runtime, peak memory, cost."""
from __future__ import annotations

import heapq
import itertools
import time
import tracemalloc
from dataclasses import dataclass

import numpy as np

from ..config.instance import Instance
from .delivery_problem import DeliveryProblem
from .node import Node, SearchResult, reconstruct
from .heuristics import HeuristicContext, make_heuristic
from .astar import astar as astar_fn
from .greedy import greedy_best_first
from .ids import ids


@dataclass
class Row:
    config: str
    algorithm: str
    cost: float
    nodes_expanded: int
    runtime_ms: float
    peak_mem_kb: float
    complete: bool


def _measure(fn) -> tuple[SearchResult, float, float]:
    """Time a run (no profiler) and measure peak memory in a second pass."""
    t0 = time.perf_counter()
    res = fn()
    dt = (time.perf_counter() - t0) * 1000.0
    tracemalloc.start()
    fn()
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return res, dt, peak / 1024.0


def weighted_astar(problem: DeliveryProblem, w: float,
                   max_nodes: int | None = None) -> SearchResult:
    """Weighted A* (inadmissible for w>1) — used to show a faster-but-worse plan."""
    counter = itertools.count()
    start = problem.start
    h0 = problem.h(start)
    frontier = [(w * h0, next(counter), Node(state=start, g=0.0, h=h0))]
    best_g = {start: 0.0}
    expanded = 0
    peak = 1
    while frontier:
        f, _, node = heapq.heappop(frontier)
        if node.g > best_g.get(node.state, float("inf")):
            continue
        expanded += 1
        if max_nodes is not None and expanded > max_nodes:
            return SearchResult(complete=False, nodes_expanded=expanded, peak_frontier=peak)
        if problem.is_goal(node.state):
            actions, states = reconstruct(node)
            return SearchResult(actions, states, node.g, expanded, peak, True)
        for a, nxt, cost in problem.neighbors(node.state):
            ng = node.g + cost
            if ng < best_g.get(nxt, float("inf")):
                best_g[nxt] = ng
                hn = problem.h(nxt)
                heapq.heappush(frontier, (ng + w * hn, next(counter),
                                          Node(state=nxt, g=ng, h=hn, parent=node, action=a)))
        peak = max(peak, len(frontier))
    return SearchResult(complete=True, nodes_expanded=expanded, peak_frontier=peak,
                        cost=float("inf"))


def compare_heuristics(inst: Instance, cap: int = 60000) -> list[Row]:
    ctx = HeuristicContext(inst)
    rows: list[Row] = []
    for name in ["zero", "manhattan_scaled", "farthest", "mst"]:
        h = make_heuristic(name, ctx)
        prob = DeliveryProblem(inst, heuristic=h)
        res, dt, mem = _measure(lambda: astar_fn(prob, max_nodes=cap))
        rows.append(Row(inst.instance_id, f"A*({name})", res.cost, res.nodes_expanded,
                        dt, mem, res.complete and bool(res.path)))
    return rows


def inadmissible_gap(inst: Instance, cap: int = 60000) -> dict:
    """Greedy best-first (inadmissible) vs optimal A*: faster but worse plan (B5)."""
    ctx = HeuristicContext(inst)
    h = make_heuristic("mst", ctx)
    opt = astar_fn(DeliveryProblem(inst, heuristic=h), max_nodes=cap)
    fast = greedy_best_first(DeliveryProblem(inst, heuristic=h), max_nodes=cap)
    gap = fast.cost - opt.cost
    return {
        "optimal_cost": opt.cost,
        "greedy_cost": fast.cost,
        "gap": gap,
        "gap_pct": (gap / opt.cost * 100.0) if opt.cost else float("nan"),
        "optimal_nodes": opt.nodes_expanded,
        "greedy_nodes": fast.nodes_expanded,
    }


def ids_memory_vs_astar(inst: Instance, cap: int = 60000) -> dict:
    ctx = HeuristicContext(inst)
    h = make_heuristic("mst", ctx)
    astar_res, astar_ms, astar_mem = _measure(
        lambda: astar_fn(DeliveryProblem(inst, heuristic=h), max_nodes=cap))
    ids_res, ids_ms, ids_mem = _measure(
        lambda: ids(DeliveryProblem(inst, heuristic=h), max_nodes=cap))
    return {
        "cap": cap,
        "astar": {"complete": bool(astar_res.path), "nodes": astar_res.nodes_expanded,
                  "ms": astar_ms, "mem_kb": astar_mem, "cost": astar_res.cost},
        "ids": {"complete": bool(ids_res.path), "nodes": ids_res.nodes_expanded,
                "ms": ids_ms, "mem_kb": ids_mem, "cost": ids_res.cost},
    }
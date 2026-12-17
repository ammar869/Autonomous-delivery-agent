"""Unified movement graph (respects twists) for planning and heuristics.

Deterministic successors come from the same transition model used by the search
(``dynamics.step`` with ``apply_slip=False``), so wind drift and teleport tunnels
are reflected. Forward and reverse Dijkstra keep the heuristic admissible.
"""
from __future__ import annotations

import heapq

import numpy as np

from ..config.instance import Instance
from .costmap import INF
from .dynamics import ACTIONS, step
from .state import DeliveryState


def successors(inst: Instance, costmap: np.ndarray, pos) -> list[tuple[tuple, int]]:
    """Deterministic (next_pos, cost) successors of ``pos`` (no slip)."""
    st = DeliveryState(pos=pos)
    out = []
    for a in range(len(ACTIONS)):
        nxt, _slipped, cost = step(inst, costmap, st, a, rng=None, apply_slip=False)
        if cost < INF:
            out.append((nxt.pos, cost))
    return out


def forward_dist(inst: Instance, costmap: np.ndarray, src) -> dict:
    """Cheapest forward cost from ``src`` to every cell (directed Dijkstra)."""
    dist = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for v, c in successors(inst, costmap, u):
            nd = d + c
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _reverse_graph(inst: Instance, costmap: np.ndarray) -> dict:
    rev: dict = {}
    free = [tuple(map(int, p)) for p in np.argwhere(inst.grid >= 0)]
    for u in free:
        for v, c in successors(inst, costmap, u):
            rev.setdefault(v, []).append((u, c))
    return rev


def dist_to(inst: Instance, costmap: np.ndarray, target) -> dict:
    """Forward cost from every cell to ``target`` (reverse Dijkstra)."""
    rev = _reverse_graph(inst, costmap)
    dist = {target: 0.0}
    pq = [(0.0, target)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")):
            continue
        for p, c in rev.get(u, []):
            nd = d + c
            if nd < dist.get(p, float("inf")):
                dist[p] = nd
                heapq.heappush(pq, (nd, p))
    return dist
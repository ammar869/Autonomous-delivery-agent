"""Heuristics for the delivery problem (B3, B4) — from scratch.

All heuristics are defined on ``DeliveryState`` and lower-bound the true remaining
cost to deliver every remaining stop, so they are admissible.

Distances between cells use a from-scratch Dijkstra over the grid cost map
(no library shortest-path). ``h_own`` is an MST over {current cell} U {remaining
stops} in the metric closure of exact cell distances — distinct from textbook
Manhattan heuristics.
"""
from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

from ..config.instance import Instance
from ..world.costmap import INF, build_cost_map_vectorised
from ..world.movement import dist_to
from ..world.state import DeliveryState


def _dijkstra(costmap: np.ndarray, src: tuple[int, int]) -> dict[tuple[int, int], float]:
    """Exact forward single-source costs from ``src`` over 4-neighbour grid."""
    n = costmap.shape[0]
    dist: dict[tuple[int, int], float] = {src: 0.0}
    pq = [(0.0, src)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist.get((r, c), float("inf")):
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and costmap[nr, nc] < INF:
                nd = d + float(costmap[nr, nc])
                if nd < dist.get((nr, nc), float("inf")):
                    dist[(nr, nc)] = nd
                    heapq.heappush(pq, (nd, (nr, nc)))
    return dist


def _dijkstra_to(costmap: np.ndarray, target: tuple[int, int]) -> dict[tuple[int, int], float]:
    """Forward distance from every cell to ``target`` (reverse Dijkstra).

    Forward edge p->u costs cost(u); relaxing backward from ``target`` adds
    cost(current node), so ``dist[p]`` = cheapest cost of a path p -> target.
    Movement is NOT symmetric (cost depends on the entered cell), so this is not
    the same as a Dijkstra rooted at ``target``.
    """
    n = costmap.shape[0]
    dist: dict[tuple[int, int], float] = {target: 0.0}
    pq = [(0.0, target)]
    while pq:
        d, (r, c) = heapq.heappop(pq)
        if d > dist.get((r, c), float("inf")):
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc  # predecessor cell p
            if 0 <= nr < n and 0 <= nc < n and costmap[nr, nc] < INF:
                nd = d + float(costmap[r, c])  # forward p->(r,c) costs cost(r,c)
                if nd < dist.get((nr, nc), float("inf")):
                    dist[(nr, nc)] = nd
                    heapq.heappush(pq, (nd, (nr, nc)))
    return dist


def _mst_weight(points: list[tuple[int, int]], dist_matrix: dict) -> float:
    """Prim's MST total weight over the metric closure (from scratch)."""
    m = len(points)
    if m <= 1:
        return 0.0
    in_tree = [False] * m
    in_tree[0] = True
    best = [dist_matrix[0][j] for j in range(m)]
    best[0] = float("inf")
    total = 0.0
    for _ in range(m - 1):
        nxt = min(range(m), key=lambda j: best[j])
        total += best[nxt]
        in_tree[nxt] = True
        for j in range(m):
            if not in_tree[j] and dist_matrix[nxt][j] < best[j]:
                best[j] = dist_matrix[nxt][j]
    return total


class HeuristicContext:
    """Precomputes forward distance-to-stop from every cell (4 reverse Dijkstras).

    ``stop_dists[i][cell]`` = cheapest forward cost of a path ``cell -> stop_i``.
    This gives every cell-to-stop distance in 4 Dijkstras total (movement is not
    symmetric, so a forward-from-cell Dijkstra per position is avoided).
    """

    def __init__(self, inst: Instance):
        self.inst = inst
        self.costmap = build_cost_map_vectorised(inst.grid, inst.terrain_cost)
        self.stops = list(inst.delivery_stops)
        self.min_cost = min(inst.terrain_cost.values())
        self.stop_dists = [dist_to(inst, self.costmap, s) for s in self.stops]

    def remaining(self, state: DeliveryState) -> list[int]:
        return [i for i in range(len(self.stops)) if i not in state.delivered]

    def _d(self, stop_idx: int, from_cell: tuple[int, int]) -> float:
        """Forward cost from_cell -> stop_idx."""
        return self.stop_dists[stop_idx].get(from_cell, INF)

    # --- own heuristic: MST over {pos} U remaining stops (exact metric closure) ---
    def h_mst(self, state: DeliveryState) -> float:
        rem = self.remaining(state)
        if not rem:
            return 0.0
        pts = [state.pos] + [self.stops[i] for i in rem]  # 0 = pos, then stops
        m = len(pts)
        dmat = [[0.0] * m for _ in range(m)]
        for a in range(m):
            for b in range(a + 1, m):
                if a == 0:
                    # pos -> stop_{rem[b-1]}
                    w = self._d(rem[b - 1], state.pos)
                else:
                    # stop_{rem[a-1]} -> stop_{rem[b-1]}
                    w = self._d(rem[b - 1], pts[a])
                dmat[a][b] = dmat[b][a] = w
        return _mst_weight(pts, dmat)

    # --- ablation variant: MST over remaining stops only (no current-position edge) ---
    def h_mst_no_pos(self, state: DeliveryState) -> float:
        rem = self.remaining(state)
        if len(rem) <= 1:
            return 0.0
        pts = [self.stops[i] for i in rem]
        m = len(pts)
        dmat = [[0.0] * m for _ in range(m)]
        for a in range(m):
            for b in range(a + 1, m):
                w = self._d(rem[b], pts[a])  # stop_{rem[a]} -> stop_{rem[b]}
                dmat[a][b] = dmat[b][a] = w
        return _mst_weight(pts, dmat)

    # --- baseline 1: Manhattan to nearest remaining stop * min terrain cost ---
    def h_manhattan_scaled(self, state: DeliveryState) -> float:
        rem = self.remaining(state)
        if not rem:
            return 0.0
        r, c = state.pos
        best = min(abs(r - self.stops[i][0]) + abs(c - self.stops[i][1]) for i in rem)
        return float(best) * self.min_cost

    # --- baseline 2: exact distance to the farthest remaining stop ---
    def h_farthest(self, state: DeliveryState) -> float:
        rem = self.remaining(state)
        if not rem:
            return 0.0
        return float(max(self._d(i, state.pos) for i in rem))


def make_heuristic(name: str, ctx: HeuristicContext):
    table = {
        "mst": lambda prob, s: ctx.h_mst(s),
        "manhattan_scaled": lambda prob, s: ctx.h_manhattan_scaled(s),
        "farthest": lambda prob, s: ctx.h_farthest(s),
        "zero": lambda prob, s: 0.0,
    }
    if name not in table:
        raise ValueError(f"unknown heuristic {name}")
    return table[name]
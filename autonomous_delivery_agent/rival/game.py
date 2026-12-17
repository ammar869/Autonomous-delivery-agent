"""Reduced rival game (C1): a local-window pursuit-evasion model.

Full-grid game search is intractable, so we restrict play to a window around the
agent. The agent (maximiser) tries to reach a target cell (the window edge toward
the nearest real delivery stop); the rival (minimiser, an *interceptor*) tries to
catch the agent. Turn-based, fixed depth. Distances are precomputed all-pairs
forward costs within the window for O(1) evaluation.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from ..config.instance import Instance
from ..world.costmap import INF, build_cost_map_vectorised

MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)]  # includes stay


@dataclass(frozen=True)
class GameState:
    agent: tuple[int, int]
    rival: tuple[int, int]
    turn: int          # 0 = agent (max), 1 = rival (min)
    depth: int


def _dijkstra(costmap: np.ndarray, src) -> dict:
    n = costmap.shape[0]
    dist = {src: 0.0}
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


class ReducedGame:
    def __init__(self, inst: Instance, radius: int = 3, max_depth: int | None = None):
        self.inst = inst
        self.full_cost = build_cost_map_vectorised(inst.grid, inst.terrain_cost)
        self.center = inst.start
        self.radius = radius
        self.max_depth = max_depth if max_depth is not None else 3 * inst.adversary_search_depth
        r0, c0 = self.center
        n = inst.grid_size
        rows = range(max(0, r0 - radius), min(n, r0 + radius + 1))
        cols = range(max(0, c0 - radius), min(n, c0 + radius + 1))
        self.cells = [(r, c) for r in rows for c in cols if self.full_cost[r, c] < INF]
        self.cellset = set(self.cells)
        # local cost map indexed by window offset
        self.rmin, self.cmin = min(r for r, _ in self.cells), min(c for _, c in self.cells)
        self.rmax, self.cmax = max(r for r, _ in self.cells), max(c for _, c in self.cells)
        H = self.rmax - self.rmin + 1
        W = self.cmax - self.cmin + 1
        self.win = np.full((H, W), INF, dtype=np.int64)
        for (r, c) in self.cells:
            self.win[r - self.rmin, c - self.cmin] = self.full_cost[r, c]
        # all-pairs forward distance within window
        self._dist = {a: _dijkstra(self.win, (a[0] - self.rmin, a[1] - self.cmin))
                      for a in self.cells}
        # target: window cell nearest (Manhattan) to the nearest real stop (reachable goal)
        start_d = _dijkstra(self.full_cost, self.center)
        nearest_stop = min(inst.delivery_stops, key=lambda s: start_d.get(s, INF))
        self.target = min(
            self.cells,
            key=lambda a: abs(a[0] - nearest_stop[0]) + abs(a[1] - nearest_stop[1]),
        )
        # default rival start: farthest free cell (overridden per-game in play_many)
        self.rival_start = max(self.cells, key=lambda a: self.dist(self.center, a))
        self.start = GameState(self.center, self.rival_start, 0, 0)

    def dist(self, a, b) -> float:
        if a == b:
            return 0.0
        return self._dist[a].get((b[0] - self.rmin, b[1] - self.cmin), INF)

    def mobility(self, cell) -> int:
        r, c = cell
        return sum((r + dr, c + dc) in self.cellset for dr, dc in MOVES[:4])

    def is_win(self, s: GameState) -> bool:
        return s.agent == self.target

    def is_loss(self, s: GameState) -> bool:
        return s.agent == s.rival

    def terminal(self, s: GameState) -> bool:
        return self.is_win(s) or self.is_loss(s) or s.depth >= self.max_depth

    def player(self, s: GameState) -> int:
        return s.turn

    def legal_moves(self, s: GameState):
        pos = s.agent if s.turn == 0 else s.rival
        out = []
        for dr, dc in MOVES:
            np_ = (pos[0] + dr, pos[1] + dc)
            if np_ in self.cellset:
                out.append(np_)
        return out

    def apply(self, s: GameState, newpos) -> GameState:
        if s.turn == 0:
            return GameState(newpos, s.rival, 1, s.depth + 1)
        return GameState(s.agent, newpos, 0, s.depth + 1)


def build_reduced_game(inst: Instance, radius: int = 3, max_depth: int | None = None) -> ReducedGame:
    return ReducedGame(inst, radius=radius, max_depth=max_depth)
"""Cost-map construction: vectorised vs pure-Python loop, plus benchmark (A1, A2).

The cost map assigns a traversal cost to every cell:
    blocked (-1) -> a large sentinel (INF) so planners can treat it as impassable,
    free cells   -> terrain_cost[terrain]  (road/grass/mud/ford).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..config.instance import TERRAINS, Instance

INF = np.iinfo(np.int64).max // 4  # safe "infinite" cost sentinel


def _cost_lookup(terrain_cost: dict[str, int]) -> np.ndarray:
    """LUT indexed by terrain index 0..3; index 4 (blocked) -> INF."""
    lut = np.array([terrain_cost[t] for t in TERRAINS] + [INF], dtype=np.int64)
    return lut


def build_cost_map_vectorised(grid: np.ndarray, terrain_cost: dict[str, int]) -> np.ndarray:
    """Vectorised cost map via a lookup table and a single fancy-index (A1)."""
    lut = _cost_lookup(terrain_cost)
    idx = np.where(grid < 0, 4, grid)  # map blocked -> index 4
    return lut[idx]


def build_cost_map_loop(grid: np.ndarray, terrain_cost: dict[str, int]) -> np.ndarray:
    """Pure-Python nested-loop baseline (A2 comparison)."""
    n = grid.shape[0]
    out = np.empty((n, n), dtype=np.int64)
    for r in range(n):
        row = grid[r]
        for c in range(n):
            v = int(row[c])
            out[r, c] = INF if v < 0 else terrain_cost[TERRAINS[v]]
    return out


def _time_call(fn, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


@dataclass
class BenchmarkResult:
    vectorised_ms: float
    loop_ms: float
    speedup: float
    equal: bool


def benchmark_cost_map(inst: Instance, repeats: int = 20) -> BenchmarkResult:
    """Time both implementations on the instance grid and report speed-up (A2)."""
    g = inst.grid
    tc = inst.terrain_cost
    vec = build_cost_map_vectorised(g, tc)
    loop = build_cost_map_loop(g, tc)
    equal = bool(np.array_equal(vec, loop))
    t_vec = _time_call(lambda: build_cost_map_vectorised(g, tc), repeats) * 1000.0
    t_loop = _time_call(lambda: build_cost_map_loop(g, tc), repeats) * 1000.0
    speedup = t_loop / t_vec if t_vec > 0 else float("inf")
    return BenchmarkResult(t_vec, t_loop, speedup, equal)
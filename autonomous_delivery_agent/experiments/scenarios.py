"""Seeded scenario generator (E3): >=30 scenarios per configuration.

Each scenario is a derived sub-problem of the group's instance (same grid/terrain,
new start + 4 stops drawn from the reachable free cells), seeded from the CMS IDs.
"""
from __future__ import annotations

import dataclasses
from collections import deque

import numpy as np

from ..config.instance import Instance
from ..config.seeds import scenario_seed


def _reachable(grid, start) -> set:
    n = grid.shape[0]
    seen = {start}
    q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] >= 0 and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append((nr, nc))
    return seen


def generate_scenarios(inst: Instance, config_id: str, count: int = 30) -> list[Instance]:
    rng = np.random.default_rng(scenario_seed(config_id, 0))
    free = [tuple(map(int, p)) for p in np.argwhere(inst.grid >= 0)]
    scenarios = []
    for i in range(count):
        local = np.random.default_rng(scenario_seed(config_id, i))
        start = free[int(local.integers(len(free)))]
        reach = _reachable(inst.grid, start)
        reach = [c for c in reach if c != start]
        k = min(len(inst.delivery_stops), len(reach))
        idx = local.choice(len(reach), size=k, replace=False)
        stops = [reach[int(j)] for j in idx]
        scenarios.append(dataclasses.replace(inst, start=start, delivery_stops=stops))
    return scenarios
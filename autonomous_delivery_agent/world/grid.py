"""NumPy grid wrapper and helpers (A1).

Grid encoding (from oel_instance.py):
    0 = road, 1 = grass, 2 = mud, 3 = ford, -1 = blocked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config.instance import TERRAINS, Instance


@dataclass
class Grid:
    data: np.ndarray  # 2-D int array, values in {-1, 0, 1, 2, 3}

    @property
    def n(self) -> int:
        return self.data.shape[0]

    def is_blocked(self, r: int, c: int) -> bool:
        return self.data[r, c] < 0

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.n and 0 <= c < self.n

    def terrain_name(self, r: int, c: int) -> str:
        v = int(self.data[r, c])
        return "blocked" if v < 0 else TERRAINS[v]

    def free_cells(self) -> np.ndarray:
        return np.argwhere(self.data >= 0)


def load_grid(inst: Instance) -> Grid:
    """Wrap the instance grid (already a NumPy array)."""
    return Grid(inst.grid.astype(np.int64, copy=False))
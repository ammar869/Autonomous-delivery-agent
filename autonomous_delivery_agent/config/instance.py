"""Single source of truth for the group's generated OEL instance.

The instance is produced exclusively by the instructor-provided ``oel_instance.py``
from the three CMS IDs. Nothing here invents or mutates instance values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

import oel_instance

# --- Group identity (use exactly, everywhere a stamp is required) -------------
MEMBERS: list[tuple[str, str]] = [
    ("Ammar Hassan", "534672"),
    ("Alyan Khan", "534664"),
    ("Abdul Mohiz", "534658"),
]
CMS_IDS: list[str] = [cms for _, cms in MEMBERS]

TERRAINS = oel_instance.TERRAINS  # ["road", "grass", "mud", "ford"]


@dataclass(frozen=True)
class Instance:
    """Immutable view of the generated instance plus the loaded grid."""

    instance_id: str
    grid_size: int
    terrain_cost: dict[str, int]
    obstacle_density: float
    start: tuple[int, int]
    delivery_stops: list[tuple[int, int]]
    adversary: str
    slip_probability: float
    adversary_search_depth: int
    twists: list[str]
    grid: np.ndarray
    members: list[tuple[str, str]] = field(default_factory=lambda: list(MEMBERS))
    third_twist: Optional[str] = None

    def stamp(self) -> str:
        """Full name + CMS ID line required on every output (G1)."""
        return oel_instance.stamp(self.members)

    def cost_of(self, terrain_index: int) -> int:
        """Travel cost for a terrain index (0..3); blocked (-1) handled elsewhere."""
        return self.terrain_cost[TERRAINS[terrain_index]]


def load_instance(third_twist: Optional[str] = "limited_carrying_capacity") -> Instance:
    """Generate the deterministic instance from the group's CMS IDs.

    ``third_twist`` is optional text (pending instructor approval); it does not
    alter the generated grid/instance, only records the proposed rule.
    """
    raw, grid = oel_instance.make_instance(list(CMS_IDS))
    return Instance(
        instance_id=raw["instance_id"],
        grid_size=raw["grid_size"],
        terrain_cost=raw["terrain_cost"],
        obstacle_density=raw["obstacle_density"],
        start=tuple(raw["start"]),
        delivery_stops=[tuple(s) for s in raw["delivery_stops"]],
        adversary=raw["adversary"],
        slip_probability=raw["slip_probability"],
        adversary_search_depth=raw["adversary_search_depth"],
        twists=list(raw["twists"]),
        grid=grid,
        members=list(MEMBERS),
        third_twist=third_twist,
    )


if __name__ == "__main__":
    inst = load_instance()
    print(inst.stamp())
    print(f"instance_id={inst.instance_id} size={inst.grid_size} adversary={inst.adversary}")
    print(f"twists={inst.twists} third_twist={inst.third_twist}")
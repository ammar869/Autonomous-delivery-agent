"""Search/agent state (B2). Hashable so planners can use closed sets.

The state always includes position and the set of delivered parcels. Twist-driven
fields (fuel, budget, time) are present so the state space genuinely changes with
the assigned twists (U2) and the approved third twist.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, Optional


@dataclass(frozen=True)
class DeliveryState:
    pos: tuple[int, int]
    delivered: FrozenSet[int] = field(default_factory=frozenset)
    # Twist-dependent fields (kept optional; set when the relevant twist is active).
    fuel: Optional[int] = None          # fuel_limit_with_charging_stations
    budget: Optional[int] = None        # toll_gates_budget
    time_step: Optional[int] = None     # rush_hour / construction-zones (3rd twist)
    cargo: FrozenSet[int] = field(default_factory=frozenset)  # 3rd twist (capacity)

    def with_pos(self, pos: tuple[int, int]) -> "DeliveryState":
        return DeliveryState(pos, self.delivered, self.fuel, self.budget,
                             self.time_step, self.cargo)

    def is_goal(self, n_stops: int) -> bool:
        return len(self.delivered) == n_stops
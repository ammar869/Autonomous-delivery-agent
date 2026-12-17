"""Twist registry and their formal effect on the model (U2, U3).

Each twist declares which part of the model it changes:
    state space / cost function / transition model.
Assigned twists for instance 79d1e83c: wind_drift, teleport_tunnels.
Third twist (Option A: limited carrying capacity) is PENDING INSTRUCTOR APPROVAL;
it is represented abstractly here and must not be treated as final until approved.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..config.instance import Instance


@dataclass(frozen=True)
class TwistSpec:
    name: str
    affects: tuple[str, ...]  # subset of {"state", "cost", "transition"}
    summary: str


TWIST_SPECS: dict[str, TwistSpec] = {
    "fuel_limit_with_charging_stations": TwistSpec(
        "fuel_limit_with_charging_stations", ("state", "transition"),
        "Fuel depletes per move; charging stations refill. Adds fuel to state."),
    "one_way_streets": TwistSpec(
        "one_way_streets", ("transition",),
        "Directed edges: some moves forbidden in one direction."),
    "rush_hour_time_varying_costs": TwistSpec(
        "rush_hour_time_varying_costs", ("cost", "state"),
        "Edge costs vary with time step; adds time to state."),
    "fog_partial_observability": TwistSpec(
        "fog_partial_observability", ("state",),
        "Limited percept radius -> partially observable; belief in state."),
    "toll_gates_budget": TwistSpec(
        "toll_gates_budget", ("cost", "state"),
        "Crossing toll cells spends budget; adds budget to state."),
    "teleport_tunnels": TwistSpec(
        "teleport_tunnels", ("transition",),
        "Certain cells teleport the agent to a paired cell (changes edges)."),
    "wind_drift": TwistSpec(
        "wind_drift", ("transition",),
        "Movement vector perturbed by a wind field (may push agent off target)."),
    "rival_steals_parcels": TwistSpec(
        "rival_steals_parcels", ("state", "transition"),
        "Rival can remove delivered/parcels, changing the delivered set."),
}

# Third-twist candidate (Option A) — APPROVED and integrated.
THIRD_TWIST_K = 2  # maximum parcels carried at once (van capacity)
THIRD_TWIST_CANDIDATE = TwistSpec(
    "limited_carrying_capacity",
    ("state", "cost", "transition"),
    "Carry at most K parcels; load only at the depot; deliver only the matching "
    "stop. Adds cargo + at-depot to the state and extra depot-trip cost.",
)


def is_third_twist_active(inst) -> bool:
    return getattr(inst, "third_twist", None) == "limited_carrying_capacity"


def load_list(inst, delivered, cargo) -> list[int]:
    """Deterministic load choice at the depot: nearest-K undelivered, not carried.

    "Nearest" is by stop index order (stable, reproducible). Returns the stops to
    load now (up to K).
    """
    remaining = [i for i in range(len(inst.delivery_stops))
                 if i not in delivered and i not in cargo]
    return remaining[:THIRD_TWIST_K]


def active_specs(twists: list[str], third_twist: Optional[str] = None) -> list[TwistSpec]:
    specs = [TWIST_SPECS[t] for t in twists]
    if third_twist == "limited_carrying_capacity":
        specs.append(THIRD_TWIST_CANDIDATE)
    return specs


def affects(twists: list[str], part: str, third_twist: Optional[str] = None) -> bool:
    return any(part in s.affects for s in active_specs(twists, third_twist))


# --- Concrete deterministic twist mechanics (transition-model twists) ---------
_TELEPORT_CACHE: dict[str, dict] = {}


def teleport_map(inst: Instance) -> dict:
    """Deterministic one-way teleport tunnels: entrance cell -> exit cell.

    Derived from the instance id so it is reproducible. Cached per instance.
    """
    if inst.instance_id in _TELEPORT_CACHE:
        return _TELEPORT_CACHE[inst.instance_id]
    pairs: dict = {}
    if "teleport_tunnels" in inst.twists:
        rng = np.random.default_rng(int(inst.instance_id, 16))
        free = [tuple(map(int, p)) for p in np.argwhere(inst.grid >= 0)]
        k = min(6, len(free))
        pick = rng.choice(len(free), size=k, replace=False)
        for i in range(0, k - 1, 2):
            pairs[free[int(pick[i])]] = free[int(pick[i + 1])]
    _TELEPORT_CACHE[inst.instance_id] = pairs
    return pairs


def is_windy(inst: Instance, r: int, c: int) -> bool:
    """Deterministic wind band (diagonal stripes)."""
    return "wind_drift" in inst.twists and (r + c) % 7 == 0


def wind_offset(inst: Instance, r: int, c: int) -> tuple[int, int]:
    """Wind drift pushes the agent one cell east on windy cells."""
    return (0, 1) if is_windy(inst, r, c) else (0, 0)
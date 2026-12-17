"""Transition model (A4, C3): movement with slip, wind drift, teleport tunnels.

Minimax/Alpha-Beta (Part C) assume deterministic moves; the *simulator* applies the
slip probability here. The assigned twists change the transition model:
  - teleport_tunnels: deterministic (in planning graph + heuristic) — entering an
    entrance warps the agent to its exit,
  - wind_drift: a stochastic execution perturbation (simulator only, like slip) —
    on windy cells the agent is pushed one cell east.
Planning (apply_slip=False) uses intended moves + teleport, so the instance stays
solvable and the heuristic (teleport-aware) stays admissible.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config.instance import Instance
from .costmap import INF
from .state import DeliveryState
from . import twists

# (down, up, right, left, wait)
ACTIONS: list[tuple[int, int]] = [(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)]
ACTION_NAMES = ["down", "up", "right", "left", "wait"]


def _inside(inst: Instance, r: int, c: int) -> bool:
    return 0 <= r < inst.grid_size and 0 <= c < inst.grid_size


def step(
    inst: Instance,
    costmap: np.ndarray,
    state: DeliveryState,
    action_idx: int,
    rng: Optional[np.random.Generator] = None,
    apply_slip: bool = True,
) -> tuple[DeliveryState, bool, int]:
    """Apply one action. Returns (next_state, slipped, step_cost).

    ``step_cost`` is INF if the move is blocked/illegal. Slip replaces the intended
    direction with a random different one with probability ``inst.slip_probability``.
    Wind drift and teleport tunnels are applied deterministically (no slip needed).
    """
    slipped = False
    actual = action_idx
    if apply_slip and rng is not None and rng.random() < inst.slip_probability:
        slipped = True
        choices = [i for i in range(len(ACTIONS)) if i != action_idx]
        actual = int(rng.choice(choices))

    dr, dc = ACTIONS[actual]
    r, c = state.pos
    nr, nc = r + dr, c + dc

    # wind_drift is a stochastic execution perturbation (simulator only); planning
    # (apply_slip=False) uses the intended move so the instance stays solvable.
    if apply_slip and rng is not None:
        wr, wc = twists.wind_offset(inst, r, c)
        if (wr or wc) and rng.random() < 0.5:  # gusty: 50% of windy cells
            nr, nc = nr + wr, nc + wc

    if not _inside(inst, nr, nc) or costmap[nr, nc] >= INF:
        return state, slipped, INF  # illegal / blocked

    # teleport_tunnels: deterministic warp (in both planning and execution)
    exit_cell = twists.teleport_map(inst).get((nr, nc))
    if exit_cell is not None and _inside(inst, *exit_cell) and costmap[exit_cell] < INF:
        nr, nc = exit_cell

    step_cost = int(costmap[nr, nc])
    return state.with_pos((nr, nc)), slipped, step_cost
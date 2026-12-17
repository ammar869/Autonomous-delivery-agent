"""Delivery search problem (B2): state = (pos, delivered set[, twist fields]).

Planning assumes deterministic moves (slip is applied only in the simulator, C3).
With the approved third twist (limited carrying capacity, K), the state also tracks
the carried parcels (``cargo``); the agent loads only at the depot and may deliver
only a stop whose parcel it is carrying.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..config.instance import Instance
from ..world.costmap import INF, build_cost_map_vectorised
from ..world.dynamics import ACTIONS, step
from ..world.state import DeliveryState
from ..world import twists

LOAD_ACTION = len(ACTIONS)  # special "load at depot" action index


class DeliveryProblem:
    def __init__(self, inst: Instance, heuristic: Optional[Callable] = None):
        self.inst = inst
        self.costmap = build_cost_map_vectorised(inst.grid, inst.terrain_cost)
        self.stops = list(inst.delivery_stops)
        self.stop_index = {s: i for i, s in enumerate(self.stops)}
        self.n_stops = len(self.stops)
        self.rng = np.random.default_rng(0)  # deterministic; slip disabled in planning
        self.heuristic = heuristic or (lambda prob, s: 0.0)
        self.capacity = twists.is_third_twist_active(inst)
        self.K = twists.THIRD_TWIST_K
        self.start = DeliveryState(pos=inst.start, delivered=frozenset(), cargo=frozenset())

    def is_goal(self, state: DeliveryState) -> bool:
        return len(state.delivered) == self.n_stops

    def h(self, state: DeliveryState) -> float:
        return float(self.heuristic(self, state))

    def neighbors(self, state: DeliveryState):
        """Yield (action_idx, next_state, step_cost) for deterministic moves + load."""
        # load at depot (third twist)
        if self.capacity and state.pos == self.inst.start:
            load = twists.load_list(self.inst, state.delivered, state.cargo)
            if load:
                newcargo = state.cargo | set(load)
                yield (LOAD_ACTION,
                       DeliveryState(state.pos, state.delivered, state.fuel,
                                     state.budget, state.time_step, newcargo),
                       0)
        for a in range(len(ACTIONS)):
            nxt, _slipped, cost = step(
                self.inst, self.costmap, state, a, self.rng, apply_slip=False
            )
            if cost >= INF:
                continue
            delivered = state.delivered
            cargo = state.cargo
            idx = self.stop_index.get(nxt.pos)
            if idx is not None and idx not in delivered:
                can_deliver = (not self.capacity) or (idx in cargo)
                if can_deliver:
                    delivered = delivered | {idx}
                    if self.capacity:
                        cargo = cargo - {idx}
                    nxt = DeliveryState(nxt.pos, delivered, nxt.fuel, nxt.budget,
                                        nxt.time_step, cargo)
            yield a, nxt, cost
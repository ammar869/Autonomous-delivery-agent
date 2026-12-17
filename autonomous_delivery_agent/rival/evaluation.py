"""Own evaluation function for the reduced rival game (C4).

At least four features with weights; the agent is the maximiser. Weights are
provisional here and tuned by grid search in Phase 5.

Features (agent perspective, higher = better for the agent):
  f1 progress      = -forward_dist(agent, target)         (closer to target is better)
  f2 safety        =  forward_dist(rival, agent)          (rival farther is better)
  f3 race          =  dist(rival,target) - dist(agent,target)
  f4 mobility      =  free_neighbours(agent) - free_neighbours(rival)
"""
from __future__ import annotations

from dataclasses import dataclass

DEFAULT_WEIGHTS = {
    "progress": 1.0,
    "safety": 0.5,
    "race": 0.5,
    "mobility": 0.2,
}

WIN = 1000.0
LOSS = -1000.0
DRAW = 0.0


@dataclass
class Evaluation:
    weights: dict

    def __call__(self, game, state) -> float:
        if game.is_win(state):
            return WIN
        if game.is_loss(state):
            return LOSS
        f = features(game, state)
        w = self.weights
        return (w["progress"] * f["progress"] + w["safety"] * f["safety"]
                + w["race"] * f["race"] + w["mobility"] * f["mobility"])


def features(game, state) -> dict:
    a, r = state.agent, state.rival
    d_at = game.dist(a, game.target)
    d_rt = game.dist(r, game.target)
    d_ra = game.dist(r, a)
    return {
        "progress": -d_at,
        "safety": float(d_ra),
        "race": float(d_rt - d_at),
        "mobility": float(game.mobility(a) - game.mobility(r)),
    }
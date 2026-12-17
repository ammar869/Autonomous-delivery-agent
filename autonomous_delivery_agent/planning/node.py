"""Search node and result containers shared by the planners."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from ..world.state import DeliveryState


@dataclass
class Node:
    state: DeliveryState
    g: float = 0.0            # cost from start
    h: float = 0.0            # heuristic estimate to goal
    parent: Optional["Node"] = None
    action: Optional[int] = None

    @property
    def priority_f(self) -> float:
        return self.g + self.h


@dataclass
class SearchResult:
    path: list[int] = field(default_factory=list)          # action indices from start
    states: list[DeliveryState] = field(default_factory=list)
    cost: float = float("inf")
    nodes_expanded: int = 0
    peak_frontier: int = 0
    complete: bool = True
    depth_limit_hit: bool = False


def reconstruct(node: Node) -> tuple[list[int], list[DeliveryState]]:
    """Walk parents back to the root; return (actions, states) forward order."""
    actions: list[int] = []
    states: list[DeliveryState] = []
    cur: Optional[Node] = node
    while cur is not None:
        if cur.action is not None:
            actions.append(cur.action)
        states.append(cur.state)
        cur = cur.parent
    actions.reverse()
    states.reverse()
    return actions, states
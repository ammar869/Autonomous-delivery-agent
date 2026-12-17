"""Thought/Action/Observation trace (D5) and Sense-Reason-Act mapping (Lab 3)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Step:
    thought: str
    action: str
    observation: str


@dataclass
class Trace:
    steps: list[Step] = field(default_factory=list)

    def add(self, thought: str, action: str, observation: str) -> None:
        self.steps.append(Step(thought, action, observation))


def sense_reason_act(trace: Trace) -> dict:
    """Map a trace to the Sense-Reason-Act cycle."""
    return {
        "sense": [s.observation for s in trace.steps],   # Observation = Sense
        "reason": [s.thought for s in trace.steps],       # Thought = Reason
        "act": [s.action for s in trace.steps],           # Action = Act
    }
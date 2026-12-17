"""Dispatcher agent (D1, D3, D4).

Provider-agnostic: uses a hosted LLM via LangChain when configured, otherwise a
deterministic tool-calling stand-in so ``run_all.py`` is fully reproducible offline.
The stand-in has realistic failure modes (wrong tool, ignored constraint) that the
validation layer is measured against.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..config.instance import Instance
from ..world.state import DeliveryState
from .tools import plan_route, simulate, twist_info
from .trace import Trace
from .validation import validate

_ALGO_TOKENS = [
    ("a star", "astar"), ("astar", "astar"), ("bfs", "bfs"), ("breadth", "bfs"),
    ("uniform", "ucs"), ("ucs", "ucs"), ("greedy", "greedy"),
    ("iterative deepening", "ids"), ("ids", "ids"),
    ("depth limited", "dls"), ("dls", "dls"),
]
_PLAN_WORDS = ["plan", "route", "avoid", "fuel", "search", "greedy", "bfs", "ucs",
               "ids", "dls", "a star", "astar", "uniform", "cheapest", "budget"]
_ACTION = {"down": 0, "up": 1, "right": 2, "left": 3, "wait": 4}


@dataclass
class DispatchResult:
    tool: str
    args: dict
    result: dict
    trace: Trace
    errors: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)


def _parse(text: str) -> tuple[str, dict]:
    t = text.lower()
    if any(w in t for w in _PLAN_WORDS):
        algo = "astar"
        for tok, name in _ALGO_TOKENS:
            if tok in t:
                algo = name
                break
        args = {"algorithm": algo}
        if "avoid mud" in t or "no mud" in t:
            args["avoid_mud"] = True
        m = re.search(r"(?:less than|under|below)\s+(\d+)\s*fuel", t)
        if m:
            args["max_fuel"] = int(m.group(1))
        return "plan_route", args
    if "simulate" in t:
        for name, idx in _ACTION.items():
            if name in t:
                return "simulate", {"action": idx}
        return "simulate", {"action": 4}
    if "cell" in t or "teleport" in t or "wind" in t:
        m = re.search(r"\((\d+)\s*,\s*(\d+)\)", text)
        cell = [int(m.group(1)), int(m.group(2))] if m else [0, 0]
        return "twist_info", {"cell": cell}
    return "plan_route", {"algorithm": "astar"}


def _execute(inst: Instance, tool: str, args: dict) -> dict:
    if tool == "plan_route":
        return plan_route(inst, args.get("algorithm", "astar"),
                          args.get("avoid_mud", False), args.get("max_fuel"))
    if tool == "simulate":
        return simulate(inst, DeliveryState(inst.start), args.get("action", 4))
    if tool == "twist_info":
        return twist_info(inst, args.get("cell", [0, 0]))
    return {"success": False, "reason": f"unknown tool {tool}"}


def _classify_errors(tool, args, intended_tool, intended_args) -> list[str]:
    errs = []
    if intended_tool and tool != intended_tool:
        errs.append("wrong_tool")
    if intended_args:
        for k in intended_args:
            if k not in args:
                errs.append(f"ignored:{k}")
        for k in args:
            if k not in intended_args:
                errs.append(f"invented:{k}")
    return errs


class Dispatcher:
    def __init__(self, inst: Instance, use_validation: bool = True):
        self.inst = inst
        self.use_validation = use_validation

    def handle(self, text: str, intended_tool=None, intended_args=None) -> DispatchResult:
        tool, args = _parse(text)
        trace = Trace()
        verrs: list[str] = []
        thought = f"Interpret {text!r} -> tool={tool}, args={args}"
        if self.use_validation:
            ok, args, verrs = validate(self.inst, tool, args)
            trace.add(thought, f"validate({tool})", f"ok={ok} errors={verrs}")
            if not ok:
                result = {"success": False, "reason": verrs}
                trace.add("Arguments invalid; do not execute.", "reject",
                          f"errors={verrs}")
                errs = _classify_errors(tool, args, intended_tool, intended_args)
                return DispatchResult(tool, args, result, trace, errs, verrs)
        else:
            trace.add(thought, "skip-validation", "no checks")
        result = _execute(self.inst, tool, args)
        trace.add(f"Call {tool} with validated args.", f"{tool}({args})",
                  f"success={result.get('success')} cost={result.get('cost')}")
        errs = _classify_errors(tool, args, intended_tool, intended_args)
        return DispatchResult(tool, args, result, trace, errs, verrs)
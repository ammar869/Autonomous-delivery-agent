"""Validation layer (D4): check tool arguments against the instance pre-execution."""
from __future__ import annotations

from ..config.instance import Instance
from .tools import ALLOWED_ALGOS


def validate(inst: Instance, tool: str, args: dict) -> tuple[bool, dict, list[str]]:
    """Return (ok, corrected_args, errors). Corrects minor issues (e.g. case)."""
    errors: list[str] = []
    a = dict(args)

    if tool == "plan_route":
        algo = str(a.get("algorithm", "astar")).lower().replace(" ", "")
        if algo not in ALLOWED_ALGOS:
            errors.append(f"unknown algorithm '{a.get('algorithm')}'")
        else:
            a["algorithm"] = algo
        mf = a.get("max_fuel", None)
        if mf is not None:
            if not isinstance(mf, (int, float)) or mf <= 0:
                errors.append(f"max_fuel must be positive, got {mf}")
            else:
                a["max_fuel"] = mf
        am = a.get("avoid_mud", False)
        if not isinstance(am, bool):
            errors.append("avoid_mud must be boolean")
    elif tool == "twist_info":
        cell = a.get("cell")
        if (not isinstance(cell, (list, tuple)) or len(cell) != 2
                or not all(isinstance(x, int) for x in cell)):
            errors.append(f"cell must be [int,int], got {cell}")
        else:
            r, c = cell
            # recoverable: clamp out-of-bounds cells into the grid
            a["cell"] = [min(max(r, 0), inst.grid_size - 1),
                         min(max(c, 0), inst.grid_size - 1)]
    elif tool == "simulate":
        act = a.get("action")
        if not isinstance(act, int) or not (0 <= act < 5):
            errors.append(f"action must be 0..4, got {act}")
    else:
        errors.append(f"unknown tool '{tool}'")

    return (len(errors) == 0), a, errors
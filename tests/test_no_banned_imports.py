"""Guard: no banned library implementations of core algorithms (G4).

Scans the from-scratch algorithm packages (planning, rival) for banned imports.
networkx is permitted only for drawing and is not used by the core algorithms.
"""
from __future__ import annotations

import re
from pathlib import Path

BANNED = [
    r"\bimport\s+networkx\b",
    r"\bfrom\s+networkx\b",
    r"\bsimpleai\b",
    r"\bfrom\s+aima\b",
    r"\bimport\s+aima\b",
    r"\bimport\s+gym\b",
    r"\bfrom\s+gym\b",
    r"minimax_package",
    r"ready.?made",
]

CORE_DIRS = ["autonomous_delivery_agent/planning", "autonomous_delivery_agent/rival"]


def test_no_banned_imports():
    root = Path(__file__).resolve().parent.parent
    offenders = []
    for d in CORE_DIRS:
        base = root / d
        if not base.exists():
            continue
        for py in base.rglob("*.py"):
            text = py.read_text(encoding="utf-8")
            for pat in BANNED:
                if re.search(pat, text, flags=re.IGNORECASE):
                    offenders.append(f"{py.relative_to(root)}: {pat}")
    assert not offenders, "Banned imports found:\n" + "\n".join(offenders)


if __name__ == "__main__":
    test_no_banned_imports()
    print("OK: no banned imports")
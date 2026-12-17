"""Failure analysis (E3): categorise failures from the experiment configs."""
from __future__ import annotations

from collections import Counter


def classify_failures(rows: list[dict]) -> dict:
    """rows: list of {config, success, reason}."""
    total = len(rows)
    fails = [r for r in rows if not r["success"]]
    reasons = Counter(r.get("reason", "unknown") for r in fails)
    return {
        "total": total,
        "failures": len(fails),
        "failure_rate": len(fails) / total if total else 0.0,
        "reasons": dict(reasons),
    }
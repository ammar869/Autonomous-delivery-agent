"""Statistics: mean with 95% CI and Wilson interval for proportions (E3, C5)."""
from __future__ import annotations

import math


def mean_ci(xs, z: float = 1.96) -> dict:
    xs = list(xs)
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    m = sum(xs) / n
    if n == 1:
        return {"n": 1, "mean": m, "lo": m, "hi": m}
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    half = z * math.sqrt(var / n)
    return {"n": n, "mean": m, "lo": m - half, "hi": m + half}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
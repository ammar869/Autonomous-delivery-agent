"""Reproducible seeding derived from the group's CMS IDs (E3, G8)."""
from __future__ import annotations

import hashlib

from .instance import CMS_IDS


def scenario_seed(config_id: str, scenario_idx: int) -> int:
    """Deterministic seed for a (configuration, scenario) pair.

    Derived from the sorted CMS IDs so every group's scenario stream is unique
    and reproducible by the instructor.
    """
    key = "|".join(sorted(CMS_IDS)) + f"|{config_id}|{scenario_idx}"
    h = hashlib.sha256(key.encode()).hexdigest()
    return int(h[:16], 16)
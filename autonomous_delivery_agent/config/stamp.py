"""Stamping helpers. Every artifact must carry the group stamp (G1)."""
from __future__ import annotations

import oel_instance

from .instance import MEMBERS


def stamp(members=None) -> str:
    """Return the 'Name (CMS) | ...' line for the group (default: this group)."""
    return oel_instance.stamp(members if members is not None else MEMBERS)


def stamped(text: str, members=None) -> str:
    """Prefix/suffix a block of text with the stamp so no output is unstamped."""
    line = stamp(members)
    return f"{line}\n{text}\n{line}"
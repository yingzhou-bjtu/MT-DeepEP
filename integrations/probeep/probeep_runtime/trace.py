"""One switch for the runtime's diagnostic narration.

The runtime grew 131 `PROBEEP_*` switches, many of them a boolean that only
decides whether to print, so reading one line out of a 3 000-line module meant
rebuilding the serving command from memory.  This module is the single place
that answers "does this line get printed": one mask, `PROBEEP_TRACE`, with
comma-separated groups, and `PROBEEP_TRACE=0` to silence everything.

The default keeps the group the campaign's evidence already parses (`gate`), so
consolidating the switches cannot silently delete a marker a recorded cell
depends on.  Noisier diagnostics move here one group at a time, each when its
own cell is next measured.
"""

from __future__ import annotations

import json
import os

DEFAULT_MASK = "gate"

_seen: set[tuple] = set()


def mask() -> frozenset[str]:
    """Active trace groups; unset means the default, `0` means none."""
    raw = os.environ.get("PROBEEP_TRACE")
    if raw is None:
        raw = DEFAULT_MASK
    raw = raw.strip()
    if not raw or raw == "0":
        return frozenset()
    return frozenset(part.strip() for part in raw.split(",") if part.strip())


def enabled(group: str) -> bool:
    return group in mask()


def emit(name: str, payload: dict | None = None, *, group: str = "gate", once: bool = False) -> bool:
    """Print one marker line; `once` keeps a per-layer event to one line.

    Returns whether the line was printed, so a caller that also counts events
    does not have to duplicate the condition.
    """
    if not enabled(group):
        return False
    if once:
        key = (group, name, json.dumps(payload, sort_keys=True, default=str))
        if key in _seen:
            return False
        _seen.add(key)
    suffix = "" if not payload else " " + json.dumps(payload, sort_keys=True, default=str)
    print(f"{name}{suffix}", flush=True)
    return True


def reset() -> None:
    """Forget the once-only keys; tests and a re-initialised process use it."""
    _seen.clear()

"""ProbeEP runtime helpers independent of the installed DeepEP package."""

import json as _json
import os as _os

# The scheduler processes do not inherit the launcher's environment: measured on
# this deployment, /proc/<scheduler>/environ is missing 74 of the PROBEEP_*
# names the launcher carries, including every one that decides which normal FP8
# path a layer takes.  `PROBEEP_NORMAL_ADMISSION_PROFILE` is the sharpest case -
# without it the prefill constructs HighThroughputExpertRuntime, which has no
# planner and no cross-server plane at all, so a cell labelled cross-server
# measures the official path (addendum 164).  The operator therefore writes the
# launch switches to this file and the runtime applies them here, before any
# submodule reads the environment.
RUNTIME_ENV_SWITCH = _os.environ.get("MT_DEEPEP_SESSION_DIR", "")


def apply_runtime_env_switch(path=RUNTIME_ENV_SWITCH):
    """Overlay the launch switches that the scheduler environment lost.

    Returns the names it applied so a caller can log them.  A missing or
    malformed file is not an error: a host that never uses the overlay keeps
    running from its environment alone.
    """
    if not path:
        return ()
    if path == RUNTIME_ENV_SWITCH:
        path = _os.path.join(path, "runtime_env.json")
    try:
        with open(path) as handle:
            overlay = _json.load(handle)
    except (OSError, ValueError):
        return ()
    if not isinstance(overlay, dict):
        return ()
    applied = []
    for name, value in overlay.items():
        name = str(name)
        if not name.startswith("PROBEEP_"):
            continue
        _os.environ[name] = str(value)
        applied.append(name)
    return tuple(sorted(applied))


APPLIED_RUNTIME_ENV = apply_runtime_env_switch()

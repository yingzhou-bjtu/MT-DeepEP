"""CPU-host shim for the MATE device package.

`probeep_runtime.musa_experts` imports `mate.deep_gemm` at module scope, and MATE
only exists inside the S5000 container.  On an analysis host that makes every
test that touches the runtime fail at collection, which reads like a code defect
and hides the real device-only boundary.  The tests here never call a GEMM, so a
namespace stub keeps the host slice runnable; nothing about a device run changes.
"""
from __future__ import annotations

import importlib.util
import sys
import types

try:  # pragma: no cover - the container path
    import mate as _mate
except ModuleNotFoundError as error:
    if error.name != "mate":
        raise
    _mate = types.ModuleType("mate")
    _mate.deep_gemm = types.ModuleType("mate.deep_gemm")
    sys.modules["mate"] = _mate
else:
    try:
        from mate import deep_gemm as _deep_gemm  # noqa: F401
    except ImportError:
        # The workspace's mate/ checkout can be a namespace package without
        # the installed backend. Never mask an actual package/import failure.
        if (_mate.__dict__.get("__file__") is not None or importlib.util.find_spec("mate.deep_gemm") is not None):
            raise
        _mate.deep_gemm = types.ModuleType("mate.deep_gemm")

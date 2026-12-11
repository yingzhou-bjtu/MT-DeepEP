"""Bounded, opt-in capture helpers for the MoE hot path.

Two independent diagnostic surfaces live here, both off unless an environment
variable asks for them, so an ordinary run pays one dictionary lookup per layer
and nothing else:

* ``LayerWallSampler`` - one JSONL record per MoE forward call with the wall
  time and the per-call delta of every stage counter.  The audit line only
  carries the running mean, which hides the tail: a p90 that is twice the mean
  is exactly the kind of shape a single number cannot show.
* ``PassProfiler`` - a torch profiler window over whole prefill passes.  It is
  bounded (selected steps, hard step limit), it exports one chrome trace plus a
  key-averages file per rank and step, and its numbers are **not** performance
  evidence: the profiler serialises and reorders kernels.
"""

import atexit
import json
import os
import pathlib
import time
from pathlib import Path

# A prefill pass of this model runs the MoE layers 1..N; the window opens at the
# first layer of a pass and closes when the next pass re-enters that layer.
PASS_FIRST_LAYER = 1


def parse_steps(text):
    """Parse ``PROBEEP_MOE_PROFILE_STEPS`` into a validated tuple of steps."""
    values = [chunk.strip() for chunk in str(text).split(",") if chunk.strip()]
    if not values:
        raise ValueError("profiler steps must not be empty")
    steps = []
    for value in values:
        if not value.isdigit():
            raise ValueError(f"profiler step must be a positive integer: {value!r}")
        step = int(value)
        if step < 1:
            raise ValueError("profiler steps are 1-based")
        steps.append(step)
    if tuple(steps) != tuple(sorted(set(steps))):
        raise ValueError("profiler steps must be unique and ascending")
    return tuple(steps)


def layer_wall_record(*, seq, mode, wall_ms, before, after):
    """Per-call record: wall time plus the delta of every cumulative stage."""
    record = {"seq": int(seq), "mode": mode, "wall_ms": round(float(wall_ms), 4)}
    for key in sorted(set(before) | set(after)):
        delta = float(after.get(key, 0.0)) - float(before.get(key, 0.0))
        # A stage that never ran during this call keeps a zero delta; rounding
        # after the subtraction keeps the record comparable to the audit line.
        record[key + "_ms"] = round(delta, 4)
    return record


# The scheduler processes of this deployment inherit a filtered environment, so a
# name that only exists in the launcher silently produced zero samples (addendum
# 163).  Both spellings are accepted; the caller does not have to know which
# process it is in.
SAMPLES_ENV = ("PROBEEP_LAYER_WALL_SAMPLES", "PROBEEP_NORMAL_LAYER_WALL_SAMPLES")
TIMING_ENV = ("PROBEEP_LAYER_WALL_TIMING", "PROBEEP_NORMAL_LAYER_WALL_TIMING")

# This deployment's schedulers do not inherit the launcher environment (28 of 95
# names arrived, and both diagnostic spellings were among the missing), so the
# switch also accepts a file dropped next to the tools: presence of the file is the
# opt-in, its content is the output path.  Resolved once, because reading a file per
# layer would be a measurement of the filesystem.
SAMPLES_CONFIG_ENV = "PROBEEP_LAYER_WALL_CONFIG"
SAMPLES_CONFIG_DEFAULT = os.devnull
_CONFIG_CACHE = []


def file_switch(env=None):
    """Read the switch file once per process.

    Plain text is a samples path (the first spelling); a JSON object can carry
    ``samples``, ``profile_steps`` and ``profile_dir``, so one file deploys both
    diagnostics even though the scheduler never sees the launcher environment.
    """
    env = os.environ if env is None else env
    if _CONFIG_CACHE:
        return _CONFIG_CACHE[0]
    path = env.get(SAMPLES_CONFIG_ENV) or SAMPLES_CONFIG_DEFAULT
    try:
        text = pathlib.Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        text = None
    config = {}
    if text:
        if text.startswith("{"):
            try:
                config = json.loads(text)
            except ValueError:
                config = {}
        else:
            config = {"samples": text}
    _CONFIG_CACHE.append(config)
    # One line per process: with a filtered environment and a file switch there
    # is no other way to tell "switch off" from "sampler never reached".
    print(f"SGLANG_NORMAL_LAYER_WALL_SWITCH path={path} "
          f"resolved={config or None}", flush=True)
    return config


def samples_path(env=None):
    env = os.environ if env is None else env
    for name in SAMPLES_ENV:
        value = env.get(name)
        if value:
            return value
    return file_switch(env).get("samples") or None


def wall_timing_requested(env=None):
    env = os.environ if env is None else env
    return any(env.get(name) == "1" for name in TIMING_ENV)


class LayerWallSampler:
    """Append-only per-layer samples, buffered so the write is off the layer."""

    FLUSH_EVERY = 256

    def __init__(self, path):
        if not path:
            raise ValueError("layer wall samples need a path")
        self.path = Path(path)
        self.buffer = []
        self.written = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Truncate once per run so a stale file can never be read as this run.
        with open(self.path, "w", encoding="utf-8"):
            pass
        atexit.register(self.close)

    def add(self, record):
        self.buffer.append(json.dumps(record, sort_keys=True))
        if len(self.buffer) >= self.FLUSH_EVERY:
            self.flush()

    def flush(self):
        if not self.buffer:
            return
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(self.buffer) + "\n")
        self.written += len(self.buffer)
        self.buffer = []

    def close(self):
        self.flush()

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        path = samples_path(env)
        return cls(path) if path else None


def _rank():
    try:
        import torch.distributed as dist
        return dist.get_rank() if dist.is_initialized() else 0
    except Exception:
        return 0


class PassProfiler:
    """One chrome trace plus key averages per selected prefill pass."""

    def __init__(self, steps, directory, *, max_steps=3, factory=None, emit=None, rank=None, clock=None):
        self.steps = tuple(steps)
        if not self.steps:
            raise ValueError("profiler needs at least one step")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("profiler step limit must be a positive integer")
        if max(self.steps) > max_steps:
            raise ValueError("selected step exceeds the profiler step limit")
        if not directory:
            raise ValueError("profiler needs an output directory")
        self.max_steps = max_steps
        self.directory = Path(directory)
        self.factory = factory
        self.emit = emit if emit is not None else (lambda row: print("SGLANG_MOE_PROFILE " + json.dumps(row), flush=True))
        self.rank = _rank() if rank is None else rank
        self.clock = time.time_ns if clock is None else clock
        self.step = 0
        self.pass_layers = []
        self.trace = None
        self.layers = []
        self.started_unix_ns = None
        self.done = False

    # -- pass boundary bookkeeping -------------------------------------------
    def observe(self, layer_id):
        """Advance the pass state for one MoE layer; start or stop the window.

        Returns True when this layer is inside a traced window.
        """
        if self.done:
            return False
        if self.trace is not None and layer_id in self.pass_layers:
            # The next pass re-entered a layer of this pass: the window ends
            # here, before this layer runs, so the trace covers exactly one
            # pass and no layer is charged to the wrong side.
            self.finish()
        if layer_id == PASS_FIRST_LAYER:
            self.step += 1
            self.pass_layers = []
            if self.step > self.max_steps:
                self.done = True
                return False
            if self.step in self.steps:
                self.start()
        if self.trace is None:
            return False
        self.pass_layers.append(layer_id)
        self.layers.append({"layer": layer_id})
        return True

    def start(self):
        profiler = self.factory()
        profiler.__enter__()
        self.trace = profiler
        self.layers = []
        self.started_unix_ns = self.clock()

    def finish(self):
        trace, self.trace = self.trace, None
        if trace is None:
            return None
        trace.__exit__(None, None, None)
        step = self.step
        self.directory.mkdir(parents=True, exist_ok=True)
        trace_path = self.directory / f"rank{self.rank}-step{step}.json"
        if trace_path.exists():
            raise FileExistsError(trace_path)
        trace.export_chrome_trace(str(trace_path))
        keyavg_path = self.directory / f"rank{self.rank}-step{step}-keyavg.json"
        rows = key_average_rows(trace)
        keyavg_path.write_text(json.dumps({
            "rank": self.rank,
            "step": step,
            "layers": [row["layer"] for row in self.layers],
            "rows": rows,
        },
                                          indent=2),
                               encoding="utf-8")
        self.emit({
            "scope": "profiler_window_is_not_performance_evidence",
            "rank": self.rank,
            "step": step,
            "layers": len(self.layers),
            "trace": str(trace_path),
            "keyavg": str(keyavg_path),
            "start_unix_ns": self.started_unix_ns,
            "end_unix_ns": self.clock(),
        })
        return trace_path

    def wrap(self, original):

        def call(layer, *args, **kwargs):
            layer_id = getattr(layer, "layer_id", None)
            if not isinstance(layer_id, int):
                return original(layer, *args, **kwargs)
            if not self.observe(layer_id):
                return original(layer, *args, **kwargs)
            return original(layer, *args, **kwargs)

        return call


def key_average_rows(profiler):
    """Self time per kernel/op, sorted by device self time.

    ``key_averages()`` is read after the window closed; the readback cannot
    become a timing percentage because nothing in the window waits for it.
    """
    rows = []
    for row in profiler.key_averages():
        record = {
            "key": row.key,
            "count": int(row.count),
            "self_cpu_ms": round(row.self_cpu_time_total / 1000.0, 4),
        }
        device = getattr(row, "self_device_time_total", None)
        if device is not None:
            record["self_device_ms"] = round(device / 1000.0, 4)
        total = getattr(row, "device_time_total", None)
        if total is not None:
            record["device_ms"] = round(total / 1000.0, 4)
        rows.append(record)
    rows.sort(key=lambda item: (-item.get("self_device_ms", 0.0), -item["self_cpu_ms"]))
    return rows


_ARM_PROFILE_DONE = set()


def arm_profile_once(path, key, body):
    """Profile exactly one layer forward per arm on this process.

    The pass profiler covers a whole pass on every rank and, on this stack, wrote
    one artefact out of sixteen ranks and nothing at all for the ProbeEP arm
    (addendum 21).  One call, one rank, one trace per arm is small enough to
    work: the trace is exported where the operator can read it, and the ten
    hottest rows are printed so a failed export still leaves the answer.
    """
    if os.environ.get("PROBEEP_MOE_PROFILE_ONCE", "0") != "1":
        return body()
    if key in _ARM_PROFILE_DONE:
        return body()
    try:
        from torch.profiler import profile, ProfilerActivity
    except Exception:  # noqa: BLE001 - diagnostics must never fail a layer
        return body()
    _ARM_PROFILE_DONE.add(key)
    activities = [ProfilerActivity.CPU]
    private = getattr(ProfilerActivity, "PrivateUse1", None)
    if private is not None:
        activities.append(private)
    try:
        with profile(activities=activities) as prof:
            out = body()
    except Exception:  # noqa: BLE001
        return body()
    rows = []
    try:
        for row in prof.key_averages():
            rows.append({
                "key": row.key,
                "count": row.count,
                "self_cpu_ms": round(row.self_cpu_time_total / 1000.0, 4),
                "self_device_ms": round((getattr(row, "self_device_time_total", 0) or 0) / 1000.0, 4)
            })
        rows.sort(key=lambda item: (-item["self_device_ms"], -item["self_cpu_ms"]))
        pathlib.Path(str(path) + ".keyavg.json").write_text(json.dumps({"key": key, "rows": rows}, indent=1), encoding="utf-8")
        prof.export_chrome_trace(str(path))
    except Exception as exc:  # noqa: BLE001
        print("SGLANG_ARM_PROFILE_EXPORT_ERROR " + f"{type(exc).__name__}: {exc}", flush=True)
    total = sum(item["self_device_ms"] for item in rows)
    print("SGLANG_ARM_PROFILE " + json.dumps(
        dict(key=key,
             rows=len(rows),
             total_self_device_ms=round(total, 2),
             top=[(item["key"][:48], item["self_device_ms"], item["count"]) for item in rows[:10]])),
          flush=True)
    return out


def install_pass_profiler(forward_impl, env=None):
    """Wrap a ``DeepEPMoE.forward_impl`` with the pass profiler when asked."""
    env = os.environ if env is None else env
    file_config = file_switch(env)
    steps_text = env.get("PROBEEP_MOE_PROFILE_STEPS") or file_config.get("profile_steps")
    if not steps_text:
        return forward_impl
    steps = parse_steps(steps_text)
    max_steps = int(env.get("PROBEEP_MOE_PROFILE_MAX_STEPS", "0") or 0)
    if max_steps <= 0:
        max_steps = max(steps)
    directory = (env.get("PROBEEP_MOE_PROFILE_DIR") or file_config.get("profile_dir"))
    if not directory:
        raise ValueError("PROBEEP_MOE_PROFILE_DIR is required with steps")
    profiler = PassProfiler(steps, directory, max_steps=max_steps, factory=(lambda: _torch_profiler()))
    return profiler.wrap(forward_impl)


def _torch_profiler():
    from torch.profiler import profile, ProfilerActivity
    activities = [ProfilerActivity.CPU]
    private = getattr(ProfilerActivity, "PrivateUse1", None)
    if private is not None:
        activities.append(private)
    return profile(activities=activities)


def install_gather_audit(env=None):
    """Count every ``all_gather_into_tensor`` by call site, per process.

    Which of the per-layer gathers costs the 0.63 ms latency is a source fact, not
    a guess: one run with the switch file's ``gather_audit`` set prints the call
    sites and their counts (addendum 165).
    """
    env = os.environ if env is None else env
    path_enabled = env.get("PROBEEP_NORMAL_PATH_TRACE") == "1"
    enabled = (env.get("PROBEEP_NORMAL_GATHER_AUDIT") == "1" or file_switch(env).get("gather_audit") in ("1", 1, True))
    if not enabled and not path_enabled:
        return False
    import atexit
    import sys as _sys

    import torch.distributed as dist

    if path_enabled:
        import torch
        from . import official_path_trace
        names = official_path_trace.DISTRIBUTED_AUDIT_APIS
        installed = []

        def observe(original, name):
            from functools import wraps

            @wraps(original)
            def submitted(*args, **kwargs):
                frame = _sys._getframe(1)
                while frame is not None and frame.f_code.co_filename == __file__:
                    frame = frame.f_back
                site = ("%s:%d:%s" %
                        (os.path.basename(frame.f_code.co_filename), frame.f_lineno, frame.f_code.co_name) if frame is not None else None)
                del frame
                operand = args[0] if args else next(
                    (kwargs[key] for key in ("tensor", "output_tensor", "output", "input") if key in kwargs), None)
                operand_device = str(operand.device) if isinstance(operand, torch.Tensor) else None
                official_path_trace.distributed_submitted(name, site, operand_device)
                return original(*args, **kwargs)

            submitted._probeep_execution_audit = True
            return submitted

        for name in names:
            original = getattr(dist, name, None)
            if original is None:
                continue
            if not getattr(original, "_probeep_execution_audit", False):
                setattr(dist, name, observe(original, name))
            installed.append(name)
        official_path_trace.register_distributed_coverage(installed)
    if not enabled:
        return True
    original = dist.all_gather_into_tensor
    if getattr(original, "_probeep_gather_audit_installed", False):
        return True
    counts = {}

    seen = [0]

    def audited(output, input, *args, **kwargs):
        frame = _sys._getframe(1)
        key = "%s:%d" % (os.path.basename(frame.f_code.co_filename), frame.f_lineno)
        counts[key] = counts.get(key, 0) + 1
        seen[0] += 1
        if seen[0] % 512 == 0:
            report()
        return original(output, input, *args, **kwargs)

    audited._probeep_gather_audit_installed = True
    audited._probeep_execution_audit = getattr(original, "_probeep_execution_audit", False)
    dist.all_gather_into_tensor = audited

    def report():
        # A long-running scheduler never reaches atexit, so the counts are also
        # written every 512 gathers.
        payload = dict(rank=_rank(), counts=dict(counts))
        print("SGLANG_NORMAL_GATHER_AUDIT " + json.dumps(payload), flush=True)
        try:
            if directory := os.environ.get("PROBEEP_GATHER_AUDIT_DIR"):
                (pathlib.Path(directory) / ("gather_audit_rank%d.json" % payload["rank"])).write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    atexit.register(report)
    return True

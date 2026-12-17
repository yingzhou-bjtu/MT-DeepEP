"""Tests for the opt-in diagnostic capture helpers (addendum 163).

The two surfaces under test are the only places this campaign measures a whole
prefill pass, so the bookkeeping - which pass is traced, what a sample contains,
that nothing runs unless asked - is pinned here rather than in a run.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from diagnostic_capture import (  # noqa: E402
    LayerWallSampler, PassProfiler, install_pass_profiler, key_average_rows, layer_wall_record, parse_steps,
)


class FakeRow:

    def __init__(self, key, count, self_cpu_us, self_device_us=None, device_us=None):
        self.key = key
        self.count = count
        self.self_cpu_time_total = self_cpu_us
        if self_device_us is not None:
            self.self_device_time_total = self_device_us
        if device_us is not None:
            self.device_time_total = device_us


class FakeProfiler:
    """Stands in for torch.profiler.profile in the bookkeeping tests."""

    def __init__(self, log):
        self.log = log
        self.rows = [FakeRow("kernel_a", 3, 120.0, 900.0, 1200.0), FakeRow("kernel_b", 1, 10.0, 4000.0, 4000.0)]

    def __enter__(self):
        self.log.append("enter")
        return self

    def __exit__(self, *exc):
        self.log.append("exit")

    def export_chrome_trace(self, path):
        self.log.append(("trace", path))
        Path(path).write_text("{}", encoding="utf-8")

    def key_averages(self):
        return self.rows


class FakeLayer:

    def __init__(self, layer_id):
        self.layer_id = layer_id


def run_pass(profiler, layers):
    """Feed one prefill pass of MoE layers through the wrapper."""
    for layer_id in layers:
        profiler.observe(layer_id)


def test_parse_steps_accepts_a_bounded_window_and_rejects_nonsense():
    assert parse_steps("2") == (2, )
    assert parse_steps("2,3") == (2, 3)
    assert parse_steps(" 1 , 4 ") == (1, 4)
    for bad in ("", " ", "0", "-1", "a", "3,2", "2,2"):
        with pytest.raises(ValueError):
            parse_steps(bad)


def test_a_layer_sample_is_the_delta_of_every_cumulative_stage():
    before = {"gate": 1.5, "planner": 4.0, "dispatch": 100.0}
    after = {"gate": 1.7, "planner": 4.4, "dispatch": 103.25, "input_stage": 0.5}
    record = layer_wall_record(seq=7, mode="official_normal_counts_gate", wall_ms=3.0, before=before, after=after)
    assert record["seq"] == 7
    assert record["mode"] == "official_normal_counts_gate"
    assert record["wall_ms"] == 3.0
    assert record["gate_ms"] == 0.2
    assert record["planner_ms"] == 0.4
    assert record["dispatch_ms"] == 3.25
    # A stage first seen during this call is reported, not dropped.
    assert record["input_stage_ms"] == 0.5


def test_the_sampler_truncates_once_and_flushes_every_record(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text("stale\n", encoding="utf-8")
    sampler = LayerWallSampler(path)
    sampler.add({"seq": 1, "wall_ms": 1.0})
    sampler.close()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ['{"seq": 1, "wall_ms": 1.0}']
    sampler.close()  # idempotent
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_the_sampler_is_off_unless_the_environment_asks(tmp_path):
    assert LayerWallSampler.from_env({}) is None
    sampler = LayerWallSampler.from_env({"PROBEEP_LAYER_WALL_SAMPLES": str(tmp_path / "x.jsonl")})
    assert sampler is not None
    sampler.close()


def test_one_pass_window_exports_exactly_that_pass(tmp_path):
    log = []
    profiler = PassProfiler((2, ), tmp_path, max_steps=2, factory=lambda: FakeProfiler(log), emit=log.append, rank=3, clock=lambda: 1)
    run_pass(profiler, [1, 2, 3])  # pass 1: warm-up, not traced
    assert log == []
    run_pass(profiler, [1, 2, 3])  # pass 2: traced until pass 3 re-enters 1
    assert profiler.trace is not None
    run_pass(profiler, [1])  # pass 3 begins: close the window first
    assert log.count("enter") == 1
    assert log.count("exit") == 1
    trace = tmp_path / "rank3-step2.json"
    keyavg = tmp_path / "rank3-step2-keyavg.json"
    assert trace.exists() and keyavg.exists()
    payload = json.loads(keyavg.read_text(encoding="utf-8"))
    assert payload["rank"] == 3 and payload["step"] == 2
    assert payload["layers"] == [1, 2, 3]
    # Sorted by device self time: kernel_b (4.0 ms) before kernel_a (0.9 ms).
    assert [row["key"] for row in payload["rows"]] == ["kernel_b", "kernel_a"]
    assert payload["rows"][0]["self_device_ms"] == 4.0
    emitted = [row for row in log if isinstance(row, dict)]
    assert emitted and emitted[0]["scope"] == ("profiler_window_is_not_performance_evidence")


def test_the_window_is_never_left_open_and_never_traced_twice(tmp_path):
    log = []
    profiler = PassProfiler((1, ), tmp_path, max_steps=2, factory=lambda: FakeProfiler(log), emit=log.append, rank=0, clock=lambda: 1)
    run_pass(profiler, [1, 2])
    assert profiler.trace is not None
    run_pass(profiler, [1, 2])  # closes pass 1 and then traces pass 2? only step 1
    assert log.count("enter") == 1
    run_pass(profiler, [1, 2])
    run_pass(profiler, [1, 2])
    assert log.count("enter") == 1
    assert profiler.done is True


def test_key_averages_tolerate_a_profiler_without_device_counters():
    rows = key_average_rows(FakeProfiler([]))
    assert rows[0]["key"] == "kernel_b"
    bare = type("Bare", (), {"key_averages": lambda self: [FakeRow("host_only", 2, 500.0)]})()
    only_cpu = key_average_rows(bare)
    assert only_cpu == [{"key": "host_only", "count": 2, "self_cpu_ms": 0.5}]


def test_the_profiler_is_inert_without_its_environment():

    def original(layer, *args, **kwargs):
        return "ran"

    assert install_pass_profiler(original, env={}) is original
    with pytest.raises(ValueError):
        install_pass_profiler(original, env={"PROBEEP_MOE_PROFILE_STEPS": "2"})
    with pytest.raises(ValueError):
        install_pass_profiler(original,
                              env={
                                  "PROBEEP_MOE_PROFILE_STEPS": "2",
                                  "PROBEEP_MOE_PROFILE_DIR": "profiler-output",
                                  "PROBEEP_MOE_PROFILE_MAX_STEPS": "1"
                              })


def test_a_whose_forward_is_wrapped_only_counts_real_layers():
    """The wrapper must pass through calls without a layer id (warm-up paths)."""
    log = []

    def factory():
        return PassProfiler((1, ), Path("."), max_steps=1, factory=lambda: FakeProfiler(log), emit=log.append, rank=0, clock=lambda: 1)

    profiler = factory()

    def original(layer, *args, **kwargs):
        return getattr(layer, "layer_id", None), args

    wrapped = profiler.wrap(original)
    assert wrapped(FakeLayer(1)) == (1, ())
    assert wrapped(object()) == (None, ())


def test_a_sample_carries_the_rank_so_one_file_can_hold_eight_of_them(tmp_path):
    """.79 holds ranks 0-7 and writes one file; without the rank the samples of
    eight ranks would be indistinguishable after collection."""
    source = (Path(__file__).with_name("musa_experts.py")).read_text()
    block = source[source.index("if sampled is not None:"):]
    block = block[:block.index("sampled.add(record)")]
    assert 'record["rank"] = getattr(self, "rank", -1)' in block


def test_both_environment_spellings_enable_the_sampler(tmp_path):
    """The scheduler processes inherit a filtered environment, so a name that
    only exists in the launcher produced zero samples (addendum 163): either
    spelling must work, and neither may enable anything by itself."""
    from diagnostic_capture import samples_path, wall_timing_requested

    assert samples_path({}) is None
    assert samples_path({"PROBEEP_NORMAL_LAYER_WALL_SAMPLES": "/a"}) == "/a"
    assert samples_path({"PROBEEP_LAYER_WALL_SAMPLES": "/b"}) == "/b"
    assert wall_timing_requested({}) is False
    assert wall_timing_requested({"PROBEEP_NORMAL_LAYER_WALL_TIMING": "1"}) is True
    assert wall_timing_requested({"PROBEEP_LAYER_WALL_TIMING": "0"}) is False
    sampler = LayerWallSampler.from_env({"PROBEEP_NORMAL_LAYER_WALL_SAMPLES": str(tmp_path / "n.jsonl")})
    assert sampler is not None
    sampler.close()


def test_a_file_can_be_the_switch_when_the_scheduler_cannot_see_the_env(tmp_path):
    """28 of 95 launcher names reach a scheduler, so a file next to the tools is
    the only switch that survives this deployment; it is inert without the file."""
    import diagnostic_capture as dc

    dc._CONFIG_CACHE.clear()
    config = tmp_path / "layer_wall_samples.txt"
    out = tmp_path / "samples.jsonl"
    assert dc.samples_path({"PROBEEP_LAYER_WALL_CONFIG": str(tmp_path / "absent")}) is None
    config.write_text(str(out) + "\n", encoding="utf-8")
    dc._CONFIG_CACHE.clear()
    assert dc.samples_path({"PROBEEP_LAYER_WALL_CONFIG": str(config)}) == str(out)
    # The environment wins over the file, and the resolved value is cached so the
    # hot path never touches the filesystem twice.
    dc._CONFIG_CACHE.clear()
    assert dc.samples_path({"PROBEEP_LAYER_WALL_CONFIG": str(config), "PROBEEP_LAYER_WALL_SAMPLES": "/env"}) == "/env"
    dc._CONFIG_CACHE.clear()
    config.write_text("", encoding="utf-8")
    assert dc.samples_path({"PROBEEP_LAYER_WALL_CONFIG": str(config)}) is None


def test_one_switch_file_can_deploy_the_profiler_too(tmp_path):
    """The scheduler sees neither diagnostic variable, so the same file has to
    carry the profiler window as well as the sample path."""
    import json as _json

    import diagnostic_capture as dc

    config = tmp_path / "switch.txt"
    out = tmp_path / "samples.jsonl"
    config.write_text(_json.dumps({"samples": str(out), "profile_steps": "2", "profile_dir": str(tmp_path / "trace")}), encoding="utf-8")
    dc._CONFIG_CACHE.clear()
    env = {"PROBEEP_LAYER_WALL_CONFIG": str(config)}
    assert dc.samples_path(env) == str(out)
    body = lambda layer: "ok"  # noqa: E731 - identity check below
    wrapped = dc.install_pass_profiler(body, env)
    assert wrapped is not body

    dc._CONFIG_CACHE.clear()
    config.write_text(str(out), encoding="utf-8")
    assert dc.samples_path({"PROBEEP_LAYER_WALL_CONFIG": str(config)}) == str(out)


def test_the_profiler_payload_is_json_serialisable(tmp_path):
    """The default rank used to be stored as the resolver function itself, so the
    first closed window crashed a serving scheduler on json.dumps (addendum 163).
    Every field the profiler writes has to survive the encoder."""
    import json as _json

    import diagnostic_capture as dc

    profiler = dc.PassProfiler([1], tmp_path, max_steps=1)
    assert isinstance(profiler.rank, int)
    payload = {"rank": profiler.rank, "step": 1, "layers": [1, 2], "rows": [{"key": "k", "count": 1, "self_cpu_ms": 0.5}]}
    assert _json.loads(_json.dumps(payload))["rank"] == profiler.rank


def test_the_gather_audit_is_inert_without_the_switch(tmp_path):
    """Counting call sites installs a wrapper on torch.distributed, so it must
    stay off unless the switch asks for it."""
    import diagnostic_capture as dc

    dc._CONFIG_CACHE.clear()
    assert dc.install_gather_audit({"PROBEEP_LAYER_WALL_CONFIG": str(tmp_path / "absent")}) is False
    dc._CONFIG_CACHE.clear()
    config = tmp_path / "switch.txt"
    config.write_text('{"gather_audit": "1"}', encoding="utf-8")
    assert dc.install_gather_audit({"PROBEEP_LAYER_WALL_CONFIG": str(config)}) is True
    import torch.distributed as dist
    assert dist.all_gather_into_tensor.__name__ == "audited"

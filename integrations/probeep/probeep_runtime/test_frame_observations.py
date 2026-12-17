"""CPU contracts for control pricing and homogeneous qualified copy noise."""
import math

import pytest

from probeep_runtime.expert_migration import FittedNoiseGate
from probeep_runtime.frame_observations import QualifiedFrameCosts

FLOOR = 0.4880269986154805
CONTEXT = ("normal", "fp8", 16, 453, "cross", "warm")


def test_zero_copy_control_windows_price_control_without_inventing_copy_noise():
    costs = QualifiedFrameCosts()
    for duration in [0.2, 16.0] * 4:
        assert costs.observe_control(CONTEXT, duration)
        assert not costs.observe_copy(CONTEXT, 0, duration)
    assert costs.floor_ms(CONTEXT, FLOOR) == FLOOR
    assert costs.control_ms(CONTEXT, FLOOR) == 8.1
    assert costs.control_ms(CONTEXT, FLOOR, repetitions=4) == 32.4
    report = costs.report()
    assert report["accepted_control"] == 8 and report["accepted_copy"] == 0
    assert report["rejected_copy"] == {"invalid_copied_bytes": 8}
    assert report["contexts"][0]["copies"] == []


def test_homogeneous_copy_jitter_reuses_the_original_noise_formula():
    costs, original = QualifiedFrameCosts(), FittedNoiseGate()
    for duration in [1.0, 6.0] * 4:
        assert costs.observe_copy(CONTEXT, 25171968, duration)
        original.record_frame(duration)
    assert costs.floor_ms(CONTEXT, FLOOR) == original.floor_ms(fallback=FLOOR) == 5.0
    assert costs.control_ms(CONTEXT, FLOOR, repetitions=4) == FLOOR
    assert costs.report()["contexts"][0]["copies"][0]["exact_class"] == (CONTEXT, 25171968)


def test_deterministic_copy_sizes_and_contexts_never_pool_into_noise():
    costs = QualifiedFrameCosts()
    other = ("normal", "fp8", 16, 227, "intra", "cold")
    for _ in range(8):
        assert costs.observe_copy(CONTEXT, 100, 0.2)
        assert costs.observe_copy(CONTEXT, 200, 16.0)
        assert costs.observe_copy(other, 100, 30.0)
    assert costs.floor_ms(CONTEXT, FLOOR) == costs.floor_ms(other, FLOOR) == FLOOR
    report = costs.report()
    assert len(report["contexts"]) == 2
    assert [entry["samples"] for entry in report["contexts"][0]["copies"]] == [8, 8]


def test_only_ready_copy_bins_contribute_and_the_original_floor_is_a_lower_bound():
    costs = QualifiedFrameCosts()
    for duration in [1.0, 6.0] * 4:
        costs.observe_copy(CONTEXT, 100, duration)
    for duration in [1.0, 100.0] * 3:
        costs.observe_copy(CONTEXT, 200, duration)
    assert costs.floor_ms(CONTEXT, FLOOR) == 5.0
    assert costs.floor_ms(CONTEXT, 10.0) == 10.0
    costs.observe_copy(CONTEXT, 200, 1.0)
    assert costs.floor_ms(CONTEXT, FLOOR) == 5.0
    costs.observe_copy(CONTEXT, 200, 100.0)
    assert costs.floor_ms(CONTEXT, FLOOR) == 99.0


def test_control_fallback_is_unchanged_until_ready_then_charges_each_repetition():
    costs = QualifiedFrameCosts(min_samples=4)
    for _ in range(3):
        costs.observe_control(CONTEXT, 0.2)
    assert costs.control_ms(CONTEXT, FLOOR, repetitions=4) == FLOOR
    costs.observe_control(CONTEXT, 0.2)
    assert costs.control_ms(CONTEXT, FLOOR) == FLOOR
    assert costs.control_ms(CONTEXT, FLOOR, repetitions=4) == 0.8
    assert costs.control_ms(CONTEXT, 2.0, repetitions=4) == 2.0
    assert costs.floor_ms(CONTEXT, FLOOR) == FLOOR


@pytest.mark.parametrize("duration", [None, False, True, "1.0", -1, 0, math.nan, math.inf, -math.inf])
def test_invalid_elapsed_observations_are_rejected_and_do_not_create_state(duration):
    costs = QualifiedFrameCosts()
    assert not costs.observe_control(CONTEXT, duration)
    assert not costs.observe_copy(CONTEXT, 100, duration)
    assert costs.report()["contexts"] == []
    assert costs.report()["rejected_control"] == {"invalid_elapsed_ms": 1}
    assert costs.report()["rejected_copy"] == {"invalid_elapsed_ms": 1}


@pytest.mark.parametrize("size", [None, False, True, 0, -1, 100.0, "100"])
def test_copy_size_requires_known_positive_integer_bytes(size):
    costs = QualifiedFrameCosts()
    assert not costs.observe_copy(CONTEXT, size, 1.0)
    assert costs.floor_ms(CONTEXT, FLOOR) == FLOOR
    assert costs.report()["rejected_copy"] == {"invalid_copied_bytes": 1}


@pytest.mark.parametrize("context,reason", [(None, "unknown_context"), ([], "unhashable_context")])
def test_unknown_or_mutable_context_does_not_enter_an_observation_class(context, reason):
    costs = QualifiedFrameCosts()
    assert not costs.observe_control(context, 1.0)
    assert not costs.observe_copy(context, 100, 1.0)
    assert costs.control_ms(context, FLOOR) == costs.floor_ms(context, FLOOR) == FLOOR
    assert costs.report()["contexts"] == []
    assert costs.report()["rejected_control"] == costs.report()["rejected_copy"] == {reason: 1}


def test_context_lru_retains_valid_history_across_switches_until_budget_eviction():
    costs = QualifiedFrameCosts(min_samples=2, max_contexts=2)
    for context, value in (("a", 1.0), ("a", 3.0), ("b", 10.0), ("b", 10.0)):
        costs.observe_copy(context, 100, value)
    assert costs.floor_ms("a", FLOOR) == 2.0
    costs.observe_control("c", 1.0)  # Querying a touched it; b is now the LRU.
    assert [entry["context"] for entry in costs.report()["contexts"]] == ["a", "c"]
    assert costs.floor_ms("a", FLOOR) == 2.0
    assert costs.floor_ms("b", FLOOR) == FLOOR
    assert costs.report()["context_evictions"] == 1


def test_copy_size_lru_and_sample_windows_are_bounded_without_clearing_other_bins():
    costs = QualifiedFrameCosts(window=4, min_samples=2, max_copy_sizes=2)
    for size, value in ((100, 1.0), (100, 3.0), (200, 5.0), (200, 5.0), (100, 1.0), (300, 9.0)):
        costs.observe_copy(CONTEXT, size, value)
    entry = costs.report()["contexts"][0]
    assert [item["copied_bytes"] for item in entry["copies"]] == [100, 300]
    assert costs.report()["copy_size_evictions"] == 1
    for _ in range(20):
        costs.observe_copy(CONTEXT, 100, 1.0)
        costs.observe_control(CONTEXT, 2.0)
    entry = costs.report()["contexts"][0]
    assert entry["control"]["retained_samples"] == 4
    assert entry["control"]["observations"] == 20
    assert next(item for item in entry["copies"] if item["copied_bytes"] == 100)["samples"] == 4
    assert costs.floor_ms(CONTEXT, FLOOR) == FLOOR


def test_reports_and_invalid_records_do_not_refresh_or_evict_valid_history():
    costs = QualifiedFrameCosts(min_samples=2, max_contexts=2)
    for context in ("a", "b"):
        costs.observe_copy(context, 100, 1.0)
        costs.observe_copy(context, 100, 3.0)
    before = costs.report()
    assert costs.report() == before
    assert not costs.observe_copy("a", 0, 10.0)
    assert not costs.observe_control("a", math.nan)
    costs.observe_control("c", 1.0)
    assert [entry["context"] for entry in costs.report()["contexts"]] == ["b", "c"]
    assert costs.floor_ms("b", FLOOR) == 2.0
    assert costs.floor_ms("a", FLOOR) == FLOOR


def test_long_observation_stream_respects_all_retained_state_budgets():
    costs = QualifiedFrameCosts(window=4, min_samples=2, max_contexts=3, max_copy_sizes=2)
    for context in range(100):
        for size in range(1, 13):
            for _ in range(20):
                costs.observe_copy(context, size, 1.0)
                costs.observe_control(context, 2.0)
    report = costs.report()
    assert len(report["contexts"]) == 3
    assert report["context_evictions"] == 97
    assert report["copy_size_evictions"] == 1000
    assert report["accepted_copy"] == report["accepted_control"] == 24000
    for entry in report["contexts"]:
        assert entry["control"]["retained_samples"] == 4
        assert len(entry["copies"]) == 2
        assert all(copy["samples"] == 4 for copy in entry["copies"])


@pytest.mark.parametrize("kwargs", [
    dict(window=1),
    dict(window=True),
    dict(min_samples=1),
    dict(window=4, min_samples=5),
    dict(max_contexts=0),
    dict(max_copy_sizes=0),
    dict(max_contexts=1.0),
    dict(max_copy_sizes=True)
])
def test_invalid_resource_limits_fail_at_construction(kwargs):
    with pytest.raises(ValueError):
        QualifiedFrameCosts(**kwargs)


@pytest.mark.parametrize("fallback", [None, True, "0.488", -1, math.nan, math.inf])
def test_invalid_fallback_cannot_silently_change_an_admission_threshold(fallback):
    costs = QualifiedFrameCosts()
    with pytest.raises(ValueError):
        costs.control_ms(CONTEXT, fallback)
    with pytest.raises(ValueError):
        costs.floor_ms(CONTEXT, fallback)


@pytest.mark.parametrize("repetitions", [0, -1, True, 1.0, None])
def test_control_repetitions_require_an_explicit_positive_integer(repetitions):
    with pytest.raises(ValueError):
        QualifiedFrameCosts().control_ms(CONTEXT, FLOOR, repetitions=repetitions)

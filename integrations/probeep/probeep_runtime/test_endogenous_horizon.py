"""The reuse horizon must be observed, not assumed.

A plan is priced as `relief_per_batch x horizon x ms_per_route` against a fixed
copy cost.  `horizon` used to be a constant 32, which made a plan that moved 13
experts per layer look profitable on a workload that batches eight requests into
about two prefill calls; measured, it cost 5.7 s of a 9.9 s cell.  These tests
pin the replacement: one batch by default, and a horizon that can only grow from
reuse the runtime actually saw.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from probeep_runtime import admission_policy, hot_gate_endogenous  # noqa: E402

# The live 2p1d surface, copied from normal_admission_profile_world16.json.
WORLD16 = dict(
    ms_per_route=0.00021709311598291,
    transfer_ms=1.018766,
    control_ms=0.7569111133655557,
    route_ms=8.8964859e-06,
    min_gain_ms=0.0,
)


def skew_histogram(routes: int, *, hot_experts: int = 16) -> torch.Tensor:
    histogram = torch.zeros(256, dtype=torch.int32)
    histogram[:hot_experts] = max(1, routes // hot_experts)
    return histogram


def test_the_default_horizon_is_one_batch() -> None:
    assert hot_gate_endogenous.DEFAULT_HORIZON == 1.0
    assert admission_policy.DEFAULT_HORIZON == 1


def test_reuse_horizon_needs_observed_reuse() -> None:
    assert hot_gate_endogenous.reuse_horizon(0, 0) == 1
    assert hot_gate_endogenous.reuse_horizon(0, 8) == 1
    # Two plans reused 24 times between them: twelve batches each.
    assert hot_gate_endogenous.reuse_horizon(24, 2) == 12
    # The ceiling exists for genuinely resident plans, not for the default.
    assert hot_gate_endogenous.reuse_horizon(2000, 2) == 32


def test_one_batch_of_reuse_does_not_pay_for_a_copy() -> None:
    costs = admission_policy.Costs.from_surface(WORLD16)
    assert costs.horizon == 1
    assert costs.break_even_routes > 8000
    # 2048 routes of relief is a full 2850-token burst on this configuration,
    # and it still cannot pay a copy that is reused for one batch only.
    measured = admission_policy.measure(skew_histogram(2048), world=16, home=16, alignment=256, replica_slots=17)
    decision = admission_policy.decide(measured, costs=costs)
    assert not bool(decision.admit)


def test_the_old_horizon_would_have_admitted_the_same_batch() -> None:
    # This is the regression, stated as arithmetic: the same batch, same surface,
    # priced over 32 assumed reuses.  If this ever stops admitting, the gate has
    # changed more than the horizon and the comparison above no longer holds.
    assumed = dict(WORLD16, horizon=32)
    costs = admission_policy.Costs.from_surface(assumed)
    assert costs.horizon == 32
    measured = admission_policy.measure(skew_histogram(9000), world=16, home=16, alignment=256, replica_slots=17)
    assert bool(admission_policy.decide(measured, costs=costs).admit)


# The gate must price the link the cache can actually use.  The replica cache
# imports banks from same-node peers only, so an inter-node transfer term
# over-prices every move that can happen.  On the live 2p1d surface that is
# 1.019 ms charged against 0.657 ms spent.
def test_the_gate_prices_the_link_the_cache_can_use() -> None:
    inter_only = admission_policy.Costs.from_surface(WORLD16)
    same_node = admission_policy.Costs.from_surface(dict(WORLD16, transfer_ms_local=0.65654))
    assert inter_only.link_transfer_ms == 1.018766
    assert same_node.link_transfer_ms == 0.65654
    assert same_node.fixed_ms < inter_only.fixed_ms
    assert same_node.break_even_routes < inter_only.break_even_routes
    # 1.4135 ms against 1.7757 ms on this surface.
    assert abs(same_node.fixed_ms - 1.4134600098514558) < 1e-9
    assert abs(same_node.break_even_routes - 6510.8) < 1.0


def test_an_unusable_local_term_falls_back_to_the_inter_price() -> None:
    for bad in (0.0, -1.0, float("nan")):
        costs = admission_policy.Costs.from_surface(dict(WORLD16, transfer_ms_local=bad))
        assert costs.link_transfer_ms == 1.018766, bad


def test_gate_costs_carries_the_local_term_from_both_surface_shapes() -> None:
    flat = dict(WORLD16, transfer_ms_local=0.65654)
    assert admission_policy.gate_costs(None, 16, 16, runtime=type("R", (), {"normal_admission": flat})())["transfer_ms_local"] == 0.65654
    document = {
        "surfaces": {
            "world16": {
                "shape": {
                    "world": 16,
                    "home": 16
                },
                "costs": dict(WORLD16, transfer_ms_local=0.65654),
            }
        }
    }
    priced = admission_policy.gate_costs(document, 16, 16)
    assert priced["transfer_ms_local"] == 0.65654


def test_one_horizon_prices_both_sides_of_the_decision() -> None:
    # The relief is multiplied by the horizon and the break-even is divided by
    # it; if the two numbers ever come from different owners the gate reports one
    # decision and takes another (that mismatch is what admitted a plan worth
    # 3.5 ms predicted against 5.7 s spent).
    from probeep_runtime import hot_gate_endogenous as gate

    for horizon in (1, 4, 32):
        costs = admission_policy.Costs.from_surface(dict(WORLD16, horizon=horizon))
        assert costs.horizon == horizon
        expected = gate.break_even_routes(ms_per_route=WORLD16["ms_per_route"], fixed_ms=costs.fixed_ms, horizon=horizon)
        assert abs(costs.break_even_routes - expected) < 1e-6
    one = admission_policy.Costs.from_surface(dict(WORLD16, horizon=1))
    many = admission_policy.Costs.from_surface(dict(WORLD16, horizon=32))
    assert abs(one.break_even_routes / many.break_even_routes - 32.0) < 1e-6


def test_a_concentrated_hotspot_still_admits_at_one_batch() -> None:
    # The gate must not be "always off": skew is exactly the traffic a copy can
    # pay for, because one move relieves the whole owner critical path.  Skew 100
    # (the blocked cell) is the shape this admits, and balanced traffic is the
    # shape it refuses.
    costs = admission_policy.Costs.from_surface(dict(WORLD16, transfer_ms_local=0.65654))
    concentrated = torch.zeros(256, dtype=torch.int32)
    concentrated[0] = 57000
    decision = admission_policy.decide(admission_policy.measure(concentrated, world=16, home=16, alignment=256, replica_slots=17),
                                       costs=costs,
                                       min_tiles=4.0)
    assert bool(decision.admit)
    assert decision.credible_routes > costs.break_even_routes

    balanced = torch.full((256, ), 22816 // 256, dtype=torch.int32)
    refused = admission_policy.decide(admission_policy.measure(balanced, world=16, home=16, alignment=256, replica_slots=17),
                                      costs=costs,
                                      min_tiles=4.0)
    assert not bool(refused.admit)


def test_the_decision_follows_the_measured_link_not_a_constant() -> None:
    # Same batch, same table, a link twice as slow: the decision must flip on the
    # measurement alone.  This is what makes the threshold portable across chips
    # and topologies instead of a hand-tuned route count.
    concentrated = torch.zeros(256, dtype=torch.int32)
    concentrated[0] = 57000
    measured = admission_policy.measure(concentrated, world=16, home=16, alignment=256, replica_slots=17)
    fast = admission_policy.Costs.from_surface(dict(WORLD16, transfer_ms_local=0.65654))
    assert bool(admission_policy.decide(measured, costs=fast, min_tiles=4.0).admit)
    slow = admission_policy.Costs.from_surface(dict(WORLD16, transfer_ms_local=900.0))
    assert not bool(admission_policy.decide(measured, costs=slow, min_tiles=4.0).admit)


def test_copy_price_comes_from_the_copies_that_run() -> None:
    """The price a migration charges is the one the machine measured.

    The 2p1d surface quotes 0.657 ms for a 24 MB same-node copy, measured with
    nothing else on the link.  The 752 audit rows of the probeep run that lost
    5.7 s price the copies it actually ran at a median 7.62 ms (p25 3.95,
    p75 13.08) - 11.6x.  A price that low admits plans that cost ten times what
    the gate charges, so the gate has to learn the measured number.
    """
    first = hot_gate_endogenous.copy_price_ms(76.2, 10.0)
    assert first == pytest.approx(7.62)
    # A later window blends in; the average stays a per-copy price.
    blended = hot_gate_endogenous.copy_price_ms(40.0, 10.0, previous=7.62)
    assert blended == pytest.approx(0.5 * 7.62 + 0.5 * 4.0)
    # Broken samples keep the last good price instead of poisoning it.
    assert hot_gate_endogenous.copy_price_ms(10.0, 0.0, previous=7.62) == pytest.approx(7.62)
    assert hot_gate_endogenous.copy_price_ms(float("nan"), 4.0, previous=7.62) == pytest.approx(7.62)
    assert hot_gate_endogenous.copy_price_ms(-1.0, 4.0, previous=7.62) == pytest.approx(7.62)
    assert hot_gate_endogenous.copy_price_ms(10.0, 0.0) is None
    # The clamp is a sanity bound, not a target.
    assert hot_gate_endogenous.copy_price_ms(1e9, 1.0) == pytest.approx(1024.0)


def test_one_copy_at_the_measured_price_refuses_the_batch_that_lost_5s() -> None:
    """Ten copies at 7.62 ms cannot pay for 22.8k routes - and the old table said it could."""
    cheap = admission_policy.Costs(ms_per_route=0.00021709311598291,
                                   transfer_ms=1.018766,
                                   control_ms=0.7569111133655557,
                                   route_ms=8.8964859e-06,
                                   min_gain_ms=0.0,
                                   transfer_ms_local=0.65654)
    honest = admission_policy.Costs(ms_per_route=0.00021709311598291,
                                    transfer_ms=1.018766,
                                    control_ms=0.7569111133655557,
                                    route_ms=8.8964859e-06,
                                    min_gain_ms=0.0,
                                    transfer_ms_local=0.65654,
                                    copies=10.0,
                                    copy_price_ms=7.62)
    # The running cell is 8 x 2850 tokens: ~22816 routes, ~7950 credible.
    routes, credible = 22816.0, 7950.0
    assert cheap.break_even_routes < credible  # the old table admits
    assert honest.break_even_routes > routes  # the honest one refuses
    assert honest.fixed_ms == pytest.approx(76.2 + 0.7569111133655557 + 8.8964859e-06)


def test_a_single_copy_hotspot_still_pays_at_the_measured_price() -> None:
    """The skew-100 shape (53248 routes) survives honest per-copy pricing."""
    honest = admission_policy.Costs(ms_per_route=0.00021709311598291,
                                    transfer_ms=1.018766,
                                    control_ms=0.7569111133655557,
                                    route_ms=8.8964859e-06,
                                    min_gain_ms=0.0,
                                    transfer_ms_local=0.65654,
                                    copies=1.0,
                                    copy_price_ms=7.62)
    assert honest.break_even_routes < 53248.0
    assert honest.break_even_routes == pytest.approx((7.62 + 0.7569111133655557 + 8.8964859e-06) / (0.00021709311598291 * 1))


def test_from_surface_carries_the_measured_copy_terms() -> None:
    surface = {
        "ms_per_route": 0.00021709311598291,
        "transfer_ms": 1.018766,
        "control_ms": 0.7569111133655557,
        "route_ms": 8.8964859e-06,
        "min_gain_ms": 0.0,
        "transfer_ms_local": 0.65654,
        "copies": 4,
        "copy_price_ms": 7.62,
    }
    costs = admission_policy.Costs.from_surface(surface)
    assert costs.copies == 4.0
    assert costs.copy_price_ms == pytest.approx(7.62)
    assert costs.fixed_ms == pytest.approx(4 * 7.62 + 0.7569111133655557 + 8.8964859e-06)
    # A surface without them keeps the isolated single-copy arithmetic.
    plain = admission_policy.Costs.from_surface({k: v for k, v in surface.items() if k not in ("copies", "copy_price_ms")})
    assert plain.copies == 1.0 and plain.copy_price_ms is None
    assert plain.fixed_ms == pytest.approx(0.65654 + 0.7569111133655557 + 8.8964859e-06)


def test_moonep_overlap_slack_reduces_break_even_only_by_link_transfer() -> None:
    """Compare user's endogenous horizon pricing vs MoonEP overlap-slack pricing on bs4_in1024_sk100."""
    # In bs4_in1024_sk100 (DP=2, 4184 total routes across 16 ranks), hot expert 0
    # receives ~4096 routes and the remaining 255 experts share ~88 routes.
    hist = torch.zeros(256, dtype=torch.int32)
    hist[0] = 4096
    hist[1:89] = 1
    credible = hot_gate_endogenous.credible_relief_routes(hist, world=16, home=16, alignment=128, replica_slots=32)
    slack = hot_gate_endogenous.overlap_slack_routes(hist, world=16, home=16, alignment=128)
    assert float(credible) == pytest.approx(3840.0)
    assert float(slack) == pytest.approx(256.0)

    # Under horizon=1 without overlap slack, break_even is ~6510.8 routes (> 3840).
    be_h1 = hot_gate_endogenous.break_even_routes(ms_per_route=0.00021709311598291, fixed_ms=1.41346, horizon=1.0)
    assert be_h1 > float(credible)

    # Under user's endogenous reuse_horizon >= 2 (e.g. replica reused across 2+ batches),
    # break_even drops to ~3255.4 routes (< 3840), admitting the skewed batch!
    be_h2 = hot_gate_endogenous.break_even_routes(ms_per_route=0.00021709311598291,
                                                  fixed_ms=1.41346,
                                                  horizon=hot_gate_endogenous.reuse_horizon(4, 2))
    assert be_h2 < float(credible)

    # Under MoonEP overlap slack, resident compute slack reduces only the link transfer
    # portion (up to link_transfer_ms), never erasing control_ms.
    be_moonep = hot_gate_endogenous.moonep_break_even_routes(
        ms_per_route=0.00021709311598291,
        fixed_ms=1.41346,
        link_transfer_ms=0.65654,
        overlap_routes=4096.0,
        overlap_factor=0.85,
        horizon=1.0,
    )
    assert be_moonep < float(credible)
    # Control overhead (1.41346 - 0.65654 = 0.75692 ms) remains a hard floor even at infinite overlap.
    be_moonep_cap = hot_gate_endogenous.moonep_break_even_routes(
        ms_per_route=0.00021709311598291,
        fixed_ms=1.41346,
        link_transfer_ms=0.65654,
        overlap_routes=1e9,
        overlap_factor=1.0,
        horizon=1.0,
    )
    assert be_moonep_cap == pytest.approx((1.41346 - 0.65654) / 0.00021709311598291)

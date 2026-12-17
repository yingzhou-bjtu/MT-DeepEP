"""The admission decision has one owner and one arithmetic.

These tests pin the two properties that the duplicated implementations broke:
a calibrated share may never admit a batch the priced comparison refuses, and
the two readings (priced decision, candidate existence) share one measurement.
"""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace
import unittest

import torch

from probeep_runtime import admission_policy, local_pool_price


def one_hot(routes: int, *, world: int = 2, home: int = 2) -> torch.Tensor:
    """All routes on expert 0: the skew=100 histogram, in miniature."""
    histogram = torch.zeros(world * home, dtype=torch.int32)
    histogram[0] = routes
    return histogram


def spread(per_expert: int, *, world: int = 2, home: int = 2) -> torch.Tensor:
    return torch.full((world * home, ), per_expert, dtype=torch.int32)


class ColdHomeTest(unittest.TestCase):

    def test_cutoff_matches_admission_precision(self):
        for threshold in (0.0, 32.0, 32.00000001, 32.000004, 128.0, 224.0):
            self.assertEqual(local_pool_price.excludes_distinct_top8(threshold), bool(torch.tensor(32.0, dtype=torch.float32) < threshold))

    def test_distinct_routes_padding_and_concentrated_pool(self):
        counts = torch.zeros(256, dtype=torch.int32)
        self.assertTrue(local_pool_price.ep8_source_flat(counts, 256, cold_pool=True))
        counts[:8] = 3804
        self.assertFalse(local_pool_price.ep8_source_flat(counts, 256, cold_pool=True))
        counts[7] -= 1
        counts[8] += 1
        self.assertTrue(local_pool_price.ep8_source_flat(counts, 256, cold_pool=True))
        self.assertFalse(local_pool_price.ep8_source_flat(counts, 256))
        counts[0] += 1
        self.assertFalse(local_pool_price.ep8_source_flat(counts, 256, cold_pool=True))

    def test_mixed_proofs_cannot_agree(self):
        layer = 7
        cold = layer | (1 << 62)
        fields = torch.tensor([1, -1, 64, -64, 256, -256, 1, 0, -1, 1, cold, -cold])
        work = SimpleNamespace(wait=lambda: None)
        self.assertTrue(local_pool_price.ep8_source_home((fields, work)))
        fields[10] = layer
        self.assertFalse(local_pool_price.ep8_source_home((fields, work)))


class CostsTest(unittest.TestCase):

    def surface(self):
        return dict(ms_per_route=2.2e-4, transfer_ms=1.0, control_ms=0.5, route_ms=0.1, min_gain_ms=0.4, horizon=32)

    def test_fixed_cost_sums_every_term_the_runtime_prices(self) -> None:
        costs = admission_policy.Costs.from_surface(self.surface())
        self.assertAlmostEqual(costs.fixed_ms, 2.0)
        self.assertEqual(costs.horizon, 32)

    def test_break_even_matches_the_shared_formula(self) -> None:
        costs = admission_policy.Costs.from_surface(self.surface())
        self.assertAlmostEqual(
            costs.break_even_routes,
            2.0 / (2.2e-4 * 32),
        )

    def test_a_surface_missing_a_term_is_refused(self) -> None:
        broken = self.surface()
        broken.pop("control_ms")
        with self.assertRaises(ValueError):
            admission_policy.Costs.from_surface(broken)


class MeasureTest(unittest.TestCase):

    def test_a_histogram_of_the_wrong_length_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            admission_policy.measure(torch.zeros(5), world=2, home=2, alignment=1, replica_slots=3)

    def test_tile_gain_is_whole_tiles_and_share_is_max_over_mean(self) -> None:
        measured = admission_policy.measure(one_hot(1024), world=2, home=2, alignment=256, replica_slots=3)
        self.assertEqual(float(measured.share), 4.0 / 1.0)
        self.assertEqual(float(measured.tile_gain_routes) % 256, 0.0)

    def test_an_even_histogram_has_no_candidate(self) -> None:
        measured = admission_policy.measure(spread(8), world=2, home=2, alignment=256, replica_slots=3)
        self.assertEqual(float(measured.tile_gain_routes), 0.0)
        self.assertEqual(float(measured.share), 1.0)


class DecideTest(unittest.TestCase):

    def costs(self, **overrides) -> admission_policy.Costs:
        surface = dict(ms_per_route=2.2e-4, transfer_ms=0.001, control_ms=0.001, route_ms=0.001, min_gain_ms=0.001, horizon=32)
        surface.update(overrides)
        return admission_policy.Costs.from_surface(surface)

    def measured(self, routes: int = 4096):
        return admission_policy.measure(one_hot(routes), world=2, home=2, alignment=256, replica_slots=3)

    def test_a_calibrated_share_cannot_admit_what_the_price_refuses(self) -> None:
        # Share is 4x, far above a 1x threshold, but the copy costs a second and
        # the relief covers a fraction of a millisecond: the admission the gate
        # used to grant here is the one that paid 18 planner calls per request to
        # move nothing.
        decision = admission_policy.decide(self.measured(), costs=self.costs(transfer_ms=1000.0), share_min=1.0)
        self.assertTrue(bool(decision.candidate))
        self.assertFalse(bool(decision.admit))
        self.assertTrue(bool(decision.bypass))

    def test_a_calibrated_share_admits_when_the_price_agrees(self) -> None:
        decision = admission_policy.decide(self.measured(), costs=self.costs(), share_min=1.0)
        self.assertTrue(bool(decision.admit))
        self.assertEqual(decision.rule, admission_policy.RULE_CALIBRATED)

    def test_an_unmeasured_shape_is_priced_not_thresholded(self) -> None:
        decision = admission_policy.decide(self.measured(), costs=self.costs())
        self.assertEqual(decision.rule, admission_policy.RULE_PRICED)
        self.assertIsNone(decision.share_min)

    def test_the_candidate_reading_keeps_the_selector_in_charge(self) -> None:
        decision = admission_policy.decide(self.measured(), costs=self.costs(transfer_ms=1000.0), require_priced=False)
        self.assertTrue(bool(decision.admit))
        self.assertTrue(bool(decision.bypass))
        self.assertEqual(decision.rule, admission_policy.RULE_CANDIDATE)

    def test_an_even_batch_is_never_admitted_by_any_reading(self) -> None:
        measured = admission_policy.measure(spread(8), world=2, home=2, alignment=256, replica_slots=3)
        for require_priced in (True, False):
            decision = admission_policy.decide(measured, costs=self.costs(), share_min=0.0, require_priced=require_priced)
            self.assertFalse(bool(decision.admit))
            self.assertFalse(bool(decision.candidate))

    def test_diagnostics_materialise_scalars_for_the_audit(self) -> None:
        record = admission_policy.decide(self.measured(), costs=self.costs()).diagnostics()
        self.assertEqual(record["rule"], admission_policy.RULE_PRICED)
        self.assertIsInstance(record["admit"], bool)
        self.assertIsInstance(record["break_even_routes"], float)

    def test_endogenous_vs_moonep_scheme_in_decide(self) -> None:
        # 16x16 world, 4096 routes on expert 0, 2048 routes spread across others
        hist = torch.full((256, ), 8, dtype=torch.int32)
        hist[0] = 4096
        measured = admission_policy.measure(hist, world=16, home=16, alignment=128, replica_slots=32)
        surface = dict(
            ms_per_route=0.00021709311598291,
            transfer_ms=1.018766,
            transfer_ms_local=0.65654,
            control_ms=0.488027,
            route_ms=8.896e-06,
            min_gain_ms=0.0,
            horizon=1,
        )
        costs_h1 = admission_policy.Costs.from_surface(surface)
        # Under horizon=1 endogenous scheme, fixed_ms = 1.14458 ms -> break_even = 5272 > 3840
        dec_endo_h1 = admission_policy.decide(measured, costs=costs_h1, scheme="endogenous")
        self.assertFalse(bool(dec_endo_h1.admit))
        # Under horizon=2 endogenous scheme (observed reuse), break_even = 2636 < 3840 -> admits
        costs_h2 = admission_policy.Costs.from_surface(dict(surface, horizon=2))
        dec_endo_h2 = admission_policy.decide(measured, costs=costs_h2, scheme="endogenous")
        self.assertTrue(bool(dec_endo_h2.admit))
        # Under MoonEP overlap-slack scheme, overlap_routes reduces break_even -> admits at horizon=1
        dec_moonep = admission_policy.decide(measured, costs=costs_h1, scheme="moonep", overlap_factor=1.0)
        self.assertLess(dec_moonep.break_even_routes, dec_endo_h1.break_even_routes)

    def test_legal_topk8_warm_candidates_do_not_pay_a_cold_copy_twice(self):
        # Every one of 2592 tokens chooses eight distinct experts. Their owners
        # alternate across all eight owner groups, rather than duplicating IDs
        # inside a token to manufacture concentration.
        ids = torch.arange(0, 256, 32).expand(2592, 8)
        self.assertTrue((ids[:, 1:] > ids[:, :-1]).all())
        histogram = torch.bincount(ids.reshape(-1), minlength=256)
        measured = admission_policy.measure(histogram, world=16, home=16, alignment=256, replica_slots=32)
        costs = admission_policy.Costs.from_surface(
            dict(ms_per_route=.00021709311598291,
                 transfer_ms=1.014976,
                 control_ms=.4880269986154805,
                 min_gain_ms=.4880269986154805,
                 route_ms=8.8964859e-6,
                 horizon=4))
        cold = admission_policy.decide(measured, costs=costs)
        warm = admission_policy.decide(measured, costs=costs, has_ready_replicas=True)
        self.assertTrue(bool(cold.candidate))
        self.assertFalse(bool(cold.admit))
        self.assertTrue(bool(warm.admit))
        self.assertEqual(warm.rule, admission_policy.RULE_CANDIDATE)
        self.assertEqual(warm.fixed_ms, cold.fixed_ms)
        self.assertEqual(warm.break_even_routes, cold.break_even_routes)


class ReadyReplicasTest(unittest.TestCase):

    def runtime(self, cross=True):
        cache = SimpleNamespace(weight_version=0, generation=3, residents=((-1, ), (0, )))
        return SimpleNamespace(cache=cache,
                               home=2,
                               placement_version=0,
                               placement_generation=3,
                               normal_cross_server_enabled=cross,
                               normal_weight_pending_update=None,
                               normal_weight_pending_requests=[],
                               _cross_pending_batches=[],
                               _cross_ready_slots={(1, 2)},
                               _cross_ready_experts={(1, 2): (0, 0)})

    def test_absent_runtime_or_uncommitted_cache_is_not_resident(self):
        self.assertFalse(admission_policy.gate_has_resident_replicas(None))
        runtime = self.runtime()
        runtime.cache.weight_version = None
        self.assertFalse(admission_policy.gate_has_resident_replicas(runtime))

    def test_logical_residency_survives_pending_but_is_not_ready(self):
        runtime = self.runtime()
        runtime._cross_pending_batches = [object()]
        self.assertTrue(admission_policy.gate_has_resident_replicas(runtime))
        self.assertFalse(admission_policy.gate_has_ready_replicas(runtime))

    def test_cross_requires_matching_physical_expert_and_version(self):
        runtime = self.runtime()
        self.assertTrue(admission_policy.gate_has_ready_replicas(runtime))
        for ready, stamps in ((set(), {(1, 2): (0, 0)}), ({(1, 2)}, {(1, 2): (1, 0)}), ({(1, 2)}, {(1, 2): (0, 1)})):
            runtime._cross_ready_slots, runtime._cross_ready_experts = ready, stamps
            self.assertFalse(admission_policy.gate_has_ready_replicas(runtime))

    def test_stale_commit_generation_or_version_is_not_ready(self):
        for name, value in (("placement_generation", 2), ("placement_version", 1)):
            runtime = self.runtime()
            setattr(runtime, name, value)
            self.assertFalse(admission_policy.gate_has_ready_replicas(runtime))

    def test_synchronous_intra_requires_drained_writers(self):
        runtime = self.runtime(cross=False)
        runtime._cross_ready_slots = set()
        runtime._cross_ready_experts = {}
        self.assertTrue(admission_policy.gate_has_ready_replicas(runtime))
        for name, value in (("normal_weight_pending_update", object()), ("normal_weight_pending_requests", [object()])):
            runtime = self.runtime(cross=False)
            setattr(runtime, name, value)
            self.assertFalse(admission_policy.gate_has_ready_replicas(runtime))


class ColdGroupBoundTest(unittest.TestCase):

    def example(self, rows=227):
        counts = torch.zeros((16, 256), dtype=torch.int32)
        counts[:, [0, 1, 2, 3, 128, 129, 130, 131]] = rows
        costs = dict(ms_per_route=.00021709311598291,
                     transfer_ms=1.014976,
                     control_ms=.4880269986154805,
                     min_gain_ms=.4880269986154805,
                     route_ms=8.8964859e-6,
                     horizon=4)
        mask = torch.arange(16)[:, None] // 8 != torch.arange(256)[None, :] // 128
        return counts, costs, mask

    def bound(self, counts, costs, mask):
        return admission_policy.cold_group_profit_bound(counts,
                                                        costs,
                                                        home=16,
                                                        replicas=16,
                                                        ranks_per_server=8,
                                                        alignment=256,
                                                        remote_mask=mask)

    def test_small_cold_groups_cannot_cover_even_optimistic_copy_costs(self):
        counts, costs, mask = self.example(rows=56)
        eligible, upper = self.bound(counts, costs, mask)
        self.assertTrue(eligible)
        self.assertLess(float(upper), costs["min_gain_ms"])

    def test_larger_or_cheaper_moves_still_reach_the_selector(self):
        for rows, marginal in ((4096, None), (227, None), (227, .01)):
            counts, costs, mask = self.example(rows)
            if marginal is not None:
                costs["copy_marginal_ms"] = marginal
            eligible, upper = self.bound(counts, costs, mask)
            self.assertTrue(eligible)
            self.assertGreater(float(upper), costs["min_gain_ms"])

    def test_multiple_home_owners_in_a_server_have_no_split_certificate(self):
        counts, costs, mask = self.example()
        counts[:, 16] = 1
        eligible, _ = self.bound(counts, costs, mask)
        self.assertFalse(eligible)

    def test_bound_never_rejects_a_profitable_native_or_python_candidate_prefix(self):
        import random
        from probeep_runtime.expert_migration import select_critical_migrations
        rng = random.Random(20261126)
        for _ in range(160):
            counts = torch.zeros((4, 4), dtype=torch.int32)
            counts[:, 0] = torch.tensor([rng.randrange(300) for _ in range(4)])
            counts[:, 2] = torch.tensor([rng.randrange(300) for _ in range(4)])
            costs = dict(ms_per_route=.001,
                         transfer_ms=rng.choice((.1, .5, 2.)),
                         transfer_ms_local=rng.choice((.1, .5, 2.)),
                         control_ms=.1,
                         min_gain_ms=.1,
                         route_ms=0.,
                         horizon=4)
            mask = torch.arange(4)[:, None] // 2 != torch.arange(4)[None, :] // 2
            eligible, upper = admission_policy.cold_group_profit_bound(counts,
                                                                       costs,
                                                                       home=1,
                                                                       replicas=1,
                                                                       ranks_per_server=2,
                                                                       alignment=16,
                                                                       remote_mask=mask)
            self.assertTrue(eligible)
            total = counts.sum(0).tolist()
            candidates = []
            for dst in range(4):
                for expert in (0, 2):
                    if dst == expert:
                        continue
                    rows = ((total[expert] + 1) // 2 if dst // 2 == expert // 2 else int(counts[dst, expert]))
                    candidates.append((dst, expert, rows, False))
            selected, _, report = select_critical_migrations(total,
                                                             candidates,
                                                             costs["ms_per_route"],
                                                             costs["transfer_ms"],
                                                             4,
                                                             home_experts=1,
                                                             expert_counts=total,
                                                             alignment=16,
                                                             control_ms=.1,
                                                             min_gain_ms=.1,
                                                             transfer_mode="disjoint_rounds",
                                                             relief_horizon=4,
                                                             transfer_ms_local=costs["transfer_ms_local"],
                                                             ranks_per_node=2)
            if float(upper) <= .1 - 1e-6:
                self.assertFalse(selected, report)


if __name__ == "__main__":
    unittest.main()


class BalancedDataPlaneTest(unittest.TestCase):
    balanced = dict(official_fixed_ms=10.0, official_ms_per_token=0.01, probeep_fixed_ms=12.0, probeep_ms_per_token=0.001)

    def test_a_pinned_preference_wins_over_the_linear_forms(self) -> None:
        pinned = dict(self.balanced, preferred="probeep")
        self.assertTrue(admission_policy.prefer_balanced_data_plane(pinned, tokens_per_rank=1_000_000))

    def test_an_unpinned_choice_is_priced_on_this_batch(self) -> None:
        self.assertFalse(admission_policy.prefer_balanced_data_plane(self.balanced, tokens_per_rank=10))
        self.assertTrue(admission_policy.prefer_balanced_data_plane(self.balanced, tokens_per_rank=10_000))

    def test_no_table_means_the_official_plane(self) -> None:
        self.assertFalse(admission_policy.prefer_balanced_data_plane(None, tokens_per_rank=10.0))

    def test_an_unknown_preference_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            admission_policy.prefer_balanced_data_plane(dict(self.balanced, preferred="turbo"), tokens_per_rank=1.0)


class GateCostsTest(unittest.TestCase):
    """The table the layout gate prices with, from either of its two sources."""

    profile = json.loads((pathlib.Path(__file__).resolve().parents[1] / "profiles/s5000-ep16.json").read_text())

    def test_a_surface_resolves_to_a_flat_table(self) -> None:
        costs = admission_policy.gate_costs(self.profile, 16, 16)
        self.assertEqual(set(costs) - {"horizon", "balanced_execution"}, set(admission_policy.COST_TERMS))
        admission_policy.Costs.from_surface(costs)

    def test_the_already_selected_table_is_accepted_as_is(self) -> None:
        selected = admission_policy.gate_costs(self.profile, 8, 32)

        class Runtime:
            normal_admission = selected

        self.assertEqual(admission_policy.gate_costs(self.profile, 8, 32, Runtime()), selected)

    def test_both_worlds_price_the_same_terms(self) -> None:
        eight = admission_policy.gate_costs(self.profile, 8, 32)
        sixteen = admission_policy.gate_costs(self.profile, 16, 16)
        # A shape may carry its own balanced-data-plane prices; compare terms.
        self.assertEqual({k for k in eight if k != "balanced_execution"}, {k for k in sixteen if k != "balanced_execution"})
        # The transfer is what a shape measures for itself; the rest is
        # per-rank work the shape does not change.
        self.assertNotEqual(eight["transfer_ms"], sixteen["transfer_ms"])
        for term in ("ms_per_route", "control_ms", "route_ms", "min_gain_ms"):
            self.assertEqual(eight[term], sixteen[term], term)

    def test_an_unmeasured_geometry_is_refused(self) -> None:
        with self.assertRaises(admission_policy.normal_admission.SurfaceError):
            admission_policy.gate_costs(self.profile, 4, 64)

    def test_layout_gate_wiring_honors_scheme_and_observed_horizon(self) -> None:
        import sys
        import types
        from unittest import mock

        for mod_name in ("mate", "mate.deep_gemm"):
            sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
        from probeep_runtime import sglang_prefill

        costs = admission_policy.gate_costs(self.profile, 16, 16)

        class FakeGroup:

            def size(self) -> int:
                return 16

        class FakeImpl:
            num_experts = 256
            group = FakeGroup()

        # Build a DP=2 rank-local ids tensor (512 tokens, topk=8 -> 4096 local routes)
        # where 3968 routes hit expert 0 (owner 0) and 128 spread across experts 16..143
        # (other owners), so owner_excess = 3968 - 256 = 3712 (29 tiles of 128),
        # and positive expert 0 excess = ceil((3968 - 16)/128)*128 = 3968 -> credible = 3712.
        ids = torch.zeros((512, 8), dtype=torch.int64)
        flat = ids.view(-1)
        flat[:3968] = 0
        flat[3968:] = torch.arange(16, 144, dtype=torch.int64)

        with mock.patch.object(
                sglang_prefill,
                "_NormalLayoutGateDecision",
                side_effect=lambda *args, **kwargs: (args, kwargs),
        ), mock.patch.object(
                sglang_prefill.dist,
                "all_reduce",
                return_value=mock.MagicMock(),
        ), mock.patch.object(
                sglang_prefill.dist,
                "all_gather_into_tensor",
                side_effect=lambda output, local, **kwargs: (output.zero_(), output[:local.numel()].copy_(local)),
        ), mock.patch.object(
                sglang_prefill,
                "hot_share_available",
                return_value=False,
        ), mock.patch.object(
                sglang_prefill,
                "_normal_gate_control_group",
                return_value=object(),
        ):
            # 1) Cold endogenous (horizon=1) bypasses on world16 (3712 <= 9171.36)
            with mock.patch.dict("os.environ", {
                    "PROBEEP_ADMISSION_SCHEME": "endogenous",
                    "PROBEEP_ADMISSION_PRICING": "1",
            }, clear=False):
                args, kwargs = sglang_prefill._normal_layout_gate(ids,
                                                                  FakeImpl(),
                                                                  batch_id=1,
                                                                  alignment=128,
                                                                  intermediate=2048,
                                                                  replica_slots=32,
                                                                  admission_costs=costs)
                diag_cold = kwargs["diagnostics"]
                self.assertEqual(float(diag_cold["credible_routes"].item()), 3712.0)
                self.assertFalse(bool(diag_cold["admit"].item()))

            # 2) Endogenous with observed reuse horizon=3 admits (3712 > 3057.12)
            with mock.patch.dict("os.environ", {
                    "PROBEEP_ADMISSION_SCHEME": "endogenous",
                    "PROBEEP_ADMISSION_PRICING": "1",
            }, clear=False):
                args, kwargs = sglang_prefill._normal_layout_gate(ids,
                                                                  FakeImpl(),
                                                                  batch_id=2,
                                                                  alignment=128,
                                                                  intermediate=2048,
                                                                  replica_slots=32,
                                                                  admission_costs=dict(costs, horizon=3))
                diag_reused = kwargs["diagnostics"]
                self.assertTrue(bool(diag_reused["admit"].item()))

            # 3) MoonEP overlap-slack scheme with transfer_ms_local=0.6565 and horizon=2 admits
            with mock.patch.dict("os.environ", {
                    "PROBEEP_ADMISSION_SCHEME": "moonep",
                    "PROBEEP_ADMISSION_PRICING": "1",
                    "PROBEEP_MOONEP_OVERLAP_FACTOR": "0.85",
            },
                                 clear=False):
                args, kwargs = sglang_prefill._normal_layout_gate(ids,
                                                                  FakeImpl(),
                                                                  batch_id=3,
                                                                  alignment=128,
                                                                  intermediate=2048,
                                                                  replica_slots=32,
                                                                  admission_costs=dict(costs, transfer_ms_local=0.6565, horizon=2))
                diag_moonep = kwargs["diagnostics"]
                self.assertTrue(bool(diag_moonep["admit"].item()))

            # 4) PROBEEP_ADMISSION_PRICING=0 admits candidate without price veto
            with mock.patch.dict("os.environ", {
                    "PROBEEP_ADMISSION_SCHEME": "endogenous",
                    "PROBEEP_ADMISSION_PRICING": "0",
            }, clear=False):
                args, kwargs = sglang_prefill._normal_layout_gate(ids,
                                                                  FakeImpl(),
                                                                  batch_id=4,
                                                                  alignment=128,
                                                                  intermediate=2048,
                                                                  replica_slots=32,
                                                                  admission_costs=costs)
                diag_unpriced = kwargs["diagnostics"]
                self.assertTrue(bool(diag_unpriced["admit"].item()))

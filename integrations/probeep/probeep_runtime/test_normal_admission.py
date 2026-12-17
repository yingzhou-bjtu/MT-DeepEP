"""Unit tests for admission-surface selection."""

from __future__ import annotations

import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

import normal_admission as admission

WORLD8_SHAPE = dict(world=8, home=32, slots=33, hidden=4096, intermediate=2048, alignment=256, bytes_per_expert=25171968)
WORLD16_SHAPE = dict(world=16, home=16, slots=17, hidden=4096, intermediate=2048, alignment=256, bytes_per_expert=25171968)


def document(*shapes) -> dict:
    return {"surfaces": {name: {"shape": shape, "scope": "measured", "costs": {"ms_per_route": 1.0}} for name, shape in shapes}}


class SelectTest(unittest.TestCase):

    def test_picks_the_cross_node_surface(self) -> None:
        doc = document((admission.WORLD8, WORLD8_SHAPE), (admission.WORLD16, WORLD16_SHAPE))
        chosen = admission.select(doc, WORLD16_SHAPE)
        self.assertEqual(chosen["shape"]["world"], 16)

    def test_picks_the_intra_node_surface(self) -> None:
        doc = document((admission.WORLD8, WORLD8_SHAPE), (admission.WORLD16, WORLD16_SHAPE))
        chosen = admission.select(doc, WORLD8_SHAPE)
        self.assertEqual(chosen["shape"]["world"], 8)

    def test_unknown_shape_reports_the_diff(self) -> None:
        doc = document((admission.WORLD8, WORLD8_SHAPE))
        stranger = dict(WORLD8_SHAPE, world=4)
        with self.assertRaises(admission.SurfaceError) as caught:
            admission.select(doc, stranger)
        self.assertIn("world8", str(caught.exception))
        self.assertIn("world", str(caught.exception))

    def test_legacy_single_shape_document_still_works(self) -> None:
        legacy = {"shape": dict(WORLD8_SHAPE), "scope": "measured", "schema": 2}
        self.assertEqual(admission.select(legacy, WORLD8_SHAPE)["scope"], "measured")

    def test_empty_document_is_refused(self) -> None:
        with self.assertRaises(admission.SurfaceError):
            admission.select({}, WORLD8_SHAPE)

    def test_selects_and_seeds_when_replica_slots_or_alignment_differ(self) -> None:
        doc = {
            "surfaces": {
                admission.WORLD8: {
                    "shape": dict(WORLD8_SHAPE),
                    "scope": "measured_musa_normal_fp8",
                    "schema": 2,
                    "evidence": {
                        "ok": True
                    },
                    "costs": {
                        "ms_per_route": 0.000217,
                        "transfer_ms": 1.18
                    },
                },
                admission.WORLD16: {
                    "shape": dict(WORLD16_SHAPE),
                    "scope": "measured_musa_normal_fp8",
                    "schema": 2,
                    "evidence": {
                        "ok": True
                    },
                    "costs": {
                        "ms_per_route": 0.000217,
                        "transfer_ms": 1.01
                    },
                },
            }
        }
        runtime_expected = dict(WORLD16_SHAPE, slots=32, alignment=128)
        chosen = admission.select(doc, runtime_expected)
        self.assertEqual(chosen["shape"]["world"], 16)
        diff = {
            k: {
                "expected": runtime_expected.get(k),
                "measured": chosen["shape"].get(k)
            }
            for k in set(runtime_expected) | set(chosen["shape"]) if runtime_expected.get(k) != chosen["shape"].get(k)
        }
        seeded = admission.seeded_costs(
            chosen,
            shape_diff=diff,
            pull_diff=None,
            expected_schema=2,
            accepted_scopes=("measured_musa_normal_fp8", ),
            allow_pull_mismatch=True,
        )
        self.assertIsNotNone(seeded)
        self.assertAlmostEqual(seeded["transfer_ms"], 1.01)
        self.assertIn("shape_tunable", seeded["seeded"])
        chosen_world = admission.surface_for_world(doc, 16, 16, slots=32)
        self.assertEqual(chosen_world["shape"]["world"], 16)


class NamesTest(unittest.TestCase):

    def test_lists_surfaces(self) -> None:
        doc = document((admission.WORLD8, WORLD8_SHAPE), (admission.WORLD16, WORLD16_SHAPE))
        self.assertEqual(admission.names(doc), ["world16", "world8"])


if __name__ == "__main__":
    unittest.main(verbosity=2)


class SurfaceForWorldTest(unittest.TestCase):
    """The cheap selector: a layer schedule and a route cost are needed before
    the FP8 banks exist, so they cannot wait for the exact bank-shape match."""

    document = {
        "schema": 2,
        "surfaces": {
            "world8": {
                "shape": {
                    "world": 8,
                    "home": 32,
                    "slots": 33
                },
                "costs": {
                    "route_ms": 0.11
                }
            },
            "world16": {
                "shape": {
                    "world": 16,
                    "home": 16,
                    "slots": 17
                },
                "costs": {
                    "route_ms": 0.07
                }
            },
        },
    }

    def test_it_picks_by_the_fields_the_shapes_differ_by(self) -> None:
        chosen = admission.surface_for_world(self.document, 16, 16)
        self.assertEqual(chosen["costs"]["route_ms"], 0.07)

    def test_slots_disambiguate_when_both_worlds_share_one(self) -> None:
        chosen = admission.surface_for_world(self.document, 8, 32, 33)
        self.assertEqual(chosen["costs"]["route_ms"], 0.11)

    def test_an_unknown_world_is_refused_with_the_surfaces_it_had(self) -> None:
        with self.assertRaises(admission.SurfaceError) as caught:
            admission.surface_for_world(self.document, 4, 64)
        self.assertIn("world8", str(caught.exception))

    def test_a_document_that_cannot_be_told_apart_is_refused(self) -> None:
        ambiguous = {
            "surfaces": {
                "a": {
                    "shape": {
                        "world": 8,
                        "home": 32,
                        "slots": 33
                    }
                },
                "b": {
                    "shape": {
                        "world": 8,
                        "home": 32,
                        "slots": 34
                    }
                },
            }
        }
        with self.assertRaises(admission.SurfaceError):
            admission.surface_for_world(ambiguous, 8, 32)

    def test_a_single_shape_document_still_resolves(self) -> None:
        legacy = {"shape": {"world": 8, "home": 32, "slots": 33}, "costs": {"route_ms": 0.11}}
        self.assertEqual(admission.surface_for_world(legacy, 8, 32)["costs"]["route_ms"], 0.11)


class DeduplicatedProfileTest(unittest.TestCase):
    """The document is an envelope; every value lives in one surface.

    A second reader of the envelope is how the deduplicated profile served a
    healthy cold start and then crashed the scheduler on its first request with
    `KeyError: 'costs'`.  The guard is textual on purpose: the failure was a
    lookup, not a missing code path.
    """

    def source(self) -> str:
        return (pathlib.Path(__file__).parent / "sglang_prefill.py").read_text()

    def test_no_code_reads_a_surface_only_key_off_the_envelope(self) -> None:
        source = self.source()
        offenders = [
            line.strip() for line in source.splitlines() if 'admission_profile["' in line or 'admission_profile.get("costs"' in line
        ]
        self.assertEqual(offenders, [])

    def test_the_envelope_keys_are_only_the_document_level_ones(self) -> None:
        document = json.loads(((pathlib.Path(__file__).resolve().parents[1] / "profiles/s5000-ep8.json")).read_text())
        self.assertLessEqual(set(document), {"schema", "surfaces", "hot_gate"},
                             "the profile grew a top-level key that duplicates a surface")


class ModuleScopeImportTest(unittest.TestCase):
    """A helper used on the batch path must be imported where the module loads.

    `normal_admission` was imported lazily inside one function; the gate then
    called it by name from another, and the scheduler died with
    `NameError: name 'normal_admission' is not defined` on the first request of
    two consecutive cold starts.
    """

    def test_sglang_prefill_imports_the_selector_at_module_scope(self) -> None:
        source = (pathlib.Path(__file__).parent / "sglang_prefill.py").read_text()
        head = source.split("def ", 1)[0]
        self.assertIn("from . import normal_admission", head)
        self.assertNotIn("        from . import normal_admission", source)


class SharedFieldTest(unittest.TestCase):
    """Model-wide knobs live in every surface and must agree; shape terms do not."""

    document = {
        "surfaces": {
            "a": {
                "shape": {
                    "world": 8,
                    "home": 32,
                    "slots": 33
                },
                "costs": {
                    "route_ms": 1.5,
                    "transfer_ms": 2.0
                },
                "prefetch_windows": [1, 2, 3]
            },
            "b": {
                "shape": {
                    "world": 16,
                    "home": 16,
                    "slots": 17
                },
                "costs": {
                    "route_ms": 1.5,
                    "transfer_ms": 9.0
                },
                "prefetch_windows": [1, 2, 3]
            },
        },
    }

    def test_an_agreeing_field_is_returned_once(self) -> None:
        self.assertEqual(admission.shared_field(self.document, "prefetch_windows"), [1, 2, 3])

    def test_a_field_inside_a_divergent_table_is_read_by_name(self) -> None:
        self.assertEqual(admission.shared_nested(self.document, "costs", "route_ms"), 1.5)

    def test_a_divergent_table_is_not_accepted_whole(self) -> None:
        with self.assertRaises(admission.SurfaceError):
            admission.shared_field(self.document, "costs")

    def test_a_field_the_surfaces_disagree_on_is_refused(self) -> None:
        broken = {
            "surfaces": {
                "a": {
                    "shape": {
                        "world": 8
                    },
                    "prefetch_windows": [1]
                },
                "b": {
                    "shape": {
                        "world": 16
                    },
                    "prefetch_windows": [2]
                },
            }
        }
        with self.assertRaises(admission.SurfaceError) as caught:
            admission.shared_field(broken, "prefetch_windows")
        self.assertIn("differs", str(caught.exception))

    def test_a_missing_field_is_named(self) -> None:
        with self.assertRaises(admission.SurfaceError):
            admission.shared_field(self.document, "prefetch_costs")

    def test_an_optional_field_no_surface_carries_is_absent(self) -> None:
        # The 2p1d profile has the costs but no GPU-only prefetch measurement.
        # Reading it as a broken document crashed the scheduler the first time
        # the planner was actually entered, so absence is an answer, not a fault.
        self.assertIsNone(admission.shared_field(self.document, "prefetch_costs", required=False))

    def test_an_optional_field_still_refuses_disagreement(self) -> None:
        broken = {
            "surfaces": {
                "a": {
                    "shape": {
                        "world": 8
                    },
                    "prefetch_costs": {
                        "control_ms": 0.5,
                        "source": "s",
                        "scope": "gpu"
                    }
                },
                "b": {
                    "shape": {
                        "world": 16
                    },
                    "prefetch_costs": {
                        "control_ms": 0.7,
                        "source": "s",
                        "scope": "gpu"
                    }
                },
            }
        }
        with self.assertRaises(admission.SurfaceError):
            admission.shared_field(broken, "prefetch_costs", required=False)


def test_independent_servers_do_not_serialize_their_local_copy_costs():
    from probeep_runtime.expert_migration import select_critical_migrations

    # Two physical servers can each copy locally at the same time. Both tied
    # owners must be relieved; no individual first move reduces the maximum.
    selected, _, report = select_critical_migrations([32, 0, 32, 0], [(1, 0, 16, False), (3, 2, 16, False)],
                                                     1.,
                                                     12.,
                                                     2,
                                                     home_experts=1,
                                                     expert_counts=[32, 0, 32, 0],
                                                     alignment=1,
                                                     control_ms=1.,
                                                     route_ms=0.,
                                                     min_gain_ms=0.,
                                                     replica_slots=1,
                                                     transfer_mode="disjoint_rounds",
                                                     ranks_per_node=2)
    assert selected == {(1, 0), (3, 2)}
    assert report["predicted_net_gain_ms"] == 3.

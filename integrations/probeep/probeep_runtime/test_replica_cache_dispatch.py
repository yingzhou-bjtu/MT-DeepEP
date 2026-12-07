"""The prefetch cache refuses the steady-state selector but must admit a cold fill.

`admit_current` retires the speculative pull and then fills the hot slot with the
ordinary selector.  That path used to reach the selector through virtual
dispatch, so the class's own refusal fired inside `admission_mask` and the
scheduler died with

    RuntimeError: prefetch cache requires current globally ready residents

on the first batch the planner admitted.  These tests pin both halves: the
indirection that gives the cold fill its own answer, and the refusal that must
stay in place everywhere else.
"""

from __future__ import annotations

import pathlib
import sys
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

try:
    from probeep_runtime import musa_replica_cache as cache_module
except Exception as error:  # pragma: no cover - needs the MUSA stack
    raise unittest.SkipTest(f"musa_replica_cache unavailable: {error}") from error


def bare(cls):
    """An instance with only the IPC stub: these tests never touch a device."""
    cache = object.__new__(cls)
    cache.ipc = types.SimpleNamespace(closed=True)
    return cache


class Completion:

    def __init__(self, done=False, fail=False):
        self.done, self.fail = done, fail

    def query(self):
        if self.fail:
            raise RuntimeError("completion query failed")
        return self.done


class ReplicaBankLifecycleTest(unittest.TestCase):

    def setUp(self):
        self.bank = cache_module.ReplicaBankLifecycle(owner=3, max_consumers=2)

    def published(self):
        ticket = self.bank.reserve(2, 3)
        self.bank.begin_fill(ticket, Completion(True))
        self.assertTrue(self.bank.mark_ready(ticket))
        self.bank.publish(ticket)
        return ticket

    def test_observational_reap_does_not_consume_live_fill_completion(self):
        ticket = self.bank.reserve(1, 1)
        event = Completion()
        self.bank.begin_fill(ticket, event)
        self.assertEqual(self.bank.reap(), "filling")
        event.done = True
        self.assertEqual(self.bank.reap(), "filling")
        self.assertIs(self.bank._writer, event)
        self.assertTrue(self.bank.mark_ready(ticket))
        self.bank.publish(ticket)
        self.assertEqual(self.bank.state, "published")

    def test_last_release_preserves_residency_until_explicit_retire(self):
        ticket = self.published()
        lease = self.bank.acquire(ticket)
        self.bank.release(lease, Completion(True))
        self.assertEqual(self.bank.reap(), "published")
        again = self.bank.acquire(ticket)
        self.bank.release(again, Completion(True))
        self.bank.retire(ticket)
        self.assertEqual(self.bank.state, "retired")
        self.assertIsNone(self.bank.ticket)

    def test_owner_and_stale_ticket_are_rejected(self):
        with self.assertRaises(ValueError):
            self.bank.reserve(1, 1, owner=9)
        ticket = self.published()
        with self.assertRaisesRegex(RuntimeError, "stale"):
            self.bank.acquire((0, 2, 3))
        self.assertEqual(self.bank.ticket, ticket)

    def test_late_writer_and_cancel_pin_bank(self):
        event = Completion()
        ticket = self.bank.reserve(1, 1, retained=(object(), ))
        self.bank.begin_fill(ticket, event)
        self.assertFalse(self.bank.mark_ready(ticket))
        with self.assertRaises(RuntimeError):
            self.bank.publish(ticket)
        self.bank.cancel(ticket)
        self.assertEqual(self.bank.state, "filling")
        self.assertTrue(self.bank._retained)
        with self.assertRaises(RuntimeError):
            self.bank.reserve(2, 2)
        with self.assertRaises(RuntimeError):
            self.bank.mark_ready(ticket)
        event.done = True
        self.assertEqual(self.bank.reap(), "retired")
        self.assertEqual(self.bank._retained, ())

    def test_multiple_consumers_and_late_completion_block_retirement(self):
        ticket = self.published()
        first, second = self.bank.acquire(ticket), self.bank.acquire(ticket)
        event = Completion()
        self.bank.release(first, event)
        self.bank.retire(ticket)
        self.bank.release(second, Completion(True))
        self.assertEqual(self.bank.reap(), "consumed")
        self.assertEqual(self.bank.consumer_count, 1)
        with self.assertRaises(RuntimeError):
            self.bank.reserve(3, 4)
        with self.assertRaises(RuntimeError):
            self.bank.acquire(ticket)
        event.done = True
        self.assertEqual(self.bank.reap(), "retired")

    def test_double_release_cannot_release_another_reader(self):
        ticket = self.published()
        first, second = self.bank.acquire(ticket), self.bank.acquire(ticket)
        self.bank.release(first, Completion(True))
        with self.assertRaises(RuntimeError):
            self.bank.release(first, Completion(True))
        self.bank.retire(ticket)
        self.assertEqual(self.bank.consumer_count, 1)
        self.bank.release(second, Completion(True))
        self.assertEqual(self.bank.reap(), "retired")

    def test_aba_same_version_and_epoch_have_distinct_tickets(self):
        old = self.published()
        self.bank.retire(old)
        new = self.bank.reserve(2, 3)
        self.assertNotEqual(new, old)
        for action in (self.bank.mark_ready, self.bank.publish, self.bank.cancel):
            with self.assertRaisesRegex(RuntimeError, "stale"):
                action(old)
        self.assertEqual(self.bank.state, "reserved")

    def test_queue_full_has_no_state_mutation(self):
        ticket = self.published()
        self.bank.acquire(ticket)
        second = self.bank.acquire(ticket)
        with self.assertRaisesRegex(RuntimeError, "queue full"):
            self.bank.acquire(ticket)
        self.bank.release(second, Completion())
        with self.assertRaisesRegex(RuntimeError, "queue full"):
            self.bank.acquire(ticket)
        self.assertEqual(self.bank.consumer_count, 2)

    def test_query_failure_keeps_handles_and_storage_pinned(self):
        ticket = self.bank.reserve(1, 1, retained=(object(), ))
        event = Completion(fail=True)
        self.bank.begin_fill(ticket, event)
        with self.assertRaisesRegex(RuntimeError, "query failed"):
            self.bank.cancel(ticket)
        self.assertIs(self.bank._writer, event)
        self.assertTrue(self.bank._retained)
        with self.assertRaises(RuntimeError):
            self.bank.reserve(2, 2)

    def test_no_publish_before_completion_and_no_cancel_after_publish(self):
        ticket = self.bank.reserve(1, 1)
        with self.assertRaises(RuntimeError):
            self.bank.publish(ticket)
        self.bank.begin_fill(ticket, Completion(True))
        self.bank.mark_ready(ticket)
        self.bank.publish(ticket)
        with self.assertRaises(RuntimeError):
            self.bank.cancel(ticket)

    def test_repeated_retirement_has_bounded_resources(self):
        for version in range(100):
            ticket = self.bank.reserve(version, version)
            self.bank.begin_fill(ticket, Completion(True))
            self.bank.mark_ready(ticket)
            self.bank.publish(ticket)
            lease = self.bank.acquire(ticket)
            self.bank.release(lease, Completion(True))
            self.bank.retire(ticket)
            self.assertEqual(self.bank.consumer_count, 0)
            self.assertEqual(self.bank._retained, ())
            self.assertIsNone(self.bank._writer)


class PrefetchColdFillTest(unittest.TestCase):

    def test_cold_fill_reaches_the_base_selector(self) -> None:
        # The base selector starts by checking its IPC owner, so a closed owner
        # proves the call landed there rather than in the subclass refusal.
        cache = bare(cache_module.GPUReplicaPrefetchCache)
        with self.assertRaises(RuntimeError) as caught:
            cache_module.GPUReplicaPrefetchCache._select_admission_for_mask(cache, None, None, None, None)
        self.assertIn("IPC owner is closed", str(caught.exception))

    def test_the_steady_state_path_still_refuses(self) -> None:
        cache = bare(cache_module.GPUReplicaPrefetchCache)
        with self.assertRaises(RuntimeError) as caught:
            cache_module.GPUReplicaPrefetchCache.select_admission(cache)
        self.assertIn("globally ready residents", str(caught.exception))

    def test_the_current_demand_cache_is_unchanged(self) -> None:
        cache = bare(cache_module.GPUReplicaCache)
        with self.assertRaises(RuntimeError) as caught:
            cache_module.GPUReplicaCache._select_admission_for_mask(cache, None, None, None, None)
        self.assertIn("IPC owner is closed", str(caught.exception))

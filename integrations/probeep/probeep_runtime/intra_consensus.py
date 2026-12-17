"""Arm an optional local normal-dispatch trial only after an all-rank home result.

This is transport state, not a routing decision. Reference ownership is deliberately
limited to one immutable, non-explicitly-destroyed DeepEP buffer per EP process
group. A new group must bootstrap separately. Only the serial eager forward calls
these methods; any driver/native failure after submission is terminal.
"""
import os
import secrets
import weakref
from pathlib import Path

import torch
import torch.distributed as dist

from . import host_min, once_home

_groups = weakref.WeakKeyDictionary()


def _host():
    try:
        boot = bytes.fromhex(Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-', ''))
        if len(boot) != 16:
            return [0] * 6
        return [int.from_bytes(boot[i:i + 4], 'little') for i in range(0, 16, 4)
                ] + [os.stat('/proc/self/ns/ipc').st_ino, os.stat('/proc/self/ns/pid').st_ino]
    except (OSError, ValueError):
        return [0] * 6


def for_group(control, data):
    # Eligibility to *participate* is a PG property. All other conditions,
    # including the local hook ABI, live mode, IDs and shape, are vote inputs.
    if (not dist.is_initialized() or not isinstance(data, dist.ProcessGroup) or not isinstance(control, dist.ProcessGroup)
            or data is control):
        return None
    world = dist.get_world_size(control)
    if (not once_home.native_world_supported(world) or str(dist.get_backend(control)).lower() != 'gloo'):
        return None
    # The same Gloo group can coordinate distinct native EP communicators.
    # Its cache must never lend an armed buffer/nonce to a different one.
    by_data = _groups.get(control)
    if by_data is None:
        by_data = _groups[control] = weakref.WeakKeyDictionary()
    state = by_data.get(data)
    if state is None:
        state = by_data[data] = State()
    return state


def static_server():
    try:
        from sglang.srt.server_args import get_global_server_args
        a = get_global_server_args()
        return (a.disable_overlap_schedule is True and a.enable_two_batch_overlap is False and a.enable_single_batch_overlap is False
                and a.elastic_ep_backend is None and a.enable_eplb is False and a.enable_memory_saver is False
                and a.speculative_algorithm is None)
    except (ImportError, AttributeError, RuntimeError):
        return False


def lifetime_safe(owner):
    if owner is None:
        return False
    b, rt = owner.buffer, owner.runtime
    # This verified vendor Buffer owns its communicator by reference count.
    # Explicit destruction APIs can invalidate IPC mappings despite a strong
    # Python reference. Such buffer lifetimes are not eligible for pinning.
    return (getattr(b, 'runtime', None) is rt and not getattr(b, 'explicitly_destroy', False)
            and ((not callable(getattr(b, 'destroy', None)) and not callable(getattr(rt, 'destroy', None))) or
                 (callable(getattr(rt, 'pin_probeep_home', None)) and callable(getattr(rt, 'can_pin_probeep_home', None))
                  and rt.can_pin_probeep_home())) and callable(getattr(rt, 'is_available', None)) and rt.is_available())


class State:

    def __init__(self):
        self.pid = os.getpid()
        self.owner = None
        self.nonce = 0
        self.attempt = 0
        self.armed = False
        self.disabled = False
        self.busy = False
        self.unpriced_capable = None  # unknown until the group bootstrap vote

    def _check(self):
        if self.pid != os.getpid() or self.busy:
            raise RuntimeError('inherited or concurrent native EP trial')

    def trial(self, current, impl, ctx, ids, batch, layer, alignment, *, cold_pool=False, unpriced=False):
        self._check()
        if not self.armed:
            raise RuntimeError('native EP trial has no group-wide arm')
        if unpriced and self.unpriced_capable is not True:
            raise RuntimeError('structural HOME was not armed by the full group')
        self.attempt += 1
        if self.attempt >= 1 << 64:
            raise RuntimeError('native EP attempt counter exhausted')
        # An exception is not a veto; poison before calling the device. Never
        # retry a different collective after an ambiguous native submission.
        self.busy = True
        self.armed = False
        receipt = once_home.submit_intra(self.owner,
                                         current,
                                         impl,
                                         ctx,
                                         ids,
                                         batch,
                                         layer,
                                         alignment,
                                         group_nonce=self.nonce,
                                         attempt=self.attempt,
                                         cold_pool=cold_pool,
                                         **({
                                             'unpriced': True
                                         } if unpriced else {}))
        self.busy = False
        self.armed = (receipt is not None)
        return receipt

    def after_home(self, group, offer, batch, layer, *, unpriced=False):
        self._check()
        if self.disabled or self.armed:
            return
        owner = offer()
        if self.owner is not None:
            # Re-arm the *same* pinned communicator only, after another current
            # all-rank home verdict. A mismatch disables this PG; do not mix a
            # new Buffer with peers pinned to an older IPC exchange.
            value = torch.tensor([int(owner is self.owner)], dtype=torch.int64, device='cpu')
            host_min.submit(value, group).wait()
            self.armed = bool(value.item())
            self.disabled = not self.armed
            return
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        host = _host()
        valid = (static_server() and lifetime_safe(owner) and len(owner.signature) == 11 and type(batch) is int and 0 <= batch < 1 << 63
                 and type(layer) is int and 0 <= layer < 1 << 63)
        signature = list(owner.signature) if valid else [0] * 11
        # Typed, fixed width across local ability/dissent. Namespace, group
        # order and exact geometry are checked together, not hashed or guessed.
        # Keep the ABI row width fixed; any mixed capability must dissent.
        cap = (int(callable(getattr(owner.runtime, 'pin_probeep_home', None))) |
               (2 * int(getattr(owner.runtime, 'supports_cold_pool_home', False) is True)) |
               (4 * int(getattr(owner.runtime, 'supports_unpriced_home', False) is True))) if valid else 0
        row = torch.tensor([
            int(valid), rank,
            os.getpid(),
            secrets.randbits(62) + 1 if rank == 0 else 0, *host, *signature, cap, batch if valid else 0, layer if valid else 0
        ],
                           dtype=torch.int64,
                           device='cpu')
        peers = [torch.empty_like(row) for _ in range(world)]
        dist.all_gather(peers, row, group=group)
        rows = [x.tolist() for x in peers]
        first = rows[0]
        ok = (any(first[4:8]) and first[3] > 0 and first[10] == world and len({x[2]
                                                                               for x in rows}) == world
              and all(x[0] == 1 and x[1] == i and x[4:] == first[4:] for i, x in enumerate(rows)))
        if rank == 0:
            print('SGLANG_INTRA_NATIVE_ARM', 'ready' if ok else 'unavailable', 'world', world, 'offers', [x[0] for x in rows], flush=True)
        self.unpriced_capable = bool(ok and first[-3] & 4)
        if unpriced and not self.unpriced_capable:
            return  # old/unavailable native: use the exact ordinary gate, do not pin
        if not ok:
            self.disabled = True
            return
        # The native pin makes raw destroy fail while the Python receipt owns the buffer.
        # Vote even if one local pin fails: peers must never enter distinct collectives.
        pin = getattr(owner.runtime, 'pin_probeep_home', None)
        if callable(pin):
            try:
                pinned = int(pin() is True)
            except RuntimeError:
                pinned = 0
            status = torch.tensor([pinned], dtype=torch.int64, device='cpu')
            host_min.submit(status, group).wait()
            if not status.item():
                self.disabled = True
                raise RuntimeError('collective HOME lifetime pin failed')
        self.owner = owner
        self.nonce = first[3]
        self.armed = True

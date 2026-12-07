"""A same-host CPU MIN for ordered, bounded-width header votes.

One explicitly identified Gloo group owns this transport. Bootstrap is itself
collective. A vote error after activation is terminal, never a reason to issue
another collective. This is not a fence for pending work on other transports.
"""
import ctypes as C
from datetime import timedelta
import functools
import hashlib
import mmap
import os
from pathlib import Path
import secrets
import stat
import tempfile
import threading
import time
import weakref

import torch
import torch.distributed as dist

_NS = 1_000_000_000
_ROOT = '/dev/shm'
_PREFIX = '.probeep-min-'
_NAME_BYTES = 24
_GLOO = object()
_groups = weakref.WeakKeyDictionary()
_registry_lock = threading.Lock()
_parent_groups = weakref.WeakSet()


@functools.lru_cache(maxsize=1)
def _load_native():
    path = Path(__file__).resolve().parent.parent / 'host_vote.so'
    digest = hashlib.sha256(path.read_bytes()).digest()
    lib = C.CDLL(str(path))
    lib.vote_size.argtypes = [C.c_uint, C.c_uint]
    lib.vote_size.restype = C.c_size_t
    lib.vote_init.argtypes = [C.c_void_p, C.c_size_t, C.c_uint64, C.c_uint, C.c_uint]
    signature = [C.c_void_p, C.c_uint64, C.c_int, C.c_int64, C.c_void_p, C.c_uint, C.c_uint64]
    lib.vote_submit.argtypes = signature
    lib.vote_wait.argtypes = signature
    return lib, digest


def _child():
    # Never join either parent's native mapping or its Gloo communicator from
    # a forked child. Independently created groups in the child remain eligible.
    global _groups, _parent_groups, _registry_lock
    _parent_groups = weakref.WeakSet([*_parent_groups, *_groups])
    _groups = weakref.WeakKeyDictionary()
    _registry_lock = threading.Lock()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_child)


def _checked_stat(fd, size):
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.geteuid() or info.st_nlink != 1
            or info.st_size != size):
        raise ValueError('invalid local collective mmap')
    return (info.st_dev, info.st_ino)


def _words(data):
    return [int.from_bytes(data[i:i + 4], 'little') for i in range(0, len(data), 4)]


def _gather(row, group, world):
    t = torch.tensor(row, dtype=torch.int64, device='cpu')
    out = [torch.empty_like(t) for _ in range(world)]
    # This bootstrap already runs on the incumbent Gloo group with its own
    # configured timeout; an arbitrary shorter local timeout can break startup.
    dist.all_gather(out, t, group=group)
    return [v.tolist() for v in out]


def _timeout_ns(group):
    try:
        opts = group._get_backend(torch.device('cpu')).options
        value = opts._timeout
        if not isinstance(value, timedelta):
            return 0
        ns = ((value.days * 86400 + value.seconds) * 1000000 + value.microseconds) * 1000
        return ns if 0 < ns < (1 << 63) - time.monotonic_ns() else 0
    except (AttributeError, TypeError, RuntimeError, OverflowError):
        return 0


def _bootstrap(group):
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    cap = max(32, world + 12)
    timeout_ns = _timeout_ns(group)
    # protocol, world, capacity, uid, boot UUID, pid/time namespace, native digest
    prefix = [0] * 18
    offer = [0] * (5 + _NAME_BYTES)
    lib = mapping = filename = None
    fd = None
    ident = None
    selected = False
    try:
        try:
            lib, digest = _load_native()
            boot = bytes.fromhex(Path('/proc/sys/kernel/random/boot_id').read_text().strip().replace('-', ''))
            if len(boot) != 16 or len(digest) != 32:
                raise ValueError('invalid host identity')
            # Include timeout policy in the fixed-size identity. Keep both
            # bootstrap exchanges wire-compatible even when versions dissent.
            digest = hashlib.sha256(digest + timeout_ns.to_bytes(8, 'little')).digest()
            prefix = [
                2, world, cap,
                os.geteuid(), *_words(boot),
                os.stat('/proc/self/ns/pid').st_ino,
                os.stat('/proc/self/ns/time').st_ino, *_words(digest)
            ]
            size = lib.vote_size(world, cap)
            if not size:
                raise ValueError('unsupported native dimensions')
            if rank == 0:
                fd, filename = tempfile.mkstemp(prefix=_PREFIX, dir=_ROOT)
                os.fchmod(fd, 0o600)
                os.ftruncate(fd, size)
                ident = _checked_stat(fd, size)
                suffix = os.path.basename(filename)[len(_PREFIX):].encode('ascii')
                if not 1 <= len(suffix) <= _NAME_BYTES:
                    raise ValueError('invalid local basename')
                nonce = secrets.randbits(62) + 1
                mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                ptr = C.addressof(C.c_char.from_buffer(mapping))
                if lib.vote_init(ptr, size, nonce, world, cap):
                    raise ValueError('unsupported native initialization')
                offer = [size, nonce, *ident, len(suffix), *suffix, *([0] * (_NAME_BYTES - len(suffix)))]
        except (OSError, AttributeError, ValueError, OverflowError):
            prefix[0] = 0
        rows = _gather([*prefix, rank, os.getpid(), *offer], group, world)
        # Every rank reads the same transcript. Never use a peer-supplied path.
        eligible = (rows[0][0] == 2 and all(r[:18] == rows[0][:18] and r[18] == i for i, r in enumerate(rows))
                    and len({r[19]
                             for r in rows}) == world)
        ready = False
        if eligible:
            try:
                sz, nonce, dev, ino, length, *chars = rows[0][20:]
                if (sz != size or nonce <= 0 or not 1 <= length <= _NAME_BYTES or any(chars[length:])
                        or any(n not in b'abcdefghijklmnopqrstuvwxyz0123456789_' for n in chars[:length])):
                    raise ValueError('invalid typed segment descriptor')
                if rank != 0:
                    basename = _PREFIX + bytes(chars[:length]).decode('ascii')
                    fd = os.open(os.path.join(_ROOT, basename), os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
                    if _checked_stat(fd, size) != (dev, ino):
                        raise ValueError('different shared inode')
                    mapping = mmap.mmap(fd, size, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
                ready = mapping is not None
            except (OSError, ValueError, OverflowError):
                pass
        votes = _gather([int(ready and timeout_ns > 0)], group, world)
        if not all(v == [1] for v in votes):
            return _GLOO
        state = _Shared(lib, mapping, nonce, rank, cap, timeout_ns)
        selected = True
        return state
    finally:
        if fd is not None:
            os.close(fd)
        if filename is not None:
            try:
                s = os.lstat(filename)
                if ident is None or (s.st_dev, s.st_ino) == ident:
                    os.unlink(filename)
            except FileNotFoundError:
                pass
        if mapping is not None and not selected:
            mapping.close()


class _Work:
    probeep_transport = 'shm'

    def __init__(self, state, fields, gen, end):
        self.state, self.fields, self.gen, self.end = state, fields, gen, end
        self.done = False

    def wait(self, timeout=None):
        state = self.state
        if os.getpid() != state.pid:
            raise RuntimeError('inherited host MIN Work')
        with state.lock:
            if self.done:
                return True
            end = self.end
            if timeout is not None and timeout.total_seconds() > 0:
                end = min(end, time.monotonic_ns() + int(timeout.total_seconds() * _NS))
            state._finish(self, end)
            return True


class _Shared:

    def __init__(self, lib, mapping, nonce, rank, cap, timeout_ns):
        self.timeout_ns = timeout_ns
        self.lib, self.mapping, self.nonce, self.rank, self.cap = lib, mapping, nonce, rank, cap
        self.ptr = C.addressof(C.c_char.from_buffer(mapping))
        self.pid = os.getpid()
        self.generation = 0
        self.lock = threading.Lock()
        self.pending = None
        self.error = None

    def _check(self, code):
        if code:
            self.error = f'host MIN failed on rank {self.rank}: errno={code} ({os.strerror(code)})'
            raise RuntimeError(self.error)

    def _finish(self, work, end):
        if self.error:
            raise RuntimeError(self.error)
        if self.pending is not work:
            raise RuntimeError('host MIN receipt lost its owner')
        self._check(self.lib.vote_wait(self.ptr, self.nonce, self.rank, work.gen, work.fields.data_ptr(), work.fields.numel(), end))
        work.done = True
        self.pending = None

    def submit(self, fields):
        if self.pid != os.getpid():
            raise RuntimeError('inherited host MIN state')
        end = time.monotonic_ns() + self.timeout_ns
        with self.lock:
            if self.error:
                raise RuntimeError(self.error)
            # Some clients enqueue another generation before explicitly waiting
            # for the old result. Drain our own work only, retaining its result.
            if self.pending is not None:
                self._finish(self.pending, self.pending.end)
            valid = (fields.device.type == 'cpu' and fields.dtype == torch.int64 and fields.is_contiguous() and fields.ndim == 1
                     and 0 < fields.numel() <= self.cap)
            gen = self.generation
            self._check(
                self.lib.vote_submit(self.ptr, self.nonce, self.rank, gen,
                                     fields.data_ptr() if valid else None,
                                     fields.numel() if valid else 0, end))
            work = _Work(self, fields, gen, end)
            self.pending = work
            self.generation += 1
            return work


class _Selection:

    def __init__(self):
        self.lock = threading.Lock()
        self.transport = None
        self.error = None


def submit(fields, group):
    """Asynchronous signed int64 MIN in-place; group choices are permanent."""
    if group is not None and isinstance(group, dist.ProcessGroup) and group in _parent_groups:
        raise RuntimeError('inherited process group cannot be used for host MIN')
    if (group is None or not dist.is_initialized() or not isinstance(group, dist.ProcessGroup) or dist.get_backend(group) != 'gloo'):
        return dist.all_reduce(fields, op=dist.ReduceOp.MIN, group=group, async_op=True)
    with _registry_lock:
        selection = _groups.get(group)
        if selection is None:
            selection = _groups[group] = _Selection()
    if selection.transport is None:
        with selection.lock:
            if selection.error:
                raise RuntimeError(selection.error)
            if selection.transport is None:
                try:
                    selection.transport = _bootstrap(group)
                except Exception as exc:
                    selection.error = f'host MIN bootstrap failed: {exc}'
                    raise
    if selection.transport is _GLOO:
        return dist.all_reduce(fields, op=dist.ReduceOp.MIN, group=group, async_op=True)
    return selection.transport.submit(fields)

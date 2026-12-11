"""Validate the native normal-admission ABI and its declared numerical domain."""

import math
import marshal
import pickle
from collections import OrderedDict
from functools import wraps
from types import ModuleType
from typing import Callable


def require_normal_search(extension: ModuleType) -> Callable:
    if (type(getattr(extension, "cpu_search_abi", None)) is not int or extension.cpu_search_abi != 1
            or not callable(getattr(extension, "run_normal_disjoint_search", None))):
        raise RuntimeError("normal admission requires planner CPU search ABI 1; rebuild the planner")
    return extension.run_normal_disjoint_search


def require_group_search(extension: ModuleType) -> Callable:
    if (type(getattr(extension, "cpu_group_search_abi", None)) is not int or extension.cpu_group_search_abi != 1
            or not callable(getattr(extension, "run_normal_group_search", None))):
        raise RuntimeError("group admission requires planner CPU group search ABI 1; rebuild the planner")
    return extension.run_normal_group_search


_UNCACHEABLE = object()


def _is_host_search_input(value, active):
    """Reject custom serialization hooks and cycles without reading devices."""
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return True
    if kind not in (dict, list, tuple):
        return False
    address = id(value)
    if address in active:
        return False
    active.add(address)
    try:
        if kind is dict:
            return all(_is_host_search_input(key, active) and _is_host_search_input(item, active) for key, item in value.items())
        return all(_is_host_search_input(item, active) for item in value)
    finally:
        active.remove(address)


def _search_key(value):
    """Encode exact builtin types/order/float bits without a tagged tuple tree."""
    if not _is_host_search_input(value, set()):
        return _UNCACHEABLE
    # No objects with serialization hooks reach this boundary. Keys are never
    # deserialized; protocol 5 preserves signed zero and container distinctions.
    return pickle.dumps(value, protocol=5)


class _NormalAdmissionSearchCache:
    """Bound pure host-search reuse to the owning model forward."""

    def __init__(self):
        self.entries = OrderedDict()
        self.hits = self.misses = 0

    def run(self, search, key, payload):
        key = id(search), key
        entry = self.entries.get(key)
        if entry is not None:
            self.hits += 1
            self.entries.move_to_end(key)
            # The blob is produced below, inside this forward, solely from
            # plain numeric/sequence/mapping results. Never read external data.
            return marshal.loads(entry[1])
        self.misses += 1
        result = search(payload)
        # Retain the callable as well: its identity cannot be recycled while
        # this entry exists. Neither callers nor later layers own this copy.
        if not _is_host_search_input(result, set()):
            return result
        self.entries[key] = search, marshal.dumps(result, 4)
        if len(self.entries) > 64:
            self.entries.popitem(last=False)
        return result

    def report(self):
        return dict(scope="current_model_forward_pure_host_search",
                    hits=self.hits,
                    misses=self.misses,
                    entries=len(self.entries),
                    capacity=64)


def configure_admission(runtime, costs, extension, *, cache_provider=None):
    """Commit the calibrated costs and their required backend together.

    The serving adapter validates its profile after transfer-bank setup, so
    construction with no costs is not the last admission configuration point.
    Validate before either write to keep a rejected ABI from partially arming it.
    """
    search = require_normal_search(extension) if costs is not None else None

    def cached_search(native_search):
        if native_search is None or cache_provider is None:
            return native_search

        @wraps(native_search)
        def search(payload, *args, **kwargs):
            if args or kwargs:
                return native_search(payload, *args, **kwargs)
            owner = cache_provider()
            if owner is None:
                return native_search(payload)
            key = _search_key(payload)
            if key is _UNCACHEABLE:
                return native_search(payload)
            cache = owner.admission_search_cache
            if cache is None:
                cache = owner.admission_search_cache = _NormalAdmissionSearchCache()
            return cache.run(native_search, key, payload)

        def price_local(selector, *args, **kwargs):
            owner = cache_provider()
            if owner is None:
                return selector(*args, **kwargs, native_search=search)
            encoded = _search_key((args, kwargs))
            if encoded is _UNCACHEABLE:
                return selector(*args, **kwargs, native_search=search)
            # Keep the callable itself, not merely its id. Results contain
            # only the pure price decision, never a layer's cache transaction.
            key = (native_search, selector, encoded)
            saved = getattr(owner, "local_selector_quote", None)
            if saved is not None and saved[0] == key:
                return marshal.loads(saved[1])
            result = selector(*args, **kwargs, native_search=search)
            owner.local_selector_quote = key, marshal.dumps(result)
            return result

        search.price_local = price_local
        return search

    group_search = None
    if costs is not None and getattr(extension, "cpu_group_search_abi", None) is not None:
        group_search = require_group_search(extension)

    if group_search is not None:
        from .locality_exchange import with_locality_exchange
        group_search = with_locality_exchange(group_search)

    runtime.normal_admission = costs
    runtime.normal_admission_search = cached_search(search)
    runtime.normal_group_admission_search = cached_search(group_search)
    runtime.normal_root_forward_provider = cache_provider if costs is not None else None


def supports_normal_search(expert_counts, *, home_experts, alignment, transfer_mode, rebuild_ms, prefetch_windows_ms, costs, max_transfers,
                           max_admissions):
    """Other declared layouts keep the Python reference, never an import fallback."""
    return (expert_counts is not None and transfer_mode == "disjoint_rounds" and rebuild_ms == 0 and prefetch_windows_ms is None
            and type(home_experts) is int and 0 < home_experts <= 64 and type(alignment) is int and 0 < alignment <= 4096
            and len(expert_counts) // home_experts <= 64 and all(type(value) is int and 0 <= value <= (1 << 31) for value in expert_counts)
            and type(max_transfers) is int and 0 <= max_transfers <= (1 << 31)
            and (max_admissions is None or type(max_admissions) is int and 0 <= max_admissions <=
                 (1 << 31)) and all(value is None or isinstance(value, (int, float)) and math.isfinite(value) and abs(value) <= 1e100
                                    for value in costs))

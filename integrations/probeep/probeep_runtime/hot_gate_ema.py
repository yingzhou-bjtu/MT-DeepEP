"""Tighten-only online calibration for the normal-layout hot gate.

The hot gate decides whether a batch's expert distribution is skewed enough that
ProbeEP's planner is worth entering.  The break-even share depends on the shape
(model_key) and on how many tokens each rank holds, so a single scalar threshold
is wrong by construction; a measured surface is the right shape, but a surface
measured once can still be too optimistic after a scheduler, driver or weight
change.

This module adds the missing feedback path.  It buckets observed batches by
(share bucket, tokens bucket) inside one model_key, keeps an exponential moving
average of the priced gain and of the fixed cost, and raises the threshold for a
bucket whose average gain does not cover its fixed cost.

Invariants, in order of importance:

* it can only ever raise a threshold, never lower one, and never itself admit a
  transfer - admission stays with the GPU selector;
* it never invents a measurement: a bucket is only tightened after it has seen
  enough observations, and the seeds come from the calibration surface;
* it is inert unless explicitly enabled, so enabling it is a deliberate act and
  disabling it restores the measured surface exactly.

The state is plain JSON so it can be written back into the admission profile and
diffed in review.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple
import contextlib

DEFAULT_ALPHA = 0.2
DEFAULT_MIN_SAMPLES = 8
DEFAULT_MARGIN = 1.0


def _bucket(value: float, edges: Iterable[float]) -> str:
    """Return the first edge at or above value, as a stable string key."""
    for edge in edges:
        if value <= edge:
            return str(edge)
    return "inf"


def _is_measurement(value: Any) -> bool:
    """True for a dict that is an EMA bucket, at any nesting depth."""
    return isinstance(value, dict) and any(field in value for field in ("samples", "gain_ema", "fixed_ema", "raised_share_min"))


def _state_leaves(node: Dict[str, object], path: Tuple[str, ...] = ()):
    """Yield (share_key, token_key, path, bucket) for every bucket in a state.

    The shape is `state.<share>.<token>` in older documents and
    `state.<model>.<share>.<token>` in current ones, so the pair is read from the
    two keys immediately above the bucket rather than from fixed positions.
    """
    for key, value in (node or {}).items():
        if not isinstance(value, dict):
            continue
        if _is_measurement(value):
            if path:
                yield path[-1], key, path, value
            continue
        for item in _state_leaves(value, path + (key, )):
            yield item


class HotGateEma:
    """Tighten-only per-bucket threshold feedback."""

    def __init__(self,
                 *,
                 alpha: float = DEFAULT_ALPHA,
                 min_samples: int = DEFAULT_MIN_SAMPLES,
                 margin: float = DEFAULT_MARGIN,
                 share_edges: Optional[List[float]] = None,
                 token_edges: Optional[List[float]] = None):
        self.alpha = float(alpha)
        self.min_samples = int(min_samples)
        self.margin = float(margin)
        self.share_edges = sorted(share_edges or [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 255.0])
        self.token_edges = sorted(token_edges or [1024.0, 2056.0, 8192.0])
        # (model_key, share bucket, tokens bucket) -> state
        self.state: Dict[str, Dict[str, Dict[str, float]]] = {}

    # -- observation -----------------------------------------------------
    def observe(self, model_key: str, *, hot_share: float, tokens_per_rank: float, gain_ms: float, fixed_ms: float) -> Dict[str, float]:
        """Record one priced observation and return the updated bucket."""
        share_key = _bucket(float(hot_share), self.share_edges)
        token_key = _bucket(float(tokens_per_rank), self.token_edges)
        model = self.state.setdefault(model_key, {})
        bucket = model.setdefault(share_key, {})
        entry = bucket.get(token_key)
        if entry is None:
            entry = {"samples": 0, "gain_ema": float(gain_ms), "fixed_ema": float(fixed_ms), "raised_share_min": None}
            bucket[token_key] = entry
        else:
            alpha = self.alpha
            entry["gain_ema"] = ((1.0 - alpha) * entry["gain_ema"] + alpha * float(gain_ms))
            entry["fixed_ema"] = ((1.0 - alpha) * entry["fixed_ema"] + alpha * float(fixed_ms))
        entry["samples"] = int(entry["samples"]) + 1
        return entry

    # -- tightening ------------------------------------------------------
    def tightened_share_min(self, model_key: str, *, hot_share: float, tokens_per_rank: float, surface_share_min: float) -> float:
        """Threshold to apply, never below the calibrated surface.

        A bucket only tightens once its average gain fails to cover the fixed
        cost by ``margin`` and it has ``min_samples`` observations; the raise is
        one step up the share ladder from the bucket it was observed in, which
        keeps the decision explainable as "this much skew was not enough".
        """
        if self.alpha <= 0.0 or self.min_samples <= 0:
            return float(surface_share_min)
        share_key = _bucket(float(hot_share), self.share_edges)
        token_key = _bucket(float(tokens_per_rank), self.token_edges)
        entry = self.state.get(model_key, {}).get(share_key, {}).get(token_key)
        if not entry or entry["samples"] < self.min_samples:
            return float(surface_share_min)
        raised = entry.get("raised_share_min")
        if raised is None and entry["gain_ema"] >= (entry["fixed_ema"] * self.margin):
            # A bucket that has never failed may stay on the surface, but a raise
            # once recorded is permanent: letting a recovering average drop it
            # back would make the threshold oscillate, which is the one thing a
            # tighten-only policy must not do.
            return float(surface_share_min)
        if raised is None:
            try:
                index = self.share_edges.index(float(share_key))
            except ValueError:
                index = len(self.share_edges) - 1
            if index >= len(self.share_edges) - 1:
                # The observation is already in the top rung, so stepping one
                # rung up has nowhere to go and the loop returned the top edge.
                # That made the tighten-only policy unable to ever suppress the
                # shapes it exists for: bs1 skew100 observes a hot share of 256
                # in the last bucket, averages a realized gain of 0 ms against a
                # 2.16 ms cost, and still ran at the surface threshold because
                # 256 < 255 is false.  "This bucket never pays" is a real
                # conclusion, so it is spelled as a threshold no share can reach
                # rather than as the last finite rung.
                # 1e9 is the same "no share qualifies" sentinel the two-stage
                # gate already uses (HOT_MIN_SHARE_LARGE), and unlike inf it
                # survives a JSON round trip through the profile unchanged.
                raised = 1e9
            else:
                raised = self.share_edges[index + 1]
            entry["raised_share_min"] = float(raised)
        return float(max(float(surface_share_min), float(raised)))

    # -- persistence -----------------------------------------------------
    def snapshot(self) -> Dict[str, object]:
        return {
            "alpha": self.alpha,
            "min_samples": self.min_samples,
            "margin": self.margin,
            "share_edges": self.share_edges,
            "token_edges": self.token_edges,
            "state": self.state
        }

    def merge_snapshot(self, document: Dict[str, object]) -> int:
        """Load prior state without ever lowering an existing raise.

        Bucket keys are canonicalised on the way in.  An earlier writer
        serialised them as `"1024.0"` while every lookup buckets with
        `_bucket`, which yields `"1024"`, so a profile written by that writer
        merged into a bucket nothing ever read: `tightened_share_min` returned
        the calibrated surface and the persisted raise of `1e9` was invisible.
        The `loaded_bs1` cell looked identical to the in-cell raise because the
        raise was re-derived live, not because loading was free.

        Depth is handled the same way as spelling, because it caused the same
        silent loss: this writer nests the state three levels deep
        (`state.<model>.<share>.<token>`), and the reader used to require exactly
        that, so a two-level document (`state.<share>.<token>`) merged nothing at
        all and every raise in it disappeared without a message.  Leaves are now
        located by their content, and a two-level document is attached to the
        model it names.  Returns the number of leaves merged, so a caller can
        tell "nothing to load" from "loaded nothing".
        """
        state = (document or {}).get("state") or {}
        if not isinstance(state, dict):
            return 0
        document_model = (document or {}).get("model_key")
        model_hint = document_model if isinstance(document_model, str) else ""
        merged = 0
        for share_key, token_key, path, entry in _state_leaves(state):
            model_key = path[0] if len(path) > 1 else model_hint
            model = self.state.setdefault(model_key, {})
            try:
                share = _bucket(float(share_key), self.share_edges)
                token = _bucket(float(token_key), self.token_edges)
            except (TypeError, ValueError):
                continue
            bucket = model.setdefault(share, {})
            current = bucket.get(token)
            if current is None:
                bucket[token] = dict(entry)
                merged += 1
                continue
            current["samples"] = int(current.get("samples", 0) or 0) + int(entry.get("samples", 0) or 0)
            current["gain_ema"] = min(float(current.get("gain_ema", 0.0) or 0.0), float(entry.get("gain_ema", 0.0) or 0.0))
            current["fixed_ema"] = max(float(current.get("fixed_ema", 0.0) or 0.0), float(entry.get("fixed_ema", 0.0) or 0.0))
            previous = entry.get("raised_share_min")
            if previous is not None:
                current["raised_share_min"] = max(float(previous), float(current.get("raised_share_min") or 0.0))
            merged += 1
        return merged

    def write_profile_if_changed(self, path: str, *, model_key: str) -> bool:
        """Persist immediately after a raise, not only at a clean exit.

        `write_profile` was only called from an `atexit` hook, and every service
        restart in this campaign kills the scheduler, so the raises never reached
        the profile: the file still carried `"state": {}` while a run had proved
        the bs1 bucket unable to pay for 56 consecutive batches.  A restart
        therefore paid the same eight batches over again (~12% of the passes,
        which is the whole distance to the 10% target).  The write is bounded to
        one per distinct raise and can only ever add a stricter threshold.
        """
        # Only the thresholds matter: `samples`/averages change on every batch,
        # so fingerprinting the whole state rewrote the profile on all 973
        # observations of a single cell.  That is file I/O inside the serving
        # loop for no new information.
        raises = {
            model: {
                share: {
                    token: entry.get("raised_share_min")
                    for token, entry in buckets.items()
                }
                for share, buckets in per_share.items()
            }
            for model, per_share in self.state.items()
        }
        fingerprint = json.dumps(raises, sort_keys=True)
        if fingerprint == _LAST_WRITTEN.get("fingerprint"):
            return False
        self.write_profile(path, model_key=model_key)
        _LAST_WRITTEN.update(fingerprint=fingerprint, model_key=model_key)
        return True

    def write_profile(self, path: str, *, model_key: str) -> None:
        """Write the state into an admission profile without touching the cost.

        The write has to be atomic.  Eight EP ranks run this module and the
        runtime calls it from the observation path, so a plain `open(path, "w")`
        lets one rank truncate the file while another is still writing at its own
        offset; the profile was found with a complete document followed by a
        stray tail (`}\n }\n }\n}`), which makes every later load fail with
        "Extra data" and silently discards the measured surface.  Write to a
        temporary file in the same directory and `os.replace` it, so a reader
        either sees the old document or the new one.
        """
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
        table = document.setdefault("hot_gate", {})
        entry = table.setdefault(model_key, {})
        entry["ema"] = {"policy": "tighten-only", **self.snapshot()}
        directory = os.path.dirname(os.path.abspath(path))
        temporary = os.path.join(directory, f".{os.path.basename(path)}.{os.getpid()}.tmp")
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                with contextlib.suppress(OSError):
                    os.unlink(temporary)


_EMA: Optional[HotGateEma] = None
_LAST_WRITTEN: Dict[str, object] = {}


def enabled() -> bool:
    return os.environ.get("PROBEEP_NORMAL_HOT_GATE_EMA", "0") == "1"


def load_persisted(observer, path):
    """Restore the raises a previous run wrote into the profile.

    `write_profile` has always recorded the tightened thresholds, but nothing
    read them back, so every restart began with zero observations and the file
    was a write-only artefact: a bucket that had proven a raise was needed got
    the surface value again on the next service.  Merging is tighten-only by
    construction (`merge_snapshot` keeps the larger raise and the pessimistic
    averages), so a stale or hand-edited file cannot relax anything.
    """
    if not path:
        return 0
    try:
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
    except Exception:
        return 0
    restored = 0
    for model_key, entry in ((document.get("hot_gate") or {}).items()):
        ema = (entry or {}).get("ema") if isinstance(entry, dict) else None
        if isinstance(ema, dict):
            # The model key travels with the document: a two-level state has no
            # model level inside it, and without this hint its buckets would be
            # filed under "" where no lookup ever reads them.
            observer.merge_snapshot(dict(ema, model_key=model_key))
            restored += 1
    return restored


def observer() -> HotGateEma:
    """Process-wide tightener, configured from the environment and prior state."""
    global _EMA
    if _EMA is None:
        _EMA = HotGateEma(alpha=float(os.environ.get("PROBEEP_NORMAL_HOT_GATE_EMA_ALPHA", DEFAULT_ALPHA)),
                          min_samples=int(os.environ.get("PROBEEP_NORMAL_HOT_GATE_EMA_MIN_SAMPLES", DEFAULT_MIN_SAMPLES)),
                          margin=float(os.environ.get("PROBEEP_NORMAL_HOT_GATE_EMA_MARGIN", DEFAULT_MARGIN)))
        restored = load_persisted(_EMA, os.environ.get("PROBEEP_NORMAL_HOT_GATE_TABLE", ""))
        if restored:
            print("SGLANG_NORMAL_HOT_GATE ema_restored " + json.dumps({"entries": restored}), flush=True)
    return _EMA

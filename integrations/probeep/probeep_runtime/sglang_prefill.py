"""Normal-prefill placement with immutable weights; decode stays in SGLang."""

import importlib
import functools
import hashlib
import json
import threading
import math
import os
import sys
import time
import weakref
import tempfile
from copy import copy
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from . import bank_prefix
from . import APPLIED_RUNTIME_ENV
from . import admission_policy, local_pool_price, host_min
from . import flat_certificate, once_home, intra_consensus
from .group_placement import masked_group_impossible
from . import normal_admission
from .prefill_metadata import CrossReadinessMetadata, CountsHostHandoff, PlannerCapacity
from .native_admission import configure_admission
from . import trace
from . import hot_gate_ema
from . import hot_gate_endogenous
from . import hot_gate_key
from . import layer_dump
from . import official_path_trace
from .placement_reuse import (current_batch_placement_execution, BatchPlacementRegistry, normal_root_shape_key,
                              install_model_runner_batch_registration)

_PROBE_FWD_SEEN = {}
_NORMAL_MOE_LAYER_STATE = {}

from .diagnostic_capture import (
    LayerWallSampler,
    arm_profile_once,
    install_gather_audit,
    install_pass_profiler,
    layer_wall_record,
    samples_path as diagnostic_samples_path,
    wall_timing_requested as diagnostic_wall_timing,
)
from .expert_migration import (
    cross_server_collective_mode,
    cross_server_plan_mode,
    install_patched_function,
    install_patched_method,
    may_create_ipc_plane,
    normal_moe_layer_ordinal,
    validate_cross_replica_writer,
    module_names_for_patch,
)

import torch
import torch.distributed as dist


def _tp_cpu_group():
    from sglang.srt.distributed.parallel_state import get_tp_group
    return get_tp_group().cpu_group


def _ep_cpu_group():
    from sglang.srt.distributed.parallel_state import get_moe_ep_group
    group = get_moe_ep_group().cpu_group
    if group is None:
        raise RuntimeError("expert-parallel CPU control group is not initialized")
    return group


from .musa_experts import (
    MusaExpertRuntime,
    retire_normal_data_planes_at_batch_boundary,
    retire_ready_normal_data_planes,
    validate_reuse_metadata_group,
)
from .musa_prefill import HighThroughputExpertRuntime


def _dequantize_checkpoint_weight(weight, scale, name):
    """Convert SGLang's loaded FP8 block weight to a BF16 MATE source bank."""
    if weight.dtype == torch.bfloat16:
        return weight.detach()
    fp8_types = tuple(dtype for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
    ) if dtype is not None)
    if weight.dtype not in fp8_types or scale is None:
        raise ValueError(f"unsupported {name} checkpoint dtype/scale: {weight.dtype}")
    scale = scale.detach()
    if getattr(scale, "format_ue8m0", False):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            raise ValueError(f"{name} uses UE8M0 scale without MUSA float8 support")
        scale = scale.view(e8m0)
    scale = scale.float()
    if scale.shape == weight.shape or scale.numel() == 1:
        # Keep the FP32 temporary bounded to one expert during model init.
        output = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
        for expert in range(weight.shape[0]):
            expert_scale = scale[expert] if scale.shape == weight.shape else scale
            output[expert].copy_((weight[expert].float() * expert_scale).bfloat16())
        return output.contiguous()
    if (scale.ndim == 3 and weight.ndim == 3 and scale.shape[0] == weight.shape[0] and weight.shape[1] % scale.shape[1] == 0
            and weight.shape[2] % scale.shape[2] == 0):
        output = torch.empty(weight.shape, dtype=torch.bfloat16, device=weight.device)
        row_h = weight.shape[1] // scale.shape[1]
        row_w = weight.shape[2] // scale.shape[2]
        for expert in range(weight.shape[0]):
            expanded = scale[expert].repeat_interleave(row_h, dim=0).repeat_interleave(row_w, dim=1)
            output[expert].copy_((weight[expert].float() * expanded).bfloat16())
        return output.contiguous()
    raise ValueError(f"unsupported {name} block scale shape {tuple(scale.shape)} for "
                     f"weight {tuple(weight.shape)}")


def _weight_scale(layer, name):
    for suffix in ("_scale_inv", "_scale"):
        value = getattr(layer, name + suffix, None)
        if value is not None:
            return value
    return None


def _checkpoint_fp8_bank(weight, scale, name, *, contiguous=True):
    """Expose an already block-quantized home bank without requantizing it."""
    if scale is None:
        return None
    fp8_types = tuple(dtype for dtype in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2", None),
    ) if dtype is not None)
    if weight.dtype not in fp8_types:
        return None
    scale = scale.detach()
    if getattr(scale, "format_ue8m0", False):
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is None:
            return None
        scale = scale.view(e8m0)
    if (scale.ndim != 3 or scale.shape[0] != weight.shape[0] or scale.shape[1] != weight.shape[1] // 128
            or scale.shape[2] != weight.shape[2] // 128):
        return None
    packed = weight if weight.dtype == torch.float8_e4m3fn else weight.to(torch.float8_e4m3fn)
    return (packed.contiguous() if contiguous else packed), scale.float().contiguous()


def checkpoint_fp8_weights(layer):
    w13 = layer.w13_weight.detach()
    w2 = layer.w2_weight.detach()
    gate, up = w13.chunk(2, dim=1)
    scale13 = _weight_scale(layer, "w13_weight")
    if scale13 is not None and scale13.ndim == 3 and scale13.shape[1] == w13.shape[1] // 128:
        scale_gate, scale_up = scale13.chunk(2, dim=1)
    else:
        return None
    banks = (
        _checkpoint_fp8_bank(gate, scale_gate, "w13_gate", contiguous=False),
        _checkpoint_fp8_bank(up, scale_up, "w13_up", contiguous=False),
        _checkpoint_fp8_bank(w2, _weight_scale(layer, "w2_weight"), "w2"),
    )
    return banks if all(bank is not None for bank in banks) else None


def model_weights(layer, replicas, *, allow_quant=False):
    if (layer.quant_config is not None and not allow_quant or layer.moe_runner_config.activation != "silu"
            or not layer.moe_runner_config.is_gated):
        raise ValueError("normal prefill adapter requires unquantized gated SiLU")
    if "w13_weight_bias" in layer._parameters or "w2_weight_bias" in layer._parameters:
        raise ValueError("normal prefill adapter does not support expert biases")
    w13 = layer.w13_weight.detach()
    if allow_quant and w13.dtype != torch.bfloat16:
        w13 = _dequantize_checkpoint_weight(w13, _weight_scale(layer, "w13_weight"), "w13")
    gate, up = w13.chunk(2, dim=1)
    gate = gate.contiguous()
    up = up.contiguous()
    del w13
    w2 = layer.w2_weight.detach()
    if allow_quant and w2.dtype != torch.bfloat16:
        w2 = _dequantize_checkpoint_weight(w2, _weight_scale(layer, "w2_weight"), "w2")
    down = w2.contiguous()
    home, intermediate, hidden = gate.shape
    if (gate.dtype != torch.bfloat16 or down.dtype != torch.bfloat16 or down.shape != (home, hidden, intermediate)):
        raise ValueError("unexpected checkpoint expert weight layout")
    if not replicas:
        return [gate, up, down]
    weights = []
    for source in (gate, up, down):
        target = torch.zeros((home + replicas, *source.shape[1:]), dtype=source.dtype, device=source.device)
        target[:home].copy_(source)
        weights.append(target)
    return weights


@dataclass
class _NormalLayoutGateDecision:
    """One layout gate reduction whose scalar is resolved at most once.

    The histogram and all-reduce are submitted on the device before the
    caller decides which executor to enter.  The caller resolves this handle
    once at the layout boundary; later MoE layers use the cached decision and
    never materialize a host scalar of their own.
    """

    work: object
    values: torch.Tensor
    world: int
    batch_value: int
    histogram: torch.Tensor
    stats: tuple
    alignment: int = 1
    diagnostics: dict = field(default_factory=dict)
    _resolved: tuple | None = None
    tokens_consistent: bool = False
    max_rank_rows: int | None = None
    gate_submit: float = 0.0
    group: object = None
    resolve_wait_ms: float | None = None
    gate_done: float | None = None
    early_pack: object = None
    prepare_ms: float = 0.0
    counts: torch.Tensor | None = None
    counts_handoff: CountsHostHandoff | None = None
    snapshot_ms: float | None = None
    cross_readiness: dict | None = None
    masked_group_rejected: bool = False

    flat_hint: tuple | None = None
    after_home: object = None

    def _collective_tighter_vote(self, balanced):
        """True when every rank agrees this batch must skip the planner.

        Every rank that reaches the gate submits exactly one reduction here,
        whatever its local verdict is.  An earlier version returned early for
        rank-local reasons (`balanced`, a missing share, any exception), so when
        those disagreed one rank sat inside an all_reduce its peers never
        entered and the batch hung.  A collective whose participants are chosen
        by local state is a deadlock by construction, so the local verdict is
        expressed as a value, never as control flow.
        """
        if (os.environ.get("PROBEEP_NORMAL_HOT_GATE_EMA_ACT") != "1" or not hot_gate_ema.enabled()):
            return False
        if self.group is None:
            return False
        share = self.diagnostics.get("hot_share") if self.diagnostics else None
        tokens_per_rank = (self.diagnostics.get("tokens_per_rank") if self.diagnostics else None)
        local = 0
        if balanced:
            local = 1
        elif share is None or not tokens_per_rank:
            local = 0
        else:
            try:
                raised = hot_gate_ema.observer().tightened_share_min(self.diagnostics.get("model_key", ""),
                                                                     hot_share=float(share),
                                                                     tokens_per_rank=float(tokens_per_rank),
                                                                     surface_share_min=float(self.diagnostics.get("share_min_used") or 0.0))
                local = 1 if float(share) < float(raised) else 0
                self.diagnostics["share_min_raised"] = raised
            except Exception as error:  # noqa: BLE001 - never fail a batch for this
                self.diagnostics["share_min_raised_error"] = str(error)
                local = 0
        try:
            import torch.distributed as _dist
            vote = torch.tensor([local], dtype=torch.int64, device=self.values.device)
            official_path_trace.collective_submitted("tighter_vote_all_reduce")
            _dist.all_reduce(vote, op=_dist.ReduceOp.MIN, group=self.group)
            agreed = int(vote.item())
        except Exception as error:  # noqa: BLE001
            self.diagnostics["share_min_vote_error"] = str(error)
            return False
        self.diagnostics["share_min_vote"] = agreed
        return agreed == 1

    def resolve(self):
        if self._resolved is None:
            if self.values.ndim != 1 or self.values.numel() not in (6, 7, 8, 9, 10):
                raise ValueError("normal layout gate requires six fields and optionally two geometry bounds")
            if self.snapshot_ms is not None:
                print("SGLANG_NORMAL_GATE_CONTROL_TIMING " +
                      json.dumps(dict(rank=dist.get_rank(), phase="gloo_wait_begin", batch_value=self.batch_value)),
                      flush=True)
            wait_started = __import__("time").perf_counter()
            self.work.wait()
            self.resolve_wait_ms = (__import__("time").perf_counter() - wait_started) * 1000.0
            self.gate_done = (__import__("time").perf_counter() - self.gate_submit) * 1000.0
            values = [int(value) for value in self.values.tolist()]
            if len(values) == 10:
                if values[7] != -69 or self.world != 8 or self.counts is None:
                    raise ValueError("invalid local pricing consensus")
                agreed = values[1] == -values[2] and values[3] >= 0 and values[3] == -values[4]
                self.counts._local_vote_proof = (agreed and values[8] == 1, agreed and values[9] == 1)
                values = values[:7]
            if self.snapshot_ms is not None:
                print("SGLANG_NORMAL_GATE_CONTROL_TIMING " + json.dumps(
                    dict(rank=dist.get_rank(),
                         phase="gloo_wait_done",
                         batch_value=self.batch_value,
                         snapshot_ms=self.snapshot_ms,
                         gloo_wait_ms=self.resolve_wait_ms,
                         payload_bytes=self.values.numel() * 8)),
                      flush=True)
            if values[5] not in (2, 3):
                raise ValueError("normal layout gate requires minmax-v2 payload")
            # The existing MIN carries all-rank agreement for this layer.
            # A mixed vote (2) retains the planner; never use a local hint.
            self.masked_group_rejected = values[5] == 3
            self.max_rank_rows = -values[2]
            self.tokens_consistent = values[1] == self.max_rank_rows
            same_batch = values[3] >= 0 and values[3] == -values[4]
            # One MIN carries an all-rank cheap-path AND and exact min/max
            # bounds for tokens and identity. Negation is safe for the declared
            # nonnegative int64 domain; no square or rank-count product exists.
            if self.flat_hint is not None:
                hint, owner = self.flat_hint
                geometry_agreed = ((len(values) == 8 and values[6] > 0 and values[6] == -values[7])
                                   or (len(values) == 9 and values[7] > 0 and values[7] == -values[8]))
                hint[1] = owner if values[0] == 2 and self.tokens_consistent and same_batch and geometry_agreed else None
            if self.diagnostics:
                # Mode 2 keeps its evidence on the device so the gate never
                # syncs.  Converting it here is a per-batch cost, and a first
                # measurement showed bs1/sk0 at 0.896 against the frozen 0.920
                # with no gate decision change to explain it, so the conversion
                # is opt-in: a run that wants the audit payload pays for it.
                if os.environ.get("PROBEEP_NORMAL_GATE_EVIDENCE") == "1":
                    for _name, _value in list(self.diagnostics.items()):
                        if _name.startswith("endogenous_") and hasattr(_value, "item"):
                            try:
                                self.diagnostics[_name] = _value.item()
                            except Exception:  # noqa: BLE001 - optional
                                self.diagnostics[_name] = None
                self.diagnostics["hot_gate_table_sha256"] = _HOT_GATE_TABLE_SHA256
                # DP idle ranks can have different lengths; only the collective
                # variance may change execution, never this local diagnostic.
                self.diagnostics["tokens_per_rank"] = (values[1] if self.tokens_consistent else None)
                self.diagnostics["token_count_min"] = values[1]
                self.diagnostics["token_count_max"] = self.max_rank_rows
                self.diagnostics["gate_protocol"] = "minmax-v2"
                self.diagnostics["batch_id_min"] = values[3]
                self.diagnostics["batch_id_max"] = -values[4]
                self.diagnostics["tokens_consistent"] = self.tokens_consistent
                local = self.diagnostics.get("tokens_per_rank_local")
                if local is not None and not self.tokens_consistent:
                    self.diagnostics["hot_gate_tokens_mismatch"] = {
                        "local": int(local),
                        "collective_min": values[1],
                        "collective_max": -values[2]
                    }
                try:
                    # The diagnostic is host data. Compute its ratio from one
                    # bulk scalar snapshot so a device reciprocal approximation
                    # cannot change it with the policy's execution backend.
                    share_counts = torch.stack((self.stats[2], self.stats[3])).cpu().tolist()
                    self.diagnostics["hot_share"] = float(share_counts[0]) / max(float(share_counts[1]), 1.0)
                except Exception:
                    self.diagnostics["hot_share"] = None
            balanced = (values[0] >= 1 or not self.tokens_consistent or not same_batch)
            pool_priced = (len(values) in (7, 9) and values[6] == 1 and values[0] >= 1 and self.tokens_consistent and same_batch)
            if pool_priced:
                balanced = False
                if self.diagnostics is not None:
                    self.diagnostics['cold_pool_price_exploration'] = True
                if self.world not in _LOCAL_POOL_PRICE_OBSERVED:
                    _LOCAL_POOL_PRICE_OBSERVED.add(self.world)
                    print("SGLANG_LOCAL_POOL_EXPLORE " +
                          json.dumps(dict(world=self.world, batch=self.batch_value, rows=values[1], scope="planner_only_all_rank_quote")),
                          flush=True)
            voted = self._collective_tighter_vote(balanced)
            if voted:
                balanced = True
            if hot_gate_ema.enabled() and self.diagnostics:
                # Feedback path: observe the priced gain under the share this
                # batch actually had, and let a bucket whose average gain does
                # not cover its fixed cost raise its threshold.  Because the
                # raise only ever makes the decision more conservative, a rank
                # can safely withdraw its own hot vote here without risking a
                # collective mismatch; the AND over ranks still holds.
                try:
                    share = self.diagnostics.get("hot_share")
                    tokens_per_rank = self.diagnostics.get("tokens_per_rank")
                    if share is not None and tokens_per_rank:
                        # Both inputs are predictions. Keep the selector estimate ahead
                        # of the gate bound; neither is a measured timing sample.
                        predicted = getattr(self, "normal_gate_last_predicted_net_ms", None)
                        gain_source = "admission_prediction"
                        if predicted is None:
                            gain_source = "estimate"
                            gain_device = self.diagnostics.get("gain_device")
                            if gain_device is not None:
                                gain_ms = float(gain_device.item())
                            else:
                                gain_routes = self.diagnostics.get("gain_routes")
                                gain_ms = float(gain_routes.item()) * float(self.diagnostics.get("ms_per_route") or 0.0)
                        else:
                            gain_ms = float(predicted)
                        self.diagnostics["gain_ms_source"] = gain_source
                        fixed_ms = float(self.diagnostics.get("fixed_ms") or 0.0)
                        _ensure_ema_profile_hook()
                        observer = hot_gate_ema.observer()
                        observer.observe(self.diagnostics.get("model_key", ""),
                                         hot_share=float(share),
                                         tokens_per_rank=float(tokens_per_rank),
                                         gain_ms=gain_ms,
                                         fixed_ms=fixed_ms)
                        raised = observer.tightened_share_min(self.diagnostics.get("model_key", ""),
                                                              hot_share=float(share),
                                                              tokens_per_rank=float(tokens_per_rank),
                                                              surface_share_min=float(self.diagnostics.get("share_min_used") or 0.0))
                        self.diagnostics["share_min_raised"] = raised
                        # Persist the moment a bucket proves it cannot pay.
                        # Waiting for the exit hook loses the raise to every
                        # restart, which is how a run that had already suppressed
                        # 56 of 64 passes still left `"state": {}` in the profile
                        # and made the next service pay those passes again.
                        written = False
                        # One writer only.  Eight ranks observe the same batch and
                        # all of them would rewrite the same file; concurrent
                        # writers left the profile with a duplicated tail, which
                        # every later load rejects as "Extra data".
                        rank_zero = True
                        try:
                            import torch.distributed as _dist
                            rank_zero = _dist.get_rank() == 0
                        except Exception:  # noqa: BLE001 - single-process is fine
                            rank_zero = True
                        try:
                            if path_used := (_HOT_GATE_TABLE_PATH if rank_zero else None):
                                written = observer.write_profile_if_changed(path_used, model_key=self.diagnostics.get("model_key", ""))
                        except Exception as error:  # noqa: BLE001
                            self.diagnostics["ema_write_error"] = str(error)
                            written = False
                        if written:
                            print("SGLANG_NORMAL_HOT_GATE ema_written " + json.dumps({
                                "path": _HOT_GATE_TABLE_PATH,
                                "reason": "raised_on_observation",
                                "share_min_raised": raised
                            }),
                                  flush=True)
                        # Observing is always safe; *acting* on the observation is
                        # not, because this branch runs per rank and changing
                        # `balanced` here makes one rank leave for the home-slot
                        # path while its peers stay in the planner.  The comment
                        # above claims the AND over ranks still protects that, but
                        # the AND is over the reduced cheap-path flag, a different
                        # quantity - so a rank that withdraws its vote alone still
                        # diverges.  Measured: the bs8 skew100 cell with the raise
                        # acting died in the DeepEP arm with `RuntimeError: DeepEP
                        # error: CPU recv timeout`, i.e. one rank waiting in the
                        # official dispatch while a peer was inside ProbeEP's.
                        # The action therefore stays behind an explicit switch
                        # until the raise is decided by one collective (min over
                        # ranks) instead of per rank.
                        # Acting on this locally sent one rank to the home-slot
                        # path while its peers stayed in the planner; the bs8
                        # skew100 cell died with "DeepEP error: CPU recv timeout"
                        # on the official arm.  The vote is therefore reduced
                        # across ranks below, so either every rank bypasses or
                        # none does.  Nothing is decided from the local value.
                        self.diagnostics["share_min_act"] = os.environ.get("PROBEEP_NORMAL_HOT_GATE_EMA_ACT", "0") == "1"
                except Exception:
                    pass
            self._resolved = (bool(balanced), bool(same_batch), self.histogram, self.stats)
        return self._resolved


# Hot-gate calibration table.  The threshold is a function of the measured
# break-even surface, not a scalar: the same hot share pays at batch size one and
# loses at batch size four, because the padded virtual-slot layout scales with
# tokens per rank.  The table is keyed by a model_key so a different model or a
# different parallelism degree invalidates it automatically and falls back to the
# conservative scalar.
_LOCAL_POOL_PRICE_OBSERVED = set()
_HOT_GATE_TABLE = None
_HOT_GATE_TABLE_PATH = None
_HOT_GATE_TABLE_SHA256 = None
_HOT_GATE_TABLE_REPORTED = False
# Calibration inputs from the current layer's gate probe.  The gate runs on the
# DeepEP impl, while the audit record is built from the ProbeEP runtime that is
# created afterwards, so the values have to survive across that handover.
_LAST_GATE_CALIBRATION = {}
# Which profile key actually served the applied threshold, for the audit.
_LAST_GATE_KEY_USED = {"key": None}
_LAST_GATE_BUCKET = {"key": None, "upto": None, "tokens_per_rank": None, "share_min": None, "missing": False}
# G1 route invariant. Fixed-shape device reductions include count/layer metadata;
# dynamic boolean compaction would synchronize once per MoE layer on MUSA.
# All five scalars are materialised together only at the batch boundary.
_ROUTE_SIG_STATE = {"batch": None, "layers": 0, "acc": None, "acc2": None, "accw": None, "count": 0}


def route_sig_weighted(flat, valid=None):
    """Order-sensitive digest of a layer's routed ids.

    (count, sum, sumsq) is a moment pair: it does not change when the same ids
    arrive in a different order, so it cannot tell two different routing layouts
    apart.  Multiplying by the position and summing does: a permutation changes
    the dot product for any non-constant weight vector.  One extra device
    reduction per layer, still no host read.  With ``valid`` supplied, invalid
    entries of ``flat`` must already be zero; prefix counts preserve exactly
    the original compacted valid-id positions without dynamic indexing.
    """
    if valid is None:
        weights = torch.arange(flat.numel(), dtype=flat.dtype, device=flat.device)
    else:
        weights = valid.to(torch.int64).cumsum(0) - 1
    return (flat * weights).sum()


def route_sig_components(ids):
    """Fixed-shape device statistics; no nonzero, scalar read or host copy."""
    flat = ids.reshape(-1).to(torch.int64)
    if flat.numel() == 0:
        return None
    valid = flat >= 0
    values = flat.masked_fill(~valid, 0)
    count = valid.sum(dtype=torch.int64)
    return (values.sum(), (values * values).sum(), route_sig_weighted(values, valid), count, (count > 0).to(torch.int64))


def route_sig_accumulate(ids):
    """Accumulate device statistics, returning a device count, not a host scalar."""
    parts = route_sig_components(ids)
    if parts is None:
        return None
    total, total_sq, weighted, count, layers = parts
    if _ROUTE_SIG_STATE["acc"] is None:
        _ROUTE_SIG_STATE.update(acc=total, acc2=total_sq, accw=weighted, count=count, layers=layers)
    else:
        _ROUTE_SIG_STATE["acc"] = _ROUTE_SIG_STATE["acc"] + total
        _ROUTE_SIG_STATE["acc2"] = _ROUTE_SIG_STATE["acc2"] + total_sq
        _ROUTE_SIG_STATE["accw"] = _ROUTE_SIG_STATE["accw"] + weighted
        _ROUTE_SIG_STATE["count"] = _ROUTE_SIG_STATE["count"] + count
        _ROUTE_SIG_STATE["layers"] = _ROUTE_SIG_STATE["layers"] + layers
    return _ROUTE_SIG_STATE["count"]


def route_sig_flush(batch_id, variant, rank):
    """Emit and reset the batch route signature."""
    if _ROUTE_SIG_STATE["acc"] is None:
        return None
    base = _ROUTE_SIG_STATE["acc"]
    weighted_known = _ROUTE_SIG_STATE["accw"] is not None
    fields = (base, _ROUTE_SIG_STATE["acc2"], _ROUTE_SIG_STATE["accw"] if weighted_known else torch.zeros_like(base),
              _ROUTE_SIG_STATE["count"], _ROUTE_SIG_STATE["layers"])
    scalars = [
        value if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.int64, device=base.device) for value in fields
    ]
    total, total_sq, weighted, count, layers = map(int, torch.stack(scalars).cpu().tolist())
    if layers == 0:
        _ROUTE_SIG_STATE.update(batch=None, layers=0, acc=None, acc2=None, accw=None, count=0)
        return None
    payload = {
        "batch": batch_id,
        "variant": variant,
        "rank": rank,
        "layers": layers,
        "count": count,
        "sum": total,
        "sumsq": total_sq,
        # Weighted positions still refer to the compacted valid ids per layer.
        "weighted": weighted if weighted_known else None,
    }
    print("SGLANG_NORMAL_ROUTE_SIG " + json.dumps(payload), flush=True)
    _ROUTE_SIG_STATE.update(batch=None, layers=0, acc=None, acc2=None, accw=None, count=0)
    return payload


def hot_gate_model_key(*, world, home, num_experts, intermediate, topk):
    """Identify the shape a calibration table was measured on.

    The route index dtype is deliberately excluded: it is an integer storage
    width, so including it silently invalidated a table measured on the exact
    same model and parallelism.
    """
    return (f"w{world}e{num_experts}h{home}i{int(intermediate)}"
            f"k{int(topk)}")


_HOT_GATE_CARD_NAME = {"value": None}


def _hot_gate_card_name():
    """Cache the MUSA device name; never let a query failure change a decision."""
    if _HOT_GATE_CARD_NAME["value"] is None:
        try:
            _HOT_GATE_CARD_NAME["value"] = torch.musa.get_device_name(0)
        except Exception:
            try:
                _HOT_GATE_CARD_NAME["value"] = torch.cuda.get_device_name(0)
            except Exception:
                _HOT_GATE_CARD_NAME["value"] = ""
    return _HOT_GATE_CARD_NAME["value"]


_HOT_GATE_TABLE_MTIME = None

_HOT_GATE_TABLE_RAW_DIGEST = None
_HOT_GATE_UNCONFIGURED = {"reported": False}
_HOT_GATE_MISSING_REPORTED = set()


def load_hot_gate_table():
    """Read the calibrated hot-gate surface, reloading when the file changes.

    Reloading on mtime is what makes the threshold tunable without a service
    restart: the calibration sweep rewrites this file between cells, and each
    cell must run with exactly the threshold it was launched with.
    """
    global _HOT_GATE_TABLE, _HOT_GATE_TABLE_PATH, _HOT_GATE_TABLE_MTIME
    # Re-read the variable each call.  It used to be captured once, so setting it
    # after any earlier call left the path empty forever and every lookup silently
    # returned the caller's default: a run meant to be calibrated with a typo in
    # the variable looked exactly like one deliberately left uncalibrated.
    configured = os.environ.get("PROBEEP_NORMAL_HOT_GATE_TABLE", "")
    if configured != _HOT_GATE_TABLE_PATH:
        _HOT_GATE_TABLE_PATH = configured
        _HOT_GATE_TABLE_MTIME = None
    if not _HOT_GATE_TABLE_PATH:
        # No surface at all is a decision the audit must show.  Reported once, not
        # per batch, or a 73-call run would bury the log.
        if not _HOT_GATE_UNCONFIGURED["reported"]:
            _HOT_GATE_UNCONFIGURED["reported"] = True
            print("SGLANG_NORMAL_HOT_GATE hot_gate_missing " + json.dumps({
                "reason": "no_table_configured",
                "env": "PROBEEP_NORMAL_HOT_GATE_TABLE"
            }),
                  flush=True)
        return {}
    try:
        mtime = os.stat(_HOT_GATE_TABLE_PATH).st_mtime_ns
    except OSError:
        mtime = None
    # mtime alone is not a reliable change detector.  A rewrite that lands in the
    # same timestamp tick - coarse filesystem granularity, or a sweep that rewrites
    # the surface faster than the clock ticks - leaves mtime identical and the gate
    # keeps serving the previous threshold, which is exactly the "each cell must
    # run with the threshold it was launched with" guarantee.  The surface is a
    # small file read once per batch (not per token), so it is hashed outright.
    try:
        with open(_HOT_GATE_TABLE_PATH, "rb") as handle:
            raw = handle.read()
    except OSError:
        raw = None
    digest = None if raw is None else hashlib.sha256(raw).hexdigest()
    if _HOT_GATE_TABLE_MTIME is not None and digest == _HOT_GATE_TABLE_RAW_DIGEST:
        return _HOT_GATE_TABLE
    _HOT_GATE_TABLE_MTIME = mtime
    globals()["_HOT_GATE_TABLE_RAW_DIGEST"] = digest
    _HOT_GATE_TABLE = {}
    try:
        if raw is None:
            raise OSError("unreadable")
        document = json.loads(raw.decode("utf-8"))
    except Exception as error:  # missing or unreadable table is conservative
        print("SGLANG_NORMAL_HOT_GATE hot_gate_missing " + json.dumps({"path": _HOT_GATE_TABLE_PATH, "error": str(error)}), flush=True)
        return _HOT_GATE_TABLE
    entries = document.get("hot_gate") or {}
    global _HOT_GATE_TABLE_SHA256, _HOT_GATE_TABLE_REPORTED
    _HOT_GATE_TABLE = entries if isinstance(entries, dict) else {}
    _HOT_GATE_TABLE_SHA256 = None
    with suppress(Exception):
        _HOT_GATE_TABLE_SHA256 = hashlib.sha256(json.dumps(document.get("hot_gate") or {}, sort_keys=True).encode()).hexdigest()
    # Report the surface that is actually in force, once, with a digest of the
    # hot_gate section.  Two revisions of this file can carry the same
    # model_key and measured_at while bucketing on different token units, and a
    # run that does not record which one it used cannot be called calibrated.
    if not _HOT_GATE_TABLE_REPORTED and _HOT_GATE_TABLE:
        _HOT_GATE_TABLE_REPORTED = True
        print("SGLANG_NORMAL_HOT_GATE_TABLE " + json.dumps({
            "path": _HOT_GATE_TABLE_PATH,
            "sha256": _HOT_GATE_TABLE_SHA256,
            "mtime_ns": _HOT_GATE_TABLE_MTIME,
            "keys": sorted(_HOT_GATE_TABLE),
            "buckets": {
                key: (value.get("share_min") if isinstance(value, dict) else value)
                for key, value in list(_HOT_GATE_TABLE.items())[:4]
            },
        }),
              flush=True)
    return _HOT_GATE_TABLE


_EMA_PROFILE_HOOK = {"done": False}


def _ensure_ema_profile_hook():
    """Write the tightened thresholds back to the profile at process exit.

    The tighten-only feedback is only useful if it survives the run, but it must
    never rewrite the measured surface while serving: the write happens once, at
    exit, and only appends an `ema` block.  A failure there must not affect
    serving, so it is reported and swallowed.
    """
    if _EMA_PROFILE_HOOK["done"] or not hot_gate_ema.enabled():
        return
    _EMA_PROFILE_HOOK["done"] = True
    import atexit

    def _flush():
        path = _HOT_GATE_TABLE_PATH
        key = _LAST_GATE_KEY_USED.get("key") or _LAST_GATE_CALIBRATION.get("model_key")
        if not path or not key:
            return
        try:
            hot_gate_ema.observer().write_profile(path, model_key=key)
            print("SGLANG_NORMAL_HOT_GATE ema_written " + json.dumps({"path": path, "model_key": key}), flush=True)
        except Exception as error:
            print("SGLANG_NORMAL_HOT_GATE ema_write_failed " + json.dumps({"path": path, "error": str(error)}), flush=True)

    atexit.register(_flush)


def hot_share_available(world, home, num_experts, intermediate, topk) -> bool:
    """Whether the calibrated table carries this shape at all.

    The scalar default is a number measured on shapes that *are* in the table.
    Applying it to a shape that is not there is how a plan that moved nothing
    got admitted on every layer of every request; callers use this predicate to
    switch an unmeasured shape to priced admission instead.
    """
    try:
        key = hot_gate_model_key(world=world, home=home, num_experts=num_experts, intermediate=intermediate, topk=int(topk))
    except Exception:
        return False
    table = load_hot_gate_table()
    return isinstance(table.get(key), dict)


def hot_share_min(model_key, tokens_per_rank, default, *, strict_key=None):
    """Return the calibrated minimum hot share for this shape and batch size.

    Buckets are ordered by tokens per rank; a model_key is required, and anything
    missing falls back to the caller's conservative default and is reported as
    hot_gate_missing so a silent regression cannot hide behind it.

    `strict_key` adds model identity and card type.  It is tried first so a table
    measured on another model or another card cannot be applied by accident, and
    the shape-only key is the fallback for surfaces measured before it existed.
    """
    table = load_hot_gate_table()
    entry = None
    used_key = None
    for candidate in hot_gate_key.candidates(strict=strict_key, legacy=model_key):
        candidate_entry = table.get(candidate)
        if isinstance(candidate_entry, dict):
            entry, used_key = candidate_entry, candidate
            break
    if not isinstance(entry, dict):
        # One line per (reason, key), not per batch: the gate is called for every
        # batch, and 73 identical lines would hide the one that mattered.
        marker = (bool(table), model_key, strict_key)
        # An unconfigured surface is already reported once by the loader; saying
        # it again here in different words only makes the log harder to read.
        if table and marker not in _HOT_GATE_MISSING_REPORTED:
            _HOT_GATE_MISSING_REPORTED.add(marker)
            trace.emit("SGLANG_NORMAL_HOT_GATE hot_gate_missing", {
                "reason": "unknown_key" if table else "table_empty",
                "model_key": model_key,
                "strict_key": strict_key,
                "known": sorted(table)[:3],
            },
                       once=True)
        return float(default)
    buckets = entry.get("share_min") or []
    for bucket in buckets:
        try:
            upto = float(bucket["tokens_per_rank_upto"])
            share = float(bucket["share_min"])
        except (KeyError, TypeError, ValueError):
            continue
        if float(tokens_per_rank) <= upto:
            _LAST_GATE_KEY_USED["key"] = used_key
            # Which bucket answered, and for which token count.  The bucket
            # edges sit right next to the measured token counts (514, 2056), so
            # a unit slip - topk applied twice, or rank-local against collective
            # - silently shifts one bucket and changes the threshold without
            # changing anything visible.  Record the decision, not just its
            # result, so the audit can prove which bucket was used.
            _LAST_GATE_BUCKET.update(key=used_key, upto=upto, missing=False, tokens_per_rank=float(tokens_per_rank), share_min=share)
            return share
    # No bucket covers this token count.  A table measured up to 4096 tokens
    # silently answered the 4112-token cell with the caller's default, so the
    # large-batch cell ran at a threshold nobody recorded.  Fall back the same
    # way, but say so: this is a gap in the surface, not a decision.
    trace.emit("SGLANG_NORMAL_HOT_GATE hot_gate_bucket_missing", {
        "model_key": used_key,
        "tokens_per_rank": float(tokens_per_rank),
        "max_bucket_upto": max((float(bucket.get("tokens_per_rank_upto") or 0) for bucket in buckets), default=None),
        "fallback_share_min": float(default),
    },
               once=True)
    _LAST_GATE_BUCKET.update(key=used_key, upto=None, missing=True, tokens_per_rank=float(tokens_per_rank), share_min=float(default))
    return float(default)


def _normal_gate_control_group(data_group):
    """Validate the existing EP Gloo group's ordered membership once."""
    groups = getattr(_normal_gate_control_group, "groups", None)
    if groups is None:
        groups = _normal_gate_control_group.groups = {}
    key = id(data_group)
    cached = groups.get(key)
    if cached is not None and cached[0] is data_group:
        return cached[1]
    control_group = validate_reuse_metadata_group(data_group, _ep_cpu_group())
    if control_group is None:
        raise RuntimeError("normal layout gate requires the EP Gloo control group")
    # Retain the native data group as well as its id: a new group cannot reuse
    # a retired object's id and inherit that object's membership validation.
    groups[key] = (data_group, control_group)
    return control_group


def _normal_layout_gate(ids,
                        impl,
                        *,
                        batch_id,
                        alignment,
                        intermediate,
                        replica_slots,
                        model="layout_gain",
                        max_ratio=1.75,
                        collect_stats=False,
                        admission_costs=None,
                        cold_cache=False,
                        has_ready_replicas=False,
                        runtime=None,
                        generation=None,
                        layer_id=None,
                        hidden_width=None,
                        bridge_inputs=None,
                        prepare_pack=False,
                        deferred_price=None,
                        unpriced_offer=False):
    """Decide the first layer's normal layout before constructing ProbeEP.

    The histogram is returned so a candidate batch can enter the runtime
    without launching the same histogram kernel a second time.  The default
    decision only detects structural padded-load relief and available overlap;
    exact per-expert placement remains in the GPU admission selector. Priced
    admission gathers global per-source demand once and hands it to that
    selector. The cross Python producer's completed host mirror also owns the
    policy calculation; data-plane histogram and count tensors retain their
    device storage. The six-field decision uses the existing EP Gloo group.
    """
    num_experts = int(impl.num_experts)
    world = int(impl.group.size())
    home = num_experts // world
    control_group = _normal_gate_control_group(impl.group)
    state = (intra_consensus.for_group(control_group, impl.group) if not cross_server_collective_mode() else None)
    on_home = None
    unpriced = admission_costs is None
    # Eligibility is local; agreement on the extended wire contract belongs to
    # the group. Never let a locally ineligible peer silently skip a native vote.
    if (state is not None and not state.disabled and (not unpriced or getattr(state, 'unpriced_capable', None) is not False)):

        def offer():
            allowed = (unpriced_offer
                       if unpriced else admission_costs.get('allow_masked_group_home') if deferred_price is None else deferred_price[0])
            if (not prepare_pack or bridge_inputs is None or allowed is not True or collect_stats or hot_gate_ema.enabled()
                    or os.environ.get('PROBEEP_NORMAL_STAGE_TIMING') == '1' or os.environ.get('PROBEEP_NORMAL_GATE_EVIDENCE') == '1'
                    or os.environ.get('PROBEEP_NORMAL_HOT_GATE_STRICT_KEY') == '1'
                    or os.environ.get('PROBEEP_NORMAL_GATE_MIN_TILES', '1.0') not in ('1', '1.0') or type(generation) is not int
                    or generation < 0 or type(batch_id) is not int or not 0 <= batch_id < 1 << 63 or type(layer_id) is not int
                    or not 0 <= layer_id < 1 << 63):
                return None
            return once_home.intra_owner(impl, bridge_inputs, ids, alignment, previous=state.owner, for_submit=state.armed)

        if state.armed:
            official_path_trace.collective_submitted('layout_intra_native_notify')
            # Certify the existing calibrated cold policy, never price a resident or
            # unmeasured layout as cold. No cutoff is fitted to input length or skew.
            root = current_normal_root_forward()
            cold_pool = False
            if (not unpriced and runtime is None and root is not None and world == 8 and num_experts == 256 and ids.ndim == 2
                    and ids.shape[1] == 8 and os.environ.get('PROBEEP_ADMISSION_PRICING', '1') != '0'
                    and (os.environ.get('PROBEEP_ADMISSION_SCHEME', 'endogenous') or 'endogenous').strip().lower() == 'endogenous'
                    and os.environ.get('PROBEEP_NORMAL_HOT_GATE_STRICT_KEY') != '1' and not hot_gate_ema.enabled()
                    and getattr(state.owner.runtime, 'supports_cold_pool_home', False)):
                shape_key = hot_gate_model_key(world=world, home=home, num_experts=num_experts, intermediate=intermediate, topk=8)
                key = (shape_key, int(ids.shape[0]))
                cache = getattr(root, 'cold_pool_policy', None)
                if cache is None:
                    cache = root.cold_pool_policy = {}
                if key not in cache:
                    # Unknown buckets use floor zero, not a synthetic share default.
                    cache[key] = (hot_share_available(world, home, num_experts, intermediate, 8)
                                  and hot_share_min(shape_key, key[1], 0.0) > 32.0)
                cold_pool = cache[key]
            receipt = state.trial(offer(),
                                  impl,
                                  bridge_inputs,
                                  ids,
                                  batch_id,
                                  layer_id,
                                  alignment,
                                  cold_pool=cold_pool,
                                  **({
                                      'unpriced': True
                                  } if unpriced else {}))
            if receipt is not None:
                return _NormalLayoutGateDecision(work=None,
                                                 values=None,
                                                 world=world,
                                                 batch_value=int(batch_id),
                                                 histogram=None,
                                                 stats=(),
                                                 alignment=int(alignment),
                                                 tokens_consistent=True,
                                                 diagnostics={
                                                     'gate_protocol': 'native_current_layer_once',
                                                     'handoff': receipt,
                                                     'intra_native_home': True
                                                 },
                                                 _resolved=(True, True, None, ()))
            # Unanimous veto: fully reprice exactly as before, no re-arm on the
            # same invocation. Attempt and group cookie survive the veto.
        else:

            def on_home():
                return state.after_home(control_group, offer, batch_id, layer_id, **({"unpriced": True} if unpriced else {}))

    # A native veto returns here on every rank with the attempt already spent.
    # Only now price the original logical IDs; never submit another home trial.
    if deferred_price is not None:
        admission_costs, has_ready_replicas = deferred_price[1]()
    hint = flat_certificate.hint_for(control_group)
    armed = hint[1]
    allow_flat = (admission_costs is not None and admission_costs.get("allow_masked_group_home") is True and runtime is not None
                  and admission_policy.gate_has_resident_replicas(runtime) and not collect_stats and not hot_gate_ema.enabled()
                  and os.environ.get("PROBEEP_NORMAL_GATE_EVIDENCE") != "1" and os.environ.get("PROBEEP_NORMAL_STAGE_TIMING") != "1"
                  and os.environ.get("PROBEEP_NORMAL_HOT_GATE_STRICT_KEY") != "1" and type(alignment) is int and 0 < alignment <= 4096
                  and ids.ndim == 2 and world * ids.numel() < 2**22 and 0 <= int(batch_id) < (1 << 63) - 1)
    owner = None
    if allow_flat and flat_certificate.eligible_shape(ids, generation, layer_id, alignment, world):
        owner = flat_certificate.current_owner(impl, ids, hidden_width, armed)
    if not once_home.usable(bridge_inputs, impl, owner, ids):
        owner = None
    allow_flat = owner is not None
    if armed is not None:
        official_path_trace.collective_submitted("layout_native_shadow_notify")
        handoff = once_home.submit(armed, owner, impl, bridge_inputs, ids, generation, layer_id, alignment)
        flat_certificate.receipt(armed, bool(handoff), owner is armed, ids, generation, layer_id, alignment, batch_id)
        if handoff is not None:
            # Return only this layer. The caller bypasses normal gate/batch
            # latches and starts the original official payload exactly once.
            return _NormalLayoutGateDecision(work=None,
                                             values=None,
                                             world=world,
                                             batch_value=int(batch_id),
                                             histogram=None,
                                             stats=(),
                                             alignment=int(alignment),
                                             diagnostics={
                                                 "gate_protocol": "native_current_layer_once",
                                                 "handoff": handoff
                                             },
                                             _resolved=(True, True, None, ()),
                                             tokens_consistent=True)
    header = None
    fast_home = None
    try_source_proof = False
    rejected_counts = None
    if (admission_costs is not None and world == 8 and num_experts == 256 and not cross_server_collective_mode()
            and ids.device.type == 'musa'):
        # Submit on CPU *before* histogram production, D2H or FP8. All eight
        # ranks enter; a local veto travels in the payload, never in control flow.
        enabled = (admission_costs.get('allow_masked_group_home') is True and not collect_stats and not hot_gate_ema.enabled()
                   and os.environ.get('PROBEEP_NORMAL_STAGE_TIMING') != '1' and os.environ.get('PROBEEP_NORMAL_GATE_EVIDENCE') != '1'
                   and os.environ.get('PROBEEP_NORMAL_HOT_GATE_STRICT_KEY') != '1'
                   and os.environ.get('PROBEEP_NORMAL_GATE_MIN_TILES', '1.0') in ('1', '1.0'))
        ready = (runtime is not None and has_ready_replicas and runtime.home == home and runtime.slots == replica_slots
                 and runtime.normal_alignment == alignment)
        # History chooses only when to inspect this source; every decision
        # still requires the current layer's fresh proof from every rank.
        try_source_proof = (enabled and type(layer_id) is int and 0 <= layer_id < (1 << 63) and ids.numel() < (1 << 19)
                            and getattr(impl, '_ep8_try_source_proof', False))
        if enabled and not ready and type(layer_id) is int and 0 <= layer_id < (1 << 62):
            rejected_counts = local_pool_price.rejected_counts(runtime, layer_id, alignment, home, replica_slots)

        def submit_header(flat_layer=-1, rejected_key=None):
            return local_pool_price.start_ep8_header(control_group,
                                                     batch=int(batch_id),
                                                     rows=int(ids.shape[0]),
                                                     tile=int(alignment),
                                                     eligible=enabled,
                                                     ready=ready,
                                                     previous=getattr(runtime, '_normal_layout_cache_counts', None),
                                                     runtime=runtime,
                                                     flat_layer=flat_layer,
                                                     rejected_key=rejected_key)

        if not try_source_proof and rejected_counts is None:
            header = submit_header()
    # When there is no pending hot-layout header, the immediate consumer needs
    # only current counts. No fixed-capacity ordinal is certified by this path.
    histogram = None
    if (header is None and prepare_pack and admission_costs is not None and ids.device.type == 'musa'
            and not cross_server_collective_mode()):
        count = getattr(runtime, 'gate_live_counts', None)
        if count is not None:
            histogram = count(ids, num_experts)
    fused = None
    if (histogram is None and prepare_pack and admission_costs is not None and world == 8 and num_experts == 256
            and ids.device.type == 'musa' and not cross_server_collective_mode() and runtime is not None):
        fused = runtime.gate_histogram(ids)
    if fused is not None:
        histogram, ordinal_proof = fused
    elif histogram is None:
        routes = ids.reshape(-1).to(torch.int64)
        valid = (routes >= 0) & (routes < num_experts)
        # note (Codex): Fixed-size scatter avoids nonzero and bincount shape readbacks.
        histogram = torch.zeros(num_experts, dtype=torch.int32, device=ids.device)
        histogram.scatter_add_(0, routes.clamp(0, num_experts - 1), valid.to(torch.int32))
    counts = None
    if rejected_counts is not None:
        # A rank-local match cannot select a different collective sequence. Our
        # ordinary header certifies the same old layout and the current local row.
        key = local_pool_price.match_source(runtime, rejected_counts, histogram)
        header = submit_header(-2 - layer_id if key is not None else -1, key)
        if key is not None and local_pool_price.rejected_source_home(header):
            return _NormalLayoutGateDecision(work=None,
                                             values=None,
                                             world=world,
                                             batch_value=int(batch_id),
                                             histogram=histogram,
                                             stats=(),
                                             tokens_consistent=True,
                                             _resolved=(True, True, histogram, ()),
                                             diagnostics={'gate_protocol': 'ep8_current_home'})
    elif try_source_proof:
        flat = local_pool_price.ep8_source_flat(histogram, int(alignment))
        header = submit_header(layer_id if flat else -1)
        if flat and local_pool_price.ep8_source_home(header):
            return _NormalLayoutGateDecision(work=None,
                                             values=None,
                                             world=world,
                                             batch_value=int(batch_id),
                                             histogram=histogram,
                                             stats=(),
                                             tokens_consistent=True,
                                             _resolved=(True, True, histogram, ()),
                                             diagnostics={'gate_protocol': 'ep8_current_home'},
                                             after_home=on_home)
    counts_handoff = None
    pricing_counts = None
    early_pack = None
    pack_ms = 0.0
    cold_bound = None
    cold_bound_applied = None
    cross_readiness = None
    masked_group_rejected = False
    if admission_costs is not None:
        # Own one fixed-size per-source matrix until the runtime consumes it.
        # Pricing a local slice against the full copy price can reject a global
        # hotspot before the planner ever sees its already-gathered demand.
        counts = torch.empty((world, num_experts), dtype=histogram.dtype, device=histogram.device)
        official_path_trace.collective_submitted("layout_counts_all_gather")
        if cross_server_collective_mode() and cross_server_plan_mode() == "python":
            ready_metadata = getattr(impl, "_probeep_cross_readiness_metadata", None)
            if ready_metadata is None:
                ready_metadata = CrossReadinessMetadata(world, num_experts, home, replica_slots - home, ids.device, dist.get_rank())
                impl._probeep_cross_readiness_metadata = ready_metadata
            cross_readiness = ready_metadata.collect(histogram, counts, impl.group, runtime=runtime, source_rows=int(ids.shape[0]))
            pricing_counts = ready_metadata.counts_for_step(counts, epoch=ready_metadata.counts_epoch, source="collect")
            counts_handoff = ready_metadata.export_counts_handoff(counts)
            if (admission_costs.get("allow_masked_group_home") is True and admission_costs.get("owner_group_split") is True):
                masked_group_rejected = masked_group_impossible(
                    pricing_counts, ready_metadata.source_rows_for_step(counts, epoch=ready_metadata.counts_epoch), int(ids.shape[1]),
                    replica_slots - home, int(admission_costs["ranks_per_server"]))
            if runtime is not None:
                runtime._cross_global_ready_experts = cross_readiness
                has_ready_replicas = admission_policy.gate_has_ready_replicas(runtime)
        else:
            dist.all_gather_into_tensor(counts.view(-1), histogram, group=impl.group)
        # This 8x256 matrix is complete. Snapshot once before the existing
        # host MIN instead of launching dozens of reductions on tiny tensors.
        # Native planner/dispatch always receive the original device counts.
        local_host_price = (world == 8 and counts.shape == (8, 256) and not cross_server_collective_mode() and counts.device.type == "musa"
                            and pricing_counts is None)
        if pricing_counts is None:
            pricing_counts = counts.cpu() if local_host_price else counts
        if local_host_price:
            # This gather allocates a fresh tensor; its completed snapshot has
            # exactly the same lifetime as the device-to-runtime handoff.
            counts._probeep_local_snapshot = pricing_counts
            if fused is not None:
                counts._gate_ordinal = ordinal_proof
            if prepare_pack:
                # Counts D2H is complete. GPU input packing can now progress
                # during the CPU price calculation and its subsequent Gloo vote.
                traced = os.environ.get('PROBEEP_NORMAL_STAGE_TIMING') == '1'
                started = __import__('time').perf_counter() if traced else None
                early_pack = once_home.prepare_gate_pack(impl, *bridge_inputs)
                if traced:
                    pack_ms = (__import__('time').perf_counter() - started) * 1000.0
        if header is not None:
            fast_home, header_miss = local_pool_price.ep8_header_verdict(header, pricing_counts)
            impl._ep8_try_source_proof = fast_home is True
            if fast_home is True:
                return _NormalLayoutGateDecision(work=None,
                                                 values=None,
                                                 world=world,
                                                 batch_value=int(batch_id),
                                                 histogram=histogram,
                                                 counts=counts,
                                                 stats=(),
                                                 tokens_consistent=True,
                                                 early_pack=early_pack,
                                                 _resolved=(True, True, histogram, ()),
                                                 diagnostics={'gate_protocol': 'ep8_current_home'},
                                                 after_home=on_home)
        histogram_float = pricing_counts.sum(dim=0).to(torch.float32)
    else:
        histogram_float = histogram.to(torch.float32)
    owner_loads = histogram_float.view(world, home).sum(dim=1)
    mean_load = owner_loads.mean().clamp_min(1.0)
    max_load = owner_loads.max()
    mean_expert = histogram_float.mean().clamp_min(1.0)
    max_expert = histogram_float.max()
    overlap_routes = (histogram_float.sum() - max_load).clamp_min(0)
    # Filled in by the priced path; the ratio compatibility mode has no surface.
    shape_key = ""
    # A structural skew is not itself a migration opportunity.  When a
    # measured admission profile is available, price the optimistic relief
    # on this already-built histogram before entering the per-layer planner.
    # This keeps the decision device-side and makes the balanced path return
    # an empty migration queue even when finite-sample routing is uneven.
    pool_vote = None
    if admission_costs is None:
        # Unpriced regime (1p1d): no cost surface exists, so the question is
        # structural - does the padded layout carry relief the planner could act
        # on, and is there one tile of overlap to hide a copy behind?  This is
        # the rule the ratio-compatibility tests pin, and it reads no host
        # calibration, so this path allocates by shape never.
        gate_decision = None
        tile = float(max(1, int(alignment)))
        padded = torch.ceil(histogram_float / tile) * tile
        padded_owner = padded.view(world, home).sum(dim=1)
        active_floor = torch.where(histogram_float > 0, padded, padded.max()).min()
        structural = ((padded_owner.max() > padded_owner.min()) | (padded.max() > active_floor))
        positive_priced = structural & (overlap_routes >= tile)
        bypass_t = ~positive_priced
        gain = (max_load - mean_load).clamp_min(0)
        # No table is consulted here, and the diagnostics say so instead of
        # reporting a threshold that decided nothing.
        hot_min_share = None
        tokens_local = int(ids.size(0))
    elif masked_group_rejected:
        # No layout can satisfy this layer's group proof. Do not calculate
        # hypothetical profits. Vote "visit layer" so a mixed capability vote
        # cannot create a batch-wide bypass; the wrapper consumes tag 3 only.
        gate_decision = hot_min_share = None
        gain = (max_load - mean_load).clamp_min(0)
        tokens_local = int(ids.size(0))
        bypass_t = histogram_float.new_zeros((), dtype=torch.bool)
    else:
        ms_per_route = float(admission_costs["ms_per_route"])
        # Same horizon the runtime prices with.  The profile's `costs` block does
        # not carry it - the runtime injects it after building its own cost view -
        # so the gate must apply the same default, or it prices a different
        # decision than the one that will be taken (1x vs 32x is a factor of 32).
        try:
            env_horizon = os.environ.get("PROBEEP_NORMAL_ADMISSION_HORIZON")
            if env_horizon is not None and env_horizon != "":
                horizon = int(env_horizon)
            else:
                horizon = int(admission_costs.get("horizon", hot_gate_endogenous.DEFAULT_HORIZON) or 1)
        except (TypeError, ValueError):
            horizon = int(hot_gate_endogenous.DEFAULT_HORIZON)
        horizon = max(1, horizon)
        # One owner for the price: `Costs` also decides which link is charged,
        # and this inline sum used to keep charging the inter-machine term after
        # `Costs` had learned to charge the same-node one, so the trace reported a
        # break-even the decision did not use.
        # One horizon for every price this batch is judged by: the relief the
        # gate multiplies and the break-even it compares against must come from
        # the same number, or the gate reports one decision and takes another.
        admission_costs = dict(admission_costs, horizon=horizon)
        # The plane this gate is about to price.  Same-node and cross-rack carry
        # different measured link terms, and charging a cross move the local one
        # is what made the c1 break-even 6511 instead of 8180 routes.
        gate_plane = ("cross" if cross_server_collective_mode() else "intra")
        priced_costs = admission_policy.Costs.from_surface(admission_costs, plane=gate_plane)
        fixed_ms = float(priced_costs.fixed_ms)
        # Optimistic upper bound for planner admission, not the selector's
        # exact net.  A hot expert already occupies a DeepGEMM tile; moving
        # it can drop a full tile from the owner critical path even when the
        # raw-route product is still below the cold-copy fixed cost.  Charge
        # that tile-rounded owner/expert excess, and treat overlap only as a
        # zero-work veto so a world-wide 256-row tax cannot hide the hotspot.
        # P0 calibration on the frozen pair (in2048/bs1, eight requests per
        # cell, both arms share byte-identical routes):
        #   skew 25   max_expert  129  max/mean  8.0x  planner lands -8.8%
        #   skew 50   max_expert 1028  max/mean 63.9x  planner lands +4.3%
        #   skew 75   max_expert 4112  max/mean  255x  planner lands +18.8%
        #   skew 100  max_expert 4112  max/mean  255x  planner lands +17.8%
        # The win does not come from the weight copy the cost model prices
        # (admitted_count is zero in every winning cell); it comes from the
        # planner's route spreading, whose benefit scales with the hot
        # expert's route share.  So the candidate test is the hot-expert share
        # itself: the planner only pays once one expert owns a dominant slice,
        # and the absolute test keeps tiny batches on the official path.
        try:
            hot_min_share = float(os.environ.get("PROBEEP_NORMAL_HOT_MIN_SHARE", "128"))
        except ValueError:
            hot_min_share = 128.0
        # Endogenous break-even.  A share threshold is a number tuned outside
        # the batch it decides; the same question can be asked with the two
        # quantities the selector already prices, both derived from this batch:
        # the routes a migration could credibly remove, and the fixed cost of
        # deciding to move them.  Credible means both endpoints improve - the
        # owner critical path shrinks and there is actionable expert excess to
        # move - so the bound is a minimum, not a maximum.  The optimistic
        # maximum is what priced phantom relief on shapes whose achieved layout
        # was already uniform, and it stayed profitable forever.
        # Mode 0 keeps the calibrated share table, mode 1 prices credible relief
        # One decision, one owner: admission_policy turns this batch's histogram
        # into "enter the planner".  The gate used to carry three competing rules
        # here (a scalar share, a calibrated table and an endogenous break-even),
        # plus a fourth MoonEP-shaped experiment, and a cell could not say which
        # one decided.  The table is still evidence - it supplies `share_min` for
        # shapes it measured - but it no longer competes with the pricing.
        shape_key = hot_gate_model_key(world=world,
                                       home=home,
                                       num_experts=num_experts,
                                       intermediate=intermediate,
                                       topk=int(ids.size(1)) if ids.dim() > 1 else 1)
        # Strict key: shape + model identity + card type.  Off by default so a
        # surface measured before it existed keeps working; when on, a table
        # from another model or card cannot be applied by accident and the miss
        # is visible as hot_gate_missing.
        strict_key = None
        if os.environ.get("PROBEEP_NORMAL_HOT_GATE_STRICT_KEY") == "1":
            strict_key = hot_gate_key.strict_key(world=world,
                                                 home=home,
                                                 num_experts=num_experts,
                                                 intermediate=intermediate,
                                                 topk=int(ids.size(1)) if ids.dim() > 1 else 1,
                                                 model_path=os.environ.get("PROBEEP_MODEL_PATH") or os.environ.get("MODEL_PATH"),
                                                 card=hot_gate_key.card_slug(
                                                     os.environ.get("PROBEEP_NORMAL_CARD_SLUG") or _hot_gate_card_name()))
        # The bucket is chosen from the rank-local token count because the
        # collective has not resolved yet.  Every EP rank holds the same count
        # during prefill, so the two agree by construction - and the resolved
        # gate checks that instead of trusting it (see tokens_mismatch below).
        tokens_local = int(ids.size(0))
        hot_min_share = hot_share_min(shape_key, tokens_local, hot_min_share, strict_key=strict_key)
        calibrated = hot_share_available(world, home, num_experts, intermediate, int(ids.size(1)) if ids.dim() > 1 else 1)
        scheme = (os.environ.get("PROBEEP_ADMISSION_SCHEME", "endogenous") or "endogenous").strip().lower()
        try:
            overlap_factor = float(os.environ.get("PROBEEP_MOONEP_OVERLAP_FACTOR", str(hot_gate_endogenous.DEFAULT_OVERLAP_FACTOR)))
        except ValueError:
            overlap_factor = float(hot_gate_endogenous.DEFAULT_OVERLAP_FACTOR)
        try:
            min_tiles = float(os.environ.get("PROBEEP_NORMAL_GATE_MIN_TILES", "1.0"))
        except ValueError:
            min_tiles = 1.0
        require_priced = os.environ.get("PROBEEP_ADMISSION_PRICING", "1") != "0"
        gate_decision = admission_policy.decide(admission_policy.measure(histogram_float,
                                                                         world=world,
                                                                         home=home,
                                                                         alignment=alignment,
                                                                         replica_slots=replica_slots),
                                                costs=priced_costs,
                                                share_min=(hot_min_share if calibrated else None),
                                                min_tiles=min_tiles,
                                                require_priced=require_priced,
                                                has_ready_replicas=has_ready_replicas,
                                                scheme=scheme,
                                                overlap_factor=overlap_factor)
        positive_priced = gate_decision.admit
        # A calibrated single-expert share above E/K cannot characterize a
        # complete distinct-K pool. Keep the existing gate and its threshold;
        # add a separately costed, all-rank certificate for this one family.
        if (gate_decision.rule == admission_policy.RULE_CALIBRATED and require_priced and scheme == "endogenous" and not has_ready_replicas
                and int(ids.shape[1]) > 0 and hot_min_share > num_experts / int(ids.shape[1]) and not cross_server_collective_mode()
                and admission_costs.get("owner_group_split") is True and admission_costs.get("ranks_per_server") == world
                and admission_costs.get("allow_masked_group_home") is True and os.environ.get("PROBEEP_MUSA_GPU_REPLICA_CACHE") == "1"
                and os.environ.get("PROBEEP_MUSA_WEIGHT_IPC") == "1" and os.environ.get("PROBEEP_NORMAL_PREFETCH", "0") == "0"
                and bridge_inputs is not None and local_pool_price.bank_matches(bridge_inputs[0],
                                                                                admission_costs.get('local_pool_quote_shape'),
                                                                                world=world,
                                                                                home=home,
                                                                                hidden=hidden_width,
                                                                                intermediate=intermediate,
                                                                                alignment=alignment,
                                                                                slots=replica_slots)):
            credible = gate_decision.candidate & (gate_decision.credible_routes > priced_costs.break_even_routes)
            # A rejected local quote still participates in the common Gloo MIN.
            if not local_host_price or bool(credible):
                pool_vote = local_pool_price.local_pool_vote(ids,
                                                             counts,
                                                             world=world,
                                                             home=home,
                                                             slots=replica_slots,
                                                             alignment=alignment,
                                                             costs=priced_costs)
            if local_host_price and pool_vote is not None:
                pool_vote = pool_vote.cpu()
            if pool_vote is not None:
                # Independently preserve both the candidate/min_tiles gate and
                # the calibrated fixed-cost hurdle, in addition to the K-copy quote.
                pool_vote = pool_vote & credible
        if (cold_cache and admission_costs.get("owner_group_split") is True and cross_server_collective_mode()
                and cross_server_plan_mode() == "python"):
            ranks_per_server = int(admission_costs["ranks_per_server"])
            mask_key = (world, home, ranks_per_server, pricing_counts.device)
            cached_mask = getattr(impl, "_normal_group_bound_mask", None)
            if cached_mask is None or cached_mask[0] != mask_key:
                owners = torch.arange(num_experts, device=pricing_counts.device) // home // ranks_per_server
                destinations = torch.arange(world, device=pricing_counts.device) // ranks_per_server
                remote_mask = destinations[:, None] != owners[None, :]
                impl._normal_group_bound_mask = (mask_key, remote_mask)
            else:
                remote_mask = cached_mask[1]
            eligible, upper = admission_policy.cold_group_profit_bound(pricing_counts,
                                                                       admission_costs,
                                                                       home=home,
                                                                       replicas=replica_slots - home,
                                                                       ranks_per_server=ranks_per_server,
                                                                       alignment=int(alignment),
                                                                       remote_mask=remote_mask)
            cold_bound = upper
            cold_bound_applied = eligible & (upper <= float(admission_costs["min_gain_ms"]) - 1e-6)
            positive_priced = positive_priced & ~cold_bound_applied
        gain = gate_decision.relief_routes
        # A concentrated hotspot can legally have zero leftover overlap.
        # Do not veto the planner for that; the selector still rejects a
        # copy that cannot hide behind other work.
        bypass_t = ~positive_priced
    gate_stats = (max_load, mean_load, max_expert, mean_expert, gain)
    # Diagnostics for calibration and for the online EMA that may only tighten
    # the threshold.  They stay host-side scalars only where the caller has
    # already decided to read a scalar (resolve), never on the hot decision.
    gate_diagnostics = {
        "model_key": shape_key,
        "max_expert": max_expert,
        "mean_expert": mean_expert,
        "share_min_used": (float(hot_min_share) if hot_min_share is not None else 0.0),
        "gain_routes": gain,
        "ms_per_route": (float(ms_per_route) if admission_costs is not None and not masked_group_rejected else 0.0),
        # Price the admission the way the runtime will price it: credible
        # relief over the reuse horizon against every fixed term, not the minimum
        # gain alone.  Reporting only min_gain_ms made a layer that the runtime
        # would bypass look profitable, and an online tighter would then have
        # been fed the wrong break-even.
        "fixed_ms": float(fixed_ms) if admission_costs is not None and not masked_group_rejected else 0.0,
        # Device-side, so no host read happens unless the caller is already
        # materialising scalars (resolve/trace).  The value the runtime compares
        # against fixed_ms is exactly this one.
        "gain_device": None if gate_decision is None else gate_decision.credible_routes * float(ms_per_route) * float(horizon),
        "horizon": float(horizon) if admission_costs is not None and not masked_group_rejected else 1.0,
        "share_min_bucket_upto": _LAST_GATE_BUCKET.get("upto"),
        "share_min_bucket_key": _LAST_GATE_BUCKET.get("key"),
        "share_min_bucket_tokens": _LAST_GATE_BUCKET.get("tokens_per_rank"),
        "share_min_bucket_missing": bool(_LAST_GATE_BUCKET.get("missing")),
    }
    if gate_decision is not None:
        # Report the decision's own inputs, so a recorded cell says which rule
        # answered and how far from the break-even it fell.  Device values stay
        # device values; the audit materialises them where it already does.
        gate_diagnostics["rule"] = gate_decision.rule
        gate_diagnostics["admit"] = gate_decision.admit
        gate_diagnostics["candidate"] = gate_decision.candidate
        gate_diagnostics["bypass"] = gate_decision.bypass
        gate_diagnostics["credible_routes"] = gate_decision.credible_routes
        gate_diagnostics["break_even_routes"] = gate_decision.break_even_routes
        gate_diagnostics["min_tile_routes"] = gate_decision.min_tile_routes
        # Name the copy price the decision charged, so a cell can tell the
        # isolated calibration from a measured one without recomputing it.
        gate_diagnostics["copy_price_ms"] = float(priced_costs.copy_price)
        gate_diagnostics["copies_priced"] = float(priced_costs.copies)
    gate_diagnostics["tokens_per_rank_local"] = int(tokens_local)
    gate_diagnostics["cold_group_profit_upper_ms"] = cold_bound
    gate_diagnostics["cold_group_bound_applied"] = cold_bound_applied
    if gate_decision is not None:
        gate_diagnostics["admit"] = positive_priced
        gate_diagnostics["bypass"] = ~positive_priced
    batch_value = int(batch_id)
    token_count = int(ids.size(0))
    # Match the policy's device: a completed host mirror needs no second GPU
    # calculation or decision readback. The device-policy path still snapshots
    # once before this existing CPU collective; counts never cross to Gloo.
    if not -(1 << 63) < batch_value < (1 << 63):
        raise ValueError("normal gate identity must be negatable int64")
    decision = torch.stack((
        (bypass_t.to(torch.int64) * 2 if allow_flat else bypass_t.to(torch.int64)),
        histogram_float.new_full((), token_count, dtype=torch.int64),
        histogram_float.new_full((), -token_count, dtype=torch.int64),
        histogram_float.new_full((), batch_value, dtype=torch.int64),
        histogram_float.new_full((), -batch_value, dtype=torch.int64),
        histogram_float.new_full((), 3 if masked_group_rejected else 2, dtype=torch.int64),
        *((((histogram_float.new_zeros((), dtype=torch.int64) if pool_vote is None else pool_vote.to(torch.int64))), ) if
          (admission_costs is not None and world > 1) else ()),
    ))
    gate_submit = __import__("time").perf_counter()
    timing = collect_stats or os.environ.get("PROBEEP_NORMAL_STAGE_TIMING") == "1"
    if timing:
        print("SGLANG_NORMAL_GATE_CONTROL_TIMING " + json.dumps(
            dict(rank=dist.get_rank(),
                 phase="snapshot_begin",
                 batch_value=batch_value,
                 payload_bytes=((72 if admission_costs is not None else 64) if world in (16, 32, 64, 128) else 56 if world in (2, 4, 8) else
                                (56 if admission_costs is not None and world > 1 else 48)))),
              flush=True)
    snapshot_started = __import__("time").perf_counter() if timing else None
    decision = decision.cpu()
    if admission_costs is not None and local_host_price:
        previous = getattr(runtime, "_normal_layout_cache_counts", None)
        mismatch = (runtime is not None and isinstance(previous, torch.Tensor) and previous.device.type == "cpu"
                    and not torch.equal(previous, pricing_counts))
        # A ready replica uses the candidate-only inner rule. Every rank must
        # prove the same measured demand clears at least one tile. The final
        # physical slot admission and weight transaction still run normally.
        ready_yes = (runtime is not None and has_ready_replicas and gate_decision is not None
                     and gate_decision.rule == admission_policy.RULE_CANDIDATE and getattr(runtime, "normal_alignment", None) == alignment
                     and runtime.slots == replica_slots and runtime.home == home and bool(gate_decision.candidate))
        if ready_yes and gate_decision.min_tile_routes == alignment:
            pricing_counts._probeep_warm_measurement = (id(runtime), runtime.cache.generation, alignment, home, replica_slots,
                                                        gate_decision)
        decision = torch.cat((decision, decision.new_tensor((-69, int(mismatch), int(ready_yes)))))
    if world in (16, 32, 64, 128):
        key = flat_certificate.geometry_key(owner)
        decision = torch.cat((decision, decision.new_tensor((key, -key))))
    snapshot_ms = ((__import__("time").perf_counter() - snapshot_started) * 1000.0 if timing else None)
    if timing:
        print("SGLANG_NORMAL_GATE_CONTROL_TIMING " + json.dumps(
            dict(rank=dist.get_rank(),
                 phase="snapshot_done",
                 batch_value=batch_value,
                 snapshot_ms=snapshot_ms,
                 payload_bytes=((72 if admission_costs is not None else 64) if world in (16, 32, 64, 128) else 56 if world in (2, 4, 8) else
                                (56 if admission_costs is not None and world > 1 else 48)))),
              flush=True)
    if fast_home is False:
        # Unanimous resident/geometry header, current global counts and the
        # unchanged policy all selected a hot candidate. Never export a local
        # cache-miss vote as consensus; only the global interval can certify it.
        if decision.tolist()[:7] != [0, token_count, -token_count, batch_value, -batch_value, 2, 0] or not ready_yes:
            raise RuntimeError('early warm consensus disagrees with current-layer policy')
        decision[8] = int(header_miss)
        work = header[1]
    else:
        official_path_trace.collective_submitted("layout_gate_all_reduce")
        if admission_costs is None or cross_server_collective_mode():
            work = dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=control_group, async_op=True)
        else:
            work = host_min.submit(decision, control_group)
    return _NormalLayoutGateDecision(early_pack=early_pack,
                                     prepare_ms=pack_ms,
                                     work=work,
                                     values=decision,
                                     world=world,
                                     batch_value=batch_value,
                                     histogram=histogram,
                                     counts=counts,
                                     stats=gate_stats,
                                     alignment=int(alignment),
                                     diagnostics=gate_diagnostics,
                                     gate_submit=gate_submit,
                                     group=control_group,
                                     snapshot_ms=snapshot_ms,
                                     cross_readiness=cross_readiness,
                                     counts_handoff=counts_handoff,
                                     masked_group_rejected=masked_group_rejected,
                                     flat_hint=(hint, owner),
                                     after_home=on_home)


_normal_forward_batch_ref = None
_normal_forward_batch_epoch = 0
_normal_root_generation_epoch = 0
_normal_root_forward_context = ContextVar("probeep_normal_root_forward", default=None)
_pending_deepep_buffer_initializers = []


def _normal_graph_capture_active():
    """Return whether this forward belongs to a graph warmup/capture pass.

    SGLang temporarily forces ``is_extend_in_batch`` to true while warming the
    normal EP path used by a decode graph.  That flag therefore cannot identify
    a real prefill request by itself.  ProbeEP's coupled control path must stay
    out of graph setup; the official normal executor owns the warmup and the
    captured replay remains the existing decode path.
    """
    try:
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode, )

        if get_is_capture_mode():
            return True
    except (ImportError, AttributeError):
        pass
    try:
        device_module = torch.get_device_module()
        return bool(device_module.is_current_stream_capturing())
    except (AttributeError, RuntimeError):
        return False


def _configure_deepep_auto_qps(config=None):
    """Apply the shared AUTO-context QP count without touching DeepEP code."""
    requested = os.environ.get("PROBEEP_DEEPEP_AUTO_QPS")
    if requested in (None, ""):
        return None
    qps = int(requested)
    if qps <= 0:
        raise ValueError("PROBEEP_DEEPEP_AUTO_QPS must be positive")
    if config is None:
        from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPConfig

        config = DeepEPConfig.get_instance()
    if config.normal_dispatch_config is None:
        raise RuntimeError("DeepEP normal config is not initialized")
    previous = int(config.num_sms)
    config.num_sms = qps
    if previous != qps:
        print("SGLANG_DEEPEP_AUTO_QPS " + json.dumps(dict(
            previous=previous,
            qps=qps,
        )), flush=True)
    return previous


def _install_deepep_auto_qps_override():
    """Install the QP contract at the first deferred buffer materialization."""
    requested = os.environ.get("PROBEEP_DEEPEP_AUTO_QPS")
    if requested in (None, ""):
        return
    int(requested)
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer

    if getattr(DeepEPBuffer, "_probeep_auto_qps_contract", False):
        return
    original = DeepEPBuffer.get_deepep_buffer.__func__

    @classmethod
    def get_deepep_buffer_with_probeep_qps(cls, *args, **kwargs):
        from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPConfig

        _configure_deepep_auto_qps(DeepEPConfig.get_instance())
        return original(cls, *args, **kwargs)

    DeepEPBuffer.get_deepep_buffer = get_deepep_buffer_with_probeep_qps
    DeepEPBuffer._probeep_auto_qps_contract = True
    print("SGLANG_DEEPEP_AUTO_QPS_DEFERRED " + json.dumps(dict(qps=int(requested), )), flush=True)


@dataclass
class _NormalRootForward:
    forward_batch: object
    generation: int | None = None
    precision_receipt: dict | None = None
    precision_identity: dict | None = None
    admission_search_cache: object | None = None
    normal_proposal: object | None = None

    def begin_normal(self):
        global _normal_root_generation_epoch
        if self.generation is None:
            _normal_root_generation_epoch += 1
            self.generation = _normal_root_generation_epoch
        return self.generation

    @staticmethod
    def _cpu_int_list(value):
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or value.ndim != 1 or value.dtype not in (torch.int32, torch.int64):
                return None
            value = value.tolist()
        return list(value) if type(value) in (list, tuple) and all(type(x) is int for x in value) else None

    def begin_precision(self, expected_layer_ids, expected_layer_ids_source):
        numbers = getattr(self.forward_batch, "top_logprobs_nums", None)
        if type(numbers) not in (list, tuple) or not any(type(x) is int and x == 20 for x in numbers):
            return None
        from probeep_runtime import benchmark_toggle, official_path_trace
        identity = benchmark_toggle.precision_entry_identity()
        if identity is None:
            return None
        from sglang.srt.layers.dp_attention import get_attention_dp_rank
        self.precision_identity = dict(identity)
        current_size = getattr(self.forward_batch, "batch_size", None)
        original_size = getattr(self.forward_batch, "_original_batch_size", None)
        size = current_size if original_size is None else original_size
        self.precision_receipt = dict(schema_version=1,
                                      server_epoch=identity["epoch"],
                                      arm_token=identity["token"],
                                      rank=identity["rank"],
                                      entry_batch_size=size if type(size) is int else None,
                                      entry_current_batch_size=current_size if type(current_size) is int else None,
                                      entry_seq_lens=self._cpu_int_list(getattr(self.forward_batch, "seq_lens_cpu", None)),
                                      entry_global_num_tokens_cpu=self._cpu_int_list(
                                          getattr(self.forward_batch, "global_num_tokens_cpu", None)),
                                      dp_rank=get_attention_dp_rank(),
                                      top_logprobs_nums=self._cpu_int_list(numbers),
                                      request_ids=None,
                                      identity_scope="exclusive_precision_arm_window_not_model_RID",
                                      expected_layer_ids=None if expected_layer_ids is None else list(expected_layer_ids),
                                      expected_layer_ids_source=expected_layer_ids_source,
                                      observed_layers=[],
                                      scope="CPU_reported_padded_rows_after_FFN_combine_submission_not_GPU_completion")
        return official_path_trace.begin_precision_forward(self)

    def note_precision_dispatch(self, record):
        self.precision_receipt["observed_layers"].append(record)

    def finish_precision(self):
        if self.precision_receipt is None:
            return
        from probeep_runtime import benchmark_toggle
        receipt = self.precision_receipt
        expected, observed = receipt["expected_layer_ids"], receipt["observed_layers"]
        seen = [row["layer"] for row in observed]
        reason = None
        if (not expected or any(type(layer) is not int or layer < 0 for layer in expected) or len(set(expected)) != len(expected)
                or receipt["expected_layer_ids_source"] not in ("model_module_registry", "certificate_manifest")):
            reason = "missing_authoritative_model_layers"
        elif any(type(layer) is not int for layer in seen):
            reason = "missing_or_invalid_layer_identity"
        elif len(set(seen)) != len(seen) or set(seen) != set(expected):
            reason = "missing_or_duplicate_layer_coverage"
        elif any(not row["valid"] or row["rank"] != receipt["rank"] or type(row["world"]) is not int or row["world"] < 1
                 for row in observed):
            reason = "missing_or_invalid_CPU_dispatch_counts"
        elif (type(self.generation) is not int or self.generation < 1 or type(receipt["entry_batch_size"]) is not int
              or receipt["entry_batch_size"] < 1 or type(receipt["dp_rank"]) is not int or receipt["entry_seq_lens"] is None
              or receipt["entry_global_num_tokens_cpu"] is None or receipt["top_logprobs_nums"] is None
              or any(number != 20 for number in receipt["top_logprobs_nums"])):
            reason = "missing_root_or_batch_identity"
        receipt.update(root_generation=self.generation,
                       receipt_key=[receipt["server_epoch"], receipt["arm_token"], receipt["rank"], self.generation],
                       coverage_valid=reason is None,
                       coverage_reason=reason,
                       received_home_padded_rows=sum(row["home_padded_rows"] for row in observed) if reason is None else None,
                       received_replica_padded_rows=sum(row["replica_padded_rows"] for row in observed) if reason is None else None)
        if self.admission_search_cache is not None:
            receipt["admission_search_cache"] = self.admission_search_cache.report()
        benchmark_toggle.ack_precision_forward(self.precision_identity, receipt)


def current_normal_root_forward():
    return _normal_root_forward_context.get()


@contextmanager
def normal_root_forward_scope(forward_batch, *, expected_layer_ids=None, expected_layer_ids_source=None):
    if current_normal_root_forward() is not None:
        raise RuntimeError("normal root forward cannot be nested")
    root = _NormalRootForward(forward_batch)
    precision_token = root.begin_precision(expected_layer_ids, expected_layer_ids_source)
    token = _normal_root_forward_context.set(root)
    try:
        yield root
    except BaseException:
        raise
    else:
        root.finish_precision()
    finally:
        if precision_token is not None:
            from probeep_runtime import official_path_trace
            official_path_trace.end_precision_forward(precision_token)
        _normal_root_forward_context.reset(token)


def note_normal_forward_batch(forward_batch):
    """Observe the owned root generation; legacy attention epochs are not IDs."""
    global _normal_forward_batch_ref, _normal_forward_batch_epoch
    if (os.environ.get("PROBEEP_DP_PADDING_TRACE") == "1" and not getattr(forward_batch, "_probeep_padding_logged", False)):
        forward_batch._probeep_padding_logged = True
        print("SGLANG_DP_PADDING " + json.dumps(
            dict(
                rank=dist.get_rank(),
                mode=str(getattr(forward_batch, "forward_mode", None)),
                padding=str(getattr(forward_batch, "dp_padding_mode", None)),
                global_num_tokens=getattr(forward_batch, "global_num_tokens_cpu", None),
            )),
              flush=True)
    root = current_normal_root_forward()
    if root is not None:
        _normal_forward_batch_ref = root.forward_batch
        if root.generation is not None:
            _normal_forward_batch_epoch = root.generation
        return _normal_forward_batch_epoch
    if _normal_forward_batch_ref is forward_batch:
        return _normal_forward_batch_epoch
    _normal_forward_batch_ref = forward_batch
    _normal_forward_batch_epoch += 1
    return _normal_forward_batch_epoch


def register_deepep_buffer_initializer(initializer):
    """Defer external DeepEP allocation until Graph capture has completed."""
    if all(item is not initializer for item in _pending_deepep_buffer_initializers):
        _pending_deepep_buffer_initializers.append(initializer)


def run_pending_deepep_buffer_initializers():
    pending = tuple(_pending_deepep_buffer_initializers)
    _pending_deepep_buffer_initializers.clear()
    for initializer in pending:
        initializer()
    if pending:
        print("SGLANG_DEEPEP_BUFFER_READY " + json.dumps(dict(
            rank=dist.get_rank(),
            initializers=len(pending),
        )), flush=True)


def _normal_explicit_batch_identity(layer, hidden_states, topk_output):
    """Prefer a caller identity, then the active root's normal generation.

    Tensor addresses and layer order are intentionally excluded: neither is a
    request identity under SGLang's scheduler.  Without an explicit identity
    the wrapper may still gate each layer independently, but it must not reuse
    a decision across layers or batches.
    """
    names = ("batch_id", "request_id", "forward_batch_id", "batch_identity", "scheduler_batch_id")
    # Attention can wrap a ForwardBatch object per layer. Only the root owner
    # can identify a complete invocation; an attention-only epoch stays unused.
    for owner in (_normal_forward_batch_ref, topk_output, hidden_states, layer, getattr(layer, "forward_batch", None)):
        if owner is None:
            continue
        for name in names:
            value = getattr(owner, name, None)
            if value is None:
                continue
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.detach().cpu().item()
            if isinstance(value, (int, str, bytes)):
                return value
            if isinstance(value, (tuple, list)):
                return tuple(value)
    root = current_normal_root_forward()
    return root.generation if root is not None else None


def _normal_gate_batch_base_value(batch_identity):
    """Return a deterministic int64-safe batch value for cross-rank agreement.

    A ForwardBatch identity proves which scheduler batch owns this invocation;
    it does not say that different MoE layers have the same router output.  The
    value is therefore used only to verify collective order.  Layer identity
    remains part of the local gate-state key below.
    """
    if batch_identity is None:
        return -1
    if isinstance(batch_identity, int):
        return int(batch_identity) % 2147483647
    encoded = repr(batch_identity).encode("utf-8", errors="backslashreplace")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "little") % 2147483647


def _normal_gate_batch_fingerprint(batch_identity):
    if isinstance(batch_identity, int):
        return abs(batch_identity) & ((1 << 64) - 1)
    encoded = repr(batch_identity).encode("utf-8", errors="backslashreplace")
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "little")


def _normal_gate_layer_value(base_value, layer_id):
    return (int(base_value) * 1000003 + int(layer_id)) % 2147483647


def _fake_skew_percent() -> int:
    try:
        from sglang_fake_skew import current_skew

        return int(current_skew())
    except (ImportError, TypeError, ValueError):
        try:
            return int(os.environ.get("PROBEEP_FAKE_SKEW", "0") or "0")
        except ValueError:
            return 0


def drain_normal_cross_publishes(runtimes):
    """Finish posted cross copies before the root forward returns."""
    seen = set()
    drained = 0
    for runtime in runtimes:
        if runtime is None or id(runtime) in seen:
            continue
        seen.add(id(runtime))
        drain = getattr(runtime, "_wait_cross_server_publishes_before_collective", None)
        if drain is not None:
            before = len(getattr(runtime, "_cross_pending_batches", ()) or ())
            drain()
            after = len(getattr(runtime, "_cross_pending_batches", ()) or ())
            drained += before - after
            if os.environ.get("PROBEEP_CROSS_SERVER_ASYNC_DIAGNOSTIC", "0") == "1":
                print(
                    "SGLANG_CROSS_ASYNC_DRAIN " +
                    json.dumps(dict(rank=getattr(runtime, "rank", -1), pending_before=before, pending_after=after, retired=before - after)),
                    flush=True)
    return drained


def prepare_normal_weight_banks(layer, replicas, *, alias_parameters=True):
    """Extend weights once at load time, before decode captures their addresses."""
    started = time.perf_counter()
    if replicas < 0:
        raise ValueError("replica capacity must be nonnegative")
    if (hasattr(layer, "_probeep_normal_banks") or getattr(layer, "_probeep_normal_graph_weight_signature", None) is not None):
        raise RuntimeError("normal weight banks must be prepared only before Graph capture")
    names = bank_prefix.BANK_FIELDS
    home = layer.num_local_experts
    for parameter_name in names.values():
        value = getattr(layer, parameter_name)
        if value.ndim != 3 or value.shape[0] != home or value.requires_grad:
            raise ValueError("shared normal banks require immutable block-FP8 expert weights")
    roots = bank_prefix.take_matching_roots(layer, replicas)
    direct_prefix = roots is not None and alias_parameters
    banks = roots if direct_prefix else {}
    del roots
    original_data = {}
    for name, parameter_name in names.items():
        if direct_prefix:
            original_data[name] = None
            continue
        parameter = getattr(layer, parameter_name)
        original_data[name] = parameter.data
        bank = torch.empty((home + replicas, *parameter.shape[1:]), dtype=parameter.dtype, device=parameter.device)
        bank[:home].copy_(parameter.detach())
        bank[home:].view(torch.uint8).zero_()
        banks[name] = bank
    # Allocate and copy every part before replacing any parameter. Allocation
    # failure leaves all original views alive and the layer unmodified.
    if alias_parameters and not direct_prefix:
        for name, parameter_name in names.items():
            getattr(layer, parameter_name).data = banks[name][:home]
            original_data[name] = None
    layer._probeep_normal_bank_direct_prefix = direct_prefix
    layer._probeep_normal_banks = banks
    layer._probeep_normal_bank_alias_active = bool(alias_parameters)
    layer._probeep_normal_original_data = original_data
    layer._probeep_normal_bank_deferred = not alias_parameters
    layer._probeep_normal_bank_prepare_host_ms = (time.perf_counter() - started) * 1000.0
    return banks


def validate_normal_graph_weight_banks(layer, *, pin=False):
    """Pin the existing bank owner's home addresses without retaining old weights."""
    banks = getattr(layer, "_probeep_normal_banks", None)
    if (banks is None or not getattr(layer, "_probeep_normal_bank_alias_active", False)
            or getattr(layer, "_probeep_normal_bank_deferred", False)):
        raise RuntimeError("decode graph requires eagerly aliased normal weight banks before capture")
    signature = []

    def metadata(value, home=None):
        shape = tuple(value.shape) if home is None else (home, *value.shape[1:])
        return (value.data_ptr(), value.untyped_storage().data_ptr(), shape, tuple(value.stride()), value.storage_offset(), value.dtype,
                value.device)

    for name, parameter_name in bank_prefix.BANK_FIELDS.items():
        parameter, bank = getattr(layer, parameter_name), banks[name]
        if metadata(parameter) != metadata(bank, layer.num_local_experts):
            raise RuntimeError(f"decode graph home weights no longer alias the pinned bank: {name}")
        signature.append((name, metadata(bank), metadata(parameter)))
    signature = tuple(signature)
    pinned = getattr(layer, "_probeep_normal_graph_weight_signature", None)
    if pinned is not None and signature != pinned:
        raise RuntimeError("decode graph normal weight storage changed after pinning")
    if pin:
        layer._probeep_normal_graph_weight_signature = signature
    return banks


def activate_normal_weight_banks(layer):
    """Switch a prepared bank into the official runner only for hot batches."""
    if getattr(layer, "_probeep_normal_graph_weight_signature", None) is not None:
        return validate_normal_graph_weight_banks(layer)
    banks = getattr(layer, "_probeep_normal_banks", None)
    if banks is None:
        raise ValueError("normal weight banks are unavailable")
    if getattr(layer, "_probeep_normal_bank_alias_active", False):
        return banks
    for name, parameter_name in bank_prefix.BANK_FIELDS.items():
        parameter = getattr(layer, parameter_name)
        parameter.data = banks[name][:layer.num_local_experts]
    layer._probeep_normal_bank_alias_active = True
    return banks


def deactivate_normal_weight_banks(layer):
    """Restore contiguous home parameters after a deferred hot batch."""
    if getattr(layer, "_probeep_normal_graph_weight_signature", None) is not None:
        return validate_normal_graph_weight_banks(layer)
    if (not getattr(layer, "_probeep_normal_bank_deferred", False) or not getattr(layer, "_probeep_normal_bank_alias_active", False)):
        return getattr(layer, "_probeep_normal_banks", None)
    original_data = getattr(layer, "_probeep_normal_original_data", None)
    if original_data is None:
        raise ValueError("deferred normal bank has no home parameter storage")
    for name, parameter_name in bank_prefix.BANK_FIELDS.items():
        getattr(layer, parameter_name).data = original_data[name]
    layer._probeep_normal_bank_alias_active = False
    return getattr(layer, "_probeep_normal_banks", None)


def ensure_normal_weight_banks(layer, replicas=None):
    """Materialize replica storage only after a priced hot layout is seen."""
    if getattr(layer, "_probeep_normal_graph_weight_signature", None) is not None:
        return validate_normal_graph_weight_banks(layer)
    banks = getattr(layer, "_probeep_normal_banks", None)
    if banks is not None:
        return activate_normal_weight_banks(layer)
    if replicas is None:
        replicas = getattr(layer, "_probeep_normal_bank_capacity", None)
    if replicas is None:
        raise ValueError("lazy normal weight bank capacity is unavailable")
    return prepare_normal_weight_banks(layer, int(replicas))


def install_normal_weight_banks(replicas):
    import os
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

    original = Fp8MoEMethod.process_weights_after_loading
    # Lazy allocation is available for graph-disabled serving. Captured decode
    # requires one bank alias established before capture and retained forever.
    lazy = (os.environ.get("PROBEEP_NORMAL_LAZY_WEIGHT_BANK", "1") != "0" and bool(os.environ.get("PROBEEP_NORMAL_ADMISSION_PROFILE")))
    defer_alias = os.environ.get("PROBEEP_NORMAL_DEFER_BANK_ALIAS") == "1"

    policy = (replicas, lazy, defer_alias)
    installed = getattr(original, "_probeep_normal_bank_policy", None)
    if installed is not None:
        if installed != policy:
            raise RuntimeError("normal weight bank loading policy already installed")
        return

    # Only the eager, immediate-alias configuration has been measured on MUSA.
    if replicas == 16 and not lazy and not defer_alias and getattr(torch.version, "musa", None):
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.utils import get_moe_runner_backend

        bank_prefix.install_create(
            Fp8MoEMethod,
            DeepEPMoE,
            replicas,
            lambda: get_moe_runner_backend().is_deep_gemm(),
            getattr(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True),
        )

    def graph_backends():
        try:
            from sglang.srt.runtime_context import get_exec
        except ImportError:
            from sglang.srt.server_args import get_global_server_args
            args = get_global_server_args()
        else:
            args = get_exec().graph
        resolved = getattr(args, "cuda_graph_config", None)
        if resolved is not None:
            return {phase: getattr(resolved, phase).backend for phase in ("decode", "prefill")}
        # Older SGLang has no phase config. Its enabled graph flags are the
        # conservative authority until the graph warmup verifies the bank.
        return dict(decode="disabled" if args.disable_cuda_graph else "full",
                    prefill=("tc_piecewise" if not getattr(args, "disable_piecewise_cuda_graph", True)
                             and bool(getattr(args, "piecewise_cuda_graph_tokens", None)) else "disabled"))

    def process_weights_after_loading(method, layer):
        if isinstance(layer, DeepEPMoE) and hasattr(layer, "_probeep_normal_banks"):
            raise RuntimeError("shared normal banks do not support post-capture weight replacement")
        graph_enabled = False
        if isinstance(layer, DeepEPMoE):
            backends = graph_backends()
            graph_enabled = any(backend != "disabled" for backend in backends.values())
            incompatible = graph_enabled and (lazy or defer_alias)
            print("SGLANG_NORMAL_WEIGHT_BANK_POLICY " + json.dumps(
                dict(layer=layer.layer_id,
                     graph_enabled=graph_enabled,
                     graph_backends=backends,
                     requested_lazy=lazy,
                     requested_deferred_alias=defer_alias,
                     effective=("rejected_graph_late_alias" if incompatible else
                                "graph_pinned_eager" if graph_enabled else "lazy" if lazy else "deferred" if defer_alias else "eager"))),
                  flush=True)
            if incompatible:
                raise ValueError("decode graph requires PROBEEP_NORMAL_LAZY_WEIGHT_BANK=0 "
                                 "and PROBEEP_NORMAL_DEFER_BANK_ALIAS=0 before weight loading")
        result = original(method, layer)
        if isinstance(layer, DeepEPMoE):
            if not method.block_quant or not method.runner.runner_backend.is_deep_gemm():
                raise ValueError("shared normal banks require block-FP8 DeepGEMM")
            if getattr(torch.version, "musa", None) is not None:
                from .musa_ffn import prepare_normal_gemm_launches, prepare_normal_quantization
                from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
                from sglang.srt.layers import deep_gemm_wrapper

                prepare_normal_gemm_launches(fp8_dtype, layer.w13_weight.dtype, deep_gemm_wrapper.DEEPGEMM_BLOCK_M)
                prepare_normal_quantization()
            if lazy:
                # Keep the official home-only parameter views untouched on a
                # balanced batch.  A hot layout calls ensure_normal_weight_banks
                # before constructing its runtime, preserving the old transfer
                # contract without imposing the replica footprint on DeepGEMM.
                layer._probeep_normal_bank_capacity = int(replicas)
            else:
                if defer_alias:
                    banks = prepare_normal_weight_banks(layer, replicas, alias_parameters=False)
                else:
                    # Keep the narrow two-argument hook contract used by
                    # compatibility loaders and tests.
                    banks = prepare_normal_weight_banks(layer, replicas)
                if graph_enabled:
                    validate_normal_graph_weight_banks(layer, pin=True)
                print("SGLANG_NORMAL_SHARED_BANK " + json.dumps(
                    dict(layer=layer.layer_id,
                         rank=dist.get_rank(),
                         home=layer.num_local_experts,
                         replicas=replicas,
                         before_graph=True,
                         deferred_alias=defer_alias,
                         direct_prefix=getattr(layer, "_probeep_normal_bank_direct_prefix", False),
                         graph_pinned=graph_enabled,
                         prepare_host_ms=layer._probeep_normal_bank_prepare_host_ms,
                         scope="weight_load_before_graph",
                         additional_replica_bytes=sum(t[layer.num_local_experts:].numel() * t.element_size() for t in banks.values()),
                         retained_original_bytes=sum(t.numel() * t.element_size()
                                                     for t in layer._probeep_normal_original_data.values() if t is not None),
                         bytes=sum(t.numel() * t.element_size() for t in banks.values()))),
                      flush=True)
        return result

    process_weights_after_loading._probeep_normal_bank_policy = policy
    Fp8MoEMethod.process_weights_after_loading = process_weights_after_loading


@dataclass(frozen=True)
class NormalReplicaBankBinding:
    """Per-layer binding, not a second residency map or a global alias registry."""

    owner: object = field(repr=False)
    banks: object = field(repr=False)
    signature: tuple
    storages: tuple = field(repr=False)
    home_views: tuple = field(repr=False)
    replica_views: tuple = field(repr=False)
    transfer_views: tuple = field(repr=False)
    access: dict = field(default_factory=dict, repr=False, compare=False)

    def _current_stream(self):
        return torch.musa.current_stream(self.home_views[0][0].device)

    def _batch_snapshot(self, runtime, *, require_reuse=True):
        self.check(runtime)
        missing = object()
        mode = getattr(runtime, "ffn_mode", None)
        if (type(mode) is not str or mode != "fp8" or getattr(runtime, "normal_weight_pending_update", missing) is not None
                or getattr(runtime, "data_graph", missing) is not None or getattr(runtime, "normal_prefetch_cache", missing) is not None
                or getattr(runtime, "normal_async_weight_transfer_enabled", missing) is not False
                or getattr(runtime, "normal_prepare_input_overlap", missing) is not False):
            raise RuntimeError("batch certificate requires explicit stable eager FP8 capabilities")
        interval = getattr(runtime, "replan_interval", None)
        age = getattr(runtime, "placement_age", None)
        forwards = getattr(runtime, "eager_forward_count", None)
        if require_reuse and (type(interval) is not int or interval <= 1 or type(age) is not int or not 0 <= age < interval
                              or type(forwards) is not int or forwards <= 0 or getattr(runtime, "planner", None) is None):
            raise RuntimeError("batch certificate requires a reusable resident placement")
        for name in ("_cross_pending_batches", "normal_weight_pending_requests"):
            pending = getattr(runtime, name, missing)
            if type(pending) not in (list, tuple) or pending:
                raise RuntimeError("batch certificate requires explicit drained weight writers")
        cache = getattr(runtime, "cache", None)
        generation = getattr(cache, "generation", None)
        version = getattr(cache, "weight_version", None)
        if (type(generation) is not int or type(version) is not int or generation < 0 or version < 0
                or getattr(runtime, "placement_generation", None) != generation or getattr(runtime, "placement_version", None) != version):
            raise RuntimeError("batch certificate requires a committed matching placement")
        fields = ("world", "home", "slots", "hidden", "intermediate", "tokens", "topk")
        geometry = tuple(getattr(runtime, name, None) for name in fields)
        if any(type(value) is not int or value < (0 if name == "tokens" else 1) for name, value in zip(fields, geometry)):
            raise ValueError("batch certificate requires explicit runtime geometry")
        world, home, slots, hidden, intermediate, tokens, topk = geometry
        if slots <= home or hidden % 128 or intermediate % 128:
            raise ValueError("batch certificate requires block128 replica bank geometry")
        weights = ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))
        scales = ((intermediate // 128, hidden // 128), (intermediate // 128, hidden // 128), (hidden // 128, intermediate // 128))
        for views, rows in ((self.home_views, home), (self.replica_views, slots - home)):
            if len(views) != 3:
                raise ValueError("batch certificate requires three physical FP8 bank parts")
            for (weight, scale), ws, ss in zip(views, weights, scales):
                if (tuple(weight.shape) != (rows, *ws) or tuple(scale.shape) != (rows, *ss) or weight.dtype != torch.float8_e4m3fn
                        or scale.dtype != torch.float32):
                    raise ValueError("batch certificate dimensions differ from physical FP8 views")
        if (getattr(runtime, "_cross_pending_batches", ()) or getattr(runtime, "normal_weight_pending_update", None) is not None
                or getattr(runtime, "normal_weight_pending_requests", ())):
            raise RuntimeError("batch certificate requires drained weight writers")
        if self.access.get("reader") is not None:
            raise RuntimeError("batch certificate cannot start during a consumer")
        return generation, version, geometry

    def begin_batch_certificate(self, runtime, *, layers, epoch, version, shape):
        if self.access.get("batch_certificate") is not None:
            raise RuntimeError("normal batch certificate already active")
        snapshot = self._batch_snapshot(runtime)
        if type(epoch) is not int or type(version) is not int or epoch < 0 or version < 0:
            raise ValueError("batch certificate requires nonnegative epoch/version")
        layer_ids = tuple(layers)
        if (not layer_ids or any(type(layer) is not int or layer < 0 for layer in layer_ids) or len(set(layer_ids)) != len(layer_ids)):
            raise ValueError("batch certificate requires unique explicit model layers")
        if (epoch, version) != snapshot[:2] or tuple(shape) != snapshot[2]:
            raise RuntimeError("batch certificate epoch/version/shape differs from runtime")
        cache = runtime.cache
        acquire = getattr(cache, "acquire_batch_freeze", None)
        if not callable(acquire):
            raise RuntimeError("cache lacks batch freeze ownership capability")
        token = object()
        acquire(token)
        self.access["batch_certificate"] = (token, layer_ids, snapshot, cache)
        return token

    def validate_batch_certificate(self, runtime, token):
        current = self.access.get("batch_certificate")
        if current is None or token is None or token is not current[0]:
            raise RuntimeError("batch certificate is stale")
        if (runtime.cache is not current[3] or getattr(runtime.cache, "_batch_freeze", None) is not token
                or self._batch_snapshot(runtime, require_reuse=False) != current[2]):
            raise RuntimeError("batch certificate runtime changed while frozen")
        return True

    def end_batch_certificate(self, runtime, token):
        self.validate_batch_certificate(runtime, token)
        runtime.cache.release_batch_freeze(token)
        self.access["batch_certificate"] = None

    def before_write(self, runtime, ticket=None):
        self.check(runtime)
        if self.access.get("batch_certificate") is not None:
            raise RuntimeError("normal bank is frozen by a batch certificate")
        if self.access.get("reader") is not None:
            raise RuntimeError("normal bank writer overlaps active FFN consumer")
        pending = getattr(runtime, "_cross_pending_batches", ())
        owns_cross_ticket = False
        if pending:
            if (len(pending) != 1 or ticket is not pending[0] or ticket.get("posting_failed", False)
                    or ticket.get("posting_complete") is not False or ticket.get("destination_banks") is not self.replica_views):
                raise RuntimeError("normal bank writer does not own the in-flight ticket")
            owns_cross_ticket = True
        elif ticket is not None:
            raise RuntimeError("normal bank writer ticket is stale")
        stream = self._current_stream()
        owner_stream = getattr(runtime, "stream", stream)
        if stream != owner_stream:
            weight_stream = getattr(runtime, "normal_weight_stream", None)
            cache = getattr(runtime, "gpu_replica_cache", None)
            owned_pull = (cache is not None and getattr(cache, "normal_bank_binding", None) is self
                          and stream == getattr(cache, "pull_stream", None))
            migration_stream = getattr(runtime, "normal_cross_migration_stream", None)
            owned_cross_stream = (owns_cross_ticket and migration_stream is not None and stream == migration_stream)
            if (owned_pull or owned_cross_stream
                    or (getattr(runtime, "normal_async_weight_transfer_enabled", False) and stream == weight_stream)):
                event = self.access.get("done")
                if self.access.get("pending", False):
                    if event is None:
                        raise RuntimeError("normal bank lacks consumer completion evidence")
                    stream.wait_event(event)
            else:
                raise RuntimeError("normal bank write requires an ordered owning stream")

    def begin_consumer(self, runtime):
        self.check(runtime)
        certificate = self.access.get("batch_certificate")
        if certificate is not None:
            self.validate_batch_certificate(runtime, certificate[0])
        stream = self._current_stream()
        if stream != getattr(runtime, "stream", stream):
            raise RuntimeError("normal FFN consumer requires its owning stream")
        if self.access.get("reader") is not None:
            raise RuntimeError("normal bank already has an active FFN consumer")
        for state in getattr(runtime, "_cross_pending_batches", ()):
            if state.get("posting_failed", False) or state.get("posting_complete") is not True:
                raise RuntimeError("normal FFN consumer overlaps an uncommitted post")
        token = object()
        self.access["reader"] = token
        return token

    def finish_consumer(self, runtime, token):
        self.check(runtime)
        if token is None or token is not self.access.get("reader"):
            raise RuntimeError("normal FFN consumer lease is stale")
        stream = self._current_stream()
        if stream != getattr(runtime, "stream", stream):
            raise RuntimeError("normal FFN consumer release requires its owning stream")
        event = self.access.get("done")
        if event is None:
            event = torch.musa.Event()
        event.record(stream)
        self.access.update(done=event, pending=True, reader=None)

    def consumer_complete(self, runtime):
        self.check(runtime)
        if self.access.get("reader") is not None:
            return False
        if self.access.get("pending", False):
            event = self.access.get("done")
            if event is None or not event.query():
                return False
            self.access["pending"] = False
        return True

    def check(self, runtime):
        if runtime is not self.owner or getattr(runtime, "normal_bank_binding", None) is not self:
            raise RuntimeError("normal replica bank owner binding differs")
        for name, expected in (("home_fp8_weights", self.home_views), ("replica_fp8_weights", self.replica_views), ("fp8_transfer_banks",
                                                                                                                    self.transfer_views)):
            if getattr(runtime, name, None) is not expected:
                raise RuntimeError("normal replica bank views changed without retirement")

    def _check_ipc_views(self, ipc):
        self.check(self.owner)
        expected = tuple(t for pair in self.transfer_views[1] for t in pair)
        actual = tuple(ipc.replica_weights)
        if len(actual) != len(expected) or any(a is not b for a, b in zip(actual, expected)):
            raise RuntimeError("normal IPC destination does not belong to the bound bank")

    def check_ipc(self, ipc):
        self._check_ipc_views(ipc)
        if getattr(ipc, "normal_bank_binding", None) is not self:
            raise RuntimeError("normal IPC owner binding differs")

    def attach_ipc(self, ipc):
        self._check_ipc_views(ipc)
        previous = getattr(ipc, "normal_bank_binding", None)
        if previous is not None and previous is not self:
            raise RuntimeError("normal IPC already belongs to another bank")
        ipc.normal_bank_binding = self


def bind_normal_replica_bank(layer, runtime, banks):
    # Metadata only, at binding time. Retain the original storage even if an
    # unsupported caller later swaps Tensor.data; never recompute this per layer.
    if set(banks) != {"w13_weight", "w13_scale", "w2_weight", "w2_scale"}:
        raise ValueError("normal bank binding requires all weight and scale roots")
    storages = tuple(value.untyped_storage() for _, value in sorted(banks.items()))
    signature = tuple((name, id(value), str(value.device), value.dtype, tuple(value.shape), tuple(value.stride()), value.storage_offset(),
                       storage.data_ptr()) for (name, value), storage in zip(sorted(banks.items()), storages))
    previous = getattr(layer, "_probeep_normal_bank_binding", None)
    if previous is not None:
        previous.check(runtime)
        if previous.banks is not banks or previous.signature != signature:
            raise RuntimeError("normal layer bank cannot be rebound without retirement")
        return previous
    if getattr(runtime, "normal_bank_binding", None) is not None:
        raise RuntimeError("normal runtime already owns another layer bank")
    roots = {(str(value.device), storage.data_ptr()) for (_, value), storage in zip(sorted(banks.items()), storages)}
    for views in (runtime.home_fp8_weights, runtime.replica_fp8_weights, *runtime.fp8_transfer_banks):
        for pair in views:
            for value in pair:
                if (str(value.device), value.untyped_storage().data_ptr()) not in roots:
                    raise ValueError("normal runtime view is not backed by this layer bank")
    binding = NormalReplicaBankBinding(runtime, banks, signature, storages, runtime.home_fp8_weights, runtime.replica_fp8_weights,
                                       runtime.fp8_transfer_banks)
    layer._probeep_normal_bank_binding = binding
    runtime.normal_bank_binding = binding
    return binding


def _install_normal_receive_consumers(dispatcher):
    """Track early-freed receives for official and replica FFN consumers."""
    original = dispatcher.dispatch_b
    if getattr(original, "_probeep_receive_consumers", False):
        return

    original_combine_a = getattr(dispatcher, "combine_a", None)
    original_combine_b = getattr(dispatcher, "combine_b", None)

    @functools.wraps(original)
    def dispatch_b(self, *args, **kwargs):
        # Counter storage belongs to the shared Buffer. Handle consumption by
        # one dispatcher is independent of completion on its communication
        # stream, so it cannot authorize another dispatcher's slot reuse.
        buffer = None
        ring_slots = None
        legacy_lock = None
        get_buffer = getattr(self, "_get_buffer", None)
        if callable(get_buffer):
            buffer = get_buffer()
            ring_slots = getattr(buffer, "normal_counter_ring_slots", None)
            if ring_slots is not None:
                if type(ring_slots) is not int or ring_slots <= 0:
                    raise ValueError("native normal counter ring capacity must be positive")
            else:
                legacy_lock = getattr(buffer, "_probeep_legacy_dispatch_lock", None)
                if legacy_lock is None:
                    legacy_lock = buffer.__dict__.setdefault("_probeep_legacy_dispatch_lock", threading.Lock())

        # The native buffer owns the authoritative generation.  Read it before
        # and after dispatch so the Python handle table cannot silently drift
        # from the counter slot selected by the C++ ring.  Test doubles and the
        # released wheel do not expose this optional getter and retain the
        # bounded Python sequence below.
        native_generation_before = None
        get_generation = None
        if buffer is not None:
            get_generation = getattr(buffer, "get_normal_dispatch_generation", None)
            if callable(get_generation):
                native_generation_before = once_home.generation_before(buffer, get_generation())
        if legacy_lock is None:
            output = original(self, *args, **kwargs)
        else:
            # Released wheels have no slot-reclamation contract. Keep one
            # immutable completion certificate per Buffer; wait only for its
            # prior dispatch, leaving FFN and unrelated streams asynchronous.
            with legacy_lock:
                completion = getattr(buffer, "_probeep_legacy_dispatch_complete", None)
                if completion is not None:
                    completion.synchronize()
                output = original(self, *args, **kwargs)
                completion = torch.musa.Event()
                completion.record(buffer.get_comm_stream())
                buffer._probeep_legacy_dispatch_complete = completion
        native_generation = None
        if callable(get_generation):
            native_generation = get_generation()
            if (native_generation_before is not None and native_generation != native_generation_before + 1):
                raise RuntimeError("native normal dispatch did not advance exactly one generation")
        # DeepEP's dispatcher stores the native layout handle in
        # ``self.handle``.  With two-batch overlap another dispatch can replace
        # that member before this batch reaches combine.  Bind the handle to
        # the immutable route tensor returned by this dispatch instead; the
        # combine side consumes exactly one generation and then retires it.
        route_ids = getattr(output, "topk_ids", None)
        handle = getattr(self, "handle", None)
        if handle is None:
            # Lightweight unit doubles do not model the native dispatcher
            # handle.  The installed DeepEP implementation always has
            # ``_dispatch_core`` and must fail closed when it returns none.
            if hasattr(self, "_dispatch_core"):
                raise RuntimeError("normal dispatch returned no native handle")
        else:
            table = getattr(self, "_probeep_generation_handles", None)
            if table is None:
                table = {}
                self._probeep_generation_handles = table
                self._probeep_generation = 0
            if native_generation is None:
                self._probeep_generation += 1
                generation = self._probeep_generation
            else:
                generation = native_generation
                if generation <= getattr(self, "_probeep_last_dispatch_generation", 0):
                    raise RuntimeError("native normal dispatch generation regressed")
            key = id(route_ids) if route_ids is not None else id(output.hidden_states)
            if key in table:
                raise RuntimeError("normal dispatch handle generation was reused before combine")
            native_slot = ((native_generation - 1) % ring_slots if native_generation is not None else None)
            table[key] = dict(generation=generation,
                              handle=handle,
                              route_ids=route_ids,
                              hidden_states=output.hidden_states,
                              consumed=False,
                              native_generation=native_generation,
                              native_slot=native_slot)
            self._probeep_last_dispatch_generation = generation
        values = output.hidden_states
        if values.device.type == "musa":
            # These allocations belong to the communication stream. The FFN
            # preprocessor disposes them before combine rejoins its reader.
            consumer = torch.musa.current_stream(values.device)
            values.record_stream(consumer)
            if output.hidden_states_scale is not None:
                output.hidden_states_scale.record_stream(consumer)
        return output

    @functools.wraps(original_combine_a) if original_combine_a is not None else (lambda fn: fn)
    def combine_a(self, *args, **kwargs):
        if kwargs:
            if set(kwargs) != {"hidden_states", "topk_ids", "topk_weights"}:
                return original_combine_a(self, *args, **kwargs)
            hidden_states = kwargs["hidden_states"]
            topk_ids = kwargs["topk_ids"]
            topk_weights = kwargs["topk_weights"]
        else:
            if len(args) != 3:
                return original_combine_a(self, *args)
            hidden_states, topk_ids, topk_weights = args
        table = getattr(self, "_probeep_generation_handles", None) or {}
        key = id(topk_ids)
        entry = table.get(key)
        if entry is None:
            # Cached normal dispatches may omit top-k tensors.  They still
            # have one outstanding generation, and FIFO is safe because the
            # cached path is single-flight by construction.
            outstanding = list(table.items())
            if len(outstanding) == 1:
                _, entry = outstanding[0]
                entry["consumed"] = True
        if entry is None:
            raise RuntimeError("normal combine has no matching dispatch generation")
        entry["consumed"] = True
        try:
            result = original_combine_a(self, hidden_states=hidden_states, topk_ids=topk_ids, topk_weights=topk_weights)
        except TypeError:
            result = original_combine_a(self, hidden_states, topk_ids, topk_weights)
        if not isinstance(result, tuple) or len(result) != 2:
            raise RuntimeError("unexpected normal combine_a result shape")
        previous_event = result[1]
        return result[0], ("probeep_generation", entry["generation"], entry["handle"], previous_event, key, entry.get("native_generation"),
                           entry.get("native_slot"))

    @functools.wraps(original_combine_b) if original_combine_b is not None else (lambda fn: fn)
    def combine_b(self, *args):
        if len(args) != 2:
            return original_combine_b(self, *args)
        output, generation_state = args
        if (not isinstance(generation_state, tuple) or len(generation_state) not in (4, 5, 7)
                or generation_state[0] != "probeep_generation"):
            return original_combine_b(self, output, generation_state)
        _, generation, handle, previous_event = generation_state[:4]
        key = generation_state[4] if len(generation_state) in (5, 7) else None
        native_generation = generation_state[5] if len(generation_state) == 7 else None
        native_slot = generation_state[6] if len(generation_state) == 7 else None
        if native_generation is not None and native_slot is None:
            raise RuntimeError("native normal handle lost its counter-ring slot")
        # Native normal handles are self-contained route tuples, so two
        # in-flight batches may reach combine in a different order from their
        # dispatch generations.  The route-keyed table is the retirement
        # authority: a live key must still point at this exact generation.
        # Keep the old monotonic check only for the legacy four-field state,
        # which has no key and therefore has no independent duplicate marker.
        table = getattr(self, "_probeep_generation_handles", None)
        if key is not None:
            entry = table.get(key) if table is not None else None
            if entry is None or entry.get("generation") != generation:
                raise RuntimeError("normal combine generation was consumed twice")
        elif generation <= getattr(self, "_probeep_last_combined_generation", 0):
            raise RuntimeError("normal combine generation was consumed twice")
        self.handle = handle
        result = original_combine_b(self, output, previous_event)
        self._probeep_last_combined_generation = max(generation, getattr(self, "_probeep_last_combined_generation", 0))
        if key is not None and table is not None:
            table.pop(key, None)
        return result

    dispatch_b._probeep_receive_consumers = True
    dispatcher.dispatch_b = dispatch_b
    if original_combine_a is not None and original_combine_b is not None:
        combine_a._probeep_generation_binding = True
        combine_b._probeep_generation_binding = True
        dispatcher.combine_a = combine_a
        dispatcher.combine_b = combine_b


class OfficialNormalExecutor:
    """One official normal path for both home and accepted replica routes.

    A private dispatcher keeps virtual-expert metadata out of decode graphs.
    Calls are serialized on the runtime stream; replica P2P writes directly
    into the weight bank consumed by the official FFN.
    """

    # DeepGEMM grouped-GEMM compilation is a function of backend and slot
    # geometry, not of a layer's weight storage.  Reuse one runner so a 32-layer
    # hotspot does not pay a fresh 33-expert JIT on every MoE layer.
    _shared_moe_runners = {}
    _logged_runner_reuse = False

    @property
    def gpu_replica_cache(self):
        # Retirement and rebind belong to the runtime. Keep a non-owning view
        # for the executor and its observers, including the cross-publisher check.
        return self.runtime.gpu_replica_cache

    def __init__(self, layer, impl, runtime):
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        self.runtime = runtime
        method = layer.quant_method
        if not method.block_quant or not method.runner.runner_backend.is_deep_gemm():
            raise ValueError("official normal executor requires block-FP8 DeepGEMM")
        self.topk_output = StandardTopKOutput
        self.impl = copy(impl)
        self.impl.num_experts = runtime.world * runtime.slots
        self.impl.num_local_experts = runtime.slots
        # Match the official dispatcher's padding, not the weight quantization block.
        # MUSA's grouped FP8 path keeps the configured DeepGEMM M tile even
        # when JIT compilation is disabled; the dispatcher and admission
        # planner still pad to this tile.  Using ``1`` here makes every tiny
        # relative hotspot look overlapable and sends it through ProbeEP.
        runtime.normal_alignment = int(getattr(deep_gemm_wrapper, "DEEPGEMM_BLOCK_M", 128))
        config = replace(method.runner.config, num_experts=self.impl.num_experts, num_local_experts=runtime.slots)
        runner_key = (
            id(method.runner.runner_backend),
            int(config.num_experts),
            int(config.num_local_experts),
        )
        runner = OfficialNormalExecutor._shared_moe_runners.get(runner_key)
        if runner is None:
            runner = MoeRunner(method.runner.runner_backend, config)
            OfficialNormalExecutor._shared_moe_runners[runner_key] = runner
            print("SGLANG_NORMAL_MOE_RUNNER " + json.dumps(
                dict(layer=getattr(layer, "layer_id", None),
                     rank=runtime.rank,
                     num_experts=int(config.num_experts),
                     num_local_experts=int(config.num_local_experts),
                     shared=False)),
                  flush=True)
        elif not OfficialNormalExecutor._logged_runner_reuse:
            OfficialNormalExecutor._logged_runner_reuse = True
            print("SGLANG_NORMAL_MOE_RUNNER " + json.dumps(
                dict(layer=getattr(layer, "layer_id", None),
                     rank=runtime.rank,
                     num_experts=int(config.num_experts),
                     num_local_experts=int(config.num_local_experts),
                     shared=True)),
                  flush=True)
        self.runner = runner
        quant_info_getter = getattr(method, "_get_deepgemm_quant_info", None) or getattr(method, "_get_hpc_ops_quant_info", None)
        if quant_info_getter is None:
            raise RuntimeError("MoE quantization method exposes no supported quant info")
        banks = layer._probeep_normal_banks
        try:
            source = quant_info_getter(layer)
        except AttributeError:
            if not getattr(method, "block_quant", False):
                raise
            from sglang.srt.layers.moe.moe_runner.hpc_ops import (
                HpcOpsMoeQuantInfo, )

            # Public 5.2 expects hpc_ops_* aliases that DeepEPMoE does not
            # attach.  The prepared quant banks are the authoritative aliases.
            source = HpcOpsMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                block_quant=True,
                global_num_experts=int(layer.num_experts),
                moe_ep_rank=int(layer.moe_ep_rank),
                w13_weight_scale_inv=banks["w13_scale"],
                w2_weight_scale_inv=banks["w2_scale"],
                block_shape=method.quant_config.weight_block_size,
            )
        scale_fields = (
            ("w13_scale", "w13_weight_scale_inv"),
            ("w2_scale", "w2_weight_scale_inv"),
        )
        field_map = {
            bank_name: (source_name if hasattr(source, source_name) else bank_name)
            for bank_name, source_name in (
                ("w13_weight", "w13_weight"),
                ("w2_weight", "w2_weight"),
                *scale_fields,
            )
        }
        for bank_name, source_name in field_map.items():
            value = getattr(source, source_name)
            bank = banks[bank_name]
            if (getattr(layer, "_probeep_normal_bank_alias_active", False)
                    and value.untyped_storage().data_ptr() != bank.untyped_storage().data_ptr()):
                raise ValueError("official home weights no longer alias the prepared "
                                 f"normal bank: {bank_name}")
            if (bank.shape != (runtime.slots, *value.shape[1:]) or bank.dtype != value.dtype or bank.device != value.device):
                raise ValueError("official home weights no longer match the prepared "
                                 "normal bank geometry: " + json.dumps({
                                     "name": bank_name,
                                     "bank_shape": list(bank.shape),
                                     "value_shape": list(value.shape),
                                     "expected_home": runtime.home,
                                     "bank_dtype": str(bank.dtype),
                                     "value_dtype": str(value.dtype),
                                 }))
        self.quant_info = replace(
            source,
            **{
                source_name: banks[bank_name]
                for bank_name, source_name in field_map.items()
            },
        )
        gate, up = banks["w13_weight"].chunk(2, dim=1)
        gate_scale, up_scale = banks["w13_scale"].chunk(2, dim=1)
        weights = ((gate, gate_scale), (up, up_scale), (banks["w2_weight"], banks["w2_scale"]))
        runtime.home_fp8_weights = tuple((w[:runtime.home], s[:runtime.home]) for w, s in weights)
        runtime.replica_fp8_weights = tuple((w[runtime.home:], s[runtime.home:]) for w, s in weights)
        # Transfer fused w13 directly; splitting it adds two P2P messages per expert.
        transfer_weights = ((banks["w13_weight"], banks["w13_scale"]), (banks["w2_weight"], banks["w2_scale"]))
        runtime.fp8_transfer_banks = (tuple((w[:runtime.home], s[:runtime.home]) for w, s in transfer_weights),
                                      tuple((w[runtime.home:], s[runtime.home:]) for w, s in transfer_weights))
        self.bank_binding = bind_normal_replica_bank(layer, runtime, banks)
        runtime.packed_replica_transfer = os.environ.get("PROBEEP_PACKED_REPLICA_TRANSFER") == "1"
        # IPC export is a data-plane cost and can also expose MUSA allocator
        # state before the planner has established that any replica is useful.
        # Keep it lazy for normal prefill by default; sync_weights() materializes
        # it only after a priced planner update contains an actual transfer.
        # The old eager behavior remains an explicit rollback switch.
        defer_data_plane = bool(getattr(runtime, "defer_weight_ipc", False))
        runtime.defer_gpu_replica_cache = bool(defer_data_plane and os.environ.get("PROBEEP_MUSA_GPU_REPLICA_CACHE") == "1")
        if not defer_data_plane:
            self._init_replica_data_plane(layer)
        self.bank_bytes = sum(value.numel() * value.element_size() for value in banks.values())
        self.prepared_input = None
        self.input_workspace = None
        if os.environ.get("PROBEEP_NORMAL_INPUT_WORKSPACE") == "1":
            from sglang.kernels.ops.quantization import fp8_kernel
            from .musa_normal_inputs import NormalInputWorkspace, DispatchEventRetainer

            if not self.impl.use_fp8 or not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
                raise ValueError("normal input workspace requires official FP8 communication")
            self.input_workspace = NormalInputWorkspace(fp8_kernel, scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0)
            self.dispatch_events = DispatchEventRetainer()
            self.dispatch_events.attach(self.impl)

    def _init_replica_data_plane(self, layer, *, prefetch=False):
        """Prepare empty IPC/cache storage; weight admission owns all copies."""
        runtime = self.runtime
        binding = getattr(self, "bank_binding", None)
        if binding is not None:
            binding.check(runtime)
        layer_id = getattr(layer, "layer_id", layer)
        # A cross-owned layer uses the publisher transport. Creating the IPC
        # object there would add a gloo all_gather_object to the layer path and
        # it is not used by any transfer the planner requested. Late layers may
        # still own the same-node IPC/prefetch plane in the same run.
        if not may_create_ipc_plane(runtime.uses_cross_server_now()):
            validate_cross_replica_writer(getattr(runtime, "weight_ipc", None), getattr(runtime, "gpu_replica_cache", None),
                                          getattr(runtime, "normal_prefetch_cache", None))
            if getattr(self, "gpu_replica_cache", None) is not None:
                raise RuntimeError("cross publisher executor retains an IPC/cache writer")
            return
        if runtime.weight_ipc is None and os.environ.get("PROBEEP_MUSA_WEIGHT_IPC") == "1":
            from sglang.srt.distributed.parallel_state import get_tp_group
            from .musa_weight_ipc import ImmutableWeightIPC
            if runtime.packed_replica_transfer:
                raise ValueError("weight IPC and packed replica transfer are mutually exclusive")
            runtime.weight_ipc = ImmutableWeightIPC(*runtime.fp8_transfer_banks,
                                                    runtime.home,
                                                    get_tp_group().cpu_group,
                                                    ranks_per_server=runtime.normal_group_ranks_per_server,
                                                    isolate_peer_streams=os.environ.get("PROBEEP_MUSA_IPC_PEER_STREAMS") == "1",
                                                    destination_stream_copies=os.environ.get("PROBEEP_MUSA_IPC_DST_STREAM") == "1",
                                                    open_sources=getattr(runtime, "normal_weight_ipc_sources", None),
                                                    open_experts=getattr(runtime, "normal_weight_ipc_experts", None))
            runtime.normal_ipc_cpu_group = get_tp_group().cpu_group
            print("SGLANG_NORMAL_WEIGHT_IPC " + json.dumps(
                dict(layer=layer_id,
                     rank=runtime.rank,
                     local_peers=len(runtime.weight_ipc.owners),
                     requested_peers=len(getattr(runtime, "normal_weight_ipc_sources", ()) or ()),
                     isolated_peer_streams=len(runtime.weight_ipc.peer_streams),
                     destination_stream_copies=runtime.weight_ipc.destination_stream_copies,
                     immutable_weight_version=0)),
                  flush=True)
        if binding is not None and runtime.weight_ipc is not None:
            binding.attach_ipc(runtime.weight_ipc)
        if (getattr(runtime, "gpu_replica_cache", None) is None and os.environ.get("PROBEEP_MUSA_GPU_REPLICA_CACHE") == "1"):
            from .musa_replica_cache import GPUReplicaCache
            if runtime.weight_ipc is None or runtime.migration_budget is not None:
                raise ValueError("GPU replica cache requires IPC and server-local planning")
            if (prefetch and os.environ.get("PROBEEP_NORMAL_PREFETCH") == "1"
                    and getattr(runtime, "normal_prefetch_costs", None) is not None):
                from .musa_replica_cache import GPUReplicaPrefetchCache
                group_cost = runtime.normal_prefetch_costs.get("owner_group_control_ms")
                runtime.normal_prefetch_cache = GPUReplicaPrefetchCache(runtime.weight_ipc,
                                                                        runtime.planner_extension,
                                                                        preserves_owner_groups=group_cost is not None)
                runtime.normal_prefetch_cache.timeline_layer = layer_id
                # The outer gate and the cache consume the same fully priced costs.
                runtime.normal_prefetch_cache.admission_costs = runtime.normal_prefetch_costs
                runtime.gpu_replica_cache = runtime.normal_prefetch_cache
            else:
                # Model layers serialize admission; retain one device-local
                # producer queue, with separate last-reader and ready events
                # per layer. A queue per layer slows later normal collectives
                # even after all weight copies have completed.
                with runtime.weight_ipc.destination_prefetch_stream() as writer:
                    runtime.gpu_replica_cache = GPUReplicaCache(runtime.weight_ipc,
                                                                runtime.planner_extension,
                                                                overlap=True,
                                                                separate_pull_check=True,
                                                                pull_stream=writer)
            print("SGLANG_NORMAL_GPU_REPLICA_CACHE " + json.dumps(
                dict(layer=layer_id,
                     rank=runtime.rank,
                     enabled=True,
                     weight_dispatch_overlap=True,
                     separate_pull_check=runtime.gpu_replica_cache.separate_pull_check)),
                  flush=True)

    def _dispatch_a(self, source, topk):
        if self.input_workspace is None:
            prepared = self.impl.dispatch_a(source, topk)
        else:
            from deep_ep import Buffer

            packed = self.input_workspace.quantize(source)
            ids = topk.topk_ids.to(torch.int64)
            event = Buffer.capture() if self.impl.async_finish else None
            prepared = packed, ids, topk.topk_weights, event
        layer_dump.observe_dispatch_stage("dispatch_a", prepared)
        return prepared

    def prepare_input(self, source, route_ids, route_weights):
        if self.prepared_input is not None:
            raise RuntimeError("normal input preparation must be consumed before reuse")
        topk = self.topk_output(topk_weights=route_weights, topk_ids=route_ids, router_logits=None)
        if self.input_workspace is None:
            # Keep the event returned by the official dispatcher.  It marks
            # the quantization stream position that dispatch_b is supposed to
            # consume; creating a second capture later only adds a launch and
            # loses the dispatch_a/dispatch_b ordering contract.
            prepared = self.impl.dispatch_a(source, topk)
            packed, previous_event = prepared[0], prepared[3]
        else:
            packed = self.input_workspace.quantize(source)
            if self.impl.async_finish:
                from deep_ep import Buffer
                previous_event = Buffer.capture()
            else:
                previous_event = None
        self.prepared_input = (source, packed, previous_event)

    def __call__(self, source, route_ids, route_weights):
        runtime = getattr(self, "runtime", None)
        binding = getattr(self, "bank_binding", None)
        if binding is not None:
            binding.check(runtime)
        mark_event = getattr(runtime, "_normal_event_mark", lambda *_: None)
        finish_events = getattr(runtime, "_normal_event_finish", lambda: None)
        # The event path is diagnostic and opt-in.  dispatch_b waits on the
        # official DeepEP event, so dispatch_done is the first safe boundary
        # before the FFN runner consumes the received layout.
        mark_event("dispatch_start")
        if self.prepared_input is None:
            topk = self.topk_output(topk_weights=route_weights, topk_ids=route_ids, router_logits=None)
            dispatch = self.impl.dispatch_b(*self._dispatch_a(source, topk))
            layer_dump.observe_dispatch_stage("dispatch_b", dispatch)
        else:
            from deep_ep import Buffer

            prepared_source, packed, previous_event = self.prepared_input
            self.prepared_input = None
            if prepared_source is not source:
                raise ValueError("prepared normal input belongs to a different batch")
            ids = route_ids.to(torch.int64)
            # The preparation event predates remapping. Capture only after ids
            # are final, on the same runtime stream as input preparation.
            previous_event = Buffer.capture() if self.impl.async_finish else None
            dispatch = self.impl.dispatch_b(packed, ids, route_weights, previous_event)
            layer_dump.observe_dispatch_stage("dispatch_b", dispatch)
        if layer_dump.executor_capture_active():
            layer_dump.observe_executor_boundary("dispatch_received", {"dispatch": dispatch, "handle": self.impl.handle})
        official_path_trace.dispatch_observed(runtime, getattr(dispatch, "num_recv_tokens_per_expert", None))
        mark_event("dispatch_done")
        mark_event("wait_start")
        wait_normal_weights = getattr(runtime, "wait_normal_weights", None)
        if wait_normal_weights is not None:
            wait_normal_weights()
        cache = self.gpu_replica_cache
        if cache is not None:
            cache.wait_ready()
        mark_event("wait_done")
        mark_event("ffn_start")
        mark_event("first_use")
        consumer = None
        result = None
        try:
            if binding is not None:
                consumer = binding.begin_consumer(runtime)
            combine = self.runner.run(dispatch, self.quant_info)
            mark_event("ffn_done")
            if layer_dump.executor_capture_active():
                layer_dump.observe_executor_boundary("before_native_combine", combine)
            result = self.impl.combine_b(*self.impl.combine_a(*combine))
            official_path_trace.dispatch_observed(runtime, getattr(dispatch, "num_recv_tokens_per_expert", None), True)
            if layer_dump.executor_capture_active():
                layer_dump.observe_executor_boundary("after_native_combine", result)
        finally:
            try:
                if consumer is not None:
                    binding.finish_consumer(runtime, consumer)
            finally:
                # Timing remains opt-in. The fixed bank-completion event above
                # is a nonblocking safety marker, not a profiling synchronize.
                finish_events()
        post_cross = getattr(runtime, "post_normal_cross_migration", None)
        if post_cross is not None:
            post_cross()
            if getattr(runtime, "_cross_collective_fence_pending", False):
                # The next decoder layer gathers attention inputs on an
                # overlapping TP subgroup before re-entering this MoE adapter.
                # Retire this publication before returning to that collective.
                runtime._wait_cross_server_publishes_before_collective()
        return result


def nonfinite_summary(value):
    value = value.detach().float().cpu()
    invalid = ~torch.isfinite(value)
    return dict(count=int(invalid.sum()), positions=invalid.nonzero()[:16].tolist())


def parity_failure_details(actual, reference, home, route_ids, route_weights):
    """CPU token/column evidence, including padding; never changes acceptance."""
    actual, reference, home = (value.detach().to(device="cpu", dtype=torch.float64) for value in (actual, reference, home))
    ids = route_ids.detach().cpu()
    weights = route_weights.detach().cpu()
    error = (actual - reference).abs()
    denominator = reference.norm().clamp_min(1e-6)
    routed = (ids >= 0).any(dim=1)
    positions = error.flatten().nan_to_num(nan=float("inf")).topk(min(8, error.numel())).indices.tolist()
    return dict(per_token_max_abs=error.amax(dim=1).tolist(),
                per_token_relative_l2=(error.norm(dim=1) / reference.norm(dim=1).clamp_min(1e-6)).tolist(),
                per_token_different_columns=(error != 0).sum(dim=1).tolist(),
                nonfinite_positions=(~(torch.isfinite(actual) & torch.isfinite(reference))).nonzero()[:16].tolist(),
                relative_l2_float64=float(error.norm() / denominator),
                routed_error_norm=float(error[routed].norm()),
                unrouted_error_norm=float(error[~routed].norm()),
                routed_rows=int(routed.sum()),
                unrouted_rows=int((~routed).sum()),
                largest_errors=[
                    dict(row=index // actual.shape[1],
                         column=index % actual.shape[1],
                         actual=float(actual.flatten()[index]),
                         reference=float(reference.flatten()[index]),
                         home=float(home.flatten()[index]),
                         route_ids=ids[index // actual.shape[1]].tolist(),
                         route_weights=weights[index // actual.shape[1]].tolist()) for index in positions
                ])


def normal_route_fanout(home_ranks, execution_ranks, world, ranks_per_server):
    """Count logical token destinations on CPU; never infer wire bytes or time."""
    if (home_ranks.device.type != "cpu" or execution_ranks.device.type != "cpu" or home_ranks.ndim != 2
            or home_ranks.shape != execution_ranks.shape or ranks_per_server <= 0 or world % ranks_per_server):
        raise ValueError("invalid CPU route fanout contract")
    valid = home_ranks >= 0
    if (not torch.equal(valid, execution_ranks >= 0) or (home_ranks[valid] >= world).any() or (execution_ranks[valid] >= world).any()):
        raise ValueError("invalid route destinations")
    rank_ids = torch.arange(world)
    server_ids = torch.arange(world // ranks_per_server)
    home = (home_ranks.unsqueeze(-1) == rank_ids).any(dim=1)
    execution = (execution_ranks.unsqueeze(-1) == rank_ids).any(dim=1)
    home_servers = (home_ranks.unsqueeze(-1) // ranks_per_server == server_ids).any(dim=1)
    execution_servers = (execution_ranks.unsqueeze(-1) // ranks_per_server == server_ids).any(dim=1)
    return dict(schema=1,
                ranks_per_server=ranks_per_server,
                valid_tokens=int(valid.any(dim=1).sum()),
                routes=int(valid.sum()),
                home_rank_tokens=home.sum(dim=0).tolist(),
                execution_rank_tokens=execution.sum(dim=0).tolist(),
                home_server_tokens=home_servers.sum(dim=0).tolist(),
                execution_server_tokens=execution_servers.sum(dim=0).tolist(),
                added_rank_targets=int((execution & ~home).sum()),
                removed_rank_targets=int((home & ~execution).sum()),
                changed_server_tokens=int((home_servers != execution_servers).any(dim=1).sum()))


def normal_load_audit(runtime):
    """Actual local execution routes; sum across ranks offline, not in timing."""
    # Host bincount/.cpu() of 256-expert histograms hung a 1P1D hotspot
    # under the 300s watchdog. Reuse existing host counters by default and
    # leave GPU admission unknown until the explicit host dump is enabled.
    prefetch_cache = getattr(runtime, "normal_prefetch_cache", None)
    if os.environ.get("PROBEEP_PREFILL_AUDIT_HOST", "0") != "1":
        counters = getattr(runtime, "normal_stage_counters", {}) or {}
        report = getattr(runtime, "normal_admission_report", None) or {}
        gpu_path = prefetch_cache is not None or getattr(runtime, "gpu_replica_cache", None) is not None
        cpu_report = not gpu_path
        return dict(
            audit_schema=3,
            call=runtime.native_normal_calls,
            host_histogram=False,
            admission_scope=("cpu_admission_report"
                             if cpu_report else "gpu_prefetch_not_read" if prefetch_cache is not None else "gpu_replica_not_read"),
            admitted_experts=(report.get("admitted_count") if cpu_report else None),
            new_transfers=(report.get("new_transfers") if cpu_report else None),
            planner_plan=int(counters.get("planner_plan", 0) or 0),
            shared_plan_reuse=int(counters.get("shared_plan_reuse", 0) or 0),
            no_migration_fast_exit=int(counters.get("no_migration_fast_exit", 0) or 0),
            last_execution_mode=getattr(runtime, "last_execution_mode", None),
        )
    # Poll before the existing consumer readback can advance device work. A
    # pending speculative producer is never drained merely to print its state.
    raw_plan = prefetch_cache is not None and prefetch_cache.pull_submitted
    raw_ready = raw_plan and prefetch_cache.ready.query()
    valid = runtime.selected >= 0
    normal_routes = runtime.normal_route_ids()
    route_limit = runtime.slots * runtime.world
    execution_valid = (valid & (normal_routes >= 0) & (normal_routes < route_limit))
    # Empty/invalid destinations are represented by -1 (and, before the
    # native route buffer is materialized, may contain arbitrary scratch
    # values). Keep audit-only bincounts total and in-range instead of
    # crashing the scheduler on a diagnostic path.
    home_routes = runtime.selected[execution_valid]
    routes = normal_routes[execution_valid]
    result = dict(
        audit_schema=2,
        call=runtime.native_normal_calls,
        home_local_loads=torch.bincount(home_routes // runtime.home, minlength=runtime.world).tolist(),
        execution_local_loads=torch.bincount(routes // runtime.slots, minlength=runtime.world).tolist(),
        home_expert_counts=torch.bincount(home_routes, minlength=runtime.world * runtime.home).tolist(),
    )
    if runtime.weight_ipc is not None:
        fanout_valid = execution_valid.cpu()
        result["fanout"] = normal_route_fanout((runtime.selected.cpu() // runtime.home).masked_fill(~fanout_valid, -1),
                                               (normal_routes.cpu() // runtime.slots).masked_fill(~fanout_valid, -1), runtime.world,
                                               runtime.weight_ipc.ranks_per_server)
    # This is an audit-only readback. Production prefetch selection keeps the
    # per-expert benefit matrix on device; the record makes the positive-gain
    # candidate set inspectable without adding a synchronization to the hot
    # path. A missing matrix means the ordinary cache path is in use.
    benefits = getattr(prefetch_cache, "benefits", None)
    if benefits is not None and raw_ready:
        positive = benefits[benefits > 0]
        result["prefetch_benefit"] = dict(
            scope="completed_speculative_selection_not_current_visible_admission",
            candidate_count=int(positive.numel()),
            sum_ms=float(positive.sum().item()) if positive.numel() else 0.0,
            max_ms=float(positive.max().item()) if positive.numel() else 0.0,
            admitted_count=int((prefetch_cache.admitted > 0).sum().item()),
        )
    elif benefits is not None:
        result["prefetch_benefit"] = None
    if prefetch_cache is not None:

        def snapshot(value):
            return None if value is None else value.detach().cpu().tolist()

        def stream_metadata(stream):
            return (None
                    if stream is None else dict(raw=getattr(stream, "musa_stream", None), stream_id=getattr(stream, "stream_id", None)))

        # Route counts are this origin's native-input contribution, not the
        # deduplicated receive-buffer length. Sum origins before slot padding.
        physical_counts = torch.bincount(routes, minlength=route_limit).cpu().tolist()
        replica_routes = sum(count for slot, count in enumerate(physical_counts) if slot % runtime.slots >= runtime.home)
        gates = getattr(runtime, "gates", None)
        positive_input = (valid & (gates > 0)) if gates is not None else None
        positive = (execution_valid & (gates > 0)) if gates is not None else None
        placement = getattr(runtime, "normal_placement", None)
        result.update(audit_schema=4,
                      host_histogram=True,
                      audit_scope="post_forward_diagnostic_not_performance_or_cross_rank_atomic_snapshot",
                      admission_scope="gpu_prefetch_visible_publication_and_resolved_routes",
                      admitted_experts=None,
                      new_transfers=None,
                      valid_input_rows=int(valid.any(dim=1).sum().item()),
                      positive_weight_input_rows=(int(positive_input.any(dim=1).sum().item()) if positive_input is not None else None),
                      invalid_resolved_route_rows=int((valid & ~execution_valid).sum().item()),
                      resolved_physical_slot_counts=physical_counts,
                      resolved_positive_weight_slot_counts=(torch.bincount(normal_routes[positive], minlength=route_limit).cpu().tolist()
                                                            if positive is not None else None),
                      actual_used_replica_routes=replica_routes,
                      physical_count_scope="local_origin_expert_route_rows_sum_origins_then_pad_each_physical_slot",
                      origin_counts=snapshot(getattr(runtime, "counts", None)),
                      normal_placement=({
                          key: snapshot(placement.get(key))
                          for key in ("slot_expert", "slot_count", "replica_expert")
                      } if placement is not None else None),
                      requested_replica_expert=snapshot(getattr(runtime, "replicas", None)),
                      route_map=snapshot(getattr(runtime, "route_map", None)),
                      gpu_prefetch_state=dict(visible_scope="stored_globally_gathered_ready_and_ready_only_publication",
                                              execution_mode=getattr(runtime, "last_execution_mode", None),
                                              resident_axis="destination_physical_replica_slot",
                                              admitted_axis="destination_logical_requested_replica_slot",
                                              route_map_axis="global_logical_slot_to_global_physical_slot",
                                              consumer_stream=stream_metadata(getattr(runtime, "stream", None)),
                                              cache_consumer_stream=stream_metadata(getattr(prefetch_cache, "_consumer_stream", None)),
                                              pull_stream=stream_metadata(getattr(prefetch_cache, "pull_stream", None)),
                                              globally_ready=snapshot(prefetch_cache.globally_ready),
                                              visible_residents=snapshot(prefetch_cache.visible_residents),
                                              visible_admitted=snapshot(prefetch_cache.visible_admitted),
                                              visible_changed=snapshot(prefetch_cache.visible_changed),
                                              raw_plan_available=bool(raw_plan),
                                              raw_ready_at_helper_entry=bool(raw_ready),
                                              raw_scope=("post_pull_local_speculative_mirror_only_local_row_physically_owned" if raw_ready
                                                         else "not_collected_pending" if raw_plan else "not_collected_no_prefetch"),
                                              residents=snapshot(prefetch_cache.residents) if raw_ready else None,
                                              admitted=snapshot(prefetch_cache.admitted) if raw_ready else None,
                                              changed=snapshot(prefetch_cache.changed) if raw_ready else None,
                                              ready_state=snapshot(prefetch_cache.ready_state) if raw_ready else None))
    return result


_ADMISSION_REFUSED = {"reported": False}


def _report_admission_refused(error: Exception, stream=None) -> None:
    """Say once that this process is running unpriced, and why."""
    if _ADMISSION_REFUSED["reported"]:
        return
    _ADMISSION_REFUSED["reported"] = True
    print("SGLANG_NORMAL_ADMISSION unpriced " + json.dumps({
        "reason": "profile refused",
        "error": str(error)[:240],
    }, sort_keys=True),
          flush=True,
          file=stream or sys.stdout)


def normal_admission_costs(profile, runtime, *, allow_pull_mismatch=False):
    """Reject calibration from a different bank shape or payload contract.

    A 2p1d prefill has two bank shapes, one per routing regime, so the document
    may carry a surface for each and the run is priced by the one that matches
    the shape it is actually using.  Selecting a single file per launch meant a
    `skew=100` cell had to be served the cross-node surface and every other cell
    the intra-node one, and getting that wrong killed the scheduler.
    """
    # The module lives beside this one and is imported as a package sibling;
    # an absolute `import normal_admission` does not resolve here, and the
    # silent `except ImportError` fallback it used to sit in hid exactly that
    # mistake for two runs while the scheduler kept dying on the profile it was
    # meant to replace.
    expected = dict(world=runtime.world,
                    home=runtime.home,
                    slots=runtime.slots,
                    hidden=runtime.hidden,
                    intermediate=runtime.intermediate,
                    alignment=runtime.normal_alignment,
                    bytes_per_expert=sum(t[0].numel() * t.element_size() for pair in runtime.fp8_transfer_banks[0] for t in pair))
    # A surfaced document keeps its identity inside each surface, so the
    # surface is chosen first and the pull-path check runs on the surface that
    # was chosen.  Checking the top level first is what refused every 2p1d run:
    # the shipped document has `surfaces`, its top level has no `gpu_execution`
    # at all, so the check saw `measured: null` and unpriced the served path.
    if normal_admission.names(profile):
        # A document that carries surfaces is asserting it can price every
        # shape it names, so a shape it does not name is refused here rather
        # than silently priced by the legacy fields at the top level.
        try:
            profile = normal_admission.select(profile, expected)
        except normal_admission.SurfaceError as error:
            raise ValueError(str(error)) from error
    pull_diff = None
    gpu_cache = getattr(runtime, "gpu_replica_cache", None)
    if gpu_cache is not None or getattr(runtime, "defer_gpu_replica_cache", False):
        execution = dict(
            implementation="gpu_replica_pull_v1",
            ranks_per_server=(gpu_cache.ipc.ranks_per_server if gpu_cache is not None else runtime.normal_group_ranks_per_server),
            overlap=(gpu_cache.pull_stream is not None if gpu_cache is not None else True),
            separate_pull_check=(gpu_cache.separate_pull_check if gpu_cache is not None else True))
        if profile.get("gpu_execution") != execution:
            # "does not match" alone cost three restarts: the refusal is what
            # silently unprices the served path, and which field disagreed is
            # the only actionable fact.
            measured = profile.get("gpu_execution") or {}
            diff = {
                key: {
                    "expected": execution.get(key),
                    "measured": measured.get(key)
                }
                for key in set(execution) | set(measured) if execution.get(key) != measured.get(key)
            }
            if not allow_pull_mismatch:
                raise ValueError("GPU admission calibration does not match the current pull path: " + json.dumps(diff, sort_keys=True))
            pull_diff = {"gpu_execution": diff}
    expected_schema = 2 if (gpu_cache is not None or getattr(runtime, "defer_gpu_replica_cache", False)) else 1
    accepted_scopes = (
        "measured_musa_normal_fp8",
        "measured_musa_1p1d_normal_fp8",
    )
    if (profile.get("schema") != expected_schema or profile.get("shape") != expected or profile.get("scope") not in accepted_scopes
            or not profile.get("evidence")):
        # A plain "does not match" hides which field disagreed, and a mismatch
        # under a non-zero routing skew looks identical to a stale profile.
        measured = profile.get("shape") or {}
        diff = {
            key: {
                "expected": expected.get(key),
                "measured": measured.get(key)
            }
            for key in set(expected) | set(measured) if expected.get(key) != measured.get(key)
        }
        # A profile that matches on shape, scope and evidence but was measured
        # through a different pull path can still seed the price: the pull path
        # changes the copy term only, and that term is either refined by the
        # endogenous floor or replaced by the measured copy price.  The seed is
        # reported so a cell can tell a seeded run from a matching one.
        seeded_costs = normal_admission.seeded_costs(profile,
                                                     shape_diff=diff,
                                                     pull_diff=pull_diff,
                                                     expected_schema=expected_schema,
                                                     accepted_scopes=accepted_scopes,
                                                     allow_pull_mismatch=allow_pull_mismatch)
        if seeded_costs is not None:
            return seeded_costs
        raise ValueError("normal admission requires matching measured MUSA FP8 calibration " + json.dumps(
            {
                "schema": {
                    "expected": expected_schema,
                    "measured": profile.get("schema")
                },
                "scope": profile.get("scope"),
                "has_evidence": bool(profile.get("evidence")),
                "shape_diff": diff,
            },
            sort_keys=True,
            default=str))
    costs = profile["costs"]
    keys = {"ms_per_route", "transfer_ms", "control_ms", "route_ms", "min_gain_ms"}
    # Optional link pair: a two-machine surface prices a same-node copy from its
    # own measurement instead of charging it the crossing price.  Both fields are
    # absent on a single-link surface, which keeps the uniform price.
    # `copy_marginal_ms` is what a copy overlapping the previous ones adds; a
    # shape that has not measured it keeps strict serialisation.
    link_keys = {"transfer_ms_local", "ranks_per_node", "copy_marginal_ms"}
    if (not keys <= set(costs) <= keys | link_keys or any(not math.isfinite(v) or v < 0 for k, v in costs.items() if k in keys)
            or costs["ms_per_route"] <= 0 or costs["transfer_ms"] <= 0 or costs["control_ms"] <= 0
            or ("transfer_ms_local" in costs and
                (not isinstance(costs["transfer_ms_local"],
                                (int, float)) or not math.isfinite(costs["transfer_ms_local"]) or costs["transfer_ms_local"] < 0))
            or ("ranks_per_node" in costs and (not isinstance(costs["ranks_per_node"], int) or costs["ranks_per_node"] <= 0))
            or ("copy_marginal_ms" in costs and
                (not isinstance(costs["copy_marginal_ms"],
                                (int, float)) or not math.isfinite(costs["copy_marginal_ms"]) or costs["copy_marginal_ms"] < 0))):
        raise ValueError("invalid measured normal admission costs")
    result = dict(costs)
    balanced = profile.get("balanced_execution")
    if balanced is not None:
        required = {
            "official_fixed_ms",
            "official_ms_per_token",
            "probeep_fixed_ms",
            "probeep_ms_per_token",
        }
        if not isinstance(balanced, dict) or not required.issubset(balanced):
            raise ValueError("invalid measured balanced-execution profile")
        for key in required:
            value = balanced[key]
            if (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0):
                raise ValueError("invalid measured balanced-execution costs")
        result["balanced_execution"] = {key: float(balanced[key]) for key in required}
        if "crossover_tokens" in balanced:
            result["balanced_execution"]["crossover_tokens"] = float(balanced["crossover_tokens"])
    return result


def normal_prefetch_costs(profile, costs):
    """Use the measured GPU-only admission cost for speculative prefetch.

    The section is optional: the world-16 profile carries the transfer, control
    and route prices but no GPU-only prefetch measurement, and demanding it
    raised `SurfaceError` out of the forward pass - the scheduler died with exit
    code -3 the first time a batch was admitted.  Absence now disables prefetch
    pricing and says so once, so a profile that lacks the section is visible
    instead of fatal.
    """
    prefetch = normal_admission.shared_field(profile, "prefetch_costs", required=False)
    if prefetch is None:
        trace.emit("SGLANG_NORMAL_PREFETCH_COSTS", {
            "reason": "surface_missing",
            "effect": "prefetch pricing disabled",
        }, once=True)
        return None
    control = prefetch.get("control_ms")
    source = prefetch.get("source")
    scope = prefetch.get("scope")
    if scope is None:
        scope = ""
    if (not isinstance(source, str) or not source.strip() or not isinstance(scope, str) or not isinstance(control, (int, float))
            or isinstance(control, bool) or not math.isfinite(control) or control <= 0 or control > costs["control_ms"]):
        raise ValueError("invalid measured GPU prefetch cost")
    result = dict(costs, control_ms=float(control))
    grouped = normal_admission.shared_field(profile, "group_preserving_routes", required=False)
    if grouped is not None:
        guard_ms = grouped.get("guard_control_ms")
        selection_ms = grouped.get("selection_control_ms")
        if (grouped.get("scope") != "same_node_original_owner_partition"
                or grouped.get("native_sha256") != os.environ.get("PROBEEP_PLANNER_PREBUILT_SHA256") or not grouped.get("evidence")
                or grouped.get("added_token_destinations") != 0 or not isinstance(guard_ms, (int, float)) or isinstance(guard_ms, bool)
                or not math.isfinite(guard_ms) or guard_ms <= 0 or not isinstance(selection_ms, (int, float))
                or isinstance(selection_ms, bool) or not math.isfinite(selection_ms) or selection_ms < 0):
            raise ValueError("group-preserving route pricing requires matching measured guard evidence")
        result["owner_group_control_ms"] = float(guard_ms + selection_ms)
        result["control_ms"] += result["owner_group_control_ms"]
    return result


def normal_layout_gate_costs(profile, world, home, *, prefetch=False):
    """Price the selected executor before the gate constructs its runtime."""
    costs = admission_policy.gate_costs(profile, world, home)
    surface = normal_admission.surface_for_world(profile, world, home)
    costs['local_pool_quote_shape'] = local_pool_price.pool_quote_shape(surface)
    if prefetch:
        measured = normal_prefetch_costs(profile, costs)
        # Missing GPU publication measurements cannot turn a priced gate into
        # an unpriced one. Keep the full control allowance in that case.
        if measured is not None:
            costs = measured
    return costs


def require_prefetch_route_cost(profile):
    """Require a measured positive cost for extra normal-plane traffic."""
    # Shape-free by construction: the prefetch knobs are model properties, so
    # they are read from the surfaces that carry them and must agree.
    route_ms = normal_admission.shared_nested(profile, "costs", "route_ms")
    if (not isinstance(route_ms, (int, float)) or isinstance(route_ms, bool) or not math.isfinite(route_ms) or route_ms <= 0):
        raise ValueError("prefetch requires a positive measured route_ms")
    return float(route_ms)


def verify_normal_residency(runtime, *, expected_source_ids=None, expected_source_gates=None, execution_ids=None, execution_gates=None):
    """Diagnostic-only byte hashes and semantic route checks across EP ranks."""
    gpu_cache = getattr(runtime, "gpu_replica_cache", None)
    if gpu_cache is not None:
        gpu_cache.wait_ready()
    visible_cache = getattr(runtime, "normal_prefetch_cache", None)
    residents = (visible_cache.visible_residents.cpu().tolist()
                 if visible_cache is not None else gpu_cache.residents.cpu().tolist() if gpu_cache is not None else runtime.cache.residents)
    placement = torch.tensor(residents, dtype=torch.int32, device=runtime.device)
    placements = torch.empty((runtime.world * runtime.world, len(residents[0])), dtype=torch.int32, device=runtime.device)
    dist.all_gather_into_tensor(placements, placement, group=runtime.metadata)
    placements = placements.cpu().view(runtime.world, runtime.world, -1)
    if not torch.equal(placements, placements[0:1].expand_as(placements)):
        print("SGLANG_NORMAL_PLACEMENT_MISMATCH " + json.dumps(dict(rank=runtime.rank, placements=placements.tolist())), flush=True)
        raise AssertionError("different ranks planned different replica experts")
    wanted = {expert for row in residents for expert in row if expert >= 0}
    hashes = [[[0] * 32 for _ in range(6)] for _ in range(runtime.slots)]
    for slot in range(runtime.slots):
        home = slot < runtime.home
        expert = (runtime.rank * runtime.home + slot if home else residents[runtime.rank][slot - runtime.home])
        if expert not in wanted:
            continue
        bank = runtime.home_fp8_weights if home else runtime.replica_fp8_weights
        index = slot if home else slot - runtime.home
        for part, tensor in enumerate(t for pair in bank for t in pair):
            digest = hashlib.sha256(tensor[index].contiguous().view(torch.uint8).cpu().numpy().tobytes())
            hashes[slot][part] = list(digest.digest())
    local = torch.tensor(hashes, dtype=torch.uint8, device=runtime.device)
    gathered = torch.empty((runtime.world * runtime.slots, 6, 32), dtype=torch.uint8, device=runtime.device)
    dist.all_gather_into_tensor(gathered, local, group=runtime.metadata)
    gathered = gathered.cpu().view(runtime.world, runtime.slots, 6, 32)
    mismatches = []
    for rank, row in enumerate(residents):
        for slot, expert in enumerate(row):
            if expert >= 0:
                for part, name in enumerate(("gate", "gate_scale", "up", "up_scale", "down", "down_scale")):
                    if not torch.equal(gathered[rank, runtime.home + slot, part], gathered[expert // runtime.home, expert % runtime.home,
                                                                                           part]):
                        mismatches.append((rank, slot, expert, name))
    slot_experts = torch.tensor(
        [expert for rank, row in enumerate(residents) for expert in (*range(rank * runtime.home, (rank + 1) * runtime.home), *row)])
    routes = (runtime.normal_route_ids() if execution_ids is None else execution_ids).cpu()
    selected = runtime.selected.cpu()
    route_valid = (routes >= 0) & (routes < slot_experts.numel())
    resolved = slot_experts[routes.clamp(0, slot_experts.numel() - 1)].masked_fill(~route_valid | (selected < 0), -1)
    route_errors = int((resolved != selected).sum())
    source_errors = dict(source_id_errors=None, source_gate_errors=None, execution_id_errors=None, execution_gate_errors=None)
    source_checked = expected_source_ids is not None or expected_source_gates is not None
    if source_checked:
        if expected_source_ids is None or expected_source_gates is None:
            raise ValueError("residency source checks require both original IDs and gates")
        if (expected_source_ids.device.type != "cpu" or expected_source_ids.dtype != torch.int64
                or expected_source_gates.device.type != "cpu" or expected_source_gates.dtype != torch.float32
                or expected_source_ids.shape != selected.shape or expected_source_gates.shape != selected.shape):
            raise ValueError("residency source snapshot requires matching CPU int64 IDs and float32 gates")
        actual_gates = runtime.gates.cpu()
        native_gates = actual_gates if execution_gates is None else execution_gates.cpu()
        if (selected.dtype != torch.int64 or actual_gates.dtype != torch.float32 or native_gates.dtype != torch.float32
                or actual_gates.shape != selected.shape or native_gates.shape != selected.shape or routes.dtype != torch.int64
                or routes.shape != selected.shape):
            raise ValueError("residency execution must retain normal int64 IDs and float32 gate values")
        source_errors = dict(source_id_errors=int((selected != expected_source_ids).sum()),
                             source_gate_errors=int((actual_gates != expected_source_gates).sum()),
                             execution_id_errors=int((resolved != expected_source_ids).sum()),
                             execution_gate_errors=int((native_gates != expected_source_gates).sum()))
    replica_instances = sum(expert >= 0 for row in residents for expert in row)
    record = dict(
        layer=runtime.diagnostic_layer,
        call=runtime.native_normal_calls,
        rank=runtime.rank,
        weight_mismatches=mismatches,
        route_errors=route_errors,
        **source_errors,
        source_snapshot_scope=("pre_stage_original_ids_and_float32_cast_gates_diagnostic_timing"
                               if source_checked else "not_provided_legacy_verify"),
        wanted_experts=sorted(wanted),
        checked_home_instances=len(wanted),
        checked_replica_instances=replica_instances,
        hash_parts=6,
        hash_compared_parts=replica_instances * 6,
        replica_bytes_check_performed=replica_instances > 0,
        residency_scope=("ready_replica_bank_bytes_and_token_routes" if replica_instances else "home_routes_no_ready_replica_bytes"))
    if route_errors:
        record["selected"] = selected.tolist()
        record["routed"] = runtime.routed.cpu().tolist()
        record["route_ids"] = routes.tolist()
        record["resolved"] = resolved.tolist()
        record["residents"] = residents
        counts = runtime.counts.cpu()
        record["sparse_counts"] = [(r, e, int(counts[r, e])) for r, e in counts.nonzero().tolist()]
    print("SGLANG_NORMAL_RESIDENCY " + json.dumps(record), flush=True)
    if mismatches or route_errors or any(value for value in source_errors.values() if value is not None):
        raise AssertionError(f"normal residency mismatch: {record}")


# Printed once per process when the first layer picks its runtime class.
_RUNTIME_CLASS_REPORTED = []


def _install_fake_skew():
    """Confine routing to the owner budget the benchmark asks for.

    `sglang_fake_skew` holds the whole mechanism - the budget tensor, the
    synthetic route pattern and the control-channel setter the bench drives -
    but nothing ever installed it, so `PROBEEP_FAKE_SKEW` only relabelled the
    expectation: every skew>0 cell measured a uniform workload while claiming to
    be a hotspot, and the route gate rejected the cell for it (2026-11-10).

    The install is a no-op unless the launcher asks for it, and it is called
    before the model runs so no layer can capture the pre-injection mapping.
    """
    if os.environ.get("PROBEEP_FAKE_SKEW", "") == "":
        return None
    try:
        import sglang_fake_skew

        sglang_fake_skew.install()
    except Exception as exc:  # noqa: BLE001 - a broken injection must be loud
        # Fail closed: a cell that asked for controlled skew and silently kept
        # real routing measures the wrong workload, which is worse than aborts.
        raise RuntimeError("controlled skew was requested but the injection did not install: "
                           f"{exc!r}") from exc
    print("SGLANG_FAKE_SKEW_INSTALL " + json.dumps(dict(skew_percent=int(sglang_fake_skew.current_skew()))), flush=True)
    return sglang_fake_skew


def install_normal_model_batch_registration(states,
                                            layer_type,
                                            *,
                                            is_extend,
                                            graph_active,
                                            arm_for_batch=None,
                                            runner_type=None,
                                            group_provider=None):
    import functools
    if runner_type is None:
        from sglang.srt.model_executor.model_runner import ModelRunner
        runner_type = ModelRunner
    if group_provider is None:
        from sglang.srt.distributed.parallel_state import get_moe_ep_group
        group_provider = get_moe_ep_group

    def register(runner):
        args = runner.server_args
        if (getattr(runner, "is_draft_worker", None) is not False or runner.spec_algorithm.is_speculative() or runner.ps.pp_size != 1
                or args.attn_cp_size != 1 or args.enable_two_batch_overlap is not False or args.enable_single_batch_overlap is not False
                or args.cpu_offload_gb != 0 or args.enable_memory_saver is not False or args.elastic_ep_backend is not None
                or args.enable_eplb is not False):
            raise ValueError("batch certificate registration requires static single-owner normal prefill")
        model = runner.model
        group = group_provider()
        registry = BatchPlacementRegistry(model, layer_type, states.get, group.device_group, group.cpu_group)
        import json as batch_json
        print("SGLANG_BATCH_MANIFEST " + batch_json.dumps({
            "rank": getattr(runner.ps, "tp_rank", None),
            "layers": registry.manifest.layers,
            "ranks": registry.manifest.ranks,
            "scope": "post_initialize_root_registration"
        }),
              flush=True)
        audit_batches = 0
        original = model.forward

        @functools.wraps(original)
        def registered_root(input_ids, positions, forward_batch, *args, **kwargs):
            nonlocal audit_batches
            if runner.model is not model:
                raise RuntimeError("root model changed without batch manifest registration")
            # This is the existing global DP/EP extend flag, not the local
            # ForwardMode: padded idle peers must enter the same batch vote.
            if graph_active() or not is_extend():
                return original(input_ids, positions, forward_batch, *args, **kwargs)
            batch_id = note_normal_forward_batch(forward_batch)
            if arm_for_batch is not None and arm_for_batch(batch_id) != "probeep":
                return original(input_ids, positions, forward_batch, *args, **kwargs)
            key = normal_root_shape_key(input_ids, positions, forward_batch)
            result = registry.run(batch_id, original, input_ids, positions, forward_batch, *args, shape_key=key, **kwargs)
            # The root-registration unit tests execute this function from a
            # reduced AST namespace.  Keep the production drain hook optional
            # there while retaining the real cross-publish drain in SGLang.
            drain_normal_cross_publishes = globals().get("drain_normal_cross_publishes")
            if drain_normal_cross_publishes is not None:
                drain_normal_cross_publishes(registry.last_runtimes)
            if audit_batches < 3:
                audit_batches += 1
                print("SGLANG_BATCH_ROOT_COMPLETED " + batch_json.dumps({
                    "rank": getattr(runner.ps, "tp_rank", None),
                    "batch": batch_id,
                    "layer_count": len(registry.manifest.layers),
                    "eligible_count": sum(registry.last_flags),
                    "legacy_completed": registry.legacy_batches,
                    "certified_completed": registry.certified_batches,
                    "scope": "host_root_completed_not_device_timing"
                }),
                      flush=True)
            return result

        if os.environ.get("PROBEEP_NORMAL_LAYER_DUMP_DEFERRED", "0") == "1":
            from probeep_runtime.sglang_deferred_trace import prepare_model_trace, root_capture_eligible

            trace = prepare_model_trace(runner, registry.modules)
            if trace is None:
                raise RuntimeError("deferred trace preparation did not provide its root owner")

            @functools.wraps(registered_root)
            def traced_root(input_ids, positions, forward_batch, *args, **kwargs):
                if runner.model is not model:
                    raise RuntimeError("root model changed without batch manifest registration")
                if graph_active() or not is_extend():
                    return registered_root(input_ids, positions, forward_batch, *args, **kwargs)
                batch_id = note_normal_forward_batch(forward_batch)
                return trace.run(lambda: registered_root(input_ids, positions, forward_batch, *args, **kwargs),
                                 batch_id=batch_id,
                                 capture_eligible=root_capture_eligible(input_ids, positions, forward_batch),
                                 root_shape_key=normal_root_shape_key(input_ids, positions, forward_batch))

            model.forward = traced_root
        else:
            model.forward = registered_root
        registered_body = model.forward

        @functools.wraps(registered_body)
        def generation_root(input_ids, positions, forward_batch, *args, **kwargs):
            if graph_active():
                return registered_body(input_ids, positions, forward_batch, *args, **kwargs)
            with normal_root_forward_scope(forward_batch,
                                           expected_layer_ids=registry.manifest.layers,
                                           expected_layer_ids_source="certificate_manifest") as root:
                if is_extend():
                    root.begin_normal()
                note_normal_forward_batch(forward_batch)
                return registered_body(input_ids, positions, forward_batch, *args, **kwargs)

        model.forward = generation_root
        return registry

    install_model_runner_batch_registration(runner_type, register)


def install_normal_forward_batch_epoch(*, is_extend, graph_active, runner_type=None, layer_type=None):
    """Own each eager root invocation without changing graph execution."""
    import functools
    if runner_type is None:
        from sglang.srt.model_executor.model_runner import ModelRunner
        runner_type = ModelRunner

    def register(runner):
        model = runner.model
        original = model.forward
        expected_layers = None
        if layer_type is not None:
            from probeep_runtime.placement_reuse import collect_normal_moe_layer_ids
            expected_layers = collect_normal_moe_layer_ids(model, layer_type)

        @functools.wraps(original)
        def registered_root(input_ids, positions, forward_batch, *args, **kwargs):
            if runner.model is not model:
                raise RuntimeError("root model changed without normal generation registration")
            if graph_active():
                return original(input_ids, positions, forward_batch, *args, **kwargs)
            with normal_root_forward_scope(forward_batch,
                                           expected_layer_ids=expected_layers,
                                           expected_layer_ids_source="model_module_registry") as root:
                # The global normal-EP predicate includes padded idle peers.
                # If padding sets it only inside the model, the normal MoE
                # entry claims this same scope later. Pure decode never claims
                # a normal generation, and graph replay does not enter here.
                if is_extend():
                    root.begin_normal()
                note_normal_forward_batch(forward_batch)
                return original(input_ids, positions, forward_batch, *args, **kwargs)

        model.forward = registered_root
        return None

    install_model_runner_batch_registration(runner_type, register)


def install(variant):
    from sglang.srt.layers.dp_attention import (
        get_is_extend_in_batch,
        set_is_extend_in_batch,
    )
    from sglang.srt.layers.moe.ep_moe.layer import DeepEPMoE, get_moe_impl_class
    from sglang.srt.layers.moe.token_dispatcher.deepep import _DeepEPDispatcherImplNormal

    if variant not in ("deepep", "probeep"):
        raise ValueError("expected deepep or probeep")
    _install_fake_skew()
    _install_deepep_auto_qps_override()
    _install_normal_receive_consumers(_DeepEPDispatcherImplNormal)
    from deep_ep import Buffer as OfficialBuffer

    print("SGLANG_NORMAL_RECEIVE_CONSUMERS shared_official_and_probeep", flush=True)
    extension_name = os.environ.get("PROBEEP_PLANNER_EXTENSION", "probeep_sglang_top6_cpp")
    kernels = importlib.import_module(extension_name)
    planner_capacity = PlannerCapacity(kernels.get_planner_config()["max_tokens"]) if variant == "probeep" else None
    benchmark_toggle = None
    if os.environ.get("PROBEEP_BENCH_CONTROL_HOST"):
        from . import benchmark_toggle as benchmark_toggle_module

        benchmark_toggle = benchmark_toggle_module
    states = weakref.WeakKeyDictionary()
    fp8_mode = os.environ.get("PROBEEP_SGLANG_FP8") == "1"
    # The scheduler process loses most PROBEEP_* names to a launcher-side
    # filter, so name the two inputs that choose the runtime class and how
    # many switches the overlay restored: a cell with fp8_mode False runs
    # HighThroughputExpertRuntime, which has no planner and no cross-server
    # plane, and every latency row from it is the official path.
    print("SGLANG_NORMAL_PATCH_ENV " + json.dumps(
        dict(pid=os.getpid(),
             fp8_mode=fp8_mode,
             variant=str(variant),
             overlay=len(APPLIED_RUNTIME_ENV),
             profile=os.environ.get("PROBEEP_NORMAL_ADMISSION_PROFILE"),
             replica_slots=os.environ.get("PROBEEP_MUSA_REPLICA_SLOTS"))),
          flush=True)
    # Root identity pins the arm and validates collective order. A first
    # agreed candidate may be reused within that root; each layer's planner
    # still consumes its own current routes and independently admits copies.
    gate_batch_reuse = os.environ.get("PROBEEP_NORMAL_GATE_BATCH_REUSE", "1") != "0"
    if (fp8_mode and variant == "probeep" and os.environ.get("PROBEEP_NORMAL_SKIP_BANK") != "1"):
        install_normal_weight_banks(int(os.environ.get("PROBEEP_MUSA_REPLICA_SLOTS", "16")))
    _adapt_base = os.environ.get("PROBEEP_NORMAL_DISPATCH_BASE", "0") == "1"
    original = DeepEPMoE.forward_impl
    _OfficialFusedMoE = None
    if _adapt_base:
        # DeepEPMoE inherits this body. Calling the subclass attribute after
        # installing the base dispatch sends super().forward_impl back through
        # the adapter, so official warmup/fallback must retain the unwrapped
        # base callable captured before installation.
        try:
            from sglang.srt.layers.moe.fused_moe_triton.layer import (
                FusedMoE as _OfficialFusedMoE, )
        except ImportError:
            try:
                from sglang.srt.layers.moe.fused_moe.layer import (
                    FusedMoE as _OfficialFusedMoE, )
            except ImportError:  # build without that backend
                _OfficialFusedMoE = None
        if _OfficialFusedMoE is not None:
            original = _OfficialFusedMoE.forward_impl
    once_home.install(_DeepEPDispatcherImplNormal, OfficialBuffer, original)

    def run_official(layer, hidden_states, topk_output, *, agreed_gate=False, data_group=None, batch_id=None):
        """Run normal DeepEP eager A2A off a Graph-owned current stream."""
        execution = current_batch_placement_execution()
        if execution is not None:
            execution.claim_official(layer.layer_id, batch_id=batch_id, globally_agreed=agreed_gate, data_group=data_group)
        if os.environ.get("PROBEEP_GRAPH_BACKEND_DECODE") != "breakable":
            return original(layer, hidden_states, topk_output)
        device_module = torch.get_device_module()
        if device_module.is_current_stream_capturing():
            return original(layer, hidden_states, topk_output)
        current = device_module.current_stream()
        default = device_module.default_stream()
        if current == default:
            return original(layer, hidden_states, topk_output)
        default.wait_stream(current)
        with device_module.stream(default):
            result = original(layer, hidden_states, topk_output)
        current.wait_stream(default)
        return result

    if layer_dump.enabled():
        untraced_official = run_official

        def traced_official(layer, hidden_states, topk_output, **options):

            def metadata():
                batch_id = options.get("batch_id")
                if batch_id is None:
                    batch_id = _normal_explicit_batch_identity(layer, hidden_states, topk_output)
                arm = (benchmark_toggle.current_arm_for_batch(batch_id) if benchmark_toggle is not None else variant)
                return {
                    "variant": arm,
                    "rank": dist.get_rank(),
                    "layer": layer.layer_id,
                    "batch": batch_id,
                    "mode": "fp8" if fp8_mode else "bf16"
                }

            return layer_dump.capture_official_call(lambda: untraced_official(layer, hidden_states, topk_output, **options),
                                                    hidden_states,
                                                    topk_output.topk_ids,
                                                    topk_output.topk_weights,
                                                    metadata=metadata,
                                                    capture_active=lambda: _normal_graph_capture_active() or not get_is_extend_in_batch())

        run_official = traced_official

    audit = os.environ.get("PROBEEP_PREFILL_AUDIT") == "1"
    verify = os.environ.get("PROBEEP_PREFILL_VERIFY") == "1"
    finite_only = os.environ.get("PROBEEP_PREFILL_VERIFY") == "finite"
    residency_check = os.environ.get("PROBEEP_PREFILL_RESIDENCY_CHECK") == "1"
    natural_safe_fallback = (os.environ.get("PROBEEP_NATURAL_SAFE_FALLBACK", "0") == "1")
    admission_profile = None
    profile_path = os.environ.get("PROBEEP_NORMAL_ADMISSION_PROFILE")
    if profile_path and fp8_mode and variant == "probeep":
        with open(profile_path) as profile_file:
            admission_profile = json.load(profile_file)
        # Interval reuse remaps each current batch against the last immutable
        # placement. The admission decision is held for the reuse window;
        # the default remains 1 for fresh demand every prefill.
        print("SGLANG_NORMAL_ADMISSION_PROFILE " + json.dumps(admission_profile), flush=True)

    # Prefetch is only meaningful when the measured normal data-plane delta is
    # positive.  Fail at setup instead of silently running 47 layers with an
    # unpriced route term that the device selector must reject.
    prefetch_requested = os.environ.get("PROBEEP_NORMAL_PREFETCH") == "1"
    if residency_check:
        if (variant != "probeep" or not fp8_mode or not prefetch_requested or verify or finite_only):
            raise ValueError("prefetch residency diagnostic requires FP8 ProbeEP prefetch and "
                             "PROBEEP_PREFILL_VERIFY=0 to retain the production gates")
        print("SGLANG_NORMAL_RESIDENCY_CHECK " + json.dumps(
            dict(enabled=True,
                 pid=os.getpid(),
                 verify=False,
                 extra_home_ffn=True,
                 timing_perturbed=True,
                 scope="production_prefetch_source_routes_bank_bytes_and_home_ffn_not_performance")),
              flush=True)
    if prefetch_requested and admission_profile is not None:
        require_prefetch_route_cost(admission_profile)

    prefetch_scheduler = None
    if prefetch_requested:
        from .musa_replica_cache import LayerPrefetchScheduler

        if (variant != "probeep" or not fp8_mode or admission_profile is None or os.environ.get("PROBEEP_NORMAL_IMBALANCE_GATE", "1") == "0"
                or os.environ.get("PROBEEP_MUSA_REPLAN_INTERVAL", "1") != "1" or os.environ.get("PROBEEP_MUSA_GPU_REPLICA_CACHE") != "1"):
            raise ValueError("prefetch requires FP8, measured costs, GPU cache, fresh per-layer planning and the batch imbalance gate")
        prefetch_scheduler = LayerPrefetchScheduler(normal_admission.shared_field(admission_profile, "prefetch_windows"))

    if os.environ.get("PROBEEP_NORMAL_BATCH_CERTIFICATE", "0") == "1":
        if (variant != "probeep" or not fp8_mode or verify or finite_only or natural_safe_fallback or prefetch_requested
                or int(os.environ.get("PROBEEP_MUSA_REPLAN_INTERVAL", "1")) <= 1
                or int(os.environ.get("PROBEEP_NORMAL_LAYER_LIMIT", "0")) > 0):
            raise ValueError("batch certificate mode requires full-model stable FP8 ProbeEP prefill")
        install_normal_model_batch_registration(
            states,
            DeepEPMoE,
            is_extend=get_is_extend_in_batch,
            graph_active=_normal_graph_capture_active,
            arm_for_batch=(benchmark_toggle.current_arm_for_batch if benchmark_toggle is not None else None))
        print("SGLANG_NORMAL_BATCH_CERTIFICATE_REGISTERED", flush=True)
    elif variant == "probeep" and fp8_mode:
        # The same root owner serves intra- and cross-server gates, including
        # attention paths that do not call ``forward_extend``.
        install_normal_forward_batch_epoch(
            is_extend=get_is_extend_in_batch,
            graph_active=_normal_graph_capture_active,
            layer_type=DeepEPMoE,
        )
        print("SGLANG_NORMAL_BATCH_EPOCH_REGISTERED", flush=True)

    def forward(layer, hidden_states, topk_output):
        official_path_trace.note("adapter_entry",
                                 rank=(dist.get_rank() if dist.is_initialized() else None),
                                 layer=getattr(layer, "layer_id", None),
                                 extend=bool(get_is_extend_in_batch()))
        # Decode graph warmup runs an eager "normal" body with
        # is_extend_in_batch forced true.  Keep ProbeEP's coupled planner and
        # all-reduces out of that setup; graph capture and replay remain the
        # official implementation and must never be disabled.
        if _normal_graph_capture_active():
            if current_batch_placement_execution() is not None:
                raise RuntimeError("batch certificate root scope requires eager prefill")
            if fp8_mode and variant == "probeep":
                validate_normal_graph_weight_banks(layer, pin=True)
            graph_backend = os.environ.get("PROBEEP_GRAPH_BACKEND_DECODE", "full").lower()
            if (os.environ.get("PROBEEP_NORMAL_CAPTURE_TRACE") == "1" and not getattr(forward, "_capture_bypass_logged", False)):
                forward._capture_bypass_logged = True
                print("SGLANG_NORMAL_CAPTURE_BYPASS " + json.dumps(
                    dict(
                        layer=getattr(layer, "layer_id", None),
                        rank=dist.get_rank(),
                        graph_backend=graph_backend,
                        reason=("official_normal_breakable_warmup"
                                if graph_backend == "breakable" else "official_low_latency_graph_warmup"),
                    )),
                      flush=True)
            if graph_backend == "breakable":
                # Breakable graph executes A2A outside the captured region.
                # During eager warmup, initialize the official normal body
                # under the common MAX_LEN geometry. During actual capture,
                # use the same zero-output stub as the official capture pass.
                dispatcher, = layer.dispatcher._inners
                impl = dispatcher._get_impl()
                device_module = torch.get_device_module()
                if not device_module.is_current_stream_capturing():
                    official_path_trace.note("breakable_warmup", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
                    return run_official(layer, hidden_states, topk_output)
                register_deepep_buffer_initializer(impl._get_buffer)
                return torch.zeros_like(hidden_states)
            # SGLang's eager graph warmup calls this method after forcing the
            # sticky normal flag to true.  Running normal dispatch here makes
            # DP-attention ranks enter different CPU-wait collectives.  Warmup
            # the official graph-compatible low-latency body instead, then
            # restore the caller's forced normal value for real Prefill.
            replay_is_extend = get_is_extend_in_batch()
            set_is_extend_in_batch(False)
            official_path_trace.note("graph_warmup_low_latency", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
            try:
                return original(layer, hidden_states, topk_output)
            finally:
                set_is_extend_in_batch(replay_is_extend)
        # ProbeEP owns the normal prefill path only.  Decode must retain the
        # official dispatcher because its graph/low-latency contract differs.
        if not get_is_extend_in_batch():
            if current_batch_placement_execution() is not None:
                raise RuntimeError("batch certificate root scope requires eager prefill")
            if fp8_mode and variant == "probeep":
                deactivate_normal_weight_banks(layer)
            official_path_trace.note("decode_body", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
            return original(layer, hidden_states, topk_output)
        dispatcher, = layer.dispatcher._inners
        impl = dispatcher._get_impl()
        if not isinstance(impl, _DeepEPDispatcherImplNormal):
            # This gate decides whether ProbeEP runs at all, and its result was
            # invisible: the official body produces the same logits and no
            # audit line, so a fallback here is indistinguishable from ProbeEP
            # being absent.  Name the actual impl class instead of asserting it
            # is not the normal one.
            official_path_trace.note("dispatcher_impl",
                                     rank=dist.get_rank(),
                                     layer=getattr(layer, "layer_id", None),
                                     impl_class=type(impl).__name__)
            if os.environ.get("PROBEEP_NORMAL_REQUIRE_DEEPEP", "0") == "1":
                raise AssertionError("ProbeEP requires the DeepEP normal dispatcher, got "
                                     f"{type(impl).__module__}.{type(impl).__qualname__}; "
                                     "refusing the official fallback")
            return run_official(layer, hidden_states, topk_output)
        root = current_normal_root_forward()
        root_generation = None
        if root is not None:
            # This entry has already established the global normal-EP mode,
            # including ranks whose local ForwardMode was IDLE at the root.
            root_generation = root.begin_normal()
            note_normal_forward_batch(root.forward_batch)
        batch_identity = globals().get("_normal_explicit_batch_identity", lambda *_: None)(layer, hidden_states, topk_output)
        try:
            _benchmark_toggle = benchmark_toggle
        except NameError:
            _benchmark_toggle = None
        active_variant = (_benchmark_toggle.current_arm_for_batch(batch_identity) if _benchmark_toggle is not None else variant)
        cross_barrier_required = cross_server_collective_mode()
        # A globally agreed no-migration gate does not need the cross publish
        # collective.  Keeping the barrier for balanced batches paid one
        # empty publish per MoE layer, which made cross-server ProbeEP slower
        # than the official executor even when zero bytes were eligible.  The
        # gate decision is reduced across the EP group before this branch, so
        # every rank takes the same official path.  Hot batches retain the
        # barrier and the publish protocol below; setting this switch to 0 is
        # the explicit conservative rollback for a deployment that cannot
        # guarantee the batch gate.
        if (cross_barrier_required and os.environ.get("PROBEEP_CROSS_SERVER_BALANCED_FALLBACK", "1") == "1"):
            cross_barrier_required = False
        if _benchmark_toggle is not None:
            try:
                if _benchmark_toggle.admission_disabled():
                    cross_barrier_required = False
            except (AttributeError, NameError):
                pass
        official_path_trace.execution_identity(active_variant, batch_identity)
        # ProbeEP reuses the DeepEP communication buffer.  In natural
        # single-arm deployments there is no benchmark controller to run an
        # official warmup first, so initialize the official path once on the
        # first prefill MoE layer of each rank.
        #
        # A benchmark cell that switches arms back and forth re-enters probeep
        # on every block, and the DeepEP dispatch counters left behind by the
        # previous probeep block make the next dispatch wait until it times out
        # ("DeepEP error: timeout (dispatch CPU)").  Keying the one-time warmup
        # on the arm instead of the process re-initialises the official path on
        # every re-entry, which is the state the timeout needs.
        if (active_variant == "probeep" and os.environ.get("PROBEEP_NATURAL_WARMUP_FIRST", "1") == "1"
                and not getattr(forward, "_natural_warmup_done", False)):
            forward._natural_warmup_done = True
            if _benchmark_toggle is not None:
                _benchmark_toggle.note_forward("deepep")
            print("SGLANG_NATURAL_DEEPEP_WARMUP_BEGIN " + json.dumps(dict(
                layer=getattr(layer, "layer_id", None),
                rank=dist.get_rank(),
            )),
                  flush=True)
            official_path_trace.note("natural_warmup", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
            result = run_official(layer, hidden_states, topk_output)
            print("SGLANG_NATURAL_DEEPEP_WARMUP_READY " + json.dumps(dict(
                layer=getattr(layer, "layer_id", None),
                rank=dist.get_rank(),
            )),
                  flush=True)
            return result
        if active_variant == "probeep" and natural_safe_fallback:
            if fp8_mode and variant == "probeep":
                deactivate_normal_weight_banks(layer)
            if not getattr(forward, "_natural_safe_fallback_logged", False):
                forward._natural_safe_fallback_logged = True
                print("SGLANG_NATURAL_SAFE_FALLBACK " +
                      json.dumps(dict(
                          layer=getattr(layer, "layer_id", None),
                          rank=dist.get_rank(),
                          reason="dynamic_natural_layout",
                      )),
                      flush=True)
            official_path_trace.note("natural_safe_fallback", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
            return run_official(layer, hidden_states, topk_output)
        if _benchmark_toggle is not None:
            _benchmark_toggle.try_capture(topk_output.topk_ids, topk_output.topk_weights)
        if _benchmark_toggle is not None and active_variant == "deepep":
            if fp8_mode and variant == "probeep":
                deactivate_normal_weight_banks(layer)
            if _benchmark_toggle is not None:
                _benchmark_toggle.note_forward("deepep")
            official_path_trace.note("deepep_arm", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
            return run_official(layer, hidden_states, topk_output)
        if _benchmark_toggle is not None:
            _benchmark_toggle.note_forward("probeep")
        # Scheduler identity orders collectives; only this layer's routes can
        # decide whether it runs at home or enters the placement planner.
        layer_id = int(layer.layer_id)
        official_path_trace.note("probeep_body", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
        # The unit tests compile this nested function without its enclosing
        # closure.  Keep that AST form valid while preserving the real
        # install-time value when the closure exists.
        try:
            _gate_batch_reuse = gate_batch_reuse
        except NameError:
            _gate_batch_reuse = False
        batch_reuse_allowed = _gate_batch_reuse and batch_identity is not None
        # Fake balanced traffic still goes through the three-way cheap
        # gate.  Official DeepEP is selected only when the measured profile
        # says it is cheaper; ProbeEP balanced remains an independent arm.
        if fp8_mode and variant == "deepep":
            if audit:
                # `states` is the per-layer runtime cache; counting calls in it
                # replaced a runtime with an int and every later reader saw the
                # int (addendum 163: the sampler lost rank and stage deltas).
                route_calls = getattr(forward, "_route_audit_calls", None)
                if route_calls is None:
                    route_calls = {}
                    forward._route_audit_calls = route_calls
                route_calls[layer] = route_calls.get(layer, 0) + 1
                ids = topk_output.topk_ids
                print("SGLANG_OFFICIAL_ROUTE_AUDIT " + json.dumps(
                    dict(layer=layer.layer_id,
                         call=route_calls[layer],
                         rank=dist.get_rank(),
                         home_expert_counts=torch.bincount(ids[ids >= 0].long(), minlength=impl.num_experts).tolist())),
                      flush=True)
            input_diagnostic = dict(
                hidden=nonfinite_summary(hidden_states),
                gates=nonfinite_summary(topk_output.topk_weights),
            ) if verify else None
            output = original(layer, hidden_states, topk_output)
            if verify:
                record = dict(layer=layer.layer_id, rank=dist.get_rank(), inputs=input_diagnostic, output=nonfinite_summary(output))
                print("SGLANG_OFFICIAL_PREFILL_FINITE " + json.dumps(record), flush=True)
                if record["output"]["count"]:
                    raise AssertionError(f"official prefill nonfinite: {record}")
            return output
        # Keep retirement keyed by the EP group and scheduler invocation. Neither
        # identifies a tensor of routes, so no earlier HOME/HOT answer is cached.
        # ProcessGroup wrappers are recreated by some SGLang DP layers.  Use
        # the immutable global-rank membership as the layout key when the
        # torch.distributed backend exposes it; this is a local registry
        # lookup, not a collective or a device/host synchronization.
        # ``get_process_group_ranks`` is a host-side distributed query.  It
        # used to run for every MoE layer, including a balanced batch that
        # immediately returned to the official executor.  Cache the immutable
        # layout identity after the first observation; process-group names are
        # stable across the wrapper objects SGLang may recreate for DP layers.
        group_name = getattr(impl.group, "group_name", None)
        if callable(group_name):
            try:
                group_name = group_name()
            except Exception:
                group_name = None
        if group_name is not None:
            group_key = ("name", group_name)
        else:
            group_identity = id(impl.group)
            group_key_cache = getattr(forward, "_normal_group_key_cache", None)
            if group_key_cache is None:
                group_key_cache = {}
                forward._normal_group_key_cache = group_key_cache
            group_key = group_key_cache.get(group_identity)
            if group_key is None:
                try:
                    group_key = ("ranks", tuple(dist.get_process_group_ranks(impl.group)))
                except (AttributeError, KeyError, TypeError, RuntimeError):
                    group_key = ("id", group_identity)
                group_key_cache[group_identity] = group_key

        if batch_identity is not None:
            gate_state_identity = ((root_generation, batch_identity) if root_generation is not None else batch_identity)
            gate_batch_ids = getattr(forward, "_normal_gate_batch_ids", None)
            if gate_batch_ids is None:
                gate_batch_ids = {}
                forward._normal_gate_batch_ids = gate_batch_ids
            if gate_batch_ids.get(group_key) != gate_state_identity:
                if (gate_batch_ids.get(group_key) is not None and os.environ.get("PROBEEP_NORMAL_RELEASE_BETWEEN_BATCHES", "1") == "1"):
                    retire_normal_data_planes_at_batch_boundary(states, _tp_cpu_group())
                gate_batch_ids[group_key] = gate_state_identity
            cached_identity = getattr(forward, "_normal_gate_cached_identity", None)
            if (cached_identity is not batch_identity or getattr(forward, "_normal_gate_cached_root_generation", None) != root_generation):
                cached_identity = batch_identity
                forward._normal_gate_cached_identity = cached_identity
                forward._normal_gate_cached_root_generation = root_generation
                forward._normal_gate_cached_batch_fingerprint = (_normal_gate_batch_fingerprint((
                    root_generation, batch_identity) if root_generation is not None else batch_identity))
            gate_batch_value = _normal_gate_layer_value(
                forward._normal_gate_cached_batch_fingerprint % 2147483647,
                layer_id,
            )
            state_batch_value = forward._normal_gate_cached_batch_fingerprint
        else:
            gate_batch_value = -1
            state_batch_value = -1
        gate_batch_epoch = gate_batch_value
        gate_batch_last_layer = layer_id
        early_pack = None
        voted_rows = None
        normal_gate_decision = None
        normal_gate_histogram = None
        normal_gate_counts = None
        normal_gate_counts_handoff = None
        normal_gate_readiness = None
        normal_buffer = None
        layout_gate_ms = 0.0
        fake_skew_percent = _fake_skew_percent()
        fake_skew_forced_hot = fake_skew_percent > 0
        # Probe the layout before allocating a ProbeEP runtime.  A balanced
        # batch can use the official executor immediately; a hot batch carries
        # its histogram into the runtime so the planner does not launch it a
        # second time.  Diagnostics keep the old path so they remain complete.
        cross_balanced_fallback = (cross_server_collective_mode() and os.environ.get("PROBEEP_CROSS_SERVER_BALANCED_FALLBACK", "1") == "1")
        cheap_gate_enabled = (
            gate_batch_reuse and fp8_mode and variant == "probeep"
            # A measured admission profile prices the hot
            # path; it must not disable the balanced fast
            # path.  The profile is consumed only after
            # this gate returns a hot layout.
            and not verify and not finite_only and (os.environ.get("PROBEEP_NORMAL_CHEAP_GATE", "1") != "0" or cross_balanced_fallback))
        if gate_batch_reuse and fp8_mode and variant == "probeep":
            if batch_identity is None:
                gate_batch_epoch = 0  # same anonymous collective signature as a fresh call
            if cheap_gate_enabled:
                try:
                    from sglang.srt.layers import deep_gemm_wrapper
                    alignment = int(getattr(deep_gemm_wrapper, "DEEPGEMM_BLOCK_M", 128))
                except (ImportError, AttributeError):
                    alignment = 1
                replica_slots = (int(os.environ.get("PROBEEP_MUSA_REPLICA_SLOTS", "16")) + impl.num_experts // impl.group.size())
                try:
                    cheap_max_ratio = float(os.environ.get("PROBEEP_NORMAL_GATE_MAX_LOAD_RATIO", "1.75"))
                except ValueError:
                    cheap_max_ratio = 1.75
                gate_costs = None
                if (admission_profile is not None and os.environ.get("PROBEEP_ADMISSION_PRICING", "1") != "0"):
                    # The install step already selected this run's surface; a
                    # second read of the document is how the deduplicated profile
                    # crashed the scheduler with `KeyError: 'costs'` on the first
                    # request of a healthy cold start.
                    # `runtime` is created later in this closure, so it is
                    # passed as None here; the helper then names the surface by
                    # the bank geometry this layer already knows.
                    # A configured scheduler selects the GPU prefetch executor;
                    # cross publishers retain the full planner price. The
                    # immutable profile is resolved once per executor geometry,
                    # not again on every layer before its runtime exists.
                    prefetch_gate = (getattr(forward, "prefetch_scheduler", None) is not None and not cross_server_collective_mode())
                    gate_cost_key = (int(impl.group.size()), int(impl.num_experts) // int(impl.group.size()), prefetch_gate)
                    gate_cost_cache = getattr(forward, "_normal_gate_costs_by_executor", None)
                    if gate_cost_cache is None:
                        gate_cost_cache = forward._normal_gate_costs_by_executor = {}
                    if gate_cost_key not in gate_cost_cache:
                        gate_cost_cache[gate_cost_key] = normal_layout_gate_costs(admission_profile,
                                                                                  gate_cost_key[0],
                                                                                  gate_cost_key[1],
                                                                                  prefetch=prefetch_gate)
                        native_group = getattr(kernels, "owner_group_split", None)
                        if (type(native_group) is tuple and len(native_group) == 4
                                and native_group[:3] == (gate_cost_key[0], gate_cost_key[1], replica_slots - gate_cost_key[1])):
                            gate_cost_cache[gate_cost_key].update(owner_group_split=True, ranks_per_server=native_group[3])
                    gate_costs = gate_cost_cache[gate_cost_key]
                if gate_costs is not None or not cross_server_collective_mode():
                    # A local unpriced native trial also reuses this communicator.
                    # The new gather precedes runtime planning; retire any
                    # shared-group writer before it, just as plan() does.
                    for pending_runtime in states.values():
                        if (getattr(pending_runtime, "_cross_pending_batches", None)
                                or getattr(pending_runtime, "_cross_collective_fence_pending", False)):
                            pending_runtime._wait_cross_server_publishes_before_collective()
                cold_cache = False
                gate_cross_mode = gate_costs is not None and cross_server_collective_mode()
                if (gate_costs is not None and gate_costs.get("owner_group_split") is True and gate_cross_mode
                        and cross_server_plan_mode() == "python"):
                    prior_runtime = states.get(layer)
                    cold_cache = (prior_runtime is None
                                  or (isinstance(prior_runtime, MusaExpertRuntime) and prior_runtime.cache is not None
                                      and prior_runtime.cache.generation == 0 and prior_runtime.normal_prefetch_cache is None
                                      and prior_runtime.gpu_replica_cache is None and prior_runtime.weight_ipc is None
                                      and not getattr(prior_runtime, "_cross_ready_slots",
                                                      ()) and not getattr(prior_runtime, "_cross_pending_batches",
                                                                          ()) and prior_runtime.normal_weight_pending_update is None
                                      and all(expert < 0 for row in prior_runtime.cache.residents for expert in row)))
                allow_current_home = (not cross_barrier_required and not hot_gate_ema.enabled()
                                      and not int(os.environ.get("PROBEEP_NORMAL_LAYER_LIMIT", "0") or 0)
                                      and (_benchmark_toggle is None or not _benchmark_toggle.admission_disabled())
                                      and current_batch_placement_execution() is None)
                base_costs = gate_costs
                runtime_for_gate = states.get(layer) if states else None

                def price_current_layer():
                    costs = None
                    if base_costs is not None:
                        costs = dict(base_costs)
                        observed_reuses = float(getattr(impl, "_normal_gate_reuses", 0.0) or 0.0)
                        observed_plans = float(getattr(impl, "_normal_gate_plans", 0.0) or 0.0)
                        horizon = hot_gate_endogenous.reuse_horizon(observed_reuses, observed_plans)
                        if horizon > 1 and "PROBEEP_NORMAL_ADMISSION_HORIZON" not in os.environ:
                            costs["horizon"] = horizon
                        costs["allow_masked_group_home"] = allow_current_home
                    ready = bool(states) and admission_policy.gate_has_ready_replicas(runtime_for_gate)
                    return costs, ready

                # Prices and the host residency walk cannot decide an already
                # armed current-layer trial. Keep writer retirement above it.
                local_executor_ok = (
                    not gate_cross_mode and getattr(forward, "prefetch_scheduler", None) is None
                    and not getattr(runtime_for_gate, "normal_cross_server_enabled", False)
                    and getattr(runtime_for_gate, "normal_prefetch_cache", None) is None
                    # A committed local host-writer cache is used only when the
                    # native trial vetoes HOME. Its residency is not a trial input.
                    and (getattr(runtime_for_gate, "gpu_replica_cache", None) is None
                         or getattr(runtime_for_gate, "normal_host_writer_group", None) is not None) and
                    getattr(runtime_for_gate, "normal_weight_pending_update",
                            None) is None and not getattr(runtime_for_gate, "normal_weight_pending_requests", ()))
                local_lazy = gate_costs is not None and local_executor_ok
                if local_lazy:
                    has_ready_replicas = False  # materialized by deferred_price on every non-accept
                else:
                    gate_costs, has_ready_replicas = price_current_layer()
                gate_probe = _normal_layout_gate(topk_output.topk_ids,
                                                 impl,
                                                 batch_id=gate_batch_epoch,
                                                 generation=state_batch_value,
                                                 layer_id=layer_id,
                                                 hidden_width=hidden_states.shape[-1],
                                                 bridge_inputs=(layer, dispatcher, hidden_states, topk_output),
                                                 prepare_pack=(fp8_mode and not (verify or residency_check or finite_only)
                                                               and not layer_dump.enabled()
                                                               and os.environ.get('PROBEEP_NORMAL_INPUT_WORKSPACE') != '1'
                                                               and os.environ.get('PROBEEP_GRAPH_BACKEND_DECODE') != 'breakable'),
                                                 alignment=alignment,
                                                 intermediate=max(1, int(layer.w13_weight.shape[1] // 2)),
                                                 replica_slots=replica_slots,
                                                 model=os.environ.get("PROBEEP_NORMAL_GATE_MODEL", "layout_gain"),
                                                 max_ratio=cheap_max_ratio,
                                                 collect_stats=os.environ.get("PROBEEP_NORMAL_GATE_TRACE") == "1",
                                                 admission_costs=gate_costs,
                                                 cold_cache=cold_cache,
                                                 has_ready_replicas=has_ready_replicas,
                                                 runtime=runtime_for_gate,
                                                 deferred_price=(allow_current_home, price_current_layer) if local_lazy else None,
                                                 unpriced_offer=gate_costs is None and local_executor_ok and allow_current_home)
                # Resolve once. Only this invocation consumes its decision and histogram.
                gate_started = (__import__("time").perf_counter() if os.environ.get("PROBEEP_NORMAL_STAGE_TIMING") == "1" else None)
                # Do not initialize the DeepEP buffer before the gate resolves:
                # balanced/low-hot batches return to the official executor and
                # must not pay planner-buffer setup.  The planner path acquires
                # the buffer at its first consumer below.
                early_pack = getattr(gate_probe, 'early_pack', None)
                (cheap_decision, same_batch, normal_gate_histogram, gate_stats) = gate_probe.resolve()
                voted_rows = gate_probe.max_rank_rows

                def complete_home(output):
                    callback = getattr(gate_probe, 'after_home', None)
                    if callback is not None and cheap_decision and same_batch and gate_probe.tokens_consistent:
                        callback()
                    return output

                if gate_probe.diagnostics.get("gate_protocol") == "ep8_current_home":
                    deactivate_normal_weight_banks(layer)
                    if early_pack is not None:
                        return complete_home(
                            early_pack.official(run_official,
                                                layer,
                                                hidden_states,
                                                topk_output,
                                                agreed_gate=True,
                                                data_group=impl.group,
                                                batch_id=batch_identity))
                    return complete_home(
                        run_official(layer, hidden_states, topk_output, agreed_gate=True, data_group=impl.group, batch_id=batch_identity))
                if gate_probe.diagnostics.get("gate_protocol") == "native_current_layer_once":
                    deactivate_normal_weight_banks(layer)
                    return gate_probe.diagnostics["handoff"].official(run_official,
                                                                      layer,
                                                                      hidden_states,
                                                                      topk_output,
                                                                      agreed_gate=True,
                                                                      data_group=impl.group,
                                                                      batch_id=batch_identity)
                normal_gate_counts = gate_probe.counts
                normal_gate_counts_handoff = getattr(gate_probe, "counts_handoff", None)
                normal_gate_readiness = getattr(gate_probe, "cross_readiness", None)
                if (not cheap_decision and same_batch and gate_probe.tokens_consistent
                        and getattr(gate_probe, "masked_group_rejected", False)):
                    # All ranks read the same completed counts. Group admission
                    # cannot select any pair, including a warm one. This is a
                    # per-layer fact: don't latch it onto a later dense layer.
                    deactivate_normal_weight_banks(layer)
                    official_path_trace.note("gate_masked_group_home", rank=dist.get_rank(), layer=layer_id)
                    return run_official(layer, hidden_states, topk_output, agreed_gate=True, data_group=impl.group, batch_id=batch_identity)
                # Audit surface: the audit record is built from the ProbeEP
                # runtime, which does not exist yet at gate time, so publish the
                # calibration inputs where the runtime creation can pick them up.
                # Publish the priced gain first: §4 requires
                # `predicted_gain_ms` in the audit, but nothing ever wrote it
                # into diagnostics - only the PROBEEP_NORMAL_GATE_TRACE print
                # computed it - so every recorded row carried `None` and the
                # price the gate acted on could not be reviewed.
                if gate_probe.diagnostics.get("predicted_gain_ms") is None:
                    try:
                        if gate_probe.diagnostics.get("gain_device") is not None:
                            priced = float(gate_probe.diagnostics["gain_device"].item())
                        elif (gate_probe.diagnostics.get("gain_routes") is not None
                              and gate_probe.diagnostics.get("ms_per_route") is not None):
                            priced = float(gate_probe.diagnostics["gain_routes"].item() * gate_probe.diagnostics["ms_per_route"])
                        else:
                            priced = None
                        if priced is not None:
                            gate_probe.diagnostics["predicted_gain_ms"] = priced
                            # The share test prices relief from the route
                            # histogram, not from the realized net.  That is
                            # DEF-0001, so the record says which one this is
                            # instead of letting a bound pass for a measurement.
                            gate_probe.diagnostics["predicted_gain_source"] = "share_bound"
                    except Exception:  # noqa: BLE001
                        pass
                _LAST_GATE_CALIBRATION.update(
                    hot_share=gate_probe.diagnostics.get("hot_share"),
                    tokens_per_rank=gate_probe.diagnostics.get("tokens_per_rank"),
                    share_min_used=gate_probe.diagnostics.get("share_min_used"),
                    key_used=_LAST_GATE_KEY_USED.get("key"),
                    # The gate publishes the key it resolved this batch to; using a
                    # local name here would be a NameError on the first gated layer.
                    model_key=gate_probe.diagnostics.get("model_key"),
                    # The two numbers the admission decision was priced from.
                    # Without them in the audit, a round can only report a proxy.
                    predicted_gain_ms=gate_probe.diagnostics.get("predicted_gain_ms"),
                    fixed_ms=gate_probe.diagnostics.get("fixed_ms"),
                    predicted_gain_source=gate_probe.diagnostics.get("predicted_gain_source"),
                    hot_gate_table_sha256=gate_probe.diagnostics.get("hot_gate_table_sha256"),
                    # Planning cost, from the probe's own interval: gate_submit
                    # to the decision being available.  The review asks for it
                    # per round, and without it a thin gain cannot be separated
                    # from a gain that planning ate.
                    # gate_done is already the submit-to-decision interval in ms
                    # (resolve() computes it that way), so it is used directly;
                    # subtracting the perf_counter origin would mix units.
                    planner_ms=(gate_probe.gate_done or None),
                    # What the tighten-only vote decided, and the threshold it
                    # raised.  Without these the audit records the bypass but not
                    # its cause: a cell where the planner stopped being entered
                    # after eight batches reads exactly like a cell where the gate
                    # never fired.
                    share_min_raised=gate_probe.diagnostics.get("share_min_raised"),
                    share_min_vote=gate_probe.diagnostics.get("share_min_vote", gate_probe.diagnostics.get("share_min_votes")),
                    share_min_act=gate_probe.diagnostics.get("share_min_act"))
                if gate_started is not None:
                    layout_gate_ms = (__import__("time").perf_counter() - gate_started) * 1000.0
                # A deterministic injected skew is already known to be hot.
                # Exercise ProbeEP's real planner instead of letting the
                # conservative balanced fast path reduce the comparison to an
                # official-only run.  Natural traffic keeps the original gate.
                # Controlled skew changes routes, not the fallback policy.
                gate_decision = cheap_decision
                normal_gate_decision = gate_decision
                if (os.environ.get("PROBEEP_NORMAL_GATE_TRACE") == "1" and dist.get_rank() == 0):

                    def _gate_scalar(value):
                        """Trace-only scalar read; this path already syncs."""
                        if isinstance(value, torch.Tensor):
                            return bool(value.item()) if value.dtype == torch.bool else float(value.item())
                        return value

                    def _group_trace_attr(name):
                        value = getattr(impl.group, name, None)
                        if callable(value):
                            try:
                                value = value()
                            except Exception:
                                value = None
                        if isinstance(value, (int, float, str, bool)) or value is None:
                            return value
                        return str(value)

                    print(
                        "SGLANG_NORMAL_CHEAP_GATE " + json.dumps(
                            dict(
                                layer=layer_id,
                                epoch=gate_batch_epoch,
                                batch_identity=batch_identity,
                                batch_identity_available=batch_identity is not None,
                                async_decision=True,
                                gate_protocol=gate_probe.diagnostics.get("gate_protocol"),
                                tokens_consistent=gate_probe.tokens_consistent,
                                batch_id_min=gate_probe.diagnostics.get("batch_id_min"),
                                batch_id_max=gate_probe.diagnostics.get("batch_id_max"),
                                gate_submit=True,
                                resolve_wait_ms=gate_probe.resolve_wait_ms,
                                gate_done_ms=gate_probe.gate_done,
                                prepare_ms=gate_probe.prepare_ms,
                                decision=gate_decision,
                                raw_decision=cheap_decision,
                                forced_fake_skew=fake_skew_forced_hot,
                                same_batch=same_batch,
                                state_last_layer=gate_batch_last_layer,
                                state_probe_epoch=gate_batch_epoch,
                                previous_last_layer=None,
                                previous_epoch=None,
                                group_id=id(impl.group),
                                group_name=_group_trace_attr("group_name"),
                                group_id_attr=_group_trace_attr("_id"),
                                group_rank=_group_trace_attr("rank"),
                                group_size=_group_trace_attr("size"),
                                histogram_routes=int(normal_gate_histogram.sum().item()),
                                max_owner_load=int(gate_stats[0].item()),
                                mean_owner_load=float(gate_stats[1].item()),
                                max_expert_load=int(gate_stats[2].item()),
                                mean_expert_load=float(gate_stats[3].item()),
                                estimated_gain_routes=float(gate_stats[4].item()),
                                hot_share=float(
                                    (gate_probe.diagnostics["max_expert"] / gate_probe.diagnostics["mean_expert"].clamp_min(1.0)).item()),
                                # In minmax-v2 values[1] is the exact agreed token count,
                                # only when the token min/max bounds are equal.
                                tokens_per_rank=int(gate_probe.diagnostics.get("tokens_per_rank") or 0),
                                share_min_used=gate_probe.diagnostics["share_min_used"],
                                # The price the gate used must also reach the audit, not
                                # only this line.  It is published into diagnostics just
                                # below, before this record is built, so the audit and
                                # this print cannot disagree.
                                predicted_gain_ms=gate_probe.diagnostics.get("predicted_gain_ms"),
                                fixed_ms=gate_probe.diagnostics["fixed_ms"],
                                # Why the rule answered, not only that it did: a
                                # rejection is either "no candidate this batch" or "the
                                # price refuses it", and nothing in the log said which.
                                # GATE_TRACE already materialises device scalars below.
                                rule=gate_probe.diagnostics.get("rule"),
                                admit=_gate_scalar(gate_probe.diagnostics.get("admit")),
                                candidate=_gate_scalar(gate_probe.diagnostics.get("candidate")),
                                credible_routes=_gate_scalar(gate_probe.diagnostics.get("credible_routes")),
                                break_even_routes=gate_probe.diagnostics.get("break_even_routes"),
                                min_tile_routes=gate_probe.diagnostics.get("min_tile_routes"),
                                balanced_fast_hits=0)),
                        flush=True)
                if gate_decision:
                    deactivate_normal_weight_banks(layer)
                    diagnostics = getattr(gate_probe, "diagnostics", {}) or {}
                    official_path_trace.note("gate_probe_official",
                                             rank=dist.get_rank(),
                                             layer=layer_id,
                                             epochs=dict(gate_batch_epoch=gate_batch_epoch,
                                                         probe_epoch=gate_batch_epoch,
                                                         last_layer=gate_batch_last_layer),
                                             price=dict(fixed_ms=diagnostics.get("fixed_ms"),
                                                        predicted_gain_ms=diagnostics.get("predicted_gain_ms"),
                                                        tokens_per_rank=diagnostics.get("tokens_per_rank"),
                                                        share_min_used=diagnostics.get("share_min_used")))
                    if early_pack is not None:
                        return complete_home(
                            early_pack.official(run_official,
                                                layer,
                                                hidden_states,
                                                topk_output,
                                                agreed_gate=bool(same_batch and gate_probe.tokens_consistent),
                                                data_group=impl.group,
                                                batch_id=batch_identity))
                    return complete_home(
                        run_official(layer,
                                     hidden_states,
                                     topk_output,
                                     agreed_gate=bool(same_batch and gate_probe.tokens_consistent),
                                     data_group=impl.group,
                                     batch_id=batch_identity))
        if planner_capacity is not None and not planner_capacity.admits(
                _normal_gate_control_group(impl.group), hidden_states.size(0), voted_max=voted_rows):
            drain_normal_cross_publishes(states.values())
            deactivate_normal_weight_banks(layer)
            trace.emit("SGLANG_NORMAL_PLANNER_CAPACITY_HOME", {"limit": planner_capacity.compiled_rows}, once=True)
            if early_pack is not None:
                return early_pack.official(run_official,
                                           layer,
                                           hidden_states,
                                           topk_output,
                                           agreed_gate=True,
                                           data_group=impl.group,
                                           batch_id=batch_identity)
            return run_official(layer, hidden_states, topk_output, agreed_gate=True, data_group=impl.group, batch_id=batch_identity)
        empty_rank = hidden_states.size(0) == 0
        runtime_hidden = hidden_states
        runtime_ids = topk_output.topk_ids
        if os.environ.get("PROBEEP_NORMAL_ROUTE_SIG") == "1":
            # G1: fold this layer's routed ids into the batch signature.  The
            # arm is recorded with it, so the two arms can be compared on the
            # same batch instead of on wall-clock proximity.
            previous_batch = _ROUTE_SIG_STATE["batch"]
            if previous_batch is not None and batch_identity != previous_batch:
                route_sig_flush(previous_batch, str(variant), int(impl.group.rank()) if hasattr(impl.group, "rank") else -1)
            _ROUTE_SIG_STATE["batch"] = batch_identity
            route_sig_accumulate(runtime_ids)
        runtime_weights = topk_output.topk_weights
        if empty_rank:
            # The normal EP collective still needs one call on every rank.
            # A zero-weight dummy route preserves the collective sequence and
            # is removed from the returned local batch.
            runtime_hidden = torch.zeros((1, hidden_states.size(1)), dtype=hidden_states.dtype, device=hidden_states.device)
            runtime_ids = torch.full((1, topk_output.topk_ids.size(1)),
                                     -1,
                                     dtype=topk_output.topk_ids.dtype,
                                     device=topk_output.topk_ids.device)
            runtime_weights = torch.zeros((1, topk_output.topk_weights.size(1)),
                                          dtype=topk_output.topk_weights.dtype,
                                          device=topk_output.topk_weights.device)
        buffer = normal_buffer if normal_buffer is not None else impl._get_buffer()
        outer = torch.musa.current_stream()

        # Only a hot batch needs the prefetch scheduler.  Resolve this after
        # the layout gate but before runtime construction so registration and
        # the first planner call share the same scheduler handle.
        scheduler = getattr(forward, "prefetch_scheduler", None)
        if scheduler is not None and normal_gate_decision is not True:
            scheduler.enter(group_key, layer_id, hidden_states.size(0))
        state = states.get(layer)
        if state is None:
            if (fp8_mode and variant == "probeep" and os.environ.get("PROBEEP_NORMAL_SKIP_BANK") != "1"
                    and (admission_profile is not None or getattr(layer, "_probeep_normal_banks", None) is not None)
                    # A missing decision means the caller entered the
                    # runtime without the layout gate (for example an
                    # audit/compatibility path).  The official executor
                    # still requires the bank aliases, so materialize or
                    # activate them before construction.  The normal
                    # balanced path returns above with ``True`` and keeps
                    # the original contiguous storage active.
                    and normal_gate_decision is not True):
                # The priced layout gate has proved this batch potentially
                # hot.  Only now pay the one-time per-layer replica-bank
                # allocation required by the transfer data plane.
                ensure_normal_weight_banks(layer)
            if variant == "probeep":
                config = kernels.get_planner_config()
                expected = (impl.num_experts, runtime_ids.size(1), runtime_hidden.size(1), impl.group.size())
                actual = tuple(config[key] for key in ("experts", "topk", "hidden", "world"))
                ranks_per_server = int(os.environ.get("DEEPEP_RANKS_PER_SERVER", "8"))
                if actual != expected or config["ranks_per_server"] != ranks_per_server:
                    raise ValueError("planner build does not match model or EP topology")
            # The official FP8 runner shares SGLang workspaces with the model.
            # Keep its eager path on the caller stream; no overlap is requested.
            stream = outer if fp8_mode else torch.musa.Stream()
            stream.wait_stream(outer)
            with torch.musa.stream(stream):
                p2p_fp8 = (fp8_mode and os.environ.get("PROBEEP_FP8_WEIGHT_P2P", "1") != "0")
                replan_interval = int(os.environ.get("PROBEEP_MUSA_REPLAN_INTERVAL", "1"))
                replica_count = (int(os.environ.get("PROBEEP_MUSA_REPLICA_SLOTS", "16")) if variant == "probeep" else 0)
                fp8_source = checkpoint_fp8_weights(layer) if p2p_fp8 else None
                packed_home_w13 = (_checkpoint_fp8_bank(layer.w13_weight.detach(), _weight_scale(layer, "w13_weight"), "w13")
                                   if fp8_source is not None else None)
                weights = None if fp8_source is not None else model_weights(layer, 0 if p2p_fp8 else replica_count, allow_quant=fp8_mode)
                if fp8_mode:
                    runtime = MusaExpertRuntime(
                        buffer,
                        weights,
                        impl.group,
                        tokens=runtime_hidden.size(0),
                        reuse_metadata_group=(
                            _ep_cpu_group() if replan_interval > 1 or
                            (not cross_server_collective_mode() and impl.group.size() == 8 and impl.num_experts == 256
                             and admission_profile is not None) or os.environ.get("PROBEEP_NORMAL_REUSE_ON_NO_ADMISSION") == "1" or
                            (cross_server_collective_mode() and os.environ.get("PROBEEP_CROSS_SERVER_ASYNC", "0") == "1") else None),
                        chunk_tokens=runtime_hidden.size(0),
                        experts=impl.num_experts,
                        topk=runtime_ids.size(1),
                        planner_extension=kernels,
                        ffn_mode="fp8",
                        replica_policy="transfer",
                        replicas=replica_count if p2p_fp8 else 0,
                        fp8_source=fp8_source,
                        packed_home_w13=packed_home_w13,
                        replan_interval=replan_interval,
                        borrow_native_inputs=(os.environ.get("PROBEEP_NORMAL_SKIP_BANK") != "1"),
                        normal_admission=None)
                    # Let the executor finish the transfer-bank contract
                    # before validating the measured admission profile.  The
                    # flag only suppresses eager IPC/cache construction; it
                    # does not change the runtime's admission state.
                    runtime.defer_weight_ipc = bool(admission_profile is not None
                                                    or os.environ.get("PROBEEP_NORMAL_LAZY_WEIGHT_IPC", "1") != "0")
                    if os.environ.get("PROBEEP_NORMAL_SKIP_BANK") != "1":
                        runtime.normal_executor = OfficialNormalExecutor(layer, impl, runtime)
                    if admission_profile is not None:
                        # A profile that was measured on another pull path, or
                        # under another schema, is a calibration problem - not a
                        # reason to kill every scheduler on the first batch after
                        # an arm switch.  It killed the pair on every mismatched
                        # cell tonight (`ValueError: normal admission requires
                        # matching measured MUSA FP8 calibration`), and the
                        # decision it was guarding is the *priced* one, which has
                        # a structural fallback.  Refuse the pricing, keep the
                        # service, and report the mismatch once so the audit can
                        # see that this run was unpriced.
                        try:
                            calibrated_costs = normal_admission_costs(admission_profile,
                                                                      runtime,
                                                                      allow_pull_mismatch=(os.environ.get(
                                                                          "PROBEEP_ADMISSION_PROFILE_SEED", "1") == "1"))
                            configure_admission(runtime, calibrated_costs, kernels, cache_provider=current_normal_root_forward)
                        except ValueError as error:
                            _report_admission_refused(error)
                            configure_admission(runtime, None, kernels)
                        if runtime.normal_admission is not None:
                            seeded = runtime.normal_admission.get("seeded")
                            if seeded is not None:
                                # A seeded price is the shipped profile's terms
                                # used as a prior: the shape matched, the pull
                                # path that measured it did not.  Loud, once per
                                # layer, so no cell mistakes it for a match.
                                print("SGLANG_NORMAL_ADMISSION seeded " + json.dumps(seeded, sort_keys=True, default=str), flush=True)
                            # The mirror of the refusal: one line that says the
                            # served path really carries a price, and which
                            # numbers it will charge.  Without it a silent
                            # fallback and a priced run look identical in the log
                            # until the first hot batch, which may never come.
                            print("SGLANG_NORMAL_ADMISSION priced " + json.dumps({
                                key: runtime.normal_admission.get(key)
                                for key in ("transfer_ms", "transfer_ms_local", "control_ms", "route_ms", "min_gain_ms", "copy_marginal_ms",
                                            "ms_per_route")
                            }),
                                  flush=True)
                        if runtime.normal_admission is None:
                            # Every step below this point annotates the *priced*
                            # surface.  Leaving one of them reachable on an
                            # unpriced runtime turned the refusal into
                            # `TypeError: 'NoneType' object does not support item
                            # assignment` on the first batch of every 4000-token
                            # cell - the crash that replaced the ValueError.
                            runtime.normal_prefetch_costs = None
                        else:
                            runtime.normal_prefetch_costs = normal_prefetch_costs(admission_profile, runtime.normal_admission)
                            try:
                                horizon = int(os.environ.get("PROBEEP_NORMAL_ADMISSION_HORIZON", "1") or "1")
                            except ValueError:
                                horizon = int(hot_gate_endogenous.DEFAULT_HORIZON)
                            runtime.normal_admission["horizon"] = max(1, horizon)
                    # Selection is a per-runtime construction contract. All members of
                    # this configured full-node run agree, including an unpriced member
                    # or an incompatible layer; never switch ownership mid-lifetime.
                    if (admission_profile is not None and fp8_mode and scheduler is None and p2p_fp8 and runtime.world == ranks_per_server
                            and dist.get_world_size() == runtime.world and os.environ.get("PROBEEP_MUSA_WEIGHT_IPC") == "1"
                            and os.environ.get("PROBEEP_MUSA_GPU_REPLICA_CACHE") == "1"
                            and os.environ.get("PROBEEP_MUSA_IPC_DST_STREAM") == "1"
                            and os.environ.get("PROBEEP_NORMAL_DIRECT_IPC_COPY", "1") == "1"
                            and os.environ.get("PROBEEP_NORMAL_RELEASE_FULL_SYNC") != "1"
                            and os.environ.get("PROBEEP_ADMISSION_COSTS", "") not in ("endogenous", "report")):
                        # The IPC exporter itself uses TP Gloo. It can be smaller or
                        # reordered even when the EP data group spans all devices.
                        # Inspect it locally, but vote only on the existing EP data
                        # group; a dissent must never send peers into different Gloo groups.
                        group = None
                        try:
                            ep = validate_reuse_metadata_group(runtime.metadata, _ep_cpu_group())
                            tp = validate_reuse_metadata_group(runtime.metadata, _tp_cpu_group())
                            if ep is not None and tp is not None and tuple(dist.get_process_group_ranks(ep)) == tuple(range(runtime.world)):
                                group = ep
                        except (AttributeError, KeyError, ValueError, RuntimeError):
                            pass  # unsupported or unverified ordering: retain ordinary path
                        eligible = int(
                            bool(group is not None and runtime.normal_admission is not None and runtime.defer_weight_ipc
                                 and getattr(runtime, "defer_gpu_replica_cache", False) and not runtime.normal_cross_server_enabled
                                 and replan_interval == 1 and runtime.slots > runtime.home))
                        vote = torch.tensor([eligible], dtype=torch.int32, device=runtime.device)
                        dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=runtime.metadata)
                        runtime.normal_host_writer_group = group if vote.item() == 1 else None
                else:
                    runtime = HighThroughputExpertRuntime(buffer,
                                                          weights,
                                                          impl.group,
                                                          tokens=hidden_states.size(0),
                                                          experts=impl.num_experts,
                                                          topk=topk_output.topk_ids.size(1),
                                                          planner_extension=kernels if variant == "probeep" else None,
                                                          kernels=kernels,
                                                          defer_routes=variant == "probeep"
                                                          and os.environ.get("PROBEEP_DEFER_ROUTES") == "1")
                    if variant == "probeep":
                        runtime.calibrate()
            states[layer] = runtime
            if not _RUNTIME_CLASS_REPORTED:
                _RUNTIME_CLASS_REPORTED.append(1)
                print("SGLANG_NORMAL_RUNTIME_CLASS " +
                      json.dumps(dict(cls=type(runtime).__name__, fp8_mode=fp8_mode, variant=str(variant))),
                      flush=True)
            if scheduler is not None:
                scheduler.register(group_key, layer_id, runtime)
            print("SGLANG_NORMAL_PREFILL_INIT " + json.dumps(
                dict(variant=variant,
                     layer=layer.layer_id,
                     rank=runtime.rank,
                     slots=runtime.slots,
                     planner=runtime.planner is not None,
                     ffn="sglang_deepgemm_virtual_slots" if fp8_mode else "mate_compact_split_graph",
                     data_plane=("patched_official_source_normal"
                                 if os.environ.get("PROBEEP_MT_DEEPEP_CANDIDATE") else "official_wheel_normal"),
                     fp8=fp8_mode,
                     expert_alignment=(getattr(runtime, "normal_alignment", None) if fp8_mode else None),
                     input_workspace=(getattr(getattr(runtime, "normal_executor", None), "input_workspace", None) is not None
                                      if fp8_mode else False),
                     prepare_input_overlap=getattr(runtime, "normal_prepare_input_overlap", False),
                     defer_routes=getattr(runtime, "defer_routes", False))),
                  flush=True)
        else:
            runtime = state
        # MoE-layer ordinal, counted identically on every rank: it is what
        # `PROBEEP_NORMAL_LAYER_LIMIT` gates on, so a limited probe publishes on
        # the same first layers everywhere.  A new forward pass starts when the
        # layer id restarts, which keeps the ordinal per-pass rather than global.
        runtime.diagnostic_layer = layer.layer_id
        # Runtime objects are distinct per layer. Keep the ordinal in one
        # process-local state so the layer limit does not reset for each object.
        # Isolate cursors by the scheduler's explicit batch identity. Concurrent
        # ForwardBatch objects can interleave layer ids; a shared cursor would
        # see the other batch's lower layer and reset this batch to ordinal 0.
        # The first actual MoE layer is not guaranteed to have id 1 (this model
        # starts at id 2), so ``layer_id - 1`` is not a valid ordinal.
        runtime.normal_moe_layer_index = normal_moe_layer_ordinal(_NORMAL_MOE_LAYER_STATE, layer.layer_id, batch_key=batch_identity)
        if _LAST_GATE_CALIBRATION:
            try:
                runtime.normal_gate_last_hot_share = _LAST_GATE_CALIBRATION.get("hot_share")
                runtime.normal_gate_last_tokens_per_rank = _LAST_GATE_CALIBRATION.get("tokens_per_rank")
                runtime.normal_gate_last_share_min_used = _LAST_GATE_CALIBRATION.get("share_min_used")
                runtime.normal_gate_last_predicted_gain_ms = (_LAST_GATE_CALIBRATION.get("predicted_gain_ms"))
                runtime.normal_gate_last_fixed_ms = (_LAST_GATE_CALIBRATION.get("fixed_ms"))
                runtime.normal_gate_last_key_used = (_LAST_GATE_CALIBRATION.get("key_used"))
                runtime.normal_gate_last_hot_gate_table_sha256 = (_LAST_GATE_CALIBRATION.get("hot_gate_table_sha256"))
                runtime.normal_gate_last_planner_ms = (_LAST_GATE_CALIBRATION.get("planner_ms"))
                # §4 asks for the vote and the raise it produced, and for the
                # provenance of the price.  They were published into
                # `_LAST_GATE_CALIBRATION` but never copied onto the runtime, so
                # the record builder could not see them: the third instance of
                # "the value is computed and then dropped between the two
                # halves of the audit".
                runtime.normal_gate_last_share_min_raised = (_LAST_GATE_CALIBRATION.get("share_min_raised"))
                runtime.normal_gate_last_share_min_vote = (_LAST_GATE_CALIBRATION.get("share_min_vote"))
                runtime.normal_gate_last_predicted_gain_source = (_LAST_GATE_CALIBRATION.get("predicted_gain_source"))
            except Exception:
                pass
        runtime.fake_skew_percent = fake_skew_percent
        if normal_gate_readiness is not None:
            # This snapshot came from this layer's counts collective. Keep it
            # distinct from locally completed writes, which alone may be sent
            # as this rank's readiness row in the next collective.
            runtime._cross_global_ready_experts = normal_gate_readiness
        input_diagnostic = dict(
            hidden=nonfinite_summary(hidden_states),
            gates=nonfinite_summary(topk_output.topk_weights),
        ) if verify or finite_only else None
        reference = (original(layer, hidden_states, topk_output).clone() if verify else None)
        runtime.stream.wait_stream(outer)
        runtime_hidden.record_stream(runtime.stream)
        runtime_ids.record_stream(runtime.stream)
        runtime_weights.record_stream(runtime.stream)
        runtime_ids_i64 = runtime_ids.to(torch.int64).contiguous()
        gate_ordinal = getattr(normal_gate_counts, '_gate_ordinal', None)
        if gate_ordinal is not None:
            if runtime_ids is gate_ordinal[2] and not empty_rank:
                # Bind the input copy to the exact source used at gate time.
                normal_gate_counts._gate_ordinal = (*gate_ordinal[:2], runtime_ids_i64, gate_ordinal[3])
            else:
                del normal_gate_counts._gate_ordinal
        runtime_ids_i64.record_stream(runtime.stream)
        with torch.musa.stream(runtime.stream):
            if normal_gate_counts is not None:
                normal_gate_counts.record_stream(runtime.stream)
            if (scheduler is not None and normal_gate_decision is False and not runtime.uses_cross_server_now()):
                # Empty preparation is a cold lifecycle cost, not a weight
                # admission. The first plan can now gather readiness and the
                # successful consumer can seed this layer's own demand history.
                runtime.prepare_normal_prefetch(_normal_gate_control_group(impl.group))
            if verify and fp8_mode:
                home_ids = (runtime_ids // runtime.home * runtime.slots + runtime_ids % runtime.home).masked_fill(runtime_ids < 0, -1)
                home_output = runtime.normal_executor(runtime_hidden, home_ids, runtime_weights).clone()
            runtime.resize_tokens(runtime_hidden.size(0) if fp8_mode else hidden_states.size(0))
            expected_source_ids = expected_source_gates = None
            if residency_check:
                # CPU-owned copies precede stage/borrowing/planning. Gate
                # values use the same legal float32 cast as normal stage().
                expected_source_ids = runtime_ids_i64.detach().cpu().clone()
                expected_source_gates = runtime_weights.detach().cpu().to(torch.float32).clone()
            forward_options = ({
                "native_forward": runtime.normal_executor,
                "collect_migration_bytes": audit,
            } if fp8_mode and getattr(runtime, "normal_executor", None) is not None else {
                "collect_migration_bytes": audit
            } if fp8_mode else {})
            # note (Codex): dispatch_a prepares inputs without EP communication.
            # Keep overlap experimental until its liveness is measured separately.
            if (getattr(runtime, "normal_prepare_input_overlap", False) and fp8_mode and normal_gate_decision is False
                    and getattr(runtime, "normal_executor", None) is not None and getattr(runtime, "replan_interval", 1) == 1 and not verify
                    and not finite_only):
                forward_options["prepare_input"] = runtime.normal_executor.prepare_input
            if early_pack is not None and 'prepare_input' not in forward_options and 'native_forward' in forward_options:
                executor = runtime.normal_executor
                forward_options['native_forward'] = lambda src, ids, w: early_pack.hot(executor, src, ids, w)
            if (verify or residency_check) and fp8_mode:

                def checked_forward(source, ids, weights):
                    if residency_check:
                        cache = getattr(runtime, "normal_prefetch_cache", None)
                        if cache is None or not getattr(cache, "consumer_active", False):
                            raise RuntimeError("prefetch residency diagnostic did not reach an active GPU consumer")
                        verify_normal_residency(runtime,
                                                expected_source_ids=expected_source_ids,
                                                expected_source_gates=expected_source_gates,
                                                execution_ids=ids,
                                                execution_gates=weights)
                        # The official executor reuses output workspaces. Keep
                        # the actual result before a second, diagnostic-only
                        # dispatch/combine using immutable home bank views.
                        capture_metadata = dict(rank=runtime.rank,
                                                layer=layer.layer_id,
                                                call=runtime.native_normal_calls,
                                                root_generation=root_generation,
                                                batch_identity=batch_identity,
                                                gate_batch_epoch=gate_batch_epoch)
                        actual = layer_dump.capture_executor_call(lambda: runtime.normal_executor(source, ids, weights),
                                                                  source,
                                                                  ids,
                                                                  weights,
                                                                  metadata=dict(capture_metadata, role="actual")).clone()
                        home_ids = (expected_source_ids // runtime.home * runtime.slots + expected_source_ids % runtime.home).masked_fill(
                            expected_source_ids < 0, -1).to(source.device)
                        home_gates = expected_source_gates.to(source.device)
                        home_reference = layer_dump.capture_executor_call(lambda: runtime.normal_executor(source, home_ids, home_gates),
                                                                          source,
                                                                          home_ids,
                                                                          home_gates,
                                                                          metadata=dict(capture_metadata, role="home"))
                        actual_cpu = actual.float().cpu()
                        home_cpu = home_reference.float().cpu()
                        if layer_dump.enabled():
                            dump_root, _, _ = layer_dump._config()
                            layer_dump.dump_boundary(
                                dump_root,
                                f"residency_call{runtime.native_normal_calls}",
                                runtime.rank,
                                layer.layer_id,
                                {
                                    "source": source,
                                    "expected_source_ids": expected_source_ids,
                                    "expected_source_gates": expected_source_gates,
                                    "execution_ids": ids,
                                    "execution_gates": weights,
                                    "actual": actual,
                                    "home": home_reference,
                                },
                                mode="fp8",
                                metadata={
                                    "root_generation": root_generation,
                                    "batch_identity": batch_identity,
                                    "gate_batch_epoch": gate_batch_epoch,
                                    "call": runtime.native_normal_calls,
                                    "token_index_scope": "EP_local_source_row"
                                },
                            )
                        difference = actual_cpu - home_cpu
                        relative_l2 = (difference.norm() / home_cpu.norm().clamp_min(1e-6)).item()
                        finite = bool(torch.isfinite(actual_cpu).all() and torch.isfinite(home_cpu).all())
                        record = dict(layer=layer.layer_id,
                                      rank=runtime.rank,
                                      call=runtime.native_normal_calls,
                                      tokens=source.size(0),
                                      relative_l2=relative_l2,
                                      max_abs=difference.abs().max().item() if difference.numel() else 0.0,
                                      finite=finite,
                                      relative_l2_limit=0.015,
                                      scope="diagnostic_same_source_prefetched_vs_home_ffn_not_performance",
                                      source_snapshot_scope="pre_stage_original_ids_and_float32_cast_gates",
                                      home_reference="same_official_executor_home_bank_slots")
                        record.update(root_generation=root_generation,
                                      batch_identity=batch_identity,
                                      gate_batch_epoch=gate_batch_epoch,
                                      token_index_scope="EP_local_source_row_before_dispatch_not_global_request_token",
                                      token_diagnostics=parity_failure_details(actual_cpu, home_cpu, home_cpu, expected_source_ids,
                                                                               expected_source_gates))
                        print("SGLANG_NORMAL_RESIDENCY_PARITY " + json.dumps(record), flush=True)
                        if not finite or not math.isfinite(relative_l2) or relative_l2 > 0.015:
                            raise AssertionError(f"prefetch residency FFN parity failed: {record}")
                        return actual
                    else:
                        verify_normal_residency(runtime)
                    return runtime.normal_executor(source, ids, weights)

                forward_options["native_forward"] = checked_forward
            execution = current_batch_placement_execution()
            if execution is not None:
                forward_options.update(execution.runtime_options(runtime, batch_id=batch_identity, layer_id=layer_id))
            output, copied = runtime.forward(runtime_hidden,
                                             runtime_ids_i64,
                                             runtime_weights,
                                             weight_version=0,
                                             normal_gate_decision=normal_gate_decision,
                                             normal_gate_batch_signature=gate_batch_epoch,
                                             normal_gate_histogram=normal_gate_histogram,
                                             normal_gate_counts=normal_gate_counts,
                                             normal_gate_counts_handoff=normal_gate_counts_handoff,
                                             **forward_options)
            official_path_trace.runtime_completed(getattr(runtime, "last_execution_mode", None), copied)
            if fp8_mode and variant == "probeep":
                impl._normal_gate_reuses = float(getattr(runtime, "placement_reuse_calls", 0) or 0)
                impl._normal_gate_plans = float(
                    max(0,
                        int(getattr(runtime, "eager_forward_count", 0) or 0) - int(getattr(runtime, "placement_reuse_calls", 0) or 0)))
            if os.environ.get("PROBEEP_NORMAL_SYNC_AFTER_LAYER") == "1":
                torch.musa.synchronize()
            if (copied and os.environ.get("PROBEEP_NORMAL_GROUP_SYNC") == "1"):
                dist.barrier(group=_tp_cpu_group())
            if (batch_reuse_allowed and fp8_mode and variant == "probeep" and os.environ.get("PROBEEP_NORMAL_GATE_TRACE") == "1"
                    and runtime.rank == 0):
                print("SGLANG_NORMAL_GATE_BATCH " + json.dumps(
                    dict(layer=layer.layer_id,
                         batch_identity=batch_identity,
                         batch_identity_available=batch_identity is not None,
                         decision=runtime.normal_gate_last_decision,
                         reuse_safe=runtime.normal_gate_batch_reuse_safe,
                         decision_calls=runtime.normal_gate_batch_decision_calls,
                         reuse_calls=runtime.normal_gate_batch_reuse_calls,
                         prepare_input_overlap_calls=(runtime.normal_prepare_input_overlap_calls),
                         stage_counters=dict(runtime.normal_stage_counters),
                         last_execution_mode=runtime.last_execution_mode)),
                      flush=True)
            if (fp8_mode and variant == "probeep" and os.environ.get("PROBEEP_NORMAL_STAGE_TIMING") == "1" and runtime.rank == 0):
                timing = runtime.hotpath_counters()
                timings_ms = dict(timing["normal_stage_timings_ms"])
                timings_ms["gate"] += layout_gate_ms
                print("SGLANG_NORMAL_STAGE_TIMING " + json.dumps(
                    dict(layer=layer.layer_id,
                         timings_ms=timings_ms,
                         stage_counters=timing["normal_stage_counters"],
                         execution_mode=timing["last_execution_mode"])),
                      flush=True)
            official_path_trace.note("probeep_audit_gate", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None), audit=bool(audit))
            if audit:
                if isinstance(copied, torch.Tensor):
                    copied = int(copied.item())
                record = dict(variant=variant,
                              layer=layer.layer_id,
                              rank=runtime.rank,
                              tokens=hidden_states.size(0),
                              migration_bytes=copied,
                              **runtime.hotpath_counters())
                if (fp8_mode and getattr(runtime, "normal_executor", None) is not None
                        and runtime.normal_executor.input_workspace is not None):
                    workspace = runtime.normal_executor.input_workspace
                    record["input_workspace"] = dict(calls=workspace.calls,
                                                     allocations=workspace.allocations,
                                                     capacity=workspace.values.shape[0],
                                                     retained_events=len(runtime.normal_executor.dispatch_events.events or ()))
                if fp8_mode and runtime.planner is not None:
                    record.update(normal_load_audit(runtime))
                    if runtime.normal_admission_report is not None:
                        admission = dict(runtime.normal_admission_report)
                        counts = admission.get("plan_expert_counts")
                        if counts is not None:
                            # One payload per distinct route shape, not per layer.
                            digest = admission.get("plan_counts_sha256")
                            if digest and digest == getattr(runtime, "_audit_plan_counts_sha", None):
                                admission.pop("plan_expert_counts")
                            else:
                                runtime._audit_plan_counts_sha = digest
                        record["admission"] = admission
                    prefetch_cache = getattr(runtime, "normal_prefetch_cache", None)
                    if prefetch_cache is not None:
                        # `timeline_records` is append-only and never trimmed, so
                        # copying it into every audit record made the record's own
                        # size grow with the number of executed layers.  Measured
                        # on the admit-disabled cell: per-layer stage time runs
                        # gate 1.18/planner 4.61/migration 1.32/dispatch 17.3 ms at
                        # call 1 and 62/112/48/95 ms at call 50 - a 30-50x blow-up
                        # that is the instrumentation, not the kernel.  The tail is
                        # enough to read the prefetch behaviour; the full list stays
                        # behind an explicit request.
                        timeline = prefetch_cache.timeline_records
                        full = os.environ.get("PROBEEP_PREFETCH_TIMELINE_AUDIT_FULL") == "1"
                        record["prefetch"] = dict(counters=dict(prefetch_cache.counters),
                                                  timeline_count=len(timeline),
                                                  timeline=(list(timeline) if full else list(timeline[-8:])),
                                                  prediction=dict(getattr(prefetch_cache, "_last_prediction_stats", {})))
                gate_metrics = getattr(runtime, "_normal_counts_gate_metrics", None)
                if gate_metrics:
                    record["gate"] = dict(gate_metrics)
                if variant == "probeep" and hasattr(runtime, "last_placement"):
                    record.update(runtime.last_placement)
                    record["execution_loads"] = torch.bincount(runtime.routed[runtime.routed >= 0] // runtime.dispatch_slots,
                                                               minlength=runtime.world).tolist()
                # Wall clock on every record.  The audit already carries `call`
                # and cumulative stage timings, but without a time stamp a
                # record cannot be attributed to a bench pass: 182 calls over
                # 16 passes is 11.4, so binning by call index drifts by a pass
                # and the per-pass attribution it produces is fiction.
                record.setdefault("ts_unix", round(__import__("time").time(), 6))
                print("SGLANG_NORMAL_PREFILL_AUDIT " + json.dumps(record), flush=True)
                # G4 needs the same layer's output from two arms; the audit has
                # counters only.  One guarded call, inert unless the variable is
                # set, and bounded by the dump module's own file cap.
                if layer_dump.enabled() and layer_dump.selected_layer(layer.layer_id):
                    root, limit, max_files = layer_dump._config()
                    # The arm that served *this* batch, not the install-time
                    # variant: a benchmark run alternates arms, so naming the dump
                    # after `variant` wrote both arms into one file per layer and
                    # G4 ended up with 376 probeep files and no pair to compare.
                    layer_dump.dump(root,
                                    active_variant,
                                    runtime.rank,
                                    layer.layer_id,
                                    output,
                                    input_digest=layer_dump.digest_of(hidden_states),
                                    mode=("fp8" if fp8_mode else "bf16"),
                                    tokens_limit=limit,
                                    max_files=max_files)
        outer.wait_stream(runtime.stream)
        hidden_states.record_stream(runtime.stream)
        topk_output.topk_ids.record_stream(runtime.stream)
        topk_output.topk_weights.record_stream(runtime.stream)
        output.record_stream(outer)
        if os.environ.get("PROBEEP_NORMAL_RELEASE_READY_IPC", "0") == "1":
            retire_ready_normal_data_planes(states, layer)
        if fp8_mode:
            # Stream uses are recorded; do not retain this call's input storage.
            runtime.source = None
        output = output[:0] if empty_rank else output
        if finite_only:
            record = dict(layer=layer.layer_id, rank=runtime.rank, inputs=input_diagnostic, output=nonfinite_summary(output))
            print("SGLANG_PROBEEP_PREFILL_FINITE " + json.dumps(record), flush=True)
            if record["output"]["count"]:
                raise AssertionError(f"probeep prefill nonfinite: {record}")
        if reference is not None:
            actual_cpu = output.float().cpu()
            reference_cpu = reference.float().cpu()
            denominator = reference_cpu.norm().clamp_min(1e-6)
            relative_l2 = ((actual_cpu - reference_cpu).norm() / denominator).item()
            record = dict(layer=layer.layer_id,
                          rank=runtime.rank,
                          tokens=hidden_states.size(0),
                          relative_l2=relative_l2,
                          inputs=input_diagnostic,
                          actual=nonfinite_summary(actual_cpu),
                          reference=nonfinite_summary(reference_cpu))
            if fp8_mode:
                record["call"] = runtime.native_normal_calls
                home_cpu = (home_output[:0] if empty_rank else home_output).float().cpu()
                record["home_relative_l2"] = ((home_cpu - reference_cpu).norm() / denominator).item()
                record["balanced_vs_home_l2"] = ((actual_cpu - home_cpu).norm() / denominator).item()
                record["home"] = nonfinite_summary(home_cpu)
            print("SGLANG_NORMAL_PREFILL_PARITY " + json.dumps(record), flush=True)
            if (not torch.isfinite(actual_cpu).all() or not torch.isfinite(reference_cpu).all() or not math.isfinite(relative_l2)
                    or relative_l2 > 0.015):
                if fp8_mode:
                    record["failure_details"] = parity_failure_details(actual_cpu, reference_cpu, home_cpu, topk_output.topk_ids,
                                                                       topk_output.topk_weights)
                raise AssertionError(f"official normal parity failed: {record}")
        official_path_trace.note("probeep_return", rank=dist.get_rank(), layer=getattr(layer, "layer_id", None))
        return output

    # Per-layer wall samples live on the adapter, because the served copies are
    # the patched module attributes: a sampler on DeepEPMoE.forward_impl captured
    # nothing while the log showed the cheap gate every layer (addendum 163).
    _adapter_body = forward
    if official_path_trace.enabled():
        _unaudited_body = _adapter_body

        def _execution_audited_body(layer, hidden_states, topk_output):
            token = official_path_trace.begin_execution(_wall_runtime(layer))
            error = None
            try:
                official_path_trace.execution_forward_context(_normal_forward_batch_ref, _normal_forward_batch_epoch)
                return _unaudited_body(layer, hidden_states, topk_output)
            except BaseException as exc:
                error = type(exc).__name__
                raise
            finally:
                official_path_trace.finish_execution(token, _wall_runtime(layer), error=error)

        _adapter_body = _execution_audited_body
    _wall_state = {"sampler": None, "seq": 0, "error": None}

    def diagnostic_arm():
        """The benchmark arm this forward belongs to, or None outside a cell."""
        try:
            from . import benchmark_toggle as _toggle
        except Exception:  # noqa: BLE001 - diagnostics must not fail a layer
            return None
        try:
            return _toggle.current_arm()
        except Exception:  # noqa: BLE001
            return None

    def _wall_runtime(layer):
        """The per-layer runtime, or None before its first call built it.

        `states` also counts calls for the gate trace, so the value is duck-typed
        rather than trusted: a counter is simply not a runtime.
        """
        try:
            runtime_for_sample = states.get(layer)
        except NameError:  # the cache is not in this closure
            return None
        if hasattr(runtime_for_sample, "hotpath_counters"):
            return runtime_for_sample
        return None

    def _wall_counters(runtime_for_sample):
        if runtime_for_sample is None:
            return None
        # Read the timings off the runtime itself.  `hotpath_counters()` carries
        # an empty `normal_stage_timings_ms` for this stack, so every sample came
        # out with the wall time and no stage delta at all (155648 records, five
        # fields), which is precisely the attribution the sampler exists for.
        timings = getattr(runtime_for_sample, "normal_stage_timings_ms", None)
        if timings is None:
            return dict(runtime_for_sample.hotpath_counters()["normal_stage_timings_ms"])
        return dict(timings)

    def forward(layer, hidden_states, topk_output):
        wall_samples = diagnostic_samples_path()
        wall_started = (time.perf_counter() if diagnostic_wall_timing() or wall_samples else None)
        wall_sampler = None
        wall_before = None
        if wall_started is not None and wall_samples:
            wall_sampler = _wall_state["sampler"]
            if wall_sampler is None:
                wall_sampler = LayerWallSampler(wall_samples)
                _wall_state["sampler"] = wall_sampler
            wall_before = _wall_counters(_wall_runtime(layer))
        _probe_on = os.environ.get("PROBEEP_PROBE_TRACE", "0") == "1"
        if _probe_on:
            _probe_rank = (dist.get_rank() if dist.is_initialized() else -1)
            _probe_key = ("fwd", _probe_rank)
            _probe_n = _PROBE_FWD_SEEN.get(_probe_key, 0)
            if _probe_n < 100000:
                _PROBE_FWD_SEEN[_probe_key] = _probe_n + 1
                print("SGLANG_PROBE_TRACE " +
                      json.dumps(dict(event="FWD_ENTER", rank=_probe_rank, layer=getattr(layer, "layer_id", -1), n=_probe_n)),
                      flush=True)
                try:
                    _out = _adapter_body(layer, hidden_states, topk_output)
                except BaseException:
                    print("SGLANG_PROBE_TRACE " +
                          json.dumps(dict(event="FWD_RAISE", rank=_probe_rank, layer=getattr(layer, "layer_id", -1))),
                          flush=True)
                    raise
                print("SGLANG_PROBE_TRACE " + json.dumps(dict(event="FWD_EXIT", rank=_probe_rank, layer=getattr(layer, "layer_id", -1))),
                      flush=True)
                return _out
        try:
            if wall_sampler is not None or os.environ.get("PROBEEP_MOE_PROFILE_ONCE", "0") == "1":
                arm = diagnostic_arm() or "unknown"
                prof_path = os.environ.get("PROBEEP_MOE_PROFILE_PATH", os.path.join(
                    tempfile.gettempdir(), "probeep_arm_profile_%s_r%s.json")) % (arm, dist.get_rank() if dist.is_initialized() else 0)
                # Keyed by arm only: keying on the layer id traced every layer
                # of every rank (752 traces) and destroyed the cell it ran in.
                return arm_profile_once(prof_path, arm, lambda: _adapter_body(layer, hidden_states, topk_output))
            return _adapter_body(layer, hidden_states, topk_output)
        finally:
            if wall_started is not None:
                elapsed_ms = (time.perf_counter() - wall_started) * 1000.0
                if wall_sampler is not None:
                    try:
                        _wall_state["seq"] += 1
                        runtime_after = _wall_runtime(layer)
                        after = _wall_counters(runtime_after) or {}
                        before = wall_before if wall_before is not None else dict.fromkeys(after, 0.0)
                        record = layer_wall_record(
                            seq=_wall_state["seq"],
                            mode=getattr(runtime_after, "last_execution_mode", "?"),
                            wall_ms=elapsed_ms,
                            before=before,
                            after=after,
                        )
                        record["layer"] = getattr(layer, "layer_id", -1)
                        record["rank"] = getattr(runtime_after, "rank", -1)
                        # Which arm served this forward: the two arms differ by
                        # exactly this flag, so without it the sample file cannot
                        # attribute a per-layer delta to either side.
                        record["arm"] = diagnostic_arm()
                        wall_sampler.add(record)
                    except Exception as exc:  # noqa: BLE001 - diagnostics must not
                        # fail a served layer; report the first failure once.
                        if _wall_state.get("error") is None:
                            _wall_state["error"] = f"{type(exc).__name__}: {exc}"
                            print("SGLANG_NORMAL_LAYER_WALL_SAMPLE_ERROR " + _wall_state["error"], flush=True)

    if layer_dump.enabled():
        untraced_adapter = forward

        def traced_adapter(layer, hidden_states, topk_output):

            def metadata():
                batch_id = _normal_explicit_batch_identity(layer, hidden_states, topk_output)
                arm = (benchmark_toggle.current_arm_for_batch(batch_id) if benchmark_toggle is not None else variant)
                return {
                    "variant": arm,
                    "rank": dist.get_rank(),
                    "layer": layer.layer_id,
                    "batch": batch_id,
                    "mode": "fp8" if fp8_mode else "bf16"
                }

            return layer_dump.capture_adapter_call(lambda: untraced_adapter(layer, hidden_states, topk_output),
                                                   hidden_states,
                                                   topk_output.topk_ids,
                                                   topk_output.topk_weights,
                                                   metadata=metadata,
                                                   capture_active=lambda: _normal_graph_capture_active() or not get_is_extend_in_batch())

        forward = traced_adapter

    forward.prefetch_scheduler = prefetch_scheduler
    # Wrap with the pass profiler *before* the adapter is installed into every
    # loaded copy; wrapping only the class attribute traced nothing that served.
    forward = install_pass_profiler(forward)
    if (os.environ.get("PROBEEP_NORMAL_COST_TRACE") == "1" and os.environ.get("PROBEEP_HOST_SUBMIT_AUDIT") == "1"):
        from sglang_host_submit import install_cost_trace
        forward = install_cost_trace(int(os.environ.get("PROBEEP_NORMAL_COST_LAYER", "13")),
                                     int(os.environ.get("PROBEEP_NORMAL_COST_REPETITIONS", "0")),
                                     forward_impl=forward)
    install_gather_audit()
    # Patch every loaded copy of the MoE layer module, not just the one this
    # import resolved to.  A launch that patched a shadowed copy printed
    # "adapter variant=probeep" and then served the official path with
    # `probeep_return` at zero, which is indistinguishable from a slow ProbeEP.
    # Install the adapter on every loaded copy. When the model dispatches the
    # inherited base body, the trace wrapper below dispatches only DeepEPMoE
    # instances into the adapter while retaining the captured official body for
    # all other instances.
    _patch_names = module_names_for_patch(list(sys.modules))
    _patched = install_patched_method([(name, sys.modules[name]) for name in _patch_names], "forward_impl", forward)
    if not _adapt_base:
        DeepEPMoE.forward_impl = forward
    if not _adapt_base and str(getattr(DeepEPMoE, "forward_impl", None)) != str(forward):
        raise AssertionError("normal prefill adapter did not install")
    # The "deep" runner can bind `forward_impl` per instance, so patching the
    # class attribute is not enough: the launch then reports ours=true, prints
    # the install line, and still executes the official implementation
    # (`probeep_return` 0, `NORMAL_PREFILL_INIT` 0 on a served burst).  Wrapping
    # `forward` rebinds the adapter on the instance before the original forward
    # consults it, which covers both binding styles.
    if (not _adapt_base and os.environ.get("PROBEEP_NORMAL_PATCH_FORWARD", "1") == "1"):
        _original_forward = DeepEPMoE.forward

        def _forward_rebinds_adapter(self, hidden_states, topk_output):
            if getattr(self, "forward_impl", None) is not forward:
                self.forward_impl = forward.__get__(self, type(self))
                if os.environ.get("PROBEEP_NORMAL_PATH_TRACE", "0") == "1":
                    print("SGLANG_NORMAL_PREFILL_REBIND " + json.dumps(dict(cls=f"{type(self).__module__}.{type(self).__qualname__}")),
                          flush=True)
            return _original_forward(self, hidden_states, topk_output)

        DeepEPMoE.forward = _forward_rebinds_adapter
        for _name in _patch_names:
            _owner = getattr(sys.modules.get(_name, None), "DeepEPMoE", None)
            if _owner is not None and _owner is not DeepEPMoE:
                _owner.forward = _forward_rebinds_adapter
    # Which class the model will actually instantiate, and from which file: two
    # sglang trees (or two import orders) give two class objects with the same
    # name, and patching one of them is invisible in every other trace.
    try:
        _impl = get_moe_impl_class(None)
    except Exception as _exc:  # quant config may be required
        _impl = None
        _impl_error = repr(_exc)
    else:
        _impl_error = None
    print("SGLANG_NORMAL_PREFILL_IMPL " + json.dumps(
        dict(impl_identity=_impl is DeepEPMoE,
             impl_qualname=(f"{getattr(_impl, '__module__', '?')}."
                            f"{getattr(_impl, '__qualname__', '?')}"),
             impl_file=getattr(sys.modules.get(getattr(_impl, "__module__", ""), None), "__file__", None),
             patched_file=getattr(sys.modules.get(DeepEPMoE.__module__), "__file__", None),
             error=_impl_error)),
          flush=True)
    # Hook the *selection*: `get_moe_impl_class()` answers FusedMoE at install
    # time because the a2a backend global is configured from the server args
    # later.  Patching whatever it returns at the moment the model asks is the
    # only place where the class the model instantiates is known for certain.
    if os.environ.get("PROBEEP_NORMAL_PATCH_SELECTION", "1") == "1":
        _layer_module = sys.modules.get(DeepEPMoE.__module__)
        _original_select = getattr(_layer_module, "get_moe_impl_class", None)
        if _original_select is not None and not getattr(_original_select, "_probeep_selection_hook", False):
            _reported = set()

            def _select_with_adapter(*args, **kwargs):
                cls = _original_select(*args, **kwargs)
                if cls is not None:
                    install_patched_method([(cls.__module__, sys.modules.get(cls.__module__))],
                                           "forward_impl",
                                           forward,
                                           owner_name=cls.__name__)
                if cls is not DeepEPMoE and cls is not None:
                    if cls.__module__ not in _reported:
                        _reported.add(cls.__module__)
                        print("SGLANG_NORMAL_PREFILL_SELECT " +
                              json.dumps(dict(impl=f"{cls.__module__}.{cls.__qualname__}", adapter=False)),
                              flush=True)
                    if os.environ.get("PROBEEP_NORMAL_REQUIRE_DEEPEP", "0") == "1":
                        raise AssertionError("ProbeEP needs the DeepEP MoE implementation, got "
                                             f"{cls.__module__}.{cls.__qualname__}: the launch "
                                             "would silently serve the official path")
                return cls

            _select_with_adapter._probeep_selection_hook = True
            rebound = install_patched_function(list(sys.modules.items()), "get_moe_impl_class", _original_select, _select_with_adapter)
            print("SGLANG_NORMAL_PREFILL_SELECT_HOOK " + json.dumps(dict(rebound=rebound)), flush=True)
    # Which class serves the MoE layer *in this launch* is not answerable from
    # the config: the selection hook rebinds and is still never called, so trace
    # the official implementation too.  This wrapper only reports and delegates -
    # it must never change what the official path computes.
    if os.environ.get("PROBEEP_NORMAL_TRACE_IMPL", "1") == "1":
        _FusedMoE = _OfficialFusedMoE
        if _FusedMoE is not None:
            _original_fused_impl = _FusedMoE.forward_impl
            if not getattr(_original_fused_impl, "_probeep_impl_trace", False):
                # The instance is a DeepEPMoE but the executed body is the base
                # class one, so dispatch on the instance type: ProbeEP for the
                # DeepEP layer, the untouched implementation for anything else.
                def _dispatch_fused_impl(self, hidden_states, topk_output, *args, _original=_original_fused_impl, **kwargs):
                    kind = type(self)
                    if _adapt_base and isinstance(self, DeepEPMoE):
                        if not getattr(kind, "_probeep_impl_traced", False):
                            kind._probeep_impl_traced = True
                            print("SGLANG_NORMAL_PREFILL_IMPL_USED " +
                                  json.dumps(dict(cls=f"{kind.__module__}.{kind.__qualname__}", adapter=True)),
                                  flush=True)
                        return forward(self, hidden_states, topk_output)
                    if not getattr(kind, "_probeep_impl_traced", False):
                        kind._probeep_impl_traced = True
                        print("SGLANG_NORMAL_PREFILL_IMPL_USED " +
                              json.dumps(dict(cls=f"{kind.__module__}.{kind.__qualname__}", adapter=False)),
                              flush=True)
                    return _original(self, hidden_states, topk_output, *args, **kwargs)

                _dispatch_fused_impl._probeep_impl_trace = True
                _FusedMoE.forward_impl = _dispatch_fused_impl
        if _adapt_base and (_FusedMoE is None or not getattr(_FusedMoE.forward_impl, "_probeep_impl_trace", False)):
            raise AssertionError("inherited-base dispatch requested but FusedMoE wrapper is not installed")
    print("SGLANG_NORMAL_PREFILL_PATCH " + json.dumps(dict(candidates=_patch_names, patched=_patched, resolved=DeepEPMoE.__module__)),
          flush=True)
    if not _patched:
        raise AssertionError("no loaded MoE layer module accepted the normal prefill adapter")
    # A copy imported after this point is a different class object, so keep the
    # install honest for the first minutes of the run instead of trusting the
    # startup scan.  The thread costs two dict walks every couple of seconds.
    if os.environ.get("PROBEEP_NORMAL_PATCH_WATCH", "1") == "1":

        def _watch_installs():
            deadline = time.time() + float(os.environ.get("PROBEEP_NORMAL_PATCH_SECONDS", "300"))
            started = time.time()
            next_state = started + 20.0
            while time.time() < deadline:
                time.sleep(2.0)
                if time.time() >= next_state:
                    next_state = time.time() + 30.0
                    # "Installed" is not "in force": another patch can replace
                    # the method, or the model can hold a different class.  This
                    # state line separates those two cases from a slow run.
                    print("SGLANG_NORMAL_PREFILL_PATCH_STATE " + json.dumps(
                        dict(ours=str(DeepEPMoE.forward_impl) == str(forward),
                             qualname=getattr(DeepEPMoE.forward_impl, "__qualname__", "?"),
                             module=DeepEPMoE.__module__,
                             candidates=module_names_for_patch(list(sys.modules)))),
                          flush=True)

        threading.Thread(target=_watch_installs, daemon=True, name="probeep-patch-watch").start()
    print(f"SGLANG_NORMAL_PREFILL_ADAPTER variant={variant} decode=unchanged", flush=True)
    # The adapter line above says the module ran; it does not say the running
    # process reaches the adapter.  A launch that printed the adapter and then
    # logged zero audit records looked identical to a ProbeEP run until the
    # entry note below separated "not installed" from "installed but never
    # called".  Both notes are inert without PROBEEP_NORMAL_PATH_TRACE=1.
    official_path_trace.note("adapter_installed",
                             rank=(dist.get_rank() if dist.is_initialized() else None),
                             variant=variant,
                             patched=type(DeepEPMoE.forward_impl).__name__)

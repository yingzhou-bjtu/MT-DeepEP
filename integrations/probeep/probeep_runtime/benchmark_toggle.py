"""Benchmark-only cross-rank arm switching for one live service."""

import hashlib
import json
import os
import sys
import socket
import threading
import time

_arm = os.environ.get("PROBEEP_BENCH_INITIAL_ARM", "probeep")
_arm_token = os.environ.get("PROBEEP_BENCH_INITIAL_TOKEN", "startup")
_requested_arm = _arm
_capture_token = None
_capture_done = set()
_counts = {
    "deepep": 0,
    "probeep": 0,
    "probeep_endogenous": 0,
    "probeep_moonep": 0,
}
_batch_arms = {}
# Seed the control state from the launch-time arm.  This closes the short
# window before the watcher receives its first poll/ACK: the initial no-admit
# cell must not construct a cross-server data plane during its first batch.
_admission_disabled = _arm == "probeep_noadmit"
_skew_percent = int(os.environ.get("PROBEEP_FAKE_SKEW", "0") or "0")
_skew_token = os.environ.get("PROBEEP_BENCH_INITIAL_SKEW_TOKEN", "startup")
_rank = None
_world_size = None
_start_lock = threading.Lock()
_committed_arm_ack = None


def _request(payload):
    host = os.environ["PROBEEP_BENCH_CONTROL_HOST"]
    port = int(os.environ["PROBEEP_BENCH_CONTROL_PORT"])
    with socket.create_connection((host, port), timeout=5) as connection:
        stream = connection.makefile("rwb")
        stream.write(json.dumps(payload).encode() + b"\n")
        stream.flush()
        response = stream.readline()
    if not response:
        raise ConnectionError("benchmark control server closed the connection")
    return json.loads(response)


def _capture_ack(payload):
    # This ACK is idempotent by (token, rank). A transient TCP reset must not
    # strand the other EP ranks in dispatch while this rank leaves forward.
    for attempt in range(3):
        try:
            return _request(payload)
        except (ConnectionError, OSError, TimeoutError) as error:
            _log(f"CAPTURE_ACK_RETRY rank={payload['rank']} token={payload['token']} "
                 f"attempt={attempt + 1} error={type(error).__name__}")
            if attempt == 2:
                raise
            time.sleep(0.05 * (attempt + 1))


def _log(message):
    line = f"[probeep-toggle] {message}\n"
    sys.stderr.write(line)
    sys.stderr.flush()
    # The bench's stderr is not kept per cell, and the arm transition is the
    # suspected failure point, so the log is also appended to one file that
    # survives the run.
    path = os.environ.get("PROBEEP_ARM_LOG")
    if path:
        try:
            with open(path, "a") as handle:
                handle.write(f"{os.getpid()} t={time.monotonic():.3f} {message}\n")
        except OSError:
            pass


def _clean_shared_normal_buffer():
    """Drain and reset the AUTO buffer before acknowledging a new arm."""
    import torch
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPBuffer

    started = time.monotonic()
    _log("ARM_CLEAN_BEGIN")
    synchronize = getattr(torch.musa, "synchronize", None)
    if synchronize is not None:
        synchronize()
        _log(f"ARM_CLEAN_DRAIN_MS {((time.monotonic() - started) * 1000.0):.1f}")
    # The C1 service uses the normal/auto buffer.  Switching through
    # low-latency here invokes DeepEP's clean_low_latency_buffer(), which can
    # block waiting for an LL buffer that this service never owns.  Retire the
    # normal generation in place; the native normal counter ring and the first
    # stream drain are the relevant lifetimes for this arm transition.
    DeepEPBuffer.set_dispatch_mode_as_normal()
    if synchronize is not None:
        synchronize()
    _log(f"ARM_CLEAN_END_MS {((time.monotonic() - started) * 1000.0):.1f}")


def _watch():
    global _arm, _arm_token, _requested_arm, _capture_token
    global _skew_percent, _skew_token
    global _admission_disabled
    global _committed_arm_ack
    observed_arm = None
    observed_epoch = None
    observed_capture = None
    observed_skew = None
    while True:
        try:
            state = _request({"action": "poll", "rank": _rank})
            epoch = state.get("epoch")
            if epoch is not None and epoch != observed_epoch:
                # A new control server means a new cell.  The startup token is
                # the same string every time, so without this the client would
                # consider the arm already acknowledged and the cell would time
                # out with "acked=0".
                observed_epoch = epoch
                observed_arm = None
            arm_token = state["arm_token"]
            server_epoch = state.get("epoch")
            arm = state["arm"]
            raw_arm = arm
            if observed_arm is None:
                _log(f"first poll ok rank={_rank} arm={raw_arm} "
                     f"token={arm_token}")
            if (arm_token, arm) != observed_arm:
                if arm == "probeep_noadmit":
                    arm = "probeep"
                elif arm == "probeep_endogenous":
                    os.environ["PROBEEP_ADMISSION_SCHEME"] = "endogenous"
                    arm = "probeep"
                elif arm == "probeep_moonep":
                    os.environ["PROBEEP_ADMISSION_SCHEME"] = "moonep"
                    arm = "probeep"
                # Keep both comparison arms on the ProbeEP executor. The only
                # difference is whether its replica admission may move weights.
                # This process-local flag is set after the control token is
                # accepted and before ARM_ACK, so the bench's all-rank barrier
                # makes every rank enter the request with the same value.
                import stage_diag
                import intra_witness
                # Both observers wrap the same methods. Retire the previous
                # owner before the next observer captures its method table.
                bank = arm_token.endswith("-bank-witness")
                if not bank:
                    intra_witness.switch(False)
                stage_diag.switch(arm_token, arm, _rank)
                if bank:
                    intra_witness.switch(True)
                previous_arm_token = _arm_token
                had_committed_arm = globals().get("_arm_switch_count", 0) > 0
                _admission_disabled = raw_arm == "probeep_noadmit"
                _requested_arm = raw_arm
                _arm = arm
                _arm_token = arm_token
                observed_arm = (arm_token, raw_arm)
                # The controller ACK is the commit point.  Clean on the
                # watcher thread before ACK so every rank retires its prior
                # generation before the client can send the next batch.  A
                # forward-path clean is unsafe for concurrency=1 because DP
                # ranks reach that path at different times.
                if had_committed_arm and arm_token != previous_arm_token:
                    _clean_shared_normal_buffer()
                    _log(f"ARM_BUFFER_CLEAN rank={_rank} token={arm_token}")
                _switches = globals().get("_arm_switch_count", 0) + 1
                globals()["_arm_switch_count"] = _switches
                _log(f"ARM_SWITCH #{_switches} rank={_rank} arm={arm} "
                     f"token={arm_token}")
                ack = _request({
                    "action": "arm_ack",
                    "rank": _rank,
                    "token": arm_token,
                    "arm": arm,
                    "pid": os.getpid(),
                    "epoch": server_epoch,
                })
                if ack.get("ok", False):
                    _committed_arm_ack = (server_epoch, arm_token, _rank, arm, os.getpid())
                    _log(f"ARM_ACK rank={_rank} arm={arm} token={arm_token}")
                else:
                    _log(f"ARM_ACK_REJECTED rank={_rank} arm={arm} token={arm_token}")
            capture_token = state.get("capture_token")
            if capture_token and capture_token != observed_capture:
                _capture_token = capture_token
                observed_capture = capture_token
                _request({
                    "action": "capture_ready",
                    "rank": _rank,
                    "token": capture_token,
                })
            skew_token = state.get("skew_token", "startup")
            skew_percent = int(state.get("skew_percent", _skew_percent))
            if (skew_token, skew_percent) != observed_skew:
                from sglang_fake_skew import set_active_skew

                _skew_percent = set_active_skew(skew_percent)
                _skew_token = skew_token
                observed_skew = (skew_token, skew_percent)
                _request({
                    "action": "skew_ack",
                    "rank": _rank,
                    "token": skew_token,
                    "skew_percent": _skew_percent,
                })
        except (ConnectionError, OSError, TimeoutError, ValueError):
            time.sleep(0.2)
        except Exception:  # noqa: BLE001 - a dead thread must be visible
            import traceback

            _log(f"watch crashed rank={_rank}: {traceback.format_exc()}")
            time.sleep(1.0)
        time.sleep(0.1)


def _ensure_started():
    global _rank, _world_size
    if _rank is not None:
        return
    if not (os.environ.get("PROBEEP_BENCH_CONTROL_HOST") and os.environ.get("PROBEEP_BENCH_CONTROL_PORT")):
        return
    with _start_lock:
        if _rank is not None:
            return
        import torch.distributed as dist

        if not dist.is_initialized():
            return
        _rank = dist.get_rank()
        _world_size = dist.get_world_size()
        _log(f"toggle client started rank={_rank} world={_world_size} "
             f"endpoint={os.environ.get('PROBEEP_BENCH_CONTROL_HOST')}:"
             f"{os.environ.get('PROBEEP_BENCH_CONTROL_PORT')}")
        threading.Thread(
            target=_watch,
            name="probeep-benchmark-toggle",
            daemon=True,
        ).start()


def start_when_ready():
    import torch.distributed as dist

    while not dist.is_initialized():
        time.sleep(0.01)
    _ensure_started()


def current_arm():
    _ensure_started()
    return _arm


def admission_disabled():
    """Whether the current measured arm forbids replica migration."""
    _ensure_started()
    return _admission_disabled


def arm_state():
    """Return the semantic arm separately from the shared ProbeEP executor."""
    _ensure_started()
    return {
        "requested_arm": _requested_arm,
        "execution_arm": _arm,
        "admission_disabled": _admission_disabled,
    }


def current_skew():
    _ensure_started()
    return _skew_percent


def current_arm_for_batch(batch_identity):
    _ensure_started()
    if batch_identity is None:
        return _arm
    # Identical prompts can produce the same ForwardBatch signature across
    # benchmark rounds.  Pin the arm token as well: an arm switch must not be
    # shadowed by a mapping from an earlier round, or route capture can label
    # a ProbeEP request as DeepEP and execute it after deactivating the
    # ProbeEP weight views.
    entry = _batch_arms.get(batch_identity)
    if entry is None or entry[0] != _arm_token:
        entry = (_arm_token, _arm)
        _batch_arms[batch_identity] = entry
        if len(_batch_arms) > 16:
            oldest = next(iter(_batch_arms))
            del _batch_arms[oldest]
    return entry[1]


def arm_transition_token():
    _ensure_started()
    return _arm_token


def precision_entry_identity():
    """Snapshot the already committed control identity, never a later arm."""
    if not (os.environ.get("PROBEEP_BENCH_CONTROL_HOST") and os.environ.get("PROBEEP_BENCH_CONTROL_PORT")):
        return None
    _ensure_started()
    identity = _committed_arm_ack
    if identity is None or identity[1] != _arm_token or identity[2] != _rank:
        raise RuntimeError("precision forward requires a committed arm ACK identity")
    epoch, token, rank, arm, pid = identity
    return dict(epoch=epoch, token=token, rank=rank, arm=arm, pid=pid)


def ack_precision_forward(identity, receipt):
    """Reuse arm ACK transport; receipt_key makes retries forward-idempotent."""
    payload = dict(identity, action="arm_ack", counts=dict(_counts), precision_forward_receipt=receipt)
    response = _capture_ack(payload)
    if response.get("ok") is not True:
        raise RuntimeError("precision forward arm ACK was rejected")
    return response


def note_forward(arm):
    _counts[arm] = _counts.get(arm, 0) + 1
    if arm == "probeep":
        scheme = (os.environ.get("PROBEEP_ADMISSION_SCHEME", "endogenous") or "endogenous").strip().lower()
        key = f"probeep_{scheme}"
        _counts[key] = _counts.get(key, 0) + 1


def try_capture(topk_ids, topk_weights):
    global _capture_token
    token = _capture_token
    if token is None or token in _capture_done:
        return
    _capture_done.add(token)
    payload = {
        "action": "capture_ack",
        "token": token,
        "rank": _rank,
        "skew_percent": _skew_percent,
        "counts": dict(_counts),
    }
    payload.update(arm_state())
    import torch

    ids = topk_ids.detach().cpu()
    payload.update({
        "route_sha256":
        hashlib.sha256(
            json.dumps(
                {
                    "ids": ids.tolist(),
                    "weights": topk_weights.detach().cpu().tolist()
                },
                separators=(",", ":"),
            ).encode()).hexdigest(),
        "route_shape":
        list(ids.shape),
    })
    from sglang.srt.runtime_context import get_parallel

    ep_size = int(get_parallel().moe_ep_size)
    num_physical_experts = int(os.environ.get("PROBEEP_FAKE_PHYSICAL_EXPERTS", "256"))
    local_physical_experts = max(1, (num_physical_experts + ep_size - 1) // ep_size)
    valid_ids = ids[ids >= 0].to(dtype=torch.int64)
    physical_histogram = torch.bincount(
        valid_ids,
        minlength=num_physical_experts,
    )[:num_physical_experts]
    owner_rank_histogram = torch.bincount(
        valid_ids // local_physical_experts,
        minlength=ep_size,
    )[:ep_size]
    from sglang_fake_skew import (
        current_skew,
        owner_rank_budget,
        synthetic_physical_topk_ids,
    )

    expected_ids = synthetic_physical_topk_ids(
        torch.zeros_like(ids),
        num_physical_experts,
        ep_size,
        current_skew(),
    )
    expected_ids = torch.where(ids < 0, ids, expected_ids)
    owner_count = (num_physical_experts + local_physical_experts - 1) // local_physical_experts
    if torch.equal(ids, expected_ids):
        valid_ids = expected_ids[expected_ids >= 0].to(dtype=torch.int64)
        physical_histogram = torch.bincount(valid_ids, minlength=num_physical_experts)[:num_physical_experts]
        owner_rank_histogram = torch.bincount(valid_ids // local_physical_experts, minlength=ep_size)[:ep_size]
    payload.update({
        "ep_size": ep_size,
        "num_physical_experts": num_physical_experts,
        "physical_histogram": physical_histogram.tolist(),
        "owner_rank_histogram": owner_rank_histogram.tolist(),
        "max_owner_load": int(owner_rank_histogram.max()) if valid_ids.numel() else 0,
        "mean_owner_load": float(owner_rank_histogram.float().mean()),
        "active_owner_ranks": int((owner_rank_histogram > 0).sum()),
        "max_expert_load": int(physical_histogram.max()) if valid_ids.numel() else 0,
        "mean_expert_load": float(physical_histogram.float().mean()),
        "active_experts": int((physical_histogram > 0).sum()),
        "routed_tokens": int(valid_ids.numel()),
        "ids_sha256": hashlib.sha256(json.dumps(ids.tolist(), separators=(",", ":")).encode()).hexdigest(),
        "expected_ids_sha256": hashlib.sha256(json.dumps(expected_ids.tolist(), separators=(",", ":")).encode()).hexdigest(),
        "injection_match": torch.equal(ids, expected_ids),
        "expected_active_owner_ranks": owner_rank_budget(owner_count, current_skew()),
    })
    if _rank == 0:
        payload["rank_zero"] = True
    _capture_ack(payload)

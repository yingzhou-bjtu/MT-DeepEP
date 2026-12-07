"""Untimed IPC payload comparison, removed before measured arm ACK."""
import json
import os
from pathlib import Path
import socket

_original = None
_host_original = None
_seen = False


def out():
    return Path(os.environ["PROBEEP_INTRA_BUNDLE"]) / "output"


def topology(buffer):
    import torch
    row = dict(rank=buffer.rank,
               world=buffer.group_size,
               device=torch.musa.current_device(),
               host=socket.gethostname(),
               rdma=buffer.runtime.get_num_rdma_ranks(),
               ace=buffer.use_ace)
    if row["world"] != 8 or row["rdma"] != 1 or row["ace"] or not 0 <= row["rank"] < 8:
        raise RuntimeError(f"not an eight-rank physical intranode DeepEP buffer: {row}")
    (out() / f"topology-{buffer.rank}.json").write_text(json.dumps(row))


def switch(enabled):
    global _original, _host_original
    import r66_local_observe
    r66_local_observe.switch(enabled)
    from probeep_runtime.musa_replica_cache import GPUReplicaCache
    if enabled and _original is None:
        _original = GPUReplicaCache.update
        GPUReplicaCache.update = checked_update
        _host_original = GPUReplicaCache.apply_host_update
        GPUReplicaCache.apply_host_update = checked_host_update
    elif not enabled and _original is not None:
        GPUReplicaCache.update = _original
        _original = None
        GPUReplicaCache.apply_host_update = _host_original
        _host_original = None


def checked_host_update(self, *args, **kwargs):
    return _observe(self, _host_original(self, *args, **kwargs))


def checked_update(self, *args, **kwargs):
    return _observe(self, _original(self, *args, **kwargs))


def _observe(self, updated):
    global _seen
    import torch
    if _seen or not updated or not self.pull_submitted:
        return updated
    ipc = self.ipc
    self.ready.synchronize()
    changed = self.changed[ipc.rank].cpu().tolist()
    for slot, expert in enumerate(changed):
        owner, local = divmod(expert, ipc.home)
        if expert < 0 or owner == ipc.rank:
            continue
        if ipc.world != 8 or ipc.home != 32 or ipc.ranks_per_server != 8 or owner not in ipc.owners:
            raise RuntimeError("copy destination does not name a local imported peer")
        srcs = ([h.tensor for h in ipc.owners[owner][local]] if ipc.owners_by_expert else [h.tensor[local] for h in ipc.owners[owner]])
        dsts = [t[slot] for t in ipc.replica_weights]
        if not srcs or len(srcs) != len(dsts):
            raise RuntimeError("incomplete immutable FP8 weight/scale payload")
        total = 0
        for src, dst in zip(srcs, dsts):
            if src.shape != dst.shape or src.dtype != dst.dtype or not torch.equal(src.detach().contiguous().view(torch.uint8).cpu(),
                                                                                   dst.detach().contiguous().view(torch.uint8).cpu()):
                raise RuntimeError("completed local replica bytes differ from immutable source")
            total += dst.numel() * dst.element_size()
        if total != self.bytes_per_expert or total != 25171968:
            raise RuntimeError(f"incomplete copied bytes: {total}")
        from probeep_runtime import benchmark_toggle, sglang_prefill
        identity_error = None
        try:
            identity = benchmark_toggle.precision_entry_identity() or {}
        except RuntimeError as exc:
            identity, identity_error = {}, str(exc)
        root = sglang_prefill.current_normal_root_forward()
        batch = root.forward_batch if root is not None else None
        sizes = root._cpu_int_list(getattr(batch, "seq_lens_cpu", None)) if root is not None else None
        tokens = root._cpu_int_list(getattr(batch, "global_num_tokens_cpu", None)) if root is not None else None
        current_size = getattr(batch, "batch_size", None)
        original_size = getattr(batch, "_original_batch_size", None)
        # Persist the actual CPU fields even on shape mismatch. The completed HTTP
        # cohort, verified by RID and RR, owns the lengths used by the offline check.
        row = dict(epoch=identity.get("epoch"),
                   token=identity.get("token"),
                   lengths=sizes,
                   dp_tokens=tokens,
                   arm=identity.get("arm"),
                   ack_rank=identity.get("rank"),
                   identity_error=identity_error,
                   batch_size=current_size,
                   original_size=current_size if original_size is None else original_size,
                   rank=ipc.rank,
                   source=owner,
                   expert=expert,
                   slot=slot,
                   bytes=total,
                   ready=True,
                   byte_equal=True,
                   host=socket.gethostname())
        (out() / f"bank-{ipc.rank}.json").write_text(json.dumps(row))
        _seen = True
        break
    return updated


def require_copy(directory):
    rows = [json.loads(p.read_text()) for p in directory.glob("bank-*.json")]
    window = json.loads((directory / "witness-window.json").read_text())
    ids = window["request_ids"]
    if (not window["epoch"] or not window["token"].endswith("-bank-witness") or len(ids) != 8 or len(set(ids)) != 8
            or any(not isinstance(rid, str) or not rid for rid in ids) or window["cohorts"] != [[0, 2, 4, 6], [1, 3, 5, 7]]
            or window["prompt_tokens"] != [3804] * 8):
        raise ValueError("missing C8 HTTP window identity")
    lengths = [[window["prompt_tokens"][i] for i in cohort] for cohort in window["cohorts"]]
    sums = [sum(cohort) for cohort in lengths]
    for r in rows:
        if (r.get("epoch") != window["epoch"] or r.get("token") != window["token"] or r.get("arm") != "probeep"
                or r.get("ack_rank") != r.get("rank") or type(r.get("rank")) is not int or not 0 <= r["rank"] < 8
                or r.get("batch_size") != 4 or r.get("original_size") != 4 or r.get("lengths") != lengths[r["rank"] // 4]
                or r.get("dp_tokens") != sums):
            raise ValueError(f"foreign/unsupported C8 CPU bank receipt {r!r}; expected groups={lengths}, CPU totals={sums}")
    if not any(r["ready"] is True and r["byte_equal"] is True and r["bytes"] == 25171968 and 0 <= r["source"] < 8 and 0 <= r["rank"] < 8
               and r["rank"] != r["source"] and r["expert"] // 32 == r["source"] and 0 <= r["slot"] < 16 for r in rows):
        raise ValueError("missing positive completed, byte-equal same-host IPC bank copy")
    return rows

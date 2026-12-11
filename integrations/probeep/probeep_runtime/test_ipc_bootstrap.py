"""Gloo protocol test; run with two-rank torchrun to exercise real MUSA IPC."""
from contextlib import ExitStack
from datetime import timedelta
import os
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from probeep_runtime.musa_weight_ipc import ImmutableWeightIPC


def exercise_case(rank, device_test, failure):
    peer = 1 - rank
    if device_test:
        import torch_musa
        from deep_ep import peer_weights
        torch_musa.set_device(rank)
        device = torch.device("musa", rank)
    else:
        device = torch.device("cpu")
        peer_weights = ModuleType("deep_ep.peer_weights")

    exported, imported, released, closed = [], [], [], []
    with ExitStack() as mocks:
        if not device_test:
            ipc_stub = SimpleNamespace(export_tensor=lambda x: SimpleNamespace(shared_storage_info=(None, ) * 4 + (rank, len(exported))))
            event = SimpleNamespace(record=lambda stream: None, ipc_handle=lambda: b"ready")

            class Event:

                def __new__(cls, **kwargs):
                    return event

                @staticmethod
                def from_ipc_handle(device, handle):
                    return event

            mocks.enter_context(
                patch.object(torch,
                             "musa",
                             SimpleNamespace(ipc=ipc_stub,
                                             current_stream=lambda d: None,
                                             Event=Event,
                                             synchronize=lambda: None,
                                             get_device_properties=lambda d: SimpleNamespace(uuid=rank)),
                             create=True))
            mocks.enter_context(patch.object(torch.UntypedStorage, "_release_ipc_counter_musa", lambda *args: None, create=True))
            mocks.enter_context(patch.dict(sys.modules, {"deep_ep": ModuleType("deep_ep"), "deep_ep.peer_weights": peer_weights}))
            mocks.enter_context(
                patch.object(peer_weights,
                             "open_receiver_view",
                             lambda *args: SimpleNamespace(tensor=torch.empty(1), close=lambda: None),
                             create=True))
        export = torch.musa.ipc.export_tensor
        open_view = peer_weights.open_receiver_view
        release = torch.UntypedStorage._release_ipc_counter_musa

        def export_counted(tensor):
            if rank == 1 and failure == "export" and len(exported) == 1:
                raise RuntimeError("injected export")
            handle = export(tensor)
            exported.append(handle.shared_storage_info[4:6])
            return handle

        def release_counted(*credit):
            released.append(credit)
            return release(*credit)

        def open_counted(handle, *args):
            owner = open_view(handle, *args)
            credit = handle.shared_storage_info[4:6]
            imported.append(credit)
            if rank == 1 and failure == "import" and len(imported) == 2:
                owner.close()  # Native storage may already have consumed this credit.
                closed.append(credit)
                raise RuntimeError("injected import")

            class CountedOwner:

                @property
                def tensor(self):
                    return owner.tensor

                def close(self):
                    closed.append(credit)
                    owner.close()

            return CountedOwner()

        mocks.enter_context(patch.object(torch.musa.ipc, "export_tensor", export_counted))
        mocks.enter_context(patch.object(peer_weights, "open_receiver_view", open_counted))
        mocks.enter_context(patch.object(torch.UntypedStorage, "_release_ipc_counter_musa", release_counted))
        if rank == 1 and failure == "producer_event":
            mocks.enter_context(patch.object(torch.musa, "Event", side_effect=RuntimeError("injected producer event")))
        if rank == 1 and failure == "consumer_event":
            mocks.enter_context(patch.object(torch.musa.Event, "from_ipc_handle", side_effect=RuntimeError("injected consumer event")))
        home = tuple((torch.full((1, 8), rank + i, device=device), torch.ones((1, 1), device=device)) for i in (1, 2))
        replica = tuple(tuple(torch.zeros_like(t) for t in pair) for pair in home)
        kwargs = dict(ranks_per_server=2, destination_stream_copies=True, open_experts={peer: (0, )}, open_sources=(peer, ))
        if failure == "old_protocol":
            gather = dist.all_gather_object

            def old_descriptor(output, row, group):
                sender, hostname, protocol, request, error = row
                return gather(output, (sender, hostname, protocol[:-1], request, error), group=group)

            with patch.object(dist, "all_gather_object", old_descriptor if rank == 1 else gather), \
                    pytest.raises(ValueError, match="inconsistent IPC rank order or protocol"):
                ImmutableWeightIPC(home, replica, 1, dist.group.WORLD, **kwargs)
        elif failure:
            phase = "export" if failure in ("export", "producer_event") else "import"
            with pytest.raises(RuntimeError, match=f"weight IPC {phase} failed on rank 1"):
                ImmutableWeightIPC(home, replica, 1, dist.group.WORLD, **kwargs)
        else:
            ipc = ImmutableWeightIPC(home, replica, 1, dist.group.WORLD, **kwargs)
            if device_test:
                assert ipc.copy_local([(rank, 1, peer)]) > 0
                for i, pair in enumerate(replica):
                    assert torch.all(pair[0] == peer + i + 1).item()
                    assert torch.all(pair[1] == 1).item()
            ipc.close()
        assert sorted(imported) == sorted(closed)
        credits = [None, None]
        dist.all_gather_object(credits, (exported, imported + released))
        assert sorted(x for sent, _ in credits for x in sent) == sorted(x for _, used in credits for x in used)
        dist.monitored_barrier(timeout=timedelta(seconds=5))
        if device_test and rank == 0:
            print("MUSA_IPC_BOOTSTRAP_PASS", failure or "success", flush=True)


def exercise(rank, rendezvous, device_test):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=20))
    try:
        for failure in ("old_protocol", "export", "producer_event", "import", "consumer_event", None):
            exercise_case(rank, device_test, failure)
    finally:
        dist.destroy_process_group()


def test_one_rank_failure_keeps_collectives_in_order(tmp_path):
    context = mp.start_processes(exercise, args=((tmp_path / "store").as_uri(), False), nprocs=2, join=False, start_method="spawn")
    try:
        deadline = time.monotonic() + 40
        while not context.join(timeout=.2):
            if time.monotonic() >= deadline:
                pytest.fail("IPC initialization stalled")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)


if __name__ == "__main__":
    assert int(os.environ["WORLD_SIZE"]) == 2
    exercise(int(os.environ["RANK"]), "env://", True)

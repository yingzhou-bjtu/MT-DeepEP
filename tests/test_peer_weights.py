"""Run on one node: torchrun --standalone --nproc-per-node=2 tests/test_peer_weights.py"""

import gc
import os
from dataclasses import replace
from datetime import timedelta
from unittest import TestCase
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401

from deep_ep.peer_weights import open_receiver_view


def main() -> None:
    rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    assert world == int(os.environ['LOCAL_WORLD_SIZE']) and world >= 2
    torch.musa.set_device(rank)
    device = torch.device('musa', rank)
    dist.init_process_group('gloo', timeout=timedelta(seconds=90))
    peers = [(rank + 1) % world, (rank - 1) % world]
    bank = torch.arange(3072, dtype=torch.int32, device=device).view(32, 96) + rank * 3072
    source = bank[3:20:2, 5:34:3]
    ready = torch.musa.Event(interprocess=True)
    ready.record(torch.musa.current_stream())
    # At world size two the same reader must be able to reopen the allocation.
    exports = [torch.musa.ipc.export_tensor(source) for _ in peers]
    rows = [None] * world
    dist.all_gather_object(rows, (str(torch.musa.get_device_properties(device).uuid), ready.ipc_handle(), exports))
    uuid, _, (handle, _) = rows[peers[0]]
    shared = handle.shared_storage_info
    invalid = replace(handle, shared_storage_info=(*shared[:3], -1, *shared[4:]))
    with patch.object(torch.UntypedStorage, '_new_shared_musa') as rebuild:
        for candidate, producer in ((handle, 'wrong-producer'), (invalid, uuid)):
            with TestCase().assertRaises(ValueError):
                open_receiver_view(candidate, device, producer)
        rebuild.assert_not_called()

    copy_stream = torch.musa.Stream(device=device)
    owners = []
    ready_events = {}
    with torch.musa.stream(copy_stream):
        for index, peer in enumerate(peers):
            uuid, event, handles = rows[peer]
            owner = open_receiver_view(handles[index], device, uuid)
            owners.append(owner)
            # The asynchronous wait can outlive this loop iteration.
            if peer not in ready_events:
                ready_events[peer] = torch.musa.Event.from_ipc_handle(device, event)
                copy_stream.wait_event(ready_events[peer])
            assert owner.tensor.device == device and owner.tensor.stride() == source.stride()
            assert owner.tensor.storage_offset() == source.storage_offset()
    dist.barrier()
    for owner, peer in zip(owners, peers):
        with torch.musa.stream(copy_stream):
            result = owner.tensor.clone()
        copy_stream.synchronize()
        owner.close()
        expected = torch.arange(3072, dtype=torch.int32).view(32, 96)[3:20:2, 5:34:3] + peer * 3072
        assert torch.equal(result.cpu(), expected)
        # Retire the first set of imports on every rank before using the second.
        dist.barrier()
    del source, bank
    gc.collect()
    torch.musa.ipc_collect()
    dist.barrier()
    if rank == 0:
        print('PASS: receiver-local peer weight view')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

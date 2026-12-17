from __future__ import annotations

import torch


def open_receiver_view(handle: torch.musa.ipc.MUSAIPCTensorHandle, destination: torch.device,
                       source_uuid: str) -> torch.musa.ipc.MUSAIPCTensor:
    """Read immutable peer weights on the current MUSA device on the same host.

    Use one fresh export per open and one mapping device per allocation in this
    process. Wait for producer readiness and retain the event and returned owner
    until the last consumer stream finishes.
    """
    try:
        handle_type = torch.musa.ipc.MUSAIPCTensorHandle
        owner_type = torch.musa.ipc.MUSAIPCTensor
        rebuild = torch.UntypedStorage._new_shared_musa
    except AttributeError as exc:
        raise RuntimeError('receiver-local IPC requires Torch-MUSA IPC storage support') from exc
    if not isinstance(handle, handle_type) or handle.requires_grad or handle.device_uuid != source_uuid:
        raise ValueError('expected an immutable view from the specified producer')
    if destination.type != 'musa' or destination.index != torch.musa.current_device():
        raise ValueError('destination must be the current MUSA device with an explicit index')
    if source_uuid == str(torch.musa.get_device_properties(destination).uuid):
        raise ValueError('expected a peer producer, not the destination device')

    shared = handle.shared_storage_info
    if len(shared) != 8 or shared[3] < 0 or not handle.size or len(handle.size) != len(handle.stride):
        raise ValueError('unsupported IPC storage descriptor')
    if min(handle.size) <= 0 or min(handle.stride) <= 0 or handle.storage_offset < 0:
        raise ValueError('expected a nonempty, positive-stride weight view')
    view = torch.empty(0, device=destination, dtype=handle.dtype)
    end = handle.storage_offset + 1 + sum((n - 1) * stride for n, stride in zip(handle.size, handle.stride))
    if end * view.element_size() > shared[2]:
        raise ValueError('weight view exceeds the exported storage')
    # open_tensor resolves the producer UUID, creating a context on the wrong GPU for receiver-side copies.
    storage = rebuild(destination.index, *shared[1:])
    return owner_type(view.set_(storage, handle.storage_offset, handle.size, handle.stride))

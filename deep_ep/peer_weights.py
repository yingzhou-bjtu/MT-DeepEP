"""Same-node IPC for reading immutable expert weights on the receiving MUSA device."""

import torch


def open_receiver_view(handle, destination: torch.device, source_uuid: str):
    """Open a peer's exported weight view on the current (destination) device.

    ``source_uuid`` identifies the producer agreed by the placement plan. Both
    ranks must be on the same host. Export a fresh handle for each successful
    open, including a second open by the same reader. Each export owns one
    shared-storage reference. In a receiving process, open all views of an
    allocation on one device; do not mix receiver- and producer-device mappings.

    Keep the source immutable and wait for its ready event before copying.
    Keep the imported ready event and returned owner alive until the last
    consumer stream has finished.
    Writing through the returned view is unsupported.
    """
    ipc = getattr(getattr(torch, 'musa', None), 'ipc', None)
    handle_type = getattr(ipc, 'MUSAIPCTensorHandle', None)
    owner_type = getattr(ipc, 'MUSAIPCTensor', None)
    rebuild = getattr(getattr(torch, 'UntypedStorage', None), '_new_shared_musa', None)
    if not isinstance(handle_type, type) or not callable(owner_type) or not callable(rebuild):
        raise RuntimeError('receiver-local IPC requires Torch-MUSA IPC storage support')
    if not isinstance(handle, handle_type) or handle.requires_grad or str(handle.device_uuid) != source_uuid:
        raise ValueError('expected an immutable view from the specified producer')
    if destination.type != 'musa' or destination.index != torch.musa.current_device():
        raise ValueError('destination must be the current MUSA device with an explicit index')
    if source_uuid == str(torch.musa.get_device_properties(destination).uuid):
        raise ValueError('expected a peer producer, not the destination device')

    shared = handle.shared_storage_info
    if len(shared) != 8 or not handle.size or len(handle.size) != len(handle.stride):
        raise ValueError('unsupported IPC storage descriptor')
    if min(handle.size) <= 0 or min(handle.stride) <= 0 or handle.storage_offset < 0:
        raise ValueError('expected a nonempty, positive-stride weight view')
    view = torch.empty(0, device=destination, dtype=handle.dtype)
    end = 1 + handle.storage_offset + sum((n - 1) * handle.stride[i] for i, n in enumerate(handle.size))
    if end * view.element_size() > shared[2]:
        raise ValueError('weight view exceeds the exported storage')
    # Use the same storage reconstruction as torch.musa.ipc.open_tensor. Its
    # event and cross-process reference count remain owned by the allocator.
    # Mapping on the receiver avoids creating a context on the producer GPU.
    storage = rebuild(destination.index, *shared[1:])
    return owner_type(view.set_(storage, handle.storage_offset, handle.size, handle.stride))

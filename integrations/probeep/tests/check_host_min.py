"""Real independent Python ranks in task container, before the expensive service."""

import tempfile
import datetime
import json
from pathlib import Path
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, world, folder):
    from probeep_runtime import host_min

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method="file://" + folder + "/store",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=25),
    )
    group = dist.group.WORLD
    for seq in range(64):
        n = (1, 7, 12 + world)[seq % 3]
        a = torch.arange(n, dtype=torch.int64) + (1 - rank) * seq
        a[0] = -(1 << 63) if rank == seq % world else (1 << 63) - 1
        ref = a.clone()
        dist.all_reduce(ref, op=dist.ReduceOp.MIN, group=group)
        w = host_min.submit(a, group)
        assert w.probeep_transport == "shm"
        w.wait()
        w.wait()
        assert torch.equal(a, ref)
    dist.barrier()
    dist.destroy_process_group()
    (Path(folder) / f"{rank}.ok").touch()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        mp.spawn(worker, args=(2, td), nprocs=2)
        assert len(list(Path(td).glob("*.ok"))) == 2
    print(
        json.dumps(
            dict(
                scope="spawned independent CPU Gloo control group; no GPU",
                world=2,
                identity_and_min_generations=64,
                wait_twice=True,
                probeep_transport="shm",
            )),
        flush=True,
    )

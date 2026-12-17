"""Physical pre-service check: independent CPU oracle and equal readback boundary."""

import json
import statistics
import time
import torch
import probeep_sglang_mimo_cpp as ext


def main():
    cfg = ext.get_planner_config()
    k = cfg["topk"]
    e = cfg["experts"]
    cap = cfg["max_tokens"]
    world = cfg["world"]
    scratch = torch.full((cap, k), -1, device="musa", dtype=torch.int64)
    planner = ext.CountsPlanner(scratch)

    def ref(x):
        valid = x[(x >= 0) & (x < e)].long()
        return torch.bincount(valid, minlength=e).int()

    gen = torch.Generator().manual_seed(418)
    frozen = []
    ncase = 0
    source = torch.randint(0, min(k, e), (cap, k), generator=gen)
    scratch.copy_(source)
    plen = planner.histogram(scratch)
    saved = plen.cpu()
    planner.plan_counts(plen.repeat(world, 1), 0)
    before = torch.empty_like(scratch)
    after = torch.empty_like(scratch)
    planner.route_cached(scratch, 0, before, True)
    for dt in [torch.int32, torch.int64]:
        for n in sorted(set([0, 1, min(cap, 271), min(cap, 513), min(cap, 1901), cap])):
            host = torch.randint(-2, e + 3, (n, k), dtype=dt, generator=gen)
            if n and dt == torch.int64:
                host.view(-1)[::3] = 1 << 32
            got = planner.live_counts(host.to("musa"))
            want = ref(host)
            torch.testing.assert_close(got.cpu(), want)
            frozen.append((got, want))
            ncase += 1
    for got, want in frozen:
        torch.testing.assert_close(got.cpu(), want)
    torch.testing.assert_close(plen.cpu(), saved)
    planner.route_cached(scratch, 0, after, True)
    torch.testing.assert_close(before.cpu(), after.cpu())
    rows = {}
    print("PARITY", ncase, "retained outputs, histogram and cached routes", flush=True)
    for n in [min(cap, 271), min(cap, 951), cap]:
        host = torch.randint(0, e, (n, k), dtype=torch.int32, generator=gen)
        ids = host.to("musa")
        want = ref(host)

        def old(ids=ids, n=n):
            scratch[:n].copy_(ids)
            scratch[n:].fill_(-1)
            return planner.histogram(scratch).cpu()

        def new(ids=ids):
            return planner.live_counts(ids).cpu()

        for fn in (old, new):
            torch.testing.assert_close(fn(), want)
        legs = []
        for order in [(old, new), (new, old)] * 3:
            dt = {}
            for fn in order:
                for _ in range(4):
                    fn()
                start = time.perf_counter_ns()
                for _ in range(40):
                    v = fn()
                dt[fn.__name__] = (time.perf_counter_ns() - start) / 40000
                torch.testing.assert_close(v, want)
            legs.append(dt)
        rows[n] = legs
    print(
        json.dumps({
            "geometry": cfg,
            "us_per_call_including_readback": rows
        }),
        flush=True,
    )
    for n in set(rows) - {cap}:
        diffs = [a["old"] - a["new"] for a in rows[n]]
        assert min(statistics.median(diffs[::2]), statistics.median(diffs[1::2])) > 0, (
            n,
            diffs,
        )
    print("LIVE_COUNTS_COMPONENT_PASS", flush=True)


if __name__ == "__main__":
    main()

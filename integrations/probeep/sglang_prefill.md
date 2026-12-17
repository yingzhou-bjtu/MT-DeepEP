# ProbeEP: cache-aware prefill batching

This optional patch targets the normal disaggregated prefill loop in the
SGLang 0.5.22 MUSA build for DeepSeek-V4.1-Flash. Apply it to the prefill
worker's SGLang source before startup, not to MT-DeepEP or the decode worker.
It needs no extra expert slots, planner build or custom launcher.

```sh
# From the MT-DeepEP checkout, with SGLANG_ROOT pointing at the SGLang checkout
patch="$PWD/integrations/probeep/sglang_prefill.patch"
git -C "$SGLANG_ROOT" apply --check "$patch"
git -C "$SGLANG_ROOT" apply "$patch"
```

Keep Radix caching enabled. Use the same native DeepEP normal and EPLB
settings on both sides of a comparison. The overlap loop is unchanged.
After a burst, a small queue headed by a familiar prefix can collect more
requests for up to 20 polls of 5 ms each. A flat first poll ends the wait.
Prefix digests are scheduling hints only. SGLang still validates KV reuse.

Warm up both workers and representative batch sizes. Replay concurrent
follow-ups with distinct suffixes, check answers and cached tokens with
`--enable-cache-report`, and compare HTTP TTFT separately for cold requests
and cache hits. `MT_BURST` reports the queue lengths before and after a
probe, not a cache hit. Sparse or cold requests may see extra latency.

To roll back, run `git -C "$SGLANG_ROOT" apply -R "$patch"` and restart prefill.

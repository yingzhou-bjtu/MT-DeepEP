# ProbeEP on MUSA

ProbeEP is an opt-in integration for SGLang normal prefill. It uses this repository's normal dispatch and combine with block-FP8 DeepGEMM. A current-layer routing histogram and a calibrated cost model decide whether to serve an expert at home, reuse a ready replica, or copy an immutable weight into a replica slot. The route can reference a new slot only after the copy is ready. Decode remains on the configured SGLang backend. Importing `deep_ep` does not enable ProbeEP.

## Build and launch

Start with a working MUSA SGLang installation, including Torch-MUSA, TorchADA, MATE/DeepGEMM, and the MUSA SGLang kernels. Install MT-DeepEP **from this checkout** using the [repository build instructions](../../README_CN.md). The normal runner adapter targets the MiMo-V2.5 MUSA SGLang implementation used for calibration. It verifies the installed runner before replacing its contiguous GEMM and post-permute methods. A runner mismatch is an unsupported SGLang revision: port and test those two hooks before use. This integration is not a plugin for arbitrary upstream SGLang versions.

Build the separate planner and shared-memory MIN library on each prefill node. Use the same Python interpreter as SGLang and the appropriate compiler, SDK and architecture for S5000. The default planner specializes for EP8, TopK8, 256 experts, 16 replica slots and up to 4096 tokens per rank. It does not replace `deep_ep_cpp`.

```bash
cd integrations/probeep
make -C native PYTHON=python3
PYTHONPATH="$PWD" python3 -c 'import torch_musa, probeep_sglang_mimo_cpp as p; print(p.get_planner_config())'
PYTHONPATH="$PWD" python3 tests/check_planner.py
```

For example, on one eight-GPU prefill node with a compatible MiMo checkpoint:

```bash
python3 launch.py --probeep --model-path "$MODEL_PATH" --trust-remote-code \
  --device musa --quantization fp8 --dtype bfloat16 --page-size 64 \
  --tp-size 8 --ep-size 8 --dp-size 2 --enable-dp-attention --moe-dense-tp-size 1 \
  --moe-a2a-backend deepep --deepep-mode normal --deepep-config "$PWD/profiles/deepep.json" \
  --moe-runner-backend deep_gemm --disable-shared-experts-fusion \
  --attention-backend fa3 --prefill-attention-backend fa3 \
  --chunked-prefill-size -1 --context-length 4096 --disable-overlap-schedule \
  --disaggregation-mode prefill --disaggregation-transfer-backend mooncake
```

Set the network interface, rendezvous, router and separate low-latency decode service according to your deployment. Use `--baseline` in place of `--probeep` to run with identical model arguments and no ProbeEP forward hook. The default uses model routes. For **synthetic correctness and performance tests only**, put `--test-skew 0` (balanced) or `--test-skew 100` (concentrated) immediately after the mode in **both** arms. This overrides expert selection and is inappropriate for evaluating model quality. The launcher does not start a benchmark control listener.

The EP8 default uses `profiles/s5000-ep8.json` with a four-use admission horizon. The FP8 bank exposes only home rows to the checkpoint loader. When its postprocessor changes the storage, bank preparation uses the ordinary post-load allocation. Unsupported inputs must not be forced through direct-prefix allocation.

For production, leave `--test-skew` unset. A `fake` dispatcher selected by the final SGLang configuration (including YAML) is rejected without that explicit test option. The planner capacity applies to the post-padding **batch rows per rank**, not to the length of an individual request. If a batch exceeds the compiled capacity on any EP rank, the group runs that layer on the native home experts without changing its logical routing.

### Optional EP8 resident placement

For the single-node 256-expert Top8 FP8 configuration above, set
`PROBEEP_EP8_RESIDENT_SPLIT=1` on all eight ranks before `--probeep`.
Use immutable weights and the normal fused routes. Do not combine this
policy with cross-node migration or a second prefetcher.
`PROBEEP_MUSA_REPLICA_SLOTS` selects 6, 8, 12 or 16 slots per rank.
`PROBEEP_NORMAL_ADMISSION_HORIZON` prices transfers in eligible batches.

The first sample may prefetch one unused bank. A second sample confirms
the predicted reduction in padded rank load and checks the sampled
receive peak. Until all ranks report completion, the layer runs at home.
Current Top8 routes still decide which groups can use a committed replica.
This mode does not support Top6 FP4 models.

## Multi-node prefill

For two eight-GPU nodes, build the planner with `NUM_NODES=2 DEEPEP_RANKS_PER_SERVER=8 make -C native` on each node. Set `DEEPEP_RANKS_PER_SERVER=8 PROBEEP_CROSS_SERVER_MIGRATION=1` on **all** prefill ranks. Launch with `--nnodes 2`, the correct `--node-rank` and `--dist-init-addr`, and TP/EP sizes matching the resulting world of 16. This selects the Python placement plan, derived destinations, direct peer transfer and the world-16 profile. `PROBEEP_NORMAL_ADMISSION_PROFILE` and `PROBEEP_NORMAL_HOT_GATE_TABLE` can override the calibration files. A run should establish rank agreement, actual weight bytes, ready publication, and consumption of the new placement. Merely starting both nodes is not a migration test.

## Validation

```bash
make -C native ../host_vote.so
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 python3 -m pytest -q probeep_runtime tests/test_launch_config.py
PYTHONPATH="$PWD" python3 tests/check_host_min.py
```

The CPU suite covers admission, rejection, reuse, bank aliases, and a loopback Gloo test which publishes payloads and checks resulting expert contributions. It does not exercise MUSA kernels or a physical inter-node link. For MUSA peer IPC, run `torchrun --standalone --nproc-per-node=2 tests/test_peer_weights.py` from the repository root. A serving acceptance run must also exercise real requests, validate first tokens and observe committed replica use.

For a business replay, keep the decode process, sampling settings, input IDs and request schedule fixed. Compare a stock DeepEP prefill service against `--probeep`, both using the model's own router. `--baseline` is an adapter comparison, not a pristine stock service. Verify home execution, the first transfer and subsequent consumption of the resident replica separately; a successful HTTP response or zero copied bytes alone does not prove reuse.

For the two-node FP8 publication check, launch `tests/check_publish_bank.py` with `torchrun` on eight ranks per node from this directory. Pass `--publish-bank-env --candidate-root "$PWD" --output <new-output-prefix>` to check the copied weights and scales. Use `--publish-drain-env` instead to check that publication completes before the next collective while unrelated device work remains queued. This fixture supplies the placement plan; it does not measure admission or serving latency.

`normal_runner.py.in` contains two adapted SGLang runner functions for installation in the original module namespace; see [the SGLang license](LICENSE-SGLang). The runtime build requires no serialized model weights, deployment archives or precompiled ProbeEP objects from this repository.

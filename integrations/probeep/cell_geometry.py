"""Independent single-node MiMo C8/DP2 acceptance, used by client and reader."""
import ast
from pathlib import Path

DP = 2
C = 8
EP = TP = 8
PER_DP = C // DP
COHORTS = [[*range(dp, C, DP)] for dp in range(DP)]
CELL = "single_node_EP8_TP8_DP2_C8_effective_attention_TP4"
TRACES = {
    192: "e955114ddf17478329adc8a124b38b58f710afe7ee6d5581832fdc41e82498e3",
    48: "03b8b3fd3e9090ab9458694fb6ec23e2dbb900b703f3ca35e5e6e0f3c01e39e5"
}
BALANCED = [1084, 1083, 1078, 1080, 1082, 1083, 1081, 1077]
LENGTHS = {192: BALANCED + [3804] * 8, 48: BALANCED + [906] * 8}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def topology(tp, ep, dp, cp, dp_attention):
    require(
        all(type(n) is int for n in (tp, ep, dp, cp)) and (tp, ep, dp, cp) == (TP, EP, DP, 1) and dp_attention is True
        and tp % (dp * cp) == 0 and tp // (dp * cp) == 4, "MiMo requires EP8/TP8, DP2/CP1 and effective attention TP4")


def launch_geometry(argv):

    def value(flag):
        require(argv.count(flag) == 1, "missing/duplicate geometry flag " + flag)
        return int(argv[argv.index(flag) + 1])

    topology(value("--tp-size"), value("--ep-size"), value("--dp-size"), value("--attention-context-parallel-size"), "--enable-dp-attention"
             in argv)
    require(value("--nnodes") == 1 and value("--node-rank") == 0, "single physical node required")


def grid_geometry(grid):
    require(
        grid["concurrency"] == C and grid["dp_size"] == DP and grid["output_tokens"] == 1 and grid["batch_protocol"] == "colocated"
        and len(grid["cases"]) == 2 and {e["record_count"]: e["trace_sha256"]
                                         for e in grid["cases"]} == TRACES
        and {e["record_count"]: e["prompt_tokens"]
             for e in grid["cases"]} == LENGTHS, "different R57 prompt bytes, tokenized lengths or C8/DP2 scheduling protocol")


def timed_work(sample, expected_lengths):
    rows = sample["prefill_work_receipt"]["requests"]
    require([r["request_index"] for r in rows] == list(range(C)), "incomplete timed request order")
    for dp, indices in enumerate(COHORTS):
        expected = [rows[i]["signature"] for i in indices]
        for position, s in enumerate(expected):
            require(
                s["requested_dp_rank"] == s["observed_dp_rank"] == dp and s["cached_tokens"] == 0
                and s["prompt_tokens"] == expected_lengths[indices[position]] and s["cohort_arrival_position"] == position
                and s["batch_protocol"] == "colocated" and s["batch_protocol_status"] == "PASS"
                and s["cohort_uncached_tokens"] == sum(expected_lengths[i]
                                                       for i in indices), "timed DP2 work or per-DP denominator differs")
            require(
                s["cohort_members"] == [{
                    k: v[k]
                    for k in ("input_payload_sha256", "server_prompt_token_ids_sha256", "prompt_tokens", "cached_tokens", "extra_key")
                } for v in expected], "incomplete timed DP2 cohort members")


def blocker_sources(package):
    """Inspect the staged serving code before launch; actual execution still needs HTTP + worker receipts."""
    base = Path(package) / "srt/managers"

    def methods(fname):
        tree = ast.parse((base / fname).read_text())
        return tree

    tokenizer = methods("tokenizer_manager.py")
    guarded = [
        w for w in ast.walk(tokenizer)
        if isinstance(w, ast.With) and any("input_blocker_guard_region" in ast.unparse(i.context_expr)
                                           and "SGLANG_ENABLE_COLOCATED_BATCH_GEN" in ast.unparse(i.context_expr) for i in w.items)
    ]
    require(
        any(
            any(
                isinstance(n, ast.For) and ast.unparse(n.iter) == "range(batch_size)" and "_send_one_request(" in ast.unparse(n)
                for n in ast.walk(w)) for w in guarded), "cannot prove tokenizer enqueues every batched request under the input blocker")
    blocker = methods("scheduler_input_blocker.py")
    methods_by_name = {f.name: ast.unparse(f) for f in ast.walk(blocker) if isinstance(f, ast.FunctionDef)}
    require(
        "self._pending_reqs.append(recv_req)" in methods_by_name.get("_handle_recv_req", "")
        and "[*self._pending_reqs]" in methods_by_name.get("_handle_arrive_unblock_barrier", ""),
        "cannot prove scheduler releases the full pending cohort")
    dp = methods("data_parallel_controller.py")
    require(any(isinstance(t, ast.Tuple) and ast.unparse(t) == "(BlockReqInput, self.send_to_all_workers)" for t in ast.walk(dp)),
            "cannot prove BLOCK/UNBLOCK reaches every DP")

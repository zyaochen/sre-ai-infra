#!/usr/bin/env python3
"""Reproducible arithmetic & discrete-event simulation for AI-16.

Covers:
1. Semantic cache unit economics: net cost savings vs false-positive remediation cost
   across similarity thresholds, error-severity regimes, and two-tier verification.
2. Structured outputs (constrained decoding) overhead: cold schema compilation vs
   warm per-token mask latency across Outlines/XGrammar/llguidance, plus cgroup CFS
   CPU-starvation oversubscription model (calibrated to vLLM Issue #49460 mechanism).
3. Long-context KV Cache memory (linear) vs naive O(L^2) attention matrix & FlashAttention
   O(L) tiling, plus Prefill FLOPs decomposition into linear projection vs O(L^2) causal
   attention on Llama 3.1 70B BF16 / 4xH100 SXM (aligned with AI-09 constants).
4. Discrete-event simulation of 1% 128K long-context requests mixed with 99% 4K short
   requests across 5 replicas (20x H100 SXM): Shared Unchunked vs Shared Chunked Prefill
   vs Isolated Short/Long Pools (3 Short + 2 Long, identical GPU count).

Standard library only. All numbers cited in AI-16 prose and figures come from this script.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Hardware & Model Constants — aligned strictly with AI-09 (calc/09.py):
# - Llama 3.1 70B Instruct config.json (Hugging Face NousResearch mirror)
# - NVIDIA H100 SXM Tensor Core GPU specs (nvidia.com/en-us/data-center/h100/)
# ---------------------------------------------------------------------------
LLAMA70B = {
    "layers": 80,
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_kv_heads": 8,
    "intermediate_size": 28672,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
}

H100_SXM = {
    "hbm_gib": 80.0,            # Nominal 80 GB HBM3 per GPU (80.0 GiB budget base, same as AI-09)
    "bf16_dense_tflops": 989.0, # 1,979 TFLOPS 2:4 sparse -> 989 TFLOPS dense BF16
    "hbm_bw_tb_s": 3.35,        # 3.35 TB/s HBM3 bandwidth
    "nvlink_gb_s": 900.0,       # 4th-gen NVLink 900 GB/s bidirectional
}


def llama70b_constants() -> dict:
    """Exact Llama 3.1 70B parameter count, BF16 weights, per-token KV, and TP=4/8 pools."""
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    n_q = LLAMA70B["num_attention_heads"]
    n_kv = LLAMA70B["num_kv_heads"]
    ffn = LLAMA70B["intermediate_size"]
    V = LLAMA70B["vocab_size"]
    d_h = H // n_q  # 128

    embed_lm = 2 * V * H
    per_layer = (
        H * H
        + 2 * H * (n_kv * d_h)
        + H * H
        + 3 * H * ffn
        + 2 * H
    )
    total_params = embed_lm + L * per_layer + H  # 70,553,706,496
    weights_gib = total_params * 2 / (1024 ** 3)  # 131.4165 GiB
    kv_bytes_bf16 = 2 * L * n_kv * d_h * 2        # 327,680 B = 320 KiB/tok
    kv_kib_bf16 = kv_bytes_bf16 / 1024.0          # 320.0 KiB
    kv_kib_fp8 = kv_kib_bf16 / 2.0                # 160.0 KiB

    util = 0.90
    runtime_reserve = 4.00  # GiB/GPU (matches AI-09)
    usable_per_gpu = H100_SXM["hbm_gib"] * util  # 72.0 GiB

    tp4_kv_gib = 4 * (usable_per_gpu - weights_gib / 4.0 - runtime_reserve)
    tp4_kv_tokens_bf16 = int((tp4_kv_gib * (1024 ** 3)) // kv_bytes_bf16)
    tp8_kv_gib = 8 * (usable_per_gpu - weights_gib / 8.0 - runtime_reserve)
    tp8_kv_tokens_bf16 = int((tp8_kv_gib * (1024 ** 3)) // kv_bytes_bf16)

    # Effective 4xH100 roofline (same as AI-09: 50% MFU, 70% HBM BW, 2.0 ms step overhead)
    eff_tflops_tp4 = 4 * H100_SXM["bf16_dense_tflops"] * 0.50  # 1,978.0 TFLOPS
    eff_bw_tb_s_tp4 = 4 * H100_SXM["hbm_bw_tb_s"] * 0.70       # 9.38 TB/s

    return {
        "total_params": total_params,
        "weights_gib": weights_gib,
        "kv_bytes_bf16": kv_bytes_bf16,
        "kv_kib_bf16": kv_kib_bf16,
        "kv_kib_fp8": kv_kib_fp8,
        "tp4_kv_gib": tp4_kv_gib,
        "tp4_kv_tokens_bf16": tp4_kv_tokens_bf16,
        "tp8_kv_gib": tp8_kv_gib,
        "tp8_kv_tokens_bf16": tp8_kv_tokens_bf16,
        "eff_tflops_tp4": eff_tflops_tp4,
        "eff_bw_tb_s_tp4": eff_bw_tb_s_tp4,
    }


# ---------------------------------------------------------------------------
# 1. Semantic Cache Unit Economics & False-Positive Break-Even Analysis
# ---------------------------------------------------------------------------
def semantic_cache_economics() -> dict:
    """Compute net cost savings and false-positive break-even points for semantic caching.

    Formula:
      E[C_cache] = C_lookup + (1 - h) * C_llm + h * p_fp * C_err
      NetSavings = (C_llm - E[C_cache]) / C_llm
                 = h * (1 - p_fp * (C_err / C_llm)) - C_lookup / C_llm
      Break-even p_fp* = (1 - C_lookup / (h * C_llm)) / (C_err / C_llm)

    Illustrative baseline:
      C_llm    = $0.0080 / req (e.g., 2,000 in @ $1.00/1M + 600 out @ $10.00/1M)
      C_lookup = $0.00016 / req (embedding + HNSW vector search, 2.0% of C_llm)
    Three error-severity regimes:
      - Auto-retry FAQ:   C_err = 3x C_llm   ($0.024 / false hit)
      - Support ticket:   C_err = 50x C_llm  ($0.400 / false hit)
      - Regulated/billing:C_err = 500x C_llm ($4.000 / false hit)
    """
    c_llm = 0.0080
    c_lookup = 0.00016  # 2.0% of C_llm
    regimes = [
        ("低风险自动重算 (3×)", 3.0),
        ("工单/人工复核 (50×)", 50.0),
        ("交易/合规赔付 (500×)", 500.0),
    ]

    # Illustrative threshold operating curve (cosine similarity tau -> hit_rate h, cond FPR p_fp)
    # Reflects empirical tradeoff discussed in GPTCache, Redis LangCache, MeanCache literature.
    curve = [
        # (tau, hit_rate, fpr_cond)
        (0.98, 0.08, 0.0005),
        (0.95, 0.16, 0.0030),
        (0.92, 0.24, 0.0080),
        (0.88, 0.33, 0.0220),
        (0.85, 0.40, 0.0450),
        (0.80, 0.50, 0.1100),
    ]

    rows = []
    for tau, h, p_fp in curve:
        row = {"tau": tau, "h": h, "p_fp": p_fp, "savings_pct": {}}
        for label, mult in regimes:
            e_cost = c_lookup + (1.0 - h) * c_llm + h * p_fp * (mult * c_llm)
            sav_pct = (c_llm - e_cost) / c_llm * 100.0
            row["savings_pct"][label] = sav_pct
        rows.append(row)

    # Break-even FPR at h = 0.30 across severity multipliers
    h_ref = 0.30
    breakeven = []
    for label, mult in regimes:
        p_star = (1.0 - c_lookup / (h_ref * c_llm)) / mult
        breakeven.append({
            "regime": label,
            "mult": mult,
            "c_err_usd": mult * c_llm,
            "breakeven_fpr_pct": p_star * 100.0,
        })

    # Two-tier defense: Exact-match (8% hit, 0% FP) + Semantic at tau=0.85 (additional 32% hit)
    # + Small-model verifier on semantic hits (cost = 5% of C_llm, cuts FP by 10x: 4.5% -> 0.45%)
    h_exact = 0.08
    h_sem = 0.32
    c_verify = 0.05 * c_llm  # $0.0004/verify
    p_fp_raw = 0.045
    p_fp_verified = 0.0045
    # Verifier rejects ~90% of false positives (and 5% of true hits -> net semantic accept rate)
    # Simplified transparent accounting:
    # semantic candidates = 0.32; verifier catches 90% of FP (0.32*0.045*0.9=0.01296 sent to LLM),
    # remaining FP = 0.32*0.0045 = 0.00144; true hits accepted = 0.32*(1-0.045)*0.95 = 0.29032;
    # false rejects (0.32*(1-0.045)*0.05 = 0.01528) fall back to LLM.
    sem_true_acc = h_sem * (1.0 - p_fp_raw) * 0.95
    sem_fp_rem = h_sem * p_fp_verified
    llm_fallback = 1.0 - h_exact - sem_true_acc - sem_fp_rem
    two_tier = {}
    for label, mult in regimes:
        e_cost = (
            c_lookup * (1.0 - h_exact)
            + h_sem * c_verify
            + llm_fallback * c_llm
            + sem_fp_rem * (mult * c_llm)
        )
        two_tier[label] = (c_llm - e_cost) / c_llm * 100.0

    # Latency comparison: exact hit ~2 ms, semantic hit ~18 ms (12 ms embed + 6 ms HNSW),
    # verified semantic hit ~68 ms (+50 ms small judge), LLM miss ~1,200 ms TTFT / 4,500 ms E2E.
    return {
        "c_llm": c_llm,
        "c_lookup": c_lookup,
        "rows": rows,
        "breakeven_h30": breakeven,
        "two_tier": {
            "h_exact": h_exact,
            "h_sem_cand": h_sem,
            "effective_hit": h_exact + sem_true_acc + sem_fp_rem,
            "effective_fp_total": sem_fp_rem,
            "savings_pct": two_tier,
        },
    }


# ---------------------------------------------------------------------------
# 2. Structured Outputs Overhead & Cgroup CFS CPU Starvation Model
# ---------------------------------------------------------------------------
def structured_output_overhead() -> dict:
    """Compare constrained decoding backends and model cgroup CFS CPU starvation.

    Backend timings grounded in primary literature / docs:
      - Outlines (regex FSM build over 128K vocab): high cold compile (~1,200 ms), low warm mask (~0.25 ms/tok).
      - XGrammar (CFG persistent stack + adaptive mask cache, arXiv:2411.15100): medium cold compile
        (~80 ms simple / ~650 ms complex nested schema), ~0.04 ms/tok warm mask (overlapped with GPU).
      - llguidance (Earley + toktrie dynamic mask, github.com/guidance-ai/llguidance): ~3 ms startup,
        ~0.05 ms/tok (50 us) single-core CPU mask computation on 128K vocab.

    Cgroup CFS model calibrated to vLLM Issue #49460 (2026-07-22):
      - Host: 172 logical CPUs; container cgroup v2 cpu.max = 6 cores.
      - Uncapped StructuredOutputManager pool: max_workers = (172 + 1) // 2 = 86 workers;
        each XGrammar GrammarCompiler also spawns up to 8 internal threads.
      - Bounded pool (PR #49461 + operator cap): max_workers = 2 (or min(quota, 8)).
    """
    backends = [
        # (name, cold_simple_ms, cold_complex_ms, mask_ms_per_tok)
        ("Outlines (FSM 预编译)", 450.0, 1800.0, 0.25),
        ("XGrammar (自适应掩码缓存)", 80.0, 650.0, 0.04),
        ("llguidance (动态 Earley+Trie)", 3.0, 12.0, 0.05),
    ]

    scenarios = [
        # (label, schema_cache_hit, complex_mode, out_tokens)
        ("固定模板 (99% 命中, 256 tok)", 0.99, False, 256),
        ("多租户中复杂 (50% 命中, 256 tok)", 0.50, True, 256),
        ("动态一次性 Schema (0% 命中, 128 tok)", 0.00, True, 128),
    ]

    matrix = []
    for s_label, hit, is_complex, out_tok in scenarios:
        for b_name, cold_s, cold_c, mask_ms in backends:
            cold_ms = cold_c if is_complex else cold_s
            exp_ttft_add = (1.0 - hit) * cold_ms
            total_mask_ms = out_tok * mask_ms
            # Effective decode CPU overhead over 30 ms base ITL
            itl_pct = (mask_ms / 30.0) * 100.0
            matrix.append({
                "scenario": s_label,
                "backend": b_name,
                "cold_ms": cold_ms,
                "exp_ttft_add_ms": exp_ttft_add,
                "mask_ms_per_tok": mask_ms,
                "total_mask_ms": total_mask_ms,
                "itl_pct_of_30ms": itl_pct,
            })

    # Cgroup CFS contention calculation (illustrative CPU-share model matching Issue #49460 mechanism)
    host_cpus = 172
    cgroup_quota_cores = 6.0
    uncapped_workers = max(1, (host_cpus + 1) // 2)  # 86
    pr49461_auto_workers = max(1, min(host_cpus // 2, int(cgroup_quota_cores), 8))  # 6
    isolated_workers = 2  # Operator cap leaving 4 cores headroom for EngineCore + API

    base_decode_itl_ms = 8.0   # Matches Issue #49460 healthy baseline (7-9 ms)
    engine_cpu_need_cores = 1.5  # EngineCore scheduler + RPC + tokenizer

    cfs_cases = []
    for label, active_compiles, threads_per_compile, pool_cap in [
        ("无突发稳态 (0 编译)", 0, 8, uncapped_workers),
        ("未限池突发 16 并发 (86 worker)", 16, 8, uncapped_workers),
        ("仅按配额封顶 (6 worker × 8 线程)", 16, 8, pr49461_auto_workers),
        ("双层隔离 (2 worker × 2 线程)", 16, 2, isolated_workers),
    ]:
        running_compiles = min(active_compiles, pool_cap)
        compile_threads = running_compiles * threads_per_compile
        total_runnable = engine_cpu_need_cores + compile_threads
        oversub = total_runnable / cgroup_quota_cores
        # When oversub > 1, CFS bandwidth throttling stalls runnable threads proportionally
        effective_engine_cores = (
            engine_cpu_need_cores
            if oversub <= 1.0
            else cgroup_quota_cores * (engine_cpu_need_cores / total_runnable)
        )
        slowdown = engine_cpu_need_cores / effective_engine_cores
        # EngineCore dispatch CPU fraction ~40% of 8ms step becomes CFS-throttled across 100ms periods
        # Illustrative modeled mean ITL under CFS period starvation
        est_itl_ms = base_decode_itl_ms if oversub <= 1.0 else base_decode_itl_ms * (0.3 + 0.7 * slowdown)
        cfs_cases.append({
            "label": label,
            "pool_cap": pool_cap,
            "running_compiles": running_compiles,
            "compile_threads": compile_threads,
            "total_runnable": total_runnable,
            "oversub": oversub,
            "slowdown": slowdown,
            "est_itl_ms": est_itl_ms,
        })

    return {
        "matrix": matrix,
        "host_cpus": host_cpus,
        "cgroup_quota_cores": cgroup_quota_cores,
        "uncapped_workers": uncapped_workers,
        "pr49461_auto_workers": pr49461_auto_workers,
        "cfs_cases": cfs_cases,
    }


# ---------------------------------------------------------------------------
# 3. Long-Context Memory (Linear vs Naive O(L^2)) & Prefill FLOPs Scaling
# ---------------------------------------------------------------------------
def long_context_memory_and_flops() -> dict:
    """Compute exact KV memory, naive O(L^2) attention matrix, and Prefill FLOPs decomposition.

    Model: Llama 3.1 70B BF16 on 4xH100 SXM (TP=4) & 8xH100 SXM (TP=8).
    Formulas:
      KV_mem(L)          = L * 320 KiB (BF16) | L * 160 KiB (FP8)
      Naive_attn_1layer  = n_q * L^2 * 2 B (FP16/BF16 score matrix for 1 layer, B=1)
      FLOPs_linear(L)    = 2 * N * L
      FLOPs_attn_causal  = 2 * L_layers * H * L^2   (0.5 factor for causal mask: 4*L_layers*H*L^2 * 0.5)
      Crossover L_cross  = N / (L_layers * H) = 70,553,706,496 / (80 * 8192) = 107,656 tokens (~105.1K)
    """
    c = llama70b_constants()
    N = c["total_params"]
    L_layers = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    n_q = LLAMA70B["num_attention_heads"]
    kv_b = c["kv_bytes_bf16"]
    tp4_kv_gib = c["tp4_kv_gib"]
    tp8_kv_gib = c["tp8_kv_gib"]
    eff_tflops = c["eff_tflops_tp4"]  # 1,978.0 TFLOPS

    l_cross = N / (L_layers * H)  # 107,656.4 tokens

    lengths = [4096, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]
    rows = []
    base_total_tflop = None
    for seq in lengths:
        kv_bf16_gib = (seq * kv_b) / (1024 ** 3)
        kv_fp8_gib = kv_bf16_gib / 2.0
        naive_attn_gib = (n_q * seq * seq * 2) / (1024 ** 3)  # 1 layer only!
        lin_tflop = (2.0 * N * seq) / 1e12
        attn_tflop = (2.0 * L_layers * H * seq * seq) / 1e12
        tot_tflop = lin_tflop + attn_tflop
        if base_total_tflop is None:
            base_total_tflop = tot_tflop
        attn_share_pct = (attn_tflop / tot_tflop) * 100.0
        flops_vs_4k = tot_tflop / base_total_tflop

        # Prefill compute time on 4xH100 (at 50% MFU = 1,978 TFLOPS)
        prefill_s_tp4 = tot_tflop / eff_tflops
        # Share of 4xH100 KV pool (140.58 GiB) and max concurrent requests
        tp4_pool_pct = (kv_bf16_gib / tp4_kv_gib) * 100.0
        tp4_max_conc = int(tp4_kv_gib // kv_bf16_gib)
        tp8_max_conc = int(tp8_kv_gib // kv_bf16_gib)

        rows.append({
            "seq": seq,
            "label": f"{seq // 1024}K" if seq < 1048576 else "1M",
            "kv_bf16_gib": kv_bf16_gib,
            "kv_fp8_gib": kv_fp8_gib,
            "naive_attn_1layer_gib": naive_attn_gib,
            "lin_tflop": lin_tflop,
            "attn_tflop": attn_tflop,
            "tot_tflop": tot_tflop,
            "attn_share_pct": attn_share_pct,
            "flops_vs_4k": flops_vs_4k,
            "prefill_s_tp4": prefill_s_tp4,
            "tp4_pool_pct": tp4_pool_pct,
            "tp4_max_conc": tp4_max_conc,
            "tp8_max_conc": tp8_max_conc,
        })

    # Compute share of 1% 128K vs 99% 4K requests (including 512 decode tokens)
    r4k = rows[0]
    r128k = rows[4]
    # Decode FLOPs for 512 tokens: 512 * (2*N + 4*L_layers*H*S_avg)
    dec_4k_tflop = 512 * (2 * N + 4 * L_layers * H * (4096 + 256)) / 1e12
    dec_128k_tflop = 512 * (2 * N + 4 * L_layers * H * (131072 + 256)) / 1e12
    tot_4k_tflop = r4k["tot_tflop"] + dec_4k_tflop
    tot_128k_tflop = r128k["tot_tflop"] + dec_128k_tflop
    long_1pct_compute_share = (0.01 * tot_128k_tflop) / (0.99 * tot_4k_tflop + 0.01 * tot_128k_tflop) * 100.0
    long_1pct_kv_share = (0.01 * 131072) / (0.99 * 4096 + 0.01 * 131072) * 100.0

    return {
        "constants": c,
        "l_cross_tokens": l_cross,
        "rows": rows,
        "tot_4k_tflop": tot_4k_tflop,
        "tot_128k_tflop": tot_128k_tflop,
        "long_1pct_compute_share": long_1pct_compute_share,
        "long_1pct_kv_share": long_1pct_kv_share,
    }


# ---------------------------------------------------------------------------
# 4. Discrete-Event Simulation: 1% 128K Long Requests in Mixed vs Isolated Pools
# ---------------------------------------------------------------------------
@dataclass
class SimReq:
    req_id: int
    arrival_t: float
    prompt_len: int
    output_len: int
    is_long: bool
    prefill_done: int = 0
    gen_done: int = 0
    first_token_t: float = -1.0
    finish_t: float = -1.0
    itls_ms: list = field(default_factory=list)
    last_token_t: float = -1.0


def step_duration_s(
    prefill_chunks: list[tuple[int, int]],
    decode_ctxs: list[int],
    c: dict,
) -> float:
    """Estimate single-iteration latency (seconds) on 4xH100 SXM (Llama 3.1 70B BF16).

    prefill_chunks: list of (chunk_len, kv_pos_end) for prefill tokens processed this step.
      Causal attention FLOPs for a chunk of size c ending at position S_end:
      2 * L_layers * H * (c * (S_end - c) + c * c / 2) = 2 * L_layers * H * c * (S_end - c/2)
      wait: full causal attention over previous (S_end - c) keys is 4*L*H*c*(S_end-c),
      plus intra-chunk causal is 2*L*H*c^2 -> total = 2*L*H*c*(2*S_end - c).
      Let's double check: when c = S_end (full prefill), 2*L*H*S*(2S - S) = 2*L*H*S^2. Exact!
    decode_ctxs: list of current context lengths for active decode requests.
    """
    N = c["total_params"]
    L_layers = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    kv_b = c["kv_bytes_bf16"]
    eff_tflops = c["eff_tflops_tp4"] * 1e12  # FLOP/s
    eff_bw = c["eff_bw_tb_s_tp4"] * 1e12     # B/s

    tot_pf_tok = sum(ch for ch, _ in prefill_chunks)
    n_dec = len(decode_ctxs)
    tot_tok = tot_pf_tok + n_dec

    # FLOPs
    lin_flops = 2.0 * N * tot_tok
    pf_attn_flops = sum(
        2.0 * L_layers * H * ch * (2.0 * s_end - ch)
        for ch, s_end in prefill_chunks
    )
    dec_attn_flops = sum(4.0 * L_layers * H * ctx for ctx in decode_ctxs)
    tot_flops = lin_flops + pf_attn_flops + dec_attn_flops

    # HBM bytes: read weights once + read/write KV for active chunks & decodes
    pf_kv_bytes = sum(s_end * kv_b for _, s_end in prefill_chunks)
    dec_kv_bytes = sum(ctx * kv_b for ctx in decode_ctxs)
    tot_bytes = 2.0 * N + pf_kv_bytes + dec_kv_bytes

    t_compute = tot_flops / eff_tflops
    t_mem = tot_bytes / eff_bw
    t_overhead = 0.002  # 2.0 ms fixed TP=4 AllReduce & kernel launch (matches AI-09)
    return max(t_compute, t_mem) + t_overhead


def simulate_replica(
    reqs: list[SimReq],
    c: dict,
    chunk_budget: int,
    kv_pool_tokens: int,
    sim_end: float,
    warmup: float,
    long_prefill_cap: int = 0,
) -> list[SimReq]:
    """Run iterative continuous-batching replica simulation with optional chunked/partial prefill.

    If long_prefill_cap > 0, each long prompt (prompt_len > 8192) is capped at
    long_prefill_cap tokens per step so short prompts behind it can interleave
    in the same step (analogous to vLLM --long-prefill-token-threshold +
    --max-num-partial-prefills).
    """
    arrivals = [
        SimReq(r.req_id, r.arrival_t, r.prompt_len, r.output_len, r.is_long)
        for r in sorted(reqs, key=lambda x: x.arrival_t)
    ]
    idx = 0
    n = len(arrivals)
    waiting: list[SimReq] = []
    running: list[SimReq] = []
    completed: list[SimReq] = []
    t = 0.0

    def used_kv() -> int:
        return sum(max(r.prompt_len, r.prefill_done) + r.gen_done for r in running)

    while t < sim_end:
        while idx < n and arrivals[idx].arrival_t <= t:
            waiting.append(arrivals[idx])
            idx += 1

        while waiting:
            cand = waiting[0]
            if used_kv() + cand.prompt_len + 64 <= kv_pool_tokens and len(running) < 128:
                running.append(waiting.pop(0))
            else:
                break

        if not running:
            if idx < n and arrivals[idx].arrival_t < sim_end:
                t = arrivals[idx].arrival_t
                continue
            break

        decode_reqs = [r for r in running if r.prefill_done >= r.prompt_len]
        prefill_reqs = [r for r in running if r.prefill_done < r.prompt_len]

        budget_left = max(0, chunk_budget - len(decode_reqs))
        pf_chunks: list[tuple[int, int]] = []
        pf_assigned: list[tuple[SimReq, int]] = []

        for r in prefill_reqs:
            rem = r.prompt_len - r.prefill_done
            if chunk_budget >= 200000:
                pf_chunks.append((rem, r.prompt_len))
                pf_assigned.append((r, rem))
                decode_reqs = []
                break
            if budget_left <= 0:
                break
            cap = long_prefill_cap if (long_prefill_cap > 0 and r.is_long) else budget_left
            take = min(rem, budget_left, cap)
            if take <= 0:
                continue
            pf_chunks.append((take, r.prefill_done + take))
            pf_assigned.append((r, take))
            budget_left -= take

        dec_ctxs = [r.prompt_len + r.gen_done for r in decode_reqs]
        dt = step_duration_s(pf_chunks, dec_ctxs, c)
        t += dt

        for r, take in pf_assigned:
            r.prefill_done += take
            if r.prefill_done >= r.prompt_len:
                r.gen_done += 1
                r.first_token_t = t
                r.last_token_t = t

        for r in decode_reqs:
            r.gen_done += 1
            if r.last_token_t > 0:
                r.itls_ms.append((t - r.last_token_t) * 1000.0)
            r.last_token_t = t

        still_running = []
        for r in running:
            if r.gen_done >= r.output_len:
                r.finish_t = t
                if r.arrival_t >= warmup:
                    completed.append(r)
            else:
                still_running.append(r)
        running = still_running

    return completed


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f = int(math.floor(k))
    c_i = min(f + 1, len(s) - 1)
    return s[f] + (s[c_i] - s[f]) * (k - f)


def long_context_hol_blocking_sim() -> dict:
    """Compare 5-replica (20xH100) Shared vs Isolated pools under 99% 4K + 1% 128K traffic.

    Cluster: 5 replicas of 4xH100 SXM (Llama 3.1 70B BF16, 460,663 KV tokens/replica).
    Workload: Poisson arrival lambda = 5.5 req/s over 660 s (60 s warmup + 600 s steady window):
      - 99% Short: prompt U[2048, 4096] (mean 3,072), output U[150, 350] (mean 250)
      -  1% Long : prompt = 131,072 (128K),           output U[200, 400] (mean 300)
    Four deployments (all use exact same 5 replicas / 20x H100 GPUs):
      1. Shared Pool, Unchunked Prefill (5 shared replicas)
      2. Shared Pool, Chunked Prefill FIFO (5 shared replicas, budget=1024)
      3. Shared Pool, Chunked + Interleaved Partial Prefill (5 shared, budget=2048, long_cap=512)
      4. Isolated Pool (3 Short replicas budget=1024 + 2 Long replicas budget=8192)
    """
    c = llama70b_constants()
    kv_pool = c["tp4_kv_tokens_bf16"]  # 460,663
    rng = random.Random(20261204)

    lam = 5.5  # req/s total across 5 replicas
    warmup = 60.0
    sim_end = 660.0

    trace: list[SimReq] = []
    t = 0.0
    rid = 0
    while True:
        t += rng.expovariate(lam)
        if t >= sim_end:
            break
        rid += 1
        is_long = rng.random() < 0.01
        if is_long:
            p_len = 131072
            o_len = rng.randint(200, 400)
        else:
            p_len = rng.randint(2048, 4096)
            o_len = rng.randint(150, 350)
        trace.append(SimReq(rid, t, p_len, o_len, is_long))

    def summarize(label: str, done: list[SimReq]) -> dict:
        shorts = [r for r in done if not r.is_long]
        longs = [r for r in done if r.is_long]
        s_ttft = [(r.first_token_t - r.arrival_t) * 1000.0 for r in shorts]
        l_ttft = [(r.first_token_t - r.arrival_t) * 1000.0 for r in longs]
        s_itls = [x for r in shorts for x in r.itls_ms]
        slo_ok = sum(1 for x in s_ttft if x <= 1000.0)
        slo_pct = (slo_ok / len(s_ttft) * 100.0) if s_ttft else 0.0
        return {
            "label": label,
            "short_n": len(shorts),
            "long_n": len(longs),
            "short_ttft_p50_ms": percentile(s_ttft, 50),
            "short_ttft_p95_ms": percentile(s_ttft, 95),
            "short_ttft_p99_ms": percentile(s_ttft, 99),
            "short_itl_p99_ms": percentile(s_itls, 99),
            "short_slo_1s_pct": slo_pct,
            "long_ttft_p50_s": percentile(l_ttft, 50) / 1000.0,
            "long_ttft_p95_s": percentile(l_ttft, 95) / 1000.0,
        }

    buckets_shared = [[] for _ in range(5)]
    for i, r in enumerate(trace):
        buckets_shared[i % 5].append(r)

    done_unchunked = []
    for b in buckets_shared:
        done_unchunked.extend(simulate_replica(b, c, 300000, kv_pool, sim_end, warmup))

    done_chunked = []
    for b in buckets_shared:
        done_chunked.extend(simulate_replica(b, c, 1024, kv_pool, sim_end, warmup))

    done_interleaved = []
    for b in buckets_shared:
        done_interleaved.extend(simulate_replica(b, c, 2048, kv_pool, sim_end, warmup, long_prefill_cap=512))

    short_buckets = [[] for _ in range(3)]
    long_buckets = [[] for _ in range(2)]
    si = li = 0
    for r in trace:
        if r.is_long:
            long_buckets[li % 2].append(r)
            li += 1
        else:
            short_buckets[si % 3].append(r)
            si += 1

    done_iso = []
    for b in short_buckets:
        done_iso.extend(simulate_replica(b, c, 1024, kv_pool, sim_end, warmup))
    for b in long_buckets:
        done_iso.extend(simulate_replica(b, c, 8192, kv_pool, sim_end, warmup))

    n_steady_short = sum(1 for r in trace if r.arrival_t >= warmup and not r.is_long)
    n_steady_long = sum(1 for r in trace if r.arrival_t >= warmup and r.is_long)

    return {
        "total_reqs_steady": n_steady_short + n_steady_long,
        "steady_short": n_steady_short,
        "steady_long": n_steady_long,
        "actual_long_pct": n_steady_long / (n_steady_short + n_steady_long) * 100.0,
        "modes": [
            summarize("混合池-整段预填充 (5 副本)", done_unchunked),
            summarize("混合池-分块 FIFO 1K (5 副本)", done_chunked),
            summarize("混合池-交错限块 (5 副本)", done_interleaved),
            summarize("长短分池隔离 (3 短 + 2 长)", done_iso),
        ],
    }


def main() -> None:
    print("=== 1. SEMANTIC CACHE UNIT ECONOMICS ===")
    sc = semantic_cache_economics()
    print(f"Baseline C_llm = ${sc['c_llm']:.4f}/req, C_lookup = ${sc['c_lookup']:.5f}/req ({sc['c_lookup']/sc['c_llm']*100:.1f}%)")
    print(f"{'Tau':>5} {'Hit':>7} {'FPR':>7} | {'3x Sav%':>9} {'50x Sav%':>10} {'500x Sav%':>11}")
    for r in sc["rows"]:
        s = r["savings_pct"]
        print(
            f"{r['tau']:5.2f} {r['h']*100:6.1f}% {r['p_fp']*100:6.2f}% | "
            f"{s['低风险自动重算 (3×)']:8.1f}% {s['工单/人工复核 (50×)']:9.1f}% {s['交易/合规赔付 (500×)']:10.1f}%"
        )
    print("\nBreak-even FPR at Hit=30%:")
    for b in sc["breakeven_h30"]:
        print(f"  {b['regime']}: C_err=${b['c_err_usd']:.3f}, break-even p_fp* = {b['breakeven_fpr_pct']:.2f}%")
    tt = sc["two_tier"]
    print(f"\nTwo-tier (Exact 8% + Sem 32% + Verifier 5%): eff_hit={tt['effective_hit']*100:.2f}%, eff_fp_total={tt['effective_fp_total']*100:.3f}%")
    for k, v in tt["savings_pct"].items():
        print(f"  {k}: {v:+.1f}%")

    print("\n=== 2. STRUCTURED OUTPUTS OVERHEAD & CFS CONTENTION ===")
    so = structured_output_overhead()
    print(f"{'Scenario':34s} | {'Backend':28s} | {'Cold':>7} {'E[TTFT+]':>9} {'Mask/tok':>9} {'TotMask':>8}")
    for m in so["matrix"]:
        print(
            f"{m['scenario']:34s} | {m['backend']:28s} | "
            f"{m['cold_ms']:6.1f}ms {m['exp_ttft_add_ms']:8.1f}ms {m['mask_ms_per_tok']:8.2f}ms {m['total_mask_ms']:7.1f}ms"
        )
    print(f"\nCgroup CFS contention (host={so['host_cpus']} cores, quota={so['cgroup_quota_cores']:.0f} cores, uncapped={so['uncapped_workers']} workers):")
    for cf in so["cfs_cases"]:
        print(
            f"  {cf['label']:34s} | pool={cf['pool_cap']:2d} | thr={cf['compile_threads']:3d} | "
            f"oversub={cf['oversub']:5.2f}x | est_ITL={cf['est_itl_ms']:6.1f} ms"
        )

    print("\n=== 3. LONG-CONTEXT MEMORY & PREFILL FLOPS (Llama 3.1 70B BF16, 4xH100 TP=4) ===")
    lc = long_context_memory_and_flops()
    cc = lc["constants"]
    print(
        f"Params={cc['total_params']:,}, Weights={cc['weights_gib']:.2f} GiB, "
        f"KV={cc['kv_kib_bf16']:.0f} KiB/tok (FP8 {cc['kv_kib_fp8']:.0f} KiB/tok), "
        f"TP4 KV={cc['tp4_kv_gib']:.2f} GiB ({cc['tp4_kv_tokens_bf16']:,} tok), "
        f"TP8 KV={cc['tp8_kv_gib']:.2f} GiB ({cc['tp8_kv_tokens_bf16']:,} tok)"
    )
    print(f"Linear vs Quadratic Attention Crossover L_cross = {lc['l_cross_tokens']:,.0f} tokens ({lc['l_cross_tokens']/1024:.1f}K)")
    print(f"{'Len':>5} {'KV_BF16':>9} {'KV_FP8':>8} {'Naive1L':>10} {'LinTF':>9} {'AttnTF':>10} {'TotTF':>10} {'Attn%':>7} {'x4K':>7} {'PF_s':>7} {'TP4%':>7} {'TP4c':>5} {'TP8c':>5}")
    for r in lc["rows"]:
        print(
            f"{r['label']:>5} {r['kv_bf16_gib']:8.2f}G {r['kv_fp8_gib']:7.2f}G "
            f"{r['naive_attn_1layer_gib']:9.2f}G {r['lin_tflop']:9.1f} {r['attn_tflop']:10.1f} "
            f"{r['tot_tflop']:10.1f} {r['attn_share_pct']:6.1f}% {r['flops_vs_4k']:6.1f}x "
            f"{r['prefill_s_tp4']:6.2f}s {r['tp4_pool_pct']:6.1f}% {r['tp4_max_conc']:5d} {r['tp8_max_conc']:5d}"
        )
    print(
        f"1% 128K vs 99% 4K (w/ 512 decode tok): 4K={lc['tot_4k_tflop']:.1f} TFLOP, 128K={lc['tot_128k_tflop']:.1f} TFLOP "
        f"({lc['tot_128k_tflop']/lc['tot_4k_tflop']:.1f}x) -> 1% long consumes {lc['long_1pct_compute_share']:.1f}% compute & {lc['long_1pct_kv_share']:.1f}% KV"
    )

    print("\n=== 4. LONG-CONTEXT HOL BLOCKING SIMULATION (5x 4xH100 = 20 GPUs, 99% 4K + 1% 128K) ===")
    sim = long_context_hol_blocking_sim()
    print(f"Steady window (600s): total={sim['total_reqs_steady']} (short={sim['steady_short']}, long={sim['steady_long']}, {sim['actual_long_pct']:.2f}%)")
    print(f"{'Deployment':30s} | {'S_P50':>7} {'S_P95':>8} {'S_P99':>8} {'S_ITL99':>8} {'SLO<=1s':>8} | {'L_P50':>7} {'L_P95':>7}")
    for m in sim["modes"]:
        print(
            f"{m['label']:30s} | {m['short_ttft_p50_ms']:6.0f}ms {m['short_ttft_p95_ms']:7.0f}ms "
            f"{m['short_ttft_p99_ms']:7.0f}ms {m['short_itl_p99_ms']:7.1f}ms {m['short_slo_1s_pct']:7.1f}% | "
            f"{m['long_ttft_p50_s']:6.1f}s {m['long_ttft_p95_s']:6.1f}s"
        )


if __name__ == "__main__":
    main()

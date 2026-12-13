#!/usr/bin/env python3
"""Reproducible arithmetic & engineering models for AI-10 (Prefill-Decode Disaggregation).

Covers:
1. KV Cache transfer size, latency across interconnects (NVLink / 4x400G RDMA / 1x400G RDMA /
   100G Eth / 25G Eth), TTFT share, layer-wise pipeline overlap, and fan-in incast inflation
   for Llama 3.1 70B (BF16 320 KiB/tok, FP8 160 KiB/tok — identical caliber to AI-09).
2. Optimal P:D node ratio derivation across four workloads (16:1 Long-Context, 4:1 RAG,
   1:1 Balanced Chat, 1:2 Reasoning/CoT), capacity loss under 0.5x / 2x / 4x workload ratio
   drift, and mitigation via a 20% Splitwise-style flexible mixed pool.
3. Colocated (Chunked Prefill) vs PD Disaggregated Goodput/GPU under Tight / Medium / Loose
   dual (TTFT, ITL P99) SLOs on 32x H100 (8x TP=4), plus crossover regime where colocated wins.
4. Heterogeneous GPU P/D economics: H100+H100 vs H100+H200 (TP=4 & TP=2) vs H100+A100-80GB
   using official NVIDIA HBM/compute/TDP specs and illustrative hourly rental rates.
5. Production failure arithmetic: Decode WAITING_FOR_REMOTE_KVS HBM leak time-to-exhaustion
   (vLLM #35943 mechanism) vs SGLang Deferred KVCache Release quarantine overhead.

Standard library only. All numbers cited in AI-10 prose and figures come from this script.
"""

from __future__ import annotations

import math

# ---------------------------------------------------------------------------
# Constants verified from primary sources (aligned with AI-09 calc/09.py):
# - Llama 3.1 70B Instruct config.json (Hugging Face NousResearch mirror)
# - NVIDIA H100 SXM / H200 SXM / A100 80GB SXM official specifications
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

GPUS = {
    "H100_SXM": {
        "name": "H100 SXM 80GB",
        "hbm_gib": 80.0,            # Nominal 80 GB HBM3 (nvidia-smi ~79.65 GiB; budget base 80.0 GiB)
        "bf16_dense_tflops": 989.0, # 1,979 TFLOPS w/ 2:4 sparsity -> 989 dense
        "hbm_bw_tb_s": 3.35,        # 3.35 TB/s HBM3
        "nvlink_gb_s": 900.0,       # 4th-gen NVLink bidirectional
        "tdp_w": 700,
        "usd_per_hr": 2.50,         # Illustrative cloud hourly rate
    },
    "H200_SXM": {
        "name": "H200 SXM 141GB",
        "hbm_gib": 141.0,           # Nominal 141 GB HBM3e (budget base 141.0 GiB)
        "bf16_dense_tflops": 989.0, # 1,979 TFLOPS w/ 2:4 sparsity -> 989 dense
        "hbm_bw_tb_s": 4.80,        # 4.8 TB/s HBM3e
        "nvlink_gb_s": 900.0,       # 4th-gen NVLink bidirectional
        "tdp_w": 700,
        "usd_per_hr": 3.20,         # Illustrative cloud hourly rate
    },
    "A100_SXM": {
        "name": "A100 SXM 80GB",
        "hbm_gib": 80.0,            # Nominal 80 GB HBM2e (budget base 80.0 GiB)
        "bf16_dense_tflops": 312.0, # 624 TFLOPS w/ 2:4 sparsity -> 312 dense
        "hbm_bw_tb_s": 2.039,       # 2,039 GB/s HBM2e
        "nvlink_gb_s": 600.0,       # 3rd-gen NVLink bidirectional
        "tdp_w": 400,
        "usd_per_hr": 1.40,         # Illustrative cloud hourly rate
    },
}

# Hardware realization factors (identical to AI-09 calc/09.py)
ETA_COMPUTE = 0.50
ETA_BW = 0.70
FIXED_STEP_MS = 2.0
GPU_MEM_UTIL = 0.90
RUNTIME_OVERHEAD_GIB = 4.00


def model_constants() -> dict:
    """Exact Llama 3.1 70B parameters, BF16 weights, and per-token KV size."""
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    n_q = LLAMA70B["num_attention_heads"]
    n_kv = LLAMA70B["num_kv_heads"]
    ffn = LLAMA70B["intermediate_size"]
    V = LLAMA70B["vocab_size"]
    d_h = H // n_q

    embed_lm = 2 * V * H
    per_layer = (
        H * H + 2 * H * (n_kv * d_h) + H * H + 3 * H * ffn + 2 * H
    )
    total_params = embed_lm + L * per_layer + H
    weights_gib = total_params * 2 / (1024 ** 3)
    weights_gb = total_params * 2 / 1e9
    kv_bytes_bf16 = 2 * L * n_kv * d_h * 2  # 327,680 B = 320 KiB
    kv_bytes_fp8 = kv_bytes_bf16 // 2       # 163,840 B = 160 KiB
    return {
        "total_params": total_params,
        "weights_gib": weights_gib,
        "weights_gb": weights_gb,
        "kv_bytes_bf16": kv_bytes_bf16,
        "kv_bytes_fp8": kv_bytes_fp8,
        "kv_kib_bf16": kv_bytes_bf16 / 1024,
        "kv_kib_fp8": kv_bytes_fp8 / 1024,
    }


def instance_kv_pool_tokens(gpu_key: str, tp: int, fp8_kv: bool = False) -> dict:
    """Net KV pool in GiB and tokens for an instance of (gpu_key, tp)."""
    mc = model_constants()
    g = GPUS[gpu_key]
    usable = g["hbm_gib"] * GPU_MEM_UTIL
    w_per_gpu = mc["weights_gib"] / tp
    kv_per_gpu = max(0.0, usable - w_per_gpu - RUNTIME_OVERHEAD_GIB)
    kv_total_gib = kv_per_gpu * tp
    kv_b = mc["kv_bytes_fp8"] if fp8_kv else mc["kv_bytes_bf16"]
    max_tokens = int((kv_total_gib * (1024 ** 3)) // kv_b)
    return {
        "gpu": gpu_key,
        "tp": tp,
        "w_per_gpu_gib": round(w_per_gpu, 2),
        "kv_per_gpu_gib": round(kv_per_gpu, 2),
        "kv_total_gib": round(kv_total_gib, 2),
        "max_tokens": max_tokens,
    }


def prefill_time_ms(gpu_key: str, tp: int, s_in: int) -> float:
    """Pure Prefill compute duration (ms) for prompt length s_in on (gpu_key, tp)."""
    mc = model_constants()
    g = GPUS[gpu_key]
    N = mc["total_params"]
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    kv_b = mc["kv_bytes_bf16"]

    C_tflops = tp * g["bf16_dense_tflops"]
    BW_tb_s = tp * g["hbm_bw_tb_s"]
    flops = 2 * N * s_in + 2 * L * H * (s_in ** 2)
    mem_bytes = 2 * N + s_in * kv_b
    t_comp_ms = (flops / (C_tflops * 1e12)) * 1e3 / ETA_COMPUTE
    t_mem_ms = (mem_bytes / (BW_tb_s * 1e12)) * 1e3 / ETA_BW
    # TP AllReduce fixed overhead scales gently with tp (2.0 ms baseline at tp=4)
    fixed_ms = FIXED_STEP_MS * (0.75 if tp == 2 else (1.0 if tp == 4 else 1.25))
    return max(t_comp_ms, t_mem_ms) + fixed_ms


def decode_step_ms(gpu_key: str, tp: int, batch: int, s_ctx: int) -> float:
    """Pure Decode step duration (ms) for batch requests at avg context s_ctx."""
    mc = model_constants()
    g = GPUS[gpu_key]
    N = mc["total_params"]
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    kv_b = mc["kv_bytes_bf16"]

    C_tflops = tp * g["bf16_dense_tflops"]
    BW_tb_s = tp * g["hbm_bw_tb_s"]
    flops = 2 * N * batch + batch * 4 * L * H * s_ctx
    mem_bytes = 2 * N + batch * s_ctx * kv_b
    t_comp_ms = (flops / (C_tflops * 1e12)) * 1e3 / ETA_COMPUTE
    t_mem_ms = (mem_bytes / (BW_tb_s * 1e12)) * 1e3 / ETA_BW
    fixed_ms = FIXED_STEP_MS * (0.75 if tp == 2 else (1.0 if tp == 4 else 1.25))
    return max(t_comp_ms, t_mem_ms) + fixed_ms


def hybrid_step_ms(gpu_key: str, tp: int, chunk: int, b_dec: int, s_ctx: int, s_in: int) -> float:
    """Decomposed Colocated Chunked Prefill + Decode step duration (ms).

    Physics:
      - Linear GEMMs share the weight read: max(2*N*(chunk + b_dec)/C_eff, 2*N/BW_eff).
      - Decode PagedAttention & Prefill FlashAttention run sequentially on the GPU stream:
          t_attn_dec = max(b_dec*4*L*H*s_ctx/C_eff, b_dec*s_ctx*kv_b/BW_eff)
          t_attn_pf  = max(4*L*H*chunk*(s_in/2)/C_eff, (s_in/2 + chunk)*kv_b/BW_eff)
      - Reduces identically to decode_step_ms when chunk=0 (26.2 ms @ TP4, B=64, 4K)
        and identically to prefill_time_ms when b_dec=0, chunk=s_in (630.9 ms @ TP4, 8K).
    """
    mc = model_constants()
    g = GPUS[gpu_key]
    N = mc["total_params"]
    L = LLAMA70B["layers"]
    H = LLAMA70B["hidden_size"]
    kv_b = mc["kv_bytes_bf16"]

    C_eff = tp * g["bf16_dense_tflops"] * 1e12 * ETA_COMPUTE
    BW_eff = tp * g["hbm_bw_tb_s"] * 1e12 * ETA_BW
    fixed_ms = FIXED_STEP_MS * (0.75 if tp == 2 else (1.0 if tp == 4 else 1.25))

    t_lin = max(2 * N * (chunk + b_dec) / C_eff, 2 * N / BW_eff) * 1e3
    t_attn_dec = (
        max(b_dec * 4 * L * H * s_ctx / C_eff, b_dec * s_ctx * kv_b / BW_eff) * 1e3
        if b_dec > 0
        else 0.0
    )
    avg_pf_span = s_in / 2.0
    t_attn_pf = (
        max(4 * L * H * chunk * avg_pf_span / C_eff, (avg_pf_span + chunk) * kv_b / BW_eff) * 1e3
        if chunk > 0
        else 0.0
    )
    return t_lin + t_attn_dec + t_attn_pf + fixed_ms


# ---------------------------------------------------------------------------
# 1. KV Cache Transfer Latency, TTFT Share & Fan-In Incast Congestion
# ---------------------------------------------------------------------------
def kv_transfer_analysis() -> dict:
    """Compute KV transfer time across interconnects for 1K..128K contexts & fan-in incast."""
    mc = model_constants()
    links = [
        # (key, label, raw_GB_s, eff_ratio, meta_ms)
        ("nvlink", "NVLink 4.0 (450 GB/s uni)", 450.0, 0.85, 0.1),
        ("rdma_4x400g", "4×400 Gbps RDMA (Rail TP=4)", 200.0, 0.85, 0.5),
        ("rdma_1x400g", "1×400 Gbps RDMA (单卡 NIC)", 50.0, 0.85, 0.5),
        ("eth_100g", "1×100 Gbps 以太网/TCP", 12.5, 0.80, 2.0),
        ("eth_25g", "1×25 Gbps 以太网/TCP", 3.125, 0.80, 2.0),
    ]

    # Size & 16K link breakdown (BF16 and FP8)
    s_ref = 16384
    size_16k_bytes_bf16 = s_ref * mc["kv_bytes_bf16"]  # 5,368,709,120 B = 5.00 GiB = 5.3687 GB
    size_16k_gib_bf16 = size_16k_bytes_bf16 / (1024 ** 3)
    size_16k_gb_bf16 = size_16k_bytes_bf16 / 1e9
    size_16k_gib_fp8 = size_16k_gib_bf16 / 2.0
    t_pf_16k_ms = prefill_time_ms("H100_SXM", 4, s_ref)

    link_rows = []
    L = LLAMA70B["layers"]
    for key, label, raw_gb_s, eff, meta_ms in links:
        eff_gb_s = raw_gb_s * eff
        t_xfer_bf16_ms = (size_16k_gb_bf16 / eff_gb_s) * 1e3 + meta_ms
        t_xfer_fp8_ms = ((size_16k_gb_bf16 / 2.0) / eff_gb_s) * 1e3 + meta_ms
        ttft_serial_bf16_ms = t_pf_16k_ms + t_xfer_bf16_ms
        share_serial_pct = 100.0 * t_xfer_bf16_ms / ttft_serial_bf16_ms
        # Layer-wise streaming overlap: layers 0..L-2 overlap with compute; exposed tail is last layer + excess
        t_layer_comp = t_pf_16k_ms / L
        t_layer_xfer = (t_xfer_bf16_ms - meta_ms) / L
        ttft_pipelined_ms = max(t_pf_16k_ms + t_layer_xfer, (t_xfer_bf16_ms - meta_ms) + t_layer_comp) + meta_ms
        exposed_pipe_ms = ttft_pipelined_ms - t_pf_16k_ms
        link_rows.append({
            "key": key,
            "label": label,
            "eff_gb_s": round(eff_gb_s, 2),
            "t_xfer_bf16_ms": round(t_xfer_bf16_ms, 1),
            "t_xfer_fp8_ms": round(t_xfer_fp8_ms, 1),
            "ttft_serial_bf16_ms": round(ttft_serial_bf16_ms, 1),
            "share_serial_pct": round(share_serial_pct, 1),
            "ttft_pipelined_ms": round(ttft_pipelined_ms, 1),
            "exposed_pipe_ms": round(exposed_pipe_ms, 1),
        })

    # Context scaling table (1K, 4K, 8K, 16K, 32K, 128K) for 1x400G RDMA vs 100G Eth
    ctx_rows = []
    for s in (1024, 4096, 8192, 16384, 32768, 131072):
        sz_b = s * mc["kv_bytes_bf16"]
        sz_gib = sz_b / (1024 ** 3)
        sz_gb = sz_b / 1e9
        t_pf = prefill_time_ms("H100_SXM", 4, s)
        t_4x400 = (sz_gb / (200.0 * 0.85)) * 1e3 + 0.5
        t_1x400 = (sz_gb / (50.0 * 0.85)) * 1e3 + 0.5
        t_100g = (sz_gb / (12.5 * 0.80)) * 1e3 + 2.0
        ctx_rows.append({
            "s_in": s,
            "kv_gib": round(sz_gib, 2),
            "t_pf_ms": round(t_pf, 1),
            "t_4x400g_ms": round(t_4x400, 1),
            "t_1x400g_ms": round(t_1x400, 1),
            "t_100g_ms": round(t_100g, 1),
            "share_1x400g_pct": round(100.0 * t_1x400 / (t_pf + t_1x400), 1),
            "share_100g_pct": round(100.0 * t_100g / (t_pf + t_100g), 1),
        })

    # Incast congestion: M prefillers simultaneously pushing 16K BF16 KV into 1 Decode 400G NIC
    incast_rows = []
    eff_400g_gb_s = 50.0 * 0.85  # 42.5 GB/s
    for m in (1, 2, 4, 8, 12):
        # Fair share per flow degrades by 1/m plus RoCEv2/PFC micro-burst penalty (0% at m<=2, 8% at m=4, 15% at m=8, 22% at m=12)
        pfc_overhead = {1: 1.0, 2: 1.0, 4: 1.08, 8: 1.15, 12: 1.22}[m]
        per_flow_gb_s = (eff_400g_gb_s / m) / pfc_overhead
        t_xfer = (size_16k_gb_bf16 / per_flow_gb_s) * 1e3 + 0.5
        incast_rows.append({
            "fan_in": m,
            "pfc_penalty_pct": round((pfc_overhead - 1.0) * 100, 0),
            "per_flow_gb_s": round(per_flow_gb_s, 2),
            "t_xfer_ms": round(t_xfer, 1),
            "ttft_total_ms": round(t_pf_16k_ms + t_xfer, 1),
        })

    # Aggregate egress bandwidth of a single 4xH100 Prefill instance at 80% sustainable rate on 16K
    pf_rps_16k = 0.80 * (1000.0 / t_pf_16k_ms)
    pf_in_tok_s_16k = pf_rps_16k * s_ref
    egress_gb_s_16k = pf_in_tok_s_16k * mc["kv_bytes_bf16"] / 1e9
    egress_gbps_16k = egress_gb_s_16k * 8.0

    # Same for 4K prompts
    t_pf_4k_ms = prefill_time_ms("H100_SXM", 4, 4096)
    pf_in_tok_s_4k = 0.80 * (1000.0 / t_pf_4k_ms) * 4096
    egress_gbps_4k = (pf_in_tok_s_4k * mc["kv_bytes_bf16"] / 1e9) * 8.0

    return {
        "s_ref": s_ref,
        "size_16k_gib_bf16": round(size_16k_gib_bf16, 2),
        "size_16k_gb_bf16": round(size_16k_gb_bf16, 2),
        "size_16k_gib_fp8": round(size_16k_gib_fp8, 2),
        "t_pf_16k_ms": round(t_pf_16k_ms, 1),
        "link_rows": link_rows,
        "ctx_rows": ctx_rows,
        "incast_rows": incast_rows,
        "pf_in_tok_s_16k": round(pf_in_tok_s_16k, 0),
        "egress_gbps_16k": round(egress_gbps_16k, 1),
        "pf_in_tok_s_4k": round(pf_in_tok_s_4k, 0),
        "egress_gbps_4k": round(egress_gbps_4k, 1),
    }


# ---------------------------------------------------------------------------
# 2. Optimal P:D Pool Ratio & Capacity Loss Under Workload Ratio Drift
# ---------------------------------------------------------------------------
def _sustainable_pd_rates(gpu_p: str, tp_p: int, gpu_d: str, tp_d: int,
                          s_in: int, l_out: int, tpot_slo_ms: float = 35.0,
                          kv_watermark: float = 0.82) -> dict:
    """Compute sustainable Prefill input tok/s & Decode output tok/s per GPU."""
    # Prefill: 80% utilization to keep queueing bounded within TTFT SLO
    t_pf_ms = prefill_time_ms(gpu_p, tp_p, s_in)
    r_p_inst = 0.80 * (s_in / (t_pf_ms / 1e3))
    r_p_gpu = r_p_inst / tp_p

    # Decode: max concurrency respecting BOTH 82% KV watermark and TPOT SLO
    pool = instance_kv_pool_tokens(gpu_d, tp_d, fp8_kv=False)
    s_avg = int(s_in + l_out / 2)
    b_kv_max = max(1, int((pool["max_tokens"] * kv_watermark) // s_avg))
    b_opt = 1
    for b in range(1, b_kv_max + 1):
        if decode_step_ms(gpu_d, tp_d, b, s_avg) <= tpot_slo_ms:
            b_opt = b
        else:
            break
    t_dec_ms = decode_step_ms(gpu_d, tp_d, b_opt, s_avg)
    r_d_inst = b_opt / (t_dec_ms / 1e3)
    r_d_gpu = r_d_inst / tp_d

    alpha = s_in / l_out
    # Optimal GPU ratio N_P / N_D = (s_in / r_p_gpu) / (l_out / r_d_gpu) = alpha * (r_d_gpu / r_p_gpu)
    ratio_p_to_d = alpha * (r_d_gpu / r_p_gpu)
    f_p = ratio_p_to_d / (1.0 + ratio_p_to_d)
    f_d = 1.0 - f_p
    req_per_gpu_s = 1.0 / (s_in / r_p_gpu + l_out / r_d_gpu)

    return {
        "t_pf_ms": round(t_pf_ms, 1),
        "r_p_inst": round(r_p_inst, 0),
        "r_p_gpu": round(r_p_gpu, 1),
        "b_kv_max": b_kv_max,
        "b_opt": b_opt,
        "t_dec_ms": round(t_dec_ms, 1),
        "r_d_inst": round(r_d_inst, 0),
        "r_d_gpu": round(r_d_gpu, 1),
        "alpha": round(alpha, 2),
        "ratio_p_to_d": round(ratio_p_to_d, 3),
        "f_p_pct": round(f_p * 100, 1),
        "f_d_pct": round(f_d * 100, 1),
        "req_per_gpu_s": round(req_per_gpu_s, 4),
    }


def pd_ratio_and_drift() -> dict:
    """Derive optimal P:D ratios for 4 workloads and exact capacity loss under ratio drift."""
    workloads = [
        ("long_sum", "16:1 长文档摘要", 16384, 1024),
        ("rag_4_1", "4:1 典型 RAG", 4096, 1024),
        ("chat_1_1", "1:1 均衡对话", 2048, 2048),
        ("cot_1_2", "1:2 推理思考 (CoT)", 2048, 4096),
    ]
    total_insts = 16  # 64 H100 GPUs = 16 instances of TP=4
    wl_rows = []
    for key, label, s_in, l_out in workloads:
        st = _sustainable_pd_rates("H100_SXM", 4, "H100_SXM", 4, s_in, l_out)
        n_p_ideal = total_insts * (st["f_p_pct"] / 100.0)
        # Pick integer (n_p, n_d) maximizing cluster throughput
        best_n_p = max(1, min(total_insts - 1, round(n_p_ideal)))
        best_n_d = total_insts - best_n_p
        lam_ideal = st["req_per_gpu_s"] * (total_insts * 4)
        lam_int = min(best_n_p * st["r_p_inst"] / s_in, best_n_d * st["r_d_inst"] / l_out)
        wl_rows.append({
            "key": key,
            "label": label,
            "s_in": s_in,
            "l_out": l_out,
            **st,
            "n_p_16": best_n_p,
            "n_d_16": best_n_d,
            "cluster_rps": round(lam_int, 2),
            "ideal_rps": round(lam_ideal, 2),
        })

    # Drift sensitivity around 4:1 RAG baseline (S_in=4096, L_out=1024) on 16 instances (64 GPUs)
    # Fixed pool chosen for 4:1 RAG baseline
    base = next(r for r in wl_rows if r["key"] == "rag_4_1")
    n_p0, n_d0 = base["n_p_16"], base["n_d_16"]
    r_p0, r_d0 = base["r_p_inst"], base["r_d_inst"]
    alpha0 = base["alpha"]  # 4.0

    # Also evaluate Splitwise-style 20% flexible pool: keep 13 fixed (scaled) + 3 flex instances
    # Specifically for 16 instances with baseline (n_p0, n_d0), hold 3 flex -> n_p_min = n_p0 - 1, n_d_min = n_d0 - 2, flex = 3
    flex_count = 3
    n_p_fix = max(1, n_p0 - 1)
    n_d_fix = total_insts - n_p_fix - flex_count

    drift_rows = []
    # Sweep drift multiplier k on alpha = k * alpha0 (keeping total tokens/req fixed at 5,120 so req/s is comparable!)
    total_toks_per_req = 4096 + 1024  # 5,120
    for k in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        alpha = alpha0 * k
        # s_in / l_out = alpha, s_in + l_out = 5120
        l_out_k = total_toks_per_req / (1.0 + alpha)
        s_in_k = total_toks_per_req - l_out_k
        # Evaluate with fixed per-instance token rates (pure ratio-drift formula)
        lam_static = min(n_p0 * r_p0 / s_in_k, n_d0 * r_d0 / l_out_k)
        lam_ideal = total_insts / (s_in_k / r_p0 + l_out_k / r_d0)
        loss_static_pct = 100.0 * (1.0 - lam_static / lam_ideal)
        # Utilization of each pool under static allocation
        util_p = 100.0 * (lam_static * s_in_k) / (n_p0 * r_p0)
        util_d = 100.0 * (lam_static * l_out_k) / (n_d0 * r_d0)
        bottleneck = "Prefill" if util_p >= util_d else "Decode"

        # With flex_count instances assignable dynamically (in integer steps 0..flex_count)
        best_flex = 0.0
        best_alloc = (n_p_fix, n_d_fix + flex_count)
        for fp in range(flex_count + 1):
            np_eff = n_p_fix + fp
            nd_eff = n_d_fix + (flex_count - fp)
            lam_f = min(np_eff * r_p0 / s_in_k, nd_eff * r_d0 / l_out_k)
            if lam_f > best_flex:
                best_flex = lam_f
                best_alloc = (np_eff, nd_eff)
        loss_flex_pct = 100.0 * (1.0 - best_flex / lam_ideal)

        drift_rows.append({
            "drift_k": k,
            "alpha": round(alpha, 2),
            "s_in": round(s_in_k),
            "l_out": round(l_out_k),
            "lam_static": round(lam_static, 2),
            "lam_ideal": round(lam_ideal, 2),
            "loss_static_pct": round(loss_static_pct, 1),
            "util_p_pct": round(util_p, 1),
            "util_d_pct": round(util_d, 1),
            "bottleneck": bottleneck,
            "lam_flex": round(best_flex, 2),
            "loss_flex_pct": round(loss_flex_pct, 1),
            "flex_alloc": f"{best_alloc[0]}P:{best_alloc[1]}D",
        })

    # Exact closed-form symmetric 2x drift check for 1:2 Reasoning baseline too
    cot = next(r for r in wl_rows if r["key"] == "cot_1_2")
    cot_f_p = cot["f_p_pct"] / 100.0
    # Continuous closed-form capacity loss when alpha shifts by factor k:
    # Let p = f_p*, d = 1 - p. Under drift k (alpha' = k * alpha0),
    # relative demand is (k*p, d), so bottleneck gives min(p/(k*p), d/d) vs ideal 1/(k*p+d):
    # Wait: throughput_static / throughput_ideal = (k*p + d) * min(1/k, 1) when k>1 -> (k*p + d)/k = p + d/k
    # when k<1 -> (k*p + d) * 1 = k*p + d!
    def closed_form_loss(f_p: float, k: float) -> float:
        f_d = 1.0 - f_p
        eff = (f_p + f_d / k) if k >= 1.0 else (k * f_p + f_d)
        return round((1.0 - eff) * 100.0, 1)

    return {
        "workloads": wl_rows,
        "base_alloc": f"{n_p0}P:{n_d0}D (64 GPUs = 16×TP4)",
        "flex_layout": f"{n_p_fix}P_fix + {n_d_fix}D_fix + {flex_count}Flex",
        "drift_rows": drift_rows,
        "rag_2x_continuous_loss_pct": closed_form_loss(base["f_p_pct"] / 100.0, 2.0),
        "rag_05x_continuous_loss_pct": closed_form_loss(base["f_p_pct"] / 100.0, 0.5),
        "cot_2x_continuous_loss_pct": closed_form_loss(cot_f_p, 2.0),
        "cot_05x_continuous_loss_pct": closed_form_loss(cot_f_p, 0.5),
    }


# ---------------------------------------------------------------------------
# 3. Colocated (Chunked Prefill) vs PD Disaggregated Goodput/GPU under Dual SLO
# ---------------------------------------------------------------------------
def colocated_vs_pd_goodput() -> dict:
    """Compare Colocated (Unchunked & Chunked Prefill) vs PD Disaggregated Goodput/GPU under Dual SLO.

    Cluster: 64x H100 SXM (allowing BOTH Colocated and PD to pick optimal TP in {4, 8}),
    Llama 3.1 70B BF16, 16:1 Long-Context RAG (S_in = 16,384, L_out = 1,024, avg ctx = 16,896).
    Network for PD: rail-aligned 400 Gbps RDMA per GPU (8x400G -> 16.3 ms, 4x400G -> 32.1 ms).

    Fairness: BOTH Colocated Chunked Prefill and PD use the identical M/D/1-like P99 queueing
    multiplier (1 + 1.5 * rho / (1 - rho)) for TTFT P99 and identical Roofline hardware efficiency.
    """
    mc = model_constants()
    s_in, l_out = 16384, 1024
    s_avg = int(s_in + l_out / 2)  # 16,896
    total_gpus = 64

    kv_16k_gb = (s_in * mc["kv_bytes_bf16"]) / 1e9  # 5.3687 GB
    t_xfer_8x400 = (kv_16k_gb / (400.0 * 0.85)) * 1e3 + 0.5  # 16.3 ms
    t_xfer_4x400 = (kv_16k_gb / (200.0 * 0.85)) * 1e3 + 0.5  # 32.1 ms

    slos = [
        ("ultra", "极严双 SLO (TTFT≤1.0s, ITL≤18ms)", 1000.0, 18.0),
        ("tight", "严苛双 SLO (TTFT≤1.1s, ITL≤20ms)", 1100.0, 20.0),
        ("medium", "中等双 SLO (TTFT≤1.6s, ITL≤28ms)", 1600.0, 28.0),
        ("loose", "宽松双 SLO (TTFT≤4.0s, ITL≤80ms)", 4000.0, 80.0),
    ]

    rows = []
    for key, label, ttft_slo, itl_slo in slos:
        # 1. Colocated Chunked Prefill (best of TP=4, TP=8)
        best_colo = {"cluster_rps": 0.0, "tp": 8, "chunk": 0, "b_dec": 0, "itl_ms": 0.0}
        for c_tp in (4, 8):
            pool = instance_kv_pool_tokens("H100_SXM", c_tp)
            b_cap = int((pool["max_tokens"] * 0.82) // s_avg)
            n_c_inst = total_gpus // c_tp
            for chunk in (64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048):
                n_chunks = math.ceil(s_in / chunk)
                for b_dec in range(1, b_cap + 1):
                    t_hyb = hybrid_step_ms("H100_SXM", c_tp, chunk, b_dec, s_avg, s_in)
                    if t_hyb > itl_slo:
                        continue
                    t_pure_dec = decode_step_ms("H100_SXM", c_tp, b_dec, s_avg)
                    for f_int in range(2, 86, 2):
                        f_pf = f_int / 100.0
                        t_avg = f_pf * t_hyb + (1.0 - f_pf) * t_pure_dec
                        lam_inst = min(
                            (f_pf * chunk / (t_avg / 1e3)) / s_in,
                            (b_dec / (t_avg / 1e3)) / l_out,
                        )
                        ttft_p99 = n_chunks * t_hyb * (1.0 + 1.5 * f_pf / (1.0 - f_pf))
                        if ttft_p99 <= ttft_slo and lam_inst * n_c_inst > best_colo["cluster_rps"]:
                            best_colo = {
                                "cluster_rps": lam_inst * n_c_inst,
                                "tp": c_tp,
                                "chunk": chunk,
                                "b_dec": b_dec,
                                "itl_ms": round(t_hyb, 1),
                            }
        colo_rps_per_gpu = best_colo["cluster_rps"] / total_gpus

        # 2. PD Disaggregated (best of TP_P in {4, 8}, TP_D in {4, 8})
        best_pd = {"cluster_rps": 0.0, "split": "-", "b_dec": 0, "itl_ms": 0.0}
        for tp_p in (4, 8):
            t_pf = prefill_time_ms("H100_SXM", tp_p, s_in)
            t_x = t_xfer_8x400 if tp_p == 8 else t_xfer_4x400
            rho_p_max = 0.0
            for r_int in range(1, 86):
                r = r_int / 100.0
                if t_pf * (1.0 + 1.5 * r / (1.0 - r)) + t_x <= ttft_slo:
                    rho_p_max = r
            lam_p = rho_p_max * (1000.0 / t_pf)
            for tp_d in (4, 8):
                pool = instance_kv_pool_tokens("H100_SXM", tp_d)
                b_cap = int((pool["max_tokens"] * 0.82) // s_avg)
                b_d = 0
                for b in range(1, b_cap + 1):
                    if 1.05 * decode_step_ms("H100_SXM", tp_d, b, s_avg) <= itl_slo:
                        b_d = b
                    else:
                        break
                if b_d == 0:
                    continue
                t_d = decode_step_ms("H100_SXM", tp_d, b_d, s_avg)
                lam_d = (b_d / (t_d / 1e3)) / l_out
                for n_p in range(1, total_gpus // tp_p):
                    rem = total_gpus - n_p * tp_p
                    if rem >= tp_d and rem % tp_d == 0:
                        n_d = rem // tp_d
                        c_rps = min(n_p * lam_p, n_d * lam_d)
                        if c_rps > best_pd["cluster_rps"]:
                            best_pd = {
                                "cluster_rps": c_rps,
                                "split": f"{n_p}P{tp_p}:{n_d}D{tp_d}",
                                "b_dec": b_d,
                                "itl_ms": round(1.05 * t_d, 1),
                            }
        pd_rps_per_gpu = best_pd["cluster_rps"] / total_gpus
        ratio = pd_rps_per_gpu / colo_rps_per_gpu if colo_rps_per_gpu > 0 else float("inf")

        rows.append({
            "key": key,
            "label": label,
            "ttft_slo_ms": ttft_slo,
            "itl_slo_ms": itl_slo,
            "colo_tp": best_colo["tp"],
            "colo_chunk": best_colo["chunk"],
            "colo_b_dec": best_colo["b_dec"],
            "colo_itl_ms": best_colo["itl_ms"],
            "colo_rps_per_gpu": round(colo_rps_per_gpu, 4),
            "colo_out_tok_s_gpu": round(colo_rps_per_gpu * l_out, 1),
            "pd_split": best_pd["split"],
            "pd_b_dec": best_pd["b_dec"],
            "pd_itl_ms": best_pd["itl_ms"],
            "pd_rps_per_gpu": round(pd_rps_per_gpu, 4),
            "pd_out_tok_s_gpu": round(pd_rps_per_gpu * l_out, 1),
            "pd_vs_colo": round(ratio, 2),
        })

    # Crossover check: short prompt (S_in=256, L_out=256) on small 1-node (2x TP=4)
    t_pf_short = prefill_time_ms("H100_SXM", 4, 256)
    t_hyb_short = hybrid_step_ms("H100_SXM", 4, 256, 64, 384, 256)
    t_dec_short = decode_step_ms("H100_SXM", 4, 64, 384)
    lam_d_short = (64 / (t_dec_short / 1e3)) / 256
    lam_p_short = 0.80 * (1000.0 / t_pf_short)
    pd_short_2inst = min(1 * lam_p_short, 1 * lam_d_short)
    t_avg_short = 0.25 * t_hyb_short + 0.75 * t_dec_short
    colo_short_2inst = 2 * ((64 / (t_avg_short / 1e3)) / 256)

    return {
        "t_xfer_8x400_ms": round(t_xfer_8x400, 1),
        "t_xfer_4x400_ms": round(t_xfer_4x400, 1),
        "t_pf_16k_tp8_ms": round(prefill_time_ms("H100_SXM", 8, s_in), 1),
        "slo_rows": rows,
        "crossover_short": {
            "t_pf_short_ms": round(t_pf_short, 1),
            "t_hyb_short_ms": round(t_hyb_short, 1),
            "colo_2inst_rps": round(colo_short_2inst, 2),
            "pd_1p1d_rps": round(pd_short_2inst, 2),
            "p_idle_pct": round(100.0 * (1.0 - pd_short_2inst / lam_p_short), 1),
        },
    }


# ---------------------------------------------------------------------------
# 4. Heterogeneous GPU P/D Economics (H100, H200, A100)
# ---------------------------------------------------------------------------
def heterogeneous_gpu_economics() -> dict:
    """Compare homogeneous H100 vs H100+H200 vs H100+A100 on 1:2 Reasoning (2K in / 4K out)."""
    s_in, l_out = 2048, 4096
    tpot_slo = 40.0  # ms

    configs = [
        ("homo_h100", "同构 H100(P,TP4) + H100(D,TP4)", "H100_SXM", 4, "H100_SXM", 4),
        ("het_h100_h200_tp4", "异构 H100(P,TP4) + H200(D,TP4)", "H100_SXM", 4, "H200_SXM", 4),
        ("het_h100_h200_tp2", "异构 H100(P,TP4) + H200(D,TP2)", "H100_SXM", 4, "H200_SXM", 2),
        ("het_h100_a100_tp4", "异构 H100(P,TP4) + A100(D,TP4)", "H100_SXM", 4, "A100_SXM", 4),
        ("het_h100_a100_tp8", "异构 H100(P,TP4) + A100(D,TP8)", "H100_SXM", 4, "A100_SXM", 8),
    ]

    rows = []
    base_cost = None
    for key, label, gp, tpp, gd, tpd in configs:
        st = _sustainable_pd_rates(gp, tpp, gd, tpd, s_in, l_out, tpot_slo_ms=tpot_slo)
        d_pool = instance_kv_pool_tokens(gd, tpd)
        # Cost & power per 1M output tokens (plus paired 0.5M input tokens in 1:2 workload)
        # GPU-seconds per request = s_in / r_p_gpu (on P) + l_out / r_d_gpu (on D)
        p_gpu_s_per_req = s_in / st["r_p_gpu"]
        d_gpu_s_per_req = l_out / st["r_d_gpu"]
        p_cost_per_req = (p_gpu_s_per_req / 3600.0) * GPUS[gp]["usd_per_hr"]
        d_cost_per_req = (d_gpu_s_per_req / 3600.0) * GPUS[gd]["usd_per_hr"]
        total_cost_per_req = p_cost_per_req + d_cost_per_req
        # Cost per 1M output tokens (bundled with 0.5M input tokens)
        usd_per_1m_out = total_cost_per_req * (1_000_000 / l_out)
        # Energy per 1M output tokens (Wh) at nominal TDP
        p_wh = (p_gpu_s_per_req / 3600.0) * GPUS[gp]["tdp_w"]
        d_wh = (d_gpu_s_per_req / 3600.0) * GPUS[gd]["tdp_w"]
        wh_per_1m_out = (p_wh + d_wh) * (1_000_000 / l_out)
        # Optimal GPU share P:D
        if base_cost is None:
            base_cost = usd_per_1m_out
        rows.append({
            "key": key,
            "label": label,
            "d_kv_gib": d_pool["kv_total_gib"],
            "d_b_opt": st["b_opt"],
            "d_step_ms": st["t_dec_ms"],
            "r_p_gpu": st["r_p_gpu"],
            "r_d_gpu": st["r_d_gpu"],
            "opt_p_share_pct": st["f_p_pct"],
            "usd_per_1m_out": round(usd_per_1m_out, 3),
            "cost_vs_base_pct": round((usd_per_1m_out / base_cost - 1.0) * 100.0, 1),
            "wh_per_1m_out": round(wh_per_1m_out, 1),
        })

    return {"s_in": s_in, "l_out": l_out, "tpot_slo_ms": tpot_slo, "rows": rows}


# ---------------------------------------------------------------------------
# 5. Failure Mode Math: WAITING_FOR_REMOTE_KVS Leak vs Deferred KV Release
# ---------------------------------------------------------------------------
def failure_and_quarantine_math() -> dict:
    """Quantify Decode HBM exhaustion from infinite wait leak vs Deferred Release quarantine."""
    mc = model_constants()
    pool = instance_kv_pool_tokens("H100_SXM", 4)
    kv_total_gib = pool["kv_total_gib"]  # 140.58 GiB
    # Suppose 8K prompts (2.50 GiB BF16 each) at 4.0 req/s total decode arrival
    s_ctx_leak = 8192
    req_gib = (s_ctx_leak * mc["kv_bytes_bf16"]) / (1024 ** 3)  # 2.50 GiB

    leak_rows = []
    for fail_rate_pct in (0.5, 1.0, 2.0, 5.0):
        stuck_per_s = 4.0 * (fail_rate_pct / 100.0)
        leak_gib_per_min = stuck_per_s * req_gib * 60.0
        # Exhausts 80% usable pool -> stalls all new requests
        mins_to_80pct = (kv_total_gib * 0.80) / leak_gib_per_min
        mins_to_100pct = kv_total_gib / leak_gib_per_min
        leak_rows.append({
            "fail_rate_pct": fail_rate_pct,
            "stuck_per_min": round(stuck_per_s * 60.0, 1),
            "leak_gib_per_min": round(leak_gib_per_min, 2),
            "mins_to_80pct": round(mins_to_80pct, 1),
            "mins_to_100pct": round(mins_to_100pct, 1),
        })

    # SGLang Deferred Release quarantine occupancy:
    # Healthy RDMA path: ABORT_ACK drain takes ~50 ms; degraded timeout fallback = 30 s (PR #35049).
    # At 2% abort rate on 4 req/s (= 0.08 aborts/s) of 8K prompts (2.50 GiB each):
    abort_per_s = 4.0 * 0.02
    quarantine_healthy_gib = abort_per_s * 0.050 * req_gib   # Little's law: lam * W * size
    quarantine_timeout_gib = abort_per_s * 30.0 * req_gib    # Worst case all aborts wait 30s fallback
    return {
        "kv_total_gib": kv_total_gib,
        "req_8k_gib": round(req_gib, 2),
        "leak_rows": leak_rows,
        "quarantine_healthy_gib": round(quarantine_healthy_gib, 3),
        "quarantine_healthy_pct": round(100.0 * quarantine_healthy_gib / kv_total_gib, 3),
        "quarantine_timeout_gib": round(quarantine_timeout_gib, 2),
        "quarantine_timeout_pct": round(100.0 * quarantine_timeout_gib / kv_total_gib, 1),
    }


if __name__ == "__main__":
    mc = model_constants()
    print("=== 0. Model Constants (aligned with AI-09) ===")
    print(f"Llama 3.1 70B: N={mc['total_params']:,}, weights={mc['weights_gib']:.2f} GiB ({mc['weights_gb']:.2f} GB), "
          f"KV BF16={mc['kv_kib_bf16']:.0f} KiB/tok, FP8={mc['kv_kib_fp8']:.0f} KiB/tok")

    kvx = kv_transfer_analysis()
    print("\n=== 1a. 16K Context KV Cache Transfer Across Interconnects (4xH100 TP=4, BF16) ===")
    print(f"16K KV size: BF16={kvx['size_16k_gib_bf16']} GiB ({kvx['size_16k_gb_bf16']} GB), FP8={kvx['size_16k_gib_fp8']} GiB | Pure Prefill={kvx['t_pf_16k_ms']} ms")
    for r in kvx["link_rows"]:
        print(f"  {r['label']:<28} | eff={r['eff_gb_s']:>6.2f} GB/s | BF16={r['t_xfer_bf16_ms']:>6.1f} ms (FP8={r['t_xfer_fp8_ms']:>5.1f} ms) | "
              f"Serial TTFT={r['ttft_serial_bf16_ms']:>6.1f} ms (xfer {r['share_serial_pct']:>4.1f}%) | Pipe exposed={r['exposed_pipe_ms']:>5.1f} ms")
    print(f"Sustained 4xH100 Prefill egress @80% util: 4K={kvx['pf_in_tok_s_4k']:.0f} tok/s -> {kvx['egress_gbps_4k']} Gbps | "
          f"16K={kvx['pf_in_tok_s_16k']:.0f} tok/s -> {kvx['egress_gbps_16k']} Gbps")

    print("\n=== 1b. Context Scaling (1K..128K BF16 KV) ===")
    for r in kvx["ctx_rows"]:
        print(f"  S={r['s_in']:>6}: KV={r['kv_gib']:>5.2f} GiB, PF={r['t_pf_ms']:>7.1f} ms | "
              f"4x400G={r['t_4x400g_ms']:>5.1f} ms | 1x400G={r['t_1x400g_ms']:>6.1f} ms ({r['share_1x400g_pct']:>4.1f}%) | "
              f"100G={r['t_100g_ms']:>7.1f} ms ({r['share_100g_pct']:>4.1f}%)")

    print("\n=== 1c. Fan-In Incast Congestion (M Prefillers -> 1x400G Decode NIC, 16K BF16) ===")
    for r in kvx["incast_rows"]:
        print(f"  M={r['fan_in']:>2}: PFC+{r['pfc_penalty_pct']:>2.0f}%, per_flow={r['per_flow_gb_s']:>5.2f} GB/s, "
              f"xfer={r['t_xfer_ms']:>6.1f} ms, TTFT={r['ttft_total_ms']:>6.1f} ms")

    pd = pd_ratio_and_drift()
    print("\n=== 2a. Optimal P:D Pool Ratios (64x H100 = 16x TP4, TPOT<=35ms, KV<=82%) ===")
    for r in pd["workloads"]:
        print(f"  {r['label']:<20} ({r['s_in']:>5}/{r['l_out']:>4}, a={r['alpha']:>4.1f}): "
              f"R_P={r['r_p_gpu']:>6.1f} tok/s/GPU, R_D={r['r_d_gpu']:>5.1f} tok/s/GPU (B={r['b_opt']:>3}, {r['t_dec_ms']}ms) | "
              f"P:D={r['ratio_p_to_d']:.3f} ({r['f_p_pct']:>4.1f}% P) -> {r['n_p_16']}P:{r['n_d_16']}D ({r['cluster_rps']} req/s)")

    print(f"\n=== 2b. Workload Ratio Drift Around 4:1 RAG ({pd['base_alloc']}, Flex: {pd['flex_layout']}) ===")
    print(f"Continuous closed-form loss: RAG 2x={pd['rag_2x_continuous_loss_pct']}%, 0.5x={pd['rag_05x_continuous_loss_pct']}% | "
          f"CoT 2x={pd['cot_2x_continuous_loss_pct']}%, 0.5x={pd['cot_05x_continuous_loss_pct']}%")
    for r in pd["drift_rows"]:
        print(f"  k={r['drift_k']:>4.2f} (a={r['alpha']:>5.2f}, {r['s_in']:>4}/{r['l_out']:>4}): "
              f"static={r['lam_static']:>5.2f} vs ideal={r['lam_ideal']:>5.2f} rps -> loss={r['loss_static_pct']:>4.1f}% "
              f"(P={r['util_p_pct']:>5.1f}%, D={r['util_d_pct']:>5.1f}%, btl={r['bottleneck']:<7}) | "
              f"flex({r['flex_alloc']})={r['lam_flex']:>5.2f} rps (loss={r['loss_flex_pct']:>4.1f}%)")

    gp = colocated_vs_pd_goodput()
    print(f"\n=== 3. Colocated vs PD Goodput/GPU (64x H100, 16:1 RAG 16K/1K, 8x400G={gp['t_xfer_8x400_ms']}ms, PF_TP8={gp['t_pf_16k_tp8_ms']}ms) ===")
    for r in gp["slo_rows"]:
        print(f"  {r['label']:<36} | Colo(TP{r['colo_tp']}): c={r['colo_chunk']:>4}, B={r['colo_b_dec']:>2}, ITL={r['colo_itl_ms']:>4.1f}ms, "
              f"{r['colo_rps_per_gpu']:.4f} rps/GPU ({r['colo_out_tok_s_gpu']:>5.1f} out/s/GPU) | "
              f"PD({r['pd_split']}): B={r['pd_b_dec']:>2}, ITL={r['pd_itl_ms']:>4.1f}ms, "
              f"{r['pd_rps_per_gpu']:.4f} rps/GPU ({r['pd_out_tok_s_gpu']:>5.1f} out/s/GPU) -> {r['pd_vs_colo']:.2f}x")
    cs = gp["crossover_short"]
    print(f"  Crossover (256/256 short, 2xTP4=8 GPUs): Colo={cs['colo_2inst_rps']} rps vs PD(1P:1D)={cs['pd_1p1d_rps']} rps (P idle {cs['p_idle_pct']}%)")

    het = heterogeneous_gpu_economics()
    print(f"\n=== 4. Heterogeneous GPU P/D Economics (1:2 CoT {het['s_in']}/{het['l_out']}, TPOT<={het['tpot_slo_ms']}ms) ===")
    for r in het["rows"]:
        print(f"  {r['label']:<32} | D_KV={r['d_kv_gib']:>6.2f} GiB, B={r['d_b_opt']:>3} ({r['d_step_ms']:>4.1f}ms), "
              f"R_D={r['r_d_gpu']:>5.1f} tok/s/GPU | P%={r['opt_p_share_pct']:>4.1f}% | "
              f"${r['usd_per_1m_out']:.3f}/1M out ({r['cost_vs_base_pct']:+5.1f}%), {r['wh_per_1m_out']:>6.1f} Wh/1M out")

    fm = failure_and_quarantine_math()
    print(f"\n=== 5. Failure Math: WAITING_FOR_REMOTE_KVS Leak vs Deferred Release (Pool={fm['kv_total_gib']} GiB, 8K={fm['req_8k_gib']} GiB) ===")
    for r in fm["leak_rows"]:
        print(f"  fail={r['fail_rate_pct']:>4.1f}% ({r['stuck_per_min']:>4.1f}/min): leak={r['leak_gib_per_min']:>5.2f} GiB/min -> "
              f"80% in {r['mins_to_80pct']:>5.1f} min, 100% in {r['mins_to_100pct']:>5.1f} min")
    print(f"  Deferred Release quarantine (@2% abort, 4 rps, 8K): healthy(50ms)={fm['quarantine_healthy_gib']} GiB ({fm['quarantine_healthy_pct']}%), "
          f"worst-case timeout(30s)={fm['quarantine_timeout_gib']} GiB ({fm['quarantine_timeout_pct']}%)")

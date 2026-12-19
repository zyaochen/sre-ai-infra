#!/usr/bin/env python3
"""Reproducible arithmetic & statistical models for AI-28 (MoE Expert Parallelism SRE).

Covers:
1. MoE model taxonomy & HBM feasibility (DeepSeek-V3/R1 671B-A37B, Qwen3-235B-A22B,
   Mixtral-8x22B 141B-A39B) on H100 SXM 80GB & H200 SXM 141GB.
2. Zipf routing skew & straggler barrier amplification across E=256 experts (DeepSeek-V3/R1:
   61 layers = 3 dense + 58 MoE, hidden=7168, routed d_ff=2048, top-k=8, 1 shared expert):
   - Water-filling top-k expert selection probabilities under Zipf(alpha) for alpha in [0, 1.2];
   - Max-to-mean rank load ratio (static random vs LPT static) across EP in {8, 32, 64, 128, 256};
   - Capacity factor (CF in {1.0, 1.25, 1.5, 2.0, inf}) token-drop rate vs dropless barrier inflation.
3. All-to-All Dispatch & Combine communication math:
   - Intra-node NVLink 4.0 (900 GB/s bidir = 450 GB/s unidir) vs inter-node 400G IB RDMA (50 GB/s);
   - Flat All-to-All vs Hierarchical Dedup vs DeepSeek-V3 M=4 node-limited routing traffic;
   - DeepEP Low-Latency IBGDA vs DeepEP Normal vs generic NCCL All-to-All across batch sizes;
   - Two-Batch Overlap (TBO / DualPipe microbatching) communication-computation hiding & skew breakdown.
4. EPLB (Expert Parallelism Load Balancer) & redundant expert replication:
   - Greedy D'Hondt-style replica allocation + slot-capped LPT GPU packing for R in {0, 16, 32, 64};
   - HBM weight tax (2.379 GiB/expert across 58 MoE layers in FP8) vs MLA KV pool trade-off;
   - Decode ITL P99 reduction at B_rank=128, background migration cost, and hysteresis U-curve.
5. Failure modes, blast radius & degraded EP elasticity:
   - Synchronous EP group MTBF, monthly availability, and single-rank 400G->100G NIC straggler impact;
   - Section 5.4 illustrative 64-GPU (EP=64) compound incident simulation (Zipf spike + 1/64 IB degrade).

Standard library only. All numbers cited in AI-28 prose and figures come from this script.
Run:
  python3 calc/28.py            # full human-readable engineering tables
  python3 calc/28.py --selftest # invariant checks
  python3 calc/28.py --json     # machine-readable JSON dump
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import asdict, dataclass

# ---------------------------------------------------------------------------
# Constants: DeepSeek-V3/R1, Qwen3-235B-A22B, Mixtral-8x22B & H100/H200 Cluster
# ---------------------------------------------------------------------------
DEEPSEEK_V3 = {
    "name": "DeepSeek-V3 / R1",
    "total_params_b": 671.0,
    "active_params_b": 37.0,
    "total_layers": 61,
    "dense_layers": 3,
    "moe_layers": 58,
    "hidden_size": 7168,
    "moe_intermediate_size": 2048,
    "num_routed_experts": 256,
    "top_k": 8,
    "num_shared_experts": 1,
    "node_limit_m": 4,
    # 3 SwiGLU projections per routed expert per layer: 3 * 7168 * 2048 = 44,040,192
    "params_per_expert_layer": 3 * 7168 * 2048,
    # Across 58 MoE layers: 2,554,331,136 params -> 2.3789 GiB FP8, 4.7578 GiB BF16
    "params_per_expert_total": 58 * 3 * 7168 * 2048,
    # FP8 dispatch payload per token-expert pair: H * 1B + (H/128) * 4B block scales = 7,392 B
    "dispatch_bytes_fp8": 7168 + (7168 // 128) * 4,
    # BF16 combine payload per token-expert pair: H * 2B = 14,336 B
    "combine_bytes_bf16": 7168 * 2,
    # Replicated non-routed weights per GPU (MLA + 1 shared expert + 3 dense + embed/lm_head, FP8/BF16 mixed)
    "replicated_weights_gib": 16.50,
    # MLA compressed KV cache per token across 61 layers (512 latent + 64 RoPE = 576 dims, BF16 = 1,152 B/layer)
    "mla_kv_bytes_per_tok": 61 * (512 + 64) * 2,  # 70,272 B = 68.625 KiB/tok
}

MOE_MODELS_COMPARE = [
    {
        "model": "Mixtral-8x22B",
        "total_b": 141.0,
        "active_b": 39.0,
        "moe_layers": 56,
        "experts": 8,
        "top_k": 2,
        "shared": 0,
        "hidden": 6144,
        "d_ff_moe": 16384,
        "typical_ep": "EP=8 (单机 NVLink)",
    },
    {
        "model": "Qwen3-235B-A22B",
        "total_b": 235.0,
        "active_b": 22.0,
        "moe_layers": 94,
        "experts": 128,
        "top_k": 8,
        "shared": 0,
        "hidden": 4096,
        "d_ff_moe": 1536,
        "typical_ep": "EP=8~32 (1~4 机)",
    },
    {
        "model": "DeepSeek-V3 / R1",
        "total_b": 671.0,
        "active_b": 37.0,
        "moe_layers": 58,
        "experts": 256,
        "top_k": 8,
        "shared": 1,
        "hidden": 7168,
        "d_ff_moe": 2048,
        "typical_ep": "EP=32~320 (4~40 机)",
    },
]

H100_CLUSTER = {
    "gpus_per_node": 8,
    "hbm_gib": 80.0,
    "hbm_usable_gib": 72.0,          # 90% memory utilization (aligned with AI-09/AI-23)
    "runtime_overhead_gib": 4.0,     # CUDA context + activations + comm buffers -> 68.0 GiB net
    "h200_net_gib": 122.0,           # H200 141GB * 0.90 - 4.9 GiB runtime
    "fp8_dense_tflops": 1979.0,
    "hbm_bw_gb_s": 3350.0,           # 3.35 TB/s
    "eff_hbm_bw_gb_s": 2345.0,       # 70% effective bandwidth
    "eff_fp8_tflops": 791.6,         # 40% effective MFU for small-M grouped MoE FP8 GEMM
    # Interconnects
    "nvlink_bidir_gb_s": 900.0,      # NVLink 4.0 bidirectional per GPU
    "nvlink_unidir_gb_s": 450.0,     # unidirectional per GPU
    "nvlink_eff_gb_s": 360.0,        # 80% effective unidirectional
    "ib_nic_gbps": 400.0,            # 400 Gbps NDR InfiniBand (1 NIC/GPU)
    "ib_unidir_gb_s": 50.0,          # 50 GB/s raw unidirectional
    "ib_deepep_eff_gb_s": 44.0,      # ~88% effective with DeepEP IBGDA / RDMA
    "ib_nccl_eff_gb_s": 34.0,        # ~68% effective with generic NCCL All-to-All on small batches
    # Base fixed latencies per collective op (us)
    "lat_nvlink_us": 8.0,
    "lat_deepep_ll_us": 18.0,        # IBGDA direct GPU-initiated RDMA low-latency hook
    "lat_deepep_norm_us": 36.0,      # Normal mode (higher throughput, higher setup)
    "lat_nccl_a2a_us": 58.0,         # Standard NCCL proxy-thread All-to-All latency
}

EXPERT_FP8_GIB = DEEPSEEK_V3["params_per_expert_total"] / (1024 ** 3)  # 2.37890625 GiB


def model_footprint_summary() -> list[dict]:
    """Compare per-expert FP8 footprint and total routed-expert HBM across 3 MoE families."""
    out = []
    for m in MOE_MODELS_COMPARE:
        p_per_exp = m["moe_layers"] * 3 * m["hidden"] * m["d_ff_moe"]
        exp_fp8_gib = p_per_exp / (1024 ** 3)
        all_fp8_gib = exp_fp8_gib * m["experts"]
        out.append({
            "model": m["model"],
            "experts": m["experts"],
            "top_k": m["top_k"],
            "moe_layers": m["moe_layers"],
            "expert_fp8_gib": round(exp_fp8_gib, 3),
            "all_experts_fp8_gib": round(all_fp8_gib, 1),
            "typical_ep": m["typical_ep"],
        })
    return out


# ---------------------------------------------------------------------------
# 1. Zipf Routing Skew, Straggler Barrier & Capacity Factor Trade-Off
# ---------------------------------------------------------------------------
def zipf_topk_probabilities(
    num_experts: int = 256,
    top_k: int = 8,
    alpha: float = 0.8,
) -> list[float]:
    """Compute per-expert selection probability q_i in (0, 1] with sum(q_i) = top_k.

    Uses exact water-filling normalization q_i = min(1.0, c * i^(-alpha)) so no single
    token can select the same expert more than once while preserving Zipf(alpha) power-law
    tail ratios among unsaturated experts.
    """
    if alpha <= 0.0:
        return [top_k / num_experts] * num_experts
    raw = [(i + 1) ** (-alpha) for i in range(num_experts)]
    lo, hi = 0.0, float(top_k) / min(raw)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = sum(min(1.0, mid * w) for w in raw)
        if s < top_k:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi)
    return [min(1.0, c * w) for w in raw]


def lpt_pack_slots(slot_loads: list[float], num_gpus: int, max_slots_per_gpu: int | None = None) -> list[float]:
    """Longest Processing Time first (LPT) greedy packing onto num_gpus (with optional slot cap)."""
    gpu_loads = [0.0] * num_gpus
    gpu_counts = [0] * num_gpus
    for load in sorted(slot_loads, reverse=True):
        best_g = -1
        best_val = float("inf")
        for g in range(num_gpus):
            if max_slots_per_gpu is not None and gpu_counts[g] >= max_slots_per_gpu:
                continue
            if gpu_loads[g] < best_val:
                best_val = gpu_loads[g]
                best_g = g
        gpu_loads[best_g] += load
        gpu_counts[best_g] += 1
    return gpu_loads


def zipf_routing_skew_analysis(
    alphas: tuple[float, ...] = (0.0, 0.4, 0.6, 0.8, 1.0, 1.2),
    ep_sizes: tuple[int, ...] = (8, 32, 64, 128, 256),
    trials: int = 1000,
    seed: int = 202628,
) -> dict:
    """Quantify max-to-mean rank load ratio across Zipf skew alpha and EP size."""
    E = DEEPSEEK_V3["num_routed_experts"]
    k = DEEPSEEK_V3["top_k"]
    rng = random.Random(seed)
    rows = []

    for alpha in alphas:
        probs = zipf_topk_probabilities(E, k, alpha)
        top1_share_pct = probs[0] / k * 100.0
        top8_share_pct = sum(probs[:8]) / k * 100.0
        mean_expert = k / E  # 0.03125
        expert_max_to_mean = probs[0] / mean_expert

        ep_map = {}
        for ep in ep_sizes:
            per_gpu = E // ep
            mean_rank = k / ep
            lpt_loads = lpt_pack_slots(probs, ep, max_slots_per_gpu=per_gpu)
            lpt_rho = max(lpt_loads) / mean_rank

            if alpha == 0.0 or ep == E:
                rand_rho = lpt_rho
            else:
                local_rng = random.Random(seed + int(round(alpha * 1000)) * 1009 + ep)
                acc_rho = 0.0
                idx = list(range(E))
                for _ in range(trials):
                    local_rng.shuffle(idx)
                    max_l = 0.0
                    for g in range(ep):
                        s = 0.0
                        base = g * per_gpu
                        for j in range(per_gpu):
                            s += probs[idx[base + j]]
                        if s > max_l:
                            max_l = s
                    acc_rho += max_l / mean_rank
                rand_rho = acc_rho / trials

            ep_map[str(ep)] = {
                "random_rho": round(rand_rho, 2),
                "lpt_rho": round(lpt_rho, 2),
            }

        rows.append({
            "alpha": alpha,
            "q1": round(probs[0], 4),
            "top1_share_pct": round(top1_share_pct, 2),
            "top8_share_pct": round(top8_share_pct, 1),
            "expert_max_to_mean": round(expert_max_to_mean, 2),
            "by_ep": ep_map,
        })

    return {"E": E, "top_k": k, "rows": rows}


def capacity_factor_tradeoff(
    alphas: tuple[float, ...] = (0.0, 0.6, 0.8, 1.0, 1.2),
    cfs: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0),
) -> list[dict]:
    """Compute token-drop fraction under fixed expert capacity factor CF vs dropless inflation."""
    E = DEEPSEEK_V3["num_routed_experts"]
    k = DEEPSEEK_V3["top_k"]
    mu = k / E
    out = []
    for alpha in alphas:
        probs = zipf_topk_probabilities(E, k, alpha)
        dropless_expert_rho = max(probs) / mu
        drops = {}
        for cf in cfs:
            cap = cf * mu
            dropped = sum(max(0.0, p - cap) for p in probs)
            drops[f"CF={cf}"] = round(dropped / k * 100.0, 2)
        out.append({
            "alpha": alpha,
            "dropless_expert_rho": round(dropless_expert_rho, 2),
            "drop_pct": drops,
        })
    return out


# ---------------------------------------------------------------------------
# 2. All-to-All Dispatch & Combine Communication Math + Dual-Microbatch TBO
# ---------------------------------------------------------------------------
def hierarchical_routing_traffic(
    ep_sizes: tuple[int, ...] = (8, 32, 64, 128, 256),
    m_cap: int = 4,
) -> list[dict]:
    """Compare cross-node IB bytes per token: Flat vs Hierarchical Dedup vs M=4 Node-Limited."""
    k = DEEPSEEK_V3["top_k"]
    roundtrip_b = DEEPSEEK_V3["dispatch_bytes_fp8"] + DEEPSEEK_V3["combine_bytes_bf16"]  # 21,728 B
    rows = []
    for ep in ep_sizes:
        n_nodes = max(1, ep // H100_CLUSTER["gpus_per_node"])
        if n_nodes == 1:
            flat_copies = 0.0
            dedup_copies = 0.0
            mcap_copies = 0.0
        else:
            flat_copies = k * (1.0 - 1.0 / n_nodes)
            dedup_copies = (n_nodes - 1.0) * (1.0 - (1.0 - 1.0 / n_nodes) ** k)
            m_eff = min(m_cap, n_nodes)
            mcap_copies = m_eff * (1.0 - 1.0 / n_nodes) * (1.0 - (1.0 - 1.0 / m_eff) ** k)

        save_vs_flat = 0.0 if flat_copies == 0 else (1.0 - mcap_copies / flat_copies) * 100.0
        save_vs_dedup = 0.0 if dedup_copies == 0 else (1.0 - mcap_copies / dedup_copies) * 100.0
        rows.append({
            "EP": ep,
            "nodes": n_nodes,
            "flat_ib_copies": round(flat_copies, 2),
            "dedup_ib_copies": round(dedup_copies, 2),
            "m4_ib_copies": round(mcap_copies, 2),
            "flat_kib_per_tok": round(flat_copies * roundtrip_b / 1024.0, 1),
            "dedup_kib_per_tok": round(dedup_copies * roundtrip_b / 1024.0, 1),
            "m4_kib_per_tok": round(mcap_copies * roundtrip_b / 1024.0, 1),
            "ib_reduction_vs_flat_pct": round(save_vs_flat, 1),
            "ib_reduction_vs_dedup_pct": round(save_vs_dedup, 1),
        })
    return rows


def moe_layer_latency_us(
    b_rank: int,
    ep: int,
    rho_max: float = 1.0,
    comm_mode: str = "deepep_ll",   # "deepep_ll" | "deepep_norm" | "nccl"
    node_cap_m: int = 4,
    ib_bw_scale: float = 1.0,
    tbo: bool = False,
    slots_per_gpu: int | None = None,
) -> dict:
    """Single MoE layer Decode latency (us) decomposed into Attention/Shared, Routed FFN, Dispatch, Combine."""
    E = DEEPSEEK_V3["num_routed_experts"]
    k = DEEPSEEK_V3["top_k"]
    n_nodes = max(1, ep // H100_CLUSTER["gpus_per_node"])
    slots = slots_per_gpu if slots_per_gpu is not None else max(1, E // ep)

    # 1. MLA Attention + 1 Shared Expert compute (local DP rank, 4K context)
    attn_shared_bytes = 90e6 + b_rank * 4096 * 1152.0
    attn_shared_flops = 2.0 * (90e6) * b_rank + 4.0 * b_rank * 4096 * 576 * 16
    t_attn_shared_us = max(
        attn_shared_bytes / (H100_CLUSTER["eff_hbm_bw_gb_s"] * 1e9) * 1e6,
        attn_shared_flops / (H100_CLUSTER["eff_fp8_tflops"] * 1e12) * 1e6,
    ) + 25.0

    # 2. Routed Expert Grouped GEMM on the hottest rank
    tokens_hot = b_rank * k * rho_max
    active_slots = min(float(slots), max(1.0, tokens_hot))
    w_routed_bytes = active_slots * DEEPSEEK_V3["params_per_expert_layer"] * 1.0
    flops_routed = 2.0 * DEEPSEEK_V3["params_per_expert_layer"] * tokens_hot
    t_routed_us = max(
        w_routed_bytes / (H100_CLUSTER["eff_hbm_bw_gb_s"] * 1e9) * 1e6,
        flops_routed / (H100_CLUSTER["eff_fp8_tflops"] * 1e12) * 1e6,
    ) + 15.0

    # 3. All-to-All Dispatch (FP8) & Combine (BF16)
    if comm_mode == "deepep_ll":
        ib_bw = H100_CLUSTER["ib_deepep_eff_gb_s"] * ib_bw_scale
        base_lat = H100_CLUSTER["lat_deepep_ll_us"]
    elif comm_mode == "deepep_norm":
        ib_bw = (H100_CLUSTER["ib_deepep_eff_gb_s"] + 2.0) * ib_bw_scale
        base_lat = H100_CLUSTER["lat_deepep_norm_us"]
    elif comm_mode == "nccl":
        ib_bw = H100_CLUSTER["ib_nccl_eff_gb_s"] * ib_bw_scale
        base_lat = H100_CLUSTER["lat_nccl_a2a_us"]
    else:
        raise ValueError(f"Unknown comm_mode: {comm_mode}")

    nv_bw = H100_CLUSTER["nvlink_eff_gb_s"]
    disp_b = DEEPSEEK_V3["dispatch_bytes_fp8"]
    comb_b = DEEPSEEK_V3["combine_bytes_bf16"]

    if n_nodes == 1:
        nv_copies = k * (1.0 - 1.0 / ep) * rho_max
        t_disp_us = H100_CLUSTER["lat_nvlink_us"] + (b_rank * nv_copies * disp_b) / (nv_bw * 1e9) * 1e6
        t_comb_us = H100_CLUSTER["lat_nvlink_us"] + (b_rank * nv_copies * comb_b) / (nv_bw * 1e9) * 1e6
    else:
        m_eff = min(node_cap_m, n_nodes)
        ib_copies_base = m_eff * (1.0 - 1.0 / n_nodes) * (1.0 - (1.0 - 1.0 / m_eff) ** k)
        ib_copies_hot = ib_copies_base * rho_max
        nv_copies_hot = k * rho_max

        t_disp_ib = base_lat + (b_rank * ib_copies_hot * disp_b) / (ib_bw * 1e9) * 1e6
        t_disp_nv = H100_CLUSTER["lat_nvlink_us"] + (b_rank * nv_copies_hot * disp_b) / (nv_bw * 1e9) * 1e6
        t_disp_us = max(t_disp_ib, t_disp_nv) + 0.25 * min(t_disp_ib, t_disp_nv)

        t_comb_ib = base_lat + (b_rank * ib_copies_hot * comb_b) / (ib_bw * 1e9) * 1e6
        t_comb_nv = H100_CLUSTER["lat_nvlink_us"] + (b_rank * nv_copies_hot * comb_b) / (nv_bw * 1e9) * 1e6
        t_comb_us = max(t_comb_ib, t_comb_nv) + 0.25 * min(t_comb_ib, t_comb_nv)

    t_comp_us = t_attn_shared_us + t_routed_us
    t_comm_us = t_disp_us + t_comb_us

    if not tbo:
        t_total_us = t_comp_us + t_comm_us
        overlap_saved_pct = 0.0
    else:
        t_comp_tbo = t_comp_us * 1.10
        t_comm_tbo = t_comm_us * 1.05
        t_total_us = max(t_comp_tbo, t_comm_tbo) + 18.0
        overlap_saved_pct = max(0.0, (1.0 - t_total_us / (t_comp_us + t_comm_us)) * 100.0)

    # Full 61-layer Decode step ITL (ms): 58 MoE layers + 3 dense layers (~160 us each) + lm_head (~220 us)
    dense_and_head_ms = (3 * 160.0 + 220.0) / 1000.0
    itl_ms = (58.0 * t_total_us) / 1000.0 + dense_and_head_ms
    tps_per_gpu = (b_rank * 1000.0) / itl_ms
    tps_group = tps_per_gpu * ep

    return {
        "b_rank": b_rank,
        "ep": ep,
        "rho_max": round(rho_max, 2),
        "comm_mode": comm_mode,
        "tbo": tbo,
        "t_attn_shared_us": round(t_attn_shared_us, 1),
        "t_routed_us": round(t_routed_us, 1),
        "t_disp_us": round(t_disp_us, 1),
        "t_comb_us": round(t_comb_us, 1),
        "t_comp_us": round(t_comp_us, 1),
        "t_comm_us": round(t_comm_us, 1),
        "t_layer_us": round(t_total_us, 1),
        "comm_share_pct": round(t_comm_us / (t_comp_us + t_comm_us) * 100.0, 1),
        "overlap_saved_pct": round(overlap_saved_pct, 1),
        "itl_ms": round(itl_ms, 2),
        "tps_per_gpu": round(tps_per_gpu, 1),
        "tps_group": round(tps_group, 1),
    }


def comm_and_tbo_sweep() -> dict:
    """Compare DeepEP LL vs DeepEP Normal vs NCCL and Serial vs TBO on EP=64."""
    batch_rows = []
    for b in (8, 16, 32, 64, 128, 256):
        ll = moe_layer_latency_us(b, ep=64, rho_max=1.0, comm_mode="deepep_ll", tbo=False)
        norm = moe_layer_latency_us(b, ep=64, rho_max=1.0, comm_mode="deepep_norm", tbo=False)
        ll_tbo = moe_layer_latency_us(b, ep=64, rho_max=1.0, comm_mode="deepep_ll", tbo=True)
        nccl = moe_layer_latency_us(b, ep=64, rho_max=1.0, comm_mode="nccl", tbo=False)
        nv_ep8 = moe_layer_latency_us(b, ep=8, rho_max=1.0, comm_mode="deepep_ll", tbo=False)
        batch_rows.append({
            "b_rank": b,
            "ep8_nvlink_itl_ms": nv_ep8["itl_ms"],
            "ep64_nccl_itl_ms": nccl["itl_ms"],
            "ep64_deepep_norm_itl_ms": norm["itl_ms"],
            "ep64_deepep_ll_itl_ms": ll["itl_ms"],
            "ep64_deepep_tbo_itl_ms": ll_tbo["itl_ms"],
            "ep64_comm_us": ll["t_comm_us"],
            "ep64_comp_us": ll["t_comp_us"],
            "tbo_speedup": round(ll["itl_ms"] / ll_tbo["itl_ms"], 2),
            "deepep_vs_nccl_speedup": round(nccl["itl_ms"] / ll["itl_ms"], 2),
            "tbo_tps_per_gpu": ll_tbo["tps_per_gpu"],
        })

    skew_rows = []
    for rho in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        ser = moe_layer_latency_us(128, ep=64, rho_max=rho, comm_mode="deepep_ll", tbo=False)
        tbo = moe_layer_latency_us(128, ep=64, rho_max=rho, comm_mode="deepep_ll", tbo=True)
        skew_rows.append({
            "rho_max": rho,
            "serial_itl_ms": ser["itl_ms"],
            "tbo_itl_ms": tbo["itl_ms"],
            "t_comp_us": ser["t_comp_us"],
            "t_comm_us": ser["t_comm_us"],
            "tbo_tps_per_gpu": tbo["tps_per_gpu"],
            "tbo_speedup_vs_serial": round(ser["itl_ms"] / tbo["itl_ms"], 2),
        })

    return {"batch_sweep_ep64": batch_rows, "tbo_skew_breakdown_b128": skew_rows}


# ---------------------------------------------------------------------------
# 3. EPLB (Expert Parallelism Load Balancer) & Redundant Expert Replication
# ---------------------------------------------------------------------------
def eplb_allocate_and_pack(
    probs: list[float],
    ep: int,
    redundant_slots: int,
) -> dict:
    """DeepSeek EPLB-style replica allocation + slot-capped LPT GPU packing."""
    E = len(probs)
    counts = [1] * E
    for _ in range(redundant_slots):
        best_i = max(range(E), key=lambda i: probs[i] / counts[i])
        counts[best_i] += 1

    slot_loads = []
    for i in range(E):
        per_slot = probs[i] / counts[i]
        slot_loads.extend([per_slot] * counts[i])

    total_slots = E + redundant_slots
    cap_per_gpu = math.ceil(total_slots / ep)
    gpu_loads = lpt_pack_slots(slot_loads, ep, max_slots_per_gpu=cap_per_gpu)
    mean_gpu = sum(probs) / ep
    rho_max = max(gpu_loads) / mean_gpu
    return {
        "total_slots": total_slots,
        "slots_per_gpu": cap_per_gpu,
        "max_replicas_hot1": counts[0],
        "replicated_experts": sum(1 for c in counts if c > 1),
        "rho_max": round(rho_max, 3),
    }


def eplb_replication_analysis(
    ep_list: tuple[int, ...] = (32, 64),
    r_list: tuple[int, ...] = (0, 16, 32, 64),
    alpha: float = 1.0,
    b_rank: int = 128,
) -> dict:
    """Evaluate HBM tax, remaining KV pool, rho_max, and Decode ITL P99 under EPLB.

    Evaluated at B_rank=128 (high-throughput Decode batching) and Zipf alpha=1.0 so both
    expert Grouped GEMM and All-to-All communication directly reflect rho_max reduction.
    """
    E = DEEPSEEK_V3["num_routed_experts"]
    k = DEEPSEEK_V3["top_k"]
    probs = zipf_topk_probabilities(E, k, alpha)
    net_hbm = H100_CLUSTER["hbm_usable_gib"] - H100_CLUSTER["runtime_overhead_gib"]  # 68.0 GiB
    rep_w = DEEPSEEK_V3["replicated_weights_gib"]  # 16.50 GiB
    kv_per_4k_req_gib = 4096 * DEEPSEEK_V3["mla_kv_bytes_per_tok"] / (1024 ** 3)  # 0.268 GiB/4K req

    skew_ref = zipf_routing_skew_analysis(alphas=(alpha,), ep_sizes=ep_list, trials=1000)["rows"][0]["by_ep"]

    results = {}
    for ep in ep_list:
        base_slots = E // ep
        base_routed_gib = base_slots * EXPERT_FP8_GIB
        base_kv_gib = net_hbm - rep_w - base_routed_gib
        rand_rho = skew_ref[str(ep)]["random_rho"]
        rand_perf = moe_layer_latency_us(
            b_rank, ep=ep, rho_max=rand_rho, comm_mode="deepep_ll", tbo=True, slots_per_gpu=base_slots
        )

        rows = [{
            "policy": "静态随机 (无 EPLB)",
            "R": 0,
            "slots_per_gpu": base_slots,
            "routed_w_gib": round(base_routed_gib, 2),
            "extra_hbm_gib": 0.0,
            "kv_pool_gib": round(base_kv_gib, 2),
            "kv_loss_pct": 0.0,
            "max_4k_reqs_per_gpu": int(base_kv_gib / kv_per_4k_req_gib),
            "max_replicas_hot1": 1,
            "rho_max": round(rand_rho, 2),
            "itl_ms": rand_perf["itl_ms"],
            "tps_per_gpu": rand_perf["tps_per_gpu"],
            "gain_vs_static_pct": 0.0,
        }]

        for r in r_list:
            plan = eplb_allocate_and_pack(probs, ep, r)
            slots = plan["slots_per_gpu"]
            routed_gib = slots * EXPERT_FP8_GIB
            extra_gib = routed_gib - base_routed_gib
            kv_gib = net_hbm - rep_w - routed_gib
            kv_loss_pct = (1.0 - kv_gib / base_kv_gib) * 100.0
            perf = moe_layer_latency_us(
                b_rank, ep=ep, rho_max=plan["rho_max"], comm_mode="deepep_ll", tbo=True, slots_per_gpu=slots
            )
            gain_pct = (perf["tps_per_gpu"] / rand_perf["tps_per_gpu"] - 1.0) * 100.0
            rows.append({
                "policy": f"EPLB R={r}" if r > 0 else "EPLB 仅重排 (R=0)",
                "R": r,
                "slots_per_gpu": slots,
                "routed_w_gib": round(routed_gib, 2),
                "extra_hbm_gib": round(extra_gib, 2),
                "kv_pool_gib": round(kv_gib, 2),
                "kv_loss_pct": round(kv_loss_pct, 1),
                "max_4k_reqs_per_gpu": int(kv_gib / kv_per_4k_req_gib),
                "max_replicas_hot1": plan["max_replicas_hot1"],
                "rho_max": round(plan["rho_max"], 2),
                "itl_ms": perf["itl_ms"],
                "tps_per_gpu": perf["tps_per_gpu"],
                "gain_vs_static_pct": round(gain_pct, 1),
            })

        results[f"EP={ep}"] = rows

    return {
        "alpha": alpha,
        "b_rank": b_rank,
        "expert_fp8_gib": round(EXPERT_FP8_GIB, 3),
        "mla_4k_req_gib": round(kv_per_4k_req_gib, 3),
        "by_ep": results,
    }


def eplb_rebalance_dynamics() -> list[dict]:
    """Model EPLB background migration cost vs stale-skew penalty across rebalance intervals.

    Moving 1 expert (2.554 GB FP8 across 58 layers) over throttled background RDMA (8 GB/s)
    takes ~319.3 ms (vs 51.1 ms over throttled 50 GB/s intra-node NVLink).
    A typical cluster-wide rebalance swaps K_swap=16 experts (~5.11 s throttled transfer at
    ~20% link contention -> 1.02 s equivalent stall) plus 0.48 s atomic routing-table barrier
    & CUDA Graph table refresh (~1.50 s effective compute-equivalent cost per rebalance event).
    Short windows (<120 s) also suffer noise-induced spurious swap churn.
    """
    bytes_per_expert_gb = DEEPSEEK_V3["params_per_expert_total"] / 1e9  # 2.5543 GB
    bg_rdma_gb_s = 8.0
    bg_nvlink_gb_s = 50.0
    t_expert_rdma_ms = (bytes_per_expert_gb / bg_rdma_gb_s) * 1000.0   # 319.3 ms
    t_expert_nvlink_ms = (bytes_per_expert_gb / bg_nvlink_gb_s) * 1000.0  # 51.1 ms

    k_swap = 16
    transfer_s = k_swap * t_expert_rdma_ms / 1000.0  # 5.11 s
    equiv_loss_s = 0.20 * transfer_s + 0.48  # 1.50 s equivalent stall per rebalance

    rows = []
    for interval_s, churn_mult, note in [
        (30, 2.2, "高频震荡（噪声误触发）"),
        (60, 1.5, "偏激进（轻度抖动）"),
        (180, 1.1, "快响应推荐下界"),
        (300, 1.0, "生产稳态最优点"),
        (600, 1.0, "慢漂移区间"),
        (1800, 1.0, "严重滞后（热点失配久）"),
    ]:
        mig_overhead_pct = (equiv_loss_s * churn_mult / interval_s) * 100.0
        # Illustrative topic-drift stale skew: 14% * (1 - exp(-interval_s / 1800)) * 0.5
        stale_skew_pct = 14.0 * (1.0 - math.exp(-interval_s / 1800.0)) * 0.5
        total_loss_pct = mig_overhead_pct + stale_skew_pct
        rows.append({
            "interval_s": interval_s,
            "expert_rdma_ms": round(t_expert_rdma_ms, 1),
            "expert_nvlink_ms": round(t_expert_nvlink_ms, 1),
            "swap16_transfer_s": round(transfer_s, 2),
            "mig_overhead_pct": round(mig_overhead_pct, 2),
            "stale_skew_pct": round(stale_skew_pct, 2),
            "total_loss_pct": round(total_loss_pct, 2),
            "assessment": note,
        })
    return rows


# ---------------------------------------------------------------------------
# 4. Blast Radius, Availability & Single-Rank Straggler Waste
# ---------------------------------------------------------------------------
def ep_blast_radius_and_availability(
    gpu_mtbf_hr: float = 5000.0,
    mttr_min: float = 15.0,
    ep_sizes: tuple[int, ...] = (8, 32, 64, 128, 256),
) -> list[dict]:
    """Compute synchronous EP group MTBF, monthly failure count, availability & straggler waste."""
    mttr_hr = mttr_min / 60.0
    hours_per_month = 720.0
    rows = []
    for ep in ep_sizes:
        group_mtbf_hr = gpu_mtbf_hr / ep
        failures_per_month = hours_per_month / group_mtbf_hr
        downtime_min_month = failures_per_month * mttr_min
        avail_pct = (group_mtbf_hr / (group_mtbf_hr + mttr_hr)) * 100.0
        healthy_gpu_wasted_pct = ((ep - 1) / ep) * 100.0

        # Impact of 1 GPU NIC degrading 400G -> 100G (ib_bw_scale=0.25) at B_rank=64, rho=1.2
        ok = moe_layer_latency_us(64, ep=ep, rho_max=1.2, comm_mode="deepep_ll", tbo=True, ib_bw_scale=1.0)
        deg = moe_layer_latency_us(64, ep=ep, rho_max=1.2, comm_mode="deepep_ll", tbo=True, ib_bw_scale=0.25)
        itl_inflate = deg["itl_ms"] / ok["itl_ms"]

        routed_gib = (256 // ep) * EXPERT_FP8_GIB
        total_w_gib = routed_gib + DEEPSEEK_V3["replicated_weights_gib"]
        fits_h100 = total_w_gib < (H100_CLUSTER["hbm_usable_gib"] - H100_CLUSTER["runtime_overhead_gib"])

        rows.append({
            "EP": ep,
            "nodes": max(1, ep // 8),
            "fits_h100_80g": fits_h100,
            "total_w_gib_gpu": round(total_w_gib, 1),
            "group_mtbf_hr": round(group_mtbf_hr, 1),
            "group_mtbf_days": round(group_mtbf_hr / 24.0, 2),
            "failures_per_month": round(failures_per_month, 2),
            "downtime_min_month": round(downtime_min_month, 1),
            "availability_pct": round(avail_pct, 3),
            "healthy_gpu_wasted_pct": round(healthy_gpu_wasted_pct, 1),
            "itl_ok_ms": ok["itl_ms"],
            "itl_1nic_100g_ms": deg["itl_ms"],
            "itl_inflate_x": round(itl_inflate, 2),
        })
    return rows


# ---------------------------------------------------------------------------
# 5. Section 5.4 Illustrative Compound Incident (64xH100 DeepSeek-V3 FP8)
# ---------------------------------------------------------------------------
@dataclass
class IncidentPhase:
    phase: str
    ep: int
    active_gpus: int
    alpha: float
    rho_max: float
    ib_bw_scale: float
    tbo: bool
    itl_p50_ms: float
    itl_p99_ms: float
    cluster_tps: float
    eff_util_pct: float
    slo_ok: bool


def incident_5_4_simulation() -> list[IncidentPhase]:
    """64xH100 (8 nodes) DeepSeek-V3 FP8 Decode (B_rank=64, ITL P99 SLO=50 ms) across 4 phases."""
    probs_t1 = zipf_topk_probabilities(256, 8, 0.45)
    plan_t1 = eplb_allocate_and_pack(probs_t1, ep=64, redundant_slots=64)

    probs_t2 = zipf_topk_probabilities(256, 8, 1.05)
    skew_t2 = zipf_routing_skew_analysis(alphas=(1.05,), ep_sizes=(64,), trials=1000)["rows"][0]["by_ep"]["64"]["random_rho"]

    plan_t4 = eplb_allocate_and_pack(probs_t2, ep=32, redundant_slots=32)

    specs = [
        ("T1 稳态均衡 (EP=64 + EPLB R=64)", 64, 64, 0.45, plan_t1["rho_max"], 1.0, True, 5, 1.15),
        ("T2 热点爆发 (α=1.05, EPLB 暂停)", 64, 64, 1.05, skew_t2, 1.0, True, 5, 1.32),
        ("T3 叠加单网卡降速 (1/64 IB 400G→100G)", 64, 64, 1.05, skew_t2, 0.25, True, 5, 1.45),
        ("T4 隔离坏节点 + 降级 2×EP=32 (EPLB R=32)", 32, 64, 1.05, plan_t4["rho_max"], 1.0, True, 9, 1.18),
    ]

    base_ref_tps = None
    out = []
    for name, ep, total_gpus, alpha, rho, ib_sc, tbo, slots, p99_mult in specs:
        res = moe_layer_latency_us(
            64, ep=ep, rho_max=rho, comm_mode="deepep_ll", tbo=tbo, ib_bw_scale=ib_sc, slots_per_gpu=slots
        )
        itl_p50 = res["itl_ms"]
        itl_p99 = round(itl_p50 * p99_mult, 2)
        cluster_tps = round(res["tps_per_gpu"] * total_gpus, 1)
        if base_ref_tps is None:
            base_ref_tps = cluster_tps
        eff_util = round(min(100.0, (cluster_tps / base_ref_tps) * 85.0), 1)
        out.append(IncidentPhase(
            phase=name,
            ep=ep,
            active_gpus=total_gpus,
            alpha=alpha,
            rho_max=round(rho, 2),
            ib_bw_scale=ib_sc,
            tbo=tbo,
            itl_p50_ms=itl_p50,
            itl_p99_ms=itl_p99,
            cluster_tps=cluster_tps,
            eff_util_pct=eff_util,
            slo_ok=(itl_p99 <= 50.0),
        ))
    return out


# ---------------------------------------------------------------------------
# Aggregate Report Builder & Self-Test
# ---------------------------------------------------------------------------
def build_all_results() -> dict:
    return {
        "constants": {
            "expert_fp8_gib": round(EXPERT_FP8_GIB, 4),
            "all_256_experts_fp8_gib": round(256 * EXPERT_FP8_GIB, 2),
            "dispatch_bytes_fp8": DEEPSEEK_V3["dispatch_bytes_fp8"],
            "combine_bytes_bf16": DEEPSEEK_V3["combine_bytes_bf16"],
            "mla_kv_kib_per_tok": round(DEEPSEEK_V3["mla_kv_bytes_per_tok"] / 1024.0, 3),
        },
        "models_compare": model_footprint_summary(),
        "zipf_skew": zipf_routing_skew_analysis(),
        "capacity_factor": capacity_factor_tradeoff(),
        "hierarchical_routing": hierarchical_routing_traffic(),
        "comm_and_tbo": comm_and_tbo_sweep(),
        "eplb_replication": eplb_replication_analysis(),
        "eplb_rebalance": eplb_rebalance_dynamics(),
        "blast_radius": ep_blast_radius_and_availability(),
        "incident_5_4": [asdict(p) for p in incident_5_4_simulation()],
    }


def run_selftest() -> None:
    # 1. Exact DeepSeek-V3 routed expert weight size check
    assert abs(EXPERT_FP8_GIB - 2.37890625) < 1e-6
    assert abs(256 * EXPERT_FP8_GIB - 609.0) < 1e-4

    # 2. Zipf water-filling preserves sum(q_i) = top_k and q_i in (0, 1]
    for a in (0.0, 0.4, 0.8, 1.0, 1.2):
        q = zipf_topk_probabilities(256, 8, a)
        assert abs(sum(q) - 8.0) < 1e-6
        assert all(0.0 < x <= 1.0 + 1e-9 for x in q)
        assert q[0] >= q[-1]

    # 3. Skew monotonicity: larger EP has strictly higher max-to-mean rho at alpha=1.0
    sk = zipf_routing_skew_analysis(alphas=(1.0,), ep_sizes=(8, 32, 64, 128, 256))["rows"][0]["by_ep"]
    rhos = [sk[str(ep)]["random_rho"] for ep in (8, 32, 64, 128, 256)]
    assert all(rhos[i] < rhos[i + 1] for i in range(len(rhos) - 1))

    # 4. Capacity factor monotonicity: higher CF -> lower drop rate
    cf_rows = capacity_factor_tradeoff(alphas=(1.0,))[0]["drop_pct"]
    assert cf_rows["CF=1.0"] > cf_rows["CF=1.25"] > cf_rows["CF=1.5"] > cf_rows["CF=2.0"] > 0.0

    # 5. M=4 node-limited routing strictly cuts cross-node IB traffic vs flat & dedup for EP>=64
    hr = {r["EP"]: r for r in hierarchical_routing_traffic()}
    assert hr[8]["m4_ib_copies"] == 0.0
    assert hr[64]["m4_ib_copies"] < hr[64]["dedup_ib_copies"] < hr[64]["flat_ib_copies"]
    assert hr[256]["ib_reduction_vs_flat_pct"] > 50.0
    assert hr[256]["ib_reduction_vs_dedup_pct"] > 45.0

    # 6. DeepEP LL beats generic NCCL across all batch sizes; TBO beats Serial at B_rank>=32
    ct = comm_and_tbo_sweep()["batch_sweep_ep64"]
    for row in ct:
        assert row["ep64_deepep_ll_itl_ms"] < row["ep64_nccl_itl_ms"]
        if row["b_rank"] >= 32:
            assert row["ep64_deepep_tbo_itl_ms"] < row["ep64_deepep_ll_itl_ms"]

    # 7. EPLB replication strictly reduces rho_max and ITL across R=0 -> R=16 -> R=32/64 on EP=64 (B=128)
    ep64 = eplb_replication_analysis()["by_ep"]["EP=64"]
    assert ep64[4]["rho_max"] < ep64[2]["rho_max"] < ep64[1]["rho_max"] < ep64[0]["rho_max"]
    assert ep64[4]["itl_ms"] < ep64[2]["itl_ms"] < ep64[1]["itl_ms"] < ep64[0]["itl_ms"]

    # 8. Rebalance U-curve minimum lies at T=300s (production optimum)
    reb = {r["interval_s"]: r["total_loss_pct"] for r in eplb_rebalance_dynamics()}
    assert reb[300] < reb[60] and reb[300] < reb[600] and reb[300] < reb[1800]

    # 9. Blast radius & HBM check: EP=8 does not fit H100 80GB; EP>=32 fits; availability decreases with EP
    br = ep_blast_radius_and_availability()
    assert not br[0]["fits_h100_80g"]
    assert all(r["fits_h100_80g"] for r in br[1:])
    for i in range(len(br) - 1):
        assert br[i]["group_mtbf_hr"] > br[i + 1]["group_mtbf_hr"]
        assert br[i]["availability_pct"] > br[i + 1]["availability_pct"]

    # 10. Incident 5.4: T1 & T4 pass 50 ms ITL P99 SLO; T2 & T3 breach SLO; T3 worst
    inc = incident_5_4_simulation()
    assert inc[0].slo_ok and inc[3].slo_ok
    assert (not inc[1].slo_ok) and (not inc[2].slo_ok)
    assert inc[2].itl_p99_ms > inc[1].itl_p99_ms > inc[0].itl_p99_ms
    assert inc[3].itl_p99_ms < inc[1].itl_p99_ms

    print("SELFTEST PASS: all 10 MoE EP mathematical & operational invariants verified.")


def print_report(data: dict) -> None:
    c = data["constants"]
    print("=== 0. MoE Architecture & Footprint Comparison (FP8) ===")
    for m in data["models_compare"]:
        print(f"  {m['model']:16s} | E={m['experts']:3d} top-{m['top_k']} | {m['moe_layers']:2d} MoE层 | 1专家={m['expert_fp8_gib']:.3f} GiB | 全专家={m['all_experts_fp8_gib']:5.1f} GiB | {m['typical_ep']}")
    print(f"  DeepSeek-V3 Dispatch FP8: {c['dispatch_bytes_fp8']} B | Combine BF16: {c['combine_bytes_bf16']} B | MLA KV: {c['mla_kv_kib_per_tok']} KiB/tok")

    print("\n=== 1. Zipf Routing Skew & Max-to-Mean Rank Load Ratio (E=256, top-8) ===")
    for r in data["zipf_skew"]["rows"]:
        ep_str = " | ".join(
            f"EP={ep}:{r['by_ep'][str(ep)]['random_rho']:.2f}x(LPT {r['by_ep'][str(ep)]['lpt_rho']:.2f}x)"
            for ep in (8, 32, 64, 128, 256)
        )
        print(f"  alpha={r['alpha']:.1f} | q1={r['q1']:.3f} (top1={r['top1_share_pct']:4.1f}%, top8={r['top8_share_pct']:4.1f}%) | {ep_str}")

    print("\n=== 1b. Expert Capacity Factor (CF) Token-Drop Rate (%) vs Dropless Expert Skew ===")
    for r in data["capacity_factor"]:
        d = r["drop_pct"]
        print(f"  alpha={r['alpha']:.1f} | dropless_expert_rho={r['dropless_expert_rho']:5.2f}x | "
              f"CF=1.0:{d['CF=1.0']:5.2f}% | CF=1.25:{d['CF=1.25']:5.2f}% | CF=1.5:{d['CF=1.5']:5.2f}% | CF=2.0:{d['CF=2.0']:5.2f}%")

    print("\n=== 2. Hierarchical Node-Limited Routing (M=4) Cross-Node IB Traffic (per token) ===")
    for r in data["hierarchical_routing"]:
        print(f"  EP={r['EP']:3d} ({r['nodes']:2d} nodes) | Flat={r['flat_ib_copies']:4.2f} ({r['flat_kib_per_tok']:5.1f} KiB) "
              f"| Dedup={r['dedup_ib_copies']:4.2f} ({r['dedup_kib_per_tok']:5.1f} KiB) "
              f"| M=4 Cap={r['m4_ib_copies']:4.2f} ({r['m4_kib_per_tok']:5.1f} KiB) "
              f"| vsFlat=-{r['ib_reduction_vs_flat_pct']:4.1f}% vsDedup=-{r['ib_reduction_vs_dedup_pct']:4.1f}%")

    print("\n=== 2b. Decode ITL (61 layers, ms) & TBO Overlap on EP=64 vs EP=8 NVLink (rho=1.0) ===")
    for r in data["comm_and_tbo"]["batch_sweep_ep64"]:
        print(f"  B_rank={r['b_rank']:3d} | EP8-NVL(H200)={r['ep8_nvlink_itl_ms']:5.2f}ms | EP64-NCCL={r['ep64_nccl_itl_ms']:5.2f}ms "
              f"| EP64-Norm={r['ep64_deepep_norm_itl_ms']:5.2f}ms | EP64-LL={r['ep64_deepep_ll_itl_ms']:5.2f}ms "
              f"(comp={r['ep64_comp_us']:5.1f}us comm={r['ep64_comm_us']:5.1f}us) "
              f"| +TBO={r['ep64_deepep_tbo_itl_ms']:5.2f}ms ({r['tbo_speedup']:.2f}x, {r['tbo_tps_per_gpu']:6.1f} tok/s/GPU)")

    print("\n=== 2c. TBO Overlap Breakdown Under Routing Skew (EP=64, B_rank=128) ===")
    for r in data["comm_and_tbo"]["tbo_skew_breakdown_b128"]:
        print(f"  rho={r['rho_max']:.1f}x | comp={r['t_comp_us']:6.1f}us comm={r['t_comm_us']:6.1f}us "
              f"| Serial={r['serial_itl_ms']:5.2f}ms | TBO={r['tbo_itl_ms']:5.2f}ms ({r['tbo_speedup_vs_serial']:.2f}x) | {r['tbo_tps_per_gpu']:6.1f} tok/s/GPU")

    print("\n=== 3. EPLB Redundant Replication & HBM Trade-Off (alpha=1.0, B_rank=128, H100 80GB) ===")
    for ep_label, rows in data["eplb_replication"]["by_ep"].items():
        print(f"  [{ep_label}]")
        for r in rows:
            print(f"    {r['policy']:18s} | slots={r['slots_per_gpu']:2d} (+{r['extra_hbm_gib']:4.2f} GiB, KV={r['kv_pool_gib']:5.2f} GiB, -{r['kv_loss_pct']:4.1f}%, 4K={r['max_4k_reqs_per_gpu']:3d}) "
                  f"| hot1={r['max_replicas_hot1']:2d} | rho={r['rho_max']:4.2f}x | ITL={r['itl_ms']:5.2f}ms | {r['tps_per_gpu']:6.1f} tok/s/GPU ({r['gain_vs_static_pct']:+5.1f}%)")

    print("\n=== 3b. EPLB Rebalance Interval vs Migration Overhead & Stale-Skew Loss (K_swap=16) ===")
    for r in data["eplb_rebalance"]:
        print(f"  T={r['interval_s']:4d}s | 1-exp RDMA={r['expert_rdma_ms']:.1f}ms (NVL={r['expert_nvlink_ms']:.1f}ms) | swap16={r['swap16_transfer_s']:.2f}s "
              f"| mig={r['mig_overhead_pct']:5.2f}% | stale={r['stale_skew_pct']:5.2f}% | total={r['total_loss_pct']:5.2f}% | {r['assessment']}")

    print("\n=== 4. EP Blast Radius, HBM Fit & 1-NIC 400G->100G Straggler Impact (MTBF=5,000h, MTTR=15m) ===")
    for r in data["blast_radius"]:
        fit = "H100 OK" if r["fits_h100_80g"] else "需H200"
        print(f"  EP={r['EP']:3d} ({r['nodes']:2d}N, W={r['total_w_gib_gpu']:4.1f}G {fit:6s}) | MTBF={r['group_mtbf_hr']:5.1f}h ({r['group_mtbf_days']:5.2f}d) "
              f"| fails/mo={r['failures_per_month']:4.2f} | down={r['downtime_min_month']:5.1f}m/mo | avail={r['availability_pct']:6.3f}% "
              f"| waste={r['healthy_gpu_wasted_pct']:4.1f}% | 1-NIC 100G ITL: {r['itl_ok_ms']:5.2f}->{r['itl_1nic_100g_ms']:5.2f}ms ({r['itl_inflate_x']:.2f}x)")

    print("\n=== 5. Section 5.4 Illustrative Compound Incident (64xH100 DeepSeek-V3 FP8, SLO P99<=50ms) ===")
    for p in data["incident_5_4"]:
        st = "PASS" if p["slo_ok"] else "BREACH"
        print(f"  {p['phase']:38s} | rho={p['rho_max']:4.2f}x | P50={p['itl_p50_ms']:5.2f}ms P99={p['itl_p99_ms']:6.2f}ms [{st:6s}] "
              f"| cluster={p['cluster_tps']:9.1f} tok/s | util={p['eff_util_pct']:4.1f}%")


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        run_selftest()
        return 0
    data = build_all_results()
    if "--json" in argv:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    print_report(data)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
